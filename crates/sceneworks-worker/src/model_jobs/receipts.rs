const ARTIFACT_PROVENANCE_MARKER: &str =
    sceneworks_core::produced_artifacts::ARTIFACT_PROVENANCE_MARKER;
const ARTIFACT_PROVENANCE_SCHEMA_VERSION: u32 = 1;
const ARTIFACT_PROVENANCE_LOCK: &str =
    sceneworks_core::produced_artifacts::ARTIFACT_PROVENANCE_LOCK;

pub use sceneworks_core::produced_artifacts::ProducedArtifactReceipt;

fn map_artifact_receipt_error(
    error: sceneworks_core::produced_artifacts::ArtifactReceiptError,
) -> WorkerError {
    match error {
        sceneworks_core::produced_artifacts::ArtifactReceiptError::Invalid(detail) => {
            WorkerError::InvalidPayload(detail)
        }
        sceneworks_core::produced_artifacts::ArtifactReceiptError::Io(error) => {
            WorkerError::Io(error)
        }
        sceneworks_core::produced_artifacts::ArtifactReceiptError::Json(error) => {
            WorkerError::Json(error)
        }
    }
}

fn lock_app_managed_receipt(root: &Path) -> std::io::Result<FileLock> {
    FileLock::open_exclusive(&root.join(ARTIFACT_PROVENANCE_LOCK))
}

#[derive(Debug, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AppManagedArtifactReceipt {
    schema_version: u32,
    repository: String,
    revision: String,
    variant: String,
    tier: String,
    resolved_path_fingerprint: String,
    tree_stamp: String,
}

pub(crate) use sceneworks_core::produced_artifacts::{
    is_sha256_fingerprint, receipt_tier, supported_artifact_tier,
};

pub(crate) fn download_payload_resolved_tier(payload: &JsonObject) -> Option<String> {
    payload
        .get("variant")
        .and_then(Value::as_str)
        .and_then(receipt_tier)
}

fn artifact_tree_stamp(root: &Path) -> WorkerResult<String> {
    sceneworks_core::produced_artifacts::artifact_tree_stamp(root)
        .map_err(map_artifact_receipt_error)
}

fn artifact_tree_stamp_format(root: &Path, legacy: bool) -> WorkerResult<String> {
    sceneworks_core::produced_artifacts::artifact_tree_stamp_format(root, legacy)
        .map_err(map_artifact_receipt_error)
}

pub(crate) fn resolved_files_tree_stamp(
    root: &Path,
    files: &[impl AsRef<str>],
) -> WorkerResult<String> {
    Ok(sceneworks_core::download_receipt::resolved_files_tree_stamp(root, files)?)
}

fn artifact_content_fingerprint(root: &Path) -> WorkerResult<String> {
    sceneworks_core::produced_artifacts::artifact_content_fingerprint(root)
        .map_err(map_artifact_receipt_error)
}

/// Stamp a completed local derivative before its job reports success or its catalog entry is
/// published. The exact output bytes and producer identity travel together in one atomic marker.
pub fn write_produced_artifact_receipt(
    root: &Path,
    producer_job_id: &str,
    source_artifact_id: &str,
    output_model_id: &str,
) -> WorkerResult<ProducedArtifactReceipt> {
    sceneworks_core::produced_artifacts::write_produced_artifact_receipt(
        root,
        producer_job_id,
        source_artifact_id,
        output_model_id,
    )
    .map_err(map_artifact_receipt_error)
}

/// Admit a local derivative only while its complete bytes still match the producer's receipt.
/// Callers also verify that `producer_job_id` names a completed job for the expected source.
///
/// The content fingerprint is computed at most once per host while every file under `root` keeps
/// its stamp: `cache` (the host's shared store) holds the last fingerprint for that exact tree.
pub fn verify_produced_artifact_receipt(
    cache: &sceneworks_core::verified_source_cache::VerifiedSourceCache,
    root: &Path,
    producer_job_id: &str,
    source_artifact_id: &str,
    output_model_id: &str,
) -> WorkerResult<ProducedArtifactReceipt> {
    sceneworks_core::produced_artifacts::verify_produced_artifact_receipt(
        cache,
        root,
        producer_job_id,
        source_artifact_id,
        output_model_id,
    )
    .map_err(map_artifact_receipt_error)
}

/// Write worker-owned provenance while an app-managed artifact is being installed or converted.
/// The strong content digest is paid once on that cold path. Generation validates only the
/// metadata tree stamp, keeping the admission hot path O(file-count), not O(model-bytes).
pub(crate) fn write_app_managed_artifact_receipt(
    root: &Path,
    repository: &str,
    revision: &str,
    variant: &str,
    tier: &str,
) -> WorkerResult<ResolvedArtifactProvenance> {
    if [repository, revision, variant]
        .iter()
        .any(|value| value.trim().is_empty())
    {
        return Err(WorkerError::InvalidPayload(
            "app-managed artifact provenance requires nonempty repository, revision, and variant"
                .to_owned(),
        ));
    }
    let tier = supported_artifact_tier(tier).ok_or_else(|| {
        WorkerError::InvalidPayload(format!("unsupported app-managed artifact tier {tier:?}"))
    })?;
    let _lock = lock_app_managed_receipt(root)?;
    let fingerprint = artifact_content_fingerprint(root)?;
    let tree_stamp = artifact_tree_stamp(root)?;
    let receipt = AppManagedArtifactReceipt {
        schema_version: ARTIFACT_PROVENANCE_SCHEMA_VERSION,
        repository: repository.to_owned(),
        revision: revision.to_owned(),
        variant: variant.to_owned(),
        tier: tier.clone(),
        resolved_path_fingerprint: fingerprint.clone(),
        tree_stamp,
    };
    let marker = root.join(ARTIFACT_PROVENANCE_MARKER);
    sceneworks_core::fsutil::write_atomic(&marker, &serde_json::to_vec_pretty(&receipt)?)?;
    Ok(ResolvedArtifactProvenance {
        identity: ResolvedArtifactIdentity {
            repository: repository.to_owned(),
            revision: revision.to_owned(),
            variant: variant.to_owned(),
            fingerprint,
        },
        fixed_artifact_tier: Some(tier),
    })
}

/// Read only worker-owned app-managed provenance and prove that the actual file tree is still the
/// one stamped at install/convert time. Request and manifest payload provenance are never consulted.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn app_managed_artifact_provenance(
    root: &Path,
) -> WorkerResult<Option<ResolvedArtifactProvenance>> {
    let marker = root.join(ARTIFACT_PROVENANCE_MARKER);
    if !marker.is_file() {
        return Ok(None);
    }
    let _lock = lock_app_managed_receipt(root)?;
    let bytes = match std::fs::read(&marker) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let mut receipt: AppManagedArtifactReceipt =
        serde_json::from_slice(&bytes).map_err(|error| {
            WorkerError::InvalidPayload(format!(
                "invalid app-managed artifact provenance at {}: {error}",
                marker.display()
            ))
        })?;
    if receipt.schema_version != ARTIFACT_PROVENANCE_SCHEMA_VERSION {
        return Ok(None);
    }
    if [&receipt.repository, &receipt.revision, &receipt.variant]
        .iter()
        .any(|value| value.trim().is_empty())
        || !is_sha256_fingerprint(&receipt.resolved_path_fingerprint)
    {
        return Ok(None);
    }
    let Some(tier) = supported_artifact_tier(&receipt.tier) else {
        return Ok(None);
    };
    let stable_stamp = artifact_tree_stamp(root)?;
    if stable_stamp != receipt.tree_stamp
        && artifact_tree_stamp_format(root, true)? != receipt.tree_stamp
    {
        // Converted artifacts already carry an independent content digest. Metadata drift can
        // regain identity only when that original digest still matches, including all components.
        if artifact_content_fingerprint(root)? != receipt.resolved_path_fingerprint
            || artifact_tree_stamp(root)? != stable_stamp
        {
            return Ok(None);
        }
    }
    if stable_stamp != receipt.tree_stamp {
        receipt.tree_stamp = stable_stamp;
        sceneworks_core::download_receipt::write(&marker, &serde_json::to_value(&receipt)?)?;
    }
    Ok(Some(ResolvedArtifactProvenance {
        identity: ResolvedArtifactIdentity {
            repository: receipt.repository,
            revision: receipt.revision,
            variant: receipt.variant,
            fingerprint: receipt.resolved_path_fingerprint,
        },
        fixed_artifact_tier: Some(tier),
    }))
}

#[cfg(test)]
mod artifact_provenance_tests {
    use super::*;
    use sceneworks_core::verified_source_cache::VerifiedSourceCache;
    use serde_json::json;

    #[test]
    fn produced_receipt_binds_job_source_and_exact_output_bytes() {
        let root = tempfile::tempdir().unwrap();
        let weight = root.path().join("transformer/model.safetensors");
        std::fs::create_dir_all(weight.parent().unwrap()).unwrap();
        std::fs::write(&weight, b"trained weights").unwrap();
        let produced =
            write_produced_artifact_receipt(root.path(), "job-7", "mage_flow_base", "finetune-7")
                .unwrap();
        assert!(produced.content_sha256.starts_with("sha256:"));
        let verified = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::for_data_dir(verified.path());
        assert_eq!(
            verify_produced_artifact_receipt(
                &cache,
                root.path(),
                "job-7",
                "mage_flow_base",
                "finetune-7"
            )
            .unwrap()
            .content_sha256,
            produced.content_sha256
        );
        assert!(verify_produced_artifact_receipt(
            &cache,
            root.path(),
            "job-8",
            "mage_flow_base",
            "finetune-7"
        )
        .is_err());
        std::fs::write(&weight, b"substituted").unwrap();
        assert!(verify_produced_artifact_receipt(
            &cache,
            root.path(),
            "job-7",
            "mage_flow_base",
            "finetune-7"
        )
        .is_err());
    }

    fn settle(path: &Path) {
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(10))
            .unwrap();
    }

    #[test]
    fn an_unchanged_produced_tree_is_fingerprinted_once_per_host() {
        let root = tempfile::tempdir().unwrap();
        let weight = root.path().join("transformer/model.safetensors");
        std::fs::create_dir_all(weight.parent().unwrap()).unwrap();
        std::fs::write(&weight, b"trained weights").unwrap();
        settle(&weight);
        write_produced_artifact_receipt(root.path(), "job-7", "base", "out").unwrap();
        let data = tempfile::tempdir().unwrap();
        let verify = |cache: &VerifiedSourceCache| {
            verify_produced_artifact_receipt(cache, root.path(), "job-7", "base", "out")
        };
        let real_root = std::fs::canonicalize(root.path()).unwrap();
        let fingerprinted_trees =
            || sceneworks_core::verified_source_cache::read_counts::of(&real_root);
        let start = fingerprinted_trees();
        verify(&VerifiedSourceCache::for_data_dir(data.path())).unwrap();
        assert_eq!(fingerprinted_trees(), start + 1);
        // A second check, through a second handle on the same host store (the other side's
        // view), reads no file bytes.
        verify(&VerifiedSourceCache::for_data_dir(data.path())).unwrap();
        assert_eq!(fingerprinted_trees(), start + 1, "the unchanged tree is not read");

        // Same-size substitution, an added file and a removed file are each refused.
        let cache = VerifiedSourceCache::for_data_dir(data.path());
        std::fs::write(&weight, b"TRAINED WEIGHTS").unwrap();
        settle(&weight);
        let error = verify(&cache).unwrap_err();
        assert!(error.to_string().contains("produced artifact receipt does not match"));
        std::fs::write(&weight, b"trained weights").unwrap();
        settle(&weight);
        let extra = root.path().join("extra.json");
        std::fs::write(&extra, b"{}").unwrap();
        assert!(verify(&cache).is_err(), "an added file is refused");
        std::fs::remove_file(&extra).unwrap();
        std::fs::remove_file(&weight).unwrap();
        assert!(verify(&cache).is_err(), "a removed file is refused");
    }

    #[test]
    fn receipt_migration_rechecks_legacy_baseline_and_rejects_malformed_file_lists() {
        let data = tempfile::tempdir().unwrap();
        let hub = data.path().join("hub");
        let _env = crate::test_env::EnvVars::set(&[("HF_HUB_CACHE", hub.to_str().unwrap())]);
        let repo = "owner/model";
        let revision = "1111111111111111111111111111111111111111";
        let snapshot = hub.join("models--owner--model/snapshots").join(revision);
        std::fs::create_dir_all(&snapshot).unwrap();
        let weight = snapshot.join("model.safetensors");
        std::fs::write(&weight, b"original").unwrap();
        // The later same-size rewrite must move the metadata stamp even on a coarse clock.
        settle(&weight);
        let files = ["model.safetensors"];
        let old_stamp = artifact_tree_stamp_format(&snapshot, true).unwrap();
        let receipt = json!({"repo":repo,"modelId":"fixture","variant":"q4",
            "snapshotRevision":revision,"resolvedFiles":files,"artifactTreeStamp":old_stamp});
        let marker = data.path().join("models/owner__model").join(INSTALL_MARKER);
        std::fs::create_dir_all(marker.parent().unwrap()).unwrap();
        std::fs::write(&marker, serde_json::to_vec(&receipt).unwrap()).unwrap();
        assert!(huggingface_receipt_weights(
            data.path(),
            repo,
            Some("fixture"),
            Some("q4"),
            ProvenanceRepair::Skip
        )
        .unwrap()
        .provenance
        .is_some());
        let stable = resolved_files_tree_stamp(&snapshot, &files).unwrap();
        establish_receipt_tree_stamp(
            &marker,
            &receipt,
            &snapshot,
            &files,
            "verified-legacy-metadata",
            Some(&stable),
        )
        .unwrap();
        let migrated: Value = serde_json::from_slice(&std::fs::read(&marker).unwrap()).unwrap();
        assert_eq!(migrated["artifactTreeStamp"], stable);
        // Reproduce the interval between resolver verification and migration's fresh stat.
        std::fs::write(&marker, serde_json::to_vec(&receipt).unwrap()).unwrap();
        std::fs::write(&weight, b"modified").unwrap();
        let changed = resolved_files_tree_stamp(&snapshot, &files).unwrap();
        let before = std::fs::read(&marker).unwrap();
        assert!(establish_receipt_tree_stamp(
            &marker,
            &receipt,
            &snapshot,
            &files,
            "verified-legacy-metadata",
            Some(&changed)
        )
        .is_err());
        assert_eq!(std::fs::read(&marker).unwrap(), before);
        // A valid stamp for a subset cannot authorize a malformed recorded closure.
        let mut malformed = receipt;
        malformed["artifactTreeStamp"] = json!(changed);
        malformed["resolvedFiles"] = json!(["model.safetensors", null]);
        std::fs::write(&marker, serde_json::to_vec(&malformed).unwrap()).unwrap();
        assert!(huggingface_receipt_weights(
            data.path(),
            repo,
            Some("fixture"),
            Some("q4"),
            ProvenanceRepair::Skip
        )
        .is_none());
    }

    #[test]
    fn app_managed_receipt_migrates_stamps_only_when_original_content_survives() {
        let data = tempfile::tempdir().unwrap();
        let weight = data.path().join("model.safetensors");
        std::fs::write(&weight, b"original").unwrap();
        let identity =
            write_app_managed_artifact_receipt(data.path(), "owner/model", "revision", "q4", "q4")
                .unwrap();
        let marker = data.path().join(ARTIFACT_PROVENANCE_MARKER);
        let mut receipt: Value = serde_json::from_slice(&std::fs::read(&marker).unwrap()).unwrap();
        receipt["treeStamp"] = json!(artifact_tree_stamp_format(data.path(), true).unwrap());
        std::fs::write(&marker, serde_json::to_vec(&receipt).unwrap()).unwrap();
        assert_eq!(
            app_managed_artifact_provenance(data.path()).unwrap(),
            Some(identity.clone())
        );
        // Simulate an old metadata baseline that no longer matches after a remount.
        receipt["treeStamp"] = json!(format!("sha256:{}", "0".repeat(64)));
        std::fs::write(&marker, serde_json::to_vec(&receipt).unwrap()).unwrap();
        assert_eq!(
            app_managed_artifact_provenance(data.path()).unwrap(),
            Some(identity)
        );
        let migrated = std::fs::read(&marker).unwrap();
        let parsed: Value = serde_json::from_slice(&migrated).unwrap();
        assert_eq!(
            parsed["treeStamp"],
            artifact_tree_stamp(data.path()).unwrap()
        );
        app_managed_artifact_provenance(data.path()).unwrap();
        assert_eq!(std::fs::read(&marker).unwrap(), migrated);
        std::fs::write(weight, b"modified").unwrap();
        assert!(app_managed_artifact_provenance(data.path())
            .unwrap()
            .is_none());
        assert_eq!(std::fs::read(&marker).unwrap(), migrated);
    }

    #[test]
    fn tree_stamp_repair_fills_null_revision_and_refuses_a_replaced_receipt() {
        let temp = tempfile::tempdir().unwrap();
        let rev = "1111111111111111111111111111111111111111";
        let snapshot = temp.path().join(rev);
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(snapshot.join("model.safetensors"), b"weights").unwrap();
        let marker = temp.path().join(".sceneworks-download-complete.json");
        let receipt = json!({"repo":"owner/model","variant":"q4","snapshotRevision":null,"resolvedFiles":["model.safetensors"]});
        let mut top = receipt.clone();
        top["receipts"] = json!([receipt]);
        std::fs::write(&marker, serde_json::to_vec(&top).unwrap()).unwrap();
        establish_receipt_tree_stamp(
            &marker,
            &receipt,
            &snapshot,
            &["model.safetensors"],
            "repair",
            None,
        )
        .unwrap();
        let after: Value = serde_json::from_slice(&std::fs::read(&marker).unwrap()).unwrap();
        assert_eq!(after["snapshotRevision"], rev);
        assert_eq!(after["receipts"][0]["snapshotRevision"], rev);
        let before = std::fs::read(&marker).unwrap();
        assert!(establish_receipt_tree_stamp(
            &marker,
            &receipt,
            &snapshot,
            &["model.safetensors"],
            "repair",
            None
        )
        .is_err());
        assert_eq!(std::fs::read(&marker).unwrap(), before);
    }

    #[test]
    fn app_managed_receipt_detects_same_path_mutation_and_rejects_bad_identity() {
        let data = tempfile::tempdir().expect("artifact dir");
        let weights = data.path().join("weights.safetensors");
        std::fs::write(&weights, b"before").expect("weights");
        let written = write_app_managed_artifact_receipt(
            data.path(),
            "SceneWorks/local",
            "immutable-revision",
            "converted-q4",
            "q4",
        )
        .expect("receipt");
        assert_eq!(
            app_managed_artifact_provenance(data.path()).expect("read"),
            Some(written)
        );

        std::fs::write(&weights, b"after-with-different-size").expect("mutate same path");
        assert_eq!(
            app_managed_artifact_provenance(data.path()).expect("read after mutation"),
            None,
            "metadata tree-stamp drift must invalidate same-path artifact replacement"
        );

        let no_revision = tempfile::tempdir().expect("invalid artifact dir");
        std::fs::write(no_revision.path().join("weights.safetensors"), b"weights")
            .expect("weights");
        assert!(write_app_managed_artifact_receipt(
            no_revision.path(),
            "SceneWorks/local",
            "",
            "converted-q4",
            "q4",
        )
        .expect_err("an unresolved source revision cannot publish provenance")
        .to_string()
        .contains("nonempty"));
        assert!(
            !no_revision.path().join(ARTIFACT_PROVENANCE_MARKER).exists(),
            "failed receipt creation must not publish a marker"
        );
    }

    #[test]
    fn app_managed_receipt_reader_rejects_malformed_strong_fingerprint() {
        let data = tempfile::tempdir().expect("artifact dir");
        std::fs::write(data.path().join("weights.safetensors"), b"weights").expect("weights");
        write_app_managed_artifact_receipt(
            data.path(),
            "SceneWorks/local",
            "revision",
            "converted-q8",
            "q8",
        )
        .expect("receipt");
        let marker = data.path().join(ARTIFACT_PROVENANCE_MARKER);
        let mut receipt: Value =
            serde_json::from_slice(&std::fs::read(&marker).expect("marker")).expect("json");
        receipt["resolvedPathFingerprint"] = json!("sha256:NOT-A-DIGEST");
        std::fs::write(&marker, serde_json::to_vec(&receipt).expect("json")).expect("marker");
        assert_eq!(
            app_managed_artifact_provenance(data.path()).expect("read"),
            None
        );
    }

    #[cfg(unix)]
    #[test]
    fn app_managed_symlink_receipt_hashes_and_stamps_the_followed_target() {
        use std::os::unix::fs::symlink;

        let data = tempfile::tempdir().expect("data dir");
        let artifact = data.path().join("artifact");
        let blob = data.path().join("blob.safetensors");
        std::fs::create_dir_all(&artifact).expect("artifact");
        std::fs::write(&blob, b"original-blob").expect("blob");
        symlink(&blob, artifact.join("weights.safetensors")).expect("symlink");
        let written = write_app_managed_artifact_receipt(
            &artifact,
            "SceneWorks/local",
            "revision",
            "converted-q4",
            "q4",
        )
        .expect("receipt");
        assert_eq!(
            app_managed_artifact_provenance(&artifact).expect("read"),
            Some(written)
        );
        std::fs::write(&blob, b"mutated-underlying-blob").expect("mutate target");
        assert_eq!(
            app_managed_artifact_provenance(&artifact).expect("read after mutation"),
            None,
            "unchanged link metadata/path must not hide followed-target mutation"
        );
    }

    #[cfg(unix)]
    #[test]
    fn app_managed_receipt_walks_symlinked_directories_and_terminates_cycles() {
        use std::os::unix::fs::symlink;

        let data = tempfile::tempdir().expect("data dir");
        let artifact = data.path().join("artifact");
        let shared_component = data.path().join("shared-component");
        std::fs::create_dir_all(&artifact).expect("artifact");
        std::fs::create_dir_all(shared_component.join("nested")).expect("component");
        let weights = shared_component.join("nested/weights.safetensors");
        std::fs::write(&weights, b"original-component").expect("weights");
        symlink(&shared_component, artifact.join("text_encoder")).expect("component symlink");
        symlink(
            &shared_component,
            shared_component.join("cycle-to-component"),
        )
        .expect("cycle symlink");

        let written = write_app_managed_artifact_receipt(
            &artifact,
            "SceneWorks/local",
            "revision",
            "converted-q8",
            "q8",
        )
        .expect("cycle-safe receipt");
        assert_eq!(
            app_managed_artifact_provenance(&artifact).expect("read"),
            Some(written),
            "a shipped-style symlinked component directory must be provenance-capable"
        );

        std::fs::write(&weights, b"mutated-component-beneath-the-same-link")
            .expect("mutate component");
        assert_eq!(
            app_managed_artifact_provenance(&artifact).expect("read after mutation"),
            None,
            "mutation beneath an unchanged directory symlink must invalidate provenance"
        );
    }

    fn write_hf_receipt(
        data_dir: &Path,
        repo: &str,
        model_id: &str,
        revision: &str,
        variant: &str,
        resolved_tier: Option<&str>,
        files: &[&str],
    ) {
        let marker = data_dir.join("models").join(safe_download_dir(model_id));
        std::fs::create_dir_all(&marker).expect("marker dir");
        let snapshot = huggingface_repo_cache_path(data_dir, repo)
            .expect("cache")
            .join("snapshots")
            .join(revision);
        let artifact_tree_stamp =
            resolved_files_tree_stamp(&snapshot, files).expect("artifact stamp");
        std::fs::write(
            marker.join(INSTALL_MARKER),
            serde_json::to_vec(&json!({
                "schemaVersion": 2,
                "repo": repo,
                "modelId": model_id,
                "variant": variant,
                "resolvedTier": resolved_tier,
                "snapshotRevision": revision,
                "resolvedFiles": files,
                "artifactTreeStamp": artifact_tree_stamp,
            }))
            .expect("receipt json"),
        )
        .expect("receipt");
    }

    /// The API convert pre-flight must agree with what `resolve_convert_plan` will find: a missing
    /// snapshot, a snapshot missing THIS variant's file (the shared-repo case — the three Anima
    /// variants live in one repo and download one at a time), and the ready case are distinguished so
    /// the request boundary can explain itself instead of leaving the worker to fail the job.
    #[test]
    fn convert_source_state_separates_uncached_repo_from_a_variant_still_downloading() {
        let data = tempfile::tempdir().expect("data dir");
        let hub = data.path().join("hub");
        let _env =
            crate::test_env::EnvVars::set(&[("HF_HUB_CACHE", hub.to_str().expect("hub path"))]);

        let repo = "owner/shared";
        let alpha = "split_files/diffusion_models/alpha.safetensors";
        let beta = "split_files/diffusion_models/beta.safetensors";
        assert_eq!(
            convert_source_state(data.path(), repo, alpha),
            ConvertSourceState::RepoNotCached
        );

        let revision = "0123456789abcdef0123456789abcdef01234567";
        let snapshot = huggingface_repo_cache_path(data.path(), repo)
            .expect("cache")
            .join("snapshots")
            .join(revision);
        std::fs::create_dir_all(snapshot.join("split_files/diffusion_models")).expect("dit dir");
        std::fs::write(snapshot.join(alpha), b"weights").expect("alpha weights");
        assert_eq!(
            convert_source_state(data.path(), repo, alpha),
            ConvertSourceState::Ready
        );
        assert_eq!(
            convert_source_state(data.path(), repo, beta),
            ConvertSourceState::FileMissing,
            "a sibling variant sharing the repo is NOT ready just because the snapshot exists"
        );
        // A directory is not a convertible source file, and a traversal-shaped path is refused rather
        // than probed outside the snapshot.
        assert_eq!(
            convert_source_state(data.path(), repo, "split_files/diffusion_models"),
            ConvertSourceState::FileMissing
        );
        assert_eq!(
            convert_source_state(data.path(), repo, "../../../etc/passwd"),
            ConvertSourceState::FileMissing
        );
    }

    #[test]
    fn hf_receipt_handoff_covers_tiered_and_flat_default_snapshots() {
        let data = tempfile::tempdir().expect("data dir");
        let hub = data.path().join("hub");
        let _env =
            crate::test_env::EnvVars::set(&[("HF_HUB_CACHE", hub.to_str().expect("hub path"))]);

        let tiered_repo = "owner/tiered";
        let tiered = huggingface_repo_cache_path(data.path(), tiered_repo)
            .expect("cache")
            .join("snapshots/rev-tiered/q4");
        std::fs::create_dir_all(&tiered).expect("tier dir");
        std::fs::write(tiered.join("weights.safetensors"), b"q4").expect("weights");
        write_hf_receipt(
            data.path(),
            tiered_repo,
            "tiered-model",
            "rev-tiered",
            "q4",
            Some("q4"),
            &["q4/weights.safetensors"],
        );
        let tiered_resolved = huggingface_receipt_weights(
            data.path(),
            tiered_repo,
            Some("tiered-model"),
            Some("q4"),
            ProvenanceRepair::Skip,
        )
        .expect("tiered receipt");
        assert_eq!(tiered_resolved.path, tiered);
        let tiered_provenance = tiered_resolved.provenance.expect("tiered provenance");
        assert_eq!(tiered_provenance.fixed_artifact_tier.as_deref(), Some("q4"));
        assert_eq!(tiered_provenance.identity.variant, "q4");
        std::fs::write(
            tiered.join("weights.safetensors"),
            b"q4-mutated-at-same-path",
        )
        .expect("mutate tiered weights");
        assert_eq!(
            huggingface_receipt_weights(
                data.path(),
                tiered_repo,
                Some("tiered-model"),
                Some("q4"),
                ProvenanceRepair::Skip
            )
            .expect("path remains usable")
            .provenance,
            None,
            "same-snapshot content-state drift must invalidate HF calibration provenance"
        );

        let flat_repo = "owner/flat";
        let flat = huggingface_repo_cache_path(data.path(), flat_repo)
            .expect("cache")
            .join("snapshots/rev-flat");
        std::fs::create_dir_all(&flat).expect("flat snapshot");
        std::fs::write(flat.join("weights.safetensors"), b"flat").expect("weights");
        write_hf_receipt(
            data.path(),
            flat_repo,
            "flat-model",
            "rev-flat",
            "default",
            Some("q8"),
            &["weights.safetensors"],
        );
        let flat_resolved = huggingface_receipt_weights(
            data.path(),
            flat_repo,
            Some("flat-model"),
            Some("default"),
            ProvenanceRepair::Skip,
        )
        .expect("flat receipt");
        assert_eq!(flat_resolved.path, flat);
        let flat_provenance = flat_resolved.provenance.expect("flat provenance");
        assert_eq!(flat_provenance.fixed_artifact_tier.as_deref(), Some("q8"));
        assert_eq!(flat_provenance.identity.variant, "default");
        assert_eq!(flat_provenance.identity.revision, "rev-flat");

        let marker = data
            .path()
            .join("models")
            .join(safe_download_dir("flat-model"))
            .join(INSTALL_MARKER);
        let mut unknown_tier: Value =
            serde_json::from_slice(&std::fs::read(&marker).expect("marker")).expect("json");
        unknown_tier
            .as_object_mut()
            .expect("receipt object")
            .remove("resolvedTier");
        std::fs::write(&marker, serde_json::to_vec(&unknown_tier).expect("json")).expect("marker");
        assert_eq!(
            huggingface_receipt_weights(
                data.path(),
                flat_repo,
                Some("flat-model"),
                Some("default"),
                ProvenanceRepair::Skip
            )
            .expect("flat path remains usable")
            .provenance
            .and_then(|provenance| provenance.fixed_artifact_tier),
            None,
            "an old flat/default receipt leaves artifact tier unconstrained"
        );

        let mut mismatched = unknown_tier;
        mismatched["snapshotRevision"] = json!("different-revision");
        std::fs::write(&marker, serde_json::to_vec(&mismatched).expect("json")).expect("marker");
        assert!(
            huggingface_receipt_weights(
                data.path(),
                flat_repo,
                Some("flat-model"),
                Some("default"),
                ProvenanceRepair::Skip
            )
            .is_none(),
            "receipt/snapshot revision mismatch must not manufacture provenance"
        );
    }

    #[test]
    fn exact_revision_handoff_rejects_crossed_or_unproven_receipts() {
        let data = tempfile::tempdir().expect("data dir");
        let hub = data.path().join("hub");
        let _env =
            crate::test_env::EnvVars::set(&[("HF_HUB_CACHE", hub.to_str().expect("hub path"))]);
        let repo = "starvector/exact";
        let revision = "0123456789abcdef0123456789abcdef01234567";
        let snapshot = huggingface_repo_cache_path(data.path(), repo)
            .expect("cache")
            .join("snapshots")
            .join(revision);
        std::fs::create_dir_all(&snapshot).expect("snapshot");
        std::fs::write(snapshot.join("model.safetensors"), b"exact weights").expect("weights");
        write_hf_receipt(
            data.path(),
            repo,
            "starvector-exact",
            revision,
            "default",
            None,
            &["model.safetensors"],
        );

        assert_eq!(
            huggingface_receipt_weights_dir_at_revision(
                data.path(),
                repo,
                revision,
                Some("starvector-exact"),
                None,
            ),
            Some(snapshot.clone())
        );
        assert_eq!(
            huggingface_receipt_weights_dir_at_revision(
                data.path(),
                repo,
                "different-revision",
                Some("starvector-exact"),
                None,
            ),
            None,
            "a receipt for another immutable revision must never cross the native load boundary"
        );

        std::fs::write(snapshot.join("model.safetensors"), b"mutated weights")
            .expect("mutate weights");
        assert_eq!(
            huggingface_receipt_weights_dir_at_revision(
                data.path(),
                repo,
                revision,
                Some("starvector-exact"),
                None,
            ),
            None,
            "an exact path without valid receipt provenance is not loadable"
        );
    }

    #[test]
    fn exact_revision_handoff_repairs_an_unstamped_mirrored_v2_receipt_once() {
        let data = tempfile::tempdir().expect("data dir");
        let hub = data.path().join("hub");
        let _env =
            crate::test_env::EnvVars::set(&[("HF_HUB_CACHE", hub.to_str().expect("hub path"))]);
        let repo = "starvector/terminal-copy";
        let model_id = "starvector_1b";
        let revision = "0123456789abcdef0123456789abcdef01234567";
        let snapshot = huggingface_repo_cache_path(data.path(), repo)
            .expect("cache")
            .join("snapshots")
            .join(revision);
        std::fs::create_dir_all(&snapshot).expect("snapshot");
        std::fs::write(snapshot.join("model.safetensors"), b"exact weights").expect("weights");
        let managed = data.path().join("models").join(safe_download_dir(model_id));
        std::fs::create_dir_all(&managed).expect("managed receipt dir");
        let entry = json!({
            "schemaVersion": 2,
            "repo": repo,
            "modelId": model_id,
            "variant": "default",
            "snapshotRevision": revision,
            "resolvedFiles": ["model.safetensors"],
            "artifactTreeStamp": null,
        });
        let mut envelope = entry.clone();
        envelope["receipts"] = json!([entry]);
        let marker = managed.join(INSTALL_MARKER);
        std::fs::write(
            &marker,
            serde_json::to_vec(&envelope).expect("receipt json"),
        )
        .expect("receipt");

        assert_eq!(
            huggingface_receipt_weights_dir_at_revision(
                data.path(),
                repo,
                revision,
                Some(model_id),
                None,
            ),
            Some(snapshot.clone()),
            "the strict native handoff must establish proof for an exact unstamped v2 receipt"
        );
        let repaired: Value =
            serde_json::from_slice(&std::fs::read(&marker).expect("repaired receipt"))
                .expect("receipt json");
        let stamp = repaired["artifactTreeStamp"]
            .as_str()
            .expect("top-level stamp");
        assert!(is_sha256_fingerprint(stamp));
        assert_eq!(repaired["artifactTreeStampSource"], "repair");
        assert_eq!(repaired["receipts"][0]["artifactTreeStamp"], stamp);
        assert_eq!(repaired["receipts"][0]["artifactTreeStampSource"], "repair");

        std::fs::write(snapshot.join("model.safetensors"), b"mutated after repair")
            .expect("mutate weights");
        let before_rejected_read = std::fs::read(&marker).expect("receipt before rejected read");
        assert_eq!(
            huggingface_receipt_weights_dir_at_revision(
                data.path(),
                repo,
                revision,
                Some(model_id),
                None,
            ),
            None,
            "an existing mismatched stamp must remain fail-closed"
        );
        assert_eq!(
            std::fs::read(&marker).expect("receipt after rejected read"),
            before_rejected_read,
            "the native handoff must never repair over recorded integrity drift"
        );
    }

    #[test]
    fn exact_revision_handoff_never_repairs_an_inexact_receipt_identity() {
        let data = tempfile::tempdir().expect("data dir");
        let hub = data.path().join("hub");
        let _env =
            crate::test_env::EnvVars::set(&[("HF_HUB_CACHE", hub.to_str().expect("hub path"))]);
        let repo = "starvector/terminal-copy";
        let model_id = "starvector_1b";
        let revision = "0123456789abcdef0123456789abcdef01234567";
        let snapshot = huggingface_repo_cache_path(data.path(), repo)
            .expect("cache")
            .join("snapshots")
            .join(revision);
        std::fs::create_dir_all(&snapshot).expect("snapshot");
        std::fs::write(snapshot.join("model.safetensors"), b"exact weights").expect("weights");
        let managed = data.path().join("models").join(safe_download_dir(model_id));
        std::fs::create_dir_all(&managed).expect("managed receipt dir");
        let marker = managed.join(INSTALL_MARKER);
        let valid = json!({
            "schemaVersion": 2,
            "repo": repo,
            "modelId": model_id,
            "variant": "default",
            "snapshotRevision": revision,
            "resolvedFiles": ["model.safetensors"],
            "artifactTreeStamp": null,
        });
        let mutations = [
            (
                "wrong revision",
                "snapshotRevision",
                json!("different-revision"),
            ),
            ("missing model", "modelId", Value::Null),
            ("wrong schema", "schemaVersion", json!(1)),
            ("wrong variant", "variant", json!("q4")),
        ];
        for (label, key, value) in mutations {
            let mut entry = valid.clone();
            if value.is_null() {
                entry.as_object_mut().expect("entry").remove(key);
            } else {
                entry[key] = value;
            }
            let mut envelope = entry.clone();
            envelope["receipts"] = json!([entry]);
            let before = serde_json::to_vec(&envelope).expect("receipt json");
            std::fs::write(&marker, &before).expect("receipt");
            assert_eq!(
                huggingface_receipt_weights_dir_at_revision(
                    data.path(),
                    repo,
                    revision,
                    Some(model_id),
                    None,
                ),
                None,
                "{label} must be rejected before repair"
            );
            assert_eq!(
                std::fs::read(&marker).expect("receipt after rejected read"),
                before,
                "{label} must leave marker bytes unchanged"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn hf_tree_stamp_detects_in_place_blob_mutation_beneath_unchanged_snapshot_symlink() {
        use std::os::unix::fs::symlink;

        let data = tempfile::tempdir().expect("data dir");
        let hub = data.path().join("hub");
        let _env =
            crate::test_env::EnvVars::set(&[("HF_HUB_CACHE", hub.to_str().expect("hub path"))]);
        let repo = "owner/symlinked";
        let cache = huggingface_repo_cache_path(data.path(), repo).expect("cache");
        let blob = cache.join("blobs/blob-id");
        let tier = cache.join("snapshots/revision/q4");
        std::fs::create_dir_all(blob.parent().expect("blob parent")).expect("blobs");
        std::fs::create_dir_all(&tier).expect("tier");
        std::fs::write(&blob, b"original-blob").expect("blob");
        symlink("../../../blobs/blob-id", tier.join("weights.safetensors")).expect("snapshot link");
        write_hf_receipt(
            data.path(),
            repo,
            "symlinked-model",
            "revision",
            "q4",
            Some("q4"),
            &["q4/weights.safetensors"],
        );
        assert!(huggingface_receipt_weights(
            data.path(),
            repo,
            Some("symlinked-model"),
            Some("q4"),
            ProvenanceRepair::Skip
        )
        .expect("receipt path")
        .provenance
        .is_some());
        std::fs::write(&blob, b"mutated-underlying-blob").expect("mutate blob in place");
        assert_eq!(
            huggingface_receipt_weights(
                data.path(),
                repo,
                Some("symlinked-model"),
                Some("q4"),
                ProvenanceRepair::Skip
            )
            .expect("path remains usable")
            .provenance,
            None
        );
    }
}

#[cfg(any(test, native_lane))]
pub(crate) fn huggingface_receipt_weights_dir(
    data_dir: &Path,
    repo: &str,
    model_id: Option<&str>,
    variant: Option<&str>,
) -> Option<PathBuf> {
    // Path-only callers never read provenance, so they must not trigger a receipt write as a side
    // effect of locating weights. Repair belongs to the provenance consumer.
    let resolved =
        huggingface_receipt_weights(data_dir, repo, model_id, variant, ProvenanceRepair::Skip)?;
    // sc-19707: the receipt resolves and PROVES its install against the authoritative source
    // (its tree stamp is a source-tree fact and must stay one); only the path handed to the loader
    // is then served from a leased app-owned bundle covering that exact snapshot. Inert without an
    // active lease.
    let library = sceneworks_core::hf_home::model_source_library(data_dir);
    Some(
        sceneworks_core::model_artifacts::local_preference::redirect_source_library_path(
            library.root(),
            &resolved.path,
        )
        .unwrap_or(resolved.path),
    )
}


/// Exact PUP package handoff: every file the native package can consume must belong to the
/// verified download inventory, including an optional shipped system-prompt override. A compatible
/// Qwen directory or an extra unreceipted sidecar is not an installation receipt.
#[cfg(any(test, native_lane))]
pub(crate) fn flux3_prompt_upsampler_snapshot(data_dir: &Path) -> Option<PathBuf> {
    use gen_core_flux3::pup::{
        SYSTEM_PROMPTS_FILE, UPSAMPLER_REPO, UPSAMPLER_REQUIRED_FILES, UPSAMPLER_REVISION,
    };
    let resolved = huggingface_receipt_weights_with_revision(
        data_dir,
        UPSAMPLER_REPO,
        Some("flux3_image_klein_pup"),
        None,
        Some(UPSAMPLER_REVISION),
        ProvenanceRepair::Allow,
    )?;
    let identity = &resolved.provenance.as_ref()?.identity;
    if identity.repository != UPSAMPLER_REPO || identity.revision != UPSAMPLER_REVISION {
        return None;
    }
    let root = &resolved.snapshot;
    let repo = huggingface_repo_cache_path(data_dir, UPSAMPLER_REPO)?;
    let canonical_repo = std::fs::canonicalize(&repo).ok()?;
    if !canonical_repo.starts_with(std::fs::canonicalize(huggingface_hub_cache_dir(data_dir)).ok()?)
        || !std::fs::canonicalize(root)
            .ok()?
            .starts_with(canonical_repo.join("snapshots"))
    {
        return None;
    }
    let files = resolved.receipt.get("resolvedFiles")?.as_array()?;
    for file in files {
        let file = file.as_str()?;
        let path = safe_join(root, file).ok()?;
        crate::flux3_snapshot_member(root, &path, false).ok()?;
    }
    for name in UPSAMPLER_REQUIRED_FILES.into_iter().chain(
        root.join(SYSTEM_PROMPTS_FILE)
            .exists()
            .then_some(SYSTEM_PROMPTS_FILE),
    ) {
        if !files.iter().any(|file| file.as_str() == Some(name)) {
            return None;
        }
        crate::flux3_snapshot_member(root, &root.join(name), false).ok()?;
    }
    // Both native LLM loaders discover *all* root safetensors, and optional sidecars such as
    // generation_config.json change inference behavior. Bind the complete discovered tree, not
    // an allowlist of required names. Download receipts and HF metadata live outside snapshots;
    // no hidden file or other snapshot member is exempt from this inventory comparison.
    fn consume_inventory(
        root: &Path,
        dir: &Path,
        inventory: &mut std::collections::HashSet<String>,
        visited: &mut std::collections::HashSet<PathBuf>,
    ) -> Option<()> {
        crate::flux3_snapshot_member(root, dir, true).ok()?;
        if !visited.insert(std::fs::canonicalize(dir).ok()?) {
            return None;
        }
        for entry in std::fs::read_dir(dir).ok()? {
            let path = entry.ok()?.path();
            if path.is_dir() {
                consume_inventory(root, &path, inventory, visited)?;
            } else {
                crate::flux3_snapshot_member(root, &path, false).ok()?;
                let relative = path.strip_prefix(root).ok()?.to_str()?.replace('\\', "/");
                if !path.is_file() || !inventory.remove(&relative) {
                    return None;
                }
            }
        }
        Some(())
    }
    let mut inventory = files
        .iter()
        .map(|file| file.as_str().map(str::to_owned))
        .collect::<Option<std::collections::HashSet<_>>>()?;
    if inventory.len() != files.len() {
        return None;
    }
    consume_inventory(
        root,
        root,
        &mut inventory,
        &mut std::collections::HashSet::new(),
    )?;
    inventory.is_empty().then(|| root.clone())
}

#[cfg(any(test, native_lane))]
pub(crate) fn huggingface_receipt_weights(
    data_dir: &Path,
    repo: &str,
    model_id: Option<&str>,
    variant: Option<&str>,
    repair: ProvenanceRepair,
) -> Option<ResolvedWeights> {
    huggingface_receipt_weights_with_revision(data_dir, repo, model_id, variant, None, repair)
}

pub(crate) use sceneworks_core::produced_artifacts::huggingface_receipt_weights_dir_at_revision;
#[cfg(any(test, native_lane))]
pub(crate) use sceneworks_core::produced_artifacts::{
    huggingface_receipt_weights_with_revision, ProvenanceRepair,
};

#[cfg(test)]
pub(crate) use sceneworks_core::produced_artifacts::{
    receipt_markers_read, reset_receipt_markers_read,
};

#[cfg(test)]
use sceneworks_core::hf_snapshot::{
    materialize_snapshot_hardlinks, resolve_huggingface_snapshot_dir,
};

/// Stamp an unstamped receipt in place and return the baseline that was established.
#[cfg(any(test, native_lane))]
fn establish_receipt_tree_stamp(
    marker: &Path,
    receipt: &Value,
    snapshot: &Path,
    files: &[&str],
    source: &str,
    verified_stamp: Option<&str>,
) -> WorkerResult<String> {
    sceneworks_core::produced_artifacts::establish_receipt_tree_stamp(
        marker,
        receipt,
        snapshot,
        files,
        source,
        verified_stamp,
    )
    .map_err(map_artifact_receipt_error)
}
