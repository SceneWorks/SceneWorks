//! Shared produced-artifact receipt attestation, download-receipt snapshot resolution, and
//! backend-neutral FLUX 3 bundle integrity checks.

use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::download_receipt::{
    resolved_files_tree_stamp, resolved_files_tree_stamp_matches, update_legacy_metadata_stamp,
    update_metadata_stamp,
};
use crate::file_lock::FileLock;
use crate::hf_home::{huggingface_repo_cache_path, model_source_library};
use crate::model_artifacts::artifact_selection::safe_download_dir;
use crate::model_artifacts::local_preference::redirect_source_library_path;
use crate::model_artifacts::{ArtifactIdentity, ArtifactProvenance};
use crate::verified_source_cache::VerifiedSourceCache;

pub const INSTALL_MARKER: &str = ".sceneworks-download-complete.json";

pub const ARTIFACT_PROVENANCE_MARKER: &str = ".sceneworks-artifact-provenance.json";
pub const ARTIFACT_PROVENANCE_LOCK: &str = ".sceneworks-artifact-provenance.lock";
pub const PRODUCED_ARTIFACT_MARKER: &str = ".sceneworks-produced-artifact.json";
pub const PRODUCED_ARTIFACT_LOCK: &str = ".sceneworks-produced-artifact.lock";

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ProducedArtifactReceipt {
    pub schema_version: u32,
    pub producer_job_id: String,
    pub source_artifact_id: String,
    pub output_model_id: String,
    pub content_sha256: String,
    pub tree_stamp: String,
}

#[derive(Debug)]
pub enum ArtifactReceiptError {
    Invalid(String),
    Io(std::io::Error),
    Json(serde_json::Error),
}

impl std::fmt::Display for ArtifactReceiptError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(detail) => formatter.write_str(detail),
            Self::Io(error) => write!(formatter, "{error}"),
            Self::Json(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for ArtifactReceiptError {}

impl From<std::io::Error> for ArtifactReceiptError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<serde_json::Error> for ArtifactReceiptError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

pub fn resolved_artifact_fingerprint(repository: &str, revision: &str, variant: &str) -> String {
    format!("{repository}@{revision}:{variant}")
}

pub fn supported_artifact_tier(tier: &str) -> Option<String> {
    matches!(tier, "q4" | "q8" | "nvfp4" | "bf16" | "fp32").then(|| tier.to_owned())
}

pub fn is_sha256_fingerprint(value: &str) -> bool {
    value.strip_prefix("sha256:").is_some_and(|digest| {
        digest.len() == 64
            && digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    })
}

pub fn receipt_tier(variant: &str) -> Option<String> {
    supported_artifact_tier(variant.rsplit('-').next().unwrap_or(variant))
}

pub fn artifact_files(root: &Path) -> Result<Vec<PathBuf>, ArtifactReceiptError> {
    fn visit(
        root: &Path,
        dir: &Path,
        active_dirs: &mut Vec<PathBuf>,
        files: &mut Vec<PathBuf>,
    ) -> Result<(), ArtifactReceiptError> {
        let canonical_dir = std::fs::canonicalize(dir)?;
        if active_dirs.contains(&canonical_dir) {
            return Ok(());
        }
        active_dirs.push(canonical_dir);
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let relative = path.strip_prefix(root).map_err(|_| {
                ArtifactReceiptError::Invalid(format!(
                    "artifact entry {} escaped {}",
                    path.display(),
                    root.display()
                ))
            })?;
            if relative == Path::new(ARTIFACT_PROVENANCE_MARKER)
                || relative == Path::new(ARTIFACT_PROVENANCE_LOCK)
                || relative == Path::new(PRODUCED_ARTIFACT_MARKER)
                || relative == Path::new(PRODUCED_ARTIFACT_LOCK)
            {
                continue;
            }
            let metadata = std::fs::symlink_metadata(&path)?;
            if metadata.file_type().is_dir() {
                visit(root, &path, active_dirs, files)?;
            } else {
                files.push(path.clone());
                if metadata.file_type().is_symlink() && std::fs::metadata(&path)?.is_dir() {
                    visit(root, &path, active_dirs, files)?;
                }
            }
        }
        active_dirs.pop();
        Ok(())
    }

    let mut files = Vec::new();
    visit(root, root, &mut Vec::new(), &mut files)?;
    files.sort_by(|left, right| {
        left.strip_prefix(root)
            .unwrap_or(left)
            .cmp(right.strip_prefix(root).unwrap_or(right))
    });
    Ok(files)
}

pub fn artifact_tree_stamp(root: &Path) -> Result<String, ArtifactReceiptError> {
    artifact_tree_stamp_format(root, false)
}

pub fn artifact_tree_stamp_format(
    root: &Path,
    legacy: bool,
) -> Result<String, ArtifactReceiptError> {
    let update = if legacy {
        update_legacy_metadata_stamp
    } else {
        update_metadata_stamp
    };
    let mut digest = Sha256::new();
    for path in artifact_files(root)? {
        let relative = path.strip_prefix(root).map_err(|_| {
            ArtifactReceiptError::Invalid(format!(
                "artifact entry {} escaped {}",
                path.display(),
                root.display()
            ))
        })?;
        let metadata = std::fs::symlink_metadata(&path)?;
        digest.update(relative.to_string_lossy().as_bytes());
        digest.update([0]);
        update(&mut digest, &metadata);
        if metadata.file_type().is_symlink() {
            digest.update(std::fs::read_link(&path)?.to_string_lossy().as_bytes());
            digest.update(b"followed-target");
            update(&mut digest, &std::fs::metadata(&path)?);
        }
        digest.update([0xff]);
    }
    Ok(format!("sha256:{:x}", digest.finalize()))
}

pub fn artifact_content_fingerprint(root: &Path) -> Result<String, ArtifactReceiptError> {
    let mut digest = Sha256::new();
    for path in artifact_files(root)? {
        let relative = path.strip_prefix(root).map_err(|_| {
            ArtifactReceiptError::Invalid(format!(
                "artifact entry {} escaped {}",
                path.display(),
                root.display()
            ))
        })?;
        let metadata = std::fs::symlink_metadata(&path)?;
        digest.update(relative.to_string_lossy().as_bytes());
        digest.update([0]);
        if metadata.file_type().is_symlink() {
            digest.update(std::fs::read_link(&path)?.to_string_lossy().as_bytes());
            if std::fs::metadata(&path)?.is_file() {
                crate::hashing::update_sha256(std::fs::File::open(&path)?, &mut digest)?;
            }
        } else if metadata.is_file() {
            crate::hashing::update_sha256(std::fs::File::open(&path)?, &mut digest)?;
        }
        digest.update([0xff]);
    }
    Ok(format!("sha256:{:x}", digest.finalize()))
}

/// Stamp a completed local derivative before its job reports success or its catalog entry is
/// published. The exact output bytes and producer identity travel together in one atomic marker.
pub fn write_produced_artifact_receipt(
    root: &Path,
    producer_job_id: &str,
    source_artifact_id: &str,
    output_model_id: &str,
) -> Result<ProducedArtifactReceipt, ArtifactReceiptError> {
    if [producer_job_id, source_artifact_id, output_model_id]
        .iter()
        .any(|value| value.trim().is_empty())
    {
        return Err(ArtifactReceiptError::Invalid(
            "produced artifact identity requires job, source artifact, and output model".to_owned(),
        ));
    }
    let _lock = FileLock::open_exclusive(&root.join(PRODUCED_ARTIFACT_LOCK))?;
    let receipt = ProducedArtifactReceipt {
        schema_version: 1,
        producer_job_id: producer_job_id.to_owned(),
        source_artifact_id: source_artifact_id.to_owned(),
        output_model_id: output_model_id.to_owned(),
        content_sha256: artifact_content_fingerprint(root)?,
        tree_stamp: artifact_tree_stamp(root)?,
    };
    crate::fsutil::write_atomic(
        &root.join(PRODUCED_ARTIFACT_MARKER),
        &serde_json::to_vec_pretty(&receipt)?,
    )?;
    Ok(receipt)
}

fn produced_content_fingerprint(
    cache: &VerifiedSourceCache,
    root: &Path,
    expected: &str,
) -> Result<String, ArtifactReceiptError> {
    let (fingerprint, _verification) = cache.tree_fingerprint(
        root,
        || artifact_files(root),
        || artifact_content_fingerprint(root),
        |fingerprint| fingerprint == expected,
    )?;
    Ok(fingerprint)
}

/// Admit a local derivative only while its complete bytes still match the producer's receipt.
pub fn verify_produced_artifact_receipt(
    cache: &VerifiedSourceCache,
    root: &Path,
    producer_job_id: &str,
    source_artifact_id: &str,
    output_model_id: &str,
) -> Result<ProducedArtifactReceipt, ArtifactReceiptError> {
    let _lock = FileLock::open_exclusive(&root.join(PRODUCED_ARTIFACT_LOCK))?;
    let marker = root.join(PRODUCED_ARTIFACT_MARKER);
    let receipt: ProducedArtifactReceipt = serde_json::from_slice(&std::fs::read(&marker)?)
        .map_err(|error| {
            ArtifactReceiptError::Invalid(format!(
                "invalid produced artifact receipt at {}: {error}",
                marker.display()
            ))
        })?;
    if receipt.schema_version != 1
        || receipt.producer_job_id != producer_job_id
        || receipt.source_artifact_id != source_artifact_id
        || receipt.output_model_id != output_model_id
        || !is_sha256_fingerprint(&receipt.content_sha256)
        || receipt.tree_stamp != artifact_tree_stamp(root)?
        || receipt.content_sha256
            != produced_content_fingerprint(cache, root, &receipt.content_sha256)?
    {
        return Err(ArtifactReceiptError::Invalid(format!(
            "produced artifact receipt does not match {}",
            root.display()
        )));
    }
    Ok(receipt)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProvenanceRepair {
    Allow,
    Skip,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedWeights {
    pub path: PathBuf,
    pub provenance: Option<ArtifactProvenance>,
    pub receipt: Value,
    pub marker: PathBuf,
    pub snapshot: PathBuf,
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static RECEIPT_MARKERS_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(any(test, feature = "test-support"))]
pub fn reset_receipt_markers_read() {
    RECEIPT_MARKERS_READ.with(|count| count.set(0));
}

#[cfg(any(test, feature = "test-support"))]
pub fn receipt_markers_read() -> usize {
    RECEIPT_MARKERS_READ.with(std::cell::Cell::get)
}

fn trimmed_string(value: Option<&Value>) -> Option<&str> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
}

pub fn establish_receipt_tree_stamp(
    marker: &Path,
    receipt: &Value,
    snapshot: &Path,
    files: &[&str],
    source: &str,
    verified_stamp: Option<&str>,
) -> Result<String, ArtifactReceiptError> {
    let _receipt_lock = crate::download_receipt::lock(
        marker
            .parent()
            .ok_or_else(|| ArtifactReceiptError::Invalid("receipt has no parent".to_owned()))?,
    )?;
    let stamp = resolved_files_tree_stamp(snapshot, files)?;
    if verified_stamp.is_some_and(|verified| verified != stamp) {
        return Err(ArtifactReceiptError::Invalid(
            "artifact changed during content verification".to_owned(),
        ));
    }
    if source == "verified-legacy-metadata" {
        let matches = receipt
            .get("artifactTreeStamp")
            .and_then(Value::as_str)
            .is_some_and(|expected| {
                resolved_files_tree_stamp_matches(snapshot, files, expected).unwrap_or(false)
            });
        if !matches || resolved_files_tree_stamp(snapshot, files)? != stamp {
            return Err(ArtifactReceiptError::Invalid(
                "artifact changed since its legacy baseline was verified".to_owned(),
            ));
        }
    }
    let revision = snapshot
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            ArtifactReceiptError::Invalid(format!(
                "unreadable snapshot name {}",
                snapshot.display()
            ))
        })?;
    let identity = |candidate: &Value| {
        candidate.get("repo") == receipt.get("repo")
            && candidate.get("modelId") == receipt.get("modelId")
            && candidate.get("variant") == receipt.get("variant")
    };
    let patch = |entry: &mut Value| {
        let Some(object) = entry.as_object_mut() else {
            return;
        };
        object.insert("artifactTreeStamp".to_owned(), Value::String(stamp.clone()));
        object.insert(
            "artifactTreeStampSource".to_owned(),
            Value::String(source.to_owned()),
        );
        if object.get("snapshotRevision").is_none_or(|value| {
            value.is_null()
                || value
                    .as_str()
                    .is_some_and(|revision| revision.trim().is_empty())
        }) {
            object.insert(
                "snapshotRevision".to_owned(),
                Value::String(revision.to_owned()),
            );
        }
    };

    let mut top = serde_json::from_slice::<Value>(&std::fs::read(marker)?).map_err(|error| {
        ArtifactReceiptError::Invalid(format!(
            "invalid install receipt at {}: {error}",
            marker.display()
        ))
    })?;
    let current = top
        .get("receipts")
        .and_then(Value::as_array)
        .map(|entries| entries.iter().collect::<Vec<_>>())
        .unwrap_or_else(|| vec![&top]);
    if !current.iter().any(|entry| identity(entry))
        || current.iter().filter(|entry| identity(entry)).any(|entry| {
            [
                "schemaVersion",
                "resolvedFiles",
                "snapshotRevision",
                "artifactTreeStamp",
            ]
            .iter()
            .any(|key| entry.get(*key) != receipt.get(*key))
        })
    {
        return Err(ArtifactReceiptError::Invalid(
            "install receipt changed during provenance repair".to_owned(),
        ));
    }
    if identity(&top) {
        patch(&mut top);
    }
    if let Some(entries) = top.get_mut("receipts").and_then(Value::as_array_mut) {
        for entry in entries.iter_mut().filter(|entry| identity(entry)) {
            patch(entry);
        }
    }
    crate::download_receipt::write(marker, &top)?;
    Ok(stamp)
}

fn receipt_weights_dir_from_marker(
    data_dir: &Path,
    marker: &Path,
    repo: &str,
    model_id: Option<&str>,
    variant: Option<&str>,
    required_revision: Option<&str>,
    repair: ProvenanceRepair,
) -> Option<ResolvedWeights> {
    #[cfg(any(test, feature = "test-support"))]
    RECEIPT_MARKERS_READ.with(|count| count.set(count.get() + 1));
    let bytes = std::fs::read(marker).ok()?;
    let top = serde_json::from_slice::<Value>(&bytes).ok()?;
    let receipts = top
        .get("receipts")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_else(|| vec![top]);
    for receipt in receipts {
        if receipt.get("repo").and_then(Value::as_str) != Some(repo) {
            continue;
        }
        if let Some(revision) = required_revision {
            if receipt.get("schemaVersion").and_then(Value::as_u64) != Some(2)
                || receipt.get("modelId").and_then(Value::as_str) != model_id
                || receipt.get("variant").and_then(Value::as_str)
                    != Some(variant.unwrap_or("default"))
                || receipt.get("snapshotRevision").and_then(Value::as_str) != Some(revision)
            {
                continue;
            }
        }
        if let Some(model_id) = model_id {
            if receipt
                .get("modelId")
                .and_then(Value::as_str)
                .is_some_and(|id| id != model_id)
            {
                continue;
            }
        }
        if let Some(variant) = variant {
            if receipt.get("variant").and_then(Value::as_str) != Some(variant) {
                continue;
            }
        }
        let Some(files) = receipt
            .get("resolvedFiles")
            .and_then(Value::as_array)
            .and_then(|files| files.iter().map(Value::as_str).collect::<Option<Vec<_>>>())
        else {
            continue;
        };
        if files.is_empty() {
            continue;
        }
        let repo_dir = huggingface_repo_cache_path(data_dir, repo)?;
        let snapshots = repo_dir.join("snapshots");
        let snapshot_entries = std::fs::read_dir(&snapshots).ok()?;
        let recorded_revision = trimmed_string(receipt.get("snapshotRevision"));
        let matching = snapshot_entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|snapshot| {
                snapshot.is_dir() && files.iter().all(|file| snapshot.join(file).is_file())
            })
            .filter(|snapshot| {
                recorded_revision.is_none_or(|revision| {
                    snapshot.file_name().and_then(|name| name.to_str()) == Some(revision)
                })
            })
            .collect::<Vec<_>>();
        if recorded_revision.is_none() && matching.len() != 1 {
            continue;
        }
        if let Some(snapshot) = matching.into_iter().next() {
            let receipt_tree_stamp = receipt
                .get("artifactTreeStamp")
                .and_then(Value::as_str)
                .filter(|stamp| is_sha256_fingerprint(stamp));
            let tree_stamp_matches = match receipt_tree_stamp {
                Some(expected) => {
                    resolved_files_tree_stamp_matches(&snapshot, &files, expected).unwrap_or(false)
                }
                None if repair == ProvenanceRepair::Allow => {
                    match establish_receipt_tree_stamp(
                        marker, &receipt, &snapshot, &files, "repair", None,
                    ) {
                        Ok(stamp) => {
                            tracing::info!(
                                event = "artifact_tree_stamp_repaired",
                                repo,
                                marker = %marker.display(),
                                snapshot = %snapshot.display(),
                                stamp,
                                "established a tree-stamp baseline for a previously unstamped install"
                            );
                            true
                        }
                        Err(error) => {
                            tracing::warn!(
                                event = "artifact_tree_stamp_repair_failed",
                                repo,
                                marker = %marker.display(),
                                error = %error,
                                "left the install unproven; it stays on the legacy selector"
                            );
                            false
                        }
                    }
                }
                None => false,
            };
            if let Some(variant) = receipt.get("variant").and_then(Value::as_str) {
                let tier = snapshot.join(variant);
                let prefix = format!("{variant}/");
                if files.iter().all(|file| file.starts_with(&prefix)) && tier.is_dir() {
                    let revision = snapshot.file_name()?.to_str()?.to_owned();
                    let variant = variant.to_owned();
                    return Some(ResolvedWeights {
                        receipt: receipt.clone(),
                        marker: marker.to_path_buf(),
                        snapshot: snapshot.clone(),
                        path: tier,
                        provenance: tree_stamp_matches.then(|| ArtifactProvenance {
                            identity: ArtifactIdentity {
                                repository: repo.to_owned(),
                                revision: revision.clone(),
                                variant: variant.clone(),
                                fingerprint: resolved_artifact_fingerprint(
                                    repo, &revision, &variant,
                                ),
                            },
                            fixed_artifact_tier: receipt_tier(&variant).or_else(|| {
                                receipt
                                    .get("resolvedTier")
                                    .and_then(Value::as_str)
                                    .and_then(supported_artifact_tier)
                            }),
                        }),
                    });
                }
            }
            let revision = snapshot.file_name()?.to_str()?.to_owned();
            let variant = receipt
                .get("variant")
                .and_then(Value::as_str)
                .unwrap_or("default")
                .to_owned();
            return Some(ResolvedWeights {
                receipt: receipt.clone(),
                marker: marker.to_path_buf(),
                snapshot: snapshot.clone(),
                path: snapshot,
                provenance: tree_stamp_matches.then(|| ArtifactProvenance {
                    identity: ArtifactIdentity {
                        repository: repo.to_owned(),
                        revision: revision.clone(),
                        variant: variant.clone(),
                        fingerprint: resolved_artifact_fingerprint(repo, &revision, &variant),
                    },
                    fixed_artifact_tier: receipt
                        .get("resolvedTier")
                        .and_then(Value::as_str)
                        .and_then(supported_artifact_tier)
                        .or_else(|| receipt_tier(&variant)),
                }),
            });
        }
    }
    None
}

pub fn huggingface_receipt_weights_with_revision(
    data_dir: &Path,
    repo: &str,
    model_id: Option<&str>,
    variant: Option<&str>,
    required_revision: Option<&str>,
    repair: ProvenanceRepair,
) -> Option<ResolvedWeights> {
    let models_dir = data_dir.join("models");
    let repo_marker = models_dir
        .join(safe_download_dir(repo))
        .join(INSTALL_MARKER);
    let mut targeted = vec![repo_marker];
    if let Some(model_id) = model_id {
        targeted.push(
            models_dir
                .join(safe_download_dir(model_id))
                .join(INSTALL_MARKER),
        );
    }
    targeted.dedup();

    for marker in &targeted {
        if let Some(weights_dir) = receipt_weights_dir_from_marker(
            data_dir,
            marker,
            repo,
            model_id,
            variant,
            required_revision,
            repair,
        ) {
            return Some(weights_dir);
        }
    }

    let entries = std::fs::read_dir(&models_dir).ok()?;
    for marker in entries
        .flatten()
        .map(|entry| entry.path().join(INSTALL_MARKER))
        .filter(|marker| !targeted.contains(marker))
    {
        if let Some(weights_dir) = receipt_weights_dir_from_marker(
            data_dir,
            &marker,
            repo,
            model_id,
            variant,
            required_revision,
            repair,
        ) {
            return Some(weights_dir);
        }
    }
    None
}

pub fn huggingface_receipt_weights_dir_at_revision(
    data_dir: &Path,
    repo: &str,
    revision: &str,
    model_id: Option<&str>,
    variant: Option<&str>,
) -> Option<PathBuf> {
    let resolved = huggingface_receipt_weights_with_revision(
        data_dir,
        repo,
        model_id,
        variant,
        Some(revision),
        ProvenanceRepair::Allow,
    )?;
    let identity = &resolved.provenance.as_ref()?.identity;
    if identity.repository != repo || identity.revision != revision {
        return None;
    }
    let library = model_source_library(data_dir);
    Some(redirect_source_library_path(library.root(), &resolved.path).unwrap_or(resolved.path))
}

/// Resolve the same trusted receipt-backed immutable snapshot used by native generation.
pub fn flux3_receipted_snapshot(
    data_dir: &Path,
    repo: &str,
    revision: &str,
    model: &str,
) -> Option<PathBuf> {
    ["bf16", "default", "fp8r", "nvfp4"]
        .into_iter()
        .find_map(|variant| {
            huggingface_receipt_weights_dir_at_revision(
                data_dir,
                repo,
                revision,
                Some(model),
                Some(variant),
            )
        })
}

/// Check one snapshot member by its canonical path.
pub fn flux3_snapshot_member(root: &Path, path: &Path, directory: bool) -> Result<(), String> {
    let canonical_root = std::fs::canonicalize(root).map_err(|e| e.to_string())?;
    let target = std::fs::canonicalize(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let allowed = if directory {
        target.starts_with(&canonical_root)
    } else {
        gen_core::safetensors_shards::snapshot_shard_roots(root)
            .map_err(|e| e.to_string())?
            .iter()
            .any(|allowed| target.starts_with(allowed))
    };
    if allowed {
        Ok(())
    } else {
        Err(format!(
            "{} resolves outside the pinned snapshot (or its own blob store): {}",
            path.display(),
            target.display()
        ))
    }
}

/// Validate the canonical FLUX 3 runtime payload independently of download selectors.
pub fn flux3_runtime_bundle_check(package_dir: &Path, model_id: &str) -> Result<(), String> {
    let resources = gen_core_flux3::GenerationResources {
        package_dir: package_dir.to_path_buf(),
        text_encoder_dir: package_dir.join(gen_core_flux3::TEXT_ENCODER_COMPONENT),
        autoencoder_file: package_dir.join("ae.safetensors"),
    };
    resources
        .check(model_id)
        .map_err(|error| error.to_string())?;
    let roots = gen_core::safetensors_shards::snapshot_shard_roots(&resources.text_encoder_dir)
        .map_err(|error| error.to_string())?;
    gen_core::safetensors_shards::resolve_safetensors_shards(
        &resources.text_encoder_dir,
        "model",
        &roots,
    )
    .map_err(|error| error.to_string())?;
    Ok(())
}

/// Validate the runtime resources for a publisher FLUX 3 tier contained in a whole snapshot.
pub fn flux3_runtime_tier_bundle_check(root: &Path, tier: &str, model: &str) -> Result<(), String> {
    if !matches!(tier, "fp8r" | "nvfp4") {
        return flux3_runtime_bundle_check(root, model);
    }
    let package = root.join("variants").join(tier);
    flux3_snapshot_member(root, &package, true)?;
    for name in ["config.json", "model.safetensors"] {
        flux3_snapshot_member(root, &package.join(name), false)?;
    }
    let config = gen_core_flux3::resolve_checkpoint(&package).map_err(|e| e.to_string())?;
    let storage = gen_core_flux3::artifacts::NativeDitStorage::from_package(&package)
        .map_err(|e| e.to_string())?;
    if storage.key().map_err(|e| e.to_string())? != tier {
        return Err(format!(
            "{} is not the selected {tier} package",
            package.display()
        ));
    }
    let te = root.join(&config.text_encoder.path);
    let ae = root.join(&config.vae.path);
    flux3_snapshot_member(root, &te, true)?;
    flux3_snapshot_member(root, &ae, false)?;
    let spec = gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(package))
        .with_component(
            gen_core_flux3::TEXT_ENCODER_COMPONENT,
            gen_core::WeightsSource::Dir(te),
        )
        .with_component(
            gen_core_flux3::AUTOENCODER_COMPONENT,
            gen_core::WeightsSource::File(ae),
        );
    gen_core_flux3::GenerationResources::from_spec(&spec, &config, model)
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Check the complete inventory of a locally converted FLUX 3 package.
pub fn flux3_converted_bundle_check(root: &Path, package: &Path) -> Result<(), String> {
    use gen_core_flux3::conversion::ComponentRole;
    let config = gen_core_flux3::resolve_checkpoint(package).map_err(|e| e.to_string())?;
    let receipt =
        gen_core_flux3::conversion::open_conversion(package).map_err(|e| e.to_string())?;
    let te = root.join(&config.text_encoder.path);
    let ae = root.join(&config.vae.path);
    flux3_snapshot_member(root, &te, true)?;
    flux3_snapshot_member(root, &ae, false)?;
    let prefix = format!("{}/", config.text_encoder.path);
    receipt
        .verify_external_with(|role, path| match role {
            ComponentRole::TextEncoder => path
                .strip_prefix(&prefix)
                .map(|rest| te.join(rest))
                .ok_or_else(|| {
                    gen_core::Error::Unsupported(format!("unrecognized encoder path {path}"))
                }),
            ComponentRole::Autoencoder if path == config.vae.path => Ok(ae.clone()),
            other => Err(gen_core::Error::Unsupported(format!(
                "unexpected external {other:?}: {path}"
            ))),
        })
        .map_err(|e| e.to_string())?;
    let roots =
        gen_core::safetensors_shards::snapshot_shard_roots(&te).map_err(|e| e.to_string())?;
    gen_core::safetensors_shards::resolve_safetensors_shards(&te, "model", &roots)
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Resolve and verify the catalog-pinned local derivation directory for one FLUX 3 tier on
/// `platform` (`SW-7065` / `LANE-6`, `SW-7436` / `OPT-9`).
pub fn flux3_derived_tier_dir(
    data_dir: &Path,
    manifest_entry: &crate::contracts::JsonObject,
    tier: crate::image_request::Flux3Tier,
    platform: &str,
) -> Result<PathBuf, String> {
    let model_id = manifest_entry
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("flux3_klein");
    verified_derived_tier_dir(
        data_dir,
        manifest_entry.get("downloads"),
        model_id,
        tier.key(),
        platform,
    )
}

/// Return a locally derived tier only if its installed identity matches the selected catalog row.
pub fn verified_derived_tier_dir(
    data_dir: &Path,
    downloads: Option<&Value>,
    model_id: &str,
    tier: &str,
    platform: &str,
) -> Result<PathBuf, String> {
    use crate::model_artifacts::artifact_selection::{
        derived_snapshot_state, local_derivation, local_derivation_snapshot_dir,
        DerivedSnapshotState,
    };

    let rows: Vec<&Value> = downloads
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|row| {
            row.get("variant").and_then(Value::as_str) == Some(tier)
                && row.get("localDerivation").is_some()
                && row
                    .get("platforms")
                    .and_then(Value::as_array)
                    .is_none_or(|platforms| platforms.iter().any(|p| p.as_str() == Some(platform)))
        })
        .collect();
    let [row] = rows.as_slice() else {
        if rows.is_empty() && model_id == "flux3_klein_base" {
            return Err(format!(
                "{model_id}: the {} package is unavailable without verified base conversion \
                 output size and SHA-256 catalog pins. \
                 Distilled pins and dense fallback are not accepted.",
                tier
            ));
        }
        return Err(format!(
            "{model_id}: the catalog declares {} {} derivations for {platform}; exactly one \
             is required",
            rows.len(),
            tier
        ));
    };
    let derivation = local_derivation(row)
        .ok_or_else(|| format!("{model_id}: the {} derivation row is malformed", tier))?;
    let dir = local_derivation_snapshot_dir(data_dir, model_id, tier, &derivation)
        .ok_or_else(|| format!("{model_id}: the {} derivation names no plain path", tier))?;
    match derived_snapshot_state(&dir, &derivation) {
        DerivedSnapshotState::Verified => Ok(dir),
        DerivedSnapshotState::Absent => Err(format!(
            "{model_id}: the {} package is not installed; install the {} tier (it is \
             converted on this machine from the pinned original)",
            tier, tier
        )),
        DerivedSnapshotState::Invalid(why) => Err(format!(
            "{model_id}: the installed {} package does not match its pinned conversion \
             ({why}); reinstall the {} tier",
            tier, tier
        )),
    }
}

/// Existence- and containment-check one non-dense FLUX 3 package: `config.json` declares the
/// tier's quantization marker, `model.safetensors` is present, and the encoder / autoencoder its
/// config names resolve INSIDE the snapshot. Returns `(package, text encoder, autoencoder)`.
pub fn resolve_flux3_package(
    tier: crate::image_request::Flux3Tier,
    snapshot_root: &Path,
    package_dir: &Path,
) -> Result<(PathBuf, PathBuf, PathBuf), String> {
    let is_plain_relative = |path: &str| {
        let path = Path::new(path);
        !path.as_os_str().is_empty()
            && path
                .components()
                .all(|component| matches!(component, std::path::Component::Normal(_)))
    };
    let incomplete = |what: &str, path: &Path| {
        format!(
            "flux3_klein: the {} package is incomplete — {what} {} is missing; reinstall the \
             tier (it is never substituted by another)",
            tier.key(),
            path.display()
        )
    };
    let canonical =
        |path: &Path, what: &str| std::fs::canonicalize(path).map_err(|_| incomplete(what, path));
    let root = canonical(snapshot_root, "the pinned snapshot")?;
    let package = canonical(package_dir, "the package directory")?;
    if tier.is_publisher_variant() && !package.starts_with(&root) {
        return Err(format!(
            "flux3_klein: the {} package {} resolves outside the pinned snapshot ({}); a \
             linked package directory is refused",
            tier.key(),
            package_dir.display(),
            package.display()
        ));
    }
    for name in ["config.json", "model.safetensors"] {
        let allowed_root = if tier.is_publisher_variant() {
            snapshot_root
        } else {
            package_dir
        };
        flux3_snapshot_member(allowed_root, &package.join(name), false)?;
    }
    let config_path = package.join("config.json");
    if !config_path.is_file() {
        return Err(incomplete("the package config", &config_path));
    }
    let weights = package.join("model.safetensors");
    if !weights.is_file() {
        return Err(incomplete("the transformer", &weights));
    }
    let config: Value = std::fs::read(&config_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .ok_or_else(|| {
            format!(
                "flux3_klein: the {} package config {} is not readable JSON",
                tier.key(),
                config_path.display()
            )
        })?;
    let marker = config.get("quantization");
    let marker_ok = if tier.is_publisher_variant() {
        marker.and_then(Value::as_str) == Some(tier.key())
    } else {
        marker.is_some_and(Value::is_object)
    };
    if !marker_ok {
        return Err(format!(
            "flux3_klein: {} declares quantization {marker:?}, which is not the {} package",
            config_path.display(),
            tier.key()
        ));
    }
    let relative = |section: &str| -> Result<PathBuf, String> {
        config
            .get(section)
            .and_then(|section| section.get("path"))
            .and_then(Value::as_str)
            .filter(|path| is_plain_relative(path))
            .map(|path| root.join(path))
            .ok_or_else(|| {
                format!(
                    "flux3_klein: {} has no repository-relative {section}.path",
                    config_path.display()
                )
            })
    };
    let text_encoder = relative("text_encoder")?;
    if !text_encoder.is_dir() {
        return Err(incomplete("the bundled text encoder", &text_encoder));
    }
    if !canonical(&text_encoder, "the bundled text encoder")?.starts_with(&root) {
        return Err(format!(
            "flux3_klein: the text encoder {} resolves outside the pinned snapshot",
            text_encoder.display()
        ));
    }
    let autoencoder = relative("vae")?;
    if !autoencoder.is_file() {
        return Err(incomplete("the autoencoder", &autoencoder));
    }
    flux3_snapshot_member(snapshot_root, &autoencoder, false)?;
    Ok((package, text_encoder, autoencoder))
}

/// Resolve a verified locally-derived FLUX.3 Base packed (`q4`/`q8`) package for explicit user
/// opt-in QLoRA training (`SW-7436` / `OPT-9`, `SW-7065` / `LANE-6`) on `os`.
///
/// Requires both the receipt-backed pinned publisher snapshot (which supplies the external
/// `text_encoder` and `autoencoder` components) and the catalog-pinned derived package verified
/// through [`flux3_derived_tier_dir`] + [`resolve_flux3_package`].
pub fn flux3_training_derived_tier_dir(data_dir: &Path, tier: &str, os: &str) -> Option<PathBuf> {
    use crate::image_request::Flux3Tier;
    use crate::training::flux3::{BASE_ID, BASE_REPO, BASE_REVISION};
    let flux3_tier = match tier {
        "q4" => Flux3Tier::Q4,
        "q8" => Flux3Tier::Q8,
        _ => return None,
    };
    let publisher = flux3_receipted_snapshot(data_dir, BASE_REPO, BASE_REVISION, BASE_ID)?;
    flux3_runtime_bundle_check(&publisher, BASE_ID).ok()?;
    let entry = crate::builtin_manifests::builtin_model_entry(BASE_ID)?;
    let derived_dir = flux3_derived_tier_dir(data_dir, entry, flux3_tier, os).ok()?;
    let (package_dir, _, _) = resolve_flux3_package(flux3_tier, &publisher, &derived_dir).ok()?;
    Some(package_dir)
}
