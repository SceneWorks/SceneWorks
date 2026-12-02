//! SW-6062 — a RefMod creation's portable model binding, from the API route to the worker's source
//! guard. RefMod extraction encodes with the MiniMax-H3 video VAE alone (E2), so admission must
//! freeze only that component, pinned to the catalog's revision and to the bytes on this host, and
//! the worker's pre-loader guard must accept that binding and hand the job the VAE it verified.
//! No model is loaded: the guard hashes small staged files.
use super::*;
use sceneworks_core::model_artifacts::portable_binding::{
    PortableArtifactFile, PortableJobBinding, PortableSourceIdentity,
};
use sceneworks_core::model_artifacts::ArtifactMemberRole;
use sha2::{Digest, Sha256};

/// The H3 video VAE identity the catalog pins for RefMod creation.
fn catalog_vae() -> sceneworks_core::refmod::RefModVaeIdentity {
    let manifest =
        sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
    let entry = manifest["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == sceneworks_core::refmod::REFMOD_MODEL_ID)
        .expect("the RefMod catalog entry is a builtin");
    sceneworks_core::refmod::refmod_vae_identity_from_manifest_entry(entry)
        .expect("the catalog declares the H3 video VAE")
}

/// Stage the VAE's files in the host's Hugging Face cache and return the snapshot root with the
/// frozen file identities (sorted by path) of those bytes.
fn stage_vae(
    data_dir: &std::path::Path,
    vae: &sceneworks_core::refmod::RefModVaeIdentity,
) -> (std::path::PathBuf, Vec<PortableArtifactFile>) {
    let safe = sceneworks_core::hf_home::safe_repo_dir_name(&vae.repo).unwrap();
    let snapshot = sceneworks_core::hf_home::model_source_library(data_dir)
        .root()
        .join(format!("models--{safe}"))
        .join("snapshots")
        .join(&vae.revision);
    let files: [(&str, &[u8]); 2] = [
        ("vae/config.json", b"{\"_class_name\": \"fixture\"}"),
        ("vae/diffusion_pytorch_model.safetensors", b"vae weights"),
    ];
    let mut frozen = Vec::new();
    for (relative, bytes) in files {
        let path = snapshot.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
        frozen.push(PortableArtifactFile {
            relative_path: std::path::PathBuf::from(relative),
            size_bytes: bytes.len() as u64,
            sha256: format!("sha256:{:x}", Sha256::digest(bytes)),
        });
    }
    (snapshot, frozen)
}

/// The stored job and its persisted portable binding.
fn stored(fixture: &Fixture, job_id: &str) -> (JobSnapshot, PortableJobBinding) {
    let job = fixture.state.jobs_store.get_job(job_id).expect("job");
    let binding = fixture
        .state
        .jobs_store
        .portable_model_binding(job_id)
        .expect("binding reads")
        .expect("a RefMod creation is bound");
    (
        job,
        serde_json::from_value(binding).expect("binding parses"),
    )
}

/// Every route binds the VAE alone: one model, one primary member at the catalog's revision whose
/// files are exactly the staged VAE bytes. No DiT, text encoder, tokenizer or audio VAE.
fn assert_binds_the_vae_alone(
    binding: &PortableJobBinding,
    vae: &sceneworks_core::refmod::RefModVaeIdentity,
    files: &[PortableArtifactFile],
) {
    assert!(!binding.routes.is_empty(), "the job is bound");
    for (key, route) in &binding.routes {
        assert_eq!(route.models.len(), 1, "{key}: one model carrier");
        let model = &route.models[0];
        assert_eq!(model.model_id, sceneworks_core::refmod::REFMOD_MODEL_ID);
        assert_eq!(
            model.members.len(),
            1,
            "{key}: RefMod creation binds only the H3 video VAE, not {:?}",
            model
                .members
                .iter()
                .flat_map(|member| &member.files)
                .map(|file| file.relative_path.display().to_string())
                .collect::<Vec<_>>()
        );
        let member = &model.members[0];
        assert_eq!(member.role, ArtifactMemberRole::Primary, "{key}");
        let PortableSourceIdentity::Revision { identity } = &member.source else {
            panic!("{key}: the VAE is a pinned revision");
        };
        assert_eq!(identity.repository, vae.repo, "{key}");
        assert_eq!(identity.revision, vae.revision, "{key}");
        assert_eq!(
            member.files, files,
            "{key}: the frozen digests are the host's bytes"
        );
    }
}

/// The worker claims the job and runs the same pre-loader source guard as `run_utility_job` over
/// its route, then resolves the VAE root the extraction opens: it must be the staged snapshot the
/// guard verified. With `tamper`, one VAE byte changes first and the guard must refuse the job.
/// A worker built without a native lane (MLX on macOS, or Candle) serves no RefMod route, so
/// there is nothing to judge there.
fn assert_worker_opens_the_verified_vae(
    fixture: &Fixture,
    job: &JobSnapshot,
    binding: &PortableJobBinding,
    snapshot: &std::path::Path,
    tamper: bool,
) {
    #[cfg(any(target_os = "macos", feature = "backend-candle"))]
    {
        let mut worker = crate::tests::support::test_worker_settings(
            "http://127.0.0.1:9".to_owned(),
            &fixture.state.settings,
        );
        worker.gpu_id = if cfg!(target_os = "macos") {
            "mlx".to_owned()
        } else {
            "0".to_owned()
        };
        let guarded =
            || sceneworks_worker::test_support::ref_mod_guarded_vae_root(&worker, job, binding);
        let root = guarded().expect("the worker's source guard accepts the RefMod binding");
        assert_eq!(
            std::fs::canonicalize(&root).unwrap(),
            std::fs::canonicalize(snapshot).unwrap(),
            "the extraction opens the VAE snapshot the guard verified"
        );
        if tamper {
            let weights = snapshot.join("vae/diffusion_pytorch_model.safetensors");
            let original = std::fs::read(&weights).unwrap();
            std::fs::write(&weights, b"tampered!!!").unwrap();
            assert!(
                guarded().is_err(),
                "the guard refuses VAE bytes that differ from the admitted digests"
            );
            std::fs::write(&weights, original).unwrap();
        }
    }
    #[cfg(not(any(target_os = "macos", feature = "backend-candle")))]
    let _ = (fixture, job, binding, snapshot, tamper);
}

/// Stage the catalog VAE on this host and make admission read its pinned metadata: the staged
/// bytes for the VAE's `vae/*` row, and placeholder files for any other row (which a RefMod
/// creation must not select).
fn install_vae(
    fixture: &Fixture,
) -> (
    sceneworks_core::refmod::RefModVaeIdentity,
    std::path::PathBuf,
    Vec<PortableArtifactFile>,
) {
    let vae = catalog_vae();
    let (snapshot, files) = stage_vae(&fixture.state.settings.data_dir, &vae);
    let vae_files = files.clone();
    let vae_identity = vae.clone();
    *fixture.state.test_hooks.pinned_metadata_override.lock() =
        Some(Arc::new(move |repo, revision, selectors: &[String]| {
            if repo == vae_identity.repo
                && revision == vae_identity.revision
                && selectors == ["vae/*"]
            {
                return vae_files.clone();
            }
            selectors
                .iter()
                .map(|selector| PortableArtifactFile {
                    relative_path: std::path::PathBuf::from(
                        selector.replace('*', "fixture.safetensors"),
                    ),
                    size_bytes: 1,
                    sha256: format!("sha256:{}", "a".repeat(64)),
                })
                .collect()
        }));
    (vae, snapshot, files)
}

#[tokio::test]
async fn ref_mod_creation_binds_the_h3_video_vae_alone_and_the_worker_guard_accepts_it() {
    let fixture = fixture().await;
    let (vae, snapshot, files) = install_vae(&fixture);

    let (status, created) = create_job(
        &fixture,
        json!({"inputs": [asset("img_a"), asset("img_b")], "recipe": {"name": "Bound"}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    let job_id = created["id"].as_str().unwrap().to_owned();
    let (job, binding) = stored(&fixture, &job_id);
    assert_eq!(job.job_type, JobType::RefModCreate);
    // The creation payload carries its own extraction `plan`, which is not a training plan.
    assert!(job.payload["plan"].get("target").is_none());
    assert_binds_the_vae_alone(&binding, &vae, &files);

    assert_worker_opens_the_verified_vae(&fixture, &job, &binding, &snapshot, true);

    // A retry replays the frozen binding; a duplicate admits afresh. Both bind the VAE alone.
    request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    let (status, retried) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/retry"),
        json!({}),
    )
    .await;
    assert!(status.is_success(), "{status}: {retried}");
    let (_, retried_binding) = stored(&fixture, retried["id"].as_str().unwrap());
    assert_binds_the_vae_alone(&retried_binding, &vae, &files);
    let (status, duplicate) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({"payloadChanges": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{duplicate}");
    let (duplicate_job, duplicate_binding) = stored(&fixture, duplicate["id"].as_str().unwrap());
    assert_binds_the_vae_alone(&duplicate_binding, &vae, &files);
    assert_worker_opens_the_verified_vae(
        &fixture,
        &duplicate_job,
        &duplicate_binding,
        &snapshot,
        false,
    );
}

#[tokio::test]
async fn ref_mod_batch_creation_binds_the_h3_video_vae_alone_and_the_worker_guard_accepts_it() {
    let fixture = fixture().await;
    let (vae, snapshot, files) = install_vae(&fixture);
    let mut datasets = Vec::new();
    for (name, asset_id) in [("Ada set", "img_a"), ("Bea set", "img_b")] {
        let (status, dataset) = request(
            fixture.app.clone(),
            "POST",
            &format!("/api/v1/projects/{}/training/datasets", fixture.project_id),
            json!({"name": name, "items": [{"assetId": asset_id}]}),
        )
        .await;
        assert!(status.is_success(), "{status}: {dataset}");
        datasets.push(json!({"datasetId": dataset["id"]}));
    }
    let (status, created) = request(
        fixture.app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{}/ref-mods/batch/jobs",
            fixture.project_id
        ),
        json!({"items": datasets}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    let (job, binding) = stored(&fixture, created["id"].as_str().unwrap());
    assert_eq!(job.job_type, JobType::RefModBatchCreate);
    assert_binds_the_vae_alone(&binding, &vae, &files);
    assert_worker_opens_the_verified_vae(&fixture, &job, &binding, &snapshot, false);
}
