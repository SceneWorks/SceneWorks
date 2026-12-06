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

/// The video and the image VAE a creation can load its encoder from: model id, catalog component and
/// the snapshot folder its files are in.
const VIDEO: (&str, &str, &str) = ("minimax_h3_ref", "video_vae", "vae");
const IMAGE: (&str, &str, &str) = ("minimax_h3_image", "image_vae", "vae_diffusers");

/// The identity the catalog pins for an encoder source.
fn catalog_vae(
    (model_id, component_id, _): (&str, &str, &str),
) -> sceneworks_core::refmod::RefModVaeIdentity {
    sceneworks_core::refmod::refmod_component_identity(&catalog_entry(model_id), component_id)
        .expect("the catalog declares the encoder source")
}

pub(super) fn catalog_entry(model_id: &str) -> Value {
    let manifest =
        sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
    manifest["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == model_id)
        .expect("the encoder source is a builtin")
        .clone()
}

/// The weights of MiniMax-H3's published `vae/`; MiniMax-H3-Image publishes one unsharded file.
const VIDEO_SHARDS: [&str; 3] = [
    "diffusion_pytorch_model-00001-of-00003.safetensors",
    "diffusion_pytorch_model-00002-of-00003.safetensors",
    "diffusion_pytorch_model-00003-of-00003.safetensors",
];

/// Stage the VAE's published file layout in the host's Hugging Face cache and return the snapshot root with the
/// frozen file identities (sorted by path) of those bytes.
fn stage_vae(
    data_dir: &std::path::Path,
    vae: &sceneworks_core::refmod::RefModVaeIdentity,
    folder: &str,
) -> (std::path::PathBuf, Vec<PortableArtifactFile>) {
    let safe = sceneworks_core::hf_home::safe_repo_dir_name(&vae.repo).unwrap();
    let snapshot = sceneworks_core::hf_home::model_source_library(data_dir)
        .root()
        .join(format!("models--{safe}"))
        .join("snapshots")
        .join(&vae.revision);
    let files: &[(&str, &[u8])] = if folder == VIDEO.2 {
        &[
            ("config.json", b"{\"_class_name\": \"fixture\"}"),
            (VIDEO_SHARDS[0], b"vae weights 1"),
            (VIDEO_SHARDS[1], b"vae weights 2"),
            (VIDEO_SHARDS[2], b"vae weights 3"),
            (
                "diffusion_pytorch_model.safetensors.index.json",
                br#"{"weight_map": {
                    "a": "diffusion_pytorch_model-00001-of-00003.safetensors",
                    "b": "diffusion_pytorch_model-00002-of-00003.safetensors",
                    "c": "diffusion_pytorch_model-00003-of-00003.safetensors"
                }}"#,
            ),
        ]
    } else {
        &[
            ("config.json", b"{\"_class_name\": \"fixture\"}"),
            ("diffusion_pytorch_model.safetensors", b"vae weights"),
        ]
    };
    let mut frozen = Vec::new();
    for &(name, bytes) in files {
        let relative = format!("{folder}/{name}");
        let path = snapshot.join(&relative);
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
    model_id: &str,
    vae: &sceneworks_core::refmod::RefModVaeIdentity,
    files: &[PortableArtifactFile],
) {
    assert!(!binding.routes.is_empty(), "the job is bound");
    for (key, route) in &binding.routes {
        assert_eq!(route.models.len(), 1, "{key}: one model carrier");
        let model = &route.models[0];
        assert_eq!(model.model_id, model_id);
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
    #[cfg(all(
        feature = "worker-test-support",
        any(target_os = "macos", feature = "backend-candle")
    ))]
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
            let weights = if snapshot.join("vae").is_dir() {
                snapshot.join("vae").join(VIDEO_SHARDS[1])
            } else {
                snapshot.join("vae_diffusers/diffusion_pytorch_model.safetensors")
            };
            let original = std::fs::read(&weights).unwrap();
            std::fs::write(&weights, b"tampered!!!").unwrap();
            assert!(
                guarded().is_err(),
                "the guard refuses VAE bytes that differ from the admitted digests"
            );
            std::fs::write(&weights, original).unwrap();
        }
    }
    #[cfg(not(all(
        feature = "worker-test-support",
        any(target_os = "macos", feature = "backend-candle")
    )))]
    let _ = (fixture, job, binding, snapshot, tamper);
}

/// Stage a source's VAE on this host and make admission read its pinned metadata: the staged bytes
/// for that VAE's row, and placeholder files for any other row (which a RefMod creation must not
/// select).
fn install_vae(
    fixture: &Fixture,
    source: (&str, &str, &str),
) -> (
    sceneworks_core::refmod::RefModVaeIdentity,
    std::path::PathBuf,
    Vec<PortableArtifactFile>,
) {
    let vae = catalog_vae(source);
    let (snapshot, files) = stage_vae(&fixture.state.settings.data_dir, &vae, source.2);
    let row = format!("{}/*", source.2);
    let vae_files = files.clone();
    let vae_identity = vae.clone();
    *fixture.state.test_hooks.pinned_metadata_override.lock() =
        Some(Arc::new(move |repo, revision, selectors: &[String]| {
            if repo == vae_identity.repo
                && revision == vae_identity.revision
                && selectors == [row.as_str()]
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
    let (vae, snapshot, files) = install_vae(&fixture, VIDEO);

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
    assert_binds_the_vae_alone(&binding, VIDEO.0, &vae, &files);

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
    assert_binds_the_vae_alone(&retried_binding, VIDEO.0, &vae, &files);
    let (status, duplicate) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({"payloadChanges": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{duplicate}");
    let (duplicate_job, duplicate_binding) = stored(&fixture, duplicate["id"].as_str().unwrap());
    assert_binds_the_vae_alone(&duplicate_binding, VIDEO.0, &vae, &files);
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
    let (vae, snapshot, files) = install_vae(&fixture, VIDEO);
    let (job, binding) = create_batch(&fixture).await;
    assert_binds_the_vae_alone(&binding, VIDEO.0, &vae, &files);
    assert_worker_opens_the_verified_vae(&fixture, &job, &binding, &snapshot, false);
}

/// Accept MiniMax-H3-Image's license, as the Models screen does before it downloads the model.
pub(super) fn accept_image_license(fixture: &Fixture) {
    sceneworks_core::license_acknowledgments::record_acknowledgment(
        &sceneworks_core::license_acknowledgments::acknowledgments_file(
            &fixture.state.settings.config_dir,
        ),
        &catalog_entry(IMAGE.0),
        "test",
        "2026-12-01T00:00:00Z",
    )
    .unwrap();
}

/// Queue a two-dataset batch and return it with its binding.
async fn create_batch(fixture: &Fixture) -> (JobSnapshot, PortableJobBinding) {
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
    let (job, binding) = stored(fixture, created["id"].as_str().unwrap());
    assert_eq!(job.job_type, JobType::RefModBatchCreate);
    (job, binding)
}

/// The `encoder` block of the creation options: the model a creation loads from, whether it is
/// installed, and each source's own state.
async fn encoder_options(fixture: &Fixture) -> Value {
    let encoder = encoder_wire(fixture).await;
    json!([
        encoder["model"],
        encoder["installed"],
        encoder["options"][0]["installed"],
        encoder["options"][1]["installed"]
    ])
}

/// The `encoder` block itself. MiniMax-H3 References never waits for a license.
async fn encoder_wire(fixture: &Fixture) -> Value {
    let (status, options) = request(
        fixture.app.clone(),
        "GET",
        "/api/v1/ref-mod-options",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{options}");
    let encoder = options["encoder"].clone();
    assert_eq!(encoder["options"][0]["name"], "MiniMax-H3 References");
    assert_eq!(encoder["options"][1]["name"], "MiniMax-H3-Image");
    assert_eq!(encoder["options"][0]["licenseRequired"], false);
    encoder
}

/// SW-7370: with only MiniMax-H3-Image installed, every creation mode — encode, pooled, refined and
/// batch — binds that model's `vae_diffusers/` alone, its worker opens exactly those bytes, and the
/// RefMod still records the H3 video VAE. Nothing of the H3 video model is selected.
#[tokio::test]
async fn with_only_h3_image_installed_creation_binds_its_vae_and_records_the_video_vae() {
    let fixture = fixture().await;
    assert_eq!(
        encoder_options(&fixture).await,
        json!([VIDEO.0, false, false, false])
    );
    let (image, snapshot, files) = install_vae(&fixture, IMAGE);
    let body = || json!({"inputs": [asset("img_a"), asset("img_b")], "recipe": {"name": "Encode"}});
    let (status, refused) = create_job(&fixture, body()).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{refused}");
    assert_eq!(refused["code"], "license_acknowledgment_required");
    // The options say so before Create is refused, and stop once the license is accepted.
    let before = encoder_wire(&fixture).await;
    assert_eq!(before["model"], IMAGE.0);
    assert_eq!(before["options"][1]["licenseRequired"], true);
    accept_image_license(&fixture);
    assert_eq!(
        encoder_wire(&fixture).await["options"][1]["licenseRequired"],
        false
    );
    assert_eq!(
        encoder_options(&fixture).await,
        json!([IMAGE.0, true, false, true])
    );
    let encoder =
        json!({"model": IMAGE.0, "repo": image.repo.clone(), "revision": image.revision.clone()});
    let video = json!(catalog_vae(VIDEO));
    let mut jobs = Vec::new();
    for recipe in [
        json!({"name": "Encode"}),
        json!({"name": "Pooled", "mode": "training", "refineSteps": 0}),
        json!({"name": "Refined", "mode": "training", "refineSteps": 500}),
    ] {
        let (status, created) = create_job(
            &fixture,
            json!({"inputs": [asset("img_a"), asset("img_b")], "recipe": recipe}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{created}");
        jobs.push(stored(&fixture, created["id"].as_str().unwrap()));
    }
    jobs.push(create_batch(&fixture).await);
    for (index, (job, binding)) in jobs.iter().enumerate() {
        assert_eq!(job.payload["model"], IMAGE.0);
        assert_eq!(job.payload["encoder"], encoder);
        assert_eq!(job.payload["vae"], video);
        assert_binds_the_vae_alone(binding, IMAGE.0, &image, &files);
        assert_worker_opens_the_verified_vae(&fixture, job, binding, &snapshot, index == 0);
    }
    // A retry and a duplicate keep the encoder the creation was admitted with.
    let job_id = jobs[0].0.id.clone();
    for (action, body) in [
        ("cancel", Value::Null),
        ("retry", json!({})),
        ("duplicate", json!({"payloadChanges": {}})),
    ] {
        let (status, answer) = request(
            fixture.app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{action}"),
            body,
        )
        .await;
        assert!(status.is_success(), "{action}: {status}: {answer}");
        if action != "cancel" {
            let (job, binding) = stored(&fixture, answer["id"].as_str().unwrap());
            assert_eq!(job.payload["encoder"], encoder, "{action}");
            assert_binds_the_vae_alone(&binding, IMAGE.0, &image, &files);
        }
    }
}

/// SW-7370: the H3 video VAE stays the source when both models are installed, and when neither is
/// (the job then downloads it, as before).
#[tokio::test]
async fn the_video_vae_is_preferred_when_both_or_neither_model_is_installed() {
    let fixture = fixture().await;
    let created = |fixture: &Fixture, answer: (StatusCode, Value)| {
        assert_eq!(answer.0, StatusCode::CREATED, "{}", answer.1);
        stored(fixture, answer.1["id"].as_str().unwrap()).0
    };
    let body = || json!({"inputs": [asset("img_a")], "recipe": {"name": "Ada"}});
    accept_image_license(&fixture);
    let (_, image, _) = install_vae(&fixture, IMAGE);
    let (_, snapshot, _) = install_vae(&fixture, VIDEO);
    assert_eq!(
        encoder_options(&fixture).await,
        json!([VIDEO.0, true, true, true])
    );
    let job = created(&fixture, create_job(&fixture, body()).await);
    assert_eq!(job.payload["model"], VIDEO.0);
    assert!(job.payload.get("encoder").is_none());

    // An unfinished video VAE does not hide a complete image one: one shard of three with the index
    // that names them all, then the same shard before the index arrived.
    let vae = snapshot.join("vae");
    for shard in &VIDEO_SHARDS[1..] {
        std::fs::remove_file(vae.join(shard)).unwrap();
    }
    for index_present in [true, false] {
        if !index_present {
            std::fs::remove_file(vae.join("diffusion_pytorch_model.safetensors.index.json"))
                .unwrap();
        }
        assert!(vae.join(VIDEO_SHARDS[0]).is_file());
        assert_eq!(
            encoder_options(&fixture).await,
            json!([IMAGE.0, true, false, true]),
            "index present: {index_present}"
        );
        let job = created(&fixture, create_job(&fixture, body()).await);
        assert_eq!(job.payload["model"], IMAGE.0);
    }

    std::fs::remove_file(image.join("vae_diffusers/diffusion_pytorch_model.safetensors")).unwrap();
    let job = created(&fixture, create_job(&fixture, body()).await);
    assert_eq!(job.payload["model"], VIDEO.0);
    assert!(job.payload.get("encoder").is_none());
}
