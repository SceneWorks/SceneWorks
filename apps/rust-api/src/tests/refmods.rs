//! SW-6056 — MiniMax-H3 RefMods through the API: the `ref_mod_create` route and token preview,
//! the completion registrar (atomic, idempotent, digest-verified), the RefMod catalog
//! (list/get/delete) and the `refModIds` check on video submission.
use super::support::*;
use sceneworks_core::contracts::{JobSnapshot, JobStatus, JobType};
use sceneworks_core::refmod::{
    refmod_artifact_path, RefModArtifactFacts, RefModEngine, RefModEngineError, RefModExtractHooks,
    RefModExtractRequest, RefModExtraction, RefModKind,
};
use std::sync::Arc;

fn png_16x8() -> Vec<u8> {
    let mut out = Vec::new();
    image::RgbImage::from_pixel(16, 8, image::Rgb([10, 20, 30]))
        .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .expect("encode image");
    out
}

/// Validates artifacts that start with `RMOD`; never extracts (the API does not extract).
struct FakeValidator;

impl RefModEngine for FakeValidator {
    fn ensure_available(&self) -> Result<(), RefModEngineError> {
        Ok(())
    }

    fn validate_artifact(&self, bytes: &[u8]) -> Result<RefModArtifactFacts, RefModEngineError> {
        if bytes.starts_with(b"RMOD") {
            Ok(RefModArtifactFacts {
                kind: RefModKind::Image,
                latent_t: 1,
                latent_h: 20,
                latent_w: 20,
                token_count: 100,
                mode: "encode".to_owned(),
                concept_type: "identity".to_owned(),
                name: "Ada".to_owned(),
            })
        } else {
            Err(RefModEngineError::InvalidArtifact(
                "tensor 'latent' is missing".to_owned(),
            ))
        }
    }

    fn extract(
        &self,
        _request: &RefModExtractRequest,
        _hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        unreachable!("the API never extracts")
    }
}

/// An engine that reports itself unavailable — the shape a build without the inference RefMod
/// engine presents. The linked production engine is available, so the 503 path is driven with this.
struct UnavailableEngine;

impl RefModEngine for UnavailableEngine {
    fn ensure_available(&self) -> Result<(), RefModEngineError> {
        Err(RefModEngineError::EngineUnavailable(
            "RefMod support is not available in this build".to_owned(),
        ))
    }

    fn validate_artifact(&self, _bytes: &[u8]) -> Result<RefModArtifactFacts, RefModEngineError> {
        self.ensure_available().map(|()| unreachable!())
    }

    fn extract(
        &self,
        _request: &RefModExtractRequest,
        _hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        unreachable!("the API never extracts")
    }
}

fn unavailable_engine() -> Option<Arc<dyn RefModEngine>> {
    Some(Arc::new(UnavailableEngine))
}

struct Fixture {
    _temp: tempfile::TempDir,
    _hf: HfCacheEnvGuard,
    app: axum::Router,
    state: crate::AppState,
    project_id: String,
}

/// An app on the shipped manifests with one project holding two images and one clip.
async fn fixture() -> Fixture {
    let hf = isolate_hf_cache();
    let temp = tempfile::tempdir().expect("temp dir");
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let settings = test_settings(&temp);
    sceneworks_core::builtin_manifests::seed_builtin_manifests(
        &settings.config_dir,
        sceneworks_core::builtin_manifests::SeedMode::Overwrite,
    )
    .expect("builtin manifests seed");
    let (app, state) = create_app_with_state(settings).expect("app creates");
    // The fake validator accepts `RMOD…` bytes so catalog tests need no real latent; tests of an
    // unavailable engine swap in `UnavailableEngine`.
    *state.test_hooks.refmod_engine_override.lock() = Some(Arc::new(FakeValidator));
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(true);
    *state.test_hooks.pinned_metadata_override.lock() =
        Some(Arc::new(|_, _, selectors: &[String]| {
            let mut files = selectors
                .iter()
                .map(|selector| {
                    sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile {
                        relative_path: std::path::PathBuf::from(
                            selector.replace('*', "fixture.safetensors"),
                        ),
                        size_bytes: 1,
                        sha256: format!("sha256:{}", "a".repeat(64)),
                    }
                })
                .collect::<Vec<_>>();
            files.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
            files.dedup_by(|left, right| left.relative_path == right.relative_path);
            files
        }));
    let project = state.project_store.create_project("RefMods").unwrap();
    let root = std::path::PathBuf::from(&project.path);
    for (asset_id, file, mime) in [
        ("img_a", "a.png", "image/png"),
        ("img_b", "b.png", "image/png"),
        ("clip_c", "c.mp4", "video/mp4"),
    ] {
        let rel = format!("assets/images/{file}");
        std::fs::create_dir_all(root.join("assets/images")).unwrap();
        std::fs::write(root.join(&rel), png_16x8()).unwrap();
        state
            .project_store
            .persist_generated_asset(
                &project.id,
                "job",
                "set",
                &json!({
                    "assetId": asset_id, "mediaPath": rel, "mimeType": mime,
                    "displayName": file, "createdAt": "2026-11-30T00:00:00Z",
                    "mode": "text_to_image", "model": "fixture", "adapter": "fixture",
                    "prompt": "fixture"
                }),
            )
            .unwrap();
    }
    Fixture {
        _temp: temp,
        _hf: hf,
        app,
        state,
        project_id: project.id,
    }
}

async fn create_job(fixture: &Fixture, body: Value) -> (StatusCode, Value) {
    request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/projects/{}/ref-mods/jobs", fixture.project_id),
        body,
    )
    .await
}

/// The JobSnapshot of a created RefMod job, completed with the result a worker would report.
async fn completed_job(fixture: &Fixture, job_id: &str, artifact_sha256: &str) -> JobSnapshot {
    let mut job = fixture.state.jobs_store.get_job(job_id).expect("job");
    job.status = JobStatus::Completed;
    job.result = json!({
        "refModId": job.payload["refModId"],
        "artifactSha256": artifact_sha256,
        "artifactBytes": 11,
        "kind": "image", "latentT": 1, "latentH": 20, "latentW": 20, "tokenCount": 100,
        "provenance": {
            "sourceAssets": [{"assetId": "img_a", "sha256": "f".repeat(64), "width": 16, "height": 8}],
            "engineRevision": "e".repeat(40),
            "backend": "mlx"
        }
    })
    .as_object()
    .unwrap()
    .clone();
    job
}

fn publish(fixture: &Fixture, ref_mod_id: &str, bytes: &[u8]) -> String {
    let path = refmod_artifact_path(&fixture.state.settings.data_dir, ref_mod_id).unwrap();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, bytes).unwrap();
    sceneworks_core::hashing::sha256_bytes(bytes)
}

#[tokio::test]
async fn preview_counts_tokens_from_image_geometry() {
    let fixture = fixture().await;
    let (status, preview) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/projects/{}/ref-mods/preview", fixture.project_id),
        json!({"sourceAssetIds": ["img_a", "img_b"], "recipe": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    // 16x8 -> 32x32 (side floor) -> 320x320 (min-size floor) -> 20x20 latent -> 100 tokens/frame.
    assert_eq!(preview["frameWidth"], 320);
    assert_eq!(preview["tokensPerFrame"], 100);
    assert_eq!(preview["frames"], 2);
    assert_eq!(preview["expectedTokens"], 200);
    assert_eq!(preview["maxTokens"], 8192);

    // A budget of 100 keeps one frame.
    let (_, fitted) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/projects/{}/ref-mods/preview", fixture.project_id),
        json!({"sourceAssetIds": ["img_a", "img_b"], "recipe": {"maxTokens": 100}}),
    )
    .await;
    assert_eq!(fitted["fittedFrames"], 1);
    assert_eq!(fitted["budgetApplied"], true);
}

#[tokio::test]
async fn create_queues_a_ref_mod_create_job_with_the_normalized_recipe_and_vae() {
    let fixture = fixture().await;
    let (status, job) = create_job(
        &fixture,
        json!({
            "sourceAssetIds": ["img_b", "img_a"],
            "recipe": {"name": " Ada ", "description": "portraits", "tags": ["face", "face"]}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "ref_mod_create");
    assert_eq!(job["title"], "Create RefMod — Ada");
    let payload = &job["payload"];
    assert!(payload["refModId"]
        .as_str()
        .is_some_and(|id| id.starts_with("refmod_")));
    assert_eq!(payload["sourceAssetIds"], json!(["img_b", "img_a"]));
    assert_eq!(
        payload["recipe"],
        json!({
            "mode": "encode", "shortEdge": 1024, "maxTokens": 8192, "name": "Ada",
            "description": "portraits", "conceptType": "identity", "tags": ["face"]
        })
    );
    assert_eq!(payload["vae"]["repo"], "MiniMaxAI/MiniMax-H3");
    assert_eq!(
        payload["vae"]["revision"].as_str().map(str::len),
        Some(40),
        "the VAE identity is the catalog's pinned revision"
    );
    assert_eq!(payload["tokenPreview"]["expectedTokens"], 200);
}

#[tokio::test]
async fn create_refuses_out_of_contract_requests_with_actionable_errors() {
    let fixture = fixture().await;
    for (body, status, needle) in [
        (
            json!({"sourceAssetIds": [], "recipe": {"name": "x"}}),
            StatusCode::BAD_REQUEST,
            "at least one project image",
        ),
        (
            json!({"sourceAssetIds": ["img_a", "clip_c"], "recipe": {"name": "x"}}),
            StatusCode::BAD_REQUEST,
            "not a still image",
        ),
        (
            json!({"sourceAssetIds": ["img_a"], "recipe": {"name": "x", "mode": "training"}}),
            StatusCode::BAD_REQUEST,
            "use 'encode'",
        ),
        (
            json!({"sourceAssetIds": ["img_a"], "recipe": {"name": "x", "shortEdge": 1000}}),
            StatusCode::BAD_REQUEST,
            "shortEdge",
        ),
        (
            json!({"sourceAssetIds": ["img_a"], "recipe": {"name": ""}}),
            StatusCode::BAD_REQUEST,
            "give the RefMod a name",
        ),
    ] {
        let (actual, error) = create_job(&fixture, body.clone()).await;
        assert_eq!(actual, status, "{body}: {error}");
        assert!(
            error["detail"]
                .as_str()
                .is_some_and(|detail| detail.contains(needle)),
            "{body}: {error}"
        );
    }
    // Unknown fields are refused rather than dropped.
    let (status, _) = create_job(
        &fixture,
        json!({"sourceAssetIds": ["img_a"], "recipe": {"name": "x", "pool": 16}}),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn cancel_retry_and_duplicate_ride_the_shared_job_infrastructure() {
    let fixture = fixture().await;
    let (_, job) = create_job(
        &fixture,
        json!({"sourceAssetIds": ["img_a"], "recipe": {"name": "Ada"}}),
    )
    .await;
    let job_id = job["id"].as_str().unwrap().to_owned();
    let ref_mod_id = job["payload"]["refModId"].as_str().unwrap().to_owned();

    // A queued job cancels immediately, and a canceled RefMod registers nothing.
    let (status, canceled) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    assert!(status.is_success(), "{status}: {canceled}");
    assert_eq!(canceled["status"], "canceled");
    let (_, list) = request(fixture.app.clone(), "GET", "/api/v1/ref-mods", Value::Null).await;
    assert_eq!(list, json!([]));

    // Retry re-queues the SAME RefMod (an idempotent re-publication of one id).
    let (status, retried) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/retry"),
        json!({}),
    )
    .await;
    assert!(status.is_success(), "{status}: {retried}");
    assert_eq!(retried["status"], "queued");
    assert_eq!(retried["payload"]["refModId"], ref_mod_id.as_str());

    // Duplicate builds a NEW RefMod (a server-minted id; caller changes are refused elsewhere).
    let (status, duplicate) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({"payloadChanges": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{duplicate}");
    assert_eq!(duplicate["type"], "ref_mod_create");
    let fresh = duplicate["payload"]["refModId"].as_str().unwrap();
    assert!(fresh.starts_with("refmod_"));
    assert_ne!(fresh, ref_mod_id);
    assert_eq!(duplicate["payload"]["recipe"]["name"], "Ada");
}

#[tokio::test]
async fn completion_registers_a_verified_entry_idempotently() {
    let fixture = fixture().await;
    let (_, job) = create_job(
        &fixture,
        json!({"sourceAssetIds": ["img_a"], "recipe": {"name": "Ada", "tags": ["face"]}}),
    )
    .await;
    let job_id = job["id"].as_str().unwrap();
    let ref_mod_id = job["payload"]["refModId"].as_str().unwrap().to_owned();
    let sha = publish(&fixture, &ref_mod_id, b"RMOD-latent");
    let completed = completed_job(&fixture, job_id, &sha).await;

    // Registration, then a replayed registration (restart recovery): one entry, createdAt kept.
    let status = crate::refmods::register_completed_ref_mod(&fixture.state, &completed)
        .await
        .expect("a ref_mod_create job always reports");
    assert_eq!(status["refModRegistered"], true, "{status:?}");
    let (_, first) = request(fixture.app.clone(), "GET", "/api/v1/ref-mods", Value::Null).await;
    crate::refmods::register_completed_ref_mod(&fixture.state, &completed)
        .await
        .unwrap();
    let (status, list) = request(fixture.app.clone(), "GET", "/api/v1/ref-mods", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let list = list.as_array().unwrap();
    assert_eq!(list.len(), 1, "{list:?}");
    let entry = &list[0];
    assert_eq!(entry["id"], ref_mod_id.as_str());
    assert_eq!(entry["createdAt"], first[0]["createdAt"]);
    assert_eq!(entry["name"], "Ada");
    assert_eq!(entry["conceptType"], "identity");
    assert_eq!(entry["tags"], json!(["face"]));
    assert_eq!(entry["installState"], "installed");
    assert_eq!(entry["tokenCount"], 100);
    assert_eq!(entry["baseModel"], "minimax_h3_ref");
    assert_eq!(entry["artifactSha256"], sha.as_str());
    let provenance = &entry["provenance"];
    assert_eq!(provenance["sourceAssets"][0]["assetId"], "img_a");
    assert_eq!(provenance["vae"]["repo"], "MiniMaxAI/MiniMax-H3");
    assert_eq!(provenance["engineRevision"], "e".repeat(40));
    assert_eq!(provenance["backend"], "mlx");
    assert_eq!(provenance["recipe"]["maxTokens"], 8192);
    assert_eq!(provenance["artifactSha256"], sha.as_str());
    assert_eq!(provenance["jobId"], job_id);
    assert_eq!(provenance["sourceProjectId"], fixture.project_id.as_str());

    // GET by id; RefMods never appear in the LoRA catalog.
    let (status, one) = request(
        fixture.app.clone(),
        "GET",
        &format!("/api/v1/ref-mods/{ref_mod_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(one["id"], ref_mod_id.as_str());
    let (_, loras) = request(fixture.app.clone(), "GET", "/api/v1/loras", Value::Null).await;
    assert!(!loras.to_string().contains(&ref_mod_id));
}

#[tokio::test]
async fn a_missing_or_tampered_artifact_registers_nothing() {
    let fixture = fixture().await;
    let (_, job) = create_job(
        &fixture,
        json!({"sourceAssetIds": ["img_a"], "recipe": {"name": "Ada"}}),
    )
    .await;
    let job_id = job["id"].as_str().unwrap();
    let ref_mod_id = job["payload"]["refModId"].as_str().unwrap().to_owned();

    // No published file (a failed or canceled run never renames one into place).
    let missing = completed_job(&fixture, job_id, &"0".repeat(64)).await;
    let status = crate::refmods::register_completed_ref_mod(&fixture.state, &missing)
        .await
        .unwrap();
    assert_eq!(status["refModRegistered"], false);
    assert!(status["refModRegistrationError"]
        .as_str()
        .unwrap()
        .contains("missing"));

    // A file whose digest differs from the worker's report.
    publish(&fixture, &ref_mod_id, b"RMOD-other");
    let tampered = completed_job(&fixture, job_id, &"0".repeat(64)).await;
    let status = crate::refmods::register_completed_ref_mod(&fixture.state, &tampered)
        .await
        .unwrap();
    assert_eq!(status["refModRegistered"], false);
    let (_, list) = request(fixture.app.clone(), "GET", "/api/v1/ref-mods", Value::Null).await;
    assert_eq!(list, json!([]));

    // Other job types never reach the RefMod registrar.
    let mut other = tampered.clone();
    other.job_type = JobType::LoraTrain;
    assert!(
        crate::refmods::register_completed_ref_mod(&fixture.state, &other)
            .await
            .is_none()
    );
}

#[tokio::test]
async fn delete_removes_the_entry_and_its_artifact() {
    let fixture = fixture().await;
    let (_, job) = create_job(
        &fixture,
        json!({"sourceAssetIds": ["img_a"], "recipe": {"name": "Ada"}}),
    )
    .await;
    let ref_mod_id = job["payload"]["refModId"].as_str().unwrap().to_owned();
    let sha = publish(&fixture, &ref_mod_id, b"RMOD-latent");
    let completed = completed_job(&fixture, job["id"].as_str().unwrap(), &sha).await;
    crate::refmods::register_completed_ref_mod(&fixture.state, &completed)
        .await
        .unwrap();

    let route = format!("/api/v1/ref-mods/{ref_mod_id}");
    let (status, _) = request(fixture.app.clone(), "DELETE", &route, Value::Null).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert!(
        !refmod_artifact_path(&fixture.state.settings.data_dir, &ref_mod_id)
            .unwrap()
            .parent()
            .unwrap()
            .exists()
    );
    let (status, _) = request(fixture.app.clone(), "GET", &route, Value::Null).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = request(fixture.app.clone(), "DELETE", &route, Value::Null).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = request(
        fixture.app.clone(),
        "DELETE",
        "/api/v1/ref-mods/lora_x",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

async fn registered_ref_mod(fixture: &Fixture, bytes: &[u8]) -> String {
    let (_, job) = create_job(
        fixture,
        json!({"sourceAssetIds": ["img_a"], "recipe": {"name": "Ada"}}),
    )
    .await;
    let ref_mod_id = job["payload"]["refModId"].as_str().unwrap().to_owned();
    let sha = publish(fixture, &ref_mod_id, bytes);
    let completed = completed_job(fixture, job["id"].as_str().unwrap(), &sha).await;
    let status = crate::refmods::register_completed_ref_mod(&fixture.state, &completed)
        .await
        .unwrap();
    assert_eq!(status["refModRegistered"], true);
    ref_mod_id
}

async fn submit_video(fixture: &Fixture, model: &str, ref_mods: Value) -> (StatusCode, Value) {
    request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": fixture.project_id,
            "model": model,
            "mode": "reference_to_video",
            "prompt": "the subject walks through rain",
            "refModIds": ref_mods,
        }),
    )
    .await
}

#[tokio::test]
async fn video_submission_carries_ref_mods_and_rejects_unknown_or_invalid_ones() {
    let fixture = fixture().await;
    let good = registered_ref_mod(&fixture, b"RMOD-latent").await;
    let bad = registered_ref_mod(&fixture, b"garbage").await;

    // A RefMod-only Ref2VA request is conditionable and reaches the worker typed and intact.
    let (status, job) = submit_video(
        &fixture,
        "minimax_h3_ref",
        json!([{"id": good, "strength": 0.6}]),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(
        job["payload"]["refModIds"],
        json!([{"id": good, "strength": 0.6}])
    );
    let stored = fixture
        .state
        .jobs_store
        .get_job(job["id"].as_str().unwrap())
        .unwrap();
    let parsed = sceneworks_core::video_request::VideoRequest::from_payload(&stored.payload);
    assert_eq!(parsed.ref_mod_ids.len(), 1);
    assert_eq!(parsed.ref_mod_ids[0].id, good);
    assert!((parsed.ref_mod_ids[0].strength - 0.6).abs() < 1e-9);

    // Strength defaults to 1.0.
    let (status, job) = submit_video(&fixture, "minimax_h3_ref", json!([{"id": good}])).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["refModIds"][0]["strength"], 1.0);

    for (model, ref_mods, needle) in [
        (
            "minimax_h3_ref",
            json!([{"id": "refmod_unknown"}]),
            "was not found",
        ),
        ("minimax_h3_ref", json!([{"id": bad}]), "failed validation"),
        (
            "minimax_h3_ref",
            json!([{"id": good, "strength": 1.5}]),
            "between 0 and 1",
        ),
        (
            "minimax_h3_ref",
            json!([{"id": good}, {"id": good}]),
            "more than once",
        ),
        // SW-6060: the base entry takes RefMods too, but never in reference_to_video — that
        // mode is the reference checkpoint's, and a request never moves between checkpoints.
        ("minimax_h3", json!([{"id": good}]), "does not serve the"),
        ("ltx_2_5", json!([{"id": good}]), "takes no RefMods"),
    ] {
        let (status, error) = submit_video(&fixture, model, ref_mods.clone()).await;
        assert!(
            status == StatusCode::BAD_REQUEST || status == StatusCode::UNPROCESSABLE_ENTITY,
            "{model} {ref_mods}: {status} {error}"
        );
        assert!(
            error.to_string().contains(needle),
            "{model} {ref_mods}: {error}"
        );
    }
}

#[tokio::test]
async fn without_a_linked_engine_ref_mod_submission_is_refused_before_execution() {
    let fixture = fixture().await;
    let ref_mod_id = registered_ref_mod(&fixture, b"RMOD-latent").await;
    *fixture.state.test_hooks.refmod_engine_override.lock() = unavailable_engine();
    let (status, error) =
        submit_video(&fixture, "minimax_h3_ref", json!([{"id": ref_mod_id}])).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{error}");
    assert_eq!(error["code"], "refmod_engine_unavailable");
    let (_, jobs) = request(fixture.app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert!(
        !jobs
            .as_array()
            .unwrap()
            .iter()
            .any(|job| job["type"] == "video_generate"),
        "nothing was queued"
    );
}

#[tokio::test]
async fn ref_mod_creation_is_refused_up_front_without_a_linked_engine() {
    let fixture = fixture().await;
    *fixture.state.test_hooks.refmod_engine_override.lock() = unavailable_engine();
    let (status, error) = create_job(
        &fixture,
        json!({"sourceAssetIds": ["img_a"], "recipe": {"name": "Ada"}}),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{error}");
    assert_eq!(error["code"], "refmod_engine_unavailable");
    let (_, jobs) = request(fixture.app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert!(!jobs.to_string().contains("ref_mod_create"));
}

#[tokio::test]
async fn the_raw_queue_route_refuses_ref_mod_create() {
    let fixture = fixture().await;
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "ref_mod_create",
            "projectId": fixture.project_id,
            "requestedGpu": "auto",
            "payload": {"refModId": "refmod_existing", "sourceAssetIds": ["img_a"]}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error["detail"].as_str().unwrap().contains("/ref-mods/jobs"));
}

#[tokio::test]
async fn ref_mod_create_replays_refuse_payload_changes_and_an_unlinked_engine() {
    let fixture = fixture().await;
    let (_, job) = create_job(
        &fixture,
        json!({"sourceAssetIds": ["img_a"], "recipe": {"name": "Ada"}}),
    )
    .await;
    let job_id = job["id"].as_str().unwrap().to_owned();
    request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    for action in ["retry", "duplicate"] {
        for changes in [
            json!({"refModId": "refmod_victim"}),
            json!({"sourceAssetIds": ["img_b"]}),
            json!({"recipe": {"name": "Other"}}),
        ] {
            let (status, error) = request(
                fixture.app.clone(),
                "POST",
                &format!("/api/v1/jobs/{job_id}/{action}"),
                json!({"payloadChanges": changes}),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{action} {changes}: {error}"
            );
            assert!(error["detail"]
                .as_str()
                .unwrap()
                .contains("as it was queued"));
        }
    }
    *fixture.state.test_hooks.refmod_engine_override.lock() = unavailable_engine();
    for action in ["retry", "duplicate"] {
        let (status, error) = request(
            fixture.app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{action}"),
            json!({"payloadChanges": {}}),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{action}: {error}");
        assert_eq!(error["code"], "refmod_engine_unavailable");
    }
}

#[tokio::test]
async fn video_retry_and_duplicate_recheck_ref_mods_against_the_catalog_and_engine() {
    let fixture = fixture().await;
    let good = registered_ref_mod(&fixture, b"RMOD-latent").await;
    let (status, job) = submit_video(
        &fixture,
        "minimax_h3_ref",
        json!([{"id": good, "strength": 0.5}]),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let job_id = job["id"].as_str().unwrap().to_owned();
    request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;

    // An unknown RefMod named by a replay is refused like a fresh submission.
    for action in ["retry", "duplicate"] {
        let (status, error) = request(
            fixture.app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{action}"),
            json!({"payloadChanges": {"refModIds": [{"id": "refmod_anything"}]}}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{action}: {error}");
        assert!(
            error["detail"].as_str().unwrap().contains("was not found"),
            "{action}: {error}"
        );
    }
    // A RefMod deleted since the job was queued is refused on replay too.
    let (status, _) = request(
        fixture.app.clone(),
        "DELETE",
        &format!("/api/v1/ref-mods/{good}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({"payloadChanges": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");

    // While the engine is unlinked, a replay naming a catalogued RefMod is refused with 503.
    let other = registered_ref_mod(&fixture, b"RMOD-other").await;
    *fixture.state.test_hooks.refmod_engine_override.lock() = unavailable_engine();
    for action in ["retry", "duplicate"] {
        let (status, error) = request(
            fixture.app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{action}"),
            json!({"payloadChanges": {"refModIds": [{"id": other}]}}),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{action}: {error}");
        assert_eq!(error["code"], "refmod_engine_unavailable");
    }
}

#[tokio::test]
async fn a_delete_that_finds_no_catalog_entry_keeps_the_files() {
    let fixture = fixture().await;
    // A published directory the catalog does not know (e.g. a creation whose registration is
    // still pending): deleting the id is a 404 and the artifact stays where it was.
    let path = refmod_artifact_path(&fixture.state.settings.data_dir, "refmod_unlisted").unwrap();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, b"RMOD").unwrap();
    let (status, _) = request(
        fixture.app.clone(),
        "DELETE",
        "/api/v1/ref-mods/refmod_unlisted",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(std::fs::read(&path).unwrap(), b"RMOD");
    let leftovers: Vec<_> = std::fs::read_dir(path.parent().unwrap().parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        leftovers,
        vec!["refmod_unlisted".to_owned()],
        "no tombstone left behind"
    );
}

#[tokio::test]
async fn the_startup_sweep_keeps_catalogued_and_owned_refmods() {
    let fixture = fixture().await;
    let catalogued = registered_ref_mod(&fixture, b"RMOD-latent").await;
    let (_, queued) = create_job(
        &fixture,
        json!({"sourceAssetIds": ["img_a"], "recipe": {"name": "Queued"}}),
    )
    .await;
    let owned = queued["payload"]["refModId"].as_str().unwrap().to_owned();
    publish(&fixture, &owned, b"RMOD-owned");
    publish(&fixture, "refmod_orphan", b"RMOD-orphan");
    // Fresh directories are protected by the production age guard, so nothing is swept yet.
    let report = crate::refmods::sweep_refmod_artifacts_once(
        &fixture.state,
        crate::refmods::REFMOD_SWEEP_MIN_AGE,
    )
    .await
    .unwrap();
    assert_eq!(
        report,
        sceneworks_core::refmod::RefModSweepReport::default()
    );
    let data_dir = fixture.state.settings.data_dir.clone();
    for id in [catalogued.as_str(), owned.as_str(), "refmod_orphan"] {
        assert!(
            refmod_artifact_path(&data_dir, id).unwrap().exists(),
            "{id}"
        );
    }
    // Once stale, only the directory no catalog entry and no live job owns is reclaimed.
    let report =
        crate::refmods::sweep_refmod_artifacts_once(&fixture.state, std::time::Duration::ZERO)
            .await
            .unwrap();
    assert_eq!(report.orphan_dirs, 1);
    assert!(refmod_artifact_path(&data_dir, &catalogued)
        .unwrap()
        .exists());
    assert!(refmod_artifact_path(&data_dir, &owned).unwrap().exists());
    assert!(!refmod_artifact_path(&data_dir, "refmod_orphan")
        .unwrap()
        .exists());
}

/// SW-6060: the API accepts and refuses exactly the MiniMax-H3 compositions the shared table does
/// — the table the scheduler's claim predicates, the MCP tool, the worker and the Video Studio also
/// read — at each row's frame count, with real catalog RefMods. An accepted continuation enqueues
/// as the extend job type, and an accepted request keeps the entry it was submitted against.
#[tokio::test]
async fn h3_compositions_agree_with_the_shared_table() {
    let fixture = fixture().await;
    let rm_a = registered_ref_mod(&fixture, b"RMOD-latent-a").await;
    let rm_b = registered_ref_mod(&fixture, b"RMOD-latent-b").await;
    let table: Value = serde_json::from_str(include_str!(
        "../../../../crates/sceneworks-options/tests/fixtures/h3_composition_cases.json"
    ))
    .unwrap();
    for case in table["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut body = case["payload"].as_object().unwrap().clone();
        if let Some(Value::Array(selections)) = body.get_mut("refModIds") {
            for selection in selections {
                let id = match selection["id"].as_str().unwrap() {
                    "rm_a" => rm_a.clone(),
                    "rm_b" => rm_b.clone(),
                    other => panic!("unknown fixture RefMod {other}"),
                };
                selection["id"] = json!(id);
            }
        }
        let frames = case["frames"].as_u64().unwrap();
        body.insert("projectId".into(), json!(fixture.project_id));
        body.insert("prompt".into(), json!("a lighthouse keeper hums"));
        // The shipped duration menu value whose lattice rung is this row's frame count.
        let duration = match frames {
            124 => 5.1667,
            141 => 5.875,
            158 => 6.5833,
            other => panic!("no menu duration for {other} frames"),
        };
        body.insert("duration".into(), json!(duration));
        let (status, job) = request(
            fixture.app.clone(),
            "POST",
            "/api/v1/video/jobs",
            Value::Object(body.clone()),
        )
        .await;
        if case["accept"].as_bool().unwrap() {
            assert_eq!(status, StatusCode::CREATED, "{name}: {job}");
            assert_eq!(job["payload"]["model"], body["model"], "{name}");
            let expected_type = if body["mode"] == "extend_clip" {
                "video_extend"
            } else {
                "video_generate"
            };
            assert_eq!(job["type"], expected_type, "{name}");
        } else {
            assert!(
                status == StatusCode::BAD_REQUEST || status == StatusCode::UNPROCESSABLE_ENTITY,
                "{name}: {status} {job}"
            );
        }
    }
}

/// SW-6060: more RefMods than an H3 entry declares are refused on the base entry too, and the
/// continuation guide's frame-count half is judged with the resolved duration (a guide that fits
/// a longer clip is refused for the shortest one).
#[tokio::test]
async fn h3_ref_mod_caps_and_guide_lengths_are_judged_at_the_api() {
    let fixture = fixture().await;
    let rm = registered_ref_mod(&fixture, b"RMOD-latent").await;
    let mut many = Vec::new();
    for index in 0..9 {
        many.push(json!({ "id": format!("{rm}_{index}") }));
    }
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": fixture.project_id, "model": "minimax_h3", "mode": "text_to_video",
            "prompt": "x", "refModIds": many
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error.to_string().contains("takes up to 8 RefMods"),
        "{error}"
    );
    let guide = |duration: f64| {
        json!({
            "projectId": fixture.project_id, "model": "minimax_h3", "mode": "extend_clip",
            "prompt": "x", "sourceClipAssetId": "clip_1", "duration": duration,
            "advanced": { "motionAnchorFrames": 124 }
        })
    };
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        guide(5.1667),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error.to_string().contains("leaves nothing"), "{error}");
    let (status, job) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        guide(5.875),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["advanced"]["motionAnchorFrames"], 124);
}

/// SW-6060 review: a MiniMax-H3 continuation is refused when the source clip's recorded size does
/// not match the render canvas's aspect ratio (the engine would cover-crop the guide and reframe
/// the shot), and admitted at the matching geometry.
#[tokio::test]
async fn h3_continuation_refuses_a_clip_whose_aspect_does_not_match_the_canvas() {
    let fixture = fixture().await;
    let project = fixture
        .state
        .project_store
        .get_project(&fixture.project_id)
        .unwrap();
    let root = std::path::PathBuf::from(&project.path);
    let rel = "assets/videos/tall.mp4";
    std::fs::create_dir_all(root.join("assets/videos")).unwrap();
    std::fs::write(root.join(rel), b"not decoded by the API").unwrap();
    fixture
        .state
        .project_store
        .persist_generated_asset(
            &fixture.project_id,
            "job",
            "set",
            &json!({
                "type": "video", "assetId": "clip_tall", "mediaPath": rel,
                "mimeType": "video/mp4", "width": 720, "height": 1280,
                "displayName": "tall.mp4", "createdAt": "2026-12-01T00:00:00Z",
                "mode": "text_to_video", "model": "minimax_h3", "adapter": "fixture",
                "prompt": "fixture"
            }),
        )
        .unwrap();
    let continuation = |width: u32, height: u32| {
        json!({
            "projectId": fixture.project_id, "model": "minimax_h3", "mode": "extend_clip",
            "prompt": "x", "sourceClipAssetId": "clip_tall", "width": width, "height": height
        })
    };
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        continuation(1344, 768),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error.to_string().contains("reframe at the seam"), "{error}");
    let (status, job) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        continuation(768, 1344),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
}
