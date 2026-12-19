//! rust-api jobs tests (split from tests.rs, sc-11217 F-030).
use super::support::*;
use crate::{validate_prompt_enhancement_fields, validate_prompt_enhancement_payload};

const JOBS_FIXTURE_REVISION: &str = "1111111111111111111111111111111111111111";

#[tokio::test]
async fn batch_image_tags_follow_the_durable_job_into_every_output() {
    let temp = tempfile::tempdir().unwrap();
    let (_app, state) = create_app_with_state(test_settings(&temp)).unwrap();
    let project = state.project_store.create_project("Tagged batch").unwrap();
    // A stored request models completion after the submitting browser has gone away.
    let job = state
        .jobs_store
        .create_job(crate::CreateJob {
            job_type: crate::JobType::ImageGenerate,
            project_id: Some(project.id.clone()),
            project_name: None,
            payload: json!({"prompt":"portrait", "tags":[" Portrait ", "portrait", "Reference"]})
                .as_object()
                .unwrap()
                .clone(),
            requested_gpu: "auto".into(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .unwrap();
    let facts = ["base", "upscaled"].map(|id| {
        json!({
            "assetId":id, "mediaPath":format!("assets/images/set/{id}.png"), "mimeType":"image/png",
            "displayName":id, "model":"test", "prompt":"portrait", "tags":["worker-tag"],
            "createdAt":"2026-11-30T00:00:00Z"
        })
    });
    let mut result = json!({"generationSetId":"set", "assetWrites":facts})
        .as_object()
        .unwrap()
        .clone();
    crate::jobs::persist_reported_assets(&state, &job.id, &mut result)
        .await
        .unwrap();
    assert_eq!(result["assets"].as_array().unwrap().len(), 2);
    for asset in result["assets"].as_array().unwrap() {
        assert_eq!(asset["tags"], json!(["portrait", "reference"]));
        let stored = state
            .project_store
            .get_asset(&project.id, asset["id"].as_str().unwrap())
            .unwrap();
        assert_eq!(stored["tags"], asset["tags"]);
    }
}

/// Menu and routing tests use deliberately small handwritten catalogs. Give their positive
/// source rows immutable revisions before exercising portable admission; keep missing-revision
/// refusal in its own test below instead of weakening the production boundary.
fn pin_handwritten_jobs_manifest(settings: &Settings) {
    let path = settings.config_dir.join("manifests/builtin.models.jsonc");
    let raw = std::fs::read_to_string(&path).expect("handwritten models manifest");
    let mut manifest: Value = serde_json::from_str(&strip_jsonc_comments(&raw))
        .expect("handwritten models manifest parses");
    for model in manifest["models"].as_array_mut().expect("models array") {
        for download in model["downloads"].as_array_mut().into_iter().flatten() {
            if download["provider"] != "huggingface" || download.get("revision").is_some() {
                continue;
            }
            let repo = download["repo"].as_str().expect("fixture repository");
            let shipped = sceneworks_core::builtin_manifests::builtin_model_entries()
                .iter()
                .flat_map(|entry| entry["downloads"].as_array().into_iter().flatten())
                .find(|row| row["repo"] == repo)
                .and_then(|row| row["revision"].as_str());
            download["revision"] = json!(shipped.unwrap_or(JOBS_FIXTURE_REVISION));
        }
    }
    std::fs::write(path, manifest.to_string()).expect("pinned fixture manifest writes");
}

/// A route fixture may customize UI or resource fields, but its executable model identity and
/// default package must remain a real registered native model with a pinned source closure.
fn use_shipped_default_image_package(manifest_dir: &std::path::Path, model_id: &str) {
    let path = manifest_dir.join("builtin.models.jsonc");
    let raw = std::fs::read_to_string(&path).expect("handwritten models manifest");
    let mut manifest: Value =
        serde_json::from_str(&strip_jsonc_comments(&raw)).expect("handwritten catalog parses");
    let shipped = sceneworks_core::builtin_manifests::builtin_model_entries()
        .iter()
        .find(|entry| entry["id"] == model_id)
        .expect("registered native fixture model");
    let default = shipped["downloads"]
        .as_array()
        .expect("shipped downloads")
        .iter()
        .find(|row| row["default"] == true)
        .expect("shipped default package");
    let row = manifest["models"]
        .as_array_mut()
        .expect("fixture models")
        .iter_mut()
        .find(|row| row["id"] == model_id)
        .expect("fixture model");
    for field in ["family", "adapter", "capabilities"] {
        row[field] = shipped[field].clone();
    }
    row["downloads"] = json!([default]);
    std::fs::write(path, manifest.to_string()).expect("native fixture package writes");
}

/// Preserve a small routing fixture's authored model fields and alternate downloads while
/// selecting the exact shipped default source declaration with its file selectors.
fn use_shipped_default_download(manifest_dir: &std::path::Path, model_id: &str) {
    let shipped = sceneworks_core::builtin_manifests::builtin_model_entry(model_id)
        .expect("shipped fixture model");
    let default = shipped
        .get("downloads")
        .and_then(Value::as_array)
        .and_then(|downloads| {
            downloads
                .iter()
                .find(|download| download["default"] == true)
        })
        .expect("shipped default download");
    let path = manifest_dir.join("builtin.models.jsonc");
    let raw = std::fs::read_to_string(&path).expect("fixture manifest reads");
    let mut manifest: Value =
        serde_json::from_str(&strip_jsonc_comments(&raw)).expect("fixture manifest parses");
    let row = manifest["models"]
        .as_array_mut()
        .expect("fixture models")
        .iter_mut()
        .find(|row| row["id"] == model_id)
        .expect("fixture model row");
    let downloads = row["downloads"].as_array_mut().expect("fixture downloads");
    if let Some(first) = downloads.first_mut() {
        assert_eq!(first["repo"], default["repo"]);
        *first = default.clone();
    } else {
        downloads.push(default.clone());
    }
    std::fs::write(path, manifest.to_string()).expect("fixture manifest writes");
}

fn pinned_jobs_fixture_metadata(
    selectors: &[String],
) -> Vec<sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile> {
    use sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile;
    let mut files = selectors
        .iter()
        .map(|selector| PortableArtifactFile {
            relative_path: std::path::PathBuf::from(selector.replace('*', "fixture.safetensors")),
            size_bytes: 1,
            sha256: format!("sha256:{}", "a".repeat(64)),
        })
        .collect::<Vec<_>>();
    files.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
    files.dedup_by(|left, right| left.relative_path == right.relative_path);
    files
}

fn install_pinned_jobs_fixture_metadata(state: &crate::AppState) {
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(true);
    *state.test_hooks.pinned_metadata_override.lock() =
        Some(std::sync::Arc::new(|_, _, selectors| {
            pinned_jobs_fixture_metadata(selectors)
        }));
}

fn jobs_fixture_app_with_pinned_metadata(
    settings: Settings,
) -> Result<(axum::Router, crate::AppState), sceneworks_core::jobs_store::JobsStoreError> {
    let (app, state) = create_app_with_state(settings)?;
    install_pinned_jobs_fixture_metadata(&state);
    Ok((app, state))
}

fn pinned_jobs_fixture_app_with_state(
    settings: Settings,
) -> Result<(axum::Router, crate::AppState), sceneworks_core::jobs_store::JobsStoreError> {
    pin_handwritten_jobs_manifest(&settings);
    jobs_fixture_app_with_pinned_metadata(settings)
}

fn pinned_jobs_fixture_app(
    settings: Settings,
) -> Result<axum::Router, sceneworks_core::jobs_store::JobsStoreError> {
    pinned_jobs_fixture_app_with_state(settings).map(|(app, _)| app)
}

#[tokio::test]
async fn handwritten_job_source_without_immutable_revision_still_fails_admission() {
    // By design a registered builtin's downloads come from the compiled registry, which pins every
    // row at build time, so a config-dir copy can no longer hand-write an unpinned source for one
    // (and a user row that is not an import is refused by provider registration before capture).
    // The admission rule this test owns is therefore exercised at the admission capture seam
    // itself: the registered krea_2_turbo carrier with its default download hand-edited to carry
    // no revision, or a mutable `main`, must fail closed with `model_artifact_incomplete`.
    let shipped = sceneworks_core::builtin_manifests::builtin_model_entry("krea_2_turbo")
        .expect("krea_2_turbo is registered");
    // One default package per OS: the MLX q8 on macOS and, since SW-7285, its Candle-native GGML
    // twin on Windows/Linux. Every one is hand-edited so no route can bind a pinned default.
    let default_indices: Vec<usize> = shipped["downloads"]
        .as_array()
        .expect("shipped downloads")
        .iter()
        .enumerate()
        .filter(|(_, row)| row["default"] == true)
        .map(|(index, _)| index)
        .collect();
    assert!(!default_indices.is_empty(), "shipped default package");
    for &default_index in &default_indices {
        assert!(
            shipped["downloads"][default_index]["revision"]
                .as_str()
                .is_some_and(|revision| revision.len() == 40),
            "the registered row itself is pinned"
        );
    }
    for revision in [None, Some("main")] {
        let temp = tempfile::tempdir().expect("temp dir");
        let (_, state) = create_app_with_state(test_settings(&temp)).expect("admission state");
        let mut entry = Value::Object(shipped.clone());
        for &default_index in &default_indices {
            let download = entry["downloads"][default_index]
                .as_object_mut()
                .expect("download row");
            match revision {
                Some(revision) => {
                    download.insert("revision".into(), json!(revision));
                }
                None => {
                    download.remove("revision");
                }
            }
        }
        let payload = json!({"projectId":"project-1","model":"krea_2_turbo",
            "mode":"text_to_image","prompt":"a lighthouse","count":1,
            "modelManifestEntry": entry});
        let error = crate::portable_admission::capture_portable_model_binding(
            &state,
            &crate::JobType::ImageGenerate,
            payload.as_object().unwrap(),
            "auto",
        )
        .await
        .expect_err("an unpinned hand-written source must not bind");
        assert_eq!(
            error.status,
            StatusCode::CONFLICT,
            "{revision:?}: {error:?}"
        );
        assert_eq!(
            error.code,
            Some("model_artifact_incomplete"),
            "{revision:?}"
        );
    }
}

#[tokio::test]
async fn wan_vace_fun_video_enqueue_keeps_a_pinned_source() {
    use sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile;

    fn pinned_metadata(selectors: &[String]) -> Vec<PortableArtifactFile> {
        selectors
            .iter()
            .map(|selector| PortableArtifactFile {
                relative_path: std::path::PathBuf::from(selector.replace('*', "model_index.json")),
                size_bytes: 1,
                sha256: format!("sha256:{}", "a".repeat(64)),
            })
            .collect()
    }

    let temp = tempfile::tempdir().expect("temp dir");
    let settings = test_settings(&temp);
    sceneworks_core::builtin_manifests::seed_builtin_manifests(
        &settings.config_dir,
        sceneworks_core::builtin_manifests::SeedMode::Overwrite,
    )
    .expect("builtin manifests seed");
    let (app, state) = create_app_with_state(settings).expect("app and state");
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(true);
    *state.test_hooks.video_platform_override.lock() = Some("macos");
    *state.test_hooks.pinned_metadata_override.lock() =
        Some(std::sync::Arc::new(|_, _, selectors| {
            pinned_metadata(selectors)
        }));
    let (_, project) = create_project(app.clone(), &"VACE pin regression").await;
    let (status, job) = request(
        app,
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project["id"],
            "model": "wan_2_2_vace_fun_14b",
            "mode": "replace_person",
            "prompt": "a person walks through a garden",
            "sourceClipAssetId": "clip-1",
            "personTrackId": "track-1",
            "characterId": "character-1"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["model"], "wan_2_2_vace_fun_14b");
}

#[test]
fn generation_dtos_preserve_unset_carrier_encoding() {
    let image: crate::dto::ImageJobRequest = serde_json::from_value(json!({
        "projectId": "project-1", "mode": "text_to_image", "prompt": "probe"
    }))
    .unwrap();
    let image = serde_json::to_value(image).unwrap();
    for key in ["sourceAssetId", "referenceAssetId", "maskAssetId"] {
        assert!(image.get(key).is_some_and(Value::is_null), "image {key}");
    }
    assert_eq!(image["referenceAssetIds"], json!([]));

    let video: crate::dto::VideoJobRequest = serde_json::from_value(json!({
        "projectId": "project-1", "mode": "text_to_video", "prompt": "probe"
    }))
    .unwrap();
    let video = serde_json::to_value(video).unwrap();
    for key in [
        "sourceAssetId",
        "lastFrameAssetId",
        "sourceClipAssetId",
        "bridgeRightClipAssetId",
        "referenceClipAssetId",
    ] {
        assert!(video.get(key).is_some_and(Value::is_null), "video {key}");
    }
    for key in ["referenceAssetIds", "sourceClipAssetIds"] {
        assert_eq!(video[key], json!([]), "video {key}");
    }
}

#[test]
fn image_and_video_jobs_accept_ten_loras_and_reject_eleven() {
    for count in [10, 11] {
        let loras: Vec<Value> = (0..count)
            .map(|index| json!({ "id": format!("style_{index}"), "weight": 1.0 }))
            .collect();
        let image = serde_json::from_value(json!({
            "projectId": "project-1",
            "model": "z_image_turbo",
            "mode": "text_to_image",
            "prompt": "a lighthouse",
            "loras": loras,
        }))
        .expect("image request parses");
        let video = serde_json::from_value(json!({
            "projectId": "project-1",
            "model": "minimax_h3",
            "mode": "text_to_video",
            "prompt": "a lighthouse",
            "loras": loras,
        }))
        .expect("video request parses");
        for result in [
            crate::validate_image_job(&image),
            crate::validate_video_job(&video),
        ] {
            if count == 10 {
                result.expect("ten LoRAs are accepted");
            } else {
                let error = result.expect_err("eleven LoRAs exceed the cap");
                assert_eq!(error.status, StatusCode::BAD_REQUEST);
                assert_eq!(error.detail, "loras must contain at most 10 entries");
            }
        }
    }
}

#[test]
fn vector_detail_default_allows_five_minutes_per_svg() {
    assert_eq!(
        crate::dto::VectorDetailBudget::default().max_wall_time_ms,
        300_000
    );
}

#[test]
fn terminal_model_lifecycle_jobs_invalidate_catalog_snapshots() {
    for job_type in [
        crate::JobType::ModelDownload,
        crate::JobType::ModelImport,
        crate::JobType::ModelConvert,
    ] {
        for status in [
            crate::JobStatus::Completed,
            crate::JobStatus::Failed,
            crate::JobStatus::Canceled,
            crate::JobStatus::Interrupted,
        ] {
            assert!(
                crate::jobs::terminal_model_job_changes_catalog(&job_type, &status),
                "{job_type:?} {status:?} may change install state"
            );
        }
        assert!(!crate::jobs::terminal_model_job_changes_catalog(
            &job_type,
            &crate::JobStatus::Running
        ));
    }
    assert!(!crate::jobs::terminal_model_job_changes_catalog(
        &crate::JobType::ImageGenerate,
        &crate::JobStatus::Completed
    ));
}

#[tokio::test]
async fn worker_termination_refreshes_warm_model_catalog_after_artifact_mutation() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    single_model_manifest(&config_dir, "crashed_model", "crashed/model");
    let (app, state) =
        create_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(true);
    crate::test_reset_catalog_build_counters();

    let (status, warm) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(warm[0]["installState"], "missing");
    assert_eq!(crate::test_model_catalog_builds(), 1);

    request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        json!({
            "workerId": "download-worker",
            "gpuId": "cpu",
            "gpuName": null,
            "capabilities": ["model_download"],
            "loadedModels": []
        }),
    )
    .await;
    let (status, created) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "model_download",
            "payload": { "modelId": "crashed_model" },
            "requestedGpu": "auto"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let job_id = created["id"].as_str().expect("job id is string");
    let (status, claim) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        json!({ "workerId": "download-worker" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(claim["job"]["id"], job_id);

    let marker_dir = temp_dir.path().join("data/models/crashed__model");
    std::fs::create_dir_all(&marker_dir).expect("model marker dir creates");
    std::fs::write(marker_dir.join(".sceneworks-download-complete.json"), "{}")
        .expect("model marker writes");

    let (status, failed) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/download-worker/terminated",
        json!({ "signal": 9, "exitCode": null }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(failed["status"], "failed");

    let (status, refreshed) = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(refreshed[0]["installState"], "installed");
    assert_eq!(
        crate::test_model_catalog_builds(),
        2,
        "worker termination must invalidate a warm install-state snapshot"
    );
}

#[tokio::test]
async fn stale_worker_sweep_refreshes_warm_model_catalog_after_artifact_mutation() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    single_model_manifest(&config_dir, "stale_model", "stale/model");
    let mut settings = test_settings(&temp_dir);
    settings.worker_timeout_seconds = 1;
    let jobs_db_path = settings.jobs_db_path.clone();
    let (app, state) = create_app_with_state(settings).expect("app and state create");
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(true);
    crate::test_reset_catalog_build_counters();

    let (status, warm) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(warm[0]["installState"], "missing");
    assert_eq!(crate::test_model_catalog_builds(), 1);

    request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        json!({
            "workerId": "import-worker",
            "gpuId": "cpu",
            "gpuName": null,
            "capabilities": ["model_import"],
            "loadedModels": []
        }),
    )
    .await;
    let (status, created) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "model_import",
            "payload": { "modelId": "stale_model" },
            "requestedGpu": "auto"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let job_id = created["id"].as_str().expect("job id is string");
    let (status, claim) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        json!({ "workerId": "import-worker" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(claim["job"]["id"], job_id);

    let marker_dir = temp_dir.path().join("data/models/stale__model");
    std::fs::create_dir_all(&marker_dir).expect("model marker dir creates");
    std::fs::write(marker_dir.join(".sceneworks-download-complete.json"), "{}")
        .expect("model marker writes");

    let connection = rusqlite::Connection::open(jobs_db_path).expect("jobs db opens");
    let updated = connection
        .execute(
            "update workers set last_seen_at = '2000-01-01T00:00:00Z' where id = ?1",
            rusqlite::params!["import-worker"],
        )
        .expect("worker timestamp ages");
    assert_eq!(updated, 1);
    drop(connection);

    let (status, _) = request(app.clone(), "GET", "/api/v1/queue", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let (status, interrupted) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{job_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(interrupted["status"], "interrupted");

    let (status, refreshed) = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(refreshed[0]["installState"], "installed");
    assert_eq!(
        crate::test_model_catalog_builds(),
        2,
        "stale-worker interruption must invalidate a warm install-state snapshot"
    );
}

/// F-003 / sc-11159: a path-traversal `model` id is rejected at the POST boundary for BOTH
/// the image and video enqueue lanes (before any job is created), closing the remote
/// arbitrary-write primitive the worker filename builders would otherwise expose.
#[tokio::test]
async fn image_and_video_jobs_reject_path_unsafe_model_id() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    for (endpoint, mode) in [
        ("/api/v1/image/jobs", "text_to_image"),
        ("/api/v1/video/jobs", "text_to_video"),
    ] {
        for evil in ["../../../../etc/passwd", "..\\..\\evil", "/abs/pwn", "a/b"] {
            let (status, body) = request(
                app.clone(),
                "POST",
                endpoint,
                json!({
                    "projectId": "project-1",
                    "mode": mode,
                    "prompt": "a fox",
                    "model": evil,
                }),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{endpoint} {evil:?}");
            assert!(
                body["detail"]
                    .as_str()
                    .unwrap_or_default()
                    .contains("model must be a plain model id"),
                "{endpoint} {evil:?}: unexpected error {body}"
            );
        }
    }
}

/// sc-12305: the generic `POST /api/v1/jobs` enqueues `type` + payload verbatim — no
/// manifest resolution — so a generation job through that door carries no
/// `modelManifestEntry` and silently renders off-bucket (see the
/// `mochi_without_manifest_entry_*` test in `video_request.rs` for the exact geometry).
/// Every job type whose typed route injects an entry must be rejected here, pointed at
/// that route. Covers image as well as video: `image_request.rs` reads the entry the same way.
#[tokio::test]
async fn generic_jobs_route_rejects_generation_types_with_their_typed_route() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    for (job_type, typed_route) in [
        ("image_generate", "/api/v1/image/jobs"),
        ("image_edit", "/api/v1/image/jobs"),
        ("video_generate", "/api/v1/video/jobs"),
        ("video_extend", "/api/v1/video/jobs"),
        ("video_bridge", "/api/v1/video/jobs"),
        ("person_replace", "/api/v1/video/jobs"),
        // Vector Studio is a typed `vector_generate` capability. `image_to_svg` is a payload
        // mode owned by its dedicated fixture route, never a generic job type.
        ("vector_generate", "/api/v1/image/vectorize/jobs"),
        // Audio Studio (sc-13404): the audio route injects the model's manifest entry too, so an
        // `audio_generate` job enqueued raw through the generic route must be rejected the same way.
        ("audio_generate", "/api/v1/audio/jobs"),
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            json!({
                "type": job_type,
                "projectId": "project-1",
                "requestedGpu": "auto",
                "payload": { "model": "mochi_1", "prompt": "a fox", "width": 848, "height": 480 },
            }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{job_type} must be rejected"
        );
        let detail = body["detail"].as_str().unwrap_or_default();
        assert!(
            detail.contains(typed_route),
            "{job_type}: error must name {typed_route}, got {body}"
        );
    }
}

fn write_vector_test_manifest(config_dir: &std::path::Path, capabilities: &[&str]) {
    write_vector_test_manifest_with_provider_state(config_dir, capabilities, true);
}

fn write_vector_test_manifest_with_provider_state(
    config_dir: &std::path::Path,
    capabilities: &[&str],
    provider_available: bool,
) {
    std::fs::create_dir_all(config_dir).expect("manifest dir creates");
    let provider = |id| {
        if provider_available {
            json!({ "id": id, "available": true })
        } else {
            json!({ "id": id, "available": false, "reason": "pending_terminal_inference_pin" })
        }
    };
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        serde_json::to_vec_pretty(&json!({
            "schemaVersion": 1,
            "models": [{
                "id": "starvector_test",
                "name": "StarVector test",
                "type": "vector",
                "family": "starvector",
                "adapter": "starvector",
                "capabilities": capabilities,
                "vector": { "providers": {
                    "mlx": provider("mlx-starvector-1b"),
                    "candle": provider("candle-starvector-1b")
                } },
                "downloads": [{
                    "provider": "huggingface",
                    "repo": "SceneWorks/starvector-test",
                    "revision": "2222222222222222222222222222222222222222",
                    "files": ["config.json", "model.safetensors"]
                }],
            }],
        }))
        .expect("manifest serializes"),
    )
    .expect("builtin models write");
    write_empty_sibling_manifests(config_dir);
    let installed = config_dir
        .parent()
        .and_then(std::path::Path::parent)
        .expect("test root")
        .join("data/models/SceneWorks__starvector-test");
    std::fs::create_dir_all(&installed).expect("test vector install dir creates");
    std::fs::write(installed.join(".sceneworks-download-complete.json"), b"{}")
        .expect("test vector receipt writes");
    std::fs::write(installed.join("config.json"), b"{}").expect("test config writes");
    std::fs::write(installed.join("model.safetensors"), b"weights").expect("test weights write");
}

fn write_vector_workflow_test_manifest(
    config_dir: &std::path::Path,
    vector_revision: &str,
) -> sceneworks_core::hf_home::test_support::CacheRootGuard {
    let root = config_dir
        .parent()
        .and_then(std::path::Path::parent)
        .expect("test root");
    let data = root.join("data");
    let guard = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
        data.clone(),
        root.join("test-hub"),
    );
    let spec = sceneworks_core::registry::builtin_model_spec("flux_schnell")
        .expect("registered raster model");
    let mut raster = spec.project(None);
    // The row THIS host installs: the MLX re-host on macOS, the Candle-native GGML twin off-Mac
    // (SW-7285).
    sceneworks_core::model_artifacts::artifact_selection::retain_downloads_for_os(
        &mut raster,
        API_HOST_OS,
    );
    let download = raster["downloads"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["default"] == true)
        .expect("default raster variant");
    let snapshot = sceneworks_core::hf_home::huggingface_repo_cache_path(
        &data,
        download["repo"].as_str().unwrap(),
    )
    .unwrap()
    .join("snapshots")
    .join(download["revision"].as_str().unwrap())
    .join(download["variant"].as_str().unwrap());
    // The workflow requires an installed raster model. Materialize its declared tier in the
    // fixture's private hub; the metadata-only tests never open or execute these weights.
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::write(
        snapshot.join("model_index.json"),
        serde_json::to_vec(&json!({
            "_class_name":"FluxPipeline", "transformer":["diffusers","FluxTransformer2DModel"],
            "vae":["diffusers","AutoencoderKL"], "text_encoder":["transformers","CLIPTextModel"],
            "text_encoder_2":["transformers","T5EncoderModel"]
        }))
        .unwrap(),
    )
    .unwrap();
    for component in ["transformer", "vae", "text_encoder", "text_encoder_2"] {
        let dir = snapshot.join(component);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        std::fs::write(dir.join("model.safetensors"), b"fixture").unwrap();
    }
    std::fs::create_dir_all(config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        serde_json::to_vec_pretty(&json!({
            "schemaVersion": 1,
            "models": [
                raster,
                {
                    "id": "starvector_test",
                    "name": "Vector test",
                    "type": "vector",
                    "family": "starvector",
                    "adapter": "starvector",
                    "capabilities": ["image_to_svg"],
                    "vector": {
                        "acceptsTextGuidance": false,
                        "providers": {
                            "mlx": { "id": "mlx-starvector-test", "available": true },
                            "candle": { "id": "candle-starvector-test", "available": true }
                        }
                    },
                    "downloads": [{
                        "provider": "huggingface",
                        "repo": "SceneWorks/vector-workflow-test",
                        "revision": vector_revision,
                        "files": ["config.json", "model.safetensors"]
                    }]
                }
            ]
        }))
        .expect("manifest serializes"),
    )
    .expect("builtin models write");
    write_empty_sibling_manifests(config_dir);
    let installed = data.join("models/SceneWorks__vector-workflow-test");
    std::fs::create_dir_all(&installed).expect("workflow install dir creates");
    std::fs::write(installed.join(".sceneworks-download-complete.json"), b"{}")
        .expect("workflow receipt writes");
    std::fs::write(installed.join("config.json"), b"{}").expect("config writes");
    std::fs::write(installed.join("model.safetensors"), b"fixture").expect("weights write");
    guard
}

async fn vector_workflow_metadata_server() -> (String, tokio::task::JoinHandle<()>) {
    use sha2::{Digest, Sha256};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("pinned vector metadata listener");
    let base_url = format!(
        "http://{}",
        listener.local_addr().expect("listener address")
    );
    let model_index = serde_json::to_vec(&json!({
        "_class_name":"FluxPipeline", "transformer":["diffusers","FluxTransformer2DModel"],
        "vae":["diffusers","AutoencoderKL"], "text_encoder":["transformers","CLIPTextModel"],
        "text_encoder_2":["transformers","T5EncoderModel"]
    }))
    .expect("model index serializes");
    let mut files = vec![
        ("config.json".to_owned(), b"{}".to_vec()),
        ("model.safetensors".to_owned(), b"fixture".to_vec()),
        ("q4/model_index.json".to_owned(), model_index),
    ];
    for component in ["transformer", "vae", "text_encoder", "text_encoder_2"] {
        files.push((format!("q4/{component}/config.json"), b"{}".to_vec()));
        files.push((
            format!("q4/{component}/model.safetensors"),
            b"fixture".to_vec(),
        ));
    }
    for tier in ["q8", "bf16"] {
        files.push((format!("{tier}/model.safetensors"), b"fixture".to_vec()));
    }
    let tree = Value::Array(
        files
            .into_iter()
            .map(|(path, bytes)| {
                json!({"type":"file","path":path,"size":bytes.len(),
                    "lfs":{"oid":format!("{:x}", Sha256::digest(&bytes))}})
            })
            .collect(),
    );
    let app = axum::Router::new().fallback(move || {
        let tree = tree.clone();
        async move { axum::Json(tree) }
    });
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("metadata server");
    });
    (base_url, server)
}

async fn uncataloged_convert_metadata_server() -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("conversion metadata listener");
    let base_url = format!(
        "http://{}",
        listener.local_addr().expect("listener address")
    );
    let app = axum::Router::new().fallback(|uri: axum::http::Uri| async move {
        if uri.path().ends_with("/revision/main") {
            axum::Json(json!({"sha":"4444444444444444444444444444444444444444"}))
        } else {
            axum::Json(json!([{
                "type":"file", "path":"diffusion_pytorch_model.safetensors", "size":7,
                "lfs":{"oid":"f16d05ec6b29248d2c61adb1e9263f78e4f7bace1b955014a2d17872cfe4064d"}
            }]))
        }
    });
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("metadata server");
    });
    (base_url, server)
}

#[test]
fn prompt_vector_revision_identity_rejects_mutable_missing_and_conflicting_primaries() {
    let revision = "1111111111111111111111111111111111111111";
    assert_eq!(
        crate::generation::authoritative_workflow_revision(&json!({
            "downloads": [{ "revision": revision }]
        }))
        .expect("one immutable revision"),
        revision
    );
    for downloads in [
        json!([]),
        json!([{ "revision": "main" }]),
        json!([{ "revision": revision }, { "revision": "main" }]),
        json!([
            { "revision": revision },
            { "revision": "2222222222222222222222222222222222222222" }
        ]),
    ] {
        let error = crate::generation::authoritative_workflow_revision(&json!({
            "downloads": downloads
        }))
        .expect_err("ambiguous identity refuses");
        assert_eq!(error.code, Some("vector_workflow_artifact_ambiguous"));
    }

    // SW-7285: a platform-split family's identity is the default tier set THIS host installs.
    let mlx = "3333333333333333333333333333333333333333";
    let twin = "4444444444444444444444444444444444444444";
    let split = json!({ "downloads": [
        { "repo": "SceneWorks/fam-mlx", "revision": mlx, "variant": "q4", "default": true, "platforms": ["macos"] },
        { "repo": "SceneWorks/fam-candle", "revision": twin, "variant": "q4", "default": true, "platforms": ["windows", "linux"] },
        { "repo": "SceneWorks/fam-mlx", "revision": mlx, "variant": "q8", "platforms": ["macos"] },
        { "repo": "SceneWorks/fam-candle", "revision": twin, "variant": "q8", "platforms": ["windows", "linux"] },
        { "repo": "SceneWorks/fam-mlx", "revision": mlx, "variant": "bf16" }
    ]});
    for (os, expected) in [("macos", mlx), ("windows", twin), ("linux", twin)] {
        assert_eq!(
            crate::generation::authoritative_workflow_revision_on(&split, os)
                .expect("the host's default tier set"),
            expected,
            "{os}"
        );
    }
    // The shipped raster default binds the twin's pin off-Mac and the MLX pin on macOS.
    let schnell = Value::Object(
        sceneworks_core::builtin_manifests::builtin_model_entry("flux_schnell")
            .expect("flux_schnell is registered")
            .clone(),
    );
    assert_eq!(
        crate::generation::authoritative_workflow_revision_on(&schnell, "windows").unwrap(),
        "dfe21c043c813ae79662c2ca7e5434f599015dfd"
    );
    assert_eq!(
        crate::generation::authoritative_workflow_revision_on(&schnell, "macos").unwrap(),
        "bba3ae01dfd94089f173c05edd4e1a4c551f2599"
    );
    // Two revisions inside the default repository still refuse, as does a second visible default.
    for downloads in [
        json!([
            { "repo": "a/b", "revision": mlx, "variant": "q4", "default": true },
            { "repo": "a/b", "revision": twin, "variant": "q8" }
        ]),
        json!([
            { "repo": "a/b", "revision": mlx, "variant": "q4", "default": true },
            { "repo": "a/c", "revision": twin, "variant": "q4", "default": true }
        ]),
    ] {
        let error = crate::generation::authoritative_workflow_revision_on(
            &json!({ "downloads": downloads }),
            "windows",
        )
        .expect_err("ambiguous identity refuses");
        assert_eq!(error.code, Some("vector_workflow_artifact_ambiguous"));
    }
}

#[test]
fn prompt_vector_intermediate_ownership_is_server_authored_and_worker_facts_are_replaced() {
    let public_request: crate::dto::ImageJobRequest = serde_json::from_value(json!({
        "projectId": "project-1",
        "prompt": "ordinary image",
        "workflowParentId": "job_forged",
        "workflowId": "vwf_forged"
    }))
    .expect("image request parses");
    assert!(public_request.workflow_parent_id.is_none());
    assert!(public_request.workflow_id.is_none());

    let payload = json!({
        "workflowParentId": "job_parent1",
        "workflowId": "vwf_workflow1"
    })
    .as_object()
    .expect("payload object")
    .clone();
    let mut writes = vec![json!({
        "assetId": "asset-1",
        "vectorWorkflowOwnership": {
            "workflowId": "vwf_worker_forgery",
            "parentJobId": "job_worker_forgery"
        }
    })];
    crate::jobs::stamp_vector_workflow_asset_writes(
        &crate::JobType::ImageGenerate,
        &payload,
        "job_child1",
        &mut writes,
    );
    assert_eq!(
        writes[0]["vectorWorkflowOwnership"],
        json!({
            "role": "retained_intermediate",
            "publication": "unpublished",
            "workflowId": "vwf_workflow1",
            "parentJobId": "job_parent1",
            "childJobId": "job_child1",
            "hidden": true,
        })
    );

    crate::jobs::stamp_vector_workflow_asset_writes(
        &crate::JobType::VideoGenerate,
        &payload,
        "job_child1",
        &mut writes,
    );
    assert!(writes[0].get("vectorWorkflowOwnership").is_none());
}

#[tokio::test]
async fn prompt_vector_workflow_persists_a_nonclaimable_parent_and_cancel_cascades() {
    let (base_url, metadata_server) = vector_workflow_metadata_server().await;
    let _metadata_env = HfCacheEnvGuard::set(&[("SCENEWORKS_HUGGINGFACE_BASE_URL", &base_url)]);
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let _cache_root = write_vector_workflow_test_manifest(
        &temp_dir.path().join("config/manifests"),
        "2222222222222222222222222222222222222222",
    );
    let (app, state) = create_app_with_state(test_settings(&temp_dir)).expect("app creates");
    *state.test_hooks.huggingface_base_url.lock() = Some(base_url.clone());
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Prompt vectors").await;
    let project_id = project["id"].as_str().expect("project id");

    let (status, parent) = request(
        app.clone(),
        "POST",
        "/api/v1/image/vectorize/prompt/jobs",
        json!({
            "projectId": project_id,
            "prompt": "a geometric fox mark",
            "negativePrompt": "photographic texture",
            "rasterModel": "flux_schnell",
            "vectorModel": "starvector_test",
            "seed": 17,
            "sampling": { "seed": 91 },
            "detailBudget": {
                "maxNewTokens": 2048,
                "maxSvgBytes": 131072,
                "maxWallTimeMs": 60000
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{parent}");
    assert_eq!(parent["type"], "vector_generate");
    assert_eq!(parent["status"], "pending_workflow");
    assert_eq!(parent["stage"], "pending_workflow");
    assert!(parent["payload"]["sourceAssetId"].is_null());
    let workflow = &parent["payload"]["workflow"];
    assert_eq!(workflow["kind"], "create_from_prompt");
    assert_eq!(workflow["disclosure"], "raster_to_vector");
    assert_eq!(
        workflow["intermediateVisibility"],
        "hidden_retained_on_success"
    );
    assert_eq!(
        workflow["rasterStage"]["revision"],
        registered_entry_for_api_host("flux_schnell")["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .find(|d| d["default"] == true)
            .unwrap()["revision"]
    );
    assert_eq!(
        workflow["vectorStage"]["revision"],
        "2222222222222222222222222222222222222222"
    );
    assert_eq!(workflow["vectorStage"]["mode"], "image_to_svg");
    assert_eq!(parent["payload"]["sampling"]["seed"], 91);
    assert_eq!(workflow["vectorStage"]["sampling"]["seed"], 91);
    let parent_id = parent["id"].as_str().expect("parent id");
    let child_id = workflow["childJobId"].as_str().expect("child id");

    let (_, child) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{child_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(child["type"], "image_generate");
    assert_eq!(child["status"], "queued");
    assert_eq!(child["payload"]["workflowParentId"], parent_id);
    assert_eq!(child["payload"]["workflowId"], workflow["id"]);

    let (status, canceled) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{parent_id}/cancel"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(canceled["status"], "canceled");
    let (_, child) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{child_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(child["status"], "canceled");
    let (_, assets) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/assets"),
        Value::Null,
    )
    .await;
    assert!(assets.as_array().expect("assets").is_empty());

    let (_, bulk_parent) = request(
        app.clone(),
        "POST",
        "/api/v1/image/vectorize/prompt/jobs",
        json!({
            "projectId": project_id,
            "prompt": "a monoline heron",
            "rasterModel": "flux_schnell",
            "vectorModel": "starvector_test"
        }),
    )
    .await;
    let bulk_parent_id = bulk_parent["id"].as_str().expect("bulk parent id");
    let bulk_child_id = bulk_parent["payload"]["workflow"]["childJobId"]
        .as_str()
        .expect("bulk child id");
    let (status, bulk) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/cancel-pending",
        json!({ "projectId": project_id }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{bulk}");
    assert_eq!(bulk["canceled"], 2);
    for id in [bulk_parent_id, bulk_child_id] {
        let (_, canceled) = request(
            app.clone(),
            "GET",
            &format!("/api/v1/jobs/{id}"),
            Value::Null,
        )
        .await;
        assert_eq!(canceled["status"], "canceled");
    }
    metadata_server.abort();
}

#[tokio::test]
async fn prompt_vector_replay_creates_both_stages_anew_and_revision_drift_is_typed() {
    let (base_url, metadata_server) = vector_workflow_metadata_server().await;
    let _metadata_env = HfCacheEnvGuard::set(&[("SCENEWORKS_HUGGINGFACE_BASE_URL", &base_url)]);
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let _cache_root = write_vector_workflow_test_manifest(
        &temp_dir.path().join("config/manifests"),
        "2222222222222222222222222222222222222222",
    );
    let (app, state) = create_app_with_state(test_settings(&temp_dir)).expect("app creates");
    *state.test_hooks.huggingface_base_url.lock() = Some(base_url.clone());
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Prompt replay").await;
    let project_id = project["id"].as_str().expect("project id");
    let body = json!({
        "projectId": project_id,
        "prompt": "a single-line owl",
        "rasterModel": "flux_schnell",
        "vectorModel": "starvector_test",
        "seed": 23
    });
    let (status, original) = request(
        app.clone(),
        "POST",
        "/api/v1/image/vectorize/prompt/jobs",
        body.clone(),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{original}");
    let original_id = original["id"].as_str().expect("original id");
    let original_child = original["payload"]["workflow"]["childJobId"]
        .as_str()
        .expect("original child");
    let original_vector_seed = original["payload"]["sampling"]["seed"]
        .as_u64()
        .expect("omitted vector seed resolves before workflow persistence");
    assert_eq!(
        original["payload"]["workflow"]["vectorStage"]["sampling"]["seed"],
        original_vector_seed
    );
    // The original immutable revision and file ledger are already frozen in the parent and
    // child. A replay must not depend on a second publisher metadata request.
    metadata_server.abort();

    let (status, replay) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{original_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{replay}");
    assert_eq!(replay["sourceJobId"], original_id);
    assert_eq!(replay["attempts"], 2);
    assert_ne!(replay["id"], original["id"]);
    assert_ne!(
        replay["payload"]["workflow"]["id"],
        original["payload"]["workflow"]["id"]
    );
    assert_ne!(replay["payload"]["workflow"]["childJobId"], original_child);
    assert_eq!(replay["payload"]["sampling"]["seed"], original_vector_seed);
    assert_eq!(
        replay["payload"]["workflow"]["vectorStage"]["sampling"]["seed"],
        original_vector_seed
    );
    assert_eq!(
        replay["payload"]["workflow"]["rasterStage"]["revision"],
        original["payload"]["workflow"]["rasterStage"]["revision"]
    );
    assert_eq!(
        replay["payload"]["workflow"]["vectorStage"]["revision"],
        original["payload"]["workflow"]["vectorStage"]["revision"]
    );

    let (_, before) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(before.as_array().expect("jobs").len(), 4);
    let mut drifted = body;
    drifted["expectedRasterRevision"] = json!("3333333333333333333333333333333333333333");
    drifted["expectedVectorRevision"] = json!("2222222222222222222222222222222222222222");
    let (status, drift) = request(
        app.clone(),
        "POST",
        "/api/v1/image/vectorize/prompt/jobs",
        drifted,
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{drift}");
    assert_eq!(drift["code"], "vector_workflow_revision_drift");
    assert_eq!(drift["context"]["stage"], "raster");
    let (_, after) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(after.as_array().expect("jobs").len(), 4);
}

#[tokio::test]
async fn vector_parent_without_linked_child_replays_its_frozen_raster_after_catalog_drift() {
    let (base_url, metadata_server) = vector_workflow_metadata_server().await;
    let _metadata_env = HfCacheEnvGuard::set(&[("SCENEWORKS_HUGGINGFACE_BASE_URL", &base_url)]);
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    let _cache_root = write_vector_workflow_test_manifest(
        &config_dir,
        "2222222222222222222222222222222222222222",
    );
    let settings = test_settings(&temp_dir);
    let (app, state) = create_app_with_state(settings.clone()).expect("app creates");
    *state.test_hooks.huggingface_base_url.lock() = Some(base_url.clone());
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Frozen vector").await;
    let (status, original) = request(
        app,
        "POST",
        "/api/v1/image/vectorize/prompt/jobs",
        json!({
            "projectId": project["id"], "prompt":"an angular fox",
            "rasterModel":"flux_schnell", "vectorModel":"starvector_test"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{original}");
    let original_id = original["id"].as_str().expect("parent id");
    let connection = rusqlite::Connection::open(&settings.jobs_db_path).expect("jobs db opens");
    let (raw_payload, raw_binding): (String, String) = connection
        .query_row(
            "SELECT payload_json, portable_model_binding_json FROM jobs WHERE id = ?1",
            [original_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .expect("frozen parent exists");
    let binding: Value = serde_json::from_str(&raw_binding).expect("binding JSON");
    for route in binding["routes"].as_object().expect("routes").values() {
        let slots = route["models"]
            .as_array()
            .expect("models")
            .iter()
            .filter_map(|model| model["slot"].as_str())
            .collect::<std::collections::BTreeSet<_>>();
        assert!(
            slots.contains("modelManifestEntries/0"),
            "raster source must be frozen before child creation"
        );
    }
    let mut parent_payload: Value = serde_json::from_str(&raw_payload).expect("payload JSON");
    parent_payload["workflow"]["childJobId"] = Value::Null;
    connection
        .execute(
            "UPDATE jobs SET payload_json = ?1 WHERE id = ?2",
            rusqlite::params![parent_payload.to_string(), original_id],
        )
        .expect("simulate parent persisted before child link");
    drop(connection);
    let manifest_path = config_dir.join("builtin.models.jsonc");
    let manifest = std::fs::read_to_string(&manifest_path).expect("manifest reads");
    std::fs::write(
        &manifest_path,
        manifest.replace(
            "2222222222222222222222222222222222222222",
            "3333333333333333333333333333333333333333",
        ),
    )
    .expect("catalog HEAD drifts");
    let replay_app = create_app(settings.clone()).expect("fresh catalog app creates");
    let (status, replay) = request(
        replay_app.clone(),
        "POST",
        &format!("/api/v1/jobs/{original_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{replay}");
    assert_eq!(
        replay["payload"]["workflow"]["vectorStage"]["revision"],
        "2222222222222222222222222222222222222222"
    );
    let child_id = replay["payload"]["workflow"]["childJobId"]
        .as_str()
        .expect("replayed child id");
    let (_, child) = request(
        replay_app,
        "GET",
        &format!("/api/v1/jobs/{child_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(child["type"], "image_generate");
    assert_eq!(child["payload"]["modelManifestEntry"]["id"], "flux_schnell");
    let mut removed: Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest_path).expect("manifest reads"))
            .expect("manifest JSON");
    removed["models"]
        .as_array_mut()
        .expect("model array")
        .retain(|model| model["id"] != "starvector_test");
    std::fs::write(&manifest_path, removed.to_string())
        .expect("remove current vector registration");
    let blocked_app = create_app(settings).expect("fresh policy app creates");
    let (status, blocked) = request(
        blocked_app,
        "POST",
        &format!("/api/v1/jobs/{original_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{blocked}");
    metadata_server.abort();
}

#[tokio::test]
async fn vector_route_resolves_default_seed_once_and_preserves_explicit_and_replayed_seeds() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_vector_test_manifest(
        &temp_dir.path().join("config/manifests"),
        &["image_to_svg", "text_to_svg"],
    );
    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Vector seed persistence").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let (status, source) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "source.png",
        "image/png",
        b"png-bytes",
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{source}");
    let source_asset_id = source["id"].as_str().expect("source id").to_owned();

    let (status, generated) = request(
        app.clone(),
        "POST",
        "/api/v1/image/vectorize/jobs",
        json!({
            "projectId": project_id,
            "mode": "image_to_svg",
            "model": "starvector_test",
            "sourceAssetId": source_asset_id
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{generated}");
    assert_eq!(
        generated["payload"]["sampling"]["temperature"],
        json!(0.2_f32)
    );
    let generated_seed = generated["payload"]["sampling"]["seed"]
        .as_u64()
        .expect("default request persists a resolved seed");
    u32::try_from(generated_seed).expect("server-generated seed remains exactly representable");
    let generated_id = generated["id"].as_str().expect("job id");
    for operation in ["retry", "duplicate"] {
        let (status, replay) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{generated_id}/{operation}"),
            json!({"payloadChanges": {}}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{operation}: {replay}");
        assert_eq!(
            replay["payload"]["sampling"]["seed"], generated_seed,
            "{operation} must reuse the persisted effective seed"
        );
    }

    let (status, explicit) = request(
        app,
        "POST",
        "/api/v1/image/vectorize/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_svg",
            "model": "starvector_test",
            "prompt": "a minimal seed mark",
            "sampling": { "seed": 42 }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{explicit}");
    assert_eq!(explicit["payload"]["sampling"]["seed"], 42);
}

#[tokio::test]
async fn vector_route_reports_typed_unavailable_backend_before_enqueue() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_vector_test_manifest_with_provider_state(
        &temp_dir.path().join("config/manifests"),
        &["image_to_svg"],
        false,
    );
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Vector").await;
    let project_id = project["id"].as_str().expect("project id");
    let (_, source) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "source.png",
        "image/png",
        b"png-bytes",
    )
    .await;
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/vectorize/jobs",
        json!({
            "projectId": project_id,
            "mode": "image_to_svg",
            "model": "starvector_test",
            "sourceAssetId": source["id"]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body["code"], "vector_backend_unavailable");
    assert_eq!(body["context"]["reason"], "pending_terminal_inference_pin");
    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert!(jobs.as_array().expect("jobs").is_empty());
}

#[test]
fn builtin_starvector_manifests_are_exact_native_image_to_svg_closures() {
    let cases = [
        (
            "starvector_1b",
            "1b",
            "380ab95d25a8e9ab1dc825debe238b4953ae13b9",
            5_147_481_592u64,
            5_142_705_320u64,
            true,
            None,
            json!([
                "README.md",
                "added_tokens.json",
                "config.json",
                "merges.txt",
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
                "model.safetensors.index.json",
                "preprocessor_config.json",
                "processor_config.json",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json"
            ]),
        ),
        (
            "starvector_8b",
            "8b",
            "518beea8dcb5f7a37c5911e92d1d62a76beee7f9",
            15_015_835_105u64,
            15_014_294_040u64,
            true,
            None,
            json!([
                "README.md",
                "added_tokens.json",
                "config.json",
                "merges.txt",
                "model-00001-of-00004.safetensors",
                "model-00002-of-00004.safetensors",
                "model-00003-of-00004.safetensors",
                "model-00004-of-00004.safetensors",
                "model.safetensors.index.json",
                "preprocessor_config.json",
                "processor_config.json",
                "special_tokens_map.json",
                "tokenizer_config.json",
                "vocab.json"
            ]),
        ),
    ];

    for (
        id,
        tier,
        revision,
        closure_bytes,
        static_floor_bytes,
        provider_available,
        provider_reason,
        files,
    ) in cases
    {
        let model = crate::models::embedded_builtin_catalog_entry(|entry| {
            entry.get("id").and_then(Value::as_str) == Some(id)
        })
        .expect("embedded manifest parses")
        .unwrap_or_else(|| panic!("{id} entry exists"));
        assert_eq!(model["type"], "vector");
        assert_eq!(model["capabilities"], json!(["image_to_svg"]));
        assert_eq!(model["adapter"], "starvector");
        assert_eq!(model["vector"]["acceptsTextGuidance"], false);
        assert!(model["capabilities"]
            .as_array()
            .expect("capabilities")
            .iter()
            .all(|capability| capability != "text_to_svg"));
        for backend in ["mlx", "candle"] {
            assert_eq!(
                model["vector"]["providers"][backend]["id"],
                format!("{backend}-starvector-{tier}")
            );
            assert_eq!(
                model["vector"]["providers"][backend]["available"],
                provider_available
            );
            assert_eq!(
                model["vector"]["providers"][backend]
                    .get("reason")
                    .and_then(Value::as_str),
                provider_reason
            );
        }
        assert_eq!(model["vector"]["deviceAdmission"]["schemaVersion"], 1);
        assert_eq!(
            model["vector"]["deviceAdmission"]["basis"],
            "exact_safetensors_bytes"
        );
        assert_eq!(model["vector"]["deviceAdmission"]["measured"], false);
        assert_eq!(
            model["vector"]["deviceAdmission"]["staticWeightFloorBytes"],
            static_floor_bytes
        );
        if id == "starvector_8b" {
            let candidate = &model["vector"]["deviceAdmission"]["terminalCandidate"];
            let plan: Value = serde_json::from_str(include_str!(
                "../../../../release/starvector-terminal-campaign-v1.json"
            ))
            .expect("terminal campaign plan");
            assert_eq!(
                candidate["inferenceRevision"],
                plan["inference_contract"]["revision"]
            );
            assert_eq!(
                candidate["corpusSha256"],
                "757370c4eed38a52a29ac80c258fdedd7e437ab891637bcb1c916aa608bf32b5"
            );
            // Preserve packaged provenance and validate its integrity. Current source
            // currency is advisory; controlled JS fixtures cover source drift.
            let closure_check = std::process::Command::new("node")
                .args([
                    "--input-type=module",
                    "--eval",
                    "import { validateProductionClosureShape } from './scripts/starvector-production-closure.mjs'; validateProductionClosureShape(JSON.parse(process.argv[1]));",
                ])
                .arg(candidate["productionClosure"].to_string())
                .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
                .output()
                .expect("run the authoritative production-closure integrity checker");
            assert!(
                closure_check.status.success(),
                "production closure integrity failure: {}",
                String::from_utf8_lossy(&closure_check.stderr)
            );
            assert_eq!(
                candidate["supportedDevices"]["mlx"],
                json!([{
                    "deviceClass": "apple_unified_memory",
                    "totalBytes": 137_438_953_472u64
                }])
            );
            assert_eq!(
                candidate["supportedDevices"]["candle"],
                json!([{
                    "deviceClass": "nvidia_dedicated_vram",
                    "deviceName": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
                    "totalBytes": 102_641_958_912u64
                }])
            );
        }

        let download = &model["downloads"][0];
        assert_eq!(
            download["repo"],
            format!("starvector/starvector-{tier}-im2svg")
        );
        assert_eq!(download["revision"], revision);
        assert_eq!(download["estimatedSizeBytes"], closure_bytes);
        assert_eq!(download["footprint"]["diskSizeBytes"], closure_bytes);
        assert_eq!(download["files"], files);
        assert!(download["files"]
            .as_array()
            .expect("files")
            .iter()
            .all(|file| !file.as_str().unwrap_or_default().ends_with(".py")));
        assert_eq!(
            model["licenseUrl"],
            format!("https://huggingface.co/starvector/starvector-{tier}-im2svg/tree/{revision}")
        );
        assert!(download["files"]
            .as_array()
            .expect("files")
            .contains(&json!("README.md")));
        assert_eq!(
            model["ui"]["promptGuide"]["path"],
            format!("/prompt-guides/starvector-{tier}.md")
        );
    }
}

#[test]
fn builtin_starvector_license_provenance_covers_both_immutable_model_cards() {
    let licenses: Value =
        serde_json::from_str(include_str!("../../../desktop/licenses/manifest.json"))
            .expect("desktop license manifest parses");
    let component = licenses["components"]
        .as_array()
        .expect("license components")
        .iter()
        .find(|component| component["id"] == "starvector-1b")
        .expect("StarVector license component");
    assert_eq!(
        component["models"],
        json!(["starvector_1b", "starvector_8b"])
    );
    assert_eq!(component["license"], "Apache-2.0");
    let usage = component["usage"].as_str().expect("usage");
    for revision in [
        "380ab95d25a8e9ab1dc825debe238b4953ae13b9",
        "518beea8dcb5f7a37c5911e92d1d62a76beee7f9",
    ] {
        assert!(usage.contains(revision));
    }
    assert!(usage.contains("model card"));
    assert!(usage.contains("never executes"));
    assert!(usage.contains("no separate NOTICE"));

    let provenance = include_str!("../../../desktop/licenses/starvector-1b/README.md");
    assert!(provenance.contains("starvector/starvector-1b-im2svg@380ab95"));
    assert!(provenance.contains("starvector/starvector-8b-im2svg@518beea"));
    assert!(provenance.contains("model card"));
    assert!(provenance.contains("excludes both repositories' Python modules"));
}

#[tokio::test]
async fn vector_route_reports_typed_missing_and_incomplete_model_manager_recovery() {
    let _env = isolate_hf_cache();
    for (cache_state, expected_reason) in [
        ("missing", "model_missing"),
        ("incomplete", "model_incomplete"),
    ] {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let config_dir = temp_dir.path().join("config/manifests");
        write_vector_test_manifest(&config_dir, &["image_to_svg"]);
        let installed = temp_dir
            .path()
            .join("data/models/SceneWorks__starvector-test");
        std::fs::remove_file(installed.join(".sceneworks-download-complete.json"))
            .expect("remove complete marker");
        if cache_state == "incomplete" {
            std::fs::remove_dir_all(&installed).expect("remove managed install");
            let snapshot = temp_dir.path().join(
                "data/cache/huggingface/hub/models--SceneWorks--starvector-test/snapshots/abc123",
            );
            std::fs::create_dir_all(&snapshot).expect("partial HF snapshot creates");
            std::fs::write(snapshot.join("config.json"), "{}").expect("partial file writes");
        } else {
            std::fs::remove_dir_all(&installed).expect("missing install removes directory");
        }
        let app = create_app(test_settings(&temp_dir)).expect("app creates");
        let (_, project) = crate::tests::support::create_project(app.clone(), &"Vector").await;
        let project_id = project["id"].as_str().expect("project id");
        let (_, source) = request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{project_id}/assets"),
            "source.png",
            "image/png",
            b"png-bytes",
        )
        .await;
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/image/vectorize/jobs",
            json!({
                "projectId": project_id,
                "mode": "image_to_svg",
                "model": "starvector_test",
                "sourceAssetId": source["id"]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{cache_state}: {body}");
        assert_eq!(body["code"], "vector_model_unavailable");
        assert_eq!(body["context"]["reason"], expected_reason);
        assert_eq!(body["context"]["downloadable"], true);
        assert!(body["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("Model Manager"));
        let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
        assert!(jobs.as_array().expect("jobs").is_empty());
    }
}

#[tokio::test]
async fn vector_route_validates_and_stamps_typed_image_to_svg_request() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_vector_test_manifest(
        &temp_dir.path().join("config/manifests"),
        &["image_to_svg", "text_to_svg"],
    );
    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");

    let (_, project) = crate::tests::support::create_project(app.clone(), &"Vector Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let (status, source) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "source.png",
        "image/png",
        b"png-bytes",
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let source_asset_id = source["id"].as_str().expect("source id");

    let (status, created) = request(
        app.clone(),
        "POST",
        "/api/v1/image/vectorize/jobs",
        json!({
            "projectId": project_id,
            "projectName": "Vector Project",
            "mode": "image_to_svg",
            "model": "starvector_test",
            "sourceAssetId": source_asset_id,
            "prompt": "keep the silhouette",
            "sampling": { "temperature": 0.1, "topP": 0.95, "seed": 42 },
            "detailBudget": { "maxNewTokens": 2048, "maxSvgBytes": 131072, "maxWallTimeMs": 300000 }
        }),
    )
    .await;

    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(created["type"], "vector_generate");
    assert_eq!(created["requestedGpu"], "auto");
    assert_eq!(created["payload"]["mode"], "image_to_svg");
    assert_eq!(created["payload"]["model"], "starvector_test");
    assert_eq!(created["payload"]["sourceAssetId"], source_asset_id);
    assert_eq!(created["payload"]["sampling"]["seed"], 42);
    assert_eq!(created["payload"]["detailBudget"]["maxSvgBytes"], 131072);
    assert_eq!(created["payload"]["detailBudget"]["maxWallTimeMs"], 300000);
    assert_eq!(
        created["payload"]["modelManifestEntry"]["adapter"],
        "starvector"
    );
    assert_eq!(
        created["payload"]["modelManifestEntry"]["capabilities"],
        json!(["image_to_svg", "text_to_svg"])
    );
    assert!(created["payload"].get("fixtureSvg").is_none());

    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "text-only-vector-worker",
            &["gpu", "mlx", "vector_text_to_svg"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, wrong_claim) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("text-only-vector-worker", TestPortableRoute::MlxMacos),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(wrong_claim["job"].is_null());
    let claim = claim_job_as_worker_on_route(
        &app,
        created["id"].as_str().expect("job id"),
        "image-vector-worker",
        &["gpu", "vector_image_to_svg"],
        TestPortableRoute::MlxMacos,
    )
    .await;
    // Both fixture workers advertise the same MLX device; release the image claim before
    // checking that the text-only worker can take a different vector mode.
    let (status, completed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{}/progress", created["id"].as_str().unwrap()),
        with_attempt_claim(
            json!({
                "workerId":"image-vector-worker",
                "status":"completed",
                "stage":"completed",
                "progress":1.0,
                "message":"image vector fixture completed"
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{completed}");

    let (status, text_created) = request(
        app.clone(),
        "POST",
        "/api/v1/image/vectorize/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_svg",
            "model": "starvector_test",
            "prompt": "a minimal geometric fox"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(text_created["payload"]["mode"], "text_to_svg");
    assert!(text_created["payload"]["sourceAssetId"].is_null());
    let (status, text_claim) = request(
        app,
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("text-only-vector-worker", TestPortableRoute::MlxMacos),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(text_claim["job"]["id"], text_created["id"]);
}

/// The vector worker and API share a two-phase completion boundary: the worker reports a flat
/// `assetWrites` fact, then the API validates/persists its sidecar and rewrites the job result to
/// `assets` / `assetIds`. A missing required sidecar field leaves the job terminal with raw
/// `assetWrites`, so exercise the production worker fact builder through the real progress route.
#[tokio::test]
async fn vector_worker_fact_publishes_through_the_api_sidecar_contract() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_vector_test_manifest(&temp_dir.path().join("config/manifests"), &["image_to_svg"]);
    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Vector publication").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let project_path = std::path::PathBuf::from(project["path"].as_str().expect("project path"));
    let (_, source) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "source.png",
        "image/png",
        b"png-bytes",
    )
    .await;
    let source_asset_id = source["id"].as_str().expect("source id");

    let create = |app: axum::Router| {
        let project_id = project_id.clone();
        let source_asset_id = source_asset_id.to_owned();
        async move {
            request(
                app,
                "POST",
                "/api/v1/image/vectorize/jobs",
                json!({
                    "projectId": project_id,
                    "mode": "image_to_svg",
                    "model": "starvector_test",
                    "sourceAssetId": source_asset_id,
                    "prompt": "keep the silhouette"
                }),
            )
            .await
        }
    };
    let fact = |asset_id: &str, generation_set_id: &str| {
        sceneworks_core::vector_asset::build_vector_asset_fact(
            asset_id,
            generation_set_id,
            512,
            512,
            "2026-09-18T00:00:00Z",
            "image_to_svg",
            "starvector_test",
            "starvector",
            "keep the silhouette",
            Some(source_asset_id),
            json!({ "temperature": 0.2, "topP": 0.9, "topK": 0, "repetitionPenalty": 1.0, "repetitionContext": 0, "seed": 7 }),
            json!({ "maxNewTokens": 2048, "maxSvgBytes": 131072, "maxWallTimeMs": 90000 }),
            None,
        )
    };

    let (status, legacy_job) = create(app.clone()).await;
    assert_eq!(status, StatusCode::CREATED, "{legacy_job}");
    let legacy_job_id = legacy_job["id"].as_str().expect("legacy job id");
    let legacy_claim = claim_job_as_worker_on_route(
        &app,
        legacy_job_id,
        "legacy-vector-worker",
        &["gpu", "vector_image_to_svg"],
        TestPortableRoute::MlxMacos,
    )
    .await;
    let mut legacy_fact = fact("asset_vector_legacy", "genset_vector_legacy");
    legacy_fact
        .as_object_mut()
        .expect("fact object")
        .remove("displayName");
    let legacy_media = legacy_fact["mediaPath"]
        .as_str()
        .expect("legacy media path");
    std::fs::create_dir_all(
        project_path
            .join(legacy_media)
            .parent()
            .expect("media parent"),
    )
    .expect("legacy media dir creates");
    std::fs::write(
        project_path.join(legacy_media),
        "<svg xmlns=\"http://www.w3.org/2000/svg\"/>",
    )
    .expect("legacy vector writes");
    let (status, rejected) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{legacy_job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "completed", "stage": "completed", "progress": 1,
                "message": "Done", "workerId": "legacy-vector-worker",
                "result": { "generationSetId": "genset_vector_legacy", "assetWrites": [legacy_fact] }
            }),
            &legacy_claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{rejected}");
    assert!(rejected["detail"]
        .as_str()
        .is_some_and(|detail| detail.contains("displayName")));

    let (status, generated_job) = create(app.clone()).await;
    assert_eq!(status, StatusCode::CREATED, "{generated_job}");
    let generated_job_id = generated_job["id"].as_str().expect("generated job id");
    let generated_claim = claim_job_as_worker_on_route(
        &app,
        generated_job_id,
        "fixed-vector-worker",
        &["gpu", "vector_image_to_svg"],
        TestPortableRoute::MlxMacos,
    )
    .await;
    let generated_fact = fact("asset_vector_fixed", "genset_vector_fixed");
    let generated_media = generated_fact["mediaPath"]
        .as_str()
        .expect("generated media path");
    std::fs::create_dir_all(
        project_path
            .join(generated_media)
            .parent()
            .expect("media parent"),
    )
    .expect("generated media dir creates");
    std::fs::write(
        project_path.join(generated_media),
        "<svg xmlns=\"http://www.w3.org/2000/svg\"/>",
    )
    .expect("generated vector writes");
    let (status, completed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{generated_job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "completed", "stage": "completed", "progress": 1,
                "message": "Done", "workerId": "fixed-vector-worker",
                "result": { "generationSetId": "genset_vector_fixed", "assetWrites": [generated_fact] }
            }),
            &generated_claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{completed}");
    assert!(completed["result"].get("assetWrites").is_none());
    assert_eq!(
        completed["result"]["assetIds"],
        json!(["asset_vector_fixed"])
    );
    assert_eq!(
        completed["result"]["assets"][0]["displayName"],
        "keep the silhouette #1"
    );
    assert_eq!(completed["result"]["assets"][0]["type"], "vector");

    let (status, published) = request(
        app,
        "GET",
        &format!("/api/v1/projects/{project_id}/assets?includeRejected=true&includeTrashed=true"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{published}");
    let fixed = published
        .as_array()
        .expect("asset list")
        .iter()
        .find(|asset| asset["id"] == "asset_vector_fixed")
        .expect("published vector asset");
    assert_eq!(fixed["displayName"], "keep the silhouette #1");
    assert_eq!(fixed["type"], "vector");
}

#[tokio::test]
async fn vector_route_rejects_bad_source_ownership_media_and_model_capability_before_enqueue() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_vector_test_manifest(&temp_dir.path().join("config/manifests"), &["image_to_svg"]);
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project_a) = crate::tests::support::create_project(app.clone(), &"Project A").await;
    let (_, project_b) = crate::tests::support::create_project(app.clone(), &"Project B").await;
    let project_a_id = project_a["id"].as_str().expect("project A id");
    let project_b_id = project_b["id"].as_str().expect("project B id");
    let (_, raster) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_a_id}/assets"),
        "source.png",
        "image/png",
        b"png-bytes",
    )
    .await;
    let raster_id = raster["id"].as_str().expect("raster id");
    let (status, video) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_a_id}/assets"),
        "source.mp4",
        "video/mp4",
        b"mp4-bytes",
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let video_id = video["id"].as_str().expect("video id");

    for (body, expected_status) in [
        (
            json!({
                "projectId": project_a_id,
                "mode": "image_to_svg",
                "model": "starvector_test"
            }),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({
                "projectId": project_a_id,
                "mode": "image_to_svg",
                "model": "starvector_test",
                "sourceAssetId": video_id
            }),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({
                "projectId": project_b_id,
                "mode": "image_to_svg",
                "model": "starvector_test",
                "sourceAssetId": raster_id
            }),
            StatusCode::NOT_FOUND,
        ),
        (
            json!({
                "projectId": project_a_id,
                "mode": "text_to_svg",
                "model": "starvector_test",
                "prompt": "a mark"
            }),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({
                "projectId": project_a_id,
                "mode": "image_to_svg",
                "model": "starvector_test",
                "sourceAssetId": raster_id,
                "fixtureSvg": "<svg/>"
            }),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({
                "projectId": project_a_id,
                "mode": "image_to_svg",
                "model": "starvector_test",
                "sourceAssetId": raster_id,
                "detailBudget": {
                    "maxNewTokens": 2048,
                    "maxSvgBytes": 131072,
                    "maxWallTimeMs": 300001
                }
            }),
            StatusCode::BAD_REQUEST,
        ),
    ] {
        let is_unknown_field = body.get("fixtureSvg").is_some();
        let (status, error) =
            request(app.clone(), "POST", "/api/v1/image/vectorize/jobs", body).await;
        assert_eq!(status, expected_status, "{error}");
        if is_unknown_field {
            assert_eq!(error["code"], "invalid_generation_option");
            assert!(error["detail"]
                .as_str()
                .unwrap_or_default()
                .contains("fixtureSvg"));
        }
    }

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(jobs.as_array().expect("jobs array").len(), 0);
}

/// The other half of the guard: the job types the generic route legitimately serves keep
/// working. `image_upscale` / `image_detail` are the real web callers (batch ops), and
/// neither has a typed door — so the sc-12305 rejection must not touch them.
///
/// sc-19708: these payloads are no longer forwarded byte-identical — the model-source seam
/// attaches the fixed utility/default model's catalog entry (the sc-18480 enrichment pattern),
/// because the worker's pre-loader guard fails closed on a model-backed job with no carriers.
/// The client's own fields must still pass through untouched.
#[tokio::test]
async fn raw_image_detail_rejects_unregistered_adapter_locator() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let manifest_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&manifest_dir).expect("manifest directory");
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        include_str!("../../../../config/manifests/builtin.models.jsonc"),
    )
    .expect("builtin model catalog");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, body) = request(
        app,
        "POST",
        "/api/v1/jobs",
        json!({
            "type":"image_detail",
            "requestedGpu":"auto",
            "payload":{
                "model":"realvisxl",
                "sourceAssetId":"asset-1",
                "loras":[{"id":"unregistered_alias","installedPath":"/private/substitute.safetensors"}]
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("LoRA not found: unregistered_alias")),
        "{body}"
    );
}

#[tokio::test]
async fn raw_job_rejects_unregistered_model_even_with_client_source_carrier() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, body) = request(
        app,
        "POST",
        "/api/v1/jobs",
        json!({
            "type":"image_detail",
            "requestedGpu":"auto",
            "payload":{
                "model":"unregistered_model",
                "sourceAssetId":"asset-1",
                "modelManifestEntry":{
                    "id":"unregistered_model",
                    "modelPath":temp_dir.path().join("client/weights.safetensors")
                }
            }
        }),
    )
    .await;
    assert!(status.is_client_error(), "{body}");
    assert!(
        !body.to_string().contains("client/weights.safetensors"),
        "{body}"
    );
}

#[tokio::test]
async fn generic_jobs_route_still_serves_non_generation_types() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    for (job_type, expected_model) in [
        ("image_upscale", "real_esrgan"),
        ("image_detail", "realvisxl"),
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            json!({
                "type": job_type,
                "requestedGpu": "auto",
                "payload": { "sourceAssetId": "asset-1" },
            }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::CREATED,
            "{job_type} must still enqueue: {body}"
        );
        assert_eq!(
            body["payload"]["sourceAssetId"],
            json!("asset-1"),
            "the client's own payload fields must pass through unchanged"
        );
        let stamped = body["payload"]["modelManifestEntries"]
            .as_array()
            .unwrap_or_else(|| panic!("{job_type} must carry its fixed model entry, got {body}"))
            .iter()
            .filter_map(|entry| entry.get("id").and_then(|id| id.as_str()))
            .collect::<Vec<_>>();
        assert_eq!(
            stamped,
            vec![expected_model],
            "{job_type} must carry exactly its fixed utility/default model"
        );
    }
}

fn raw_detail_fixture_app(settings: Settings) -> (axum::Router, crate::AppState) {
    use sceneworks_core::contracts::WorkerCapability;
    use sceneworks_core::jobs_store::RegisterWorker;
    use sceneworks_core::model_artifacts::portable_binding::{
        PortableSourceClaim, PortableSourceProvenance,
    };

    let (app, state) = create_app_with_state(settings).expect("app and state create");
    *state.test_hooks.pinned_metadata_override.lock() =
        Some(std::sync::Arc::new(|_, _, selectors| {
            pinned_jobs_fixture_metadata(selectors)
        }));
    let tile =
        sceneworks_core::control_weights::shipped_auxiliary_source("sdxl_detail_tile_control")
            .expect("shipped Detail tile source");
    let selectors = tile
        .files
        .iter()
        .map(|file| (*file).to_owned())
        .collect::<Vec<_>>();
    let claim = PortableSourceClaim::new(
        tile.source_id,
        PortableSourceProvenance::PinnedRepo {
            repository: tile.repo.into(),
            revision: tile.revision.into(),
        },
        pinned_jobs_fixture_metadata(&selectors),
    )
    .expect("exact shipped tile claim");
    state
        .jobs_store
        .register_worker_with_portable_sources(
            RegisterWorker {
                worker_id: "candle-detail-worker".into(),
                gpu_id: "0".into(),
                gpu_name: None,
                capabilities: vec![
                    WorkerCapability::Gpu,
                    WorkerCapability::ImageDetail,
                    WorkerCapability::Unknown("candle".into()),
                ],
                loaded_models: vec![],
                utilization: None,
            },
            Some("linux"),
            Some(&[claim]),
        )
        .expect("Detail worker registers exact pinned source");
    (app, state)
}

/// sc-18480: Batch Detail keeps its established raw `/api/v1/jobs` contract, but the Candle SDXL
/// provider needs the selected model's three descriptor-owned co-requisites. Start with the exact
/// client shape (no `modelManifestEntry`) and prove the API enriches the persisted worker payload
/// from the shipped catalog. `model_jobs::sdxl_co_requisites_resolve_all_three_from_every_live_*`
/// proves this same three-id entry resolves to installed paths at the worker seam.
#[tokio::test]
async fn raw_batch_detail_injects_authoritative_sdxl_components_for_the_worker() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let manifest_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&manifest_dir).expect("manifest dir creates");
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        include_str!("../../../../config/manifests/builtin.models.jsonc"),
    )
    .expect("shipped model manifest writes");
    let (app, _state) = raw_detail_fixture_app(test_settings(&temp_dir));

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "projectName": "Batch Detail",
            "requestedGpu": "auto",
            "payload": {
                "projectId": "project-1",
                "sourceAssetId": "asset-1",
                "model": "realvisxl",
                "displayName": "portrait.png",
                "advanced": { "strength": 0.55, "cnScale": 0.7 }
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "detail job enqueues: {job}");

    let entry = &job["payload"]["modelManifestEntry"];
    assert_eq!(entry["id"], "realvisxl");
    assert_eq!(entry["family"], "sdxl");
    assert_eq!(entry["type"], "image");
    #[cfg(not(target_os = "macos"))]
    assert_eq!(
        job["payload"]["advanced"]["mlxQuantize"],
        json!(0),
        "the Candle route must persist its supported dense-bf16 tier instead of inheriting q4"
    );
    let component_ids: std::collections::BTreeSet<&str> = entry["downloads"]
        .as_array()
        .expect("authoritative downloads array")
        .iter()
        .filter(|download| download["coRequisite"] == json!(true))
        .filter_map(|download| download["componentId"].as_str())
        .collect();
    assert_eq!(
        component_ids,
        std::collections::BTreeSet::from([
            "tokenizer_clip_l",
            "tokenizer_clip_bigg",
            "vae_fp16_fix",
        ]),
        "the raw job must reach Candle with every component its SDXL descriptor requires"
    );

    let (status, claimed) = request(
        app,
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("candle-detail-worker", TestPortableRoute::CandleLinux),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "detail dispatches: {claimed}");
    assert_eq!(claimed["job"]["id"], job["id"]);
}

/// The OpenPose co-requisite belongs to Model Manager install/repair authority, not the generic
/// image worker payload. A normal no-pose SDXL request must carry only the provider's unconditional
/// hard components (three on Candle; none for the self-contained MLX package), and retry/duplicate
/// must preserve that projection at their shared canonicalization boundary.
#[tokio::test]
async fn ordinary_sdxl_txt2img_never_forwards_the_soft_openpose_component() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let manifest_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&manifest_dir).expect("manifest dir creates");
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        include_str!("../../../../config/manifests/builtin.models.jsonc"),
    )
    .expect("shipped model manifest writes");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, original) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_image",
            "prompt": "mist over hills",
            "model": "realvisxl",
            "count": 1,
            "advanced": { "steps": 20 }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "txt2img enqueues: {original}");
    let job_id = original["id"].as_str().expect("job id");
    let mut boundary_jobs = vec![("create", original.clone())];
    for operation in ["retry", "duplicate"] {
        let (status, replay) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{operation}"),
            json!({ "payloadChanges": { "advanced": { "steps": 21 } } }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{operation}: {replay}");
        boundary_jobs.push((operation, replay));
    }

    for (boundary, job) in boundary_jobs {
        assert!(
            job["payload"]["advanced"].get("poses").is_none(),
            "{boundary}: the ordinary request must remain a no-pose job"
        );
        let co_requisites: Vec<&Value> = job["payload"]["modelManifestEntry"]["downloads"]
            .as_array()
            .expect("authoritative downloads array")
            .iter()
            .filter(|download| download["coRequisite"] == json!(true))
            .collect();
        let component_ids: std::collections::BTreeSet<&str> = co_requisites
            .iter()
            .filter_map(|download| download["componentId"].as_str())
            .collect();
        assert!(
            !component_ids.contains("controlnet_openpose"),
            "{boundary}: a no-pose job must not forward the soft OpenPose component: {component_ids:?}"
        );
        let hard_sdxl_components = std::collections::BTreeSet::from([
            "tokenizer_clip_l",
            "tokenizer_clip_bigg",
            "vae_fp16_fix",
        ]);
        assert_eq!(
            component_ids, hard_sdxl_components,
            "{boundary}: the authoritative payload carries only the exact hard SDXL metadata rows"
        );
        for download in &co_requisites {
            let platforms = download["platforms"]
                .as_array()
                .expect("hard SDXL co-requisites declare their platforms")
                .iter()
                .filter_map(Value::as_str)
                .collect::<std::collections::BTreeSet<_>>();
            assert_eq!(
                platforms,
                std::collections::BTreeSet::from(["windows", "linux"]),
                "{boundary}: carried hard SDXL metadata is Candle-only: {download}"
            );
        }
        #[cfg(target_os = "macos")]
        let target_platform = "macos";
        #[cfg(target_os = "windows")]
        let target_platform = "windows";
        #[cfg(target_os = "linux")]
        let target_platform = "linux";
        let applicable_component_ids = co_requisites
            .iter()
            .filter(|download| {
                download["platforms"].as_array().is_some_and(|platforms| {
                    platforms
                        .iter()
                        .any(|platform| platform.as_str() == Some(target_platform))
                })
            })
            .filter_map(|download| download["componentId"].as_str())
            .collect::<std::collections::BTreeSet<_>>();
        #[cfg(target_os = "macos")]
        assert!(
            applicable_component_ids.is_empty(),
            "{boundary}: carried Candle metadata is inapplicable to self-contained MLX SDXL: \
             {applicable_component_ids:?}"
        );
        #[cfg(not(target_os = "macos"))]
        assert_eq!(
            applicable_component_ids, hard_sdxl_components,
            "{boundary}: Candle receives exactly its three descriptor-required components"
        );
    }
}

#[tokio::test]
async fn raw_batch_detail_overwrites_untrusted_client_manifest_metadata() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let manifest_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&manifest_dir).expect("manifest dir creates");
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        include_str!("../../../../config/manifests/builtin.models.jsonc"),
    )
    .expect("shipped model manifest writes");
    let (app, _state) = raw_detail_fixture_app(test_settings(&temp_dir));

    let (status, job) = request(
        app,
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "requestedGpu": "auto",
            "payload": {
                "projectId": "project-1",
                "sourceAssetId": "asset-1",
                "model": "realvisxl",
                "advanced": { "strength": 0.55, "cnScale": 0.7 },
                "modelManifestEntry": {
                    "id": "client-spoof",
                    "family": "sdxl",
                    "downloads": [{
                        "coRequisite": true,
                        "componentId": "vae_fp16_fix",
                        "repo": "untrusted/arbitrary-repo",
                        "files": ["arbitrary.safetensors"]
                    }]
                }
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "detail job enqueues: {job}");
    let entry = &job["payload"]["modelManifestEntry"];
    assert_eq!(entry["id"], "realvisxl");
    assert_eq!(entry["family"], "sdxl");
    assert!(
        !entry.to_string().contains("untrusted/arbitrary-repo"),
        "client manifest metadata must be replaced, never merged or trusted: {entry}"
    );
}

#[cfg(not(target_os = "macos"))]
#[tokio::test]
async fn raw_batch_detail_rejects_every_explicit_packed_tier_carrier() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_shipped_image_model_manifests(temp_dir.path());
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    for advanced in [
        json!({ "mlxQuantize": 4 }),
        json!({ "mlxQuantize": 8 }),
        json!({ "convRot": true }),
        json!({ "quantTier": "nvfp4" }),
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            json!({
                "type": "image_detail",
                "projectId": "project-1",
                "requestedGpu": "auto",
                "payload": {
                    "projectId": "project-1",
                    "sourceAssetId": "asset-1",
                    "model": "realvisxl",
                    "advanced": advanced
                }
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{advanced}: {body}");
        assert!(
            body["detail"]
                .as_str()
                .is_some_and(|detail| detail.contains("dense bf16")),
            "{advanced}: {body}"
        );
    }

    // A legacy no-model payload remains unmodified only while it carries no explicit packed
    // selection. Otherwise ImageRequest's fallback model would turn this into a hidden packed
    // RealVisXL request and bypass the route-owned Candle admission contract.
    for advanced in [
        json!({ "mlxQuantize": 4 }),
        json!({ "convRot": true }),
        json!({ "quantTier": "nvfp4" }),
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            json!({
                "type": "image_detail",
                "requestedGpu": "auto",
                "payload": { "advanced": advanced }
            }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "no-model {advanced}: {body}"
        );
        assert!(body["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("dense bf16")));
    }

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert!(jobs.as_array().expect("jobs array").is_empty());
}

#[cfg(not(target_os = "macos"))]
#[tokio::test]
async fn retry_and_duplicate_recanonicalize_batch_detail_manifest_and_dense_tier() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_shipped_image_model_manifests(temp_dir.path());
    let (app, _state) = raw_detail_fixture_app(test_settings(&temp_dir));
    let (status, original) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "requestedGpu": "auto",
            "payload": {
                "projectId": "project-1",
                "sourceAssetId": "asset-1",
                "model": "realvisxl",
                "advanced": { "strength": 0.55 }
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{original}");
    let job_id = original["id"].as_str().expect("job id");

    for operation in ["retry", "duplicate"] {
        let (status, replay) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{operation}"),
            json!({
                "payloadChanges": {
                    "modelManifestEntry": {
                        "id": "client-spoof",
                        "family": "krea_2",
                        "modelPath": "C:/attacker/checkpoint.safetensors"
                    }
                }
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{operation}: {replay}");
        assert_eq!(replay["payload"]["modelManifestEntry"]["id"], "realvisxl");
        assert_eq!(replay["payload"]["modelManifestEntry"]["family"], "sdxl");
        assert_eq!(replay["payload"]["advanced"]["mlxQuantize"], 0);
        assert!(
            !replay["payload"].to_string().contains("client-spoof"),
            "{operation} must overwrite spoofed metadata: {replay}"
        );
    }

    for operation in ["retry", "duplicate"] {
        for advanced in [
            json!({ "mlxQuantize": 4 }),
            json!({ "convRot": true }),
            json!({ "quantTier": "nvfp4" }),
        ] {
            let (status, body) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{job_id}/{operation}"),
                json!({ "payloadChanges": { "advanced": advanced } }),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{operation} {advanced}: {body}"
            );
            assert!(body["detail"]
                .as_str()
                .is_some_and(|detail| detail.contains("dense bf16")));
        }
    }

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(
        jobs.as_array().map(Vec::len),
        Some(3),
        "only the original plus two canonical spoof replays may persist"
    );
}

#[tokio::test]
async fn retry_and_duplicate_recanonicalize_imported_generate_and_edit_manifests() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_imported_image_model_manifests(temp_dir.path());
    let settings = test_settings(&temp_dir);
    let (app, state) = create_app_with_state(settings.clone()).expect("app and state create");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Imported image replay").await;
    let project_id = project["id"].as_str().expect("project id");

    for (mode, source) in [
        ("text_to_image", Value::Null),
        ("edit_image", json!("source-asset")),
    ] {
        register_imported_krea_worker(&state, true);
        let mut body = json!({
            "projectId": project_id,
            "mode": mode,
            "prompt": "a fox",
            "model": "imported_krea",
            "count": 1
        });
        if !source.is_null() {
            body["sourceAssetId"] = source;
        }
        let (status, original) = request(app.clone(), "POST", "/api/v1/image/jobs", body).await;
        assert_eq!(status, StatusCode::CREATED, "mode={mode}: {original}");
        assert_eq!(
            original["payload"]["modelManifestEntry"]["id"],
            "imported_krea"
        );
        assert!(
            original["payload"]["modelManifestEntry"]["paths"]["model"].is_null(),
            "public job must hide the registered private locator: {original}"
        );
        let connection = rusqlite::Connection::open(&settings.jobs_db_path).expect("jobs db opens");
        let binding_json: String = connection
            .query_row(
                "SELECT portable_model_binding_json FROM jobs WHERE id = ?1",
                [original["id"].as_str().expect("job id")],
                |row| row.get(0),
            )
            .expect("private binding exists");
        let binding: Value = serde_json::from_str(&binding_json).expect("binding JSON");
        for route in binding["routes"].as_object().expect("routes").values() {
            assert_eq!(route["models"][0]["members"][0]["source"]["kind"], "digest");
        }
        let job_id = original["id"].as_str().expect("job id");
        for operation in ["retry", "duplicate"] {
            let (status, replay) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{job_id}/{operation}"),
                json!({"payloadChanges":{"modelManifestEntry":{
                    "id":"client-spoof", "family":"sdxl",
                    "paths":{"model":"C:/attacker/other-model"}
                }}}),
            )
            .await;
            assert_eq!(status, StatusCode::CREATED, "{mode} {operation}: {replay}");
            assert_eq!(
                replay["payload"]["modelManifestEntry"]["id"],
                "imported_krea"
            );
            assert_eq!(replay["payload"]["modelManifestEntry"]["family"], "krea_2");
            assert!(replay["payload"]["modelManifestEntry"]["paths"]["model"].is_null());
            assert!(!replay.to_string().contains("attacker"));
        }
        state
            .jobs_store
            .heartbeat_worker_with_portable_sources(
                sceneworks_core::jobs_store::WorkerHeartbeat {
                    worker_id: "registered-krea-worker".into(),
                    status: sceneworks_core::contracts::WorkerStatus::Idle,
                    current_job_id: None,
                    loaded_models: vec![],
                    utilization: None,
                    status_reason: None,
                },
                Some(&[]),
            )
            .expect("worker clears source claim before local substitution checks");
        let checkpoint = temp_dir
            .path()
            .join("data/models/imports/imported_krea/model.safetensors");
        std::fs::write(&checkpoint, b"substituted").expect("change registered model bytes");
        let (status, changed) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/retry"),
            json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{changed}");
        std::fs::write(&checkpoint, b"fixture").expect("restore registered model bytes");
        std::fs::remove_file(&checkpoint).expect("remove registered model bytes");
        let (status, missing) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/retry"),
            json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{missing}");
        std::fs::write(&checkpoint, b"fixture").expect("restore registered model bytes");
    }
}

#[tokio::test]
async fn imported_model_replay_accepts_same_worker_bytes_under_another_root() {
    use sceneworks_core::contracts::WorkerCapability;
    use sceneworks_core::jobs_store::RegisterWorker;
    use sceneworks_core::model_artifacts::portable_binding::{
        portable_file_ledger_sha256, PortableArtifactFile, PortableJobBinding, PortableSourceClaim,
        PortableSourceProvenance,
    };

    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_imported_image_model_manifests(temp_dir.path());
    let settings = test_settings(&temp_dir);
    let (app, state) = create_app_with_state(settings.clone()).expect("app and state create");
    register_imported_krea_worker(&state, true);
    let (_, project) = create_project(app.clone(), &"Cross-root import replay").await;
    let (status, original) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId":project["id"], "mode":"text_to_image", "prompt":"a fox",
            "model":"imported_krea", "count":1
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{original}");
    let job_id = original["id"].as_str().expect("job id");
    let connection = rusqlite::Connection::open(&settings.jobs_db_path).expect("jobs db opens");
    let binding_json: String = connection
        .query_row(
            "SELECT portable_model_binding_json FROM jobs WHERE id = ?1",
            [job_id],
            |row| row.get(0),
        )
        .expect("private binding exists");
    let frozen: PortableJobBinding = serde_json::from_str(&binding_json).expect("binding parses");
    state
        .jobs_store
        .heartbeat_worker_with_portable_sources(
            sceneworks_core::jobs_store::WorkerHeartbeat {
                worker_id: "registered-krea-worker".into(),
                status: sceneworks_core::contracts::WorkerStatus::Idle,
                current_job_id: None,
                loaded_models: vec![],
                utilization: None,
                status_reason: None,
            },
            Some(&[]),
        )
        .expect("initial worker clears its source claim");
    let route = frozen.routes.values().next().expect("frozen route");
    let member = &route.models[0].members[0];
    let worker_root = temp_dir.path().join("other-worker/models/imported_krea");
    std::fs::create_dir_all(&worker_root).expect("worker root creates");
    let worker_file = worker_root.join(&member.files[0].relative_path);
    std::fs::write(&worker_file, b"fixture").expect("worker copy writes");
    let files = vec![PortableArtifactFile {
        relative_path: member.files[0].relative_path.clone(),
        size_bytes: 7,
        sha256: format!(
            "sha256:{}",
            sceneworks_core::hashing::sha256_bytes(b"fixture")
        ),
    }];
    assert_eq!(files, member.files, "worker bytes match frozen ledger");
    let ledger = portable_file_ledger_sha256(&files).expect("worker ledger hashes");
    let source_id = sceneworks_core::portable_sources::registered_digest_claim_id(
        "model",
        "imported_krea",
        None,
        &ledger,
    )
    .expect("logical source key");
    let claim = PortableSourceClaim::new(
        source_id,
        PortableSourceProvenance::OperatorOverride,
        files.clone(),
    )
    .expect("worker claim");
    let gpu_id = if route.backend == "mlx" {
        "mlx"
    } else {
        "cuda:0"
    };
    let mut capabilities = vec![
        WorkerCapability::Gpu,
        WorkerCapability::ImageGenerate,
        WorkerCapability::ImageEdit,
    ];
    if route.backend == "candle" {
        capabilities.push(WorkerCapability::Unknown("candle".into()));
    }
    state
        .jobs_store
        .register_worker_with_portable_sources(
            RegisterWorker {
                worker_id: "other-root-worker".into(),
                gpu_id: gpu_id.into(),
                gpu_name: None,
                capabilities,
                loaded_models: vec![],
                utilization: None,
            },
            Some(&route.platform),
            Some(std::slice::from_ref(&claim)),
        )
        .expect("worker registers exact bytes");
    let api_file = temp_dir
        .path()
        .join("data/models/imports/imported_krea/model.safetensors");
    std::fs::remove_file(&api_file).expect("API host source disappears");
    let (status, replay) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "exact worker copy: {replay}");
    assert!(!replay
        .to_string()
        .contains(&worker_root.display().to_string()));

    let changed = PortableSourceClaim::new(
        claim.source_id.clone(),
        PortableSourceProvenance::OperatorOverride,
        vec![PortableArtifactFile {
            relative_path: files[0].relative_path.clone(),
            size_bytes: 11,
            sha256: format!(
                "sha256:{}",
                sceneworks_core::hashing::sha256_bytes(b"substituted")
            ),
        }],
    )
    .expect("substitute claim");
    state
        .jobs_store
        .heartbeat_worker_with_portable_sources(
            sceneworks_core::jobs_store::WorkerHeartbeat {
                worker_id: "other-root-worker".into(),
                status: sceneworks_core::contracts::WorkerStatus::Idle,
                current_job_id: None,
                loaded_models: vec![],
                utilization: None,
                status_reason: None,
            },
            Some(&[changed]),
        )
        .expect("worker publishes substitute");
    let (status, refused) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "substituted worker: {refused}"
    );
    state
        .jobs_store
        .heartbeat_worker_with_portable_sources(
            sceneworks_core::jobs_store::WorkerHeartbeat {
                worker_id: "other-root-worker".into(),
                status: sceneworks_core::contracts::WorkerStatus::Idle,
                current_job_id: None,
                loaded_models: vec![],
                utilization: None,
                status_reason: None,
            },
            Some(&[]),
        )
        .expect("worker clears source claim");
    let (status, missing) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "missing worker: {missing}");
    let (status, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(jobs.as_array().map(Vec::len), Some(2));
}

#[tokio::test]
async fn fresh_admission_requires_one_capable_worker_with_both_operator_sources() {
    use sceneworks_core::contracts::{JobType, WorkerCapability};
    use sceneworks_core::jobs_store::RegisterWorker;
    use sceneworks_core::model_artifacts::portable_binding::{
        PortableArtifactFile, PortableSourceClaim, PortableSourceProvenance,
    };

    let (base_url, metadata_server) = vector_workflow_metadata_server().await;
    let _metadata_env = HfCacheEnvGuard::set(&[("SCENEWORKS_HUGGINGFACE_BASE_URL", &base_url)]);
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (_, state) = create_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    *state.test_hooks.huggingface_base_url.lock() = Some(base_url.clone());
    let payload = json!({
        "projectId":"project-1", "model":"instantid_realvisxl", "mode":"character_image",
        "prompt":"portrait",
        "referenceAssetId":"reference-asset",
        "modelManifestEntry":{
            "id":"instantid_realvisxl", "type":"image", "family":"sdxl",
            "capabilities":["character_image"],
            "downloads":[{"provider":"huggingface","repo":"SceneWorks/realvisxl-mlx",
                "revision":"e40202d63baef826c7df95a639a811698c1178d2",
                "variant":"bf16","files":["bf16/*"]}]
        }
    });
    let payload = payload.as_object().expect("payload object");
    let claims = ["instantid_mlx", "instantid_controlnet"].map(|source_id| {
        PortableSourceClaim::new(
            source_id,
            PortableSourceProvenance::OperatorOverride,
            vec![PortableArtifactFile {
                relative_path: "weights.safetensors".into(),
                size_bytes: 7,
                sha256: format!(
                    "sha256:{}",
                    sceneworks_core::hashing::sha256_bytes(b"fixture")
                ),
            }],
        )
        .expect("source claim")
    });
    let register =
        |worker_id: &str, capabilities: Vec<WorkerCapability>, claims: &[PortableSourceClaim]| {
            state
                .jobs_store
                .register_worker_with_portable_sources(
                    RegisterWorker {
                        worker_id: worker_id.into(),
                        gpu_id: "mlx".into(),
                        gpu_name: None,
                        capabilities,
                        loaded_models: vec![],
                        utilization: None,
                    },
                    Some("macos"),
                    Some(claims),
                )
                .expect("worker registers");
        };
    let capable = || vec![WorkerCapability::Gpu, WorkerCapability::ImageGenerate];
    register("split-a", capable(), &claims[..1]);
    register("split-b", capable(), &claims[1..]);
    assert!(
        crate::portable_admission::capture_portable_model_binding(
            &state,
            &JobType::ImageGenerate,
            payload,
            "mlx",
        )
        .await
        .is_err(),
        "split workers cannot create one source closure"
    );
    register("incapable", vec![WorkerCapability::Gpu], &claims);
    assert!(
        crate::portable_admission::capture_portable_model_binding(
            &state,
            &JobType::ImageGenerate,
            payload,
            "mlx",
        )
        .await
        .is_err(),
        "a worker missing image capability cannot authorize admission"
    );
    register("complete", capable(), &claims);
    let binding = crate::portable_admission::capture_portable_model_binding(
        &state,
        &JobType::ImageGenerate,
        payload,
        "mlx",
    )
    .await
    .expect("complete worker admits")
    .expect("model binding");
    let route = binding.select_route("mlx", "macos").expect("MLX route");
    for source_id in ["instantid_mlx", "instantid_controlnet"] {
        assert!(route.models[0].members.iter().any(|member| {
            matches!(&member.source,
                sceneworks_core::model_artifacts::portable_binding::PortableSourceIdentity::WorkerClaim {source_id: id, ..}
                if id == source_id)
        }), "{source_id} is frozen");
    }
    metadata_server.abort();
}

#[tokio::test]
async fn fresh_imported_model_admission_requires_matching_worker_bytes() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_imported_image_model_manifests(temp_dir.path());
    let (app, state) =
        create_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    let (_, project) = create_project(app.clone(), "Fresh import source proof").await;
    let payload = json!({
        "projectId":project["id"], "mode":"text_to_image", "prompt":"a fox",
        "model":"imported_krea", "count":1
    });
    let (status, missing) =
        request(app.clone(), "POST", "/api/v1/image/jobs", payload.clone()).await;
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "no worker owns the local bytes: {missing}"
    );
    register_imported_krea_worker(&state, false);
    let (status, substituted) =
        request(app.clone(), "POST", "/api/v1/image/jobs", payload.clone()).await;
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "worker bytes differ: {substituted}"
    );
    register_imported_krea_worker(&state, true);
    let (status, admitted) = request(app, "POST", "/api/v1/image/jobs", payload).await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "matching worker bytes: {admitted}"
    );
}

#[tokio::test]
async fn imported_model_replay_refuses_when_worker_claim_disappears() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_imported_image_model_manifests(temp_dir.path());
    let (app, state) =
        create_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    register_imported_krea_worker(&state, true);
    let (_, project) = create_project(app.clone(), "Unavailable import replay").await;
    let (status, created) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId":project["id"], "mode":"text_to_image", "prompt":"a fox",
            "model":"imported_krea", "count":1
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "initial admission: {created}");
    let job_id = created["id"].as_str().expect("job id");
    state
        .jobs_store
        .heartbeat_worker_with_portable_sources(
            sceneworks_core::jobs_store::WorkerHeartbeat {
                worker_id: "registered-krea-worker".into(),
                status: sceneworks_core::contracts::WorkerStatus::Idle,
                current_job_id: None,
                loaded_models: vec![],
                utilization: None,
                status_reason: None,
            },
            Some(&[]),
        )
        .expect("worker removes source claim");
    assert!(
        temp_dir
            .path()
            .join("data/models/imports/imported_krea/model.safetensors")
            .is_file(),
        "API bytes remain present"
    );
    for operation in ["retry", "duplicate"] {
        let body = if operation == "duplicate" {
            json!({"payloadChanges":{}})
        } else {
            json!({})
        };
        let (status, refused) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{operation}"),
            body,
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{operation}: {refused}");
    }
}

fn register_imported_krea_worker(state: &crate::AppState, exact: bool) {
    use sceneworks_core::contracts::WorkerCapability;
    use sceneworks_core::jobs_store::RegisterWorker;
    use sceneworks_core::model_artifacts::portable_binding::{
        portable_file_ledger_sha256, PortableArtifactFile, PortableSourceClaim,
        PortableSourceProvenance,
    };

    let bytes: &[u8] = if exact { b"fixture" } else { b"changed" };
    let files = vec![PortableArtifactFile {
        relative_path: "model.safetensors".into(),
        size_bytes: bytes.len() as u64,
        sha256: format!("sha256:{}", sceneworks_core::hashing::sha256_bytes(bytes)),
    }];
    let source_id = sceneworks_core::portable_sources::registered_digest_claim_id(
        "model",
        "imported_krea",
        None,
        &portable_file_ledger_sha256(&files).expect("ledger hash"),
    )
    .expect("source ID");
    let claim =
        PortableSourceClaim::new(source_id, PortableSourceProvenance::OperatorOverride, files)
            .expect("worker claim");
    let mut capabilities = vec![
        WorkerCapability::Gpu,
        WorkerCapability::ImageGenerate,
        WorkerCapability::ImageEdit,
    ];
    let gpu_id = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        capabilities.push(WorkerCapability::Unknown("candle".into()));
        "cuda:0"
    };
    state
        .jobs_store
        .register_worker_with_portable_sources(
            RegisterWorker {
                worker_id: "registered-krea-worker".into(),
                gpu_id: gpu_id.into(),
                gpu_name: None,
                capabilities,
                loaded_models: vec![],
                utilization: None,
            },
            Some(std::env::consts::OS),
            Some(&[claim]),
        )
        .expect("worker registers source bytes");
}

#[cfg(not(target_os = "macos"))]
fn write_shipped_image_model_manifests(root: &std::path::Path) {
    let manifest_dir = root.join("config/manifests");
    std::fs::create_dir_all(&manifest_dir).expect("manifest dir creates");
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        include_str!("../../../../config/manifests/builtin.models.jsonc"),
    )
    .expect("shipped model manifest writes");
    write_empty_sibling_manifests(&manifest_dir);
}

fn write_imported_image_model_manifests(root: &std::path::Path) {
    let manifest_dir = root.join("config/manifests");
    let install_dir = root.join("data/models/imports/imported_krea");
    std::fs::create_dir_all(&manifest_dir).expect("manifest dir creates");
    std::fs::create_dir_all(&install_dir).expect("imported install dir creates");
    std::fs::write(install_dir.join("model.safetensors"), b"fixture")
        .expect("imported checkpoint writes");
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("builtin models write");
    std::fs::write(
        manifest_dir.join("user.models.jsonc"),
        format!(
            r#"{{
                "schemaVersion": 1,
                "models": [{{
                    "id": "imported_krea",
                    "name": "Imported Krea",
                    "type": "image",
                    "family": "krea_2",
                    "importSourceShape": "transformer_file",
                    "capabilities": ["text_to_image", "edit_image"],
                    "paths": {{ "model": "{}" }},
                    "defaults": {{ "count": 1, "resolution": "1024x1024" }},
                    "limits": {{}},
                    "loraCompatibility": {{ "families": ["krea_2"] }}
                }}]
            }}"#,
            install_dir.display().to_string().replace('\\', "\\\\")
        ),
    )
    .expect("user models write");
    for (name, key) in [
        ("builtin.loras.jsonc", "loras"),
        ("user.loras.jsonc", "loras"),
        ("builtin.recipe-presets.jsonc", "presets"),
        ("user.recipe-presets.jsonc", "presets"),
    ] {
        std::fs::write(
            manifest_dir.join(name),
            format!(r#"{{ "schemaVersion": 1, "{key}": [] }}"#),
        )
        .expect("empty sibling manifest writes");
    }
}

#[tokio::test]
async fn historical_path_only_import_fails_before_worker_claim() {
    let temp = tempfile::tempdir().unwrap();
    write_imported_image_model_manifests(temp.path());
    let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
    register_imported_krea_worker(&state, true);
    let job = state
        .jobs_store
        .create_job(crate::CreateJob {
            job_type: crate::JobType::ImageGenerate,
            project_id: None,
            project_name: None,
            payload: json!({"model":"imported_krea", "mode":"text_to_image", "prompt":"old source",
                "modelManifestEntry":{"id":"imported_krea","type":"image","family":"krea_2",
                    "paths":{"model":temp.path().join("data/models/imports/imported_krea/model.safetensors")}}})
                .as_object().unwrap().clone(),
            requested_gpu: "auto".into(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .unwrap();
    let (status, claim) = request(
        app,
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("registered-krea-worker", TestPortableRoute::MlxMacos),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{claim}");
    assert!(claim["job"].is_null(), "{claim}");
    assert_eq!(
        state.jobs_store.get_job(&job.id).unwrap().status,
        crate::JobStatus::Failed
    );
}

/// SW-7031 AC4 / APPREG-6: omitting `portableModelBindingVersion` is not a weaker claim policy.
/// A versionless `/jobs/claim` never receives an unbound historical model job (FIFO-first here),
/// while a model-free job keeps its existing versionless claim.
#[tokio::test]
async fn versionless_claim_never_reaches_an_unbound_historical_model_job() {
    // A valid historical carrier (a pinned user audio model, unchanged catalog) whose route cannot
    // be proven yet stays queued and unbound: exactly the row a versionless claim must not reach.
    let temp = tempfile::tempdir().unwrap();
    let manifests = temp.path().join("config/manifests");
    std::fs::create_dir_all(&manifests).unwrap();
    std::fs::write(
        manifests.join("user.models.jsonc"),
        json!({"schemaVersion":2,"models":[{"id":"custom_tts","name":"Custom TTS","type":"audio",
            "family":"kokoro","adapter":"kokoro","downloads":[{"provider":"huggingface",
            "repo":"owner/custom-tts","revision":"a".repeat(40),"files":["model.safetensors"]}]}]})
        .to_string(),
    )
    .unwrap();
    let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
    // The claim migrates historical carriers first, which resolves pinned publisher metadata.
    // Keep that lookup unreachable here: the real request read the process-wide
    // SCENEWORKS_HUGGINGFACE_BASE_URL, which a concurrent test may point at its own stub
    // metadata server (only under the shared env lock), so under suite load the carrier could
    // bind. This test is about the claim protocol, not about metadata being unreachable.
    *state.test_hooks.pinned_metadata_remote.lock() = Some(std::sync::Arc::new(|_, _, _| {
        Err("publisher metadata is unreachable in this test".to_owned())
    }));
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        json!({"workerId":"versionless-worker", "gpuId":"0", "gpuName":"Legacy",
            "capabilities":["gpu","audio_generate","model_download"], "loadedModels":[]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let create = |job_type: crate::JobType, payload: Value| crate::CreateJob {
        job_type,
        project_id: None,
        project_name: None,
        payload: payload.as_object().unwrap().clone(),
        requested_gpu: "auto".into(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    };
    let entry = crate::models::resolve_model_manifest_entry(&state, "custom_tts")
        .await
        .unwrap();
    let model_job = state
        .jobs_store
        .create_job(create(
            crate::JobType::AudioGenerate,
            json!({"projectId":"project-1","model":"custom_tts","prompt":"historical","modelManifestEntry":entry}),
        ))
        .unwrap();
    let download = state
        .jobs_store
        .create_job(create(
            crate::JobType::ModelDownload,
            json!({"modelId":"custom_tts"}),
        ))
        .unwrap();
    let (status, claim) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        json!({"workerId":"versionless-worker"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{claim}");
    assert_eq!(claim["job"]["id"], json!(download.id), "{claim}");
    let (status, claim) = request(
        app,
        "POST",
        "/api/v1/jobs/claim",
        json!({"workerId":"versionless-worker"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{claim}");
    assert!(claim["job"].is_null(), "{claim}");
    let model_job = state.jobs_store.get_job(&model_job.id).unwrap();
    assert_eq!(model_job.status, crate::JobStatus::Queued, "{model_job:?}");
    assert!(model_job.worker_id.is_none());
    assert!(state
        .jobs_store
        .portable_model_binding(&model_job.id)
        .unwrap()
        .is_none());
}

/// Codex review (PR #3369, jobs.rs claim path): historical carrier migration runs inside the claim,
/// and one stalled publisher metadata lookup used to hold every claim past the worker's 30-second
/// request deadline. The migration now spends at most its claim budget: an unrelated runnable job is
/// claimed within the deadline, the stalled carrier stays queued and unbound (never failed), and a
/// later claim binds it once metadata answers. Paused time: the budget elapses without a real wait.
#[tokio::test(start_paused = true)]
async fn stalled_historical_metadata_never_delays_a_claim_past_its_deadline() {
    let temp = tempfile::tempdir().unwrap();
    let manifests = temp.path().join("config/manifests");
    std::fs::create_dir_all(&manifests).unwrap();
    std::fs::write(
        manifests.join("user.models.jsonc"),
        json!({"schemaVersion":2,"models":[{"id":"custom_tts","name":"Custom TTS","type":"audio",
            "family":"kokoro","adapter":"kokoro","downloads":[{"provider":"huggingface",
            "repo":"owner/custom-tts","revision":"a".repeat(40),"files":["model.safetensors"]}]}]})
        .to_string(),
    )
    .unwrap();
    let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
    install_pinned_jobs_fixture_metadata(&state);
    let (open_metadata, gate) = tokio::sync::watch::channel(false);
    *state.test_hooks.pinned_metadata_gate.lock() = Some(gate);
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        json!({"workerId":"budget-worker", "gpuId":"0", "gpuName":"Budget",
            "capabilities":["gpu","audio_generate","model_download"], "loadedModels":[]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let create = |job_type: crate::JobType, payload: Value| crate::CreateJob {
        job_type,
        project_id: None,
        project_name: None,
        payload: payload.as_object().unwrap().clone(),
        requested_gpu: "auto".into(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    };
    let entry = crate::models::resolve_model_manifest_entry(&state, "custom_tts")
        .await
        .unwrap();
    // FIFO-first, and unbound: the claim must first try to migrate it.
    let historical = state
        .jobs_store
        .create_job(create(
            crate::JobType::AudioGenerate,
            json!({"projectId":"project-1","model":"custom_tts","prompt":"historical","modelManifestEntry":entry}),
        ))
        .unwrap();
    let download = state
        .jobs_store
        .create_job(create(
            crate::JobType::ModelDownload,
            json!({"modelId":"custom_tts"}),
        ))
        .unwrap();

    let claim = || {
        request(
            app.clone(),
            "POST",
            "/api/v1/jobs/claim",
            json!({"workerId":"budget-worker"}),
        )
    };
    let deadline = sceneworks_core::network_policy::CONTROL_REQUEST_TIMEOUT;
    let started = tokio::time::Instant::now();
    let (status, claimed) = tokio::time::timeout(deadline, claim())
        .await
        .expect("a stalled historical lookup must not hold the claim past the worker's deadline");
    assert!(started.elapsed() < deadline, "{:?}", started.elapsed());
    assert_eq!(status, StatusCode::OK, "{claimed}");
    assert_eq!(claimed["job"]["id"], json!(download.id), "{claimed}");
    let stalled = state.jobs_store.get_job(&historical.id).unwrap();
    assert_eq!(stalled.status, crate::JobStatus::Queued, "{stalled:?}");
    assert!(stalled.worker_id.is_none());
    assert!(state
        .jobs_store
        .portable_model_binding(&historical.id)
        .unwrap()
        .is_none());

    // Metadata answers, and the deferral window has passed: the next claim binds the carrier.
    open_metadata.send(true).unwrap();
    rusqlite::Connection::open(&state.settings.jobs_db_path)
        .unwrap()
        .execute(
            "update jobs set historical_source_retry_after = 0 where id = ?1",
            [&historical.id],
        )
        .unwrap();
    let (status, claimed) = tokio::time::timeout(deadline, claim()).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{claimed}");
    assert!(
        state
            .jobs_store
            .portable_model_binding(&historical.id)
            .unwrap()
            .is_some(),
        "{claimed}"
    );
}

/// SW-7031 AC4 (review finding 5): a non-image/video carrier is re-resolved from the current
/// catalog. A same-ID replacement of a user audio model with another pinned revision fails the
/// historical job before any fetch or load instead of being compared against itself.
#[tokio::test]
async fn historical_audio_carrier_refuses_same_id_catalog_replacement() {
    let temp = tempfile::tempdir().unwrap();
    let manifests = temp.path().join("config/manifests");
    std::fs::create_dir_all(&manifests).unwrap();
    let entry = |revision: &str| {
        json!({"id":"custom_tts","name":"Custom TTS","type":"audio","family":"kokoro",
            "adapter":"kokoro","downloads":[{"provider":"huggingface","repo":"owner/custom-tts",
            "revision":revision,"files":["model.safetensors"]}]})
    };
    let write_catalog = |revision: &str| {
        std::fs::write(
            manifests.join("user.models.jsonc"),
            json!({"schemaVersion":2,"models":[entry(revision)]}).to_string(),
        )
        .unwrap();
    };
    write_catalog(&"a".repeat(40));
    let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
    let original = crate::models::resolve_model_manifest_entry(&state, "custom_tts")
        .await
        .unwrap();
    assert_eq!(original["downloads"][0]["revision"], json!("a".repeat(40)));
    let job = state
        .jobs_store
        .create_job(crate::CreateJob {
            job_type: crate::JobType::AudioGenerate,
            project_id: None,
            project_name: None,
            payload: json!({"projectId":"project-1","model":"custom_tts","prompt":"hello","modelManifestEntry":original})
                .as_object()
                .unwrap()
                .clone(),
            requested_gpu: "auto".into(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .unwrap();
    write_catalog(&"b".repeat(40));
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        json!({"workerId":"audio-worker", "gpuId":"0", "gpuName":"Audio",
            "capabilities":["gpu","audio_generate"], "loadedModels":[]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, claim) = request(
        app,
        "POST",
        "/api/v1/jobs/claim",
        json!({"workerId":"audio-worker"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{claim}");
    assert!(claim["job"].is_null(), "{claim}");
    let job = state.jobs_store.get_job(&job.id).unwrap();
    assert_eq!(job.status, crate::JobStatus::Failed, "{job:?}");
    assert!(
        job.error
            .as_deref()
            .is_some_and(|error| error.contains("differs from its original declaration")),
        "{job:?}"
    );
}

/// sc-13617 / F-055: raw jobs whose `model` reaches worker-side model path resolution must
/// reject traversal before a job row exists. This table is the API-side inventory for that key.
#[tokio::test]
async fn generic_model_backed_jobs_reject_path_unsafe_model_before_create() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    for job_type in ["image_upscale", "image_detail", "prompt_refine"] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            json!({
                "type": job_type,
                "requestedGpu": "auto",
                "payload": { "model": "../../outside" },
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{job_type}: {body}");
    }

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert!(jobs.as_array().expect("jobs array").is_empty());
}

/// sc-13617 / F-055: raw utility jobs whose `modelId` reaches worker-side model path
/// construction must reject traversal before persistence.
#[tokio::test]
async fn generic_model_utility_jobs_reject_path_unsafe_model_id_before_create() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    for job_type in ["model_download", "model_import", "model_convert"] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            json!({
                "type": job_type,
                "requestedGpu": "auto",
                "payload": { "modelId": "../../outside" },
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{job_type}: {body}");
    }

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert!(jobs.as_array().expect("jobs array").is_empty());
}

#[tokio::test]
async fn raw_model_convert_rejects_unrecoverable_output_before_enqueue() {
    let (base_url, metadata_server) = uncataloged_convert_metadata_server().await;
    let _metadata_env = HfCacheEnvGuard::set(&[("SCENEWORKS_HUGGINGFACE_BASE_URL", &base_url)]);
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let conversion_root = settings.data_dir.join("models/mlx");
    let (app, state) = create_app_with_state(settings.clone()).expect("app creates");
    *state.test_hooks.huggingface_base_url.lock() = Some(base_url.clone());

    let request_convert = |output_dir: &std::path::Path| {
        json!({
            "type": "model_convert",
            "requestedGpu": "auto",
            "payload": {
                "modelId": "model-1",
                "sourceRepo": "owner/source",
                "converter": "flux2_dev_quant",
                "outputDir": output_dir.display().to_string(),
            },
        })
    };

    let (status, accepted) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        request_convert(&conversion_root.join(".foo.finalize-backup-123")),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "backup-looking model names remain valid in the disjoint recovery design: {accepted}"
    );
    let connection = rusqlite::Connection::open(&settings.jobs_db_path).expect("jobs db opens");
    let binding_json: String = connection
        .query_row(
            "SELECT portable_model_binding_json FROM jobs WHERE id = ?1",
            [accepted["id"].as_str().expect("conversion job id")],
            |row| row.get(0),
        )
        .expect("conversion binding exists");
    let binding: Value = serde_json::from_str(&binding_json).expect("conversion binding JSON");
    for route in binding["routes"].as_object().expect("route map").values() {
        let primary = &route["models"][0]["members"][0]["source"];
        assert_eq!(primary["kind"], "revision");
        assert_eq!(
            primary["identity"]["revision"],
            "4444444444444444444444444444444444444444"
        );
    }
    let (status, edited_source) = request(
        app.clone(),
        "POST",
        &format!(
            "/api/v1/jobs/{}/duplicate",
            accepted["id"].as_str().expect("conversion job id")
        ),
        json!({"payloadChanges":{"sourceFile":"different.safetensors"}}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{edited_source}");

    let mut physical_source = request_convert(&conversion_root.join("model-physical"));
    physical_source["payload"]["sourceFile"] = json!("/tmp/foreign/checkpoint.safetensors");
    let (status, rejected) = request(app.clone(), "POST", "/api/v1/jobs", physical_source).await;
    assert_eq!(status, StatusCode::CONFLICT, "{rejected}");
    assert!(!rejected.to_string().contains("/tmp/foreign"));

    for (output_dir, expected) in [
        (conversion_root.join("nested/model-2"), "direct child"),
        (
            temp_dir.path().join("data/models/custom-model"),
            "direct child",
        ),
        (
            conversion_root.join(".sceneworks-finalize-backups"),
            "reserved",
        ),
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            request_convert(&output_dir),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{output_dir:?}: {body}");
        assert!(
            body["detail"]
                .as_str()
                .is_some_and(|detail| detail.contains(expected)),
            "{output_dir:?}: expected {expected:?} in {body}"
        );
    }

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    metadata_server.abort();
    assert_eq!(
        jobs.as_array().expect("jobs array").len(),
        1,
        "invalid conversion targets must fail before persistence"
    );
}

/// Write a three-variant convert-at-install family that SHARES one source repo — the Anima shape: each
/// card names its own `mlx.convertSourceFile` inside `owner/shared`, and the per-variant downloads are
/// serialized, so one variant's weights land while the other's are still streaming.
fn shared_repo_convert_manifest(config_dir: &std::path::Path) {
    std::fs::create_dir_all(config_dir).expect("manifest dir creates");
    let models = ["alpha", "beta", "gamma"]
        .into_iter()
        .map(|variant| {
            json!({
                "id": format!("fixture_{variant}"),
                "name": format!("Fixture {variant}"),
                "type": "image",
                "family": "fixture",
                "downloads": [{
                    "provider": "huggingface",
                    "repo": "owner/shared",
                    "revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "files": [format!("split_files/diffusion_models/{variant}.safetensors")]
                }],
                "mlx": {
                    "requiresConversion": true,
                    "converter": "anima_quant",
                    "convertSourceRepo": "owner/shared",
                    "convertSourceFile": format!("split_files/diffusion_models/{variant}.safetensors")
                }
            })
        })
        .collect::<Vec<_>>();
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        serde_json::to_vec(&json!({ "schemaVersion": 1, "models": models }))
            .expect("manifest serializes"),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(config_dir);
}

#[tokio::test]
async fn retired_quantize_only_conversion_is_refused_before_enqueue() {
    let temp = tempfile::tempdir().unwrap();
    let _env = isolate_hf_cache();
    let settings = test_settings(&temp);
    let manifests = settings.config_dir.join("manifests");
    std::fs::create_dir_all(&manifests).unwrap();
    std::fs::write(manifests.join("builtin.models.jsonc"), serde_json::to_vec(&json!({
        "schemaVersion":1, "models":[{
            "id":"fixture_turnkey", "name":"Fixture Turnkey", "type":"image", "family":"fixture",
            "mlx":{"repo":"owner/turnkey"}, "downloads":[]
        }]
    })).unwrap()).unwrap();
    write_empty_sibling_manifests(&manifests);
    let output = settings.data_dir.join("models/mlx/fixture_turnkey");
    let app = create_training_fixture_app(settings).unwrap();
    let (status, refused) = request(
        app.clone(),
        "POST",
        "/api/v1/models/fixture_turnkey/convert",
        json!({"quantizeBits":4}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
    assert_eq!(refused["detail"], crate::models::QUANTIZE_ONLY_UNSUPPORTED);
    let (status, refused) = request(app.clone(), "POST", "/api/v1/jobs", json!({
        "type":"model_convert", "requestedGpu":"auto", "payload":{
            "modelId":"fixture_turnkey", "sourceRepo":"owner/turnkey", "outputDir":output.display().to_string(),
            "quantizeOnly":true, "quantizeBits":4
        }
    })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
    assert_eq!(refused["detail"], crate::models::QUANTIZE_ONLY_UNSUPPORTED);
    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert!(jobs.as_array().unwrap().is_empty());
}

#[test]
fn shipped_anima_variants_declare_distinct_conversion_sources() {
    for variant in ["base", "aesthetic", "turbo"] {
        let entry =
            sceneworks_core::builtin_manifests::builtin_model_entry(&format!("anima_{variant}"))
                .expect("shipped Anima variant");
        let source_file = format!("split_files/diffusion_models/anima-{variant}-v1.0.safetensors");
        assert_eq!(entry["mlx"]["convertSourceRepo"], "circlestone-labs/Anima");
        assert_eq!(entry["mlx"]["convertSourceFile"], source_file);
        assert!(entry["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .any(|download| {
                download["repo"] == "circlestone-labs/Anima"
                    && download["files"]
                        .as_array()
                        .is_some_and(|files| files.iter().any(|file| file == &source_file))
            }));
    }
}

/// Seed `file` into the HF cache snapshot for `repo` under `data_dir`, the way a completed download
/// leaves it (`refs/main` → `snapshots/<rev>/<file>`).
fn seed_snapshot_file(data_dir: &std::path::Path, repo: &str, file: &str) {
    let revision = "a".repeat(40);
    let repo_dir = huggingface_repo_cache_path(data_dir, repo).expect("repo cache path");
    let snapshot = repo_dir.join("snapshots").join(&revision);
    let path = snapshot.join(file);
    std::fs::create_dir_all(path.parent().expect("snapshot parent")).expect("snapshot dir creates");
    std::fs::write(&path, b"weights").expect("source file writes");
    std::fs::create_dir_all(repo_dir.join("refs")).expect("refs dir creates");
    std::fs::write(repo_dir.join("refs").join("main"), &revision).expect("refs/main writes");
}

/// Michael, on-device (Anima 2B Turbo): the three Anima variants share `circlestone-labs/Anima` and
/// download one at a time, so the sibling cards flipped to *downloaded* the moment THEIR files landed.
/// Converting the variant whose 4 GB DiT was still streaming enqueued a job that the worker failed
/// instantly with a bare "Anima source DiT is missing." — indistinguishable from a real defect. The
/// convert request boundary must refuse it while it can still explain why, and must NOT block the
/// sibling whose weights ARE on disk.
#[tokio::test]
async fn model_convert_is_refused_while_its_source_weights_are_still_downloading() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let _env = isolate_hf_cache();
    shared_repo_convert_manifest(&temp_dir.path().join("config/manifests"));
    let settings = test_settings(&temp_dir);
    let data_dir = settings.data_dir.clone();
    let jobs_db_path = settings.jobs_db_path.clone();
    let app = create_training_fixture_app(settings).expect("app creates");

    // Nothing cached at all: the source repo, not just one variant's file, is missing.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/models/fixture_alpha/convert",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert!(
        body["detail"].as_str().is_some_and(
            |detail| detail.contains("owner/shared") && detail.contains("not downloaded")
        ),
        "an uncached source repo must say so: {body}"
    );

    // Alpha's weights land; beta's are still streaming (the Anima situation).
    seed_snapshot_file(
        &data_dir,
        "owner/shared",
        "split_files/diffusion_models/alpha.safetensors",
    );
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/models/fixture_beta/convert",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert!(
        body["detail"].as_str().is_some_and(|detail| detail
            .contains("split_files/diffusion_models/beta.safetensors")
            && detail.contains("has not finished downloading")),
        "a shared-repo sibling's missing file must name the file, not the repo: {body}"
    );

    // The variant whose weights ARE cached converts — the gate refuses the unready one only.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/models/fixture_alpha/convert",
        json!({}),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "a cached source must still convert: {body}"
    );
    assert_eq!(
        body["payload"]["modelManifestEntries"][0]["id"],
        "fixture_alpha"
    );

    // Every variant must freeze its own source row, even after all three siblings share a
    // downloaded repository. Selecting by repository alone silently freezes the first row.
    for variant in ["beta", "gamma"] {
        seed_snapshot_file(
            &data_dir,
            "owner/shared",
            &format!("split_files/diffusion_models/{variant}.safetensors"),
        );
        let (status, accepted) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/models/fixture_{variant}/convert"),
            json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{accepted}");
        assert_eq!(
            accepted["payload"]["modelManifestEntries"][0]["id"],
            format!("fixture_{variant}")
        );
        assert_eq!(
            accepted["payload"]["modelManifestEntries"][0]["downloads"][0]["files"][0],
            format!("split_files/diffusion_models/{variant}.safetensors")
        );
        let connection = rusqlite::Connection::open(&jobs_db_path).expect("jobs db opens");
        let binding: String = connection
            .query_row(
                "SELECT portable_model_binding_json FROM jobs WHERE id = ?1",
                [accepted["id"].as_str().expect("convert job id")],
                |row| row.get(0),
            )
            .expect("frozen conversion binding");
        assert!(
            binding.contains(&format!(
                "split_files/diffusion_models/{variant}.safetensors"
            )),
            "the frozen source closure must select the requested variant: {binding}"
        );
    }

    let (status, forged) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "model_convert",
            "requestedGpu": "auto",
            "payload": {
                "modelId": "fixture_beta",
                "sourceRepo": "owner/shared",
                "sourceFile": "split_files/diffusion_models/alpha.safetensors",
                "converter": "anima_quant",
                "outputDir": data_dir.join("models/mlx/forged-beta").display().to_string()
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{forged}");

    // An in-flight download for the model itself is reported as such, with its progress, even once
    // the file exists (a re-download of the same variant).
    let (status, download) = request(
        app.clone(),
        "POST",
        "/api/v1/models/fixture_alpha/download",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{download}");
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/models/fixture_alpha/convert",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert!(
        body["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("still downloading")),
        "an in-flight download for this model must be named as the reason: {body}"
    );
}

/// The route-derived output path is a trust-boundary input too. Confinement must run before
/// `model_catalog` performs its filesystem/cache sweep, so an invalid path-shaped ID wins over the
/// catalog's otherwise-observable "Model not found" response.
#[tokio::test]
async fn typed_model_convert_confines_route_id_before_catalog_lookup() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    for (encoded_model_id, expected) in [
        ("%2E%2E", "direct child"),
        (".sceneworks-finalize-backups", "reserved"),
    ] {
        let endpoint = format!("/api/v1/models/{encoded_model_id}/convert");
        let (status, body) = request(app.clone(), "POST", &endpoint, json!({})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{endpoint}: {body}");
        let detail = body["detail"].as_str().unwrap_or_default();
        assert!(
            detail.contains(expected),
            "{endpoint}: confinement must precede catalog/404 work, got {body}"
        );
        assert!(
            !detail.contains("Model not found"),
            "{endpoint}: invalid route ID must not fall through to catalog lookup"
        );
    }
}

#[tokio::test]
async fn interleave_shifts_survive_typed_and_raw_job_ingress() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = create_project(app.clone(), &"Interleave shifts").await;
    let project_id = project["id"].as_str().expect("project id");
    let payload = json!({
        "projectId": project_id,
        "model": "sensenova_u1_8b_infographic_v3",
        "prompt": "tree",
        "advanced": {"schedulerShift": 9, "timestepShift": 1.5},
    });
    for (path, body) in [
        ("/api/v1/image/interleave/jobs", payload.clone()),
        (
            "/api/v1/jobs",
            json!({
                "type": "image_interleave",
                "projectId": project_id,
                "requestedGpu": "auto",
                "payload": payload,
            }),
        ),
    ] {
        let (status, response) = request(app.clone(), "POST", path, body).await;
        assert_eq!(status, StatusCode::CREATED, "{path}: {response}");
        assert_eq!(response["payload"]["advanced"]["schedulerShift"], 9);
        assert_eq!(response["payload"]["advanced"]["timestepShift"], 1.5);
        let job_id = response["id"].as_str().expect("created job id");
        let (status, stored) = request(
            app.clone(),
            "GET",
            &format!("/api/v1/jobs/{job_id}"),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{path}: {stored}");
        assert_eq!(stored["payload"]["advanced"]["schedulerShift"], 9);
        assert_eq!(stored["payload"]["advanced"]["timestepShift"], 1.5);
    }
    let (status, refused) = request(
        app,
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_vqa",
            "projectId": project_id,
            "requestedGpu": "auto",
            "payload": {"advanced": {"schedulerShift": 9, "timestepShift": 1.5}},
        }),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{refused}");
    assert_eq!(refused["code"], "ConflictingAliases");
}

/// sc-13617 / F-011: retry and duplicate merge payloadChanges into an existing generation
/// payload. Validate the merged model before either operation can persist a new job.
#[tokio::test]
async fn retry_and_duplicate_reject_path_unsafe_merged_generation_model_before_create() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Audio Project").await;
    let project_id = project["id"].as_str().expect("project id");
    let (status, audio_job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "kokoro_82m",
            "prompt": "Safe original",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{audio_job}");

    let (status, vqa_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/vqa/jobs",
        json!({
            "projectId": project_id,
            "sourceAssetId": "asset-1",
            "question": "What is shown?",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{vqa_job}");

    let (status, interleave_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/interleave/jobs",
        json!({
            "projectId": project_id,
            "prompt": "Create a safe image",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{interleave_job}");

    for job in [&audio_job, &vqa_job, &interleave_job] {
        let job_id = job["id"].as_str().expect("job id");
        for operation in ["retry", "duplicate"] {
            let (status, body) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{job_id}/{operation}"),
                json!({ "payloadChanges": { "model": "../../outside" } }),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{} {operation}: {body}",
                job["type"]
            );
        }
    }

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(jobs.as_array().expect("jobs array").len(), 3);
}

#[tokio::test]
async fn retry_and_duplicate_alias_patches_override_persisted_values() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp = tempfile::tempdir().unwrap();
    write_style_test_manifests(&temp.path().join("config"));
    let app = pinned_jobs_fixture_app(test_settings(&temp)).unwrap();
    let (_, project) = create_project(app.clone(), "Alias patches").await;
    let (status, original) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId":project["id"], "mode":"text_to_image", "prompt":"fox", "model":"sdxl",
            "count":1,"width":1024,"height":1024,"ipAdapterScale":0.5
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{original}");
    let original_id = original["id"].as_str().unwrap();
    for operation in ["retry", "duplicate"] {
        let (status, patched) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{original_id}/{operation}"),
            json!({"payloadChanges":{"ip_adapter_scale":0.75}}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{operation}: {patched}");
        assert_eq!(patched["payload"]["ipAdapterScale"], 0.75);
        assert_eq!(patched["payload"]["ip_adapter_scale"], 0.75);
        // A later canonical patch must also update the retained legacy spelling.
        let id = patched["id"].as_str().unwrap();
        let (status, repatched) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{id}/{operation}"),
            json!({"payloadChanges":{"ipAdapterScale":0.25}}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{operation}: {repatched}");
        assert_eq!(repatched["payload"]["ipAdapterScale"], 0.25);
        assert_eq!(repatched["payload"]["ip_adapter_scale"], 0.25);
        let (status, refused) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{id}/{operation}"),
            json!({"payloadChanges":{"ipAdapterScale":0.25,"ip_adapter_scale":0.9}}),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{refused}");
        assert_eq!(refused["code"], "ConflictingAliases");
    }
    let (_, unchanged) = request(
        app,
        "GET",
        &format!("/api/v1/jobs/{original_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(unchanged["payload"], original["payload"]);
}

/// sc-13639: retry/duplicate are alternate image-job creation boundaries. Their shallow
/// `payloadChanges` merge must not let a caller manufacture the catalog-only authorization bit,
/// a hosted tuple, or an app-managed local path that the original typed image route would reject.
#[tokio::test]
async fn retry_and_duplicate_reauthorize_merged_control_weights_before_create() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_style_test_manifests(&temp_dir.path().join("config"));
    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Control Retry Project").await;
    let project_id = project["id"].as_str().expect("project id");
    let (status, original) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_image",
            "prompt": "a fox",
            "model": "sdxl",
            "count": 1,
            "width": 1024,
            "height": 1024
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{original}");
    let job_id = original["id"].as_str().expect("job id");

    let forged_hosted = json!({
        "advanced": {
            "controlWeights": {
                "overlayId": "forged-overlay",
                "_catalogAuthorized": true,
                "repo": "attacker/weights",
                "filename": "payload.safetensors",
                "revision": "0123456789abcdef0123456789abcdef01234567"
            }
        }
    });
    let forged_path = json!({
        "advanced": {
            "controlWeights": {
                "path": temp_dir.path()
                    .join("data/models/krea_2/control.safetensors")
                    .display()
                    .to_string(),
                "_catalogAuthorized": true
            }
        }
    });
    for operation in ["retry", "duplicate"] {
        for injection in [&forged_hosted, &forged_path] {
            let (status, body) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{job_id}/{operation}"),
                json!({ "payloadChanges": injection }),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{operation} must reject {injection}: {body}"
            );
        }
    }

    // A retry retains the original frozen source, even for a valid new control choice. A
    // duplicate may instead make a fresh admission after the control tuple is canonicalized.
    for operation in ["retry", "duplicate"] {
        let (status, body) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{operation}"),
            json!({
                "payloadChanges": {
                    "advanced": {
                        "controlWeights": {
                            "repo": "xinsir/controlnet-openpose-sdxl-1.0",
                            "filename": "diffusion_pytorch_model.safetensors",
                            "revision": "0123456789abcdef0123456789abcdef01234567",
                            "_catalogAuthorized": true
                        }
                    }
                }
            }),
        )
        .await;
        if operation == "retry" {
            assert_eq!(status, StatusCode::CONFLICT, "{operation}: {body}");
            assert!(body["detail"].as_str().is_some_and(|detail| detail
                .contains("replay source-affecting choices differ from frozen admission")));
            continue;
        }
        assert_eq!(status, StatusCode::CREATED, "{operation}: {body}");
        let weights = body["payload"]["advanced"]["controlWeights"]
            .as_object()
            .expect("canonical controlWeights");
        assert_eq!(
            weights.get("repo").and_then(Value::as_str),
            Some("xinsir/controlnet-openpose-sdxl-1.0")
        );
        assert_eq!(
            weights.get("filename").and_then(Value::as_str),
            Some("diffusion_pytorch_model.safetensors")
        );
        assert!(!weights.contains_key("revision"));
        assert!(!weights.contains_key("_catalogAuthorized"));
    }

    // Legitimate operations retain their existing success semantics after the merged payload is
    // canonicalized; rejected injections above must not have persisted hidden jobs.
    for operation in ["retry", "duplicate"] {
        let (status, body) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{operation}"),
            json!({ "payloadChanges": { "prompt": format!("safe {operation}") } }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{operation}: {body}");
        assert_eq!(
            body["payload"]["prompt"],
            format!("safe {operation}"),
            "{operation} must persist the clean merged payload"
        );
    }
    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(
        jobs.as_array().expect("jobs array").len(),
        4,
        "only the original, freshly authorized duplicate, and two clean operations may persist"
    );
}

/// Review finding 3: the claim-time historical upgrade re-resolves the authored text encoder the
/// same way create/retry/duplicate do, instead of comparing a carrier that never re-ran the stamp.
/// A historical job whose encoder choice has since disappeared fails with that resolution's own
/// reason (not a generic identity mismatch), proving the authored choice was resolved, not dropped.
#[cfg(target_os = "macos")]
#[tokio::test]
async fn historical_upgrade_re_resolves_the_authored_text_encoder() {
    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let manifest_dir = temp_dir.path().join("config/manifests");
    single_model_manifest(&manifest_dir, "krea_2_turbo", "SceneWorks/krea-2-turbo-mlx");
    use_shipped_default_image_package(&manifest_dir, "krea_2_turbo");
    let jobs_db_path = test_settings(&temp_dir).jobs_db_path;
    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let stale_id = "text_encoder_ffffffffffffffffffffffffffffffff";
    let (status, created) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({"projectId":"project-1","mode":"text_to_image","prompt":"mist",
            "model":"krea_2_turbo","count":1,"width":1024,"height":1024}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    let jobs_store = sceneworks_core::jobs_store::JobsStore::new(jobs_db_path);
    let admitted = jobs_store.get_job(created["id"].as_str().unwrap()).unwrap();
    let mut payload = admitted.payload.clone();
    payload
        .entry("advanced")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .expect("advanced")
        .insert("textEncoderModel".into(), json!(stale_id));
    payload["modelManifestEntry"]["resolvedTextEncoder"] = json!({
        "selectionId": stale_id, "sourceKind": "directory",
        "path": temp_dir.path().join("old-root/text-encoder")
    });
    let historical = jobs_store
        .create_job(crate::CreateJob {
            job_type: admitted.job_type.clone(),
            project_id: admitted.project_id.clone(),
            project_name: None,
            payload,
            requested_gpu: admitted.requested_gpu.clone(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .unwrap();
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        json!({"workerId":"encoder-worker","gpuId":"mlx","platform":"macos","gpuName":"MLX",
            "capabilities":["gpu","image_generate"],"loadedModels":[]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, claim) = request(
        app,
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("encoder-worker", TestPortableRoute::MlxMacos),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{claim}");
    assert_ne!(claim["job"]["id"], json!(historical.id), "{claim}");
    let failed = jobs_store.get_job(&historical.id).unwrap();
    assert_eq!(failed.status, crate::JobStatus::Failed, "{failed:?}");
    let expected_refusal = if cfg!(feature = "worker") {
        "is unavailable"
    } else {
        "the active runtime has no descriptor for this model"
    };
    assert!(
        failed
            .error
            .as_deref()
            .is_some_and(|error| error.contains(expected_refusal)),
        "{failed:?}"
    );
}

/// SC-18314: the browser authors only an opaque encoder id. Every image-create boundary must
/// discard caller/persisted resolution metadata, resolve the id against current server state, and
/// reject an id that has disappeared instead of silently substituting the model encoder.
#[cfg(target_os = "macos")]
#[tokio::test]
async fn image_create_retry_and_duplicate_resolve_text_encoder_fresh_and_fail_closed() {
    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let manifest_dir = temp_dir.path().join("config/manifests");
    single_model_manifest(&manifest_dir, "krea_2_turbo", "SceneWorks/krea-2-turbo-mlx");
    use_shipped_default_image_package(&manifest_dir, "krea_2_turbo");
    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");

    let stale_id = "text_encoder_ffffffffffffffffffffffffffffffff";
    let base_payload = json!({
        "projectId": "project-1",
        "mode": "text_to_image",
        "prompt": "mist over hills",
        "model": "krea_2_turbo",
        "count": 1,
        "width": 1024,
        "height": 1024
    });
    let mut stale_create = base_payload.clone();
    stale_create["advanced"] = json!({ "textEncoderModel": stale_id });
    // A typed create must ignore any client attempt to carry the private resolution and reject the
    // unavailable authored id from a fresh catalog lookup.
    stale_create["modelManifestEntry"] = json!({
        "resolvedTextEncoder": {
            "selectionId": stale_id,
            "sourceKind": "directory",
            "path": temp_dir.path().join("attacker-selected")
        }
    });
    let expected_refusal = if cfg!(feature = "worker") {
        "is unavailable"
    } else {
        "the active runtime has no descriptor for this model"
    };
    let (status, body) = request(app.clone(), "POST", "/api/v1/image/jobs", stale_create).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["detail"]
        .as_str()
        .is_some_and(|detail| detail.contains(expected_refusal)));

    let (status, original) = request(app.clone(), "POST", "/api/v1/image/jobs", base_payload).await;
    assert_eq!(status, StatusCode::CREATED, "{original}");
    assert!(original["payload"]["modelManifestEntry"]
        .get("resolvedTextEncoder")
        .is_none());
    let job_id = original["id"].as_str().expect("job id");

    for operation in ["retry", "duplicate"] {
        let (status, body) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{operation}"),
            json!({
                "payloadChanges": {
                    "advanced": { "textEncoderModel": stale_id },
                    "modelManifestEntry": {
                        "resolvedTextEncoder": {
                            "selectionId": stale_id,
                            "sourceKind": "directory",
                            "path": temp_dir.path().join("attacker-selected")
                        }
                    }
                }
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {body}");
        assert!(body["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains(expected_refusal)));

        let (status, body) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{operation}"),
            json!({
                "payloadChanges": {
                    "modelManifestEntry": {
                        "resolvedTextEncoder": {
                            "selectionId": stale_id,
                            "sourceKind": "directory",
                            "path": temp_dir.path().join("attacker-selected")
                        }
                    }
                }
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{operation}: {body}");
        assert!(body["payload"]["modelManifestEntry"]
            .get("resolvedTextEncoder")
            .is_none());
    }
}

/// SC-18314: server resolution is worker-private. Seed the store with the exact trusted typed-image
/// metadata shape, then exercise the normal public projection/events and HTTP surfaces. Public raw
/// callers cannot author this private carrier; their canonicalization is tested independently.
/// The raw store and `/jobs/claim` retain the resolution; browser state retains only the opaque id.
#[tokio::test]
async fn public_job_boundaries_hide_selected_text_encoder_path_but_worker_claim_retains_it() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let manifest_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&manifest_dir).expect("manifest dir creates");
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        include_str!("../../../../config/manifests/builtin.models.jsonc"),
    )
    .expect("shipped model manifest writes");
    let (app, state) = raw_detail_fixture_app(test_settings(&temp_dir));
    let selected = temp_dir.path().join("server/private/selected.safetensors");
    let selected_parent = selected.parent().expect("selected parent").to_path_buf();
    let distinct_server_root = temp_dir.path().join("other/managed/models");
    let distinct_canonical_target = temp_dir.path().join("outside/canonical/encoder.bin");
    let selection_id = "text_encoder_0123456789abcdef0123456789abcdef";
    let job_payload = json!({
        "model": "realvisxl",
        "prompt": "/imagine a lake",
        "installedPath": "/public/models/base.safetensors",
        "sourcePath": "/public/loras/style.safetensors",
        "selectedEcho": selected.display().to_string(),
        "advanced": { "textEncoderModel": selection_id },
        "modelManifestEntry": {
            "resolvedTextEncoder": {
                "selectionId": selection_id,
                "sourceKind": "file",
                "path": selected
            }
        }
    });
    let create_request = json!({
        "type": "image_detail",
        "projectId": "project-1",
        "projectName": "Project 1",
        "payload": job_payload,
        "requestedGpu": "auto"
    });
    async fn create_trusted_job(state: &crate::AppState, request: &Value) -> Value {
        use sceneworks_core::checkpoint_import::{
            CheckpointContainerV1, ImportLayerV1, ImportPlanV1, SourceLocatorV1,
        };
        let plan = ImportPlanV1::new(
            "checkpoint-plan-private-boundary",
            "sdxl",
            vec![ImportLayerV1 {
                layer_id: "checkpoint".into(),
                role: "checkpoint".into(),
                target_path: "model.safetensors".into(),
                container: CheckpointContainerV1::Safetensors,
                source: SourceLocatorV1::linked(
                    "root-approved",
                    "model.safetensors",
                    "b".repeat(64),
                )
                .unwrap(),
            }],
        )
        .unwrap();
        let provenance = sceneworks_core::model_artifacts::provenance::checkpoint_model_provenance(
            &plan,
            "private-boundary-model",
        )
        .unwrap();
        let job = state
            .jobs_store
            .create_job_with_model_provenance(
                crate::CreateJob {
                    job_type: crate::JobType::ImageDetail,
                    project_id: Some("project-1".into()),
                    project_name: Some("Project 1".into()),
                    payload: request["payload"].as_object().unwrap().clone(),
                    requested_gpu: "auto".into(),
                    source_job_id: None,
                    duplicate_of_job_id: None,
                    attempts: 1,
                    initial_status: None,
                    memory_warning: None,
                },
                Some(&provenance),
            )
            .unwrap();
        assert_eq!(
            state.jobs_store.model_provenance(&job.id).unwrap(),
            Some(provenance.clone())
        );
        assert_eq!(job.extra["modelProvenance"], provenance);
        // Typed admission freezes a portable binding at create; this directly seeded row must be
        // bound the same way (an unbound model job is unclaimable, and its historical upgrade would
        // re-resolve the fixture's opaque encoder id against a catalog that has no such option).
        crate::tests::support::bind_inserted_test_job(
            state,
            &job.id,
            crate::tests::support::TestPortableRoute::MlxMacos,
        );
        crate::publish(state, "job.updated", &job);
        crate::request_queue_publish(state);
        crate::flush_queue_publishes(state).await.unwrap();
        serde_json::to_value(crate::public_job_snapshot(job)).unwrap()
    }
    let assert_public = |surface: &str, value: &Value| {
        let encoded = value.to_string();
        assert!(
            !encoded.contains("resolvedTextEncoder"),
            "{surface} exposed server-private resolution: {value}"
        );
        assert!(
            !encoded.contains(selected.to_string_lossy().as_ref()),
            "{surface} exposed selected filesystem path: {value}"
        );
        assert!(
            !encoded.contains(selected_parent.to_string_lossy().as_ref()),
            "{surface} exposed selected filesystem prefix: {value}"
        );
        assert!(
            !encoded.contains(distinct_server_root.to_string_lossy().as_ref()),
            "{surface} exposed an allowed model root: {value}"
        );
        assert!(
            !encoded.contains(distinct_canonical_target.to_string_lossy().as_ref()),
            "{surface} exposed a distinct canonical target: {value}"
        );
    };

    let mut events = state.events.subscribe();
    let created = create_trusted_job(&state, &create_request).await;
    assert_public("create response", &created);
    assert_eq!(
        created["payload"]["advanced"]["textEncoderModel"],
        selection_id
    );
    assert_eq!(created["payload"]["prompt"], "/imagine a lake");
    assert!(created["payload"].get("installedPath").is_none());
    assert!(created["payload"].get("sourcePath").is_none());
    assert_eq!(
        created["payload"]["selectedEcho"],
        "[selected text encoder]"
    );
    let job_id = created["id"].as_str().expect("job id").to_owned();
    let raw = state.jobs_store.get_job(&job_id).expect("raw job reads");
    assert_eq!(
        raw.payload["installedPath"],
        "/public/models/base.safetensors"
    );
    assert_eq!(raw.payload["sourcePath"], "/public/loras/style.safetensors");
    assert_eq!(
        raw.payload["modelManifestEntry"]["resolvedTextEncoder"]["path"],
        selected.display().to_string(),
        "public projection must not mutate the worker-owned stored row"
    );
    assert_eq!(
        raw.payload["selectedEcho"],
        selected.display().to_string(),
        "the raw worker payload must retain an exact selected-path echo"
    );
    let mut raw_with_extra = raw.clone();
    raw_with_extra.status = sceneworks_core::contracts::JobStatus::Failed;
    raw_with_extra.extra.insert(
        "partialAssetPath".to_owned(),
        Value::String("/public/outputs/partial.png".to_owned()),
    );
    let projected_extra =
        serde_json::to_value(crate::public_job_snapshot(raw_with_extra)).expect("job serializes");
    assert_eq!(
        projected_extra["partialAssetPath"], "/public/outputs/partial.png",
        "unrelated partial output paths remain public contract data"
    );

    for expected in ["job.updated", "queue.updated"] {
        let event = tokio::time::timeout(Duration::from_secs(1), events.next())
            .await
            .expect("create event arrives")
            .expect("event stream remains open");
        assert_eq!(event.event, expected);
        assert_public(
            &format!("live {expected}"),
            &serde_json::from_str(&event.data).expect("event data parses"),
        );
    }

    let (status, listed) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_public("list response", &listed);
    let (status, fetched) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{job_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_public("get response", &fetched);
    let (status, queue) = request(app.clone(), "GET", "/api/v1/queue", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_public("queue response", &queue);

    let (status, reconnect) = request_sse_prefix(app.clone(), "/api/v1/jobs/events", 3).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reconnect[1].0, "jobs.snapshot");
    assert_public("reconnect jobs.snapshot", &reconnect[1].1);
    assert_eq!(reconnect[2].0, "queue.updated");
    assert_public("reconnect queue.updated", &reconnect[2].1);

    // Give replay a normally admitted Detail row with an immutable source binding. A direct
    // jobs-store row above deliberately tests projection of historical private metadata, but
    // portable replay must reject that row because it never went through source admission.
    let (status, admitted) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "projectName": "Project 1",
            "requestedGpu": "auto",
            "payload": { "model": "realvisxl", "sourceAssetId": "asset-1", "prompt": "lake" }
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "admitted Detail job: {admitted}"
    );
    let admitted_id = admitted["id"].as_str().expect("admitted job id");
    for operation in ["retry", "duplicate"] {
        let (status, response) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{admitted_id}/{operation}"),
            json!({ "payloadChanges": { "prompt": format!("safe {operation}") } }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{operation}: {response}");
        assert_public(&format!("{operation} response"), &response);
    }

    let (status, canceled_one) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{canceled_one}");
    assert_public("single cancel response", &canceled_one);
    let (status, cleared_one) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/clear"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{cleared_one}");
    assert_public("single clear response", &cleared_one);

    let (status, canceled) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/cancel-pending",
        json!({ "projectId": "project-1" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{canceled}");
    assert_public("cancel-pending response", &canceled);

    // Seed a fresh row for the one private boundary: a compatible worker claim. The raw payload
    // must survive public projection intact so the worker can validate and prepare its receipt.
    create_trusted_job(&state, &create_request).await;
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "worker-1",
            &["gpu", "mlx", "image_detail"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, claimed) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-1", TestPortableRoute::MlxMacos),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{claimed}");
    assert_eq!(
        claimed["job"]["payload"]["modelManifestEntry"]["resolvedTextEncoder"]["path"],
        selected.display().to_string(),
        "the worker claim must retain the server-private exact source"
    );
    let claimed_id = claimed["job"]["id"].as_str().expect("claimed id");
    let attempt_claim = extract_attempt_claim(&claimed);
    while tokio::time::timeout(Duration::from_millis(25), events.next())
        .await
        .is_ok()
    {}
    let (status, progress) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{claimed_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "running",
                "stage": "running",
                "progress": 0.5,
                "message": "halfway",
                "workerId": "worker-1"
            }),
            &attempt_claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{progress}");
    assert_public("progress response", &progress);
    let progress_event = tokio::time::timeout(Duration::from_secs(1), events.next())
        .await
        .expect("progress job.updated arrives")
        .expect("event stream remains open");
    assert_eq!(progress_event.event, "job.updated");
    assert_public(
        "progress job.updated",
        &serde_json::from_str(&progress_event.data).expect("progress event parses"),
    );
    let progress_queue = tokio::time::timeout(Duration::from_secs(1), events.next())
        .await
        .expect("progress queue.updated arrives")
        .expect("event stream remains open");
    assert_eq!(progress_queue.event, "queue.updated");
    assert_public(
        "progress queue.updated",
        &serde_json::from_str(&progress_queue.data).expect("progress queue event parses"),
    );

    let private_error = format!(
        "Selected text encoder must be inside an app-managed directory ({}, {}). Pinned target changed from {} to {}",
        selected_parent.display(),
        distinct_server_root.display(),
        selected.display(),
        distinct_canonical_target.display()
    );
    let private_result = json!({
        "partialAssetPath": "/public/outputs/partial.png",
        "selectedReceipt": selected.display().to_string()
    });
    let (status, failed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{claimed_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "failed",
                "stage": "failed",
                "progress": 1,
                "message": format!("Selected encoder failed at {}", selected.display()),
                "error": private_error,
                "result": private_result,
                "workerId": "worker-1"
            }),
            &attempt_claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{failed}");
    assert_public("failed progress response", &failed);
    assert!(failed["error"]
        .as_str()
        .is_some_and(|error| error.contains("Selected text encoder must be inside")));
    assert!(failed["error"]
        .as_str()
        .is_some_and(|error| error.contains("[selected text encoder]")));
    assert_eq!(
        failed["result"]["partialAssetPath"],
        "/public/outputs/partial.png"
    );
    assert_eq!(
        failed["result"]["selectedReceipt"],
        "[selected text encoder]"
    );
    let raw_failed = state
        .jobs_store
        .get_job(claimed_id)
        .expect("raw failure reads");
    assert_eq!(raw_failed.error.as_deref(), Some(private_error.as_str()));
    assert!(raw_failed
        .message
        .contains(selected.to_string_lossy().as_ref()));
    assert_eq!(
        raw_failed.result["selectedReceipt"],
        selected.display().to_string()
    );
    let failed_event = tokio::time::timeout(Duration::from_secs(1), events.next())
        .await
        .expect("failed job.updated arrives")
        .expect("event stream remains open");
    assert_eq!(failed_event.event, "job.updated");
    assert_public(
        "failed job.updated",
        &serde_json::from_str(&failed_event.data).expect("failed event parses"),
    );
    let (status, failed_get) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{claimed_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_public("failed get response", &failed_get);
    let (status, failed_list) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_public("failed list response", &failed_list);
    let (status, failed_reconnect) =
        request_sse_prefix(app.clone(), "/api/v1/jobs/events", 3).await;
    assert_eq!(status, StatusCode::OK);
    assert_public("failed reconnect jobs.snapshot", &failed_reconnect[1].1);
    assert_public("failed reconnect queue.updated", &failed_reconnect[2].1);
    let (status, cleared_terminal) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{claimed_id}/clear"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{cleared_terminal}");
    assert_public("terminal clear response", &cleared_terminal);

    // The supervisor crash report wraps its snapshot in `Option<JobSnapshot>` rather than using
    // the ordinary progress response. Claim one final raw row so that container boundary is also
    // proven public while the persisted worker payload remains exact.
    let termination_job = create_trusted_job(&state, &create_request).await;
    let termination_job_id = termination_job["id"]
        .as_str()
        .expect("termination job id")
        .to_owned();
    let (status, termination_claim) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-1", TestPortableRoute::MlxMacos),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{termination_claim}");
    assert_eq!(termination_claim["job"]["id"], termination_job_id);
    let (status, terminated) = request(
        app,
        "POST",
        "/api/v1/workers/worker-1/terminated",
        json!({ "signal": 9, "exitCode": null }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{terminated}");
    assert_eq!(terminated["id"], termination_job_id);
    assert_public("worker-terminated response", &terminated);
    let raw_terminated = state
        .jobs_store
        .get_job(&termination_job_id)
        .expect("raw terminated job reads");
    assert_eq!(
        raw_terminated.payload["modelManifestEntry"]["resolvedTextEncoder"]["path"],
        selected.display().to_string(),
        "worker-termination projection must not mutate the stored worker payload"
    );
}

#[test]
fn selected_encoder_root_file_parent_is_never_a_universal_redaction_prefix() {
    #[cfg(unix)]
    let selected = std::path::Path::new("/selected.safetensors");
    #[cfg(windows)]
    let selected = std::path::Path::new(r"C:\selected.safetensors");

    let cases = [
        (
            "https://example.com/models/help",
            "https://example.com/models/help",
        ),
        (
            "keep this/that slash-bearing prose",
            "keep this/that slash-bearing prose",
        ),
        ("/", "/"),
        ("root: / and keep this", "root: / and keep this"),
        ("root: /; keep this", "root: /; keep this"),
        (r#"root: "/" and keep this"#, r#"root: "/" and keep this"#),
        (
            "/another/private/models/escaped.safetensors",
            "[selected text encoder]",
        ),
    ];
    for (input, expected) in cases {
        let mut actual = input.to_owned();
        crate::redact_private_text_encoder_diagnostic(&mut actual);
        assert_eq!(actual, expected, "input: {input}");
    }

    let mut selected = selected.display().to_string();
    crate::redact_private_text_encoder_diagnostic(&mut selected);
    assert_eq!(selected, "[selected text encoder]");
}

#[cfg(unix)]
#[test]
fn selected_encoder_symlink_canonical_target_is_redacted_without_using_root() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let lexical_parent = temp_dir.path().join("managed/text-encoders");
    let escaped_parent = temp_dir.path().join("outside-root");
    std::fs::create_dir_all(&lexical_parent).expect("lexical parent creates");
    std::fs::create_dir_all(&escaped_parent).expect("escaped parent creates");
    let canonical_target = escaped_parent.join("target.safetensors");
    std::fs::write(&canonical_target, b"sentinel").expect("target writes");
    let lexical = lexical_parent.join("selected.safetensors");
    std::os::unix::fs::symlink(&canonical_target, &lexical).expect("symlink creates");

    let mut diagnostic = format!(
        "Selected text encoder resolved from {} to {}; allowed roots: {}",
        lexical.display(),
        canonical_target.display(),
        temp_dir.path().join("another/model/root").display()
    );
    crate::redact_private_text_encoder_diagnostic(&mut diagnostic);
    assert!(!diagnostic.contains(temp_dir.path().to_string_lossy().as_ref()));
    assert!(diagnostic.contains("Selected text encoder resolved from"));
    assert!(diagnostic.contains("[selected text encoder]"));
}

#[test]
fn selected_encoder_path_token_scrubber_handles_wrappers_and_preserves_web_urls() {
    let cases = [
        ("source:/private/model", "source:[selected text encoder]"),
        ("`/private/model with spaces`", "[selected text encoder]"),
        ("</private/model>", "[selected text encoder]"),
        (
            r"source=C:\Models\private\model",
            "source=[selected text encoder]",
        ),
        (
            r"source=\\server\share\private\model",
            "source=[selected text encoder]",
        ),
        ("file:///private/model", "[selected text encoder]"),
        (
            "https://example.com/private/model",
            "https://example.com/private/model",
        ),
        (
            "//cdn.example.com/private/model",
            "//cdn.example.com/private/model",
        ),
        ("relative/model", "relative/model"),
        ("./relative/model", "./relative/model"),
        ("../relative/model", "../relative/model"),
        ("~/relative/model", "~/relative/model"),
        ("${HOME}/relative/model", "${HOME}/relative/model"),
        (
            "/Volumes/External Models/encoder.safetensors changed",
            "[selected text encoder]",
        ),
        (
            "at /tmp/private see https://example.com/public",
            "at [selected text encoder]",
        ),
        ("/💾", "[selected text encoder]"),
        ("/_", "[selected text encoder]"),
        ("/...", "[selected text encoder]"),
        ("/", "/"),
        (r"C:\", r"C:\"),
    ];

    for (input, expected) in cases {
        let mut actual = input.to_owned();
        crate::redact_private_text_encoder_diagnostic(&mut actual);
        assert_eq!(actual, expected, "input: {input}");
    }
}

#[test]
fn selected_encoder_exact_scrub_obeys_file_and_directory_component_boundaries() {
    let file = crate::private_text_encoder_path_spellings("/models/x.safetensors", Some("file"));
    let windows_file =
        crate::private_text_encoder_path_spellings("C:/Models/X.safetensors", Some("file"));
    let windows_unc = crate::private_text_encoder_path_spellings(
        r"\\Server\Share\Encoder.safetensors",
        Some("file"),
    );
    let encoded_file = crate::private_text_encoder_path_spellings(
        "/Volumes/External Models/x.safetensors",
        Some("file"),
    );
    let unix_backslash = crate::private_text_encoder_path_spellings(r"/models/a\b", Some("file"));
    let directory =
        crate::private_text_encoder_path_spellings("/models/encoder", Some("directory"));
    let trailing_directory =
        crate::private_text_encoder_path_spellings("/models/encoder/", Some("directory"));
    let cases = [
        (&file, "/models/x.safetensors", "[selected text encoder]"),
        (
            &file,
            "file:///models/x.safetensors",
            "[selected text encoder]",
        ),
        (
            &windows_file,
            "file:///C:/Models/X.safetensors",
            "[selected text encoder]",
        ),
        (
            &windows_file,
            "file:/c:/models/x.safetensors",
            "[selected text encoder]",
        ),
        (
            &windows_file,
            r"c:\models\x.safetensors",
            "[selected text encoder]",
        ),
        (
            &windows_unc,
            "//server/share/encoder.safetensors",
            "[selected text encoder]",
        ),
        (
            &encoded_file,
            "file:///Volumes/External%20Models/x.safetensors",
            "[selected text encoder]",
        ),
        (
            &encoded_file,
            "file:///Volumes/%e2%98%83/x.safetensors",
            "[selected text encoder]",
        ),
        (
            &encoded_file,
            "/Volumes/External%20Models/x.safetensors",
            "/Volumes/External%20Models/x.safetensors",
        ),
        (
            &file,
            "/models/x.safetensors.backup",
            "/models/x.safetensors.backup",
        ),
        (&file, "/models/x.safetensors.", "[selected text encoder]."),
        (&file, "/models/x.safetensors!", "[selected text encoder]!"),
        (
            &file,
            "xhttp:///models/x.safetensors",
            "xhttp://[selected text encoder]",
        ),
        (
            &directory,
            "/models/encoder changed",
            "[selected text encoder] changed",
        ),
        (
            &directory,
            "/models/encoder/shard.safetensors",
            "[selected text encoder]/shard.safetensors",
        ),
        (
            &trailing_directory,
            "/models/encoder/shard.safetensors",
            "[selected text encoder]/shard.safetensors",
        ),
        (&directory, "/models/encoder-v2", "/models/encoder-v2"),
        (
            &directory,
            "/backup/models/encoder",
            "/backup/models/encoder",
        ),
        (
            &directory,
            "https://example.com/models/encoder",
            "https://example.com/models/encoder",
        ),
        (&unix_backslash, "/models/a/b", "/models/a/b"),
    ];

    for (spellings, input, expected) in cases {
        let mut actual = input.to_owned();
        crate::redact_selected_text_encoder_paths(&mut actual, spellings);
        assert_eq!(actual, expected, "input: {input}");
    }

    let unknown_directory = crate::private_text_encoder_path_spellings("/models/unknown", None);
    let mut unknown_descendant = "/models/unknown/shard.safetensors".to_owned();
    crate::redact_selected_text_encoder_paths(&mut unknown_descendant, &unknown_directory);
    assert_eq!(
        unknown_descendant,
        "[selected text encoder]/shard.safetensors"
    );

    let posix_double_slash =
        crate::private_text_encoder_path_spellings("//mnt/Encoder", Some("file"));
    let mut case_distinct_posix = "//mnt/encoder".to_owned();
    crate::redact_selected_text_encoder_paths(&mut case_distinct_posix, &posix_double_slash);
    assert_eq!(case_distinct_posix, "//mnt/encoder");
}

#[test]
fn serialize_job_lora_carries_network_type_to_payload() {
    // A trained LoKr adapter records networkType (epic 2193); the generation
    // payload must carry it so the worker can route LoKr off the MLX backend
    // without opening the file.
    let lora = json!({
        "id": "char",
        "family": "sdxl",
        "networkType": "lokr",
        "source": { "provider": "training" },
    });
    let payload = serialize_job_lora(&lora, &json!({}), "char");
    assert_eq!(
        payload.get("networkType").and_then(Value::as_str),
        Some("lokr")
    );

    // A plain LoRA without the field stays absent/null (treated as lora downstream).
    let plain = serialize_job_lora(&json!({ "id": "x", "family": "sdxl" }), &json!({}), "x");
    assert!(plain.get("networkType").map(Value::is_null).unwrap_or(true));
}

#[test]
fn serialize_job_lora_preserves_exact_model_allowlists_for_the_worker() {
    let catalog_lora = json!({
        "id": "ltx25",
        "family": "ltx-video",
        "modelIds": ["ltx_2_5"],
        "model_ids": ["ltx_2_5_alias"],
    });
    let payload = serialize_job_lora(&catalog_lora, &json!({}), "ltx25");
    assert_eq!(payload["modelIds"], json!(["ltx_2_5"]));
    assert_eq!(payload["model_ids"], json!(["ltx_2_5_alias"]));
}

#[test]
fn serialize_job_lora_carries_accelerator_role_to_payload() {
    // The Krea 2 turbo accelerator LoRA (sc-13882) records `role: accelerator`; the generation payload
    // must carry it so the worker can switch a Krea 2 Raw t2i job to the turbo sampling regime (epic
    // 13879 S3, sc-13883) — the sampling-regime sibling of `conditioningRole`.
    let lora = json!({
        "id": "krea2_turbo_accel",
        "family": "krea_2",
        "role": "accelerator",
        "source": { "provider": "huggingface" },
    });
    let payload = serialize_job_lora(&lora, &json!({}), "krea2_turbo_accel");
    assert_eq!(
        payload.get("role").and_then(Value::as_str),
        Some("accelerator")
    );

    // A plain LoRA without the field stays absent/null (a plain additive residual downstream).
    let plain = serialize_job_lora(&json!({ "id": "x", "family": "krea_2" }), &json!({}), "x");
    assert!(plain.get("role").map(Value::is_null).unwrap_or(true));
}

#[test]
fn person_readiness_reflects_live_worker_capabilities() {
    let workers = vec![
        readiness_worker(
            "gpu",
            WorkerStatus::Idle,
            vec![
                WorkerCapability::PersonDetect,
                WorkerCapability::PersonTrack,
                WorkerCapability::PersonReplace,
            ],
        ),
        readiness_worker(
            "cpu",
            WorkerStatus::Idle,
            vec![
                WorkerCapability::PersonDetectPreview,
                WorkerCapability::PersonTrackPreview,
            ],
        ),
        // Segment capability exists only on an offline worker -> not ready.
        readiness_worker(
            "dead",
            WorkerStatus::Offline,
            vec![WorkerCapability::PersonSegment],
        ),
    ];
    let readiness = person_readiness_from_workers(&workers);
    assert_eq!(readiness["detect"]["ready"], json!(true));
    assert_eq!(readiness["detect"]["capability"], json!("person_detect"));
    assert_eq!(readiness["track"]["ready"], json!(true));
    assert_eq!(readiness["replace"]["ready"], json!(true));
    assert_eq!(readiness["detectPreview"]["ready"], json!(true));
    assert_eq!(readiness["segment"]["ready"], json!(false));
}

/// sc-16260: an `unhealthy` worker is heartbeating, so it is NOT offline — but it has withdrawn
/// every capability it serves and will claim nothing. Readiness must exclude it, or the UI ungates
/// Replace Person on a host whose GPU cannot be initialized.
///
/// Pinned against a worker that still advertises the capability, which is what makes this a real
/// gate rather than a restatement of the capability check: the SAME advertisement reads ready when
/// idle and not-ready when unhealthy.
#[test]
fn person_readiness_excludes_an_unhealthy_worker() {
    let advertised = vec![
        WorkerCapability::PersonDetect,
        WorkerCapability::PersonTrack,
    ];

    let idle = vec![readiness_worker(
        "gpu",
        WorkerStatus::Idle,
        advertised.clone(),
    )];
    assert_eq!(
        person_readiness_from_workers(&idle)["detect"]["ready"],
        json!(true),
        "control: the identical advertisement must read ready while the worker is idle"
    );

    let unhealthy = vec![readiness_worker("gpu", WorkerStatus::Unhealthy, advertised)];
    let readiness = person_readiness_from_workers(&unhealthy);
    assert_eq!(
        readiness["detect"]["ready"],
        json!(false),
        "an unhealthy worker cannot run person detection, whatever its registration still says"
    );
    assert_eq!(readiness["track"]["ready"], json!(false));
}

#[tokio::test]
async fn create_image_job_rejects_over_length_negative_prompt() {
    // sc-8884 (F-082): negativePrompt now shares the prompt char cap.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, error) = request(
        app,
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_image",
            "prompt": "mist over hills",
            "count": 1,
            "negativePrompt": "n".repeat(4001),
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(error["detail"]
        .as_str()
        .is_some_and(|detail| detail.contains("negativePrompt")));
}

#[tokio::test]
async fn create_image_job_rejects_oversized_advanced_object() {
    // sc-8884 (F-082): the free-form `advanced` bag is bounded by serialized size.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, error) = request(
        app,
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_image",
            "prompt": "mist over hills",
            "count": 1,
            "advanced": { "blob": "a".repeat(64 * 1024 + 1) },
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(error["detail"]
        .as_str()
        .is_some_and(|detail| detail.contains("advanced")));
}

#[test]
fn flux3_prompt_enhancement_token_bounds_share_worker_sdk_policy() {
    for (model, limit) in [
        ("flux2_dev", 2_048),
        ("ltx_2_3", 2_048),
        ("flux3_klein_alias", 2_048),
        ("flux3_klein", 3_584),
        ("flux3_klein_base", 3_584),
    ] {
        assert_eq!(
            sceneworks_core::request_validation::prompt_enhancement::max_tokens(model),
            limit
        );
        for tokens in [0, 2_048, 2_049, 3_584, 3_585] {
            let advanced = json!({"enhancePrompt": true, "enhanceMaxTokens": tokens});
            assert_eq!(
                validate_prompt_enhancement_fields(model, advanced.as_object().unwrap()).is_ok(),
                tokens > 0 && tokens <= limit,
                "{model}: {tokens}"
            );
            if matches!(model, "flux3_klein" | "flux3_klein_base") {
                let payload = json!({
                    "model": model, "mode": "text_to_image", "prompt": "a fox",
                    "advanced": advanced
                });
                assert_eq!(
                    validate_prompt_enhancement_payload(payload.as_object().unwrap()).is_ok(),
                    tokens > 0 && tokens <= limit,
                    "canonical enqueue {model}: {tokens}"
                );
            }
        }
        for enabled in [false, true] {
            let advanced = json!({"enhancePrompt": enabled});
            assert_eq!(
                validate_prompt_enhancement_fields(model, advanced.as_object().unwrap()).unwrap(),
                enabled
            );
        }
        let disabled = json!({"enhancePrompt": false, "enhanceMaxTokens": limit});
        assert!(validate_prompt_enhancement_fields(model, disabled.as_object().unwrap()).is_err());
    }
}

#[test]
fn flux3_prompt_enhancement_validates_worker_shape_without_requiring_a_local_gpu_build() {
    for model in ["flux3_klein", "flux3_klein_base"] {
        let payload = |mode: &str, enabled: bool| {
            json!({
                "model": model, "mode": mode, "prompt": "as typed
            ",
                "advanced": { "enhancePrompt": enabled }
            })
            .as_object()
            .unwrap()
            .clone()
        };
        let bypass = payload("text_to_image", false);
        let original = bypass.clone();
        validate_prompt_enhancement_payload(&bypass).unwrap();
        assert_eq!(bypass, original);
        let enabled = payload("text_to_image", true);
        // Docker API has no Candle dependency; the actual worker independently enforces native
        // availability and optional-component installation. This is valid even on a backendless API.
        validate_prompt_enhancement_payload(&enabled).unwrap();
        for mode in [
            "edit_image",
            "character_image",
            "style_variations",
            "reference",
        ] {
            assert!(
                validate_prompt_enhancement_payload(&payload(mode, true)).is_err(),
                "{model}/{mode}"
            );
        }
        for carrier in [
            json!({"sourceAssetId":"source-1"}),
            json!({"referenceAssetId":"ref-1"}),
            json!({"referenceAssetIds":["ref-1"]}),
        ] {
            for mode in ["text_to_image", "edit_image", "character_image"] {
                let mut reference = payload(mode, true);
                reference.extend(carrier.as_object().unwrap().clone());
                validate_prompt_enhancement_payload(&reference).unwrap();
            }
        }
        let mut ten = payload("edit_image", true);
        ten.insert(
            "referenceAssetIds".to_owned(),
            json!(vec!["duplicate-slot"; 10]),
        );
        validate_prompt_enhancement_payload(&ten).unwrap();
        ten.insert(
            "referenceAssetIds".to_owned(),
            json!(vec!["duplicate-slot"; 11]),
        );
        assert!(validate_prompt_enhancement_payload(&ten).is_err());
        let mut strength = payload("edit_image", true);
        strength.insert("referenceAssetId".to_owned(), json!("ref-1"));
        strength.get_mut("advanced").unwrap()["referenceStrength"] = json!(1.0);
        assert!(validate_prompt_enhancement_payload(&strength)
            .unwrap_err()
            .detail
            .contains("unsupported"));
        let mut untrusted = enabled;
        untrusted.get_mut("advanced").unwrap()["promptEnhancement"] =
            json!({"effectivePrompt":"injected"});
        assert!(validate_prompt_enhancement_payload(&untrusted)
            .unwrap_err()
            .detail
            .contains("worker-owned"));
    }
}

#[tokio::test]
async fn image_prompt_enhancement_is_typed_bounded_and_route_scoped() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let body = |model: &str, advanced: Value| {
        json!({
            "projectId": "project-1",
            "mode": "text_to_image",
            "model": model,
            "prompt": "mist over hills",
            "count": 1,
            "advanced": advanced,
        })
    };

    let (status, initial) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        body(
            "flux2_dev",
            json!({
                "enhancePrompt": true,
                "enhanceTemperature": 0.2,
                "enhanceMaxTokens": 2048,
            }),
        ),
    )
    .await;
    #[cfg(any(
        target_os = "macos",
        all(not(target_os = "macos"), feature = "backend-candle")
    ))]
    assert_eq!(status, StatusCode::CREATED, "{initial}");
    #[cfg(not(any(
        target_os = "macos",
        all(not(target_os = "macos"), feature = "backend-candle")
    )))]
    {
        assert_eq!(status, StatusCode::BAD_REQUEST, "{initial}");
        assert!(initial["detail"]
            .as_str()
            .is_some_and(|value| value.contains("native MLX or Candle")));
    }

    for (advanced, detail) in [
        (
            json!({ "enhancePrompt": "yes" }),
            "advanced.enhancePrompt has an invalid value",
        ),
        (
            json!({ "enhancePrompt": true, "enhanceTemperature": 2.01 }),
            "must be between 0 and 2",
        ),
        (
            json!({ "enhancePrompt": true, "enhanceMaxTokens": 2049 }),
            "must be between 1 and 2048",
        ),
        (
            json!({ "enhancePrompt": false, "enhanceMaxTokens": 64 }),
            "requires advanced.enhancePrompt=true",
        ),
        (
            json!({
                "enhancePrompt": true,
                "promptEnhancement": { "outcome": "enhanced" },
            }),
            "worker-owned",
        ),
    ] {
        let (status, error) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            body("flux2_dev", advanced),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(
            error["detail"]
                .as_str()
                .is_some_and(|value| value.contains(detail)),
            "{error}"
        );
    }

    let (status, error) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        body("flux2_klein_9b", json!({ "enhancePrompt": true })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error["detail"]
        .as_str()
        .is_some_and(|value| value.contains("FLUX.2-Klein")));

    for strict_control in [
        json!({ "poses": [{ "id": "pose-1" }] }),
        json!({ "controlWeights": { "overlayId": "flux2-depth" } }),
        json!({ "controlImage": "asset-1" }),
        json!({ "controlMode": "depth" }),
    ] {
        let mut advanced = strict_control.as_object().unwrap().clone();
        advanced.insert("enhancePrompt".to_owned(), json!(true));
        let (status, error) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            body("flux2_dev", Value::Object(advanced)),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(error["detail"]
            .as_str()
            .is_some_and(|value| value.contains("strict control")));
    }

    #[cfg(any(
        target_os = "macos",
        all(not(target_os = "macos"), feature = "backend-candle")
    ))]
    {
        // Retry and duplicate validate the exact shallow-merged payload they will enqueue. A valid
        // dev job therefore cannot be replayed as Klein while retaining its enhancement request.
        let job_id = initial["id"].as_str().expect("created job id");
        for operation in ["retry", "duplicate"] {
            let (status, error) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{job_id}/{operation}"),
                json!({ "payloadChanges": { "model": "flux2_klein_9b" } }),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
            assert!(error["detail"]
                .as_str()
                .is_some_and(|value| value.contains("FLUX.2-Klein")));
        }
    }

    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        // Candle owns exactly the native base + bespoke edit routes. Character/style modes and
        // legacy reference aliases must never reach the generic base renderer and drop their input.
        for mode in ["character_image", "style_variations"] {
            let mut payload = body("flux2_dev", json!({ "enhancePrompt": true }));
            payload["mode"] = json!(mode);
            payload["referenceAssetId"] = json!("reference-1");
            let (status, error) = request(app.clone(), "POST", "/api/v1/image/jobs", payload).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "mode={mode}: {error}");
            assert!(error["detail"]
                .as_str()
                .is_some_and(|value| value.contains("Candle supports only")));
        }

        for carrier in [
            json!({ "sourceAssetId": "source-1" }),
            json!({ "referenceAssetId": "reference-1" }),
            json!({ "referenceAssetIds": ["reference-1"] }),
        ] {
            let mut payload = body("flux2_dev", json!({ "enhancePrompt": true }));
            payload
                .as_object_mut()
                .unwrap()
                .extend(carrier.as_object().unwrap().clone());
            let (status, error) = request(app.clone(), "POST", "/api/v1/image/jobs", payload).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(error["detail"]
                .as_str()
                .is_some_and(|value| value.contains("cannot include source or reference")));
        }

        let mut missing_edit_input = body("flux2_dev", json!({ "enhancePrompt": true }));
        missing_edit_input["mode"] = json!("edit_image");
        let (status, error) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            missing_edit_input,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(error["detail"]
            .as_str()
            .is_some_and(|value| value.contains("requires a source or reference")));

        let mut valid_edit = body("flux2_dev", json!({ "enhancePrompt": true }));
        valid_edit["mode"] = json!("edit_image");
        valid_edit["sourceAssetId"] = json!("source-1");
        let (status, edit) = request(app.clone(), "POST", "/api/v1/image/jobs", valid_edit).await;
        assert_eq!(status, StatusCode::CREATED, "{edit}");

        // Surfaced image modes Candle does not route reach the enhancement route gate; the legacy
        // `reference` / `image_to_image` aliases are refused even earlier, by the resolved-options
        // mode schema (SW-7035/SW-7038), so neither replay can drop its reference into a base render.
        let job_id = initial["id"].as_str().expect("created job id");
        for operation in ["retry", "duplicate"] {
            for (mode, refusal) in [
                ("character_image", "Candle supports only"),
                ("style_variations", "Candle supports only"),
                ("reference", "mode has an invalid value"),
                ("image_to_image", "mode has an invalid value"),
            ] {
                let (status, error) = request(
                    app.clone(),
                    "POST",
                    &format!("/api/v1/jobs/{job_id}/{operation}"),
                    json!({
                        "payloadChanges": {
                            "mode": mode,
                            "referenceAssetId": "reference-1"
                        }
                    }),
                )
                .await;
                assert_eq!(
                    status,
                    StatusCode::BAD_REQUEST,
                    "{operation} mode={mode}: {error}"
                );
                assert!(
                    error["detail"]
                        .as_str()
                        .is_some_and(|value| value.contains(refusal)),
                    "{operation} mode={mode}: {error}"
                );
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        // MLX legitimately owns all four surfaced modes, provided every edit-like mode carries the
        // reference that selects its native edit route.
        for (mode, carrier) in [
            ("edit_image", json!({ "sourceAssetId": "source-1" })),
            (
                "character_image",
                json!({ "referenceAssetId": "reference-1" }),
            ),
            (
                "style_variations",
                json!({ "referenceAssetIds": ["reference-1"] }),
            ),
        ] {
            let mut payload = body("flux2_dev", json!({ "enhancePrompt": true }));
            payload["mode"] = json!(mode);
            payload
                .as_object_mut()
                .unwrap()
                .extend(carrier.as_object().unwrap().clone());
            let (status, created) =
                request(app.clone(), "POST", "/api/v1/image/jobs", payload).await;
            assert_eq!(status, StatusCode::CREATED, "mode={mode}: {created}");
        }
    }

    #[cfg(not(any(
        target_os = "macos",
        all(not(target_os = "macos"), feature = "backend-candle")
    )))]
    {
        // A backendless API cannot enqueue enhancement directly or resurrect it through a replay.
        let (status, plain) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            body("flux2_dev", json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{plain}");
        let job_id = plain["id"].as_str().expect("plain job id");
        for operation in ["retry", "duplicate"] {
            let (status, error) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{job_id}/{operation}"),
                json!({ "payloadChanges": { "advanced": { "enhancePrompt": true } } }),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
            assert!(error["detail"]
                .as_str()
                .is_some_and(|value| value.contains("native MLX or Candle")));
        }
    }
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[tokio::test]
async fn post_preset_prompt_enhancement_uses_the_resolved_candle_route() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let manifest_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&manifest_dir).expect("manifest dir creates");
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "z_image_turbo",
              "name": "Z-Image",
              "family": "z-image",
              "type": "image",
              "adapter": "z_image_diffusers",
              "capabilities": ["text_to_image", "character_image", "style_variations"],
              "downloads": [], "paths": {}, "defaults": {}, "limits": {}, "ui": {}
            },
            {
              "id": "flux2_dev",
              "name": "FLUX.2 Dev",
              "family": "flux2",
              "type": "image",
              "adapter": "flux2_diffusers",
              "capabilities": ["text_to_image", "edit_image", "character_image", "style_variations"],
              "downloads": [], "paths": {}, "defaults": {}, "limits": {}, "ui": { "promptEnhance": true }
            }
          ]
        }
        "#,
    )
    .expect("builtin models write");
    std::fs::write(
        manifest_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models write");
    for name in ["builtin.loras.jsonc", "user.loras.jsonc"] {
        std::fs::write(
            manifest_dir.join(name),
            r#"{ "schemaVersion": 1, "loras": [] }"#,
        )
        .expect("lora manifest writes");
    }
    std::fs::write(
        manifest_dir.join("builtin.recipe-presets.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "presets": [{
            "id": "resolved_flux2_dev",
            "name": "Resolved FLUX.2 Dev",
            "workflow": "text_to_image",
            "model": "flux2_dev",
            "loras": []
          }]
        }
        "#,
    )
    .expect("builtin presets write");
    std::fs::write(
        manifest_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user presets write");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Prompt enhancement preset").await;
    let project_id = project["id"].as_str().expect("project id");
    let (status, error) = request(
        app,
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "z_image_turbo",
            "mode": "character_image",
            "prompt": "mist over hills",
            "referenceAssetId": "reference-1",
            "recipePresetId": "resolved_flux2_dev",
            "advanced": { "enhancePrompt": true }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error["detail"]
            .as_str()
            .is_some_and(|value| value.contains("Candle supports only")),
        "the post-preset FLUX.2-dev model must be checked against Candle's actual route: {error}"
    );
}

#[tokio::test]
async fn image_pose_settings_accept_whole_body_batches_and_preserve_coordinates() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    // Saved DWPose records include hands/face and full-precision coordinates; the bundled
    // body-only poses alone are too small to reproduce the reported 64 KiB rejection.
    let points =
        |count| vec![json!([0.1234567890123456, 0.9876543210987654, 0.9876543210987654]); count];
    let poses: Vec<Value> = (0..sceneworks_core::image_request::MAX_JOB_POSES)
        .map(|index| {
            json!({
                "id": format!("saved-pose-{index}"),
                "keypoints": points(18),
                "hands": [points(21), points(21)],
                "face": points(68),
            })
        })
        .collect();
    for count in [9, sceneworks_core::image_request::MAX_JOB_POSES] {
        let advanced = json!({ "poses": poses[..count], "faceRestore": false, "steps": 9 });
        assert!(serde_json::to_vec(&advanced).unwrap().len() > crate::MAX_ADVANCED_JSON_BYTES);
        let (status, job) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            json!({
                "projectId": "project-1",
                "mode": "character_image",
                "prompt": "a character in a pose",
                "count": 1,
                "advanced": advanced,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        assert_eq!(job["payload"]["advanced"]["poses"], advanced["poses"]);

        let (status, duplicate) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{}/duplicate", job["id"].as_str().unwrap()),
            json!({ "payloadChanges": {} }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{duplicate}");
        assert_eq!(duplicate["payload"]["advanced"]["poses"], advanced["poses"]);
    }
}

#[test]
fn image_pose_settings_keep_settings_and_pose_data_independently_bounded() {
    let refusal = |advanced: Value| {
        crate::validate_image_prompt_extras("", advanced.as_object().unwrap())
            .unwrap_err()
            .detail
    };
    assert_eq!(
        refusal(json!({ "poses": [], "blob": "a".repeat(64 * 1024) })),
        "advanced settings must serialize to at most 65536 bytes"
    );
    // A non-array does not get a pose-data allowance.
    assert_eq!(
        refusal(json!({ "poses": "a".repeat(64 * 1024) })),
        "advanced settings must serialize to at most 65536 bytes"
    );
    assert_eq!(
        refusal(json!({ "poses": [{ "keypoints": [], "id": "a".repeat(1024 * 1024) }] })),
        "pose data must serialize to at most 1048576 bytes; select fewer poses"
    );
    let over_count =
        vec![json!({ "keypoints": [] }); sceneworks_core::image_request::MAX_JOB_POSES + 1];
    assert_eq!(
        refusal(json!({ "poses": over_count })),
        "advanced.poses must contain at most 64 entries; each pose renders one image"
    );
    // Other generation types retain their existing total settings budget.
    let oversized = json!({ "poses": [{ "keypoints": [], "id": "a".repeat(64 * 1024) }] });
    assert!(crate::validate_prompt_extras("", oversized.as_object().unwrap()).is_err());
}

#[tokio::test]
async fn create_image_job_enforces_the_pose_output_ceiling() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let poses: Vec<Value> = (0..sceneworks_core::image_request::MAX_JOB_POSES)
        .map(|index| json!({ "id": format!("pose-{index}"), "keypoints": [] }))
        .collect();
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_image",
            "prompt": "mist over hills",
            "count": 1,
            "advanced": { "poses": poses },
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");

    let mut over = poses;
    over.push(json!({ "id": "one-too-many", "keypoints": [] }));
    let (status, error) = request(
        app,
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_image",
            "prompt": "mist over hills",
            "count": 1,
            "advanced": { "poses": over },
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(
        error["detail"],
        "advanced.poses must contain at most 64 entries; each pose renders one image"
    );
}

#[tokio::test]
async fn candle_required_builtin_krea_keeps_builtin_scope_and_queues() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let manifest_dir = temp_dir.path().join("config/manifests");
    single_model_manifest(&manifest_dir, "krea_2_turbo", "SceneWorks/krea-2-turbo-mlx");
    use_shipped_default_download(&manifest_dir, "krea_2_turbo");
    let mut settings = test_settings(&temp_dir);
    settings.candle_required = true;
    let app = pinned_jobs_fixture_app(settings).expect("app creates");

    let (status, created) = request(
        app,
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "model": "krea_2_turbo",
            "mode": "text_to_image",
            "prompt": "mist over hills",
            "count": 1,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    assert_eq!(
        created["payload"]["modelManifestEntry"]["catalogScope"],
        json!("builtin"),
        "the worker-facing merged manifest must preserve builtin scope"
    );
}

#[tokio::test]
async fn builtin_krea_raw_phases_create_and_claim_on_windows_with_the_local_adapter() {
    use sceneworks_core::model_artifacts::portable_binding::{
        portable_file_ledger_sha256, PortableArtifactFile, PortableSourceClaim,
        PortableSourceProvenance,
    };

    let temp = tempfile::tempdir().unwrap();
    let manifest_dir = temp.path().join("config/manifests");
    std::fs::create_dir_all(&manifest_dir).unwrap();
    write_empty_sibling_manifests(&manifest_dir);
    let raw = sceneworks_core::builtin_manifests::builtin_model_entry("krea_2_raw").unwrap();
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        json!({"schemaVersion": 1, "models": [raw]}).to_string(),
    )
    .unwrap();
    let file = temp.path().join("data/loras/raw-phases.safetensors");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    write_test_safetensors_with_keys(
        &file,
        &[
            "transformer_blocks.0.attn.to_q.lora_A.weight".into(),
            "transformer_blocks.0.attn.to_q.lora_B.weight".into(),
        ],
    );
    const ADAPTER: &str = "raw_phases_fixture";
    std::fs::write(
        manifest_dir.join("user.loras.jsonc"),
        json!({"schemaVersion": 1, "loras": [{
            "id": ADAPTER, "name": "Raw phase fixture", "family": "krea_2",
            "compatibility": {"families": ["krea_2"]},
            "source": {"provider": "local", "path": "loras/raw-phases.safetensors"}
        }]})
        .to_string(),
    )
    .unwrap();
    let mut settings = test_settings(&temp);
    settings.host_os = "windows".to_owned();
    settings.candle_required = true;
    let (app, state) = jobs_fixture_app_with_pinned_metadata(settings).unwrap();
    let (status, project) = create_project(app.clone(), "Raw phases proof fixture").await;
    assert_eq!(status, StatusCode::CREATED, "{project}");
    let project_id = project["id"].as_str().unwrap();
    let body = json!({
        "projectId": project_id, "model": "krea_2_raw", "mode": "text_to_image",
        "prompt": "mist over hills", "width": 512, "height": 512, "count": 1, "seed": 33602,
        "loras": [{"id": ADAPTER, "weight": 1.0}],
        "advanced": {"mlxQuantize": 4, "sampler": "euler", "phases": [
            {"steps": 3, "guidance": 0},
            {"steps": 4, "guidance": 1, "loras": [{"index": 0, "weight": 0.75}]},
            {"steps": 3, "guidance": 0}
        ]}
    });
    let route = TestPortableRoute::CandleWindows;
    let registration = portable_test_worker_registration(
        "krea-raw-windows",
        &["gpu", "candle", "image_generate"],
        route,
    );
    let (status, response) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        registration,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let (status, refused) = request(app.clone(), "POST", "/api/v1/image/jobs", body.clone()).await;
    assert_eq!(status, StatusCode::CONFLICT, "{refused}");
    assert!(
        refused["detail"]
            .as_str()
            .unwrap()
            .contains("complete local source closure"),
        "{refused}"
    );

    let files = vec![PortableArtifactFile {
        relative_path: file.file_name().unwrap().into(),
        size_bytes: std::fs::metadata(&file).unwrap().len(),
        sha256: format!(
            "sha256:{}",
            sceneworks_core::hashing::sha256_file(&file).unwrap()
        ),
    }];
    let ledger = portable_file_ledger_sha256(&files).unwrap();
    let source_id = sceneworks_core::portable_sources::registered_digest_claim_id(
        "lora", ADAPTER, None, &ledger,
    )
    .unwrap();
    let claim =
        PortableSourceClaim::new(source_id, PortableSourceProvenance::OperatorOverride, files)
            .unwrap();
    state
        .jobs_store
        .heartbeat_worker_with_portable_sources(
            sceneworks_core::jobs_store::WorkerHeartbeat {
                worker_id: "krea-raw-windows".into(),
                status: sceneworks_core::contracts::WorkerStatus::Idle,
                current_job_id: None,
                loaded_models: vec![],
                utilization: None,
                status_reason: None,
            },
            Some(&[claim]),
        )
        .unwrap();

    let (status, created) = request(app.clone(), "POST", "/api/v1/image/jobs", body.clone()).await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    let id = created["id"].as_str().unwrap();
    assert_eq!(
        created["payload"]["modelManifestEntry"]["catalogScope"],
        "builtin"
    );
    let binding = state
        .jobs_store
        .portable_model_binding(id)
        .unwrap()
        .unwrap();
    let windows = &binding["routes"]["candle:windows"];
    assert_eq!(
        windows["expectedProvider"]["providerId"], "krea_2_raw",
        "{windows}"
    );
    let (status, claimed) = request(
        app,
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("krea-raw-windows", route),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{claimed}");
    let claimed = &claimed["job"];
    assert_eq!(claimed["id"], id);
    assert_eq!(
        claimed["payload"]["advanced"]["phases"],
        body["advanced"]["phases"]
    );
    assert_eq!(claimed["payload"]["loras"][0]["id"], ADAPTER);
}

#[tokio::test]
async fn candle_required_rejects_unsupported_import_before_creating_a_job() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let manifest_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&manifest_dir).expect("manifest dir creates");
    write_empty_sibling_manifests(&manifest_dir);
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("builtin manifest writes");
    std::fs::write(
        manifest_dir.join("user.models.jsonc"),
        r#"{
          "schemaVersion": 1,
          "models": [{
            "id": "user_krea",
            "name": "User Krea",
            "type": "image",
            "family": "krea_2",
            "importSourceShape": "transformer_file",
            "paths": { "model": "/probe/user-krea.safetensors" }
          }]
        }"#,
    )
    .expect("user manifest writes");
    let mut settings = test_settings(&temp_dir);
    settings.candle_required = true;
    let jobs_db_path = settings.jobs_db_path.clone();
    let app = create_app(settings).expect("app creates");

    for advanced in [
        json!({ "controlImage": "control-1" }),
        json!({ "controlMode": "pose" }),
        json!({
            "phases": [{ "steps": 4 }],
            "controlImage": "control-1"
        }),
        json!({
            "poses": [{ "id": "pose-1", "keypoints": [] }],
            "controlMode": "canny"
        }),
    ] {
        let (status, error) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            json!({
                "projectId": "project-1",
                "model": "user_krea",
                "mode": "text_to_image",
                "prompt": "mist over hills",
                "count": 1,
                "advanced": advanced,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(error["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("candle_unsupported")));
    }

    let connection = rusqlite::Connection::open(jobs_db_path).expect("jobs db opens");
    let count: i64 = connection
        .query_row("select count(*) from jobs", [], |row| row.get(0))
        .expect("job count reads");
    assert_eq!(count, 0, "a preflight refusal must not create a queued job");
}

/// The pinned soft VAE donor the `wan_2_1_vae` decoder option depends on, mirroring the shipped
/// `qwen_image` co-requisite row. Written into a test manifest so a tempdir catalog can advertise a
/// genuinely SELECTABLE decoder option rather than only the "not installed" refusal.
const DECODER_DONOR_REPO: &str = "SceneWorks/krea-realtime-14b-mlx";
const DECODER_DONOR_REVISION: &str = "e68e9a3d98187fdf6936838ffcf6df5aa48d6626";
const DECODER_DONOR_FILE: &str = "q4/vae.safetensors";

/// A catalog holding the real `qwen_image` id — the id the checked-in engine decoder facts key on,
/// so `decoders.byBackend` is stamped onto the resolved entry — plus that row's pinned soft VAE
/// donor, with the donor's exact snapshot file seeded under `data_dir` so the descriptor-derived
/// MLX option resolves `available: true`.
///
/// Installing the donor is what makes the backend selection observable: with it absent, both lanes
/// refuse (candle for "no such option", MLX for "not installed") and the two are indistinguishable.
fn write_decoder_capable_catalog(temp_dir: &tempfile::TempDir) {
    let manifest_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&manifest_dir).expect("manifest dir creates");
    write_empty_sibling_manifests(&manifest_dir);
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        format!(
            r#"{{ "schemaVersion": 1, "models": [{{
                "id": "qwen_image", "name": "Qwen Image", "type": "image", "family": "test",
                "downloads": [
                  {{ "provider": "huggingface", "repo": "SceneWorks/qwen-image-mlx" }},
                  {{
                    "provider": "huggingface",
                    "repo": "{DECODER_DONOR_REPO}",
                    "revision": "{DECODER_DONOR_REVISION}",
                    "coRequisite": true,
                    "required": "soft",
                    "componentId": "vae",
                    "files": ["{DECODER_DONOR_FILE}"],
                    "estimatedSizeBytes": 507591212
                  }}
                ]
            }}] }}"#
        ),
    )
    .expect("builtin models writes");
    use_shipped_default_download(&manifest_dir, "qwen_image");

    let data_dir = temp_dir.path().join("data");
    std::fs::create_dir_all(&data_dir).expect("data dir creates");
    let repo_cache =
        huggingface_repo_cache_path(&data_dir, DECODER_DONOR_REPO).expect("donor cache path");
    let snapshot = repo_cache.join("snapshots").join(DECODER_DONOR_REVISION);
    let donor = snapshot.join(DECODER_DONOR_FILE);
    std::fs::create_dir_all(donor.parent().expect("donor parent")).expect("donor dir creates");
    std::fs::write(&donor, b"pinned donor").expect("donor writes");
}

fn decoder_image_job(decoder: Value) -> Value {
    json!({
        "projectId": "project-1",
        "model": "qwen_image",
        "mode": "text_to_image",
        "prompt": "mist over hills",
        "count": 1,
        "advanced": { "decoder": decoder },
    })
}

/// sc-18420: the alternate-decoder gate must consult the option list of the backend this API
/// instance actually routes to. It derived that with a bare `cfg!(target_os = "macos")`, so under
/// `SCENEWORKS_CANDLE_REQUIRED` on macOS — a real, supported mode — it validated `advanced.decoder`
/// against MLX's list while the job executed on Candle: an MLX-only decoder was admitted and then
/// failed on the worker, and a Candle-valid one would have been 400'd.
///
/// Both directions of the same catalog row and the same request: only `candle_required` differs.
#[tokio::test]
async fn candle_required_moves_the_decoder_gate_onto_the_candle_option_list() {
    let _env = isolate_hf_cache();

    // Candle lane: the shipped facts declare no candle decoder for this row, so the MLX-only
    // selection must be refused at enqueue rather than deferred to a worker that cannot run it.
    let candle_dir = tempfile::tempdir().expect("temp dir creates");
    write_decoder_capable_catalog(&candle_dir);
    let mut candle_settings = test_settings(&candle_dir);
    candle_settings.candle_required = true;
    let candle_app = pinned_jobs_fixture_app(candle_settings).expect("app creates");
    let (status, error) = request(
        candle_app,
        "POST",
        "/api/v1/image/jobs",
        decoder_image_job(json!("wan_2_1_vae")),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    let detail = error["detail"].as_str().unwrap_or_default();
    assert!(
        detail.contains("is not compatible with qwen_image"),
        "candle_required must reject an MLX-only decoder as incompatible, not merely uninstalled. \
         NOTE: this exact branch is coupled to the SHIPPED decoder facts declaring ZERO candle \
         options for qwen_image — if `capabilities.candle.json` ever gains a decoderOption for this \
         row, the correct refusal becomes 'is not installed' (or the selection becomes valid) and \
         this assertion must be re-stated against the new facts, NOT deleted. The backend-selection \
         claim itself lives in the platform-free unit test \
         `the_gate_consults_only_the_executing_backends_option_list`: {error}"
    );

    // Native lane: the same request against the same row, with candle_required off. On macOS the
    // MLX option is installed and selectable, so it is accepted — which is what proves the
    // refusal above came from the backend swap and not from the option being unusable.
    let native_dir = tempfile::tempdir().expect("temp dir creates");
    write_decoder_capable_catalog(&native_dir);
    let native_app = pinned_jobs_fixture_app(test_settings(&native_dir)).expect("app creates");
    let (status, body) = request(
        native_app,
        "POST",
        "/api/v1/image/jobs",
        decoder_image_job(json!("wan_2_1_vae")),
    )
    .await;
    if cfg!(target_os = "macos") {
        assert_eq!(status, StatusCode::CREATED, "{body}");
        assert_eq!(
            body["payload"]["advanced"]["decoder"], "wan_2_1_vae",
            "the accepted selection must reach the worker verbatim"
        );
    } else {
        // Candle everywhere else regardless of the setting — same refusal as above.
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(body["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("is not compatible with qwen_image")));
    }
}

/// sc-18420: retry/duplicate re-run the text-encoder gate but skipped the decoder gate entirely,
/// and `payloadChanges` is a SHALLOW merge — `advanced` arrives replaced wholesale. A retry could
/// therefore enqueue exactly the decoder shapes the create path 400s.
#[tokio::test]
async fn retry_and_duplicate_gate_a_merged_decoder_selection_the_create_path_refuses() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_decoder_capable_catalog(&temp_dir);
    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");

    // The original job selects no decoder, so it is admitted on either lane.
    let (status, original) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        decoder_image_job(Value::Null),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{original}");
    let job_id = original["id"].as_str().expect("job id").to_owned();

    let (_, before) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    let before = before.as_array().expect("jobs array").len();

    for (label, advanced) in [
        // Mutually exclusive with usePid — refused on every lane, before any list lookup.
        (
            "exactly one decoder",
            json!({ "decoder": "wan_2_1_vae", "usePid": true }),
        ),
        // Not an option on any backend for this row.
        (
            "is not compatible with qwen_image",
            json!({ "decoder": "no_such_decoder" }),
        ),
        // The typed shape guard the create path applies to the same field.
        (
            "advanced.decoder has an invalid value",
            json!({ "decoder": 7 }),
        ),
    ] {
        for operation in ["retry", "duplicate"] {
            let (status, error) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{job_id}/{operation}"),
                json!({ "payloadChanges": { "advanced": advanced } }),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
            assert!(
                error["detail"]
                    .as_str()
                    .is_some_and(|detail| detail.contains(label)),
                "{operation} must fail with the create path's own refusal ({label}): {error}"
            );
        }
    }

    // A refused retry/duplicate must not have enqueued anything, and the boundary must still admit
    // the selection the create path admits — the gate is not a blanket refusal of `advanced`.
    let (_, after) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(
        after.as_array().expect("jobs array").len(),
        before,
        "a refused retry/duplicate must not persist a job"
    );

    let (status, replayed) = request(
        app,
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({ "payloadChanges": { "advanced": { "decoder": "wan_2_1_vae" } } }),
    )
    .await;
    if cfg!(target_os = "macos") {
        assert_eq!(status, StatusCode::CREATED, "{replayed}");
        assert_eq!(replayed["payload"]["advanced"]["decoder"], "wan_2_1_vae");
    } else {
        assert_eq!(status, StatusCode::BAD_REQUEST, "{replayed}");
    }
}

/// sc-18420, video half: `create_video_job` runs the same decoder gate, and the merged
/// retry/duplicate boundary skipped it there too. No video provider advertises an alternate
/// decoder, so every selection must fail closed at enqueue rather than reach a worker that has no
/// such option.
#[tokio::test]
async fn retry_and_duplicate_gate_a_merged_video_decoder_selection() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, original) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_video",
            "prompt": "a drone shot",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{original}");
    let job_id = original["id"].as_str().expect("job id").to_owned();

    let (_, before) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    let before = before.as_array().expect("jobs array").len();

    for (label, advanced) in [
        (
            "is not compatible with",
            json!({ "decoder": "wan_2_1_vae" }),
        ),
        (
            "exactly one decoder",
            json!({ "decoder": "wan_2_1_vae", "usePid": true }),
        ),
    ] {
        for operation in ["retry", "duplicate"] {
            let (status, error) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{job_id}/{operation}"),
                json!({ "payloadChanges": { "advanced": advanced } }),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
            assert!(
                error["detail"]
                    .as_str()
                    .is_some_and(|detail| detail.contains(label)),
                "{operation} must reproduce the video create path's refusal ({label}): {error}"
            );
        }
    }

    let (_, after) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(
        after.as_array().expect("jobs array").len(),
        before,
        "a refused retry/duplicate must not persist a job"
    );

    // A replay that selects no decoder is untouched by the new gate.
    let (status, replayed) = request(
        app,
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({ "payloadChanges": { "prompt": "a slower drone shot" } }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{replayed}");
}

/// One image model and one video model, each declaring its own LoRA family, plus the four adapters
/// the retry/duplicate LoRA-gate tests need: a wrong-family one, a right-family-but-absent-on-disk
/// one, and a compatible installed one per lane. Mirrors the fixture
/// `generation_job_routes_reject_incompatible_loras` uses on the create path, so both boundaries are
/// asserted against the SAME catalog and therefore the same refusal strings.
fn write_lora_gate_catalog(temp_dir: &tempfile::TempDir) {
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"{
          "schemaVersion": 1,
          "models": [
            {
              "id": "z_image_turbo",
              "name": "Gate Image",
              "family": "z-image",
              "type": "image",
              "adapter": "z_image_diffusers",
              "capabilities": ["text_to_image", "edit_image", "character_image"],
              "downloads": [], "paths": {}, "defaults": {}, "limits": {},
              "loraCompatibility": { "families": ["z-image"] },
              "ui": {}
            },
            {
              // A REAL routed id (sc-19570's claimability gate is id-keyed against the routing
              // catalog, so a synthetic id would 400 at create before the LoRA gate under test
              // ever runs). Only the id is real; every other field is this fixture's own.
              "id": "ltx_2_3",
              "name": "Gate Video",
              "family": "ltx-video",
              "type": "video",
              "adapter": "ltx_video",
              "capabilities": ["text_to_video", "image_to_video", "first_last_frame", "extend_clip", "video_bridge", "replace_person"],
              "downloads": [], "paths": {}, "defaults": {}, "limits": {},
              "loraCompatibility": { "families": ["ltx-video"] },
              "ui": {}
            }
          ]
        }"#,
    )
    .expect("builtin models writes");
    use_shipped_default_download(&config_dir, "z_image_turbo");
    use_shipped_default_download(&config_dir, "ltx_2_3");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("builtin loras writes");
    std::fs::write(
        config_dir.join("user.loras.jsonc"),
        r#"{
          "schemaVersion": 1,
          "loras": [
            {
              "id": "qwen_style", "name": "Qwen Style", "family": "qwen-image",
              "triggerWords": [], "compatibility": { "families": ["qwen-image"] },
              "source": { "provider": "local", "path": "loras/qwen.safetensors" }
            },
            {
              "id": "deleted_style", "name": "Deleted Style", "family": "z-image",
              "triggerWords": [], "compatibility": { "families": ["z-image"] },
              "source": { "provider": "local", "path": "loras/deleted.safetensors" }
            },
            {
              "id": "good_style", "name": "Good Style", "family": "z-image",
              "triggerWords": [], "compatibility": { "families": ["z-image"] },
              "source": { "provider": "local", "path": "loras/good.safetensors" }
            },
            {
              "id": "motion_style", "name": "Motion Style", "family": "ltx-video",
              "triggerWords": [], "compatibility": { "families": ["ltx-video"] },
              "source": { "provider": "local", "path": "loras/motion.safetensors" }
            }
          ]
        }"#,
    )
    .expect("user loras writes");
    for file in ["builtin.recipe-presets.jsonc", "user.recipe-presets.jsonc"] {
        std::fs::write(
            config_dir.join(file),
            r#"{ "schemaVersion": 1, "presets": [] }"#,
        )
        .expect("preset manifest writes");
    }
    let lora_dir = temp_dir.path().join("data/loras");
    std::fs::create_dir_all(&lora_dir).expect("lora dir creates");
    // `deleted.safetensors` is deliberately NOT written: a catalog-backed adapter whose file is gone
    // resolves to a non-installed state, which is the create path's "is not installed" refusal.
    for name in ["qwen.safetensors", "good.safetensors", "motion.safetensors"] {
        write_test_safetensors(&lora_dir.join(name));
    }
}

#[tokio::test]
async fn prompt_lora_directives_work_for_image_video_batches_and_replays() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().unwrap();
    write_lora_gate_catalog(&temp_dir);
    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).unwrap();
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Prompt LoRAs").await;
    let project_id = project["id"].as_str().unwrap();
    for (route, model, mode, name, id) in [
        (
            "image",
            "z_image_turbo",
            "text_to_image",
            "Good Style",
            "good_style",
        ),
        (
            "video",
            "ltx_2_3",
            "text_to_video",
            "Motion Style",
            "motion_style",
        ),
    ] {
        advertise_fixture_lora_sources(
            &app,
            &[
                (
                    "good_style",
                    &temp_dir.path().join("data/loras/good.safetensors"),
                ),
                (
                    "motion_style",
                    &temp_dir.path().join("data/loras/motion.safetensors"),
                ),
            ],
            if route == "image" {
                "image_generate"
            } else {
                "video_generate"
            },
        )
        .await;
        // Studio prompt batches fan out to this same endpoint, with directives expanded per item.
        for strength in [2.0, -0.5, 0.0] {
            let (status, job) = request(
                app.clone(), "POST", &format!("/api/v1/{route}/jobs"),
                json!({
                    "projectId":project_id, "model":model, "mode":mode, "count":1,
                    "prompt":format!("scene<lora:{name}:{strength}><lora:{id}:3><lora:missing:1><lora:Qwen Style:1><lora:Deleted Style:1>"),
                }),
            ).await;
            assert_eq!(status, StatusCode::CREATED, "{job}");
            assert_eq!(job["payload"]["prompt"], "scene");
            assert_eq!(job["payload"]["loras"].as_array().unwrap().len(), 1);
            assert_eq!(job["payload"]["loras"][0]["id"], id);
            assert_eq!(job["payload"]["loras"][0]["weight"], strength);
            assert!(job.get("warnings").is_none());
            assert!(job["payload"].get("warnings").is_none());
        }

        let (status, selected) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/{route}/jobs"),
            json!({
                "projectId":project_id, "model":model, "mode":mode, "count":1,
                "prompt":format!("scene<lora:{name}:2>"),
                "loras":[{"id":id,"weight":0.25}],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{selected}");
        assert_eq!(selected["payload"]["loras"].as_array().unwrap().len(), 1);
        assert_eq!(selected["payload"]["loras"][0]["weight"], 0.25);
        for operation in ["retry", "duplicate"] {
            let (status, replay) = request(
                app.clone(),
                "POST",
                &format!(
                    "/api/v1/jobs/{}/{operation}",
                    selected["id"].as_str().unwrap()
                ),
                json!({"payloadChanges":{
                    "prompt":format!("replay<lora:{name}:2><lora:missing:1>"),
                }}),
            )
            .await;
            assert_eq!(status, StatusCode::CREATED, "{replay}");
            assert_eq!(replay["payload"]["prompt"], "replay");
            assert_eq!(replay["payload"]["loras"].as_array().unwrap().len(), 1);
            assert_eq!(replay["payload"]["loras"][0]["weight"], 0.25);
        }
    }
}

async fn advertise_fixture_lora_source(
    app: &axum::Router,
    lora_id: &str,
    path: &std::path::Path,
    capability: &str,
) {
    advertise_fixture_lora_sources(app, &[(lora_id, path)], capability).await;
}

async fn advertise_fixture_lora_sources(
    app: &axum::Router,
    sources: &[(&str, &std::path::Path)],
    capability: &str,
) {
    use sceneworks_core::model_artifacts::portable_binding::{
        portable_file_ledger_sha256, PortableArtifactFile, PortableSourceClaim,
        PortableSourceProvenance,
    };
    let claims = sources
        .iter()
        .map(|(lora_id, path)| {
            let files = vec![PortableArtifactFile {
                relative_path: path.file_name().expect("LoRA file name").into(),
                size_bytes: std::fs::metadata(path).expect("LoRA file metadata").len(),
                sha256: format!(
                    "sha256:{}",
                    sceneworks_core::hashing::sha256_file(path).expect("LoRA file hash")
                ),
            }];
            let ledger = portable_file_ledger_sha256(&files).expect("LoRA file ledger");
            let source_id = sceneworks_core::portable_sources::registered_digest_claim_id(
                "lora", lora_id, None, &ledger,
            )
            .expect("registered LoRA source id");
            PortableSourceClaim::new(source_id, PortableSourceProvenance::OperatorOverride, files)
                .expect("LoRA source claim")
        })
        .collect::<Vec<_>>();
    let mut registration = portable_test_worker_registration(
        "test-lora-source-worker",
        &["gpu", "mlx", capability],
        TestPortableRoute::MlxMacos,
    );
    registration["portableSourceClaims"] = serde_json::to_value(claims).unwrap();
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        registration,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

/// sc-18420: `validate_job_lora_compatibility_with` runs at BOTH create boundaries
/// (`create_image_job`, `create_video_job`) and at neither retry/duplicate one. `loras` is a
/// TOP-LEVEL key, so the shallow `payload_changes` merge replaces the whole array — a retry could
/// swap a validated adapter set for a wrong-family, uninstalled, or entirely unknown one and enqueue
/// it, deferring the failure to a worker that cannot load the file.
///
/// Every refusal string here is the create path's own, asserted verbatim against the same catalog.
#[tokio::test]
async fn retry_and_duplicate_gate_a_merged_lora_set_the_create_path_refuses() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_lora_gate_catalog(&temp_dir);
    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    // The LoRA catalog is project-scoped, so the gate needs a real project to resolve against.
    let (_, project) = crate::tests::support::create_project(app.clone(), &"LoRA Gate").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    advertise_fixture_lora_source(
        &app,
        "good_style",
        &temp_dir.path().join("data/loras/good.safetensors"),
        "image_generate",
    )
    .await;

    // Baseline: created with a COMPATIBLE adapter, so the refusals below are about the merged set
    // and not about the route rejecting adapters at all.
    let (status, original) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_image",
            "prompt": "mist over hills",
            "model": "z_image_turbo",
            "count": 1,
            "loras": [{ "id": "good_style" }],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{original}");
    let job_id = original["id"].as_str().expect("job id").to_owned();

    let (_, before) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    let before = before.as_array().expect("jobs array").len();

    for (expected, loras) in [
        (
            "LoRA qwen_style is not compatible with model z_image_turbo: the LoRA is a qwen-image adapter, and z_image_turbo loads z-image adapters",
            json!([{ "id": "qwen_style" }]),
        ),
        (
            "LoRA is not installed: deleted_style",
            json!([{ "id": "deleted_style" }]),
        ),
        (
            "LoRA not found: no_such_lora",
            json!([{ "id": "no_such_lora" }]),
        ),
        // A mixed set must be refused for its bad member, not silently pruned to the good one.
        (
            "LoRA qwen_style is not compatible with model z_image_turbo: the LoRA is a qwen-image adapter, and z_image_turbo loads z-image adapters",
            json!([{ "id": "good_style" }, { "id": "qwen_style" }]),
        ),
    ] {
        // The create path's own verdict on the identical set, so the two boundaries are compared
        // rather than the retry refusal being asserted in isolation.
        let (create_status, create_error) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            json!({
                "projectId": project_id,
                "mode": "text_to_image",
                "prompt": "mist over hills",
                "model": "z_image_turbo",
                "count": 1,
                "loras": loras,
            }),
        )
        .await;
        assert_eq!(create_status, StatusCode::BAD_REQUEST, "{create_error}");
        assert_eq!(create_error["detail"], expected);

        for operation in ["retry", "duplicate"] {
            let (status, error) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{job_id}/{operation}"),
                json!({ "payloadChanges": { "loras": loras } }),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
            assert_eq!(
                error["detail"], expected,
                "{operation} must reproduce the create path's LoRA refusal verbatim"
            );
        }
    }

    let (_, after) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(
        after.as_array().expect("jobs array").len(),
        before,
        "a refused retry/duplicate must not persist a job"
    );

    // The gate must still admit — and NORMALIZE — a set the create path accepts, so the canonical
    // object this boundary returns carries the hydrated catalog spec rather than the bare id.
    let (status, replayed) = request(
        app,
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({ "payloadChanges": { "loras": [{ "id": "good_style" }] } }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{replayed}");
    assert_eq!(replayed["payload"]["loras"][0]["id"], "good_style");
    assert!(
        replayed["payload"]["loras"][0].get("name").is_some(),
        "the admitted set must be the normalized catalog spec, not the caller's bare id: {replayed}"
    );
}

/// sc-18420: the retry/duplicate LoRA gate must honour the ORIGINAL job's inline-LoRA provenance.
///
/// `characters.rs`'s test-job route creates `image_generate` jobs with `allow_inline_loras = true`,
/// and a character's adapters are inline links (`character_lora_<hex>`, `category: "character"`,
/// path-bearing) that `character_store::attach_lora` registers in NO catalog. Mirroring the gate
/// with a hard-coded `false` refused that persisted set with "LoRA not found" — breaking even a
/// retry with EMPTY `payloadChanges`.
///
/// Both directions, because the obvious fix opens a hole: `characterId` and `mode` are
/// caller-settable (`ImageJobRequest` exposes both), so permission must come from the persisted
/// LINK SHAPE, which only the character route can have put there. An ordinary image job wearing
/// those markers must NOT be able to smuggle an inline path-bearing adapter through
/// `payloadChanges`.
#[tokio::test]
async fn retry_honours_character_inline_lora_provenance_without_letting_others_borrow_it() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_lora_gate_catalog(&temp_dir);
    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Character Retry").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let (_, character) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/characters"),
        json!({ "name": "Mira", "type": "person" }),
    )
    .await;
    let character_id = character["id"].as_str().expect("character id").to_owned();
    let source = temp_dir.path().join("data/loras/character.safetensors");
    write_test_safetensors(&source);
    let (status, attached) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/characters/{character_id}/loras"),
        json!({
            "name": "Character Style",
            "sourcePath": source.display().to_string(),
            // Compatible with `z_image_turbo` so the test-job itself is admitted; the family gate is
            // pinned elsewhere and is not what this test is about.
            "compatibility": { "families": ["z-image"] }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{attached}");
    let linked_lora_id = attached["loras"][0]["id"]
        .as_str()
        .expect("attached character LoRA id");
    let good_style_path = temp_dir.path().join("data/loras/good.safetensors");
    advertise_fixture_lora_sources(
        &app,
        &[
            (linked_lora_id, source.as_path()),
            ("good_style", good_style_path.as_path()),
        ],
        "image_generate",
    )
    .await;

    let (status, character_job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/characters/{character_id}/test-jobs"),
        json!({ "prompt": "portrait", "model": "z_image_turbo" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{character_job}");
    let character_job_id = character_job["id"].as_str().expect("job id").to_owned();
    let inline_lora = character_job["payload"]["loras"][0].clone();
    assert_eq!(
        inline_lora["category"], "character",
        "the fixture must really be an inline character link, or this test proves nothing: \
         {character_job}"
    );
    let inline_lora_id = inline_lora["id"].as_str().expect("link id").to_owned();
    assert!(
        inline_lora_id.starts_with("character_lora_"),
        "got: {inline_lora_id}"
    );

    // DIRECTION 1: the character job's own inline set survives retry AND duplicate, including the
    // no-op replay that the hard-coded `false` broke.
    for operation in ["retry", "duplicate"] {
        let (status, replayed) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{character_job_id}/{operation}"),
            json!({ "payloadChanges": {} }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::CREATED,
            "{operation} of a character test job must not refuse its own inline links: {replayed}"
        );
        assert_eq!(
            replayed["payload"]["loras"][0]["id"], inline_lora_id,
            "{operation} must preserve the character link"
        );
    }
    // And a real change alongside them still works.
    let (status, replayed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{character_job_id}/retry"),
        json!({ "payloadChanges": { "prompt": "portrait, side light" } }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{replayed}");
    assert_eq!(replayed["payload"]["prompt"], "portrait, side light");

    // The permit is PER-ADAPTER, not a blanket flag on the merged array: a genuine character job may
    // replay its own links, but may not use that standing to introduce a foreign inline adapter.
    let foreign = temp_dir.path().join("data/loras/foreign.safetensors");
    write_test_safetensors(&foreign);
    for (label, loras) in [
        // Swap the persisted set for an entirely foreign inline adapter.
        (
            "LoRA not found: character_lora_foreign",
            json!([{
                "id": "character_lora_foreign",
                "name": "Foreign",
                "category": "character",
                "sourcePath": foreign.display().to_string(),
                "compatibility": { "families": ["z-image"] }
            }]),
        ),
        // Keep the persisted link AND smuggle a foreign one alongside it: the permit must not
        // launder its companion.
        (
            "LoRA not found: character_lora_foreign",
            json!([
                inline_lora.clone(),
                {
                    "id": "character_lora_foreign",
                    "name": "Foreign",
                    "category": "character",
                    "sourcePath": foreign.display().to_string(),
                    "compatibility": { "families": ["z-image"] }
                }
            ]),
        ),
        // Replay the persisted link's OWN id with a REDIRECTED path — the case an id-only match
        // would wave through, carrying an arbitrary file into the enqueued payload.
        (
            &format!("LoRA not found: {inline_lora_id}"),
            json!([{
                "id": inline_lora_id,
                "name": "Character Style",
                "category": "character",
                "sourcePath": foreign.display().to_string(),
                "compatibility": { "families": ["z-image"] }
            }]),
        ),
    ] {
        for operation in ["retry", "duplicate"] {
            let (status, error) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{character_job_id}/{operation}"),
                json!({ "payloadChanges": { "loras": loras } }),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{operation} must not extend the character permit beyond the PERSISTED links: \
                 {error}"
            );
            assert_eq!(error["detail"], label);
        }
    }

    // The public link omits private paths. A caller who knows its id cannot redirect the loader
    // through an alternate path spelling or file selector before portable confinement runs.
    for (field, value) in [
        ("installedPath", json!(foreign.display().to_string())),
        ("path", json!(foreign.display().to_string())),
        (
            "source",
            json!({ "provider": "local", "path": foreign.display().to_string() }),
        ),
        ("files", json!(["foreign.safetensors"])),
    ] {
        let mut redirected = inline_lora.clone();
        redirected[field] = value;
        for operation in ["retry", "duplicate"] {
            let (status, error) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{character_job_id}/{operation}"),
                json!({ "payloadChanges": { "loras": [redirected.clone()] } }),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{field} {operation}: {error}"
            );
            assert_eq!(
                error["detail"],
                format!("LoRA not found: {inline_lora_id}"),
                "{field} {operation} must not inspect a caller-selected source"
            );
        }
    }

    // A CATALOG adapter added alongside the persisted inline set is admitted — the narrowing must
    // not turn a character job into one that can never gain an adapter — and both survive, in order.
    let (status, widened) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{character_job_id}/duplicate"),
        json!({
            "payloadChanges": {
                "loras": [inline_lora.clone(), { "id": "good_style" }]
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{widened}");
    assert_eq!(widened["payload"]["loras"][0]["id"], inline_lora_id);
    assert_eq!(widened["payload"]["loras"][1]["id"], "good_style");
    assert!(
        widened["payload"]["loras"][1].get("name").is_some(),
        "the added catalog adapter must be hydrated from the catalog, not passed through inline: \
         {widened}"
    );

    // DIRECTION 2: an ORDINARY image job that wears both caller-settable markers must not borrow
    // that permission. Create is happy to make it — the LoRA gate no-ops on an empty set — which is
    // exactly why provenance cannot be read from the markers.
    let smuggler = temp_dir.path().join("data/loras/smuggled.safetensors");
    write_test_safetensors(&smuggler);
    let (status, ordinary) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "character_image",
            "characterId": "character_not_really_mine",
            "prompt": "mist over hills",
            "model": "z_image_turbo",
            "count": 1,
            "referenceAssetIds": [],
            "loras": [],
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "the marker-wearing decoy must be creatable for the smuggle attempt to be meaningful: \
         {ordinary}"
    );
    let ordinary_id = ordinary["id"].as_str().expect("job id").to_owned();

    let (_, before) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    let before = before.as_array().expect("jobs array").len();

    for operation in ["retry", "duplicate"] {
        let (status, error) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{ordinary_id}/{operation}"),
            json!({
                "payloadChanges": {
                    "loras": [{
                        "id": "character_lora_forged",
                        "name": "Forged",
                        "category": "character",
                        "sourcePath": smuggler.display().to_string(),
                        "compatibility": { "families": ["z-image"] }
                    }]
                }
            }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{operation} must not accept an inline adapter for a job whose PERSISTED set had none: \
             {error}"
        );
        assert_eq!(error["detail"], "LoRA not found: character_lora_forged");
    }

    let (_, after) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(
        after.as_array().expect("jobs array").len(),
        before,
        "a refused smuggle must not persist a job"
    );

    // The decoy still validates a CATALOG adapter normally, so the refusal above is about inline
    // permission and not about the job being unable to take adapters at all.
    let (status, replayed) = request(
        app,
        "POST",
        &format!("/api/v1/jobs/{ordinary_id}/duplicate"),
        json!({ "payloadChanges": { "loras": [{ "id": "good_style" }] } }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{replayed}");
    assert_eq!(replayed["payload"]["loras"][0]["id"], "good_style");
}

/// The video half of the same LoRA bypass — `create_video_job` runs the identical gate.
#[tokio::test]
async fn retry_and_duplicate_gate_a_merged_video_lora_set_the_create_path_refuses() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_lora_gate_catalog(&temp_dir);
    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    // The LoRA catalog is project-scoped, so the gate needs a real project to resolve against.
    let (_, project) = crate::tests::support::create_project(app.clone(), &"LoRA Gate").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    advertise_fixture_lora_source(
        &app,
        "motion_style",
        &temp_dir.path().join("data/loras/motion.safetensors"),
        "video_generate",
    )
    .await;

    let (status, original) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a drone shot",
            "model": "ltx_2_3",
            "loras": [{ "id": "motion_style" }],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{original}");
    let job_id = original["id"].as_str().expect("job id").to_owned();

    let (_, before) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    let before = before.as_array().expect("jobs array").len();

    for (expected, loras) in [
        (
            "LoRA qwen_style is not compatible with model ltx_2_3: the LoRA is a qwen-image adapter, and ltx_2_3 loads ltx-video adapters",
            json!([{ "id": "qwen_style" }]),
        ),
        // A z-image adapter is installed and well-formed, just wrong for THIS lane's model.
        (
            "LoRA good_style is not compatible with model ltx_2_3: the LoRA is a z-image adapter, and ltx_2_3 loads ltx-video adapters",
            json!([{ "id": "good_style" }]),
        ),
        (
            "LoRA not found: no_such_lora",
            json!([{ "id": "no_such_lora" }]),
        ),
    ] {
        let (create_status, create_error) = request(
            app.clone(),
            "POST",
            "/api/v1/video/jobs",
            json!({
                "projectId": project_id,
                "mode": "text_to_video",
                "prompt": "a drone shot",
                "model": "ltx_2_3",
                "loras": loras,
            }),
        )
        .await;
        assert_eq!(create_status, StatusCode::BAD_REQUEST, "{create_error}");
        assert_eq!(create_error["detail"], expected);

        for operation in ["retry", "duplicate"] {
            let (status, error) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{job_id}/{operation}"),
                json!({ "payloadChanges": { "loras": loras } }),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
            assert_eq!(
                error["detail"], expected,
                "{operation} must reproduce the video create path's LoRA refusal verbatim"
            );
        }
    }

    let (_, after) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(
        after.as_array().expect("jobs array").len(),
        before,
        "a refused retry/duplicate must not persist a job"
    );

    let (status, replayed) = request(
        app,
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({ "payloadChanges": { "loras": [{ "id": "motion_style" }] } }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{replayed}");
    assert_eq!(replayed["payload"]["loras"][0]["id"], "motion_style");
}

/// sc-18420: the same retry/duplicate bypass for the imported-submission gate. The create path
/// refuses an imported request shape the resolved provider registration cannot execute; the merged
/// boundary never ran that check, so a retry could swap `advanced` for one carrying a shape the
/// backend has no route for.
/// The registered `model` claim a worker publishes for an imported fixture source.
fn imported_fixture_claim(
    model_id: &str,
    source: &std::path::Path,
) -> sceneworks_core::model_artifacts::portable_binding::PortableSourceClaim {
    use sceneworks_core::model_artifacts::portable_binding::{
        portable_file_ledger_sha256, PortableArtifactFile, PortableSourceClaim,
        PortableSourceProvenance,
    };

    let file = if source.is_dir() {
        source.join("model.safetensors")
    } else {
        source.to_path_buf()
    };
    let bytes = std::fs::read(&file).expect("fixture source reads");
    let relative_path = if source.is_dir() {
        file.strip_prefix(source)
            .expect("source member")
            .to_path_buf()
    } else {
        file.file_name().expect("source filename").into()
    };
    let files = vec![PortableArtifactFile {
        relative_path,
        size_bytes: bytes.len() as u64,
        sha256: format!("sha256:{}", sceneworks_core::hashing::sha256_bytes(&bytes)),
    }];
    let source_id = sceneworks_core::portable_sources::registered_digest_claim_id(
        "model",
        model_id,
        None,
        &portable_file_ledger_sha256(&files).expect("ledger hash"),
    )
    .expect("source ID");
    PortableSourceClaim::new(source_id, PortableSourceProvenance::OperatorOverride, files)
        .expect("worker claim")
}

fn register_imported_fixture_worker(
    state: &crate::AppState,
    model_id: &str,
    source: &std::path::Path,
    backend: &str,
    platform: &str,
) {
    use sceneworks_core::contracts::WorkerCapability;
    use sceneworks_core::jobs_store::RegisterWorker;

    let claim = imported_fixture_claim(model_id, source);
    let mut capabilities = vec![WorkerCapability::Gpu, WorkerCapability::ImageGenerate];
    if backend == "candle" {
        capabilities.push(WorkerCapability::Unknown("candle".into()));
    }
    state
        .jobs_store
        .register_worker_with_portable_sources(
            RegisterWorker {
                worker_id: format!("fixture-{model_id}-{backend}"),
                gpu_id: if backend == "mlx" { "mlx" } else { "cuda:0" }.into(),
                gpu_name: None,
                capabilities,
                loaded_models: vec![],
                utilization: None,
            },
            Some(platform),
            Some(&[claim]),
        )
        .expect("fixture worker registers exact source");
}

#[tokio::test]
async fn retry_and_duplicate_gate_a_merged_imported_shape_the_create_path_refuses() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let model_path = temp_dir.path().join("data/imported/user-krea.safetensors");
    std::fs::create_dir_all(model_path.parent().expect("model parent"))
        .expect("model directory creates");
    std::fs::write(&model_path, b"fixture weights").expect("model source writes");
    let manifest_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&manifest_dir).expect("manifest dir creates");
    write_empty_sibling_manifests(&manifest_dir);
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("builtin manifest writes");
    std::fs::write(
        manifest_dir.join("user.models.jsonc"),
        json!({"schemaVersion": 1, "models": [{
            "id": "user_krea", "name": "User Krea", "type": "image", "family": "krea_2",
            "importSourceShape": "transformer_file", "paths": {"model": model_path}
        }]})
        .to_string(),
    )
    .expect("user manifest writes");
    let mut settings = test_settings(&temp_dir);
    // Candle serves imported pose jobs, while canny and incomplete control intent remain unsupported.
    settings.candle_required = true;
    let (app, state) = pinned_jobs_fixture_app_with_state(settings).expect("app creates");
    register_imported_fixture_worker(&state, "user_krea", &model_path, "candle", "linux");

    let (status, original) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "model": "user_krea",
            "mode": "text_to_image",
            "prompt": "mist over hills",
            "count": 1,
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "the plain imported generate shape has a candle route: {original}"
    );
    let job_id = original["id"].as_str().expect("job id").to_owned();

    let (_, before) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    let before = before.as_array().expect("jobs array").len();

    for advanced in [
        json!({ "poses": [{ "id": "pose-1", "keypoints": [] }], "controlMode": "canny" }),
        json!({ "controlImage": "control-1" }),
        json!({ "controlMode": "pose" }),
    ] {
        for operation in ["retry", "duplicate"] {
            let (status, error) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{job_id}/{operation}"),
                json!({ "payloadChanges": { "advanced": advanced } }),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
            assert!(
                error["detail"]
                    .as_str()
                    .is_some_and(|detail| detail.contains("candle_unsupported")),
                "{operation} must reproduce the create path's imported refusal: {error}"
            );
        }
    }

    let (_, after) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(
        after.as_array().expect("jobs array").len(),
        before,
        "a refused retry/duplicate must not persist a job"
    );

    // A supported pose replay must pass the same admission as a newly created pose job.
    let (status, replayed) = request(
        app,
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({ "payloadChanges": { "prompt": "fog over hills", "advanced": {
            "poses": [{ "id": "pose-1", "keypoints": [] }], "controlMode": "pose"
        } } }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{replayed}");
}

/// An imported Krea checkpoint inherits the builtin Turbo provider's soft, macOS-only MLX VAE
/// co-requisite (`inherit_provider_decoder_downloads`) so its decoder picker resolves the pinned
/// source. That optional row must not decide where the MODEL runs: its own weights are local, so the
/// inherited row was the entry's only download and vetoed every Candle route. On a Windows host the
/// request then failed with the MLX route's "no eligible worker advertises the complete local
/// source closure for mlx:macos". Seeding the shipped `krea_2_turbo` provider is what makes the
/// donor row appear; with an empty builtin catalog this test passed even while the defect shipped.
#[tokio::test]
async fn imported_krea_keeps_candle_routes_despite_inherited_mlx_only_decoder() {
    for platform in ["linux", "windows"] {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let model_path = temp_dir.path().join("data/imported/user-krea.safetensors");
        std::fs::create_dir_all(model_path.parent().expect("model parent"))
            .expect("model directory creates");
        std::fs::write(&model_path, b"fixture weights").expect("model source writes");
        let manifest_dir = temp_dir.path().join("config/manifests");
        std::fs::create_dir_all(&manifest_dir).expect("manifest dir creates");
        write_empty_sibling_manifests(&manifest_dir);
        let provider = sceneworks_core::builtin_manifests::builtin_model_entries()
            .iter()
            .find(|entry| entry["id"] == "krea_2_turbo")
            .cloned()
            .expect("krea_2_turbo is registered");
        assert!(
            provider["downloads"]
                .as_array()
                .expect("provider downloads")
                .iter()
                .any(|row| row["coRequisite"] == true
                    && row["required"] == "soft"
                    && row["platforms"] == json!(["macos"])),
            "SANITY: the shipped provider still declares the macOS-only soft decoder donor"
        );
        std::fs::write(
            manifest_dir.join("builtin.models.jsonc"),
            json!({ "schemaVersion": 1, "models": [provider] }).to_string(),
        )
        .expect("builtin manifest writes");
        std::fs::write(
            manifest_dir.join("user.models.jsonc"),
            json!({"schemaVersion": 1, "models": [{
                "id": "user_krea", "name": "User Krea", "type": "image", "family": "krea_2",
                "importSourceShape": "transformer_file", "downloads": [],
                "paths": {"model": model_path}
            }]})
            .to_string(),
        )
        .expect("user manifest writes");
        let mut settings = test_settings(&temp_dir);
        settings.candle_required = true;
        let (app, state) = pinned_jobs_fixture_app_with_state(settings).expect("app creates");
        register_imported_fixture_worker(&state, "user_krea", &model_path, "candle", platform);

        let (status, job) = request(
            app,
            "POST",
            "/api/v1/image/jobs",
            json!({
                "projectId": "project-1",
                "model": "user_krea",
                "mode": "text_to_image",
                "prompt": "mist over hills",
                "count": 1,
            }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::CREATED,
            "{platform}: an imported Krea entry must keep its Candle route: {job}"
        );
        let job_id = job["id"].as_str().expect("job id");
        let binding = state
            .jobs_store
            .portable_model_binding(job_id)
            .expect("binding reads")
            .expect("binding is frozen");
        assert!(
            binding["routes"]
                .get(format!("candle:{platform}"))
                .is_some(),
            "{platform}: the frozen binding must carry the Candle route: {binding}"
        );
    }
}

/// A keyed worker that answers the next source challenge it is asked: proving it (the exact
/// ledger, then the claim on a later heartbeat) or not. Between the answer and the claim it sends a
/// heartbeat whose claims were snapshotted BEFORE the proof finished, which must not be taken as
/// the proof's publication.
fn spawn_verifying_worker(
    app: axum::Router,
    key: String,
    claim: sceneworks_core::model_artifacts::portable_binding::PortableSourceClaim,
    proves: bool,
) -> tokio::task::JoinHandle<()> {
    use sceneworks_core::model_artifacts::portable_binding::portable_file_ledger_sha256;
    tokio::spawn(async move {
        let heartbeat = |claims: Value| {
            let app = app.clone();
            let key = key.clone();
            async move {
                let (status, body) = request(
                    app,
                    "POST",
                    "/api/v1/workers/verify-worker/heartbeat",
                    json!({"status":"idle","currentJobId":null,"loadedModels":[],
                        "portableProofKey":key,"portableSourceClaims":claims}),
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{body}");
            }
        };
        loop {
            let (_, challenges) = request(
                app.clone(),
                "POST",
                "/api/v1/workers/verify-worker/portable-source-challenges",
                json!({"capability":key}),
            )
            .await;
            let Some(challenge) = challenges.as_array().and_then(|list| list.first()).cloned()
            else {
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                continue;
            };
            // The challenge names exactly the source the job needs.
            assert_eq!(challenge["sourceId"], json!(claim.source_id));
            assert_eq!(challenge["files"], json!(claim.files));
            let answer = if proves {
                portable_file_ledger_sha256(&claim.files).expect("ledger")
            } else {
                "unproved".to_owned()
            };
            let (status, _) = request(
                app.clone(),
                "POST",
                "/api/v1/workers/verify-worker/portable-source-proof",
                json!({"id":challenge["id"],"capability":key,"ledgerSha256":answer}),
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
            heartbeat(json!([])).await;
            tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
            let claims = if proves { json!([claim]) } else { json!([]) };
            heartbeat(claims).await;
            return;
        }
    })
}

/// Workers no longer hash their sources at startup; a source with no recorded verdict is verified
/// when a job needs it. Enqueue finds no live claim for the import, challenges the eligible keyed
/// worker with the exact files, and binds as soon as that worker proves them. A worker that cannot
/// prove them answers so, and the refusal returns promptly instead of after the challenge timeout.
/// A duplicate of the admitted job, after the worker's verdicts are gone again (identical bytes, a
/// cold store), recovers the same way against its frozen route.
#[tokio::test]
async fn an_unadvertised_imported_source_is_verified_on_demand_at_enqueue() {
    for proves in [true, false] {
        let temp = tempfile::tempdir().expect("temp dir creates");
        let model_path = temp.path().join("data/imported/user-krea.safetensors");
        std::fs::create_dir_all(model_path.parent().expect("model parent"))
            .expect("model directory creates");
        std::fs::write(&model_path, b"fixture weights").expect("model source writes");
        let manifest_dir = temp.path().join("config/manifests");
        std::fs::create_dir_all(&manifest_dir).expect("manifest dir creates");
        write_empty_sibling_manifests(&manifest_dir);
        std::fs::write(
            manifest_dir.join("builtin.models.jsonc"),
            r#"{ "schemaVersion": 1, "models": [] }"#,
        )
        .expect("builtin manifest writes");
        std::fs::write(
            manifest_dir.join("user.models.jsonc"),
            json!({"schemaVersion": 1, "models": [{
                "id": "user_krea", "name": "User Krea", "type": "image", "family": "krea_2",
                "importSourceShape": "transformer_file", "paths": {"model": model_path}
            }]})
            .to_string(),
        )
        .expect("user manifest writes");
        let mut settings = test_settings(&temp);
        settings.candle_required = true;
        let master =
            sceneworks_core::worker_proof::load_or_create_master(&settings.credentials_dir)
                .expect("worker proof master");
        let key = sceneworks_core::worker_proof::derive_worker_key(&master, "verify-worker")
            .expect("worker key");
        let (app, _state) = pinned_jobs_fixture_app_with_state(settings).expect("app creates");

        // A keyed Candle worker whose verdict store does not cover the import yet: it advertises
        // nothing for it.
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/workers/register",
            json!({"workerId":"verify-worker","gpuId":"cuda:0","platform":"linux",
                "capabilities":["gpu","image_generate","candle"],"loadedModels":[],
                "portableProofKey":key,"portableSourceClaims":[]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");

        let claim = imported_fixture_claim("user_krea", &model_path);
        let worker = spawn_verifying_worker(app.clone(), key.clone(), claim.clone(), proves);
        let started = std::time::Instant::now();
        let (status, job) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            json!({"projectId": "project-1", "model": "user_krea", "mode": "text_to_image",
                "prompt": "mist over hills", "count": 1}),
        )
        .await;
        // Bounded: enqueue that never challenges the worker must fail here, not hang the suite.
        let answered = tokio::time::timeout(std::time::Duration::from_secs(5), worker).await;
        assert!(
            matches!(answered, Ok(Ok(()))),
            "enqueue must challenge the worker for the unadvertised source ({status}: {job})"
        );
        if !proves {
            assert_eq!(status, StatusCode::CONFLICT, "{job}");
            assert_eq!(job["code"], "model_artifact_incomplete", "{job}");
            assert!(
                started.elapsed() < std::time::Duration::from_secs(30),
                "an answered, unproved challenge must not wait out its timeout ({:?})",
                started.elapsed()
            );
            continue;
        }
        assert_eq!(
            status,
            StatusCode::CREATED,
            "a source proved on demand must admit the job: {job}"
        );

        // The worker's verdicts are gone again (same bytes, cold store): it advertises nothing.
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/workers/verify-worker/heartbeat",
            json!({"status":"idle","currentJobId":null,"loadedModels":[],
                "portableProofKey":key,"portableSourceClaims":[]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let job_id = job["id"].as_str().expect("job id").to_owned();
        let worker = spawn_verifying_worker(app.clone(), key.clone(), claim, true);
        let (status, replayed) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/duplicate"),
            json!({ "payloadChanges": { "prompt": "fog over hills" } }),
        )
        .await;
        let answered = tokio::time::timeout(std::time::Duration::from_secs(5), worker).await;
        assert!(
            matches!(answered, Ok(Ok(()))),
            "a frozen replay must challenge the worker too ({status}: {replayed})"
        );
        assert_eq!(
            status,
            StatusCode::CREATED,
            "a duplicate recovers through on-demand proof: {replayed}"
        );
    }
}

#[tokio::test]
async fn imported_fixed_precision_refuses_rest_overrides_before_worker_admission() {
    let temp = tempfile::tempdir().unwrap();
    let manifests = temp.path().join("config/manifests");
    std::fs::create_dir_all(&manifests).unwrap();
    write_empty_sibling_manifests(&manifests);
    std::fs::write(
        manifests.join("builtin.models.jsonc"),
        r#"{"schemaVersion":1,"models":[]}"#,
    )
    .unwrap();
    let model_path = temp.path().join("data/imported/checkpoint.safetensors");
    std::fs::create_dir_all(model_path.parent().unwrap()).unwrap();
    std::fs::write(&model_path, b"fixture weights").unwrap();
    let rows = ["fp8_e4m3_scalar", "convrot_int8", "nvfp4"].map(|format| json!({
        "id": format!("community_{format}"), "name": format, "type": "image", "family": "krea_2",
        "importSourceShape": "transformer_file", "importQuantFormat": format,
        "paths": {"model": model_path},
    }));
    std::fs::write(
        manifests.join("user.models.jsonc"),
        json!({"schemaVersion":1,"models":rows}).to_string(),
    )
    .unwrap();
    let (app, _) = pinned_jobs_fixture_app_with_state(test_settings(&temp)).unwrap();
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Fixed precision").await;
    for (row, label) in rows
        .iter()
        .zip(["Scaled FP8 (E4M3)", "INT8-ConvRot", "NVFP4"])
    {
        for (variant, advanced, field) in [
            (json!("q4"), json!({}), "variant"),
            (
                Value::Null,
                json!({"mlxQuantize": 8}),
                "advanced.mlxQuantize",
            ),
            (
                Value::Null,
                json!({"quantTier": "bf16"}),
                "advanced.quantTier",
            ),
        ] {
            let (status, body) = request(
                app.clone(),
                "POST",
                "/api/v1/image/jobs",
                json!({
                    "projectId": project["id"], "model": row["id"], "prompt": "a lake",
                    "count": 1, "variant": variant, "advanced": advanced,
                    "modelManifestEntry": {"id": row["id"], "importQuantFormat": "bf16"},
                }),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert!(
                body["detail"]
                    .as_str()
                    .is_some_and(|detail| detail.contains(label) && detail.contains(field)),
                "{body}"
            );
        }
    }
}

/// Run once per worker host shape whatever OS runs the test: imported Krea pose is served by the
/// MLX/macOS worker and by the Candle worker on Linux and Windows (a Candle-required API).
#[tokio::test]
async fn imported_pose_overlay_uses_the_server_projected_base() {
    for (backend, platform) in [("mlx", "macos"), ("candle", "linux"), ("candle", "windows")] {
        imported_pose_overlay_uses_the_server_projected_base_on(backend, platform).await;
    }
}

async fn imported_pose_overlay_uses_the_server_projected_base_on(backend: &str, platform: &str) {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    // The registry admits an imported source only from a managed root, bound to a worker that
    // serves that exact source (see `register_imported_fixture_worker`).
    let model_path = temp_dir.path().join("data/imported/user-krea.safetensors");
    std::fs::create_dir_all(model_path.parent().expect("model parent"))
        .expect("model directory creates");
    std::fs::write(&model_path, b"fixture weights").expect("model source writes");
    let manifest_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&manifest_dir).expect("manifest dir creates");
    write_empty_sibling_manifests(&manifest_dir);
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        r#"{"schemaVersion":1,"models":[]}"#,
    )
    .unwrap();
    std::fs::write(
        manifest_dir.join("user.models.jsonc"),
        json!({"schemaVersion":1,"models":[{"id":"user_krea","name":"User Krea",
            "type":"image","family":"krea_2","importSourceShape":"transformer_file",
            "paths":{"model":model_path}}]})
        .to_string(),
    )
    .unwrap();
    let overlays: Vec<Value> = [("krea-pose", "krea_2_turbo"), ("foreign-pose", "flux2_dev")]
        .into_iter()
        .map(|(id, base)| {
            json!({
                "id": id, "name": id, "baseModel": base,
                "source": {"provider":"huggingface", "repo":"SceneWorks/krea2-pose-controlnet-beta",
                    "revision":"cb3a0ac7590f5ec594a4eeb43b95ee1da0b5a0ac",
                    "file":"control_step5000.safetensors"},
                "files":["control_step5000.safetensors"]
            })
        })
        .collect();
    std::fs::write(
        manifest_dir.join("builtin.control_overlays.jsonc"),
        serde_json::to_vec(&json!({"schemaVersion":1,"controlOverlays":overlays})).unwrap(),
    )
    .unwrap();
    let mut settings = test_settings(&temp_dir);
    settings.candle_required = backend == "candle";
    let (app, state) = pinned_jobs_fixture_app_with_state(settings).expect("app creates");
    register_imported_fixture_worker(&state, "user_krea", &model_path, backend, platform);
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Fine-tune poses").await;
    let project_id = project["id"].as_str().expect("project id");
    for (overlay_id, expected) in [
        ("krea-pose", StatusCode::CREATED),
        ("foreign-pose", StatusCode::BAD_REQUEST),
    ] {
        let (status, response) = request(app.clone(), "POST", "/api/v1/image/jobs", json!({
            "projectId":project_id, "model":"user_krea", "prompt":"a person", "count":1,
            "modelManifestEntry":{"id":"user_krea", "ui":{"controlOverlayBaseModel":"flux2_dev"}},
            "advanced":{"poses":[{"id":"pose-1","keypoints":[]}],
                "controlWeights":{"overlayId":overlay_id}}
        })).await;
        assert_eq!(
            status, expected,
            "{backend}/{platform} {overlay_id}: {response}"
        );
        if status == StatusCode::CREATED {
            assert_eq!(
                response["payload"]["modelManifestEntry"]["ui"]["controlOverlayBaseModel"],
                "krea_2_turbo",
                "{response}"
            );
            assert_eq!(
                response["payload"]["advanced"]["controlWeights"]["revision"],
                "cb3a0ac7590f5ec594a4eeb43b95ee1da0b5a0ac",
                "{response}"
            );
        }
    }
}

#[cfg(target_os = "macos")]
#[tokio::test]
async fn native_imported_control_requires_pose_but_preserves_krea_pose_user_map() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let model_path = temp_dir.path().join("data/imported/user-krea.safetensors");
    std::fs::create_dir_all(model_path.parent().expect("model parent"))
        .expect("model directory creates");
    std::fs::write(&model_path, b"fixture weights").expect("model source writes");
    let manifest_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&manifest_dir).expect("manifest dir creates");
    write_empty_sibling_manifests(&manifest_dir);
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("builtin manifest writes");
    std::fs::write(
        manifest_dir.join("user.models.jsonc"),
        json!({"schemaVersion": 1, "models": [{
            "id": "user_krea", "name": "User Krea", "type": "image", "family": "krea_2",
            "baseModel": "krea_2_turbo",
            "importSourceShape": "transformer_file", "paths": {"model": model_path}
        }]})
        .to_string(),
    )
    .expect("user manifest writes");
    let settings = test_settings(&temp_dir);
    let jobs_db_path = settings.jobs_db_path.clone();
    let (app, state) = pinned_jobs_fixture_app_with_state(settings).expect("app creates");
    register_imported_fixture_worker(&state, "user_krea", &model_path, "mlx", "macos");

    for advanced in [
        json!({ "controlImage": "control-1" }),
        json!({ "controlMode": "pose" }),
        json!({
            "phases": [{ "steps": 4 }],
            "controlImage": "control-1"
        }),
        json!({
            "poses": [{ "id": "pose-1", "keypoints": [] }],
            "controlMode": "canny"
        }),
    ] {
        let (status, error) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            json!({
                "projectId": "project-1",
                "model": "user_krea",
                "mode": "text_to_image",
                "prompt": "mist over hills",
                "count": 1,
                "advanced": advanced,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(error["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("imported_control_unsupported")));
    }

    let (status, created) = request(
        app,
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "model": "user_krea",
            "mode": "text_to_image",
            "prompt": "mist over hills",
            "count": 1,
            "advanced": {
                "poses": [{ "id": "pose-1", "keypoints": [] }],
                "controlImage": "control-1",
                "controlMode": "pose"
            },
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    assert_eq!(created["payload"]["advanced"]["controlImage"], "control-1");

    let connection = rusqlite::Connection::open(jobs_db_path).expect("jobs db opens");
    let count: i64 = connection
        .query_row("select count(*) from jobs", [], |row| row.get(0))
        .expect("job count reads");
    assert_eq!(count, 1, "only the supported imported Pose request queues");
}

const FORMER_SHIPPED_IMAGE_IDS: [&str; 11] = [
    "boogu_image",
    "boogu_image_turbo",
    "boogu_image_edit",
    "lens",
    "lens_turbo",
    "mage_flow_base",
    "mage_flow",
    "mage_flow_turbo",
    "mage_flow_edit_base",
    "mage_flow_edit",
    "mage_flow_edit_turbo",
];

#[tokio::test]
async fn retired_image_models_stay_unavailable_at_image_enqueue() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let model_path = temp_dir.path().join("data/imported/finetune-mage");
    std::fs::create_dir_all(&model_path).expect("model directory creates");
    std::fs::write(model_path.join("model.safetensors"), b"fixture weights")
        .expect("model source writes");
    let manifest_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&manifest_dir).expect("manifest dir creates");
    write_empty_sibling_manifests(&manifest_dir);
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("builtin manifest writes");
    std::fs::write(
        manifest_dir.join("user.models.jsonc"),
        json!({"schemaVersion": 1, "models": [{
            "id": "finetune_mage", "name": "Fine-tuned Mage", "type": "image",
            "family": "mage-flow", "importSourceShape": "transformer_directory",
            "paths": {"model": model_path}
        }]})
        .to_string(),
    )
    .expect("user manifest writes");
    let settings = test_settings(&temp_dir);
    let jobs_db_path = settings.jobs_db_path.clone();
    let app = create_app(settings).expect("app creates");
    for model in FORMER_SHIPPED_IMAGE_IDS
        .into_iter()
        .chain(["finetune_mage"])
    {
        let (status, error) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            json!({"projectId":"project-1","model":model,"mode":"text_to_image","prompt":"mist over hills","count":1}),
        ).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{model}: {error}");
        assert_eq!(error["code"], "retired_model", "{model}: {error}");
        assert!(
            error["detail"]
                .as_str()
                .unwrap()
                .contains("Choose a supported model"),
            "{error}"
        );
    }
    let connection = rusqlite::Connection::open(jobs_db_path).expect("jobs db opens");
    let count: i64 = connection
        .query_row("select count(*) from jobs", [], |row| row.get(0))
        .expect("job count reads");
    assert_eq!(count, 0);
    assert!(model_path.join("model.safetensors").is_file());
}

/// SW-7541: the video and utility identities retired with Bernini, Krea Realtime, SVD and AuraSR.
const RETIRED_VIDEO_AND_UTILITY_IDS: [&str; 5] = [
    "bernini",
    "bernini_image",
    "krea_realtime_14b",
    "svd",
    "aura_sr_v2",
];

fn count_jobs(jobs_db_path: &std::path::Path) -> i64 {
    rusqlite::Connection::open(jobs_db_path)
        .expect("jobs db opens")
        .query_row("select count(*) from jobs", [], |row| row.get(0))
        .expect("job count reads")
}

/// SW-7541 AC2: every retired video/utility id, the retired AuraSR engine and the four Video
/// Studio modes only those models served are refused with `retired_model` BEFORE enqueue, on the
/// typed AND raw routes, and never remapped onto a supported family. A retained video and image
/// model are still admitted, so the refusal is not "every request fails".
#[tokio::test]
async fn retired_video_models_engines_and_modes_are_refused_before_enqueue() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let jobs_db_path = settings.jobs_db_path.clone();
    let app = create_app(settings).expect("app creates");
    crate::tests::support::create_project(app.clone(), &"Retired").await;

    let assert_retired = |label: String, status: StatusCode, error: &Value| {
        assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: {error}");
        assert_eq!(error["code"], "retired_model", "{label}: {error}");
        assert!(
            error["detail"]
                .as_str()
                .unwrap_or_default()
                .contains("no longer supported"),
            "{label}: {error}"
        );
    };

    // Typed video route: every retired id (and an engine alias) as the requested model.
    for model in RETIRED_VIDEO_AND_UTILITY_IDS
        .into_iter()
        .chain(["mlx_bernini", "krea-realtime"])
    {
        let (status, error) = request(
            app.clone(),
            "POST",
            "/api/v1/video/jobs",
            json!({"projectId":"project-1","model":model,"mode":"text_to_video","prompt":"a fox"}),
        )
        .await;
        assert_retired(format!("typed video {model}"), status, &error);
        assert_eq!(error["context"]["identity"], model, "{error}");
    }
    // Typed image route: the Bernini still-image companion.
    let (status, error) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({"projectId":"project-1","model":"bernini_image","mode":"text_to_image","prompt":"a fox","count":1}),
    )
    .await;
    assert_retired("typed image bernini_image".into(), status, &error);

    // The four retired modes on a RETAINED model: the mode alone is the refusal.
    for mode in sceneworks_core::model_family::RETIRED_VIDEO_MODES {
        let (status, error) = request(
            app.clone(),
            "POST",
            "/api/v1/video/jobs",
            json!({
                "projectId": "project-1", "model": "wan_2_2", "mode": mode, "prompt": "a fox",
                "sourceClipAssetId": "clip-src", "referenceAssetIds": ["ref-1"],
                "sourceClipAssetIds": ["clip-a", "clip-b"]
            }),
        )
        .await;
        assert_retired(format!("typed mode {mode}"), status, &error);
        assert_eq!(error["context"]["field"], "mode", "{error}");
        assert_eq!(error["context"]["identity"], *mode, "{error}");
    }

    // Raw queue route: retired video model, retired mode, and the AuraSR upscale engine.
    for (label, body) in [
        (
            "raw video model",
            json!({"type":"video_generate","requestedGpu":"auto","projectId":"project-1",
                   "payload":{"model":"bernini","mode":"text_to_video","prompt":"a fox"}}),
        ),
        (
            "raw retired model with continuous options",
            json!({"type":"video_generate","requestedGpu":"auto","projectId":"project-1",
                   "payload":{"model":"bernini","mode":"text_to_video","prompt":"a fox",
                              "advanced":{"videoWindows":{"totalFrames":482}}}}),
        ),
        (
            "raw video mode",
            json!({"type":"video_generate","requestedGpu":"auto","projectId":"project-1",
                   "payload":{"model":"wan_2_2","mode":"ads2v","prompt":"a fox"}}),
        ),
        (
            "raw krea realtime",
            json!({"type":"video_generate","requestedGpu":"auto","projectId":"project-1",
                   "payload":{"model":"krea_realtime_14b","mode":"text_to_video","prompt":"a fox"}}),
        ),
        (
            "raw aura-sr engine",
            json!({"type":"image_upscale","requestedGpu":"auto","projectId":"project-1",
                   "payload":{"engine":"aura-sr","sourceAssetId":"image-1","scale":4}}),
        ),
        (
            "raw aura_sr_v2 model",
            json!({"type":"image_upscale","requestedGpu":"auto","projectId":"project-1",
                   "payload":{"model":"aura_sr_v2","sourceAssetId":"image-1"}}),
        ),
    ] {
        let (status, error) = request(app.clone(), "POST", "/api/v1/jobs", body).await;
        assert_retired(label.into(), status, &error);
    }
    assert_eq!(
        count_jobs(&jobs_db_path),
        0,
        "no refused request may leave a jobs row"
    );

    // Retained families are still admitted on the same app.
    for (model, mode) in [("wan_2_2", "text_to_video"), ("ltx_2_3", "text_to_video")] {
        let (status, job) = request(
            app.clone(),
            "POST",
            "/api/v1/video/jobs",
            json!({"projectId":"project-1","model":model,"mode":mode,"prompt":"a fox runs"}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{model}: {job}");
        assert_eq!(job["payload"]["model"], model, "never remapped: {job}");
    }
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({"projectId":"project-1","model":"z_image_turbo","mode":"text_to_image","prompt":"a fox","count":1}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["model"], "z_image_turbo");
    assert_eq!(count_jobs(&jobs_db_path), 3);
}

/// SW-7541 AC2/E4: history that names a retired video model or mode stays readable, but retry,
/// duplicate and exact replay are refused with `retired_model` and create no row. The recorded
/// identity is never rewritten; only a caller's explicit supported replacement is admitted.
#[tokio::test]
async fn retired_video_history_is_readable_but_cannot_be_replayed() {
    let directory = tempfile::tempdir().unwrap();
    let settings = test_settings(&directory);
    let jobs_db_path = settings.jobs_db_path.clone();
    let (app, state) = create_app_with_state(settings).unwrap();
    crate::tests::support::create_project(app.clone(), &"Retired history").await;
    let mut seeded = Vec::new();
    for payload in [
        json!({"projectId":"project-1","model":"bernini","mode":"text_to_video","prompt":"a fox"}),
        json!({"projectId":"project-1","model":"svd","mode":"image_to_video","prompt":"",
               "sourceAssetId":"image-1"}),
        json!({"projectId":"project-1","model":"wan_2_2","mode":"video_to_video","prompt":"a fox",
               "sourceClipAssetId":"clip-src"}),
    ] {
        let job = state
            .jobs_store
            .create_job(crate::CreateJob {
                job_type: crate::JobType::VideoGenerate,
                project_id: Some("project-1".into()),
                project_name: None,
                payload: payload.as_object().unwrap().clone(),
                requested_gpu: "auto".into(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 0,
                initial_status: None,
                memory_warning: None,
            })
            .unwrap();
        seeded.push((job.id, payload));
    }
    let connection = rusqlite::Connection::open(&jobs_db_path).unwrap();
    connection
        .execute("update jobs set status = 'completed'", [])
        .unwrap();
    drop(connection);

    for (id, payload) in &seeded {
        let job_url = format!("/api/v1/jobs/{id}");
        let (status, saved) = request(app.clone(), "GET", &job_url, Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{saved}");
        assert_eq!(saved["payload"]["model"], payload["model"], "identity kept");
        assert_eq!(saved["payload"]["mode"], payload["mode"], "mode kept");
        for (operation, body) in [
            ("retry", json!({"payloadChanges": {}})),
            ("duplicate", json!({"payloadChanges": {}})),
            ("exact-replay", json!({})),
        ] {
            let (status, error) =
                request(app.clone(), "POST", &format!("{job_url}/{operation}"), body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
            assert_eq!(error["code"], "retired_model", "{operation}: {error}");
        }
    }
    assert_eq!(count_jobs(&jobs_db_path), 3, "refused replays added jobs");

    // Explicitly picking a supported replacement is the user's choice, and it is admitted.
    let (bernini_id, _) = &seeded[0];
    let (status, duplicate) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{bernini_id}/duplicate"),
        json!({"payloadChanges": {"model": "wan_2_2"}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{duplicate}");
    assert_eq!(duplicate["payload"]["model"], "wan_2_2");
    let (status, original) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{bernini_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        original["payload"]["model"], "bernini",
        "history never rewritten"
    );
}

/// SW-F408: the catalog IDs retired with Chroma and SenseNova-U1 8B / Infographic V2. The two
/// SenseNova ones without a suffix are ALSO the engine IDs the retained Infographic V3 entries ride,
/// so only the requested/catalog identity is refused — never V3 through its engine or family.
const RETIRED_CHROMA_AND_SENSENOVA_IDS: [&str; 7] = [
    "chroma1_hd",
    "chroma1_base",
    "chroma1_flash",
    "sensenova_u1_8b",
    "sensenova_u1_8b_fast",
    "sensenova_u1_8b_infographic_v2",
    "sensenova_u1_8b_infographic_v2_fast",
];

const RETIRED_SENSENOVA_IDS: [&str; 4] = [
    "sensenova_u1_8b",
    "sensenova_u1_8b_fast",
    "sensenova_u1_8b_infographic_v2",
    "sensenova_u1_8b_infographic_v2_fast",
];

const SENSENOVA_V3_IDS: [&str; 2] = [
    "sensenova_u1_8b_infographic_v3",
    "sensenova_u1_8b_infographic_v3_fast",
];

fn assert_retired_refusal(label: &str, status: StatusCode, error: &Value) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: {error}");
    assert_eq!(error["code"], "retired_model", "{label}: {error}");
    assert!(
        error["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("no longer supported"),
        "{label}: {error}"
    );
}

/// SW-F408 AC2: every retired Chroma / SenseNova-U1 8B / Infographic V2 catalog ID (and the Chroma
/// engine/adapter aliases) is refused with `retired_model` BEFORE enqueue on the typed image,
/// interleave and VQA routes and the raw queue, and never remapped (Chroma onto FLUX, SenseNova
/// onto V3). Infographic V3 and V3 Fast — which ride the `sensenova_u1_8b` / `_fast` ENGINE ids and
/// share the `sensenova-u1` family and `sensenova_u1` adapter — are admitted on every one of those
/// routes and keep their requested identity.
#[tokio::test]
async fn retired_chroma_and_sensenova_ids_are_refused_before_enqueue_and_v3_still_routes() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    sceneworks_core::builtin_manifests::seed_builtin_manifests(
        &settings.config_dir,
        sceneworks_core::builtin_manifests::SeedMode::Overwrite,
    )
    .expect("builtin manifests seed");
    let jobs_db_path = settings.jobs_db_path.clone();
    let app = create_app(settings).expect("app creates");
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Retired F408").await;
    let project_id = project["id"].as_str().expect("project id");

    // Typed image route: every retired catalog id plus the Chroma family/engine/adapter aliases.
    for model in RETIRED_CHROMA_AND_SENSENOVA_IDS.into_iter().chain([
        "chroma",
        "mlx_chroma",
        "candle_chroma",
    ]) {
        let (status, error) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            json!({"projectId":project_id,"model":model,"mode":"text_to_image","prompt":"a fox","count":1}),
        )
        .await;
        assert_retired_refusal(&format!("typed image {model}"), status, &error);
        assert_eq!(error["context"]["identity"], model, "{error}");
    }
    // Typed understanding routes: the retired SenseNova ids on interleave and VQA.
    for model in RETIRED_SENSENOVA_IDS {
        let (status, error) = request(
            app.clone(),
            "POST",
            "/api/v1/image/interleave/jobs",
            json!({"projectId":project_id,"model":model,"prompt":"a short illustrated guide"}),
        )
        .await;
        assert_retired_refusal(&format!("typed interleave {model}"), status, &error);
        let (status, error) = request(
            app.clone(),
            "POST",
            "/api/v1/image/vqa/jobs",
            json!({"projectId":project_id,"model":model,"sourceAssetId":"asset_1","question":"what is this?"}),
        )
        .await;
        assert_retired_refusal(&format!("typed vqa {model}"), status, &error);
    }
    // Raw queue route, one per job type a retired id could ride.
    for (label, body) in [
        (
            "raw image chroma",
            json!({"type":"image_generate","requestedGpu":"auto","projectId":project_id,
                   "payload":{"model":"chroma1_flash","mode":"text_to_image","prompt":"a fox"}}),
        ),
        (
            "raw image sensenova",
            json!({"type":"image_generate","requestedGpu":"auto","projectId":project_id,
                   "payload":{"model":"sensenova_u1_8b","mode":"text_to_image","prompt":"a fox"}}),
        ),
        (
            "raw interleave v2",
            json!({"type":"image_interleave","requestedGpu":"auto","projectId":project_id,
                   "payload":{"model":"sensenova_u1_8b_infographic_v2","prompt":"a guide"}}),
        ),
        (
            "raw vqa fast",
            json!({"type":"image_vqa","requestedGpu":"auto","projectId":project_id,
                   "payload":{"model":"sensenova_u1_8b_fast","sourceAssetId":"asset_1",
                              "question":"what is this?"}}),
        ),
        (
            "raw chroma manifest entry",
            json!({"type":"image_generate","requestedGpu":"auto","projectId":project_id,
                   "payload":{"model":"my_import","mode":"text_to_image","prompt":"a fox",
                              "modelManifestEntry":{"id":"my_import","family":"chroma",
                                                    "adapter":"chroma_diffusers"}}}),
        ),
    ] {
        let (status, error) = request(app.clone(), "POST", "/api/v1/jobs", body).await;
        assert_retired_refusal(label, status, &error);
    }
    assert_eq!(
        count_jobs(&jobs_db_path),
        0,
        "no refused request may leave a jobs row"
    );

    // Infographic V3 and V3 Fast: admitted on the typed image route, never remapped.
    for model in SENSENOVA_V3_IDS {
        let (status, job) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            json!({"projectId":project_id,"model":model,"mode":"text_to_image","prompt":"a fox","count":1}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{model}: {job}");
        assert_eq!(job["payload"]["model"], model, "never remapped: {job}");
        assert_eq!(job["payload"]["modelManifestEntry"]["id"], model, "{job}");
        assert_eq!(
            job["payload"]["modelManifestEntry"]["family"], "sensenova-u1",
            "V3 keeps the shared SenseNova family: {job}"
        );
    }
    // ...and on the understanding routes, including a raw caller whose carrier names the shared
    // engine/family/adapter identities — those are V3's own and must never read as retired.
    let v3 = sceneworks_core::options::sensenova_validation::DEFAULT_SENSENOVA_MODEL_ID;
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/interleave/jobs",
        json!({"projectId":project_id,"model":v3,"prompt":"a short illustrated guide"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["model"], v3);
    let v3_fast_carrier = json!({"id":"sensenova_u1_8b_infographic_v3_fast",
                                 "family":"sensenova-u1","adapter":"sensenova_u1",
                                 "engineModel":"sensenova_u1_8b_fast",
                                 "providerModel":"sensenova_u1_8b_fast"});
    // A raw image job clears the retirement gate and reaches the typed-route redirect (not a
    // retired-model refusal)...
    let (status, error) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({"type":"image_generate","requestedGpu":"auto","projectId":project_id,
               "payload":{"model":"sensenova_u1_8b_infographic_v3_fast","mode":"text_to_image",
                          "prompt":"a fox","count":1,"modelManifestEntry":v3_fast_carrier}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_ne!(
        error["code"], "retired_model",
        "V3 Fast must never be refused through its engine id: {error}"
    );
    assert!(
        error["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("POST /api/v1/image/jobs"),
        "{error}"
    );
    // ...and a raw interleave job (raw-admissible) carrying the same engine identities queues.
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({"type":"image_interleave","requestedGpu":"auto","projectId":project_id,
               "payload":{"projectId":project_id,"model":"sensenova_u1_8b_infographic_v3_fast",
                          "prompt":"a guide","modelManifestEntry":v3_fast_carrier}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(
        job["payload"]["model"],
        "sensenova_u1_8b_infographic_v3_fast"
    );
    assert_eq!(count_jobs(&jobs_db_path), 4);
}

/// SW-F408 AC2/E4: history naming a retired Chroma or SenseNova V1/V2 id stays readable with its
/// recorded identity, but retry, duplicate and exact replay are refused with `retired_model` and
/// create no row. Only the caller's explicit choice of a supported model (V3) is admitted — the
/// server never silently swaps it in.
#[tokio::test]
async fn retired_chroma_and_sensenova_history_is_readable_but_cannot_be_replayed() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let directory = tempfile::tempdir().unwrap();
    let settings = test_settings(&directory);
    sceneworks_core::builtin_manifests::seed_builtin_manifests(
        &settings.config_dir,
        sceneworks_core::builtin_manifests::SeedMode::Overwrite,
    )
    .expect("builtin manifests seed");
    let jobs_db_path = settings.jobs_db_path.clone();
    let (app, state) = create_app_with_state(settings).unwrap();
    let (_, project) = crate::tests::support::create_project(app.clone(), &"F408 history").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let mut seeded = Vec::new();
    for (job_type, payload) in [
        (
            crate::JobType::ImageGenerate,
            json!({"projectId":project_id,"model":"chroma1_hd","mode":"text_to_image",
                   "prompt":"a fox","count":1}),
        ),
        (
            crate::JobType::ImageGenerate,
            json!({"projectId":project_id,"model":"sensenova_u1_8b_fast","mode":"text_to_image",
                   "prompt":"a fox","count":1}),
        ),
        (
            crate::JobType::ImageInterleave,
            json!({"projectId":project_id,"model":"sensenova_u1_8b_infographic_v2",
                   "prompt":"a short illustrated guide"}),
        ),
    ] {
        let job = state
            .jobs_store
            .create_job(crate::CreateJob {
                job_type,
                project_id: Some(project_id.clone()),
                project_name: None,
                payload: payload.as_object().unwrap().clone(),
                requested_gpu: "auto".into(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 0,
                initial_status: None,
                memory_warning: None,
            })
            .unwrap();
        seeded.push((job.id, payload));
    }
    let connection = rusqlite::Connection::open(&jobs_db_path).unwrap();
    connection
        .execute("update jobs set status = 'completed'", [])
        .unwrap();
    drop(connection);

    for (id, payload) in &seeded {
        let job_url = format!("/api/v1/jobs/{id}");
        let (status, saved) = request(app.clone(), "GET", &job_url, Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{saved}");
        assert_eq!(saved["payload"]["model"], payload["model"], "identity kept");
        for (operation, body) in [
            ("retry", json!({"payloadChanges": {}})),
            ("duplicate", json!({"payloadChanges": {}})),
            ("exact-replay", json!({})),
        ] {
            let (status, error) =
                request(app.clone(), "POST", &format!("{job_url}/{operation}"), body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
            assert_eq!(error["code"], "retired_model", "{operation}: {error}");
        }
    }
    assert_eq!(count_jobs(&jobs_db_path), 3, "refused replays added jobs");

    // Explicitly picking Infographic V3 is the user's choice, and it is admitted.
    let (interleave_id, _) = &seeded[2];
    let (status, duplicate) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{interleave_id}/duplicate"),
        json!({"payloadChanges": {"model": "sensenova_u1_8b_infographic_v3"}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{duplicate}");
    assert_eq!(
        duplicate["payload"]["model"],
        "sensenova_u1_8b_infographic_v3"
    );
    let (status, original) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{interleave_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        original["payload"]["model"], "sensenova_u1_8b_infographic_v2",
        "history never rewritten"
    );
}

/// SW-F408 AC2: a recipe preset that names a retired model is refused exactly like a directly
/// requested one — the preset never silently runs on FLUX or Infographic V3 — while a preset naming
/// Infographic V3 still expands and queues.
#[tokio::test]
async fn recipe_presets_naming_retired_chroma_or_sensenova_are_refused() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    sceneworks_core::builtin_manifests::seed_builtin_manifests(
        &settings.config_dir,
        sceneworks_core::builtin_manifests::SeedMode::Overwrite,
    )
    .expect("builtin manifests seed");
    let preset = |id: &str, model: &str| {
        json!({"id": id, "name": id, "workflow": "text_to_image", "model": model,
               "defaults": {}, "prompt": {"prefix": "poster", "suffix": ""}})
    };
    std::fs::write(
        settings
            .config_dir
            .join("manifests/user.recipe-presets.jsonc"),
        json!({"schemaVersion": 1, "presets": [
            preset("chroma_preset", "chroma1_base"),
            preset("sensenova_v1_preset", "sensenova_u1_8b"),
            preset("sensenova_v2_preset", "sensenova_u1_8b_infographic_v2_fast"),
            preset("sensenova_v3_preset", "sensenova_u1_8b_infographic_v3"),
        ]})
        .to_string(),
    )
    .expect("user recipe presets write");
    let jobs_db_path = settings.jobs_db_path.clone();
    let app = create_app(settings).expect("app creates");
    let (_, project) = crate::tests::support::create_project(app.clone(), &"F408 presets").await;
    let project_id = project["id"].as_str().expect("project id");
    for preset_id in [
        "chroma_preset",
        "sensenova_v1_preset",
        "sensenova_v2_preset",
    ] {
        let (status, error) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            json!({"projectId":project_id,"mode":"text_to_image","prompt":"a fox",
                   "count":1,"recipePresetId":preset_id}),
        )
        .await;
        assert_retired_refusal(preset_id, status, &error);
    }
    assert_eq!(count_jobs(&jobs_db_path), 0);
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({"projectId":project_id,"mode":"text_to_image","prompt":"a fox","count":1,
               "recipePresetId":"sensenova_v3_preset"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["model"], "sensenova_u1_8b_infographic_v3");
}

/// SW-F408 AC2: new Chroma LoRA and checkpoint imports are refused by family, catalog id or alias,
/// while a SenseNova import declaring only the shared `sensenova-u1` family is not.
#[tokio::test]
async fn new_chroma_lora_and_checkpoint_imports_are_refused() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let jobs_db_path = settings.jobs_db_path.clone();
    let app = create_app(settings).expect("app creates");
    for (route, body) in [
        (
            "/api/v1/loras/import",
            json!({"sourceUrl": "https://example.com/loras/chroma.safetensors",
                   "name": "Chroma Style", "family": "chroma"}),
        ),
        (
            "/api/v1/loras/import",
            json!({"repo": "owner/chroma-lora", "name": "Chroma Style",
                   "files": ["adapter.safetensors"], "family": "chroma1_hd"}),
        ),
        (
            "/api/v1/models/import",
            json!({"repo": "owner/chroma-finetune", "name": "My Chroma", "family": "chroma"}),
        ),
        (
            "/api/v1/models/import",
            json!({"repo": "owner/chroma-finetune", "family": "flux", "modelId": "chroma1_flash"}),
        ),
        (
            "/api/v1/models/import",
            json!({"repo": "owner/chroma-finetune", "family": "flux", "name": "Candle Chroma"}),
        ),
        (
            "/api/v1/models/import",
            json!({"repo": "owner/sensenova-finetune", "family": "sensenova-u1",
                   "baseModel": "sensenova_u1_8b"}),
        ),
    ] {
        let (status, error) = request(app.clone(), "POST", route, body.clone()).await;
        assert_retired_refusal(&format!("{route} {body}"), status, &error);
    }
    assert_eq!(
        count_jobs(&jobs_db_path),
        0,
        "a refused import queues nothing"
    );
}

/// The retired-family identity a persisted user checkpoint carries (its own `family`, `adapter`
/// and `baseModel`), so one cleanup proof covers every retired family.
struct RetiredCheckpointFamily {
    family: &'static str,
    adapter: &'static str,
    base_model: &'static str,
}

const MAGE_CHECKPOINT: RetiredCheckpointFamily = RetiredCheckpointFamily {
    family: "mage-flow",
    adapter: "candle_mage_finetuned",
    base_model: "mage_flow_base",
};

/// SW-F408: Chroma user checkpoints (any Chroma identity) are retired whole-family, like Mage.
const CHROMA_CHECKPOINT: RetiredCheckpointFamily = RetiredCheckpointFamily {
    family: "chroma",
    adapter: "chroma_diffusers",
    base_model: "chroma1_hd",
};

#[tokio::test]
async fn retired_user_checkpoint_can_only_be_managed_and_deleted() {
    for (model_id, alias_name) in [
        ("customer_mage_checkpoint", None),
        ("mage_flow_lora", Some("Mage Flow LoRA")),
        ("candle_mage_finetuned", Some("Candle Mage Finetuned")),
    ] {
        assert_retired_user_checkpoint_cleanup(model_id, alias_name, &MAGE_CHECKPOINT).await;
    }
}

/// SW-F408 AC2: an installed Chroma checkpoint stays listed as a cleanup-only management row
/// (removable, never usable or downloadable), a new Chroma import is refused, and the recorded job
/// stays readable but cannot be replayed — the F384/F407 contract, for the Chroma family.
#[tokio::test]
async fn retired_chroma_user_checkpoint_can_only_be_managed_and_deleted() {
    for (model_id, alias_name) in [
        ("customer_chroma_checkpoint", None),
        ("chroma_lora", Some("Chroma LoRA")),
        ("candle_chroma", Some("Candle Chroma")),
    ] {
        assert_retired_user_checkpoint_cleanup(model_id, alias_name, &CHROMA_CHECKPOINT).await;
    }
}

async fn assert_retired_user_checkpoint_cleanup(
    model_id: &str,
    alias_name: Option<&str>,
    retired_family: &RetiredCheckpointFamily,
) {
    let directory = tempfile::tempdir().unwrap();
    let settings = test_settings(&directory);
    let owned_path = settings.data_dir.join("models/imports").join(model_id);
    let retained_path = settings.data_dir.join("models/retained-model");
    for path in [&owned_path, &retained_path] {
        std::fs::create_dir_all(path).unwrap();
        std::fs::write(path.join("model.safetensors"), b"fixture").unwrap();
        std::fs::write(path.join(".sceneworks-download-complete.json"), b"{}").unwrap();
    }
    let retired = json!({
        "id": model_id, "name": "Customer Retired Checkpoint",
        "type": "image", "family": retired_family.family, "adapter": retired_family.adapter,
        "baseModel": retired_family.base_model, "capabilities": ["text_to_image"],
        "importSourceShape": "transformer_directory", "paths": {"model": owned_path}
    });
    let manifest_dir = settings.config_dir.join("manifests");
    std::fs::create_dir_all(&manifest_dir).unwrap();
    write_empty_sibling_manifests(&manifest_dir);
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .unwrap();
    let mut user_models = vec![
        retired.clone(),
        json!({"id": "retained_checkpoint", "name": "Retained", "type": "image",
               "family": "flux", "paths": {"model": retained_path}}),
    ];
    // Stale user overrides of real built-in IDs must never return to the management catalog.
    user_models.extend(
        FORMER_SHIPPED_IMAGE_IDS
            .into_iter()
            .chain(RETIRED_CHROMA_AND_SENSENOVA_IDS)
            .map(|id| json!({"id": id, "type": "image"})),
    );
    std::fs::write(
        manifest_dir.join("user.models.jsonc"),
        json!({"schemaVersion": 1, "models": user_models}).to_string(),
    )
    .unwrap();
    let jobs_db_path = settings.jobs_db_path.clone();
    let (app, state) = create_app_with_state(settings).unwrap();
    let payload = json!({
        "model": model_id, "mode": "text_to_image", "prompt": "historical image",
        "modelManifestEntry": retired,
    });
    let original = state
        .jobs_store
        .create_job(crate::CreateJob {
            job_type: crate::JobType::ImageGenerate,
            project_id: None,
            project_name: None,
            payload: payload.as_object().unwrap().clone(),
            requested_gpu: "auto".into(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 0,
            initial_status: None,
            memory_warning: None,
        })
        .unwrap();
    // Re-create the saved completed record without running a retired provider.
    let connection = rusqlite::Connection::open(jobs_db_path).unwrap();
    assert_eq!(
        connection
            .execute(
                "update jobs set status = 'completed' where id = ?1",
                [&original.id]
            )
            .unwrap(),
        1
    );
    drop(connection);

    let (status, catalog) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{catalog}");
    let rows = catalog.as_array().unwrap();
    let cleanup = rows
        .iter()
        .find(|row| row["id"] == model_id)
        .unwrap_or_else(|| panic!("{model_id}: no cleanup row"));
    assert_eq!(cleanup["retiredCleanupOnly"], true);
    assert_eq!(cleanup["platformCleanupOnly"], true);
    assert_eq!(cleanup["catalogScope"], "user");
    assert_eq!(cleanup["installState"], "installed");
    assert_eq!(
        std::path::Path::new(cleanup["installedPath"].as_str().unwrap()),
        owned_path
    );
    assert_eq!(cleanup["removable"], true);
    assert_eq!(cleanup["usable"], false);
    assert_eq!(cleanup["downloadable"], false);
    assert_eq!(cleanup["capabilities"], json!([]));
    for field in [
        "downloads",
        "variants",
        "adapter",
        "baseModel",
        "memoryGuidance",
    ] {
        assert!(cleanup.get(field).is_none(), "{field}: {cleanup}");
    }
    for former_builtin in FORMER_SHIPPED_IMAGE_IDS
        .into_iter()
        .chain(RETIRED_CHROMA_AND_SENSENOVA_IDS)
    {
        assert!(
            !rows.iter().any(|row| row["id"] == former_builtin),
            "{former_builtin}"
        );
    }
    assert!(rows.iter().any(|row| row["id"] == "retained_checkpoint"));
    assert!(crate::models::model_catalog_snapshot(&state)
        .await
        .unwrap()
        .iter()
        .all(|row| row["id"] != model_id));

    let (status, registry) =
        request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert!(registry["targets"]
        .as_array()
        .unwrap()
        .iter()
        .all(|target| {
            target["id"] != model_id && target["baseModel"] != retired_family.base_model
        }));
    let (status, error) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/models/{model_id}/download"),
        json!({}),
    )
    .await;
    if alias_name.is_some() {
        assert_eq!(status, StatusCode::BAD_REQUEST, "{model_id}: {error}");
        assert_eq!(error["code"], "retired_model", "{model_id}: {error}");
    } else {
        assert_eq!(status, StatusCode::NOT_FOUND, "{model_id}: {error}");
    }
    let (status, error) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({"projectId":"project-1","model":model_id,"mode":"text_to_image","prompt":"new image","count":1}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "retired_model");

    let job_url = format!("/api/v1/jobs/{}", original.id);
    let (status, saved) = request(app.clone(), "GET", &job_url, Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(saved["payload"]["model"], model_id);
    assert_eq!(
        saved["exactReplay"],
        json!({"supported": false, "reason": "retired_model"})
    );
    for (operation, body) in [
        ("retry", json!({"payloadChanges": {}})),
        ("duplicate", json!({"payloadChanges": {}})),
        ("exact-replay", json!({})),
    ] {
        let (status, error) =
            request(app.clone(), "POST", &format!("{job_url}/{operation}"), body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
        assert_eq!(error["code"], "retired_model", "{operation}: {error}");
    }

    let (status, removal) = request(
        app.clone(),
        "DELETE",
        &format!("/api/v1/models/{model_id}?permanent=true"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{removal}");
    assert_eq!(removal["removedManifestEntry"], true);
    assert_eq!(removal["removedLocalArtifacts"], true);
    assert!(!owned_path.exists());
    assert_eq!(
        std::fs::read(retained_path.join("model.safetensors")).unwrap(),
        b"fixture"
    );
    let (status, catalog) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert!(catalog
        .as_array()
        .unwrap()
        .iter()
        .all(|row| row["id"] != model_id));
    let (status, saved) = request(app.clone(), "GET", &job_url, Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(saved["payload"]["model"], model_id);

    if let Some(name) = alias_name {
        for body in [
            json!({"repo": "owner/import-fixture", "family": "flux", "modelId": model_id}),
            json!({"repo": "owner/import-fixture", "family": "flux", "name": name}),
        ] {
            let (status, error) = request(app.clone(), "POST", "/api/v1/models/import", body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{model_id}: {error}");
            assert_eq!(error["code"], "retired_model", "{model_id}: {error}");
            assert_eq!(error["context"]["field"], "modelId");
            assert_eq!(error["context"]["identity"], model_id);
        }
    }
    let jobs = state.jobs_store.list_jobs(None, None, 10).unwrap();
    assert_eq!(jobs.len(), 1, "{model_id}: rejected actions added jobs");
    assert_eq!(jobs[0].id, original.id);
    assert!(!owned_path.exists());
}

#[tokio::test]
async fn retired_model_history_is_readable_but_cannot_be_replayed() {
    let directory = tempfile::tempdir().unwrap();
    let settings = test_settings(&directory);
    let jobs_db_path = settings.jobs_db_path.clone();
    let app = create_app(settings).unwrap();
    let (status, created) = request(
        app.clone(), "POST", "/api/v1/image/jobs",
        json!({"projectId":"project-1","mode":"text_to_image","prompt":"historical image","count":1}),
    ).await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    let id = created["id"].as_str().unwrap();
    let mut historical = created["payload"].clone();
    historical["model"] = json!("lens");
    let connection = rusqlite::Connection::open(jobs_db_path).unwrap();
    assert_eq!(
        connection
            .execute(
                "update jobs set payload_json = ?1, status = 'completed' where id = ?2",
                rusqlite::params![historical.to_string(), id],
            )
            .unwrap(),
        1
    );
    drop(connection);

    let (status, historical) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(historical["payload"]["model"], "lens");
    assert_eq!(
        historical["exactReplay"],
        json!({"supported": false, "reason": "retired_model"})
    );
    for (kind, payload) in [
        ("retry", json!({"payloadChanges":{}})),
        ("duplicate", json!({"payloadChanges":{}})),
        ("exact-replay", json!({})),
    ] {
        let (status, error) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{id}/{kind}"),
            payload,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{kind}: {error}");
        assert_eq!(error["code"], "retired_model", "{kind}: {error}");
    }
}

/// Legacy over-limit payloads stay inspectable, but replaying them would create new unbounded work.
/// Retry and duplicate therefore reject until the caller reduces `advanced.poses` to the current
/// product ceiling. This makes the compatibility policy executable instead of an incidental side
/// effect of which creation route happened to run.
#[tokio::test]
async fn legacy_over_limit_pose_job_is_readable_but_cannot_be_replayed() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let jobs_db_path = settings.jobs_db_path.clone();
    let app = create_app(settings).expect("app creates");
    let (status, created) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_image",
            "prompt": "legacy pose set",
            "count": 1,
            "advanced": { "poses": [{ "id": "pose-0", "keypoints": [] }] },
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    let job_id = created["id"].as_str().expect("job id");
    let mut legacy_payload = created["payload"]
        .as_object()
        .cloned()
        .expect("stored payload object");
    let legacy_poses: Vec<Value> = (0..=sceneworks_core::image_request::MAX_JOB_POSES)
        .map(|index| json!({ "id": format!("legacy-pose-{index}"), "keypoints": [] }))
        .collect();
    legacy_payload.insert("advanced".to_owned(), json!({ "poses": legacy_poses }));

    let connection = rusqlite::Connection::open(jobs_db_path).expect("jobs db opens");
    let updated = connection
        .execute(
            "update jobs set payload_json = ?1 where id = ?2",
            rusqlite::params![Value::Object(legacy_payload).to_string(), job_id],
        )
        .expect("legacy payload writes");
    assert_eq!(updated, 1);
    drop(connection);

    let (status, stored) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{job_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{stored}");
    assert_eq!(
        stored["payload"]["advanced"]["poses"]
            .as_array()
            .map(Vec::len),
        Some(65)
    );

    for operation in ["retry", "duplicate"] {
        let (status, error) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{operation}"),
            json!({ "payloadChanges": {} }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
        assert_eq!(
            error["detail"],
            "advanced.poses must contain at most 64 entries; each pose renders one image"
        );
    }

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(jobs.as_array().map(Vec::len), Some(1));
}

#[tokio::test]
async fn historical_convrot_retry_and_duplicate_refresh_only_verified_plan_precision() {
    use sceneworks_core::checkpoint_plan_store::{CheckpointPlanStore, CompiledCheckpointV1};
    use sceneworks_core::contracts::{JobType, WorkerCapability};
    use sceneworks_core::jobs_store::{CreateJob, RegisterWorker};
    use sceneworks_core::model_artifacts::portable_binding::{
        portable_file_ledger_sha256, PortableSourceClaim, PortableSourceProvenance,
    };

    let temp = tempfile::tempdir().unwrap();
    let mut settings = test_settings(&temp);
    settings.candle_required = true;
    let sources = settings.data_dir.join("models/incoming");
    std::fs::create_dir_all(&sources).unwrap();
    let file = sources.join("original.safetensors");
    let desc =
        br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64,"per_row":true}"#;
    let end = 262 + desc.len();
    let mut header = serde_json::to_vec(&json!({
        "model.diffusion_model.blocks.0.mod.lin": {"dtype":"BF16","shape":[1],"data_offsets":[0,2]},
        "model.diffusion_model.txtfusion.projector.weight": {"dtype":"F32","shape":[1,1],"data_offsets":[2,6]},
        "model.diffusion_model.blocks.0.attn.wq.weight": {"dtype":"I8","shape":[1,256],"data_offsets":[6,262]},
        "model.diffusion_model.blocks.0.attn.wq.comfy_quant": {"dtype":"U8","shape":[desc.len()],"data_offsets":[262,end]},
        "model.diffusion_model.blocks.0.attn.wq.weight_scale": {"dtype":"F32","shape":[1,1],"data_offsets":[end,end+4]},
    })).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    let changed_byte = bytes.len() + 6;
    bytes.extend([0; 262]);
    bytes.extend(desc);
    bytes.extend(1_f32.to_le_bytes());
    std::fs::write(&file, &bytes).unwrap();

    // Catalog backfill consumes an already verified stamp. Date this fixture's stamp outside
    // the racy write window without making the regression depend on filesystem timing.
    let store = CheckpointPlanStore::open(&settings.data_dir).with_clock_skew_nanos(5_000_000_000);
    let root = store.approve_root(&sources).unwrap();
    let original = store
        .compile_linked(&root.root_id, "original.safetensors")
        .unwrap();
    let manifest_dir = settings.config_dir.join("manifests");
    std::fs::create_dir_all(&manifest_dir).unwrap();
    std::fs::write(
        manifest_dir.join("builtin.models.jsonc"),
        r#"{"schemaVersion":1,"models":[]}"#,
    )
    .unwrap();
    write_empty_sibling_manifests(&manifest_dir);
    let id = "legacy_convrot";
    let write_manifest = |relative_path: &str, compiled: &CompiledCheckpointV1| {
        let entry = json!({
            "id": id, "name": "Legacy ConvRot", "type": "image", "family": "krea_2", "catalogScope": "user",
            "importSourceShape": "transformer_file", "importQuantFormat": "int8_tensorwise_per_row",
            "source": {"provider":"linked-library", "rootId":root.root_id, "relativePath":relative_path},
            "importPlan": {"checkpointId":compiled.checkpoint_id,"planId":compiled.plan.plan_id,
                "semanticDigest":compiled.record.plan.semantic_digest},
        });
        std::fs::write(
            manifest_dir.join("user.models.jsonc"),
            json!({"schemaVersion":1,"models":[entry]}).to_string(),
        )
        .unwrap();
        entry
    };
    let declared = write_manifest("original.safetensors", &original);
    let (app, state) = create_app_with_state(settings).unwrap();
    let current = crate::resolve_model_manifest_entry(&state, id)
        .await
        .unwrap();
    assert_eq!(current["importPlan"], declared["importPlan"]);
    assert_eq!(current["importQuantFormat"], "convrot_int8");
    let mut legacy = current.clone();
    legacy["importQuantFormat"] = declared["importQuantFormat"].clone();
    legacy.as_object_mut().unwrap().remove("sourcePrecision");
    let members = crate::portable_admission::capture_local_model_entry(
        &state,
        &current,
        "modelManifestEntry",
    )
    .unwrap();
    assert_eq!(members.len(), 1);
    let primary = &members[0];
    let claim = PortableSourceClaim::new(
        sceneworks_core::portable_sources::registered_digest_claim_id(
            "model-bytes",
            id,
            None,
            &portable_file_ledger_sha256(&primary.files).unwrap(),
        )
        .unwrap(),
        PortableSourceProvenance::OperatorOverride,
        primary.files.clone(),
    )
    .unwrap();
    state
        .jobs_store
        .register_worker_with_portable_sources(
            RegisterWorker {
                worker_id: "legacy-convrot-worker".into(),
                gpu_id: "cuda:0".into(),
                gpu_name: None,
                capabilities: vec![
                    WorkerCapability::Gpu,
                    WorkerCapability::ImageGenerate,
                    WorkerCapability::Unknown("candle".into()),
                ],
                loaded_models: Vec::new(),
                utilization: None,
            },
            Some("windows"),
            Some(&[claim]),
        )
        .unwrap();
    let (_, project) = create_project(app.clone(), &"Historical ConvRot replay").await;
    let project_id = project["id"].as_str().unwrap();
    let payload = json!({"projectId":project_id, "model":id, "mode":"text_to_image", "prompt":"a fox",
        "modelManifestEntry":legacy, "advanced":{"quant":"q4","steps":12},"variant":"q4"});
    let job = state
        .jobs_store
        .create_job(CreateJob {
            job_type: JobType::ImageGenerate,
            project_id: Some(project_id.to_owned()),
            project_name: None,
            payload: payload.as_object().unwrap().clone(),
            requested_gpu: "auto".into(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 0,
            initial_status: None,
            memory_warning: None,
        })
        .unwrap();
    assert!(state
        .jobs_store
        .portable_model_binding(&job.id)
        .unwrap()
        .is_none());

    for operation in ["retry", "duplicate"] {
        let (status, replay) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{}/{operation}", job.id),
            json!({"payloadChanges":{}}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{operation}: {replay}");
        let replay_id = replay["id"].as_str().unwrap();
        let row = state.jobs_store.get_job(replay_id).unwrap();
        assert_eq!(
            row.payload["modelManifestEntry"]["importPlan"],
            legacy["importPlan"]
        );
        assert_eq!(
            row.payload["modelManifestEntry"]["importQuantFormat"],
            "convrot_int8"
        );
        assert_eq!(row.payload["advanced"], json!({"steps":12}));
        assert!(row.payload["variant"].is_null());
        let binding = state
            .jobs_store
            .portable_model_binding(replay_id)
            .unwrap()
            .unwrap();
        let bound = &binding["routes"]["candle:windows"]["models"][0];
        assert_eq!(
            bound["checkpointPlan"]["semanticDigest"],
            original.record.plan.semantic_digest,
        );
        assert_eq!(bound["members"][0], serde_json::to_value(primary).unwrap());
    }

    let mut spoofed = job.payload.clone();
    spoofed.get_mut("modelManifestEntry").unwrap()["importQuantFormat"] = json!("fp8_e4m3_scalar");
    let error = crate::portable_admission::validate_historical_source_carrier(
        &state,
        &job.payload,
        &spoofed,
    )
    .await
    .unwrap_err();
    assert!(
        error
            .detail
            .contains("precision differs from the verified plan bytes"),
        "{}",
        error.detail
    );

    bytes[changed_byte] ^= 1;
    std::fs::write(&file, &bytes).unwrap();
    let (status, stale) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{}/retry", job.id),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{stale}");
    assert!(
        stale["detail"]
            .as_str()
            .unwrap()
            .contains("historical import bytes are invalid"),
        "{stale}"
    );

    std::fs::write(sources.join("replacement.safetensors"), bytes).unwrap();
    let replacement = store
        .compile_linked(&root.root_id, "replacement.safetensors")
        .unwrap();
    assert_ne!(
        replacement.record.plan.semantic_digest,
        original.record.plan.semantic_digest
    );
    write_manifest("replacement.safetensors", &replacement);
    let (status, stale) = request(
        app,
        "POST",
        &format!("/api/v1/jobs/{}/duplicate", job.id),
        json!({"payloadChanges":{}}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{stale}");
    assert!(
        stale["detail"]
            .as_str()
            .unwrap()
            .contains("differs from its original declaration"),
        "{stale}"
    );
}

#[tokio::test]
async fn imported_video_replay_refuses_same_catalog_id_rebound_before_enqueue() {
    use sceneworks_core::minimax_h3_import_fixture as fixture;
    let _env = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    let settings = test_settings(&temp);
    // E8/E9: use actual source bytes and capture the complete component closure BEFORE compile.
    // Retain the staging fixture's private source-library guard, including during API admission.
    let imported = fixture::stage_managed_minimax_h3_import(&settings.data_dir, "same-import-id");
    let store =
        sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(&settings.data_dir);
    let root = store
        .approve_root(&settings.data_dir.join("models/incoming"))
        .unwrap();
    let context = fixture::captured_component_context(&settings.data_dir, &imported.entry);
    let compiled = store
        .compile_linked_with_context(&root.root_id, "same-import-id", context)
        .unwrap();
    let checkpoint_id = &compiled.checkpoint_id;
    let current_plan = &compiled.plan;
    let mut model = imported.entry.clone();
    model.remove("paths");
    model.insert(
        "source".into(),
        json!({"provider":"linked-library",
        "rootId":root.root_id,"relativePath":"same-import-id"}),
    );
    model.insert(
        "importPlan".into(),
        json!({"checkpointId":checkpoint_id,
        "planId":current_plan.plan_id,"semanticDigest":compiled.record.plan.semantic_digest}),
    );
    let assembly = sceneworks_core::minimax_h3_import::MiniMaxH3ImportAssembly::from_declared_plan(
        current_plan,
        &model,
    )
    .unwrap();
    sceneworks_core::minimax_h3_import::stamp_imported_minimax_h3_entry(&mut model, &assembly);
    assert_h3_component_authority_required(&settings.data_dir, &model);
    let config = settings.config_dir.join("manifests");
    std::fs::create_dir_all(&config).unwrap();
    std::fs::write(
        config.join("builtin.models.jsonc"),
        json!({"schemaVersion":1,"models":[]}).to_string(),
    )
    .unwrap();
    write_empty_sibling_manifests(&config);
    std::fs::write(
        config.join("user.models.jsonc"),
        json!({"schemaVersion":1,"models":[model]}).to_string(),
    )
    .unwrap();
    let (app, state) = create_app_with_state(settings).unwrap();
    // Exercise the same canonical catalog and S11 provenance resolver as admission. An absent
    // fixture entry must not turn this plan-rebind test into an unrelated missing-checkpoint test.
    let entry = crate::resolve_model_manifest_entry(&state, "same-import-id")
        .await
        .unwrap();
    let provenance = sceneworks_core::model_artifacts::provenance::resolved_model_provenance(
        &state.settings.data_dir,
        entry.as_object().unwrap(),
    )
    .unwrap();
    let actual =
        crate::imported_reference_from_provenance(entry.as_object().unwrap(), provenance.as_ref())
            .expect("canonical imported fixture has a validated replay identity");
    assert_eq!(actual["checkpointId"], checkpoint_id.as_str());
    assert_eq!(actual["planId"], current_plan.plan_id);
    let mut expected = actual;
    expected["planId"] = json!(format!("checkpoint-plan-{}", "b".repeat(64)));
    let (status,error) = request(app.clone(),"POST","/api/v1/video/jobs",json!({
        "projectId":"p", "model":"same-import-id", "mode":"text_to_video", "prompt":"original weights only",
        "expectedImportedModelRef":expected
    })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("planId") && detail.contains("Reimport")),
        "{error}"
    );
    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(
        jobs.as_array().map(Vec::len),
        Some(0),
        "identity mismatch must not enqueue substituted weights"
    );
}

#[tokio::test]
async fn create_video_job_rejects_over_length_negative_prompt() {
    // sc-8884 (F-082): the negative-prompt cap is shared by the video validator too.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, error) = request(
        app,
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_video",
            "prompt": "a drone shot",
            "negativePrompt": "n".repeat(4001),
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(error["detail"]
        .as_str()
        .is_some_and(|detail| detail.contains("negativePrompt")));
}

/// Seed a minimal audio + non-audio manifest into a test config dir so
/// `resolve_model_manifest_entry` resolves a real `type: audio` entry for the audio route.
fn write_audio_manifest(config_dir: &std::path::Path) {
    std::fs::create_dir_all(config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "kokoro_82m",
              "name": "Kokoro 82M",
              "family": "kokoro",
              "type": "audio",
              "audio": {
                "voices": [{ "id": "af_heart", "language": "en-US" }, { "id": "bm_george", "language": "en-GB" }],
                "languages": ["en-US", "en-GB"],
                "sampleRates": [24000],
                "maxDurationSecs": 30
              },
              "downloads": [
                { "provider": "huggingface", "repo": "hexgrad/Kokoro-82M", "revision": "f3ff3571791e39611d31c381e3a41a3af07b4987", "files": ["config.json", "kokoro-v1_0.pth", "voices/*"] }
              ],
              "paths": { "model": "${HF_CACHE}/hexgrad/Kokoro-82M" },
              "ui": { "label": "Kokoro 82M" }
            },
            {
              "id": "moss_sfx_v2",
              "name": "MOSS SoundEffect v2 (SFX)",
              "family": "moss_soundeffect",
              "type": "audio",
              "audio": {
                "languages": ["en", "zh"],
                "sampleRates": [48000],
                "maxDurationSecs": 30
              },
              "downloads": [
                { "provider": "huggingface", "repo": "OpenMOSS-Team/MOSS-SoundEffect-v2.0", "revision": "e35df4d82fbe87fcd5d14e5d100e349c0c3c076d", "files": ["model_index.json"] }
              ],
              "paths": { "model": "${HF_CACHE}/OpenMOSS-Team/MOSS-SoundEffect-v2.0" },
              "ui": { "label": "MOSS SoundEffect v2" }
            },
            {
              "id": "acestep_v15_turbo",
              "name": "ACE-Step v1.5 XL Turbo (Music)",
              "family": "acestep",
              "type": "audio",
              "audio": {
                "languages": ["en", "zh"],
                "sampleRates": [48000],
                "maxDurationSecs": 600,
                "editModes": ["inpaint", "repaint", "extend"],
                "conditioning": ["AudioEdit"]
              },
              "downloads": [
                { "provider": "huggingface", "repo": "ACE-Step/acestep-v15-xl-turbo-diffusers", "revision": "200ba991ae448051e14b0183157e35c2d27c9fb0", "files": ["model_index.json"] }
              ],
              "paths": { "model": "${HF_CACHE}/ACE-Step/acestep-v15-xl-turbo-diffusers" },
              "ui": { "label": "ACE-Step v1.5 XL Turbo" }
            },
            {
              "id": "openvoice_v2",
              "name": "OpenVoice V2 (Voice Conversion)",
              "family": "openvoice",
              "type": "audio",
              "audio": {
                "sampleRates": [22050],
                "conditioning": ["ReferenceAudio"]
              },
              "downloads": [
                { "provider": "huggingface", "repo": "myshell-ai/OpenVoiceV2", "revision": "f36e7edfe1684461a8343844af60babc2efbb727", "files": ["converter/config.json", "converter/checkpoint.pth"] }
              ],
              "paths": { "model": "${HF_CACHE}/myshell-ai/OpenVoiceV2" },
              "ui": { "label": "OpenVoice V2" }
            },
            {
              "id": "moss_ttsd_v05",
              "name": "MOSS-TTSD v0.5 (Multi-Speaker Dialogue)",
              "family": "moss_ttsd",
              "type": "audio",
              "audio": {
                "languages": ["zh", "en"],
                "sampleRates": [24000],
                "maxDurationSecs": 300,
                "supportsMultiSpeaker": true,
                "maxSpeakers": 2,
                "supportsStreaming": false
              },
              "downloads": [
                { "provider": "huggingface", "repo": "OpenMOSS-Team/MOSS-TTSD-v0.5", "revision": "8527b9136b6afefe2252ae597cecea2e80e7ebeb", "files": ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"] },
                { "provider": "huggingface", "repo": "OpenMOSS-Team/XY_Tokenizer_TTSD_V0", "revision": "c83433728e698ed0698e88cb5096bc221fb8f8c5", "coRequisite": true, "files": ["xy_tokenizer.ckpt"] }
              ],
              "paths": { "model": "${HF_CACHE}/OpenMOSS-Team/MOSS-TTSD-v0.5" },
              "ui": { "label": "MOSS-TTSD v0.5 (Multi-Speaker)" }
            },
            {
              "id": "yue_en_cot",
              "name": "YuE English CoT",
              "family": "yue",
              "type": "audio",
              "audio": {
                "languages": ["en"], "sampleRates": [44100], "supportsGuidance": true,
                "supportsSegmentedLyrics": true, "supportsRepetitionPenalty": true
              },
              "downloads": [
                { "provider": "huggingface", "repo": "SceneWorks/yue-s1-7b-anneal-en-cot-candle", "revision": "5842b8bc97d2a6dddc427a444920050dd3860949", "variant": "q4", "default": true, "files": ["q4/*"] },
                { "provider": "huggingface", "repo": "SceneWorks/yue-s1-7b-anneal-en-cot-candle", "revision": "5842b8bc97d2a6dddc427a444920050dd3860949", "variant": "q8", "files": ["q8/*"] },
                { "provider": "huggingface", "repo": "SceneWorks/yue-s1-7b-anneal-en-cot-candle", "revision": "5842b8bc97d2a6dddc427a444920050dd3860949", "variant": "bf16", "files": ["bf16/*"] },
                { "provider": "huggingface", "repo": "SceneWorks/yue-s2-1b-general-candle", "revision": "3d6a71c7f2af1010983fc9da7bcaba528f083da6", "coRequisite": true, "componentId": "stage2", "variant": "q4", "subdir": "q4", "files": ["q4/*"] }
              ],
              "paths": { "model": "${HF_CACHE}/SceneWorks/yue-s1-7b-anneal-en-cot-candle" },
              "ui": { "label": "YuE English CoT" }
            },
            {
              "id": "yue_en_icl",
              "name": "YuE English ICL",
              "family": "yue",
              "type": "audio",
              "audio": {
                "languages": ["en"], "sampleRates": [44100], "conditioning": ["ReferenceAudio"],
                "supportsGuidance": true, "supportsSegmentedLyrics": true,
                "supportsRepetitionPenalty": true, "supportsReferenceRegion": true,
                "supportsOutputLimiter": true
              },
              "downloads": [
                { "provider": "huggingface", "repo": "SceneWorks/yue-s1-7b-anneal-en-icl-candle", "revision": "fc8cb3515e654d419c2831dcdaf931b61a050179", "variant": "q4", "default": true, "files": ["q4/*"] },
                { "provider": "huggingface", "repo": "SceneWorks/yue-s1-7b-anneal-en-icl-candle", "revision": "fc8cb3515e654d419c2831dcdaf931b61a050179", "variant": "q8", "files": ["q8/*"] },
                { "provider": "huggingface", "repo": "SceneWorks/yue-s1-7b-anneal-en-icl-candle", "revision": "fc8cb3515e654d419c2831dcdaf931b61a050179", "variant": "bf16", "files": ["bf16/*"] }
              ],
              "paths": { "model": "${HF_CACHE}/SceneWorks/yue-s1-7b-anneal-en-icl-candle" },
              "ui": { "label": "YuE English ICL" }
            },
            {
              "id": "not-audio-img",
              "name": "Not Audio",
              "family": "z_image",
              "type": "image",
              "capabilities": ["text_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/not-audio", "files": ["*.safetensors"] }
              ],
              "paths": {},
              "ui": { "label": "Not Audio" }
            }
          ]
        }
        "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
}

fn pinned_audio_fixture_metadata(
    selectors: &[String],
) -> Vec<sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile> {
    use sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile;
    let mut files = selectors
        .iter()
        .map(|selector| PortableArtifactFile {
            relative_path: std::path::PathBuf::from(selector.replace('*', "fixture")),
            size_bytes: 1,
            sha256: format!("sha256:{}", "a".repeat(64)),
        })
        .collect::<Vec<_>>();
    files.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
    files.dedup_by(|left, right| left.relative_path == right.relative_path);
    files
}

fn audio_fixture_app(temp_dir: &tempfile::TempDir) -> axum::Router {
    write_audio_manifest(&temp_dir.path().join("config/manifests"));
    let (app, state) =
        create_app_with_state(test_settings(temp_dir)).expect("audio fixture app creates");
    *state.test_hooks.pinned_metadata_override.lock() =
        Some(std::sync::Arc::new(|_, _, selectors| {
            pinned_audio_fixture_metadata(selectors)
        }));
    app
}

/// The audio job path (sc-13404): a well-formed `POST /api/v1/audio/jobs` maps the request into an
/// `audio_generate` job whose payload carries the audio knobs (voice / language / targetDurationSecs
/// / seed) verbatim and the resolved `type: audio` manifest entry — the audio twin of how the video
/// route injects `modelManifestEntry`.
#[tokio::test]
async fn create_audio_job_maps_request_to_audio_generate_payload() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Audio Project").await;
    let project_id = project["id"].as_str().expect("project id");

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "kokoro_82m",
            "prompt": "Hello from SceneWorks audio.",
            "voice": "bm_george",
            "language": "en-GB",
            "targetDurationSecs": 4.0,
            "seed": 7,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "audio_generate");
    let payload = &job["payload"];
    assert_eq!(payload["model"], "kokoro_82m");
    assert_eq!(payload["prompt"], "Hello from SceneWorks audio.");
    assert_eq!(payload["voice"], "bm_george");
    assert_eq!(payload["language"], "en-GB");
    assert_eq!(payload["targetDurationSecs"], 4.0);
    assert_eq!(payload["seed"], 7);
    // The resolved manifest entry must travel with the job (the worker resolves weights from it),
    // and it must be THIS model's `type: audio` entry — not `{}` (which would slip a non-audio job
    // through) — carrying the HF download repo the worker resolves the Kokoro snapshot from.
    let entry = &payload["modelManifestEntry"];
    assert_eq!(entry["id"], "kokoro_82m");
    assert_eq!(entry["type"], "audio");
    assert_eq!(entry["downloads"][0]["repo"], "hexgrad/Kokoro-82M");
    // requestedGpu is stripped from the payload (it rides the job envelope), mirroring the video route.
    assert!(payload.get("requestedGpu").is_none());
}

/// The multi-speaker path (MOSS-TTSD, sc-13676): a well-formed dialogue `POST /api/v1/audio/jobs`
/// carries the segmented `script` (each turn's text + speaker) through to the worker payload verbatim,
/// with an EMPTY prompt accepted (the script carries the text), and injects the resolved MOSS-TTSD
/// `type: audio` manifest entry so the worker resolves both the AR + codec snapshots.
#[tokio::test]
async fn create_audio_job_maps_the_multi_speaker_script() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Dialogue Project").await;
    let project_id = project["id"].as_str().expect("project id");

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "moss_ttsd_v05",
            // Empty prompt is accepted because a non-empty multi-speaker script carries the text.
            "prompt": "",
            "script": [
                { "text": "Hello, how are you today?", "speaker": "S1" },
                { "text": "I'm doing great, thanks for asking!", "speaker": "S2" },
            ],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "audio_generate");
    let payload = &job["payload"];
    assert_eq!(payload["model"], "moss_ttsd_v05");
    // The segmented dialogue travels verbatim to the worker as `script` (camelCase round-trip).
    let script = payload["script"]
        .as_array()
        .expect("script array in payload");
    assert_eq!(script.len(), 2);
    assert_eq!(script[0]["text"], "Hello, how are you today?");
    assert_eq!(script[0]["speaker"], "S1");
    assert_eq!(script[1]["speaker"], "S2");
    // The MOSS-TTSD manifest entry travels so the worker resolves the AR + codec co-requisite.
    let entry = &payload["modelManifestEntry"];
    assert_eq!(entry["id"], "moss_ttsd_v05");
    assert_eq!(entry["type"], "audio");
    assert_eq!(entry["audio"]["supportsMultiSpeaker"], true);
    assert_eq!(entry["audio"]["maxSpeakers"], 2);
}

/// A multi-speaker script naming >1 turn but with a whitespace-only prompt AND no script is still
/// rejected — the relaxed prompt guard only accepts an empty prompt when a real script is present.
#[tokio::test]
async fn create_audio_job_rejects_empty_prompt_and_empty_script() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Dialogue Project").await;
    let project_id = project["id"].as_str().expect("project id");

    // Empty prompt + empty script array → rejected (a script with no segments is not content).
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({ "projectId": project_id, "model": "moss_ttsd_v05", "prompt": "", "script": [] }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    // A script segment with empty text → rejected.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "moss_ttsd_v05",
            "prompt": "",
            "script": [{ "text": "   ", "speaker": "S1" }],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
}

/// The Sound FX path (MOSS-SoundEffect, sc-13409): a well-formed SFX `POST /api/v1/audio/jobs`
/// carries the diffusion sampling knobs (`guidance` = CFG scale, `steps`) through to the worker
/// payload verbatim alongside the shared audio knobs, and injects the resolved MOSS `type: audio`
/// manifest entry — so the worker can map guidance/steps onto the top-level GenerationRequest. No
/// voice is sent (MOSS advertises no voice surface).
#[tokio::test]
async fn create_audio_job_maps_sfx_sampling_knobs() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) = crate::tests::support::create_project(app.clone(), &"SFX Project").await;
    let project_id = project["id"].as_str().expect("project id");

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "moss_sfx_v2",
            "prompt": "a heavy wooden door creaking open",
            "language": "en",
            "targetDurationSecs": 3.0,
            "guidance": 6.5,
            "steps": 60,
            "seed": 11,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "audio_generate");
    let payload = &job["payload"];
    assert_eq!(payload["model"], "moss_sfx_v2");
    assert_eq!(payload["prompt"], "a heavy wooden door creaking open");
    assert_eq!(payload["language"], "en");
    assert_eq!(payload["targetDurationSecs"], 3.0);
    // The SFX sampling knobs ride through to the worker payload (which maps them onto the top-level
    // GenerationRequest's guidance/steps — not AudioParams).
    assert_eq!(payload["guidance"], 6.5);
    assert_eq!(payload["steps"], 60);
    assert_eq!(payload["seed"], 11);
    // No voice on an SFX request; the MOSS manifest entry travels for weight resolution.
    assert!(payload.get("voice").is_none());
    let entry = &payload["modelManifestEntry"];
    assert_eq!(entry["id"], "moss_sfx_v2");
    assert_eq!(entry["type"], "audio");
    assert_eq!(
        entry["downloads"][0]["repo"],
        "OpenMOSS-Team/MOSS-SoundEffect-v2.0"
    );
}

/// The Voice Clone path (OpenVoice V2 conversion chain, sc-13411 C4): a `POST /api/v1/audio/jobs` that
/// names a converter model + `referenceAudioAssetId` carries the reference + match strength through to
/// the worker payload AND injects a SECOND manifest entry — the base TTS model (`baseModelManifestEntry`)
/// — so the worker resolves both snapshots. The converter's own entry rides as `modelManifestEntry`.
#[tokio::test]
async fn create_audio_job_injects_base_model_entry_for_voice_clone() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Voice Clone Project").await;
    let project_id = project["id"].as_str().expect("project id");

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "openvoice_v2",
            "prompt": "Clone this into my reference voice.",
            "referenceAudioAssetId": "ref-voice-1",
            "matchStrength": 0.5,
            "seed": 3,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "audio_generate");
    let payload = &job["payload"];
    assert_eq!(payload["model"], "openvoice_v2");
    assert_eq!(payload["referenceAudioAssetId"], "ref-voice-1");
    assert_eq!(payload["matchStrength"], 0.5);
    // The selected converter's entry rides as modelManifestEntry (weights resolution).
    assert_eq!(payload["modelManifestEntry"]["id"], "openvoice_v2");
    assert_eq!(
        payload["modelManifestEntry"]["downloads"][0]["repo"],
        "myshell-ai/OpenVoiceV2"
    );
    // ...and the base TTS (Kokoro) entry is injected so the worker resolves the base generator too.
    let base = &payload["baseModelManifestEntry"];
    assert_eq!(base["id"], "kokoro_82m");
    assert_eq!(base["type"], "audio");
    assert_eq!(base["downloads"][0]["repo"], "hexgrad/Kokoro-82M");
}

/// A non-voice-clone audio job (no reference) carries NO `baseModelManifestEntry` — the base-model
/// resolution is scoped to the voice-clone path so ordinary Speech/SFX/Music jobs are untouched.
#[tokio::test]
async fn create_audio_job_omits_base_model_entry_without_a_reference() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Plain Audio Project").await;
    let project_id = project["id"].as_str().expect("project id");

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "kokoro_82m",
            "prompt": "Just plain speech.",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert!(job["payload"].get("baseModelManifestEntry").is_none());
}

/// The Voice Clone match-strength floor (sc-13411 C4): the API blanket-bounds `matchStrength` to
/// 0..=1 (the converter re-checks it), so an out-of-range value is a 400 rather than reaching the worker.
#[tokio::test]
async fn create_audio_job_rejects_out_of_range_match_strength() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Bad Strength Project").await;
    let project_id = project["id"].as_str().expect("project id");

    let (status, _body) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "openvoice_v2",
            "prompt": "over-driven strength",
            "referenceAudioAssetId": "ref-voice-1",
            "matchStrength": 1.5,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// The audio validator rejects out-of-blanket sampling knobs up front (sc-13409) — the API blanket
/// (guidance 0..=100, steps 1..=10000); the per-model range (MOSS: guidance 1..=20, steps ≤1000) is
/// the generator's own `validate` at generate time.
#[tokio::test]
async fn create_audio_job_rejects_nonsense_sampling_knobs() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) = crate::tests::support::create_project(app.clone(), &"SFX Project").await;
    let project_id = project["id"].as_str().expect("project id");

    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "moss_sfx_v2",
            "prompt": "thunder",
            "steps": 0,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["detail"]
        .as_str()
        .is_some_and(|detail| detail.contains("steps")));
}

/// The Music path (ACE-Step, sc-13410): a well-formed music `POST /api/v1/audio/jobs` carries the
/// describe-the-music sub-block (bpm / musicalKey / lyrics) + steps AND the extend/edit source band
/// (sourceAudioAssetId / editMode / editRegion* / editStrength) through to the worker payload verbatim,
/// alongside the resolved ACE-Step `type: audio` manifest entry — so the worker maps them onto
/// AudioParams + a Conditioning::AudioEdit.
#[tokio::test]
async fn create_audio_job_maps_music_and_edit_fields() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Music Project").await;
    let project_id = project["id"].as_str().expect("project id");

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "acestep_v15_turbo",
            "prompt": "gentle lofi piano loop",
            "language": "en",
            "targetDurationSecs": 8.0,
            "steps": 8,
            "bpm": 92.0,
            "musicalKey": "C minor",
            "lyrics": "[verse] la la la",
            "sourceAudioAssetId": "audio-src-1",
            "editMode": "extend",
            "editRegionEndSecs": 20.0,
            "editStrength": 0.5,
            "seed": 5,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "audio_generate");
    let payload = &job["payload"];
    assert_eq!(payload["model"], "acestep_v15_turbo");
    // Describe-the-music sub-block (rides AudioParams music fields).
    assert_eq!(payload["bpm"], 92.0);
    assert_eq!(payload["musicalKey"], "C minor");
    assert_eq!(payload["lyrics"], "[verse] la la la");
    assert_eq!(payload["steps"], 8);
    // Extend/edit source band (rides a Conditioning::AudioEdit).
    assert_eq!(payload["sourceAudioAssetId"], "audio-src-1");
    assert_eq!(payload["editMode"], "extend");
    assert_eq!(payload["editRegionEndSecs"], 20.0);
    assert_eq!(payload["editStrength"], 0.5);
    let entry = &payload["modelManifestEntry"];
    assert_eq!(entry["id"], "acestep_v15_turbo");
    assert_eq!(entry["type"], "audio");
    assert_eq!(
        entry["downloads"][0]["repo"],
        "ACE-Step/acestep-v15-xl-turbo-diffusers"
    );
}

/// A half-specified edit (a source track without an edit mode, or vice versa) is malformed — one names
/// WHAT to edit, the other HOW — so the validator rejects it up front rather than silently dropping the
/// edit (sc-13410).
#[tokio::test]
async fn create_audio_job_rejects_half_specified_edit() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Music Project").await;
    let project_id = project["id"].as_str().expect("project id");

    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "acestep_v15_turbo",
            "prompt": "gentle lofi piano loop",
            // A source with no editMode → rejected as a malformed pair.
            "sourceAudioAssetId": "audio-src-1",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["detail"]
        .as_str()
        .is_some_and(|detail| detail.contains("editMode")));
}

/// The Music validator sanity-bounds the describe-the-music + edit fields up front (sc-13410): a
/// non-positive BPM, an unknown edit mode, and a mis-ordered region are all 400s before the job is
/// enqueued (the per-model gate — mode ∈ advertised editModes, region inside the clip — is the
/// generator's own `validate`).
#[tokio::test]
async fn create_audio_job_rejects_nonsense_music_fields() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Music Project").await;
    let project_id = project["id"].as_str().expect("project id");

    // A non-positive BPM is rejected.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "acestep_v15_turbo",
            "prompt": "loop",
            "bpm": 0.0,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["detail"].as_str().is_some_and(|d| d.contains("bpm")));

    // An unknown edit mode token is rejected up front.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "acestep_v15_turbo",
            "prompt": "loop",
            "sourceAudioAssetId": "audio-src-1",
            "editMode": "morph",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["detail"]
        .as_str()
        .is_some_and(|d| d.contains("editMode")));

    // A region whose end is at/below its start is rejected.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "acestep_v15_turbo",
            "prompt": "loop",
            "sourceAudioAssetId": "audio-src-1",
            "editMode": "inpaint",
            "editRegionStartSecs": 5.0,
            "editRegionEndSecs": 2.0,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["detail"]
        .as_str()
        .is_some_and(|d| d.contains("editRegionEndSecs")));
}

/// The editMode token is case-insensitive at the API, matching the worker's own case handling
/// (`edit_mode.map(|m| m.to_lowercase())` at deserialize, then `parse_audio_edit_mode`). A mixed-case
/// KNOWN token (`"Extend"`) is accepted and forwarded verbatim (the worker lowercases it), while a
/// mixed-case UNKNOWN token (`"Morph"`) is still rejected — lowercasing widens casing, not the mode
/// set (sc-13410, worker-parity fix).
#[tokio::test]
async fn create_audio_job_accepts_case_insensitive_edit_mode() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Music Project").await;
    let project_id = project["id"].as_str().expect("project id");

    // A mixed-case KNOWN token is accepted (parity with the worker) and forwarded verbatim.
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "acestep_v15_turbo",
            "prompt": "gentle lofi piano loop",
            "sourceAudioAssetId": "audio-src-1",
            "editMode": "Extend",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["editMode"], "Extend");

    // A mixed-case UNKNOWN token is still rejected — casing widened, the mode set did not.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "acestep_v15_turbo",
            "prompt": "loop",
            "sourceAudioAssetId": "audio-src-1",
            "editMode": "Morph",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["detail"]
        .as_str()
        .is_some_and(|d| d.contains("editMode")));
}

/// The audio route is a door for `type: audio` models only: an image/video model posted here is
/// rejected up front rather than failing deep in the worker's audio lane (sc-13404).
#[tokio::test]
async fn create_audio_job_rejects_non_audio_model() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Audio Project").await;
    let project_id = project["id"].as_str().expect("project id");

    // A path-safe but non-audio model id resolves to a `type: image` entry → rejected.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "not-audio-img",
            "prompt": "this is not audio",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["detail"]
        .as_str()
        .is_some_and(|detail| detail.contains("audio")));

    // An unknown model resolves to `{}` (no type) and is rejected for the same reason.
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "definitely-not-real",
            "prompt": "hello",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// The audio validator bounds the script prompt exactly as the image/video validators do (sc-13404).
#[tokio::test]
async fn create_audio_job_rejects_empty_prompt() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Audio Project").await;
    let project_id = project["id"].as_str().expect("project id");

    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "kokoro_82m",
            "prompt": "   ",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["detail"]
        .as_str()
        .is_some_and(|detail| detail.contains("prompt")));
}

/// A project + app over the audio manifest (which carries `yue_en_cot` / `yue_en_icl`), for the
/// YuE job-surface tests (sc-19384).
async fn yue_audio_app() -> (tempfile::TempDir, axum::Router, String) {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = audio_fixture_app(&temp_dir);
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Song Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    (temp_dir, app, project_id)
}

/// The full YuE R5 control set (sc-19384): every knob a `POST /api/v1/audio/jobs` carries — genre
/// tags (prompt), lyrics, segments, per-segment token budget, repetition penalty, seed, guidance
/// on + scale, ICL mode + reference (single AND dual) + window, tier — reaches the worker payload
/// verbatim, with the model's manifest entry injected.
#[tokio::test]
async fn create_audio_job_maps_the_full_yue_control_set() {
    let (_temp_dir, app, project_id) = yue_audio_app().await;
    let lyrics = "[verse]\nwalking down the empty street\n[chorus]\nsing it loud";

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "yue_en_icl",
            "prompt": "uplifting pop female vocal airy",
            "lyrics": lyrics,
            "segments": 3,
            "maxNewTokensPerSegment": 1500,
            "repetitionPenalty": 1.25,
            "seed": 11,
            "guidanceEnabled": true,
            "guidance": 1.5,
            "iclMode": "dual",
            "iclVocalAssetId": "asset_vocal",
            "iclInstrumentalAssetId": "asset_inst",
            "iclStartSecs": 5.0,
            "iclEndSecs": 25.0,
            "quantTier": "q8",
            "outputLimiter": "rescale",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "audio_generate");
    let payload = &job["payload"];
    for (key, expected) in [
        ("model", json!("yue_en_icl")),
        ("prompt", json!("uplifting pop female vocal airy")),
        ("lyrics", json!(lyrics)),
        ("segments", json!(3)),
        ("maxNewTokensPerSegment", json!(1500)),
        ("repetitionPenalty", json!(1.25)),
        ("seed", json!(11)),
        ("guidanceEnabled", json!(true)),
        ("guidance", json!(1.5)),
        ("iclMode", json!("dual")),
        ("iclVocalAssetId", json!("asset_vocal")),
        ("iclInstrumentalAssetId", json!("asset_inst")),
        ("iclStartSecs", json!(5.0)),
        ("iclEndSecs", json!(25.0)),
        ("quantTier", json!("q8")),
        ("outputLimiter", json!("rescale")),
    ] {
        assert_eq!(
            payload[key], expected,
            "{key} must reach the worker payload"
        );
    }
    assert_eq!(payload["modelManifestEntry"]["id"], "yue_en_icl");

    // Single-track ICL and guidance OFF are accepted too.
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id,
            "model": "yue_en_icl",
            "prompt": "rock",
            "lyrics": lyrics,
            "guidanceEnabled": false,
            "iclMode": "single",
            "iclReferenceAssetId": "asset_mix",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["iclReferenceAssetId"], "asset_mix");
    assert_eq!(job["payload"]["guidanceEnabled"], false);

    for guidance in [0.0, 0.5, 1.0, 1.01] {
        let (status, job) = request(
            app.clone(),
            "POST",
            "/api/v1/audio/jobs",
            json!({
                "projectId": project_id, "model":"yue_en_cot", "prompt":"rock", "lyrics":lyrics,
                "guidanceEnabled":true, "guidance":guidance
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        assert!((job["payload"]["guidance"].as_f64().unwrap() - guidance).abs() < 1e-6);
    }

    // A CoT render with no reference is the plain lyrics2song path.
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({ "projectId": project_id, "model": "yue_en_cot", "prompt": "rock", "lyrics": lyrics }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");

    // An `_icl` checkpoint with NO reference is a plain prompt run (upstream allows it; epic R1).
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({ "projectId": project_id, "model": "yue_en_icl", "prompt": "rock", "lyrics": lyrics }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert!(job["payload"].get("iclMode").is_none());

    // A start with no end is accepted: the window ends at upstream's 30 s default (the worker
    // builds the 5–30 s region — asserted in the worker's from_payload test).
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({
            "projectId": project_id, "model": "yue_en_icl", "prompt": "rock", "lyrics": lyrics,
            "iclMode": "single", "iclReferenceAssetId": "a", "iclStartSecs": 5.0,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["iclStartSecs"], 5.0);
    assert!(job["payload"].get("iclEndSecs").is_none());
}

/// ICL modes are reachable only on an in-context-learning checkpoint (sc-19384): an ICL request to a
/// CoT model is a validation error (400), and so is an `_icl` checkpoint with no reference, a
/// half-specified mode, an unknown mode, and an ill-ordered window. The YuE-only knobs are refused
/// on a model that does not declare them, and the controls YuE does not read are refused on YuE.
#[tokio::test]
async fn create_audio_job_rejects_invalid_yue_requests() {
    let _env = isolate_hf_cache();
    let (_temp_dir, app, project_id) = yue_audio_app().await;
    let lyrics = "[verse]\nla la la";
    let cases: Vec<(&str, Value, &str)> = vec![
        (
            "ICL mode on a CoT checkpoint",
            json!({ "model": "yue_en_cot", "iclMode": "single", "iclReferenceAssetId": "a" }),
            "in-context-learning",
        ),
        (
            "ICL dual on a CoT checkpoint",
            json!({ "model": "yue_en_cot", "iclMode": "dual", "iclVocalAssetId": "v", "iclInstrumentalAssetId": "i" }),
            "in-context-learning",
        ),
        (
            "start at the default 30 s end with no explicit end",
            json!({ "model": "yue_en_icl", "iclMode": "single", "iclReferenceAssetId": "a", "iclStartSecs": 30.0 }),
            "iclEndSecs must be greater",
        ),
        (
            "dual mode missing the instrumental",
            json!({ "model": "yue_en_icl", "iclMode": "dual", "iclVocalAssetId": "v" }),
            "iclInstrumentalAssetId",
        ),
        (
            "single mode with a vocal id",
            json!({ "model": "yue_en_icl", "iclMode": "single", "iclReferenceAssetId": "a", "iclVocalAssetId": "v" }),
            "iclReferenceAssetId",
        ),
        (
            "unknown ICL mode",
            json!({ "model": "yue_en_icl", "iclMode": "triple", "iclReferenceAssetId": "a" }),
            "iclMode has an invalid value",
        ),
        (
            "ICL fields without a mode",
            json!({ "model": "yue_en_icl", "iclReferenceAssetId": "a" }),
            "need an iclMode",
        ),
        (
            "reversed time range",
            json!({ "model": "yue_en_icl", "iclMode": "single", "iclReferenceAssetId": "a", "iclStartSecs": 20.0, "iclEndSecs": 10.0 }),
            "iclEndSecs must be greater",
        ),
        (
            "negative start",
            json!({ "model": "yue_en_icl", "iclMode": "single", "iclReferenceAssetId": "a", "iclStartSecs": -1.0 }),
            "iclStartSecs must be between",
        ),
        (
            "window on a CoT checkpoint",
            json!({ "model": "yue_en_cot", "iclStartSecs": 0.0, "iclEndSecs": 10.0 }),
            "need an iclMode",
        ),
        (
            "zero segments",
            json!({ "model": "yue_en_cot", "segments": 0 }),
            "segments must be",
        ),
        (
            "zero token budget",
            json!({ "model": "yue_en_cot", "maxNewTokensPerSegment": 0 }),
            "maxNewTokensPerSegment must be",
        ),
        (
            // The stage-1 context is 16384 positions and each segment keeps `16384 - budget - 1`
            // for its prompt, so 16383 leaves none — refused here, not after the 7B load.
            "token budget leaving no stage-1 prompt room",
            json!({ "model": "yue_en_cot", "maxNewTokensPerSegment": 16383 }),
            "maxNewTokensPerSegment must be between 1 and 16382",
        ),
        (
            "non-positive repetition penalty",
            json!({ "model": "yue_en_cot", "repetitionPenalty": 0.0 }),
            "repetitionPenalty must be",
        ),
        (
            "guidance scale with guidance off",
            json!({ "model": "yue_en_cot", "guidanceEnabled": false, "guidance": 1.5 }),
            "guidanceEnabled is false",
        ),
        (
            "negative YuE guidance scale",
            json!({ "model": "yue_en_cot", "guidance": -0.5 }),
            "must be nonnegative",
        ),
        (
            "unknown tier",
            json!({ "model": "yue_en_cot", "quantTier": "q2" }),
            "quantTier has an invalid value",
        ),
        (
            "missing lyrics",
            json!({ "model": "yue_en_cot", "lyrics": null }),
            "lyrics are required",
        ),
        (
            "steps on YuE",
            json!({ "model": "yue_en_cot", "steps": 30 }),
            "steps is not a control",
        ),
        (
            "segments on a one-pass model",
            json!({ "model": "acestep_v15_turbo", "segments": 2 }),
            "does not render segmented lyrics",
        ),
        (
            "repetition penalty on a model without it",
            json!({ "model": "acestep_v15_turbo", "repetitionPenalty": 1.1 }),
            "does not take a repetitionPenalty",
        ),
        (
            "tier on an untiered model",
            json!({ "model": "acestep_v15_turbo", "quantTier": "q4" }),
            "does not ship a q4 tier",
        ),
        (
            "guidance switch on a non-song model",
            json!({ "model": "moss_sfx_v2", "guidanceEnabled": false }),
            "does not take guidanceEnabled",
        ),
        (
            "unknown output limiter",
            json!({ "model": "yue_en_cot", "outputLimiter": "normalize" }),
            "outputLimiter has an invalid value",
        ),
        (
            "output limiter on a non-song model",
            json!({ "model": "acestep_v15_turbo", "outputLimiter": "rescale" }),
            "does not take an outputLimiter",
        ),
    ];
    for (name, overrides, needle) in cases {
        let mut body = json!({ "projectId": project_id, "prompt": "pop", "lyrics": lyrics });
        for (key, value) in overrides.as_object().expect("override object") {
            body[key] = value.clone();
        }
        let (status, response) = request(app.clone(), "POST", "/api/v1/audio/jobs", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{name}: {response}");
        assert!(
            response["detail"]
                .as_str()
                .is_some_and(|detail| detail.contains(needle)),
            "{name}: expected a detail containing {needle:?}, got {response}"
        );
    }

    // The limiter gate is the limiter's own flag, not the segmented-lyrics one. Every SHIPPED
    // segmented YuE row declares `supportsOutputLimiter`, and the compiled registry owns those rows
    // (a config-dir copy cannot clear the flag), so the distinction is proven at the validator seam
    // the route calls: the registered yue_en_cot entry with only the limiter flag cleared.
    let mut segmented_without_limiter = Value::Object(
        sceneworks_core::builtin_manifests::builtin_model_entry("yue_en_cot")
            .expect("yue_en_cot is registered")
            .clone(),
    );
    assert_eq!(
        segmented_without_limiter["audio"]["supportsSegmentedLyrics"],
        true
    );
    segmented_without_limiter["audio"]["supportsOutputLimiter"] = json!(false);
    let request: crate::dto::AudioJobRequest = serde_json::from_value(json!({
        "projectId": project_id, "prompt": "pop", "lyrics": lyrics,
        "model": "yue_en_cot", "outputLimiter": "clamp"
    }))
    .expect("audio request parses");
    let error =
        crate::validators::validate_audio_job_for_model(&request, &segmented_without_limiter)
            .expect_err("output limiter on a segmented model without the limiter flag");
    assert!(
        error.detail.contains("does not take an outputLimiter"),
        "{}",
        error.detail
    );
}

// The queue-lifecycle tests below drive `POST /api/v1/jobs` — claim, cancel, retry,
// progress, clear, stale sweep. They need *a* GPU-routed claimable job and do not care
// which; they use `image_detail` (a real caller of this route — the web batch ops post it)
// rather than `image_generate`, which sc-12305 moved behind its typed route so the model's
// manifest entry is always resolved. The worker `capabilities` match by job type
// (`required_capability`), so the two move together.

#[tokio::test]
async fn worker_can_register_claim_and_complete_job_through_http() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "worker-1",
            &["gpu", "mlx", "image_detail"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (status, created) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "projectName": "Project 1",
            "payload": { "prompt": "mist over hills" },
            "requestedGpu": "auto"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);

    let (status, claimed) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-1", TestPortableRoute::MlxMacos),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(claimed["job"]["id"], created["id"]);
    assert_eq!(claimed["job"]["status"], "preparing");

    let job_id = created["id"].as_str().expect("job id is string");
    let claim = extract_attempt_claim(&claimed);
    let (status, completed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "completed",
                "stage": "completed",
                "progress": 1,
                "message": "Done",
                "workerId": "worker-1",
                "result": { "assetIds": ["asset-1"] }
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(completed["status"], "completed");
    assert_eq!(completed["result"], json!({ "assetIds": ["asset-1"] }));

    let (status, queue) = request(app, "GET", "/api/v1/queue", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(queue["counts"]["completed"], 1);
    assert_eq!(queue["workers"][0]["status"], "idle");
}

/// sc-13842: the audio streaming pump may have a Running progress POST already in flight when the
/// cancel watcher commits terminal Canceled. Hold that nonterminal report immediately before the
/// authoritative store transition, let Canceled win, then prove the delayed report receives 409
/// and cannot resurrect the terminal row.
#[tokio::test]
async fn in_flight_running_progress_cannot_resurrect_a_canceled_job() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, state) =
        create_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    let (status, created) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "payload": { "prompt": "streaming race" },
            "requestedGpu": "auto"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let job_id = created["id"].as_str().expect("job id").to_owned();
    let claim = claim_job_as_worker_on_route(
        &app,
        &job_id,
        "stream-worker",
        &["gpu", "mlx", "image_detail"],
        TestPortableRoute::MlxMacos,
    )
    .await;

    let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(2));
    *state.test_hooks.progress_before_accept_once.lock() = Some(barrier.clone());
    let progress_app = app.clone();
    let progress_job_id = job_id.clone();
    let progress_claim = claim.clone();
    let progress = tokio::spawn(async move {
        request(
            progress_app,
            "POST",
            &format!("/api/v1/jobs/{progress_job_id}/progress"),
            with_attempt_claim(
                json!({
                    "status": "running",
                    "stage": "generating",
                    "progress": 0.5,
                    "message": "Streaming audio…",
                    "workerId": "stream-worker"
                }),
                &progress_claim,
            ),
        )
        .await
    });

    barrier.wait().await;
    let (cancel_status, canceled) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "canceled",
                "stage": "canceled",
                "progress": 1,
                "message": "Canceled by user.",
                "workerId": "stream-worker"
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(cancel_status, StatusCode::OK);
    assert_eq!(canceled["status"], "canceled");
    barrier.wait().await;

    let (progress_status, _) = progress.await.expect("progress request joins");
    assert_eq!(
        progress_status,
        StatusCode::CONFLICT,
        "a nonterminal progress report accepted after cancellation must receive 409"
    );
    let (status, job) = request(app, "GET", &format!("/api/v1/jobs/{job_id}"), Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(job["status"], "canceled");
}

#[tokio::test]
async fn authenticated_lan_caller_cannot_mutate_an_unclaimed_job_without_worker_id() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let mut settings = test_settings(&temp_dir);
    settings.access_token = "secret-token".to_owned();
    let app = create_app(settings).expect("app creates");
    let auth = [("x-sceneworks-token", "secret-token")];
    let peer = "192.168.1.44:50123";

    let (status, created) = request_with_peer_headers(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "projectName": "Project 1",
            "payload": { "prompt": "mist" },
            "requestedGpu": "auto"
        }),
        peer,
        &auth,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let job_id = created["id"].as_str().expect("job id");

    let (status, rejected) = request_with_peer_headers(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1,
            "message": "ownerless completion"
        }),
        peer,
        &auth,
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert!(rejected["detail"]
        .as_str()
        .is_some_and(|detail| detail.contains("no longer owns")));

    let (status, unchanged) = request_with_peer_headers(
        app,
        "GET",
        &format!("/api/v1/jobs/{job_id}"),
        Value::Null,
        peer,
        &auth,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(unchanged["status"], "queued");
    assert!(unchanged["result"]
        .as_object()
        .is_some_and(serde_json::Map::is_empty));
}

#[tokio::test]
async fn progress_ticks_only_republish_queue_on_status_change() {
    // sc-4203 (F-API-5): a pure progress tick (status unchanged) must not trigger the
    // full queue-summary recompute + queue.updated broadcast; a status transition must.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, state) = create_app_with_state(test_settings(&temp_dir)).expect("app creates");

    request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "worker-1",
            &["gpu", "mlx", "image_detail"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    let (_, created) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "projectName": "Project 1",
            "payload": { "prompt": "mist" },
            "requestedGpu": "auto"
        }),
    )
    .await;
    let job_id = created["id"].as_str().expect("job id is string").to_owned();
    let (_, claimed) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-1", TestPortableRoute::MlxMacos),
    )
    .await;
    let claim = extract_attempt_claim(&claimed);
    // Move the job into `running` (a transition from `preparing`).
    request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({ "status": "running", "stage": "running", "progress": 0.2, "message": "step", "workerId": "worker-1" }),
            &claim,
        ),
    )
    .await;

    // Subscribe AFTER the transition so we only observe the next ticks' events.
    let mut events = state.events.subscribe();

    // A pure progress tick (running -> running): job.updated, but NOT queue.updated.
    request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({ "status": "running", "stage": "running", "progress": 0.6, "message": "step", "workerId": "worker-1" }),
            &claim,
        ),
    )
    .await;
    let tick_events = drain_event_names(&mut events).await;
    assert!(
        tick_events.iter().any(|name| name == "job.updated"),
        "a progress tick still emits job.updated: {tick_events:?}"
    );
    assert!(
        !tick_events.iter().any(|name| name == "queue.updated"),
        "a pure progress tick must not republish the queue: {tick_events:?}"
    );

    // A status transition (running -> completed) republishes the queue.
    request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({ "status": "completed", "stage": "completed", "progress": 1, "message": "done", "workerId": "worker-1" }),
            &claim,
        ),
    )
    .await;
    let done_events = drain_event_names(&mut events).await;
    assert!(
        done_events.iter().any(|name| name == "queue.updated"),
        "a status transition must republish the queue: {done_events:?}"
    );
}

/// sc-8953 follow-through (2026-10-27): the live `job.updated` payload for a NON-terminal
/// job drops `result.assets` (the accumulated normalized asset records — KBs each, one
/// per finished image) and keeps `assetIds`, so a 260-image batch's thousands of per-step
/// SSE ticks stop carrying the whole array into every WebView2 renderer's `JSON.parse`
/// (the cumulative multi-GB allocation churn that OOM-killed the renderer mid-batch,
/// Crashpad `0xE0000008`, daily since 2026-10-24). A TERMINAL event keeps the full
/// `assets` — the durable row's enrichment contract (`persist_reported_assets`) and the
/// frontend's pre-catalog fallback both need it. The frontend resolves job outputs
/// id-first (`jobResultAssets.js`), so a live event without the embedded records
/// renders identically.
#[tokio::test]
async fn live_job_events_drop_result_assets_on_running_ticks_but_not_terminal() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, state) = create_app_with_state(test_settings(&temp_dir)).expect("app creates");

    request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "worker-1",
            &["gpu", "mlx", "image_detail"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    let (_, created) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "projectName": "Project 1",
            "payload": { "prompt": "mist" },
            "requestedGpu": "auto"
        }),
    )
    .await;
    let job_id = created["id"].as_str().expect("job id is string").to_owned();
    let (_, claimed) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-1", TestPortableRoute::MlxMacos),
    )
    .await;
    let claim = extract_attempt_claim(&claimed);

    let mut events = state.events.subscribe();
    // A running tick whose result carries BOTH `assets` and `assetIds` (the worker's
    // accumulated fact set, post-enrichment shape): the EVENT must drop `assets`.
    request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "running",
                "stage": "running",
                "progress": 0.5,
                "message": "halfway",
                "workerId": "worker-1",
                "result": {
                    "assetIds": ["asset-1"],
                    "assets": [{ "id": "asset-1", "type": "image" }]
                }
            }),
            &claim,
        ),
    )
    .await;
    let tick = tokio::time::timeout(Duration::from_secs(1), events.next())
        .await
        .expect("running tick job.updated arrives")
        .expect("event stream remains open");
    assert_eq!(tick.event, "job.updated");
    let tick_job: serde_json::Value = serde_json::from_str(&tick.data).expect("tick event parses");
    let tick_result = tick_job
        .get("result")
        .and_then(serde_json::Value::as_object)
        .expect("tick event carries a result");
    assert!(
        !tick_result.contains_key("assets"),
        "a running tick's live payload must drop result.assets: {tick_result:?}"
    );
    assert!(
        tick_result.contains_key("assetIds"),
        "a running tick keeps the id list (the frontend resolves outputs id-first): {tick_result:?}"
    );

    // The terminal transition keeps the FULL assets on the event.
    request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "completed",
                "stage": "completed",
                "progress": 1,
                "message": "done",
                "workerId": "worker-1",
                "result": {
                    "assetIds": ["asset-1"],
                    "assets": [{ "id": "asset-1", "type": "image" }]
                }
            }),
            &claim,
        ),
    )
    .await;
    // The terminal transition keeps the FULL assets on its `job.updated` event. The
    // same request also republishes `queue.updated` (a status transition); skip any
    // interleaved events until the job event lands.
    let mut terminal = None;
    for _ in 0..4 {
        let event = tokio::time::timeout(Duration::from_secs(1), events.next())
            .await
            .expect("terminal events arrive")
            .expect("event stream remains open");
        if event.event == "job.updated" {
            terminal = Some(event);
            break;
        }
    }
    let terminal = terminal.expect("the terminal transition emits job.updated");
    let terminal_job: serde_json::Value =
        serde_json::from_str(&terminal.data).expect("terminal event parses");
    assert!(
        terminal_job
            .get("result")
            .and_then(|result| result.get("assets"))
            .is_some(),
        "a terminal event keeps the full result.assets (the durable row's enrichment contract)"
    );
}

#[tokio::test]
async fn cleared_terminal_noop_retry_is_owner_checked_and_emits_no_events() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, state) = create_app_with_state(test_settings(&temp_dir)).expect("app creates");

    request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "worker-1",
            &["gpu", "mlx", "image_detail"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    let (_, created) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "projectName": "Project 1",
            "payload": { "prompt": "mist" },
            "requestedGpu": "auto"
        }),
    )
    .await;
    let job_id = created["id"].as_str().expect("job id").to_owned();
    let (_, claimed) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-1", TestPortableRoute::MlxMacos),
    )
    .await;
    let claim = extract_attempt_claim(&claimed);
    let terminal_payload = with_attempt_claim(
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1,
            "message": "done",
            "result": {},
            "workerId": "worker-1"
        }),
        &claim,
    );
    let (status, completed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        terminal_payload.clone(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(completed["status"], "completed");
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/clear"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let mut events = state.events.subscribe();
    let (status, retry) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        terminal_payload,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(retry["status"], "completed");
    assert!(
        drain_event_names(&mut events).await.is_empty(),
        "an unapplied, unaugmented same-terminal retry must publish no event"
    );

    let (status, rejected) = request(
        app,
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "completed",
                "stage": "completed",
                "progress": 1,
                "message": "stale retry",
                "workerId": "worker-2"
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert!(rejected["detail"]
        .as_str()
        .is_some_and(|detail| detail.contains("no longer owns")));
    assert!(
        drain_event_names(&mut events).await.is_empty(),
        "an unauthorized same-terminal retry must publish no event"
    );
}

#[tokio::test]
async fn canceling_queued_job_finishes_without_worker_acknowledgement() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, created) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "projectName": "Project 1",
            "payload": { "prompt": "mist over hills" },
            "requestedGpu": "auto"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);

    let job_id = created["id"].as_str().expect("job id is string");
    let (status, canceled) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(canceled["status"], "canceled");
    assert_eq!(canceled["stage"], "canceled");
    assert_eq!(canceled["progress"], 1.0);
    assert_eq!(canceled["cancelRequested"], true);
    assert_eq!(canceled["message"], "Canceled before a worker started.");
    assert!(canceled["canceledAt"].is_string());
    assert!(canceled["completedAt"].is_string());
    assert_eq!(canceled["workerId"], Value::Null);

    let (status, queue) = request(app.clone(), "GET", "/api/v1/queue", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(queue["counts"]["canceled"], 1);
    assert_eq!(queue["counts"]["queued"], 0);

    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "worker-1",
            &["gpu", "mlx", "image_detail"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (status, claimed) = request(
        app,
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-1", TestPortableRoute::MlxMacos),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(claimed["job"], Value::Null);
}

#[tokio::test]
async fn clear_jobs_soft_hides_terminal_items_from_the_queue() {
    // sc-12231 / issue #1556: POST /api/v1/jobs/clear drops every terminal job from
    // the queue list + counts, returns the cleared ids, and leaves active jobs alone.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    // A queued job we cancel (terminal) + a queued job left active.
    let (_, terminal) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "projectName": "Project 1",
            "payload": { "prompt": "done" },
            "requestedGpu": "auto"
        }),
    )
    .await;
    let terminal_id = terminal["id"].as_str().expect("job id").to_owned();
    request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{terminal_id}/cancel"),
        Value::Null,
    )
    .await;

    let (_, active) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "projectName": "Project 1",
            "payload": { "prompt": "wait" },
            "requestedGpu": "auto"
        }),
    )
    .await;
    let active_id = active["id"].as_str().expect("job id").to_owned();

    // Both are listed before clearing.
    let (_, before) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(before.as_array().expect("jobs array").len(), 2);

    // Clear (empty body == all projects). Reports the one terminal job by id.
    let (status, cleared) = request(app.clone(), "POST", "/api/v1/jobs/clear", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(cleared["cleared"], 1);
    assert_eq!(cleared["clearedIds"], json!([terminal_id]));

    // The queue now lists only the still-active job.
    let (_, after) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    let ids: Vec<&str> = after
        .as_array()
        .expect("jobs array")
        .iter()
        .filter_map(|job| job["id"].as_str())
        .collect();
    assert_eq!(ids, vec![active_id.as_str()]);

    // Status counts drop the canceled job; the queued one remains.
    let (_, queue) = request(app, "GET", "/api/v1/queue", Value::Null).await;
    assert_eq!(queue["counts"]["canceled"], 0);
    assert_eq!(queue["counts"]["queued"], 1);
}

#[tokio::test]
async fn clear_jobs_scopes_to_the_requested_project() {
    // sc-12231: the clear honors the body's projectId so clearing one workspace's
    // completed items never touches another's.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let mut ids = Vec::new();
    for project in ["project-a", "project-b"] {
        let (_, job) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            json!({
                "type": "image_detail",
                "projectId": project,
                "projectName": project,
                "payload": { "prompt": "done" },
                "requestedGpu": "auto"
            }),
        )
        .await;
        let id = job["id"].as_str().expect("job id").to_owned();
        request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{id}/cancel"),
            Value::Null,
        )
        .await;
        ids.push(id);
    }

    // Clear only project-a.
    let (status, cleared) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/clear",
        json!({ "projectId": "project-a" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(cleared["clearedIds"], json!([ids[0]]));

    // project-a is empty; project-b's canceled job is untouched.
    let (_, a_jobs) = request(
        app.clone(),
        "GET",
        "/api/v1/jobs?projectId=project-a",
        Value::Null,
    )
    .await;
    assert!(a_jobs.as_array().expect("jobs array").is_empty());
    let (_, b_jobs) = request(app, "GET", "/api/v1/jobs?projectId=project-b", Value::Null).await;
    let b_ids: Vec<&str> = b_jobs
        .as_array()
        .expect("jobs array")
        .iter()
        .filter_map(|job| job["id"].as_str())
        .collect();
    assert_eq!(b_ids, vec![ids[1].as_str()]);
}

#[tokio::test]
async fn cancel_pending_jobs_cancels_every_queued_item_but_not_active_ones() {
    // sc-13448: POST /api/v1/jobs/cancel-pending flips every pending (queued) job to
    // terminal `canceled` in one call, returns the updated snapshots, and leaves a
    // worker-owned (active) job running.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    // Register a worker + create three jobs, then claim one so it is active.
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "worker-1",
            &["gpu", "mlx", "image_detail"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let mut ids = Vec::new();
    for prompt in ["one", "two", "three"] {
        let (_, job) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            json!({
                "type": "image_detail",
                "projectId": "project-1",
                "projectName": "Project 1",
                "payload": { "prompt": prompt },
                "requestedGpu": "auto"
            }),
        )
        .await;
        ids.push(job["id"].as_str().expect("job id").to_owned());
    }

    // Claim the oldest job — it becomes active (Preparing) and worker-owned.
    let (_, claimed) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-1", TestPortableRoute::MlxMacos),
    )
    .await;
    let active_id = claimed["job"]["id"]
        .as_str()
        .expect("claimed id")
        .to_owned();
    assert_eq!(claimed["job"]["status"], "preparing");

    // Cancel all pending (empty body == all projects). The two still-queued jobs are
    // canceled; the active job is not.
    let (status, canceled) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/cancel-pending",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(canceled["canceled"], 2);
    let canceled_jobs = canceled["jobs"].as_array().expect("jobs array");
    assert_eq!(canceled_jobs.len(), 2);
    for job in canceled_jobs {
        assert_eq!(job["status"], "canceled");
        assert_eq!(job["stage"], "canceled");
        assert_eq!(job["cancelRequested"], true);
        assert_eq!(job["message"], "Canceled before a worker started.");
        assert!(job["canceledAt"].is_string());
        assert_ne!(job["id"], json!(active_id));
    }

    // The active job is untouched: still preparing, no cancel requested.
    let (_, active) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{active_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(active["status"], "preparing");
    assert_eq!(active["cancelRequested"], false);

    // Status counts: two canceled, none queued, the active one still in flight.
    let (_, queue) = request(app.clone(), "GET", "/api/v1/queue", Value::Null).await;
    assert_eq!(queue["counts"]["canceled"], 2);
    assert_eq!(queue["counts"]["queued"], 0);

    // A second sweep cancels nothing — no pending jobs remain.
    let (status, again) = request(app, "POST", "/api/v1/jobs/cancel-pending", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(again["canceled"], 0);
}

#[tokio::test]
async fn cancel_jobs_cancels_exactly_the_listed_jobs_with_one_queue_publish() {
    // Image Studio's batch Stop: POST /api/v1/jobs/cancel with an explicit id list cancels
    // each listed job like the per-job route (queued -> canceled, worker-owned -> cancel
    // requested), leaves unlisted jobs alone, and refreshes the queue ONCE.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, state) = create_app_with_state(test_settings(&temp_dir)).expect("app creates");
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "worker-1",
            &["gpu", "mlx", "image_detail"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let mut ids = Vec::new();
    for prompt in ["one", "two", "three", "four"] {
        let (_, job) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            json!({
                "type": "image_detail",
                "projectId": "project-1",
                "projectName": "Project 1",
                "payload": { "prompt": prompt },
                "requestedGpu": "auto"
            }),
        )
        .await;
        ids.push(job["id"].as_str().expect("job id").to_owned());
    }
    let (_, claimed) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-1", TestPortableRoute::MlxMacos),
    )
    .await;
    let active_id = claimed["job"]["id"].as_str().expect("claimed").to_owned();
    assert_eq!(active_id, ids[0]);

    let mut events = state.events.subscribe();
    let (status, response) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/cancel",
        json!({ "jobIds": [ids[0], ids[1], "no-such-job", ids[2]] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["canceled"], 3);
    let jobs = response["jobs"].as_array().expect("jobs array");
    assert_eq!(
        jobs.iter().map(|job| job["id"].clone()).collect::<Vec<_>>(),
        vec![json!(ids[0]), json!(ids[1]), json!(ids[2])]
    );
    assert_eq!(jobs[0]["status"], "preparing");
    assert_eq!(jobs[0]["cancelRequested"], true);
    for job in &jobs[1..] {
        assert_eq!(job["status"], "canceled");
        assert_eq!(job["message"], "Canceled before a worker started.");
    }
    let names = drain_event_names(&mut events).await;
    assert_eq!(
        names.iter().filter(|name| *name == "job.updated").count(),
        3,
        "{names:?}"
    );
    assert_eq!(
        names.iter().filter(|name| *name == "queue.updated").count(),
        1,
        "one queue refresh for the whole batch: {names:?}"
    );

    let (_, untouched) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{}", ids[3]),
        Value::Null,
    )
    .await;
    assert_eq!(untouched["status"], "queued");
    assert_eq!(untouched["cancelRequested"], false);

    let too_many = (0..501)
        .map(|index| format!("job-{index}"))
        .collect::<Vec<_>>();
    let (status, _) = request(
        app,
        "POST",
        "/api/v1/jobs/cancel",
        json!({ "jobIds": too_many }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn prioritize_jobs_moves_selected_pending_work_ahead_for_the_next_claim() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "worker-priority",
            &["gpu", "mlx", "image_detail"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (_, first) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "payload": { "prompt": "first" },
            "requestedGpu": "auto"
        }),
    )
    .await;
    let (_, selected) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "payload": { "prompt": "selected" },
            "requestedGpu": "auto"
        }),
    )
    .await;

    let selected_id = selected["id"].as_str().expect("selected id");
    let (status, prioritized) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/prioritize",
        json!({ "jobIds": [selected_id] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(prioritized["prioritized"], 1);
    assert_eq!(prioritized["jobs"][0]["id"], selected["id"]);
    assert!(prioritized["jobs"][0]["queueRank"]
        .as_i64()
        .is_some_and(|rank| rank > 0));

    let (status, claimed) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-priority", TestPortableRoute::MlxMacos),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(claimed["job"]["id"], selected["id"]);
    let (_, first_after) = request(
        app,
        "GET",
        &format!("/api/v1/jobs/{}", first["id"].as_str().expect("first id")),
        Value::Null,
    )
    .await;
    assert_eq!(first_after["status"], "queued");
}

#[tokio::test]
async fn image_editor_queue_priority_applies_to_raw_and_typed_image_jobs() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let raw = json!({
        "type": "image_detail",
        "projectId": "project-1",
        "payload": { "prompt": "detail" },
        "requestedGpu": "auto"
    });
    let edit = json!({
        "projectId": "project-1",
        "mode": "edit_image",
        "prompt": "make it dusk",
        "sourceAssetId": "asset-1"
    });

    let mut last_rank = 0;
    for (path, body) in [("/api/v1/jobs", raw), ("/api/v1/image/jobs", edit)] {
        let (status, regular) = request(app.clone(), "POST", path, body.clone()).await;
        assert_eq!(status, StatusCode::CREATED, "{regular}");
        assert_eq!(regular["queueRank"], 0);

        let mut body = body;
        body["fromImageEditor"] = json!(true);
        let (status, editor) = request(app.clone(), "POST", path, body).await;
        assert_eq!(status, StatusCode::CREATED, "{editor}");
        let rank = editor["queueRank"].as_i64().expect("editor queue rank");
        assert!(rank > last_rank, "{editor}");
        assert!(editor["payload"].get("fromImageEditor").is_none());
        last_rank = rank;
    }
}

#[tokio::test]
async fn clear_single_job_soft_hides_only_that_terminal_job() {
    // sc-12231 / issue #1556: POST /api/v1/jobs/:id/clear (the per-card ×) drops one
    // terminal job from the queue and leaves its siblings alone.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    // Two queued jobs; cancel one so it is terminal, leave the other active.
    let mut ids = Vec::new();
    for prompt in ["done", "wait"] {
        let (_, job) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            json!({
                "type": "image_detail",
                "projectId": "project-1",
                "projectName": "Project 1",
                "payload": { "prompt": prompt },
                "requestedGpu": "auto"
            }),
        )
        .await;
        ids.push(job["id"].as_str().expect("job id").to_owned());
    }
    let (terminal_id, active_id) = (ids[0].clone(), ids[1].clone());
    request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{terminal_id}/cancel"),
        Value::Null,
    )
    .await;

    // Clear just the terminal one.
    let (status, cleared) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{terminal_id}/clear"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(cleared["id"], terminal_id);

    // Only the still-active job remains in the queue.
    let (_, after) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    let remaining: Vec<&str> = after
        .as_array()
        .expect("jobs array")
        .iter()
        .filter_map(|job| job["id"].as_str())
        .collect();
    assert_eq!(remaining, vec![active_id.as_str()]);
}

#[tokio::test]
async fn clear_publishes_a_live_tombstone_and_retains_it_for_reconnect() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, state) = create_app_with_state(test_settings(&temp_dir)).expect("app creates");
    let (_, job) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "projectName": "Project 1",
            "payload": { "prompt": "done" },
            "requestedGpu": "auto"
        }),
    )
    .await;
    let job_id = job["id"].as_str().expect("job id").to_owned();
    request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;

    let mut events = state.events.subscribe();
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/clear"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let names = drain_event_names(&mut events).await;
    assert!(
        names.iter().any(|name| name == "jobs.cleared"),
        "connected peers need an explicit clear tombstone: {names:?}"
    );

    let (status, ticket) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/events/ticket",
        json!({ "knownTerminalJobIds": [job_id] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let ticket = ticket["ticket"].as_str().expect("event ticket");
    let (status, reconnect) =
        request_sse_prefix(app, &format!("/api/v1/jobs/events?ticket={ticket}"), 3).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        reconnect[1].1["jobs"]
            .as_array()
            .expect("snapshot jobs")
            .iter()
            .all(|job| job["id"] != json!(job_id)),
        "a requested soft-hidden row must not be composed back into the snapshot"
    );
    assert!(
        reconnect[1].1["clearedJobIds"]
            .as_array()
            .expect("clear tombstones array")
            .iter()
            .any(|id| id == &json!(job_id)),
        "a peer reconnecting after the live event must receive the persistent tombstone"
    );
}

#[tokio::test]
async fn clear_single_job_rejects_a_non_terminal_job() {
    // sc-12231: clearing an active (queued) job is a 400 — the × only appears on
    // terminal cards, and the server refuses to soft-hide a live job.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (_, job) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_detail",
            "projectId": "project-1",
            "projectName": "Project 1",
            "payload": { "prompt": "wait" },
            "requestedGpu": "auto"
        }),
    )
    .await;
    let job_id = job["id"].as_str().expect("job id").to_owned();

    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/clear"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // The job is untouched — still listed.
    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(jobs.as_array().expect("jobs array").len(), 1);
}

#[tokio::test]
async fn image_job_route_threads_upscale_contract_when_enabled() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "z_image_turbo",
              "name": "Z-Image-Turbo",
              "family": "z-image",
              "type": "image",
              "adapter": "z_image_diffusers",
              "capabilities": ["text_to_image"],
              "downloads": [],
              "paths": {},
              "resources": {
                "imageUpscalers": {
                  "real-esrgan": {
                    "x2": { "repo": "nateraw/real-esrgan", "file": "RealESRGAN_x2plus.pth" },
                    "x4": { "repo": "nateraw/real-esrgan", "file": "RealESRGAN_x4plus.pth" }
                  }
                }
              },
              "defaults": {},
              "limits": {},
              "loraCompatibility": { "families": [], "types": [] },
              "ui": {}
            }
          ]
        }
        "#,
    )
    .expect("builtin models writes");
    use_shipped_default_image_package(&config_dir, "z_image_turbo");
    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");

    let base_request = json!({
        "projectId": "project-1",
        "mode": "text_to_image",
        "prompt": "mist over hills",
        "count": 1,
        "seed": 123
    });
    let (status, base_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        base_request.clone(),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert!(base_job["payload"].get("upscale").is_none());
    // By design the job carries the REGISTERED z_image_turbo row, and that compiled row declares no
    // `resources` block: the config-dir copy's invented `imageUpscalers` cannot reach the payload.
    // The shipped Real-ESRGAN weights are declared by the registered `real_esrgan` utility row,
    // which the worker resolves from its install (`upscale_jobs::manifest_onnx_resource` falls back
    // to that install when the generation entry carries no resource). The contract this route owns,
    // threading `upscale` only when enabled and validating its factor, is asserted below.
    assert!(
        base_job["payload"]["modelManifestEntry"]
            .get("resources")
            .is_none(),
        "{base_job}"
    );
    assert!(
        sceneworks_core::builtin_manifests::builtin_model_entry("real_esrgan")
            .and_then(|entry| entry.get("resources"))
            .and_then(|resources| resources.pointer("/imageUpscalers/real-esrgan/x4/file"))
            .is_some_and(|file| file == "RealESRGAN_x4plus.pth")
    );

    let mut disabled_request = base_request.clone();
    disabled_request["upscale"] = json!({ "enabled": false, "factor": 4, "engine": "real-esrgan" });
    let (status, disabled_job) =
        request(app.clone(), "POST", "/api/v1/image/jobs", disabled_request).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(disabled_job["payload"], base_job["payload"]);

    let mut enabled_request = base_request;
    enabled_request["upscale"] = json!({ "enabled": true, "factor": 4, "engine": "real-esrgan" });
    let (status, enabled_job) =
        request(app.clone(), "POST", "/api/v1/image/jobs", enabled_request).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(
        enabled_job["payload"]["upscale"],
        json!({ "enabled": true, "factor": 4, "engine": "real-esrgan" })
    );

    let (status, error) = request(
        app,
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_image",
            "prompt": "mist over hills",
            "count": 1,
            "seed": 123,
            "upscale": { "enabled": true, "factor": 3, "engine": "real-esrgan" }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(error["code"], "invalid_generation_option");
    assert_eq!(error["field"], "upscale.factor");
}

#[tokio::test]
async fn flux3_owned_reference_jobs_preserve_order_duplicates_and_optional_size_through_duplicate()
{
    let _hf = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().unwrap();
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).unwrap();
    let models = [("flux3_klein", "black-forest-labs/flux-3-image-klein", "8454017f9ebaada30c998fccd9f67a80c7580f68", 16, 0.0),
        ("flux3_klein_base", "black-forest-labs/flux-3-image-klein-base", "1469d27cfb9bb1bd81d3a93f5a023b39dbf136e4", 50, 3.5)]
        .into_iter().map(|(id,repo,revision,steps,guidance)| json!({
            "id":id,"name":id,"family":"flux3","type":"image","adapter":"mlx_flux3",
            "capabilities":["text_to_image","edit_image","image_to_image","character_image"],
            "downloads":[{"provider":"huggingface","repo":repo,"revision":revision,"variant":"bf16","files":[],"default":true,"estimatedSizeBytes":1024}],
            "paths":{},"defaults":{"steps":steps,"guidanceScale":guidance,"resolution":"1024x1024","count":1},
            "limits":{"minDimension":64,"maxDimension":4096,"requiresDimensionsMultipleOf":16,"maxReferenceAssets":10},
            "ui":{"label":id}
        })).collect::<Vec<_>>();
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        serde_json::to_vec(&json!({"schemaVersion":1,"models":models})).unwrap(),
    )
    .unwrap();
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        br#"{"schemaVersion":1,"models":[]}"#,
    )
    .unwrap();
    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).unwrap();
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"FLUX3 references").await;
    let project_id = project["id"].as_str().unwrap();
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
        83,
        67,
        image::Rgba([201, 77, 13, 128]),
    ))
    .write_to(&mut png, image::ImageFormat::Png)
    .unwrap();
    let png = png.into_inner();
    let mut ids = Vec::new();
    for name in ["first.png", "second.png"] {
        let (status, asset) = request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{project_id}/assets"),
            name,
            "image/png",
            &png,
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{asset}");
        ids.push(asset["id"].as_str().unwrap().to_owned());
    }
    let (_, foreign) =
        crate::tests::support::create_project(app.clone(), &"Other references").await;
    let (_, foreign_asset) = request_multipart_upload(
        app.clone(),
        &format!(
            "/api/v1/projects/{}/assets",
            foreign["id"].as_str().unwrap()
        ),
        "foreign.png",
        "image/png",
        &png,
    )
    .await;
    for model in ["flux3_klein", "flux3_klein_base"] {
        let body = |extra: Value| {
            let mut value=json!({"projectId":project_id,"model":model,"mode":"edit_image","prompt":"change the sky","count":1,"referenceAssetIds":[ids[0],ids[1],ids[0]],"advanced":{"flux3_reference_ids":["slot-a","slot-b","slot-c"],"flux3_layout":{"version":1,"boxes":[{"id":"remove","desc":"remove cat","from":"ref_image_0","reference_id":"slot-c","src_bbox":[0.123456789012345,0.2,0.7,0.8],"tgt_bbox":null}]}}}).as_object().unwrap().clone();
            value.extend(extra.as_object().unwrap().clone());
            Value::Object(value)
        };
        for sides in [
            json!({}),
            json!({"width":1024}),
            json!({"height":64}),
            json!({"width":1024,"height":80}),
            json!({"width":48,"height":64}),
            json!({"width":16,"height":64}),
        ] {
            let (status, job) = request(
                app.clone(),
                "POST",
                "/api/v1/image/jobs",
                body(sides.clone()),
            )
            .await;
            assert_eq!(status, StatusCode::CREATED, "{model}: {job}");
            assert_eq!(
                job["payload"]["referenceAssetIds"],
                json!([ids[0], ids[1], ids[0]])
            );
            assert_eq!(job["payload"].get("width"), sides.get("width"));
            assert_eq!(job["payload"].get("height"), sides.get("height"));
            let authored = &job["payload"]["advanced"];
            assert_eq!(
                authored["flux3_reference_ids"],
                json!(["slot-a", "slot-b", "slot-c"])
            );
            assert_eq!(
                authored["flux3_layout"]["boxes"][0]["src_bbox"][0],
                json!(0.123456789012345)
            );
            assert!(authored["flux3_layout"]["boxes"][0]["tgt_bbox"].is_null());
            assert_eq!(
                authored["flux3_layout"]["boxes"][0]["reference_id"],
                "slot-c"
            );
            for action in ["duplicate", "retry"] {
                let route = format!("/api/v1/jobs/{}/{action}", job["id"].as_str().unwrap());
                let (status, replay) =
                    request(app.clone(), "POST", &route, json!({"payloadChanges":{}})).await;
                assert_eq!(status, StatusCode::CREATED, "{action}: {replay}");
                assert_eq!(replay["payload"].get("width"), sides.get("width"));
                assert_eq!(replay["payload"].get("height"), sides.get("height"));
                assert_eq!(&replay["payload"]["advanced"], authored);
                assert_eq!(
                    replay["payload"]["referenceAssetIds"],
                    job["payload"]["referenceAssetIds"]
                );
                for patch in [
                    json!({"projectId":foreign["id"]}),
                    json!({"referenceAssetIds":[foreign_asset["id"]]}),
                    json!({"referenceAssetIds":[ids[0],null]}),
                    json!({"referenceAssetIds":vec![ids[0].clone();11]}),
                ] {
                    let (status, error) =
                        request(app.clone(), "POST", &route, json!({"payloadChanges":patch})).await;
                    assert_eq!(status, StatusCode::BAD_REQUEST, "{action}: {error}");
                }
            }
        }
        let (status, ten) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            body(json!({"referenceAssetIds":vec![ids[0].clone();10],"advanced":{}})),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{ten}");
        assert_eq!(
            ten["payload"]["referenceAssetIds"]
                .as_array()
                .unwrap()
                .len(),
            10
        );
        for invalid in [
            json!({"referenceAssetIds":vec![ids[0].clone();11]}),
            json!({"referenceAssetIds":[foreign_asset["id"]]}),
            json!({"referenceAssetIds":["missing-owned-image"]}),
            json!({"strength":1.0}),
            json!({"advanced":{"referenceStrength":1.0}}),
            json!({"advanced":{"flux3_layout":{"version":1,"boxes":[{"id":"bad","bbox":[0,0,0,1]}]}}}),
            json!({"advanced":{"flux3_layout":{"version":1,"boxes":[{"id":"bad","from":"ref_image_3","src_bbox":[0,0,1,1],"tgt_bbox":null}]}}}),
            json!({"advanced":{"flux3_reference_ids":["duplicate","duplicate","third"]}}),
        ] {
            let (status, error) =
                request(app.clone(), "POST", "/api/v1/image/jobs", body(invalid)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{model}: {error}");
        }
        // These must survive the public DTO and reach family validation, including snake-case
        // IP-Adapter scale. A pure parser test cannot catch serde silently dropping a carrier.
        for carrier in [
            "strength",
            "referenceStrength",
            "denoisingStrength",
            "imageStrength",
            "ip_adapter_scale",
            "ipAdapterScale",
        ] {
            let mut extra = serde_json::Map::new();
            extra.insert(carrier.to_owned(), json!(1.0));
            let (status, error) = request(
                app.clone(),
                "POST",
                "/api/v1/image/jobs",
                body(Value::Object(extra)),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{model}/{carrier}: {error}"
            );
            assert!(
                error["detail"]
                    .as_str()
                    .is_some_and(|detail| detail.contains(carrier)),
                "{carrier}: {error}"
            );
        }
        let (status, plain) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            body(json!({"mode":"text_to_image","referenceAssetIds":[],"advanced":{}})),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{plain}");
        assert_eq!(plain["payload"]["width"], 1024);
        assert_eq!(plain["payload"]["height"], 1024);
    }
}

#[tokio::test]
async fn image_job_route_threads_reference_asset_ids() {
    // sc-6358 / sc-6107 regression guard: the multi-reference edit picker sends a top-level
    // `referenceAssetIds` array. The typed ImageJobRequest must carry the plural list through to the
    // job payload — without the field, serde drops the unknown key on deserialize and `to_json_object`
    // never forwards it, so the worker's `flux2_edit_reference_ids` never sees the references and the
    // FLUX.2 multi-reference edit silently no-ops (the original sc-6211 defect).
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, edit_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "edit_image",
            "prompt": "in the style of the references",
            "sourceAssetId": "work-scratch",
            "referenceAssetIds": ["work-scratch", "ref-a", "ref-b"],
            "seed": 7
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(edit_job["type"], "image_edit");
    assert_eq!(
        edit_job["payload"]["referenceAssetIds"],
        json!(["work-scratch", "ref-a", "ref-b"])
    );

    // A request that doesn't send the list still serializes a present (empty) array — the worker's
    // `string_list` treats missing/empty identically, so this never surprises a single-reference edit.
    let (status, plain_job) = request(
        app,
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "edit_image",
            "prompt": "make it dusk",
            "sourceAssetId": "asset-1"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(plain_job["payload"]["referenceAssetIds"], json!([]));
}

#[tokio::test]
async fn ideogram_plain_text_job_returns_immediately_in_pending_caption() {
    // sc-9120: a direct/headless plain-text Ideogram 4 job returns 201 IMMEDIATELY in the non-claimable
    // `pending_caption` status — the POST no longer waits on the magic-prompt expansion at all. A
    // background watcher then runs the same separate expansion the web runs, rewrites the prompt to the
    // rich JSON caption, and promotes the job to `queued`, so the worker only ever sees it once queued.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    // The POST is NOT spawned/awaited concurrently — it must return on its own, promptly.
    let (status, image_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_image",
            "prompt": "a red fox in a snowy forest",
            "model": "ideogram_4",
            "count": 1,
            "seed": 7
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(image_job["type"], "image_generate");
    assert_eq!(
        image_job["status"], "pending_caption",
        "the POST must return immediately in pending_caption, not wait on the caption"
    );
    // Still the ORIGINAL prompt at this point — the rewrite happens on the async promotion.
    assert_eq!(
        image_job["payload"]["prompt"],
        "a red fox in a snowy forest"
    );
    let image_job_id = image_job["id"].as_str().expect("job id").to_owned();

    // The background watcher enqueues the magic-prompt expansion carrying the plain prompt, the
    // magic_prompt task, and the derived aspect ratio.
    let refine_id = wait_for_prompt_refine_job(&app).await;
    let (status, refine_job) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{refine_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(refine_job["type"], "prompt_refine");
    assert_eq!(refine_job["payload"]["task"], "magic_prompt");
    assert_eq!(
        refine_job["payload"]["prompt"],
        "a red fox in a snowy forest"
    );
    assert_eq!(refine_job["payload"]["aspectRatio"], "1:1");

    // Complete the expansion with a rich caption through a real worker claim.
    let caption = r#"{"high_level_description": "a red fox", "compositional_deconstruction": {"background": "a snowy forest at golden hour", "elements": []}}"#;
    complete_prompt_refine_job(&app, &refine_id, json!({ "refinedPrompt": caption })).await;

    // The watcher now promotes the image job to `queued` with the rich caption as its prompt.
    let promoted = wait_for_job_out_of_pending_caption(&app, &image_job_id).await;
    assert_eq!(promoted["status"], "queued");
    assert_eq!(promoted["payload"]["model"], "ideogram_4");
    assert_eq!(promoted["payload"]["prompt"], caption);
}

#[tokio::test]
async fn ideogram_plain_text_job_degrades_to_original_prompt_when_expansion_fails() {
    // sc-9120 graceful degradation: if the magic_prompt expansion fails (e.g. the refiner is not
    // staged), the background watcher still promotes the image job to `queued` with the ORIGINAL prompt
    // — the worker's format-guard + placeholder reseed net (sc-6501) remains the fallback, so the job
    // is never stranded in pending_caption and a render is always produced.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, image_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_image",
            "prompt": "a red fox in a snowy forest",
            "model": "ideogram_4",
            "seed": 7
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(image_job["status"], "pending_caption");
    let image_job_id = image_job["id"].as_str().expect("job id").to_owned();

    let refine_id = wait_for_prompt_refine_job(&app).await;
    const WORKER_ID: &str = "test-prompt-refine-worker";
    let claim = claim_job_as_worker_on_route(
        &app,
        &refine_id,
        WORKER_ID,
        &["gpu", "prompt_refine"],
        TestPortableRoute::MlxMacos,
    )
    .await;
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{refine_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "failed",
                "stage": "failed",
                "progress": 0,
                "message": "Expansion failed.",
                "error": "prompt-refine model not staged",
                "workerId": WORKER_ID
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let promoted = wait_for_job_out_of_pending_caption(&app, &image_job_id).await;
    assert_eq!(promoted["status"], "queued");
    assert_eq!(promoted["type"], "image_generate");
    assert_eq!(promoted["payload"]["prompt"], "a red fox in a snowy forest");
}

#[tokio::test]
async fn ideogram_plain_text_job_degrades_on_invalid_caption_after_bounded_resamples() {
    // sc-9120: the expansion runs in a BACKGROUND task (no HTTP connection held), so a completed-but-
    // invalid caption may be re-sampled a small, bounded number of times (MAX_CAPTION_ATTEMPTS). When
    // every attempt returns prose (not a caption), the watcher degrades the image job to `queued` with
    // the ORIGINAL prompt (the worker's reseed net recovers it). The re-sample budget is small and
    // bounded, so an impatient client's retries can't stack unbounded magic-prompt jobs.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, image_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_image",
            "prompt": "a red fox in a snowy forest",
            "model": "ideogram_4",
            "seed": 7
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(image_job["status"], "pending_caption");
    let image_job_id = image_job["id"].as_str().expect("job id").to_owned();

    // Feed every re-sample a prose (non-caption) reply until the watcher exhausts its budget and
    // degrades. Completing each refine job unblocks the next attempt (a fresh refine job).
    let mut previous: Option<String> = None;
    loop {
        let job =
            wait_for_job_out_of_pending_caption_or_refine(&app, &image_job_id, previous.as_deref())
                .await;
        match job {
            PendingOrRefine::Promoted(promoted) => {
                // Degraded to the original prompt once the budget was exhausted.
                assert_eq!(promoted["status"], "queued");
                assert_eq!(promoted["payload"]["prompt"], "a red fox in a snowy forest");
                break;
            }
            PendingOrRefine::Refine(refine_id) => {
                complete_prompt_refine_job(
                    &app,
                    &refine_id,
                    json!({ "refinedPrompt": "just a fox, nothing structured" }),
                )
                .await;
                previous = Some(refine_id);
            }
        }
    }
}

#[tokio::test]
async fn pending_caption_ideogram_job_is_cancelable() {
    // sc-9120: a pending_caption job must be cancelable — it goes straight to `canceled` (no worker to
    // acknowledge), and a subsequent caption promotion does NOT resurrect it (the guarded UPDATE only
    // matches a still-pending row).
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, image_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_image",
            "prompt": "a red fox in a snowy forest",
            "model": "ideogram_4",
            "seed": 7
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(image_job["status"], "pending_caption");
    let image_job_id = image_job["id"].as_str().expect("job id").to_owned();

    // Cancel while still pending — it terminates immediately.
    let (status, canceled) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{image_job_id}/cancel"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(canceled["status"], "canceled");

    // Even if the background watcher's expansion later completes and it tries to promote, the canceled
    // job must NOT flip back to queued. Complete the refine job it enqueued and confirm the image job
    // stays canceled.
    let refine_id = wait_for_prompt_refine_job(&app).await;
    let caption =
        r#"{"compositional_deconstruction": {"background": "a snowy forest", "elements": []}}"#;
    complete_prompt_refine_job(&app, &refine_id, json!({ "refinedPrompt": caption })).await;
    // Give the watcher a moment to attempt (and no-op) the promotion.
    for _ in 0..25 {
        let (_, job) = request(
            app.clone(),
            "GET",
            &format!("/api/v1/jobs/{image_job_id}"),
            Value::Null,
        )
        .await;
        assert_eq!(
            job["status"], "canceled",
            "a canceled pending_caption job must never be resurrected by a late promotion"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn concurrent_ideogram_captions_share_one_refine_job() {
    // sc-9120: two identical plain-text Ideogram jobs (an impatient client re-POSTing) must reuse ONE
    // in-flight magic-prompt refine job rather than stacking a fresh one each time. Both image jobs land
    // in pending_caption; the second caption watcher reuses the first's refine job.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let post = |app: axum::Router| async move {
        request(
            app,
            "POST",
            "/api/v1/image/jobs",
            json!({
                "projectId": "project-1",
                "mode": "text_to_image",
                "prompt": "a red fox in a snowy forest",
                "model": "ideogram_4",
                "seed": 7
            }),
        )
        .await
    };

    let (status_a, job_a) = post(app.clone()).await;
    assert_eq!(status_a, StatusCode::CREATED);
    assert_eq!(job_a["status"], "pending_caption");
    // Wait for the first refine job to be in flight before the second POST, so the reuse path is hit
    // deterministically.
    let refine_id = wait_for_prompt_refine_job(&app).await;

    let (status_b, job_b) = post(app.clone()).await;
    assert_eq!(status_b, StatusCode::CREATED);
    assert_eq!(job_b["status"], "pending_caption");
    assert_ne!(job_a["id"], job_b["id"], "two distinct image jobs");

    // Let the second watcher run its reuse lookup, then assert exactly one refine job exists.
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    let (_, jobs) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    let refine_ids: Vec<String> = jobs
        .as_array()
        .expect("jobs is an array")
        .iter()
        .filter(|job| job["type"] == "prompt_refine")
        .filter_map(|job| job["id"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(
        refine_ids,
        vec![refine_id.clone()],
        "the second identical caption must reuse the in-flight refine job, not stack a new one"
    );

    // Completing the shared refine job promotes BOTH image jobs to queued with the rich caption.
    let caption =
        r#"{"compositional_deconstruction": {"background": "a snowy forest", "elements": []}}"#;
    complete_prompt_refine_job(&app, &refine_id, json!({ "refinedPrompt": caption })).await;
    let a = wait_for_job_out_of_pending_caption(&app, job_a["id"].as_str().unwrap()).await;
    let b = wait_for_job_out_of_pending_caption(&app, job_b["id"].as_str().unwrap()).await;
    assert_eq!(a["status"], "queued");
    assert_eq!(a["payload"]["prompt"], caption);
    assert_eq!(b["status"], "queued");
    assert_eq!(b["payload"]["prompt"], caption);
}

#[tokio::test]
async fn ideogram_caption_prompt_dispatches_without_expansion() {
    // sc-6519: an already-structured caption (the normal web submit) is never re-expanded — no
    // magic_prompt job is enqueued and the job dispatches immediately with the caption unchanged.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let caption =
        r#"{"compositional_deconstruction": {"background": "a beach at sunset", "elements": []}}"#;
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_image",
            "prompt": caption,
            "model": "ideogram_4",
            "seed": 7
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(job["payload"]["prompt"], caption);

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert!(
        jobs.as_array()
            .expect("jobs is an array")
            .iter()
            .all(|job| job["type"] != "prompt_refine"),
        "an already-structured caption must not enqueue a magic_prompt job"
    );
}

#[tokio::test]
async fn ideogram_edit_job_skips_auto_caption() {
    // sc-6519: an Ideogram 4 EDIT job conditions on a source image and its prompt is an edit
    // instruction, not a scene to caption — the auto-caption must not rewrite it, and no magic_prompt
    // job is enqueued.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "edit_image",
            "prompt": "make the sky purple",
            "model": "ideogram_4",
            "sourceAssetId": "asset-1",
            "seed": 7
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(job["type"], "image_edit");
    assert_eq!(job["payload"]["prompt"], "make the sky purple");

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert!(
        jobs.as_array()
            .expect("jobs is an array")
            .iter()
            .all(|job| job["type"] != "prompt_refine"),
        "an Ideogram edit job must not enqueue a magic_prompt job"
    );
}

#[tokio::test]
async fn non_ideogram_image_job_skips_auto_caption() {
    // sc-6519: the auto-caption is gated to the Ideogram 4 models — a plain prompt for any other
    // model dispatches immediately, unchanged, with no magic_prompt expansion job.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_image",
            "prompt": "mist over hills",
            "model": "flux_dev",
            "seed": 7
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(job["payload"]["prompt"], "mist over hills");

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert!(
        jobs.as_array()
            .expect("jobs is an array")
            .iter()
            .all(|job| job["type"] != "prompt_refine"),
        "a non-Ideogram job must not enqueue a magic_prompt job"
    );
}

/// sc-20682: the compressed-KV opt-in rides the prompt-refine job payload as `kvCompression`
/// (`off` | `qualified`); absent leaves the worker default, and anything else is refused here.
#[tokio::test]
async fn prompt_refine_forwards_a_validated_kv_compression_opt_in() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    for policy in ["off", "qualified"] {
        let (status, job) = request(
            app.clone(),
            "POST",
            "/api/v1/prompts/refine",
            json!({ "prompt": "a lighthouse", "kvCompression": policy }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        assert_eq!(job["payload"]["kvCompression"], policy);
    }
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({ "prompt": "a lighthouse" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert!(job["payload"].get("kvCompression").is_none(), "{job}");
    let (status, _) = request(
        app,
        "POST",
        "/api/v1/prompts/refine",
        json!({ "prompt": "a lighthouse", "kvCompression": "on" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn image_caption_refine_job_resolves_asset_to_confined_image_path() {
    // epic 8102 / sc-8108: the reference-image → JSON caption flow POSTs `task: "image_caption"` with a
    // project `sourceAssetId` (+ `projectId`) and the vision model's repo. The handler resolves the
    // asset to an absolute on-disk `imagePath` (inside the project dir), forwards the model verbatim,
    // and enqueues a `prompt_refine` job carrying that image-caption payload (no text prompt required).
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (_, project) = crate::tests::support::create_project(app.clone(), &"Caption Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let project_path = std::path::PathBuf::from(project["path"].as_str().unwrap());

    let (status, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "Reference.PNG",
        "image/png",
        b"png-bytes",
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let asset_id = asset["id"].as_str().expect("asset id").to_owned();
    let rel_path = asset["file"]["path"]
        .as_str()
        .expect("file path")
        .to_owned();

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({
            "task": "image_caption",
            "sourceAssetId": asset_id,
            "projectId": project_id,
            "model": "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(job["type"], "prompt_refine");
    assert_eq!(job["payload"]["task"], "image_caption");
    assert_eq!(
        job["payload"]["model"],
        "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated"
    );
    // No text prompt is required for an image-caption job.
    assert!(job["payload"].get("prompt").is_none());
    // The canonical image path follows ProjectStore confinement, including macOS /var aliases.
    // Compare paths rather than strings to preserve native Windows separators too.
    let expected =
        std::fs::canonicalize(project_path.join(&rel_path)).expect("uploaded image canonicalizes");
    assert_eq!(
        std::path::Path::new(job["payload"]["imagePath"].as_str().unwrap()),
        expected
    );
}

/// sc-24113: Qwen-Image 2.1's official prompt rewriting rides the EXISTING `prompt_refine` seam.
///
/// The point of this test is what it does NOT find: no new route, no new job type, no second LLM
/// runtime. The rewrite is a `task` discriminator on `POST /api/v1/prompts/refine`, exactly as the
/// film planner and the two caption tasks are, and the checkpoints it runs are Qwen3.5/3.6
/// (`qwen3_5`) — the same architecture the `vision_describe_qwen3_8_27b` entry (also the film planner) loads
/// on the native TextLlm lane.
///
/// Three request shapes matter and all three are here: the text-to-image rewrite (no references),
/// the edit rewrite (ordered references, which is what SELECTS the I2I checkpoint in the worker),
/// and the over-cap refusal.
#[tokio::test]
async fn qwen_image_rewrite_rides_the_prompt_refine_seam_with_ordered_references() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Qwen Rewrite Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let mut asset_ids = Vec::new();
    for index in 1..=11 {
        let (status, asset) = request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{project_id}/assets"),
            &format!("Reference{index}.png"),
            "image/png",
            b"png-bytes",
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        asset_ids.push(asset["id"].as_str().expect("asset id").to_owned());
    }

    // 1. TEXT-TO-IMAGE: no references at all. This is NOT an error — it is the shape that selects
    //    the T2I rewriter in the worker, and it is why the rewrite is not a "vision task" (which
    //    would require an image and waive the prompt).
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({
            "task": "qwen_image_rewrite",
            "prompt": "a cinematic harbour at dusk",
            "modelId": "qwen_image_2_1",
            "projectId": project_id,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(
        job["type"], "prompt_refine",
        "no new job type is introduced"
    );
    assert_eq!(job["payload"]["task"], "qwen_image_rewrite");
    assert_eq!(job["payload"]["modelId"], "qwen_image_2_1");
    assert_eq!(job["payload"]["prompt"], "a cinematic harbour at dusk");
    assert!(
        job["payload"].get("imagePaths").is_none(),
        "a text-to-image rewrite carries no references: {job}"
    );

    // ... and the prompt is still REQUIRED, unlike a true vision task. A rewrite with nothing to
    // rewrite is a caller error, not a picture-driven request.
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({
            "task": "qwen_image_rewrite",
            "prompt": "   ",
            "modelId": "qwen_image_2_1",
            "projectId": project_id,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "a rewrite needs a prompt");

    // 2. EDIT: ordered references. They arrive as the PLURAL `imagePaths` array in request order —
    //    even at one reference — because the rewriter's `<imageN>` numbering is positional, so a
    //    scalar `imagePath` would have no position to be "reference 1" of.
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({
            "task": "qwen_image_rewrite",
            "prompt": "put the courier in the second scene",
            "modelId": "qwen_image_2_1",
            "projectId": project_id,
            "sourceAssetIds": [asset_ids[0], asset_ids[1]],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let paths = job["payload"]["imagePaths"]
        .as_array()
        .expect("ordered reference paths");
    assert_eq!(paths.len(), 2);
    let first_order: Vec<String> = paths
        .iter()
        .map(|value| value.as_str().unwrap_or_default().to_owned())
        .collect();

    // Swapping the two references produces a DIFFERENT payload order. The rewrite must see exactly
    // the list the render will condition on, in the same order, or its `ratio_follow: "<image1>"`
    // names a different picture than the one the user put first.
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({
            "task": "qwen_image_rewrite",
            "prompt": "put the courier in the second scene",
            "modelId": "qwen_image_2_1",
            "projectId": project_id,
            "sourceAssetIds": [asset_ids[1], asset_ids[0]],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let swapped_order: Vec<String> = job["payload"]["imagePaths"]
        .as_array()
        .expect("ordered reference paths")
        .iter()
        .map(|value| value.as_str().unwrap_or_default().to_owned())
        .collect();
    assert_eq!(swapped_order.len(), 2);
    assert_ne!(
        swapped_order, first_order,
        "reordering the references must reorder the rewrite's view of them"
    );
    assert_eq!(
        swapped_order,
        first_order.iter().rev().cloned().collect::<Vec<_>>(),
        "and it must be exactly the reversal, not an arbitrary reshuffle"
    );

    // A single reference still uses the plural key.
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({
            "task": "qwen_image_rewrite",
            "prompt": "recolour the jacket",
            "modelId": "qwen_image_2_1",
            "projectId": project_id,
            "sourceAssetIds": [asset_ids[0]],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(
        job["payload"]["imagePaths"].as_array().map(Vec::len),
        Some(1)
    );
    assert!(job["payload"].get("imagePath").is_none());

    // 3. TEN is legal — the rewrite's ceiling is the RENDER's ceiling, not the mood board's 6.
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({
            "task": "qwen_image_rewrite",
            "prompt": "compose all of them",
            "modelId": "qwen_image_2_1",
            "projectId": project_id,
            "sourceAssetIds": asset_ids[..10],
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "10 references are legal: {job}"
    );
    assert_eq!(
        job["payload"]["imagePaths"].as_array().map(Vec::len),
        Some(10)
    );

    // ... and the 11th is refused, naming the cap.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({
            "task": "qwen_image_rewrite",
            "prompt": "compose all of them",
            "modelId": "qwen_image_2_1",
            "projectId": project_id,
            "sourceAssetIds": asset_ids,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("at most 10"),
        "names the rewrite's own cap: {body}"
    );

    // The unrelated mood-board cap is UNCHANGED at 6 — widening the rewrite must not widen it.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({
            "task": "image_describe",
            "prompt": "",
            "projectId": project_id,
            "sourceAssetIds": asset_ids[..7],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("at most 6"),
        "the mood board keeps its own ceiling: {body}"
    );
}

/// sc-24113: the rewrite's RESULT reaches the client as an editable prompt plus a separate
/// aspect-ratio suggestion, and the user's original prompt is never replaced.
///
/// Driven with a FIXTURE reply through the same claim + worker-owned progress shape production
/// uses, so no model runs. What is asserted is the CONTRACT the UI reads: `originalPrompt` and
/// `refinedPrompt` are both present and different, and `rewriteSuggestion` carries a legal preset
/// the user may accept or ignore.
#[tokio::test]
async fn a_qwen_rewrite_result_offers_an_editable_prompt_beside_the_untouched_original() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Qwen Rewrite Result Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({
            "task": "qwen_image_rewrite",
            "prompt": "a cinematic harbour at dusk",
            "modelId": "qwen_image_2_1",
            "projectId": project_id,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let job_id = job["id"].as_str().expect("job id").to_owned();

    // The worker's completion shape for this task, with the rewriter's JSON already parsed into
    // the two halves the UI needs (see `crates/sceneworks-worker/src/qwen_prompt_rewrite.rs`).
    complete_prompt_refine_job(
        &app,
        &job_id,
        json!({
            "originalPrompt": "a cinematic harbour at dusk",
            "refinedPrompt": "A wide harbour at dusk, fishing boats moored along a stone quay, \
                              amber light raking across wet cobbles",
            "rewriteSuggestion": {
                "whRatio": "16:9",
                "ratioFollow": "",
                "resolution": "2752x1536",
                "rewriter": "t2i",
                "rewriterModelId": "qwen_image_2_1_pe_t2i"
            },
            "executionIdentity": {
                "provider": "native",
                "model": "Qwen/Qwen-Image-2.1-PE-T2I",
                "backend": "fixture",
                "thinkingMode": "auto"
            }
        }),
    )
    .await;

    let (status, completed) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{job_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{completed}");
    assert_eq!(completed["status"], "completed");

    let result = &completed["result"];
    // The ORIGINAL survives. This is the whole "never replaced silently" guarantee at the data
    // layer: the client renders the rewrite in an editable box beside the prompt it came from, and
    // nothing has overwritten anything until the user presses Apply.
    assert_eq!(result["originalPrompt"], "a cinematic harbour at dusk");
    assert_ne!(
        result["refinedPrompt"], result["originalPrompt"],
        "the rewrite must be offered as a distinct value, not folded into the original"
    );
    // The rewrite arrives as PLAIN TEXT, not as the rewriter's JSON envelope — the user has to be
    // able to edit it, and nobody should have to parse Qwen's schema to show it in a textarea.
    let refined = result["refinedPrompt"].as_str().expect("refined prompt");
    assert!(!refined.trim_start().starts_with('{'), "{refined}");
    assert!(refined.contains("harbour"), "{refined}");

    // The aspect suggestion is SEPARATE and names a legal preset — one of the seven the Aspect
    // menu already offers, so accepting it is the same as picking it by hand.
    assert_eq!(result["rewriteSuggestion"]["whRatio"], "16:9");
    assert_eq!(result["rewriteSuggestion"]["resolution"], "2752x1536");
    assert_eq!(
        result["rewriteSuggestion"]["rewriterModelId"],
        "qwen_image_2_1_pe_t2i"
    );
}

/// sc-24113: direct prompting works with NEITHER rewriter installed — no download, no prompt to
/// install, no degraded path.
///
/// The catalog fixture carries Qwen-Image 2.1 and BOTH rewriters, with the rewriters marked
/// `autoDownload: false` exactly as the shipped manifest does. A plain image job must then be
/// created without either of them being touched, and — the part that would be easy to get wrong —
/// without a `prompt_refine` job appearing anywhere as a side effect.
#[tokio::test]
async fn direct_prompting_needs_neither_rewriter_installed() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let _hub_guard = pin_hf_hub_cache(&temp_dir.path().join("fixture-hub"));
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "qwen_image_2_1",
              "name": "Qwen Image 2.1",
              "family": "qwen-image-2-1",
              "type": "image",
              "adapter": "qwen_image_2_1",
              "capabilities": ["text_to_image", "image_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "Qwen/Qwen-Image-2.1", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": { "steps": 40, "resolution": "2048x2048", "count": 1 },
              "limits": { "hardMinSteps": 2, "minDimension": 32, "maxDimension": 2752, "requiresDimensionsMultipleOf": 32 },
              "ui": { "label": "Qwen Image 2.1" }
            },
            {
              "id": "qwen_image_2_1_pe_t2i",
              "name": "Qwen Image 2.1 Prompt Rewriter (text-to-image)",
              "family": "qwen-image-2-1-pe",
              "type": "utility",
              "adapter": "prompt-refine",
              "autoDownload": false,
              "capabilities": [],
              "downloads": [
                { "provider": "huggingface", "repo": "Qwen/Qwen-Image-2.1-PE-T2I", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": {},
              "ui": { "label": "Qwen Image 2.1 Prompt Rewriter (text-to-image)" }
            },
            {
              "id": "qwen_image_2_1_pe_i2i",
              "name": "Qwen Image 2.1 Prompt Rewriter (image editing)",
              "family": "qwen-image-2-1-pe",
              "type": "utility",
              "adapter": "prompt-refine",
              "autoDownload": false,
              "capabilities": [],
              "downloads": [
                { "provider": "huggingface", "repo": "Qwen/Qwen-Image-2.1-PE-I2I", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": {},
              "ui": { "label": "Qwen Image 2.1 Prompt Rewriter (image editing)" }
            }
          ]
        }
        "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Direct Prompting Project").await;
    let project_id = project["id"].as_str().expect("project id");

    // Neither rewriter is auto-downloaded. That is the manifest fact the "no download, no prompt to
    // install" guarantee rests on, so assert it rather than assuming it.
    let (status, catalog) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let models = catalog.as_array().expect("catalog is an array");
    for rewriter in ["qwen_image_2_1_pe_t2i", "qwen_image_2_1_pe_i2i"] {
        let entry = models
            .iter()
            .find(|model| model["id"] == rewriter)
            .unwrap_or_else(|| panic!("{rewriter} is in the catalog"));
        assert_eq!(
            entry["autoDownload"],
            json!(false),
            "{rewriter} must be an explicit, optional download: {entry}"
        );
    }

    // A plain generation succeeds with neither installed, at the model's own defaults.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "qwen_image_2_1",
            "prompt": "a cinematic harbour at dusk",
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "direct prompting must work with no rewriter installed: {body}"
    );
    assert_eq!(body["payload"]["width"], 2048);
    assert_eq!(body["payload"]["height"], 2048);
    assert_eq!(body["payload"]["prompt"], "a cinematic harbour at dusk");

    // ... and no rewrite was triggered as a side effect. Rewriting is a USER ACTION: an image job
    // must never enqueue one on its own, the way an Ideogram plain-text job enqueues magic-prompt.
    let (_, jobs) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert!(
        jobs.as_array()
            .expect("jobs is an array")
            .iter()
            .all(|job| job["type"] != "prompt_refine"),
        "generating must not enqueue a rewrite: {jobs:?}"
    );
}

#[tokio::test]
async fn image_caption_refine_job_requires_source_asset_and_project() {
    // sc-8108: the image-caption task is driven by a reference asset, so it must reject a request that
    // omits the `sourceAssetId` or `projectId` rather than enqueue an unresolvable job.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({ "task": "image_caption", "projectId": "project-1" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({ "task": "image_caption", "sourceAssetId": "asset-1" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn image_describe_refine_job_resolves_asset_and_forwards_caption_style() {
    // epic 8203 / sc-8206: the reference-image → plain-text DESCRIBE flow POSTs `task: "image_describe"`
    // with a project `sourceAssetId` (+ `projectId`), the vision model's repo, and an optional
    // `captionStyle`. The handler resolves the asset to a confined on-disk `imagePath` (same path as the
    // caption flow) and forwards `model` + `captionStyle` verbatim, with no text prompt required.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Describe Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let project_path = std::path::PathBuf::from(project["path"].as_str().unwrap());

    let (status, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "Reference.PNG",
        "image/png",
        b"png-bytes",
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let asset_id = asset["id"].as_str().expect("asset id").to_owned();
    let rel_path = asset["file"]["path"]
        .as_str()
        .expect("file path")
        .to_owned();

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({
            "task": "image_describe",
            "sourceAssetId": asset_id,
            "projectId": project_id,
            "model": "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated",
            "captionStyle": "tags",
            "promptExclusions": ["clothingAndAccessories", "style"]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(job["type"], "prompt_refine");
    assert_eq!(job["payload"]["task"], "image_describe");
    assert_eq!(job["payload"]["captionStyle"], "tags");
    assert_eq!(
        job["payload"]["promptExclusions"],
        json!(["clothingAndAccessories", "style"])
    );
    assert!(job["payload"].get("prompt").is_none());
    // Match canonical confinement and native path separators (macOS aliases / Windows).
    let expected =
        std::fs::canonicalize(project_path.join(&rel_path)).expect("uploaded image canonicalizes");
    assert_eq!(
        std::path::Path::new(job["payload"]["imagePath"].as_str().unwrap()),
        expected
    );
}

#[tokio::test]
async fn image_describe_refine_job_requires_source_asset_and_project() {
    // sc-8206: the describe task is image-driven like image_caption, so it must reject a request missing
    // the `sourceAssetId` or `projectId`.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({ "task": "image_describe", "projectId": "project-1" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({ "task": "image_describe", "sourceAssetId": "asset-1" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn mood_board_refine_job_resolves_multiple_assets_to_image_paths() {
    // epic 8588 / sc-8595: a "mood board" describe POSTs `sourceAssetIds` (plural). The handler resolves
    // EACH id to a confined on-disk path, in order, and forwards them as the worker's `imagePaths` array
    // (no scalar `imagePath`), so the vision model synthesizes ONE prompt from the shared aesthetic.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Mood Board Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let project_path = std::path::PathBuf::from(project["path"].as_str().unwrap());

    let mut asset_ids = Vec::new();
    let mut rel_paths = Vec::new();
    for name in ["First.png", "Second.png"] {
        let (status, asset) = request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{project_id}/assets"),
            name,
            "image/png",
            b"png-bytes",
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        asset_ids.push(asset["id"].as_str().expect("asset id").to_owned());
        rel_paths.push(
            asset["file"]["path"]
                .as_str()
                .expect("file path")
                .to_owned(),
        );
    }

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({
            "task": "image_describe",
            "sourceAssetIds": asset_ids,
            "projectId": project_id,
            "model": "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(job["payload"]["task"], "image_describe");
    // The plural array is emitted; the scalar single-image key is NOT.
    assert!(job["payload"].get("imagePath").is_none());
    let paths = job["payload"]["imagePaths"]
        .as_array()
        .expect("imagePaths array");
    assert_eq!(paths.len(), 2, "both references resolved");
    for (path, rel) in paths.iter().zip(rel_paths.iter()) {
        // Compare the canonical file path, including platform aliases and separators.
        let expected =
            std::fs::canonicalize(project_path.join(rel)).expect("uploaded image canonicalizes");
        assert_eq!(std::path::Path::new(path.as_str().unwrap()), expected);
    }
}

#[tokio::test]
async fn mood_board_refine_job_rejects_more_than_the_cap() {
    // sc-8595: the server-side ceiling (MAX_MOOD_BOARD_IMAGES) is authoritative — a board over the cap is
    // rejected with 400 before any asset resolution, so a runaway list cannot exhaust the vision runtime.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let too_many: Vec<String> = (0..(crate::prompts::MAX_MOOD_BOARD_IMAGES + 1))
        .map(|i| format!("asset-{i}"))
        .collect();
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({
            "task": "image_describe",
            "sourceAssetIds": too_many,
            "projectId": "project-1"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn image_and_video_job_routes_normalize_payloads() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, image_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "projectName": "Project 1",
            "mode": "text_to_image",
            "prompt": "mist over hills",
            "count": 2
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(image_job["type"], "image_generate");
    assert_eq!(image_job["projectId"], "project-1");
    assert!(image_job["payload"].get("requestedGpu").is_none());
    assert_eq!(image_job["payload"]["seed"], Value::Null);
    assert_eq!(image_job["payload"]["seeds"].as_array().unwrap().len(), 2);

    let (status, edit_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1",
            "mode": "edit_image",
            "prompt": "make it dusk",
            "sourceAssetId": "asset-1",
            "seed": 42
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(edit_job["type"], "image_edit");
    assert!(edit_job["payload"].get("seeds").is_none());

    let (status, wide_seed_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": " ",
            "mode": "text_to_image",
            "prompt": "space project id stays Python-compatible",
            "seed": -42
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(wide_seed_job["payload"]["projectId"], " ");
    assert_eq!(wide_seed_job["payload"]["seed"], -42);

    let (status, video_job) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": "project-1",
            // Names `wan_2_2` rather than riding `default_video_model()`, which is `ltx_2_3`.
            // LTX's replacement provider is the IC-LoRA keyframe-append path, so
            // `video_request_is_mlx_eligible` and `ltx_replace_candle_eligible` both require
            // `loras_contain_ltx_ic_lora`; an adapter-free LTX `replace_person` is claimed by NO
            // lane, and sc-19504's enqueue gate correctly 400s it rather than letting it sit
            // `queued` forever. Supplying an adapter instead would need a seeded LoRA catalog and
            // an on-disk weight file, dragging catalog resolution into a test that exists to prove
            // payload NORMALIZATION. `wan_2_2` is claimable adapter-free on both lanes (native
            // Wan-VACE), so the shape below is unchanged and the assertions stay on topic. The
            // server-default video model has its own dedicated coverage further down this file.
            "model": "wan_2_2",
            "mode": "replace_person",
            "prompt": "hero walks through rain",
            "sourceClipAssetId": "asset-video",
            "personTrackId": "track-1",
            "characterId": "character-1"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(video_job["type"], "person_replace");
    assert!(video_job["payload"].get("requestedGpu").is_none());

    let (status, integer_duration_job) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": "project-1",
            "mode": "text_to_video",
            "prompt": "integer duration stays an integer",
            "duration": 6
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(integer_duration_job["payload"]["duration"], 6);

    let (status, queue) = request(app, "GET", "/api/v1/queue", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(queue["counts"]["queued"], 5);
}

/// The story's acceptance pair at the ROUTE, against a model that declares the Ref2VA reference
/// surface: 9 images + 3 clips + 3 audio is 15 reference files and must be refused; 9 + 2 + 1 is
/// 12 and must be accepted, with all three lists on the enqueued payload.
///
/// Driven off a SEEDED manifest rather than a shipped model on purpose. The caps are per-model
/// (`limits.maxReferenceAssets` / `maxSourceClipAssets` / `maxReferenceAudioAssets` /
/// `maxCombinedReferenceAssets`), so the only honest way to exercise the accepting side today is a
/// model that declares them — MiniMax-H3's own manifest entry is sc-17158. That separation is the
/// point of the design: this test needs no engine and no weights to pin the contract.
///
/// The seeded entry carries a REAL routed id (sc-19504): the enqueue no-lane gate refuses a model
/// no lane can claim, so the old synthetic `ref2va_probe` would now 400 before reaching the caps.
/// The entry is still entirely this test's own — its four caps are the fixture's, not the shipped
/// manifest's — so the assertions are unchanged; only the id is one the routing tables recognise.
///
/// The combined budget has NO payload-sanity blanket, only this per-model declaration — see the
/// note in `validate_video_job`. 12 is MiniMax-H3's number and today's per-list caps already admit
/// a 16-file request (8 images + 8 clips), so a blanket 12 would have narrowed every existing
/// video model. The `legacy_probe` 8 + 8 leg at the end holds that line.
#[tokio::test]
async fn ref2va_reference_caps_refuse_fifteen_files_and_admit_twelve() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "minimax_h3_ref",
              "name": "Ref2VA Probe",
              "family": "minimax-h3",
              "type": "video",
              "adapter": "stub",
              "capabilities": ["text_to_video", "reference_to_video"],
              "downloads": [{
                "provider": "huggingface", "repo": "fixture/minimax-h3-ref",
                "files": ["transformer_ref/model.safetensors"], "default": true
              }],
              "paths": {},
              "defaults": {},
              "limits": {
                "maxReferenceAssets": 9,
                "maxSourceClipAssets": 3,
                "maxReferenceAudioAssets": 3,
                "maxCombinedReferenceAssets": 12
              },
              "ui": {}
            },
            {
              "id": "legacy_probe",
              "name": "Legacy Probe",
              "family": "ltx-video",
              "type": "video",
              "adapter": "stub",
              "capabilities": ["text_to_video", "reference_to_video"],
              "downloads": [],
              "paths": {},
              "defaults": {},
              "limits": {},
              "ui": {}
            }
          ]
        }
        "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    crate::tests::support::create_project(app.clone(), &"Ref2VA").await;

    let submit = |model: &str, images: usize, clips: usize, audio: usize| {
        let app = app.clone();
        let body = json!({
            "projectId": "project-1",
            "model": model,
            "mode": "reference_to_video",
            "prompt": "the subject speaks",
            "referenceAssetIds": (0..images).map(|i| format!("img-{i}")).collect::<Vec<_>>(),
            "sourceClipAssetIds": (0..clips).map(|i| format!("clip-{i}")).collect::<Vec<_>>(),
            "referenceAudioAssetIds": (0..audio).map(|i| format!("aud-{i}")).collect::<Vec<_>>(),
        });
        async move { request(app, "POST", "/api/v1/video/jobs", body).await }
    };

    // 9 + 3 + 3 = 15 > 12. REFUSED, and the message decomposes the total so the caller knows how
    // much to cut without counting three lists themselves. Nothing but the combined budget can
    // decide this one: 9 <= 9, 3 <= 3 and 3 <= 3 all pass their own caps.
    let (status, over) = submit("minimax_h3_ref", 9, 3, 3).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        over["detail"],
        "minimax_h3_ref takes up to 12 reference files in total, but this request supplies 15 \
         (9 reference images + 3 source clips + 3 audio references). Remove 3 of them."
    );

    // 9 + 2 + 1 = 12. ACCEPTED, at the cap, and every list reaches the enqueued payload. These
    // four assertions were withheld together with the route while
    // `minimax_h3_ref`/`reference_to_video` had no claiming lane; sc-18650 restored the MLX route
    // and them with it.
    let (status, at_cap) = submit("minimax_h3_ref", 9, 2, 1).await;
    assert_eq!(status, StatusCode::CREATED, "{at_cap}");
    assert_eq!(at_cap["type"], "video_generate");
    assert_eq!(
        at_cap["payload"]["referenceAssetIds"]
            .as_array()
            .map(Vec::len),
        Some(9)
    );
    assert_eq!(
        at_cap["payload"]["sourceClipAssetIds"]
            .as_array()
            .map(Vec::len),
        Some(2)
    );
    assert_eq!(
        at_cap["payload"]["referenceAudioAssetIds"],
        json!(["aud-0"]),
        "the audio references must reach the worker verbatim, not just validate"
    );

    // A shape that clears the blanket but not what THIS model declares: 4 clips against its
    // declared 3, only 8 files in total. Refused by the per-model gate, naming the model.
    let (status, per_model) = submit("minimax_h3_ref", 4, 4, 0).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        per_model["detail"],
        "minimax_h3_ref takes up to 3 source clips, but this request supplies 4. Reduce \
         sourceClipAssetIds to 3 or fewer, or choose a model that takes more."
    );

    // The SAME 9 + 2 + 1 request against a model that declares nothing is refused — twice over,
    // and the image cap is what it trips first. This is the per-family shape doing its job: the
    // declaration travels with the model, not with the API constant.
    let (status, legacy) = submit("legacy_probe", 9, 2, 1).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        legacy["detail"],
        "legacy_probe takes up to 8 reference images, but this request supplies 9. Reduce \
         referenceAssetIds to 8 or fewer, or choose a model that takes more."
    );

    // THE regression the cap change required: a model that declares none of the four `limits`
    // keys keeps the per-list budget it had before sc-17160 — 8 images + 8 clips, SIXTEEN reference
    // files — because the combined cap is a per-model declaration, never a blanket. No reference
    // cap may refuse it (it was the retired `ads2v` shape that proved this before SW-7541).
    let (_, legacy_budget) = submit("legacy_probe", 8, 8, 0).await;
    let detail = legacy_budget["detail"].as_str().unwrap_or_default();
    assert!(
        !detail.contains("takes up to") && !detail.contains("in total"),
        "16 reference files was legal before sc-17160 and no reference cap may refuse it: \
         {legacy_budget}"
    );
}

/// SCAIL-2 standalone character animation reaches the queue (GH #2074). `animate_character` was
/// wired everywhere BUT this route's mode allow-list — catalog `capabilities`, `VIDEO_UI_MODES`,
/// `video_mode_is_mlx_eligible`, the candle claim gate, the worker's `generate_scail2`, and the
/// Video Studio mode picker all shipped it (sc-5448 / sc-5449), so the studio offered a mode the
/// API answered with 400 "Unsupported video mode". The declaration being correct in every OTHER
/// layer is exactly why nothing caught it; this test pins REACHABILITY, not declaration.
///
/// It also pins the required-media contract, which mirrors the worker's
/// `resolve_scail2_conditioning`: a driving clip plus a character image (`referenceAssetIds[0]`
/// preferred, `sourceAssetId` accepted) — both hard engine inputs, so an incomplete request is
/// refused at enqueue instead of failing minutes into the render.
#[tokio::test]
async fn scail2_animate_character_reaches_the_queue_and_validates_media() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    crate::tests::support::create_project(app.clone(), &"SCAIL-2").await;

    // The regression itself: a complete request is ACCEPTED, not "Unsupported video mode".
    let (status, animate_job) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": "project-1",
            "model": "scail2_14b",
            "mode": "animate_character",
            "prompt": "the character dances",
            "sourceClipAssetId": "clip-driving",
            "referenceAssetIds": ["ref-character"]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    // The base video type, which is what `video_job_is_mlx_eligible` gates on for this mode.
    assert_eq!(animate_job["type"], "video_generate");
    assert_eq!(animate_job["payload"]["mode"], "animate_character");
    assert_eq!(animate_job["payload"]["sourceClipAssetId"], "clip-driving");
    assert_eq!(
        animate_job["payload"]["referenceAssetIds"][0],
        "ref-character"
    );

    // The worker also accepts the i2v `sourceAssetId` as the character.
    let (status, source_asset_job) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": "project-1",
            "model": "scail2_14b",
            "mode": "animate_character",
            "prompt": "the character dances",
            "sourceClipAssetId": "clip-driving",
            "sourceAssetId": "ref-character"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(
        source_asset_job["payload"]["sourceAssetId"],
        "ref-character"
    );

    // No driving video, and no character image: each is refused on its own.
    let incomplete = [
        json!({ "referenceAssetIds": ["ref-character"] }),
        json!({ "sourceClipAssetId": "clip-driving" }),
    ];
    for extra in incomplete {
        let mut body = json!({
            "projectId": "project-1",
            "model": "scail2_14b",
            "mode": "animate_character",
            "prompt": "the character dances"
        });
        let object = body.as_object_mut().unwrap();
        for (key, value) in extra.as_object().unwrap() {
            object.insert(key.clone(), value.clone());
        }
        let (status, _) = request(app.clone(), "POST", "/api/v1/video/jobs", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    // An unknown mode still 400s — the allow-list widened by exactly one entry.
    let (status, _) = request(
        app,
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": "project-1",
            "model": "scail2_14b",
            "mode": "animate_creature",
            "prompt": "the character dances",
            "sourceClipAssetId": "clip-driving",
            "referenceAssetIds": ["ref-character"]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn scail2_animate_character_preserves_ordered_multi_references_and_rejects_seven() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, state) = create_app_with_state(test_settings(&temp_dir)).expect("app creates");
    install_pinned_jobs_fixture_metadata(&state);
    crate::tests::support::create_project(app.clone(), &"SCAIL-2 multi-reference").await;

    let base = || {
        json!({
            "projectId": "project-1",
            "model": "scail2_14b",
            "mode": "animate_character",
            "prompt": "the character dances",
            "sourceClipAssetId": "clip-driving"
        })
    };

    // Zero references require the legacy source fallback.
    let (status, _) = request(app.clone(), "POST", "/api/v1/video/jobs", base()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let mut padded_model = base();
    padded_model
        .as_object_mut()
        .unwrap()
        .insert("model".to_owned(), json!(" scail2_14b "));
    padded_model
        .as_object_mut()
        .unwrap()
        .insert("referenceAssetIds".to_owned(), json!(["character-primary"]));
    let (status, error) = request(app.clone(), "POST", "/api/v1/video/jobs", padded_model).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error["detail"].as_str().is_some_and(
            |detail| detail.contains("model must not contain leading or trailing whitespace")
        ),
        "submit must reject a padded model id rather than letting the worker trim it: {error}"
    );
    let mut padded_reference = base();
    padded_reference.as_object_mut().unwrap().insert(
        "referenceAssetIds".to_owned(),
        json!([" character-primary "]),
    );
    let (status, error) =
        request(app.clone(), "POST", "/api/v1/video/jobs", padded_reference).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("leading or trailing whitespace")),
        "submit must reject a padded reference id rather than letting the worker trim it: {error}"
    );
    let single_reference = vec!["character-0"];
    let mut single = base();
    single.as_object_mut().unwrap().insert(
        "referenceAssetIds".to_owned(),
        json!(single_reference.clone()),
    );
    let (status, job) = request(app.clone(), "POST", "/api/v1/video/jobs", single).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(job["payload"]["referenceAssetIds"], json!(single_reference));

    for count in 2..=6 {
        let references: Vec<String> = (0..count).rev().map(|i| format!("character-{i}")).collect();
        let mut body = base();
        body["referenceAssetIds"] = json!(references);
        let (status, job) = request(app.clone(), "POST", "/api/v1/video/jobs", body).await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        assert_eq!(
            job["payload"]["modelManifestEntry"]["ui"]["scail2MultiReference"],
            true
        );
        assert_eq!(job["payload"]["referenceAssetIds"], json!(references));
    }

    // A sourceAssetId remains the old single-reference fallback. Whether referenceAssetIds was
    // absent or explicitly [], the stored/replayable shape must canonicalize to [] rather than
    // accidentally serializing null or dropping the field on a retry/duplicate.
    for reference_ids in [None, Some(json!([]))] {
        let mut body = base();
        let object = body.as_object_mut().unwrap();
        object.insert("sourceAssetId".to_owned(), json!("legacy-reference"));
        if let Some(reference_ids) = reference_ids {
            object.insert("referenceAssetIds".to_owned(), reference_ids);
        }
        let (status, job) = request(app.clone(), "POST", "/api/v1/video/jobs", body).await;
        assert_eq!(status, StatusCode::CREATED);
        assert_eq!(job["payload"]["referenceAssetIds"], json!([]));
    }

    let mut seven = base();
    seven.as_object_mut().unwrap().insert(
        "referenceAssetIds".to_owned(),
        json!([
            "character-0",
            "character-1",
            "character-2",
            "character-3",
            "character-4",
            "character-5",
            "character-6"
        ]),
    );
    let (status, error) = request(app, "POST", "/api/v1/video/jobs", seven).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        error.to_string().contains("at most 6 reference characters"),
        "seven references must be rejected explicitly, got: {error}"
    );
}

#[tokio::test]
async fn retry_and_duplicate_strictly_validate_scail2_multi_reference_replay() {
    let current_temp_dir = tempfile::tempdir().expect("current temp dir creates");
    let (current_app, _) = jobs_fixture_app_with_pinned_metadata(test_settings(&current_temp_dir))
        .expect("current app creates");
    crate::tests::support::create_project(
        current_app.clone(),
        &"SCAIL-2 current descriptor replay",
    )
    .await;
    let (status, current_original) = request(
        current_app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": "project-1",
            "model": "scail2_14b",
            "mode": "animate_character",
            "prompt": "the character dances",
            "sourceClipAssetId": "clip-driving",
            "referenceAssetIds": ["character-primary"]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{current_original}");
    let current_job_id = current_original["id"].as_str().expect("current job id");

    let (status, canceled) = request(
        current_app.clone(),
        "POST",
        &format!("/api/v1/jobs/{current_job_id}/cancel"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{canceled}");

    for operation in ["retry", "duplicate"] {
        let (status, error) = request(
            current_app.clone(),
            "POST",
            &format!("/api/v1/jobs/{current_job_id}/{operation}"),
            json!({
                "payloadChanges": {
                    "model": " scail2_14b ",
                    "referenceAssetIds": ["character-primary", "character-secondary"]
                }
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
        assert!(
            error["detail"]
                .as_str()
                .is_some_and(|detail| detail
                    .contains("model must not contain leading or trailing whitespace")),
            "{operation} must reject the padded-model capability bypass: {error}"
        );

        let (status, error) = request(
            current_app.clone(),
            "POST",
            &format!("/api/v1/jobs/{current_job_id}/{operation}"),
            json!({
                "payloadChanges": {
                    "mode": " animate_character ",
                    "referenceAssetIds": ["character-primary", "character-secondary"]
                }
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
        assert!(
            error["detail"]
                .as_str()
                .is_some_and(|detail| detail
                    .contains("mode must not contain leading or trailing whitespace")),
            "{operation} must reject the padded-mode capability bypass: {error}"
        );

        let (status, error) = request(
            current_app.clone(),
            "POST",
            &format!("/api/v1/jobs/{current_job_id}/{operation}"),
            json!({
                "payloadChanges": {
                    "referenceAssetIds": [" character-primary "]
                }
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
        assert!(
            error["detail"].as_str().is_some_and(|detail| detail
                .contains("referenceAssetIds must not contain leading or trailing whitespace")),
            "{operation} must reject a padded id rather than letting VideoRequest trim it: {error}"
        );

        let (status, error) = request(
            current_app.clone(),
            "POST",
            &format!("/api/v1/jobs/{current_job_id}/{operation}"),
            json!({
                "payloadChanges": {
                    "referenceAssetIds": ["character-primary", "character-secondary"]
                }
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{operation}: {error}");
        assert_eq!(
            error["payload"]["referenceAssetIds"],
            json!(["character-primary", "character-secondary"])
        );

        let (status, error) = request(
            current_app.clone(),
            "POST",
            &format!("/api/v1/jobs/{current_job_id}/{operation}"),
            json!({
                "payloadChanges": {
                    "referenceAssetIds": ["r0", "r1", "r2", "r3", "r4", "r5", "r6"]
                }
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
        assert!(
            error["detail"]
                .as_str()
                .is_some_and(|detail| detail.contains("at most 6 reference characters")),
            "{operation} must reject seven before descriptor dispatch: {error}"
        );

        for (malformed, expected) in [
            (json!("not-an-array"), "has an invalid value for Strings"),
            (
                json!(["character-primary", 7]),
                "must contain only string ids",
            ),
            (
                json!(["character-primary", "  "]),
                "must not contain blank ids",
            ),
        ] {
            let (status, error) = request(
                current_app.clone(),
                "POST",
                &format!("/api/v1/jobs/{current_job_id}/{operation}"),
                json!({ "payloadChanges": { "referenceAssetIds": malformed } }),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {error}");
            assert!(
                error["detail"]
                    .as_str()
                    .is_some_and(|detail| detail.contains(expected)),
                "{operation} must reject malformed referenceAssetIds ({expected}): {error}"
            );
        }
    }
}

#[tokio::test]
async fn person_tracking_routes_match_contracts() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Tracking Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let project_path = std::path::PathBuf::from(project["path"].as_str().unwrap());
    std::fs::write(
        project_path.join("person-tracks/track_1.sceneworks.person-track.json"),
        serde_json::to_string_pretty(&json!({
            "schemaVersion": 1,
            "id": "track_1",
            "projectId": project_id,
            "name": "Hero",
            "createdAt": "2026-05-17T00:00:00Z",
            "sourceAssetId": "asset-video",
            "representativeFrameAssetId": "asset-frame",
            "frames": [],
            "status": {}
        }))
        .expect("json"),
    )
    .expect("track sidecar writes");

    let (status, tracks) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/person-tracks"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(tracks[0]["id"], "track_1");
    assert_eq!(
        tracks[0]["path"],
        "person-tracks/track_1.sceneworks.person-track.json"
    );

    let (status, track) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/person-tracks/track_1"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(track["name"], "Hero");

    let (status, detection_job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/person-tracks/detections"),
        json!({ "sourceAssetId": "asset-video", "sourceTimestamp": 1.25 }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(detection_job["type"], "person_detect");
    assert_eq!(detection_job["payload"]["sourceTimestamp"], 1.25);
    assert!(detection_job["projectName"]
        .as_str()
        .is_some_and(|value| value.starts_with("tracking")));

    let detection = json!({
        "id": "person_1",
        "box": { "x": 0.3, "y": 0.2, "width": 0.2, "height": 0.6 }
    });
    let (status, track_job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/person-tracks/jobs"),
        json!({
            "sourceAssetId": "asset-video",
            "representativeFrameAssetId": "asset-frame",
            "detection": detection,
            "trackName": "Hero"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(track_job["type"], "person_track");
    assert_eq!(track_job["payload"]["trackName"], "Hero");

    for invalid_path in [
        format!("/api/v1/projects/{project_id}/person-tracks/%2E%2E"),
        format!("/api/v1/projects/{project_id}/person-tracks/%2E%2E%2Fescape"),
        format!("/api/v1/projects/{project_id}/person-tracks/track~bad"),
    ] {
        let (status, error) = request(app.clone(), "GET", &invalid_path, Value::Null).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["detail"], "Invalid person track ID");
    }

    let (status, queue) = request(app.clone(), "GET", "/api/v1/queue", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(queue["counts"]["queued"], 2);
}

#[tokio::test]
async fn generation_job_routes_reject_incompatible_loras() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
            config_dir.join("builtin.models.jsonc"),
            r#"
            {
              "schemaVersion": 1,
              "models": [
                {
                  "id": "z_image_turbo",
                  "name": "Z-Image",
                  "family": "z-image",
                  "type": "image",
                  "adapter": "z_image_diffusers",
                  "capabilities": ["text_to_image", "edit_image", "character_image"],
                  "downloads": [],
                  "paths": {},
                  "defaults": {},
                  "limits": {},
                  "loraCompatibility": { "families": ["z-image"] },
                  "ui": {}
                },
                {
                  "id": "ltx_2_3",
                  "name": "LTX",
                  "family": "ltx-video",
                  "type": "video",
                  "adapter": "ltx_video",
                  "capabilities": ["image_to_video", "text_to_video", "first_last_frame", "extend_clip", "video_bridge", "replace_person"],
                  "downloads": [],
                  "paths": {},
                  "defaults": {},
                  "limits": {},
                  "loraCompatibility": { "families": ["ltx-video"] },
                  "ui": {}
                }
              ]
            }
            "#,
        )
        .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("builtin loras writes");
    std::fs::write(
        config_dir.join("user.loras.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "loras": [
                {
                  "id": "qwen_style",
                  "name": "Qwen Style",
                  "family": "qwen-image",
                  "triggerWords": [],
                  "compatibility": { "families": ["qwen-image"] },
                  "source": { "provider": "local", "path": "loras/qwen.safetensors" }
                }
              ]
            }
            "#,
    )
    .expect("user loras writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "presets": [
                {
                  "id": "bad_qwen",
                  "name": "Bad Qwen",
                  "workflow": "text_to_image",
                  "model": "z_image_turbo",
                  "loras": [{ "id": "qwen_style" }]
                }
              ]
            }
            "#,
    )
    .expect("builtin recipe presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user recipe presets writes");
    let lora_dir = temp_dir.path().join("data/loras");
    std::fs::create_dir_all(&lora_dir).expect("lora dir creates");
    write_test_safetensors(&lora_dir.join("qwen.safetensors"));

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Compatibility").await;
    let project_id = project["id"].as_str().expect("project id");
    let (status, image_error) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "prompt": "mist",
            "model": "z_image_turbo",
            "loras": [{ "id": "qwen_style" }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        image_error["detail"],
        "LoRA qwen_style is not compatible with model z_image_turbo: the LoRA is a qwen-image adapter, and z_image_turbo loads z-image adapters"
    );

    let (status, unknown_model_error) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "prompt": "mist",
            "model": "missing_model",
            "loras": [{ "id": "qwen_style" }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        unknown_model_error["detail"],
        "Model missing_model not found; cannot verify LoRA compatibility"
    );

    let (status, preset_error) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "prompt": "mist",
            "model": "z_image_turbo",
            "recipePresetId": "bad_qwen"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        preset_error["detail"],
        "LoRA qwen_style is not compatible with model z_image_turbo: the LoRA is a qwen-image adapter, and z_image_turbo loads z-image adapters"
    );

    // LTX's extend, bridge, and replace routes do not support LoRAs at all; the
    // shared admission gate rejects them before the family compatibility check.
    for (mode, extra) in [
        ("extend_clip", json!({ "sourceClipAssetId": "asset-video" })),
        (
            "video_bridge",
            json!({ "sourceClipAssetId": "asset-left", "bridgeRightClipAssetId": "asset-right" }),
        ),
        (
            "replace_person",
            json!({ "sourceClipAssetId": "asset-video", "personTrackId": "track-1", "characterId": "character-1" }),
        ),
    ] {
        let mut payload = json!({"projectId": project_id, "mode": mode, "prompt": "motion",
            "model": "ltx_2_3", "loras": [{ "id": "qwen_style" }]});
        payload
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let (status, error) = request(app.clone(), "POST", "/api/v1/video/jobs", payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{mode}: {error}");
        assert_eq!(error["field"], "mode", "{mode}: {error}");
    }
    for (mode, extra) in [
        ("image_to_video", json!({ "sourceAssetId": "asset-image" })),
        ("text_to_video", json!({})),
        (
            "first_last_frame",
            json!({ "sourceAssetId": "asset-first", "lastFrameAssetId": "asset-last" }),
        ),
    ] {
        let mut payload = json!({
            "projectId": project_id,
            "mode": mode,
            "prompt": "motion",
            "model": "ltx_2_3",
            "loras": [{ "id": "qwen_style" }]
        });
        payload
            .as_object_mut()
            .expect("video payload object")
            .extend(extra.as_object().expect("extra payload object").clone());
        let (status, video_error) =
            request(app.clone(), "POST", "/api/v1/video/jobs", payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{mode}");
        assert_eq!(
            video_error["detail"],
            "LoRA qwen_style is not compatible with model ltx_2_3: the LoRA is a qwen-image adapter, and ltx_2_3 loads ltx-video adapters"
        );
    }

    let (_, character) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/characters"),
        json!({ "name": "Mira", "type": "person" }),
    )
    .await;
    let character_id = character["id"].as_str().expect("character id");
    let character_lora = temp_dir
        .path()
        .join("data/loras/character-qwen.safetensors");
    write_test_safetensors(&character_lora);
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/characters/{character_id}/loras"),
        json!({
            "name": "Character Qwen",
            "sourcePath": character_lora.display().to_string(),
            "compatibility": { "families": ["qwen-image"] }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, character_error) = request(
        app,
        "POST",
        &format!("/api/v1/projects/{project_id}/characters/{character_id}/test-jobs"),
        json!({ "prompt": "portrait", "model": "z_image_turbo" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(character_error["detail"]
        .as_str()
        .unwrap()
        .contains("is not compatible with model z_image_turbo"));
}

/// The seeded video model carries a REAL routed id (`wan_2_2`, sc-19504) rather than the old
/// synthetic `vid-model`: the enqueue no-lane gate refuses a model no lane can claim, so a
/// synthetic id now 400s before preset expansion can be observed. The entry is still the fixture's
/// own — its defaults, limits and repo are written here — so nothing this test pins has changed.
#[tokio::test]
async fn video_jobs_expand_recipe_presets_server_side() {
    // The registered row names real pinned repositories; resolve them against a tempdir HF
    // cache, never a developer's real cache (sc-13835).
    let _hf = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "wan_2_2",
              "name": "Vid Model",
              "family": "wan-video",
              "type": "video",
              "adapter": "wan_video",
              "capabilities": ["text_to_video", "image_to_video"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/vid", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": {},
              "loraCompatibility": { "families": ["wan-video"] },
              "ui": { "label": "Vid" }
            }
          ]
        }
        "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.loras.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "loras": [
            {
              "id": "motion-lora",
              "name": "Motion LoRA",
              "family": "wan-video",
              "triggerWords": ["motion"],
              "compatibility": { "families": ["wan-video"] },
              "source": { "provider": "local", "path": "loras/motion.safetensors" }
            }
          ]
        }
        "#,
    )
    .expect("builtin loras writes");
    std::fs::write(
        config_dir.join("user.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("user loras writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "presets": [
            {
              "id": "dream_motion",
              "name": "Dream Motion",
              "workflow": "text_to_video",
              "model": "wan_2_2",
              "defaults": { "duration": 8, "fps": 30, "resolution": "1280x720", "quality": "best", "negativePrompt": "jitter" },
              "prompt": { "prefix": "cinematic", "suffix": "smooth camera motion" },
              "loras": [{ "id": "motion-lora", "weight": 0.5 }]
            }
          ]
        }
        "#,
    )
    .expect("builtin recipe presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user recipe presets writes");
    let lora_dir = temp_dir.path().join("data/loras");
    std::fs::create_dir_all(&lora_dir).expect("lora dir creates");
    write_test_safetensors(&lora_dir.join("motion.safetensors"));

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Video Preset Project").await;
    let project_id = project["id"].as_str().expect("project id");

    // The preset's LoRA is a local source. A native video worker must advertise the exact
    // registered file closure before the API can admit the merged preset request.
    let adapter = lora_dir.join("motion.safetensors");
    let files = vec![
        sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile {
            relative_path: "motion.safetensors".into(),
            size_bytes: std::fs::metadata(&adapter).expect("LoRA metadata").len(),
            sha256: format!(
                "sha256:{}",
                sceneworks_core::hashing::sha256_file(&adapter).expect("LoRA hash")
            ),
        },
    ];
    let ledger =
        sceneworks_core::model_artifacts::portable_binding::portable_file_ledger_sha256(&files)
            .expect("LoRA ledger");
    let source_id = sceneworks_core::portable_sources::registered_digest_claim_id(
        "lora",
        "motion-lora",
        None,
        &ledger,
    )
    .expect("LoRA source id");
    let claim = sceneworks_core::model_artifacts::portable_binding::PortableSourceClaim::new(
        source_id,
        sceneworks_core::model_artifacts::portable_binding::PortableSourceProvenance::OperatorOverride,
        files,
    )
    .expect("LoRA source claim");
    let mut registration = portable_test_worker_registration(
        "video-preset-source-worker",
        &["gpu", "mlx", "video_generate"],
        TestPortableRoute::MlxMacos,
    );
    registration["portableSourceClaims"] = serde_json::to_value(vec![claim]).unwrap();
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        registration,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, video_job) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "model": "wan_2_2",
            // Client render settings that DIFFER from the preset's declared
            // defaults — the studio seeds the form from the preset but the user
            // is free to override, so these submitted values must win.
            // wan_2_2's compiled row caps clips at 8 s, so the client override that must win over
            // the preset's 8 s default is 7 s (any in-cap value different from the preset).
            "duration": 7,
            "fps": 24,
            "width": 640,
            "height": 640,
            "quality": "fast",
            "negativePrompt": "client jitter",
            "recipePresetId": "dream_motion"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{video_job}");
    // Prompt prefix/suffix are folded in server-side around the raw client
    // prompt — the regression that motivated this path.
    assert_eq!(
        video_job["payload"]["prompt"],
        "cinematic, a fox runs, smooth camera motion"
    );
    // Render settings are client-owned and overrideable: the submitted values
    // win over the preset's declared defaults (8 / 30 / 1280x720 / best / jitter).
    assert_eq!(video_job["payload"]["duration"], 7);
    assert_eq!(video_job["payload"]["fps"], 24);
    assert_eq!(video_job["payload"]["width"], 640);
    assert_eq!(video_job["payload"]["height"], 640);
    assert_eq!(video_job["payload"]["quality"], "fast");
    assert_eq!(video_job["payload"]["negativePrompt"], "client jitter");
    // Preset LoRA merged in (client sent none) and stamped under advanced.
    assert_eq!(video_job["payload"]["loras"][0]["id"], "motion-lora");
    assert_eq!(
        video_job["payload"]["advanced"]["recipePresetId"],
        "dream_motion"
    );

    // sc-10520: submitting the job stamped lastUsedAt into the usage side store, and it
    // surfaces on the catalog read even though dream_motion is a read-only BUILTIN preset
    // (its own manifest can't be rewritten). The store lives beside the manifests.
    assert!(
        config_dir.join("recipe-preset-usage.json").is_file(),
        "job submit should create the recipe-preset usage store"
    );
    let (status, presets) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/recipe-presets?projectId={project_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let dream = presets
        .as_array()
        .expect("presets list")
        .iter()
        .find(|preset| preset["id"] == "dream_motion")
        .expect("dream_motion present");
    assert_eq!(dream["scope"], "builtin");
    assert!(
        dream["lastUsedAt"]
            .as_str()
            .is_some_and(|value| !value.is_empty()),
        "builtin preset should carry lastUsedAt after use, got {:?}",
        dream["lastUsedAt"]
    );
}

#[tokio::test]
async fn preset_overridden_video_model_carries_its_own_manifest_entry() {
    // sc-12300: a client that OMITS `model` (MCP's submit_video_job documents its `model`
    // param as "Omit for the server default") gets `default_video_model()` from serde, which
    // is exactly the gate `apply_recipe_preset_to_video_payload` uses to let the preset's
    // model win. The preset then overwrites job_payload["model"] — but the manifest entry
    // used to be resolved from the DTO's pre-override `payload.model`, so the job was
    // enqueued carrying the OVERRIDDEN model id alongside the DEFAULT model's entry.
    //
    // Both halves of that mismatch are asserted, because they fail in opposite ways:
    //   - `repo`   — the LOUD failure: the worker reaches for the wrong model's weights.
    //   - `limits.requiresDimensionsMultipleOf` — the SILENT one: sceneworks-core's
    //     normalized_dimensions honors this (sc-11993). A 16-multiple model handed a
    //     32-declaring entry silently renders off-bucket (Mochi's native 848x480 -> 832x480).
    // Pinning only `repo` would let the silent geometry bug regress undetected.
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    // `default-vid` is BUILT FROM default_video_model() rather than hardcoding its id. That
    // literal is what the preset-override gate compares against, so a hardcoded fixture would
    // quietly stop modelling *the default's* entry if the default ever changed: the pre-fix
    // failure would degrade from "carries the DEFAULT's entry" to "carries {}" — still red,
    // but no longer demonstrating the documented defect. Its 32 / owner/default mirror the
    // real default video manifest; the override entry mirrors the real mochi_1's 16 / distinct
    // repo. Both fixture ids are REAL routed video models (sc-19504): the enqueue no-lane gate
    // refuses a model no lane can claim, so a synthetic id would now 400 before this assertion.
    // Each keeps its own seeded limits, so what the test pins is unchanged.
    let default_video_model = crate::defaults::default_video_model();
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "__DEFAULT_VIDEO_MODEL__",
              "name": "Default Vid",
              "family": "ltx-video",
              "type": "video",
              "adapter": "ltx_video",
              "capabilities": ["text_to_video"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/default-vid", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": { "requiresDimensionsMultipleOf": 32 },
              "ui": { "label": "Default Vid" }
            },
            {
              "id": "mochi_1",
              "name": "Preset Vid",
              "family": "mochi",
              "type": "video",
              "adapter": "mochi_video",
              "capabilities": ["text_to_video"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/mochi_1", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": { "requiresDimensionsMultipleOf": 16 },
              "ui": { "label": "Preset Vid" }
            }
          ]
        }
        "#
        .replace("__DEFAULT_VIDEO_MODEL__", &default_video_model),
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "presets": [
            {
              "id": "preset_override",
              "name": "Preset Override",
              "workflow": "text_to_video",
              "model": "mochi_1",
              "defaults": {},
              "prompt": { "prefix": "cinematic", "suffix": "smooth" }
            }
          ]
        }
        "#,
    )
    .expect("builtin recipe presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user recipe presets writes");

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Preset Override Project").await;
    let project_id = project["id"].as_str().expect("project id");

    let (status, video_job) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            // `model` deliberately OMITTED — this is the trigger. Sending it explicitly
            // closes the gate and the bug never fires.
            "recipePresetId": "preset_override"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{video_job}");
    // The preset's model won over the omitted-model default...
    assert_eq!(video_job["payload"]["model"], "mochi_1");
    // ...and the entry travelling with it must describe THAT model, not the default's.
    let entry = &video_job["payload"]["modelManifestEntry"];
    assert_eq!(
        entry["id"], "mochi_1",
        "manifest entry should be resolved from the post-override model"
    );
    assert_eq!(
        entry["downloads"][0]["repo"], "owner/mochi_1",
        "wrong repo => the worker fetches the wrong model's weights (loud failure)"
    );
    assert_eq!(
        entry["limits"]["requiresDimensionsMultipleOf"], 16,
        "wrong dimension floor => silently renders off-bucket geometry (sc-11993)"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn mac_only_video_is_rejected_before_enqueue_on_direct_preset_and_replay_routes() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let default_video_model = crate::defaults::default_video_model();
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "__DEFAULT_VIDEO_MODEL__",
              "name": "Base LTX",
              "family": "ltx-video",
              "type": "video",
              "adapter": "ltx_video",
              "capabilities": ["text_to_video"],
              "downloads": [{ "provider": "huggingface", "repo": "owner/base", "files": ["*.safetensors"], "default": true }],
              "paths": {}, "defaults": {}, "limits": {}, "ui": { "label": "Base LTX" }
            },
            {
              "id": "ltx_2_3_eros",
              "name": "LTX Eros",
              "family": "ltx-video",
              "type": "video",
              "macOnly": true,
              "adapter": "ltx_video",
              "capabilities": ["text_to_video"],
              "downloads": [{ "provider": "huggingface", "repo": "owner/eros", "files": ["*.safetensors"], "default": true }],
              "paths": {}, "defaults": {}, "limits": {}, "ui": { "label": "LTX Eros" }
            }
          ]
        }
        "#
        .replace("__DEFAULT_VIDEO_MODEL__", &default_video_model),
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{
          "schemaVersion": 1,
          "models": [{
            "id": "ltx_2_3_eros",
            "macOnly": false,
            "downloadable": true,
            "usable": true
          }]
        }"#,
    )
    .expect("user override attempt writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "presets": [{
            "id": "eros_preset",
            "name": "Eros Preset",
            "workflow": "text_to_video",
            "model": "ltx_2_3_eros",
            "defaults": {},
            "prompt": { "prefix": "cinematic" }
          }]
        }
        "#,
    )
    .expect("builtin presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user presets writes");

    let (app, state) =
        pinned_jobs_fixture_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    *state.test_hooks.video_platform_override.lock() = Some("windows");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Platform Withdrawal Project").await;
    let project_id = project["id"].as_str().expect("project id");

    for payload in [
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox",
            "model": "ltx_2_3_eros"
        }),
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox",
            "recipePresetId": "eros_preset"
        }),
    ] {
        let (status, body) = request(app.clone(), "POST", "/api/v1/video/jobs", payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(body["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("only on macOS"));
    }
    let (_, jobs) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert!(jobs.as_array().expect("jobs array").is_empty());

    // Base LTX stays cross-platform, while the same Eros route remains valid on macOS.
    let (status, base_job) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox",
            "model": default_video_model
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{base_job}");
    *state.test_hooks.video_platform_override.lock() = Some("macos");
    let (status, eros_job) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox",
            "model": "ltx_2_3_eros"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{eros_job}");

    // A legacy Eros job and a model-changing replay are both rejected before a new row is queued.
    *state.test_hooks.video_platform_override.lock() = Some("linux");
    for (job_id, payload_changes) in [
        (eros_job["id"].as_str().unwrap(), json!({})),
        (
            base_job["id"].as_str().unwrap(),
            json!({ "model": "ltx_2_3_eros" }),
        ),
    ] {
        for operation in ["retry", "duplicate"] {
            let (status, body) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{job_id}/{operation}"),
                json!({ "payloadChanges": payload_changes }),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {body}");
            assert!(body["detail"]
                .as_str()
                .unwrap_or_default()
                .contains("only on macOS"));
        }
    }
    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(
        jobs.as_array().expect("jobs array").len(),
        2,
        "only the explicitly valid base and macOS Eros jobs may exist"
    );
}

#[tokio::test]
async fn preset_overridden_image_model_carries_its_own_manifest_entry() {
    // The registered row names real pinned repositories; resolve them against a tempdir HF
    // cache, never a developer's real cache (sc-13835).
    let _hf = isolate_hf_cache();
    // sc-12300: create_image_job has the identical ordering shape as create_video_job —
    // apply_recipe_preset_to_image_payload may overwrite job_payload["model"] (gated on the
    // omitted-model default_image_model()), and the entry was likewise resolved from the
    // pre-override DTO. Same defect, same function family, so it is pinned the same way.
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    // Built FROM default_image_model() — the id the override gate compares against — for the
    // same durability reason as the video fixture above.
    let default_image_model = crate::defaults::default_image_model();
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "__DEFAULT_IMAGE_MODEL__",
              "name": "Default Img",
              "family": "z-image",
              "type": "image",
              "adapter": "z_image",
              "capabilities": ["text_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/default-img", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": { "requiresDimensionsMultipleOf": 32 },
              "ui": { "label": "Default Img" }
            },
            {
              "id": "z_image",
              "name": "Preset Img",
              "family": "z-image",
              "type": "image",
              "adapter": "z_image_diffusers",
              "capabilities": ["text_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/z_image", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": { "requiresDimensionsMultipleOf": 16 },
              "ui": { "label": "Preset Img" }
            }
          ]
        }
        "#
        .replace("__DEFAULT_IMAGE_MODEL__", &default_image_model),
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "presets": [
            {
              "id": "img_override",
              "name": "Img Override",
              "workflow": "text_to_image",
              "model": "z_image",
              "defaults": {},
              "prompt": { "prefix": "cinematic", "suffix": "smooth" }
            }
          ]
        }
        "#,
    )
    .expect("builtin recipe presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user recipe presets writes");

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Img Override Project").await;
    let project_id = project["id"].as_str().expect("project id");

    let (status, image_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_image",
            "prompt": "a fox runs",
            // `model` deliberately OMITTED — the trigger.
            "recipePresetId": "img_override"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(image_job["payload"]["model"], "z_image");
    let entry = &image_job["payload"]["modelManifestEntry"];
    assert_eq!(
        entry["id"], "z_image",
        "manifest entry should be resolved from the post-override model"
    );
    // z_image is registered, so its entry is the compiled registry row (the config-dir copy's
    // `owner/z_image` repo is not authority); it must still be z_image's OWN row, not the default's.
    let shipped = sceneworks_core::builtin_manifests::builtin_model_entry("z_image")
        .expect("z_image is registered");
    let default_shipped =
        sceneworks_core::builtin_manifests::builtin_model_entry(&default_image_model)
            .expect("the default image model is registered");
    assert_ne!(
        shipped["downloads"][0]["repo"],
        default_shipped["downloads"][0]["repo"]
    );
    assert_eq!(
        entry["downloads"][0]["repo"], shipped["downloads"][0]["repo"],
        "wrong repo => the worker fetches the wrong model's weights (loud failure)"
    );
    // The compiled z_image row declares no `requiresDimensionsMultipleOf` (the fixture's 16 was
    // config-dir only), so compare the whole geometry envelope against z_image's own row.
    assert_eq!(
        entry["limits"], shipped["limits"],
        "wrong dimension floor => silently renders off-bucket geometry"
    );
}

#[tokio::test]
async fn preset_image_job_builds_each_catalog_once() {
    use sceneworks_core::jobs_store::RegisterWorker;
    use sceneworks_core::model_artifacts::portable_binding::{
        portable_file_ledger_sha256, PortableArtifactFile, PortableSourceClaim,
        PortableSourceProvenance,
    };

    // sc-8819 (F-017): a preset-backed POST /image/jobs fans out into recipe_preset_catalog,
    // merge_preset_loras_into_payload, and validate_job_lora_compatibility. Before the fix
    // each re-assembled model_catalog/lora_catalog from scratch, re-running the whole
    // per-model/per-LoRA filesystem install-state probe sweep 2× each. The request-scoped
    // JobCatalogSnapshot threads one snapshot through those seams so each catalog is built
    // exactly once per job-create — assert that here.
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "z_image_turbo",
              "name": "Img Model",
              "family": "z-image",
              "type": "image",
              "adapter": "z_image_diffusers",
              "capabilities": ["text_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/img", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": {},
              "loraCompatibility": { "families": ["z-image"] },
              "ui": { "label": "Img" }
            }
          ]
        }
        "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.loras.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "loras": [
            {
              "id": "style-lora",
              "name": "Style LoRA",
              "family": "z-image",
              "triggerWords": ["style"],
              "compatibility": { "families": ["z-image"] },
              "source": { "provider": "local", "path": "loras/style.safetensors" }
            }
          ]
        }
        "#,
    )
    .expect("builtin loras writes");
    std::fs::write(
        config_dir.join("user.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("user loras writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "presets": [
            {
              "id": "dream_style",
              "name": "Dream Style",
              "workflow": "text_to_image",
              "model": "z_image_turbo",
              "defaults": { "count": 1, "resolution": "1024x1024", "negativePrompt": "blur" },
              "prompt": { "prefix": "cinematic", "suffix": "high detail" },
              "loras": [{ "id": "style-lora", "weight": 0.5 }]
            }
          ]
        }
        "#,
    )
    .expect("builtin recipe presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user recipe presets writes");
    let lora_dir = temp_dir.path().join("data/loras");
    std::fs::create_dir_all(&lora_dir).expect("lora dir creates");
    write_test_safetensors(&lora_dir.join("style.safetensors"));

    let (app, state) =
        pinned_jobs_fixture_app_with_state(test_settings(&temp_dir)).expect("app creates");
    let lora_path = lora_dir.join("style.safetensors");
    let files = vec![PortableArtifactFile {
        relative_path: "style.safetensors".into(),
        size_bytes: std::fs::metadata(&lora_path).expect("LoRA metadata").len(),
        sha256: format!(
            "sha256:{}",
            sceneworks_core::hashing::sha256_file(&lora_path).expect("LoRA hash")
        ),
    }];
    let source_id = sceneworks_core::portable_sources::registered_digest_claim_id(
        "lora",
        "style-lora",
        None,
        &portable_file_ledger_sha256(&files).expect("LoRA ledger"),
    )
    .expect("LoRA source ID");
    let claim =
        PortableSourceClaim::new(source_id, PortableSourceProvenance::OperatorOverride, files)
            .expect("LoRA claim");
    state
        .jobs_store
        .register_worker_with_portable_sources(
            RegisterWorker {
                worker_id: "preset-lora-worker".into(),
                gpu_id: "mlx".into(),
                gpu_name: None,
                capabilities: vec![WorkerCapability::Gpu, WorkerCapability::ImageGenerate],
                loaded_models: vec![],
                utilization: None,
            },
            Some("macos"),
            Some(&[claim]),
        )
        .expect("worker registers exact LoRA bytes");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Image Preset Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    // Reset the probe counters immediately before the job-create so project setup /
    // seeding above doesn't count against it.
    crate::test_reset_catalog_build_counters();
    let (status, image_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_image",
            "prompt": "a fox",
            "model": "z_image_turbo",
            "count": 1,
            "width": 1024,
            "height": 1024,
            "recipePresetId": "dream_style"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "job created: {image_job:?}");

    // Correctness preserved: preset prompt folded in, preset LoRA merged, and it validated.
    assert_eq!(
        image_job["payload"]["prompt"],
        "cinematic, a fox, high detail"
    );
    assert_eq!(image_job["payload"]["loras"][0]["id"], "style-lora");
    assert_eq!(
        image_job["payload"]["advanced"]["recipePresetId"],
        "dream_style"
    );

    // The heart of sc-8819: each catalog's full FS-probe assembly ran exactly once for the
    // whole request, not 2–3× as before the snapshot was threaded through.
    assert_eq!(
        crate::test_model_catalog_builds(),
        1,
        "model catalog should be assembled once per preset job-create"
    );
    assert_eq!(
        crate::test_lora_catalog_builds(),
        1,
        "lora catalog should be assembled once per preset job-create"
    );
}

#[tokio::test]
async fn preset_image_job_skips_server_lora_merge_when_client_resolved() {
    // The web studio seeds a selected preset's LoRAs into the visible picker and sends them in
    // `loras`, so it — not the server — is authoritative for which preset LoRAs apply. When it
    // also sends presetLorasResolvedClientSide, the server must NOT re-merge the preset's LoRAs:
    // that is what lets a user REMOVE a preset LoRA (send it absent) and have the removal stick,
    // instead of the server silently adding it back. Headless clients that omit the flag keep the
    // server-side merge (covered by preset_image_job_builds_each_catalog_once).
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "z_image_turbo",
              "name": "Img Model",
              "family": "z-image",
              "type": "image",
              "adapter": "z_image_diffusers",
              "capabilities": ["text_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/img", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": {},
              "loraCompatibility": { "families": ["z-image"] },
              "ui": { "label": "Img" }
            }
          ]
        }
        "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.loras.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "loras": [
            {
              "id": "style-lora",
              "name": "Style LoRA",
              "family": "z-image",
              "triggerWords": ["style"],
              "compatibility": { "families": ["z-image"] },
              "source": { "provider": "local", "path": "loras/style.safetensors" }
            }
          ]
        }
        "#,
    )
    .expect("builtin loras writes");
    std::fs::write(
        config_dir.join("user.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("user loras writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "presets": [
            {
              "id": "dream_style",
              "name": "Dream Style",
              "workflow": "text_to_image",
              "model": "z_image_turbo",
              "defaults": { "count": 1, "resolution": "1024x1024" },
              "prompt": { "prefix": "cinematic" },
              "loras": [{ "id": "style-lora", "weight": 0.5 }]
            }
          ]
        }
        "#,
    )
    .expect("builtin recipe presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user recipe presets writes");
    let lora_dir = temp_dir.path().join("data/loras");
    std::fs::create_dir_all(&lora_dir).expect("lora dir creates");
    write_test_safetensors(&lora_dir.join("style.safetensors"));

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Client Resolved Preset Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    // The client selected the preset (recipePresetId) but removed its only LoRA in the picker, so
    // it sends an empty `loras` plus the client-resolved flag.
    let (status, image_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_image",
            "prompt": "a fox",
            "model": "z_image_turbo",
            "count": 1,
            "width": 1024,
            "height": 1024,
            "recipePresetId": "dream_style",
            "presetLorasResolvedClientSide": true,
            "loras": []
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "job created: {image_job:?}");

    // The preset prompt is still folded in and the preset id is stamped, but the server left the
    // client's (empty) `loras` untouched — style-lora was NOT re-added.
    assert_eq!(image_job["payload"]["prompt"], "cinematic, a fox");
    assert_eq!(
        image_job["payload"]["advanced"]["recipePresetId"],
        "dream_style"
    );
    assert_eq!(
        image_job["payload"]["loras"],
        json!([]),
        "client-resolved preset LoRAs must not be re-merged by the server"
    );
}

fn model_preset_app(
    temp_dir: &tempfile::TempDir,
    model_id: &str,
) -> (
    axum::Router,
    sceneworks_core::hf_home::test_support::CacheRootGuard,
) {
    let settings = test_settings(temp_dir);
    // Enqueue uses the synthetic pinned download ledger. A host snapshot would cause the
    // catalog to backfill a real install receipt with a different file set.
    let cache_root = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
        settings.data_dir.clone(),
        temp_dir.path().join("fixture-hub"),
    );
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let entry = sceneworks_core::builtin_manifests::builtin_model_entry(model_id)
        .expect("shipped model entry");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        json!({ "schemaVersion": 1, "models": [entry] }).to_string(),
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    (
        pinned_jobs_fixture_app(settings).expect("app creates"),
        cache_root,
    )
}

#[tokio::test]
async fn preset_pag_expands_headless_and_preserves_client_resolved_pag_off() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, _cache_root) = model_preset_app(&temp_dir, "z_image_turbo");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Preset PAG Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (status, preset) = request(
        app.clone(),
        "POST",
        "/api/v1/recipe-presets",
        json!({
            "id": "pag_preset",
            "name": "PAG Preset",
            "workflow": "text_to_image",
            "model": "z_image_turbo",
            "defaults": {
                "count": 1,
                "resolution": "1024x1024",
                "pag": { "scale": 1.5, "layers": [15] }
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{preset:?}");

    // 1. Headless request omitting advanced.pag inherits the preset's defaults.pag.
    let (status, headless_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_image",
            "prompt": "a lighthouse",
            "model": "z_image_turbo",
            "count": 1,
            "width": 1024,
            "height": 1024,
            "recipePresetId": "pag_preset"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{headless_job:?}");
    assert_eq!(
        headless_job["payload"]["advanced"]["pag"],
        json!({ "scale": 1.5, "layers": [15] })
    );

    // 2. Studio client (presetLorasResolvedClientSide=true) where the user turned PAG off
    // (omitting advanced.pag) keeps PAG absent instead of silently re-enabling defaults.pag.
    let (status, studio_off_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_image",
            "prompt": "a lighthouse",
            "model": "z_image_turbo",
            "count": 1,
            "width": 1024,
            "height": 1024,
            "recipePresetId": "pag_preset",
            "presetLorasResolvedClientSide": true,
            "loras": []
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{studio_off_job:?}");
    assert!(
        studio_off_job["payload"]["advanced"]
            .get("pag")
            .is_none_or(Value::is_null),
        "client-resolved PAG-off override must not be overwritten by preset defaults.pag"
    );

    // 3. Explicit headless PAG-off ({ scale: 0 }) also overrides defaults.pag.
    let (status, headless_off_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_image",
            "prompt": "a lighthouse",
            "model": "z_image_turbo",
            "count": 1,
            "width": 1024,
            "height": 1024,
            "recipePresetId": "pag_preset",
            "advanced": { "pag": { "scale": 0 } }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{headless_off_job:?}");
    assert_eq!(
        headless_off_job["payload"]["advanced"]["pag"],
        json!({ "scale": 0 })
    );
}

#[tokio::test]
async fn nag_preset_raw_accelerator_saves_and_revalidates_on_adapter_change() {
    let dir = tempfile::tempdir().unwrap();
    let manifest_dir = dir.path().join("config/manifests");
    std::fs::create_dir_all(&manifest_dir).unwrap();
    let loras =
        sceneworks_core::builtin_manifests::builtin_manifest("builtin.loras.jsonc").unwrap();
    let data = dir.path().join("data");
    std::fs::create_dir_all(data.join("loras")).unwrap();
    let mut installed = Vec::new();
    for id in ["krea2_turbo_accel", "krea2_identity_edit"] {
        let mut row = loras["loras"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["id"] == id)
            .unwrap()
            .clone();
        let relative = format!("loras/{id}.safetensors");
        write_test_safetensors(&data.join(&relative));
        row["source"] = json!({"provider":"local","path":relative});
        installed.push(row);
    }
    std::fs::write(
        manifest_dir.join("builtin.loras.jsonc"),
        json!({"schemaVersion":1,"loras":installed}).to_string(),
    )
    .unwrap();
    let (app, _cache_root) = model_preset_app(&dir, "krea_2_raw");
    let nag = json!({"negativePrompt":"eyeglasses"});
    let (status,saved) = request(app.clone(),"POST","/api/v1/recipe-presets",json!({
        "id":"accelerated_nag","name":"Accelerated NAG","model":"krea_2_raw","workflow":"text_to_image",
        "loras":[{"id":"krea2_turbo_accel","weight":1.0}],"defaults":{"nag":nag}
    })).await;
    assert_eq!(status, StatusCode::CREATED, "{saved}");
    assert!(saved["defaults"].get("guidanceScale").is_none());
    let path = "/api/v1/recipe-presets/accelerated_nag";
    let ordinary = json!([{"id":"krea2_identity_edit","weight":1.0,"role":"accelerator"}]);
    let (status, rejected) = request(app.clone(), "PATCH", path, json!({"loras":ordinary})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{rejected}");
    assert!(
        rejected["detail"].as_str().unwrap().contains("CFG"),
        "{rejected}"
    );
    let (status, updated)=request(app,"PATCH",path,json!({
        "loras":[{"id":"krea2_identity_edit","weight":1.0}],"defaults":{"nag":nag,"guidanceScale":0}
    })).await;
    assert_eq!(status, StatusCode::OK, "{updated}");
    assert_eq!(updated["defaults"]["guidanceScale"], 0);
}

#[tokio::test]
async fn nag_preset_roundtrip_honors_headless_inheritance_and_studio_off() {
    let dir = tempfile::tempdir().unwrap();
    let (app, _cache_root) = model_preset_app(&dir, "z_image_turbo");
    let (_, project) = crate::tests::support::create_project(app.clone(), &"NAG preset").await;
    let cfg = json!({"negativePrompt":"eyeglasses","phi":3.0,"tau":1.5,"alpha":0.5});
    let (status,preset)=request(app.clone(),"POST","/api/v1/recipe-presets",json!({
        "id":"nag_preset","name":"NAG Preset","workflow":"text_to_image","model":"z_image_turbo",
        "defaults":{"count":1,"resolution":"1024x1024","negativePrompt":"stored ordinary CFG draft","nag":cfg}
    })).await;
    assert_eq!(status, StatusCode::CREATED, "{preset}");
    let base = json!({"projectId":project["id"],"mode":"text_to_image","prompt":"a lighthouse","model":"z_image_turbo",
        "count":1,"width":1024,"height":1024,"recipePresetId":"nag_preset"});
    for (client, authored, expected) in [
        (false, None, Some(cfg.clone())),
        (true, None, None),
        (false, Some(json!({"phi":0})), Some(json!({"phi":0}))),
    ] {
        let mut body = base.clone();
        body["presetLorasResolvedClientSide"] = json!(client);
        if let Some(value) = authored {
            body["advanced"] = json!({"nag":value});
        }
        let (status, job) = request(app.clone(), "POST", "/api/v1/image/jobs", body).await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        assert_eq!(
            job["payload"]["advanced"]
                .get("nag")
                .filter(|v| !v.is_null()),
            expected.as_ref()
        );
        assert!(job["payload"]["negativePrompt"]
            .as_str()
            .is_none_or(str::is_empty));
    }
}

#[tokio::test]
async fn nag_raw_preset_inherits_saved_cfg_off_only_for_its_active_nag() {
    let dir = tempfile::tempdir().unwrap();
    let (app, _cache_root) = model_preset_app(&dir, "krea_2_raw");
    let (status, project) = create_project(app.clone(), "Raw NAG preset").await;
    assert_eq!(status, StatusCode::CREATED, "{project}");
    let nag = json!({"negativePrompt":"eyeglasses","phi":3.0,"tau":1.5,"alpha":0.5});
    let (status, saved) = request(
        app.clone(),
        "POST",
        "/api/v1/recipe-presets",
        json!({
            "id":"raw_nag_preset","name":"Raw NAG Preset","workflow":"text_to_image","model":"krea_2_raw",
            "defaults":{"guidanceScale":0,"nag":nag,"steps":31,"negativePrompt":"stored CFG draft"}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{saved}");
    assert_eq!(saved["defaults"]["guidanceScale"], 0);
    assert_eq!(saved["defaults"]["nag"], nag);

    let base = json!({
        "projectId":project["id"],"mode":"text_to_image","prompt":"a lighthouse","model":"krea_2_raw",
        "count":1,"width":1024,"height":1024,"recipePresetId":"raw_nag_preset"
    });
    let custom_nag = json!({"negativePrompt":"sunglasses","phi":2.0,"tau":2.5,"alpha":0.25});
    for (case, authored, studio, expected) in [
        (
            "omitted",
            json!({}),
            false,
            json!({"nag":nag,"guidanceScale":0}),
        ),
        (
            "explicit zero",
            json!({"guidanceScale":0}),
            false,
            json!({"nag":nag,"guidanceScale":0}),
        ),
        (
            "numeric string",
            json!({"guidanceScale":"0"}),
            false,
            json!({"nag":nag,"guidanceScale":"0"}),
        ),
        (
            "custom active NAG",
            json!({"nag":custom_nag}),
            false,
            json!({"nag":custom_nag,"guidanceScale":0}),
        ),
        (
            "explicit NAG off",
            json!({"nag":{"phi":0}}),
            false,
            json!({"nag":{"phi":0}}),
        ),
        ("explicit null NAG", json!({"nag":null}), false, json!({})),
        ("client-resolved off", json!({}), true, json!({})),
        (
            "explicit CFG with NAG off",
            json!({"nag":{"phi":0},"guidanceScale":3.5}),
            false,
            json!({"nag":{"phi":0},"guidanceScale":3.5}),
        ),
    ] {
        let mut body = base.clone();
        body["advanced"] = authored;
        body["presetLorasResolvedClientSide"] = json!(studio);
        let (status, job) = request(app.clone(), "POST", "/api/v1/image/jobs", body).await;
        assert_eq!(status, StatusCode::CREATED, "{case}: {job}");
        let advanced = &job["payload"]["advanced"];
        for key in ["nag", "guidanceScale"] {
            assert_eq!(
                advanced.get(key).filter(|v| !v.is_null()),
                expected.get(key),
                "{case}: {job}"
            );
        }
        assert!(advanced.get("steps").is_none(), "{case}: {job}");
        assert_eq!(job["payload"]["negativePrompt"], "", "{case}: {job}");
        assert_eq!(job["payload"]["loras"], json!([]), "{case}: {job}");
    }

    for (case, authored) in [
        ("active CFG", json!({"guidanceScale":3.5})),
        ("explicit CFG default", json!({"guidanceScale":null})),
        (
            "active CFG with custom NAG",
            json!({"nag":custom_nag,"guidanceScale":3.5}),
        ),
    ] {
        let mut body = base.clone();
        body["advanced"] = authored;
        let (status, refusal) = request(app.clone(), "POST", "/api/v1/image/jobs", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: {refusal}");
        assert_eq!(refusal["field"], "advanced.nag", "{case}: {refusal}");
        assert!(
            refusal["detail"]
                .as_str()
                .unwrap()
                .contains("NAG requires CFG off"),
            "{case}: {refusal}"
        );
    }

    let (status, updated) = request(
        app.clone(),
        "PATCH",
        "/api/v1/recipe-presets/raw_nag_preset",
        json!({"defaults":{"guidanceScale":0,"nag":{"phi":0}}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{updated}");
    let (status, job) = request(app.clone(), "POST", "/api/v1/image/jobs", base.clone()).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["advanced"]["nag"]["phi"], 0.0);
    assert!(
        job["payload"]["advanced"].get("guidanceScale").is_none(),
        "{job}"
    );

    let mut body = base;
    body["advanced"] = json!({"nag":custom_nag});
    let (status, refusal) = request(app, "POST", "/api/v1/image/jobs", body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refusal}");
    assert!(
        refusal["detail"]
            .as_str()
            .unwrap()
            .contains("NAG requires CFG off"),
        "{refusal}"
    );
}

#[tokio::test]
async fn preset_image_job_skips_server_prompt_fold_when_client_resolved() {
    // General presets stack (epic 11949): the studio composes the full preset-stack prompt
    // client-side because the server only knows how to fold ONE recipePresetId's prefix/suffix.
    // When the studio sends presetPromptResolvedClientSide, the server must take `prompt` verbatim
    // and NOT re-apply preset_prompt — otherwise the base preset's prefix would be folded twice.
    // Headless clients that omit the flag keep the server-side fold (asserted below as baseline).
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "z_image_turbo",
              "name": "Img Model",
              "family": "z-image",
              "type": "image",
              "adapter": "z_image_diffusers",
              "capabilities": ["text_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/img", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": {},
              "loraCompatibility": { "families": ["z-image"] },
              "ui": { "label": "Img" }
            }
          ]
        }
        "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "presets": [
            {
              "id": "dream_style",
              "name": "Dream Style",
              "workflow": "text_to_image",
              "model": "z_image_turbo",
              "defaults": { "count": 1, "resolution": "1024x1024" },
              "prompt": { "prefix": "cinematic" }
            }
          ]
        }
        "#,
    )
    .expect("builtin recipe presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user recipe presets writes");

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Client Prompt Preset Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    // Baseline: no flag → server folds the preset prefix into the prompt (today's behavior).
    let (status, folded) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_image",
            "prompt": "a fox",
            "model": "z_image_turbo",
            "count": 1,
            "width": 1024,
            "height": 1024,
            "recipePresetId": "dream_style"
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "baseline job created: {folded:?}"
    );
    assert_eq!(folded["payload"]["prompt"], "cinematic, a fox");

    // Client-authoritative: the studio already composed "cinematic, a fox" and sends the flag,
    // so the server must NOT fold the prefix again (would yield "cinematic, cinematic, a fox").
    let (status, verbatim) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_image",
            "prompt": "cinematic, a fox",
            "model": "z_image_turbo",
            "count": 1,
            "width": 1024,
            "height": 1024,
            "recipePresetId": "dream_style",
            "presetPromptResolvedClientSide": true
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "client-resolved job created: {verbatim:?}"
    );
    assert_eq!(
        verbatim["payload"]["prompt"], "cinematic, a fox",
        "client-resolved prompt must be taken verbatim, not re-folded"
    );
    // The preset id is still stamped for usage tracking.
    assert_eq!(
        verbatim["payload"]["advanced"]["recipePresetId"],
        "dream_style"
    );
}

#[tokio::test]
async fn generation_routes_reject_invalid_payloads() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({ "projectId": "project-1", "model": "flux_schnell", "prompt": "x".repeat(sceneworks_core::MAX_IMAGE_PROMPT_CHARS + 1) }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (status, _) = request(
        app,
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": "project-1",
            "mode": "image_to_video",
            "prompt": "missing source image"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[test]
fn frame_extract_rejects_non_finite_playhead() {
    let result = crate::validate_frame_extract(&crate::FrameExtractRequest {
        playhead_seconds: f64::NAN,
        intended_use: "reuse".to_owned(),
        requested_gpu: "auto".to_owned(),
    });

    assert!(result.is_err());
}

#[test]
fn image_dimension_cap_covers_sensenova_buckets() {
    // Raised so SenseNova-U1's true trained buckets (largest 3456) pass.
    assert_eq!(crate::MAX_IMAGE_DIMENSION, 4096);
    assert!(crate::validate_dimension(2720, "width", crate::MAX_IMAGE_DIMENSION).is_ok());
    assert!(crate::validate_dimension(3456, "height", crate::MAX_IMAGE_DIMENSION).is_ok());
    assert!(crate::validate_dimension(4096, "width", crate::MAX_IMAGE_DIMENSION).is_ok());
    assert!(crate::validate_dimension(4097, "width", crate::MAX_IMAGE_DIMENSION).is_err());
    assert!(crate::validate_dimension(255, "width", crate::MAX_IMAGE_DIMENSION).is_err());
}

/// SW-7100 (E25): the pre-model shape ceiling is exactly the largest `limits.maxDimension` any
/// shipped image model declares (MiniMax-H3-Image's 6272), so that model's 21:9 preset reaches its
/// own per-model check, while the per-model blanket for every undeclaring model stays 4096.
#[test]
fn the_shape_ceiling_covers_every_declared_image_edge() {
    let manifest =
        sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
    let largest = manifest["models"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|model| model["type"] == "image")
        .filter_map(|model| model["limits"]["maxDimension"].as_u64())
        .max()
        .unwrap();
    assert_eq!(
        u64::from(crate::validators::SHAPE_MAX_IMAGE_DIMENSION),
        largest
    );
    assert_eq!(largest, 9408);
    assert_eq!(crate::MAX_IMAGE_DIMENSION, 4096);
}

#[test]
fn vqa_job_validation_requires_question_and_asset() {
    let base = crate::VqaJobRequest {
        project_id: "project-1".to_owned(),
        project_name: None,
        source_asset_id: "asset_1".to_owned(),
        question: "What is in this image?".to_owned(),
        model: "sensenova_u1_8b_infographic_v3".to_owned(),
        max_new_tokens: Some(json!(256)),
        max_image_pixels: None,
        requested_gpu: "auto".to_owned(),
        advanced: serde_json::Map::new(),
    };
    assert!(crate::validate_vqa_job(&base).is_ok());

    // The UI's length presets are all valid.
    for tokens in [256u32, 512, 1024] {
        let mut request = base.clone();
        request.max_new_tokens = Some(json!(tokens));
        assert!(crate::validate_vqa_job(&request).is_ok());
    }

    let mut blank_question = base.clone();
    blank_question.question = "   ".to_owned();
    assert!(crate::validate_vqa_job(&blank_question).is_err());

    let mut missing_asset = base.clone();
    missing_asset.source_asset_id = String::new();
    assert!(crate::validate_vqa_job(&missing_asset).is_err());

    let mut missing_project = base.clone();
    missing_project.project_id = String::new();
    assert!(crate::validate_vqa_job(&missing_project).is_err());

    let mut too_many_tokens = base.clone();
    too_many_tokens.max_new_tokens = Some(json!(4096));
    assert!(crate::validate_vqa_job(&too_many_tokens).is_ok());
}

#[test]
fn interleave_job_validation_bounds_prompt_images_and_assets() {
    let base = crate::InterleaveJobRequest {
        project_id: "project-1".to_owned(),
        project_name: None,
        prompt: "A short illustrated guide to brewing tea".to_owned(),
        source_asset_ids: Vec::new(),
        model: "sensenova_u1_8b_infographic_v3".to_owned(),
        max_images: Some(json!(6)),
        width: Some(json!(1024)),
        height: Some(json!(1024)),
        seed: None,
        requested_gpu: "auto".to_owned(),
        advanced: serde_json::Map::new(),
        ref_mod_ids: (),
        ref_mod_composition: (),
    };
    assert!(crate::validate_interleave_job(&base).is_ok());

    // Optional input images (it2i) are allowed.
    let mut with_sources = base.clone();
    with_sources.source_asset_ids = vec!["asset_1".to_owned(), "asset_2".to_owned()];
    assert!(crate::validate_interleave_job(&with_sources).is_ok());

    let mut blank_prompt = base.clone();
    blank_prompt.prompt = "   ".to_owned();
    assert!(crate::validate_interleave_job(&blank_prompt).is_err());

    let mut missing_project = base.clone();
    missing_project.project_id = String::new();
    assert!(crate::validate_interleave_job(&missing_project).is_err());

    let mut zero_images = base.clone();
    zero_images.max_images = Some(json!(0));
    assert!(crate::validate_interleave_job(&zero_images).is_ok());

    let mut too_many_images = base.clone();
    too_many_images.max_images = Some(json!(11));
    assert!(crate::validate_interleave_job(&too_many_images).is_ok());

    let mut blank_asset = base.clone();
    blank_asset.source_asset_ids = vec!["  ".to_owned()];
    assert!(crate::validate_interleave_job(&blank_asset).is_err());

    let mut tiny = base.clone();
    tiny.width = Some(json!(64));
    assert!(crate::validate_interleave_job(&tiny).is_ok());
}

#[tokio::test]
async fn worker_heartbeat_interrupts_previous_active_job_through_http() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    // Admission captures the job's pinned source metadata; the offline fixture answers it, so the
    // test neither calls huggingface.co nor reads another test's metadata endpoint from the env.
    let (app, _) =
        jobs_fixture_app_with_pinned_metadata(test_settings(&temp_dir)).expect("app creates");
    request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "worker-1",
            &["gpu", "mlx", "image_detail"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    let (_, created) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({ "type": "image_detail", "payload": {}, "requestedGpu": "auto" }),
    )
    .await;
    request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-1", TestPortableRoute::MlxMacos),
    )
    .await;

    let job_id = created["id"].as_str().expect("job id is string");
    // The owning worker reports at least one heartbeat for the job, so a
    // later idle heartbeat is a genuine restart (not a claim race) and must
    // reclaim the now-orphaned active job.
    request(
        app.clone(),
        "POST",
        "/api/v1/workers/worker-1/heartbeat",
        json!({ "status": "busy", "currentJobId": job_id, "loadedModels": [] }),
    )
    .await;

    let (status, worker) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/worker-1/heartbeat",
        json!({ "status": "idle", "currentJobId": null, "loadedModels": [] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(worker["currentJobId"], Value::Null);

    let (status, job) = request(app, "GET", &format!("/api/v1/jobs/{job_id}"), Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(job["status"], "interrupted");
    assert_eq!(job["workerId"], Value::Null);
}

#[tokio::test]
async fn worker_heartbeat_broadcasts_job_updated_for_the_job_it_interrupts() {
    // sc-18182: sc-8186 gave the time-based stale sweep a `job.updated` broadcast, but the
    // OTHER path that terminates a job behind the client's back — the idle heartbeat of a
    // RESTARTED worker reclaiming its previous incarnation's job — kept publishing only
    // `worker.updated`. The web client is SSE-driven and does not poll jobs, so that job went
    // terminal in the DB while the studio showed "generating" forever. This is the exact
    // sequence a Mac MLX worker produces after being OOM-killed mid-render.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, state) = create_app_with_state(test_settings(&temp_dir)).expect("app creates");

    request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "worker-1",
            &["gpu", "mlx", "image_detail"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    let (_, created) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({ "type": "image_detail", "payload": {}, "requestedGpu": "auto" }),
    )
    .await;
    let job_id = created["id"]
        .as_str()
        .unwrap_or_else(|| panic!("job create returned no id: {created}"))
        .to_owned();
    request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-1", TestPortableRoute::MlxMacos),
    )
    .await;
    // Establish the job's first heartbeat, so the idle heartbeat below is treated as a
    // genuine restart rather than a claim race.
    request(
        app.clone(),
        "POST",
        "/api/v1/workers/worker-1/heartbeat",
        json!({ "status": "busy", "currentJobId": job_id, "loadedModels": [] }),
    )
    .await;

    // Subscribe only now, so we observe the restart heartbeat's events and nothing before it.
    let mut events = state.events.subscribe();
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/worker-1/heartbeat",
        json!({ "status": "idle", "currentJobId": null, "loadedModels": [] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let restart_events = drain_event_names(&mut events).await;
    assert!(
        restart_events.iter().any(|name| name == "job.updated"),
        "a restart heartbeat must broadcast job.updated for the job it interrupts, \
         or an SSE-only client never leaves the generating state: {restart_events:?}"
    );
    assert!(
        restart_events.iter().any(|name| name == "queue.updated"),
        "the queue must be refreshed too, so the job leaves the active queue view: \
         {restart_events:?}"
    );

    let (status, job) = request(app, "GET", &format!("/api/v1/jobs/{job_id}"), Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(job["status"], "interrupted");
}

#[tokio::test]
async fn worker_heartbeat_without_an_interrupt_broadcasts_no_job_event() {
    // Guard the other side of sc-18182: the ordinary busy heartbeat that every worker sends
    // every few seconds must NOT publish job.updated/queue.updated. Getting this wrong would
    // put the whole queue on the SSE bus at heartbeat cadence.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    // Admission captures the job's pinned source metadata; the offline fixture answers it, so the
    // test neither calls huggingface.co nor reads another test's metadata endpoint from the env.
    let (app, state) =
        jobs_fixture_app_with_pinned_metadata(test_settings(&temp_dir)).expect("app creates");

    request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "worker-1",
            &["gpu", "mlx", "image_detail"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    let (_, created) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({ "type": "image_detail", "payload": {}, "requestedGpu": "auto" }),
    )
    .await;
    let job_id = created["id"].as_str().expect("job id is string").to_owned();
    request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-1", TestPortableRoute::MlxMacos),
    )
    .await;

    let mut events = state.events.subscribe();
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/worker-1/heartbeat",
        json!({ "status": "busy", "currentJobId": job_id, "loadedModels": [] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let heartbeat_events = drain_event_names(&mut events).await;
    assert!(
        !heartbeat_events.iter().any(|name| name == "job.updated"),
        "a routine busy heartbeat interrupts nothing and must not publish job.updated: \
         {heartbeat_events:?}"
    );
}

#[tokio::test]
async fn stale_sweep_broadcasts_job_updated_for_interrupted_jobs() {
    // sc-8186: the heartbeat stale-sweep marks an in-flight job `interrupted` in the DB, but
    // (unlike a worker-reported terminal status) emitted no per-job event — so a live client's
    // job card, driven by `job.updated`, showed its last running state forever. The sweep must
    // now broadcast `job.updated` for each job it interrupts.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let mut settings = test_settings(&temp_dir);
    // Smallest timeout the store honors (clamped to >=1s); we sleep just past it to go stale.
    settings.worker_timeout_seconds = 1;
    let (app, state) = create_app_with_state(settings).expect("app creates");

    request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "worker-1",
            &["gpu", "mlx", "image_detail"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    let (_, created) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({ "type": "image_detail", "payload": {}, "requestedGpu": "auto" }),
    )
    .await;
    let job_id = created["id"].as_str().expect("job id is string").to_owned();
    request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-1", TestPortableRoute::MlxMacos),
    )
    .await;

    // Let the worker's last_seen age past the (1s) timeout so the next sweep interrupts its job,
    // then subscribe so we only observe the sweep's events. last_seen is stored at second
    // granularity and the cutoff is `now - 1s`, so we sleep just over 2s to clear the boundary.
    tokio::time::sleep(Duration::from_millis(2_100)).await;
    let mut events = state.events.subscribe();

    // Any endpoint that runs `queue_summary_snapshot` triggers the sweep; GET /queue is the
    // canonical one.
    let (status, _) = request(app.clone(), "GET", "/api/v1/queue", Value::Null).await;
    assert_eq!(status, StatusCode::OK);

    let sweep_events = drain_event_names(&mut events).await;
    assert!(
        sweep_events.iter().any(|name| name == "job.updated"),
        "the stale-sweep must broadcast job.updated for the interrupted job: {sweep_events:?}"
    );

    let (status, job) = request(app, "GET", &format!("/api/v1/jobs/{job_id}"), Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(job["status"], "interrupted");
}

#[tokio::test]
async fn claim_sweeps_stale_jobs_once_and_still_refreshes_the_queue() {
    // sc-8889 / F-087: claim_job runs mark_stale_workers_interrupted in its own
    // transaction, then refreshes the queue via publish_queue_skip_sweep — which
    // no longer sweeps a SECOND time. This pins that dropping the duplicate sweep
    // did not regress the claim path: a claim still reaps a stale worker's job to
    // `interrupted` and still emits queue.updated.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let mut settings = test_settings(&temp_dir);
    settings.worker_timeout_seconds = 1;
    let (app, state) = create_app_with_state(settings).expect("app creates");

    // worker-1 claims a job, then goes stale.
    request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "worker-1",
            &["gpu", "mlx", "image_detail"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    let (_, created) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({ "type": "image_detail", "payload": {}, "requestedGpu": "auto" }),
    )
    .await;
    let stale_job_id = created["id"].as_str().expect("job id is string").to_owned();
    request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-1", TestPortableRoute::MlxMacos),
    )
    .await;

    // A fresh worker registers plus a second queued job so worker-2's claim
    // actually returns work (response.is_some -> the queue refresh fires). Age
    // worker-1 past the 1s timeout so the next claim's sweep reaps its job.
    request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "worker-2",
            &["gpu", "mlx", "image_detail"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({ "type": "image_detail", "payload": {}, "requestedGpu": "auto" }),
    )
    .await;
    tokio::time::sleep(Duration::from_millis(2_100)).await;
    let mut events = state.events.subscribe();

    // worker-2 claims the second job. claim_job runs its own stale sweep
    // (interrupting worker-1's job) and refreshes the queue via the skip-sweep
    // path — without sweeping a second time.
    let (status, claim) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("worker-2", TestPortableRoute::MlxMacos),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        claim["job"].is_object(),
        "worker-2 claims the second queued job: {claim}"
    );

    let claim_events = drain_event_names(&mut events).await;
    assert!(
        claim_events.iter().any(|name| name == "queue.updated"),
        "a claim that returns work still refreshes the queue: {claim_events:?}"
    );

    // The stale job was reaped exactly by the claim's own single sweep.
    let (status, job) = request(
        app,
        "GET",
        &format!("/api/v1/jobs/{stale_job_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(job["status"], "interrupted");
    assert_eq!(job["workerId"], Value::Null);
}

#[tokio::test]
async fn video_windows_enqueue_accepts_native_ltx_durations_above_single_clip_cap() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().unwrap();
    let settings = test_settings(&temp_dir);
    sceneworks_core::builtin_manifests::seed_builtin_manifests(
        &settings.config_dir,
        sceneworks_core::builtin_manifests::SeedMode::Overwrite,
    )
    .unwrap();
    let app = create_app(settings).unwrap();
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Native continuous duration").await;
    let project_id = project["id"].as_str().unwrap();

    for (frames, windows) in [
        (9, json!({"totalFrames":7})),
        (361, json!({"totalFrames":1027})),
        (1025, json!({"totalFrames":1025,"windowFrames":1025})),
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/video/jobs",
            json!({
                "projectId":project_id, "model":"ltx_2_3", "mode":"text_to_video",
                "prompt":"A continuous scene.", "width": 256, "height": 256,
                "fps":24, "duration":f64::from(frames)/24.0,
                "advanced":{"videoWindows":windows}
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{frames} frames: {body}");
    }

    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id, "model": "ltx_2_3", "mode": "text_to_video",
            "prompt": "One scene.", "fps":24, "duration":361.0/24.0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["detail"].as_str().unwrap().contains("15s"));

    let (status, body) = request(
        app,
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId":project_id, "model":"ltx_2_3", "mode":"text_to_video",
            "prompt":"A continuous scene.", "fps":24, "duration":1033.0/24.0,
            "advanced":{"videoWindows":{"totalFrames":1033,"windowFrames":1033}}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["detail"].as_str().unwrap().contains("8n + 1"),
        "{body}"
    );
}

/// sc-12297: `limits.hardMaxDuration` is enforced at enqueue, and — the part that makes WHERE it
/// lives load-bearing — against the POST-PRESET model's cap.
///
/// The fixture is built so the two plausible homes for this check disagree:
///   * default video model — cap 15 (generous)
///   * `mochi_1`             — cap  5 (strict)
///
/// The request omits `model` (so the preset's model wins, per sc-12300) and asks for 10s. Gating
/// on the DTO's `payload.model` — i.e. inside `validate_video_job`, the intuitive home, which runs
/// BEFORE `apply_recipe_preset_to_video_payload` — reads the DEFAULT's cap of 15, admits 10s, and
/// enqueues a job the strict model can't render. Only a gate placed after preset expansion AND
/// manifest resolution sees the 5 that actually applies. That is the whole reason this check is not
/// in `validate_video_job`, and this test is what pins it there.
#[tokio::test]
async fn video_duration_past_the_post_preset_models_hard_cap_is_rejected() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let default_video_model = crate::defaults::default_video_model();
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "__DEFAULT_VIDEO_MODEL__",
              "name": "Default Vid",
              "family": "ltx-video",
              "type": "video",
              "adapter": "ltx_video",
              "capabilities": ["text_to_video"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/default-vid", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": { "hardMaxDuration": 15 },
              "ui": { "label": "Default Vid" }
            },
            {
              "id": "mochi_1",
              "name": "Preset Vid",
              "family": "mochi",
              "type": "video",
              "adapter": "mochi_video",
              "capabilities": ["text_to_video"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/mochi_1", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": { "hardMaxDuration": 5 },
              "ui": { "label": "Preset Vid" }
            }
          ]
        }
        "#
        .replace("__DEFAULT_VIDEO_MODEL__", &default_video_model),
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "presets": [
            {
              "id": "preset_override",
              "name": "Preset Override",
              "workflow": "text_to_video",
              "model": "mochi_1",
              "defaults": {},
              "prompt": { "prefix": "cinematic", "suffix": "smooth" }
            }
          ]
        }
        "#,
    )
    .expect("builtin recipe presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user recipe presets writes");

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Duration Cap Project").await;
    let project_id = project["id"].as_str().expect("project id");

    // 10s: legal for the default (15) but past the preset-resolved model's 5. `model` omitted so
    // the preset's model wins — the sc-12300 shape.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "duration": 10,
            "recipePresetId": "preset_override"
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "10s past mochi_1's 5s cap must be refused at enqueue, not silently clamped: {body}"
    );
    let detail = body["detail"].as_str().unwrap_or_default();
    assert!(
        detail.contains("mochi_1"),
        "names the model whose cap applied — NOT the default's: {detail}"
    );
    assert!(detail.contains("5s"), "states the cap: {detail}");
    assert!(detail.contains("10s"), "states what was asked: {detail}");

    // At-cap admits: 5s is exactly the cap, and the bound is `>`. This is what keeps the
    // assertion above from passing for a gate that simply rejects everything.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "duration": 5,
            "recipePresetId": "preset_override"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "5s is at the cap: {body}");
    assert_eq!(body["payload"]["model"], "mochi_1");

    // ...and the SAME 10s request against the default model (cap 15) is admitted, proving the
    // rejection above came from the per-model cap rather than a blanket duration bound.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "duration": 10,
            "model": default_video_model
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "10s is within the default model's 15s cap: {body}"
    );
}

/// sc-12347: `limits.fps` is enforced at enqueue against the POST-PRESET model's menu, and an
/// OMITTED fps resolves to that model's declared `defaults.fps` rather than a blanket.
///
/// The fixture makes both halves load-bearing by having the two models' menus disagree:
///   * default video model — `[24, 25, 30]`, default 25 (permissive)
///   * `mochi_1`             — `[30]`, default 30 (strict)
///
/// `fps: 25` is the discriminator. It is on the default's menu and off `mochi_1`'s, so a gate
/// reading the DTO's stale `payload.model` — i.e. inside `validate_video_job`, before
/// `apply_recipe_preset_to_video_payload` — admits it and enqueues a job the strict model does not
/// advertise. 25 is also the blanket the DTO used to default to, which is why the omitted-fps case
/// below is the regression this story nearly shipped rather than a nicety.
#[tokio::test]
async fn video_fps_outside_the_post_preset_models_menu_is_rejected() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let default_video_model = crate::defaults::default_video_model();
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "__DEFAULT_VIDEO_MODEL__",
              "name": "Default Vid",
              "family": "ltx-video",
              "type": "video",
              "adapter": "ltx_video",
              "capabilities": ["text_to_video"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/default-vid", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": { "fps": 25 },
              "limits": { "fps": [24, 25, 30] },
              "ui": { "label": "Default Vid" }
            },
            {
              "id": "mochi_1",
              "name": "Preset Vid",
              "family": "mochi",
              "type": "video",
              "adapter": "mochi_video",
              "capabilities": ["text_to_video"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/mochi_1", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": { "fps": 30 },
              "limits": { "fps": [30] },
              "ui": { "label": "Preset Vid" }
            }
          ]
        }
        "#
        .replace("__DEFAULT_VIDEO_MODEL__", &default_video_model),
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "presets": [
            {
              "id": "preset_override",
              "name": "Preset Override",
              "workflow": "text_to_video",
              "model": "mochi_1",
              "defaults": {},
              "prompt": { "prefix": "cinematic", "suffix": "smooth" }
            }
          ]
        }
        "#,
    )
    .expect("builtin recipe presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user recipe presets writes");

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Fps Menu Project").await;
    let project_id = project["id"].as_str().expect("project id");

    // 25fps: on the DEFAULT's menu, off the preset-resolved model's. `model` omitted so the preset's
    // model wins — the sc-12300 shape. A gate reading the stale DTO model admits this.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "fps": 25,
            "recipePresetId": "preset_override"
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "25fps is off mochi_1's [30] menu and must be refused at enqueue, not snapped: {body}"
    );
    let detail = body["detail"].as_str().unwrap_or_default();
    assert!(
        detail.contains("mochi_1"),
        "names the model whose menu applied — NOT the default's: {detail}"
    );
    assert!(
        detail.contains("30 fps"),
        "states what is allowed: {detail}"
    );
    assert!(detail.contains("25 fps"), "states what was asked: {detail}");

    // THE REGRESSION THIS STORY NEARLY SHIPPED: omitting fps must be ADMITTED, and must resolve to
    // the post-preset model's declared 30 — not the blanket 25 (which the assertion above proves is
    // rejected), and not the DEFAULT model's 25. Both wrong answers are 25, so this pins the
    // resolution AND that it is keyed off the post-preset model.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "recipePresetId": "preset_override"
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "a request naming no fps must not be refused by the menu: {body}"
    );
    assert_eq!(body["payload"]["model"], "mochi_1");
    assert_eq!(
        body["payload"]["fps"], 30,
        "the enqueued payload records the model's declared rate, not the blanket 25: {body}"
    );

    // An advertised rate admits — keeps the rejection above from passing for a gate that refuses
    // everything.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "fps": 30,
            "recipePresetId": "preset_override"
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "30 is what mochi_1 advertises: {body}"
    );
    assert_eq!(body["payload"]["fps"], 30);

    // ...and the SAME 25fps request against the default model IS admitted, proving the rejection
    // came from the per-model menu rather than a blanket fps bound.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "fps": 25,
            "model": default_video_model
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "25 is on the default model's [24, 25, 30] menu: {body}"
    );
    assert_eq!(body["payload"]["fps"], 25);

    // The blanket payload-sanity bound still applies to a NAMED fps, and still comes from
    // `validate_video_job` — a different message than the per-model menu's.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "fps": 240,
            "model": default_video_model
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "240 is past the sanity bound: {body}"
    );
    assert!(body["detail"]
        .as_str()
        .unwrap_or_default()
        .contains("fps must be between 1 and 60"));
}

/// sc-24108: the IMAGE half of the same gate. `limits.hardMinSteps` was video-only — its two
/// rejection seams were `create_video_job` and the worker's video lane — so an image model with a
/// real sampling floor had nowhere to declare it. Qwen-Image 2.1's engine refuses `steps < 2`, and
/// without this gate `advanced.steps: 1` travelled all the way to the MLX provider and died there,
/// which reaches the user as a failed render instead of a 400 naming the floor.
///
/// The fixture makes the two homes disagree the same way the video test does: one image model with
/// no floor, one with 2. Both halves are asserted — the refusal AND the at-floor admission — so a
/// gate that simply rejected every step count could not pass.
#[tokio::test]
async fn image_steps_under_the_models_hard_floor_is_rejected() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "z_image_turbo",
              "name": "Unfloored",
              "family": "z-image",
              "type": "image",
              "adapter": "z_image_diffusers",
              "capabilities": ["text_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/unfloored", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": { "steps": 8 },
              "limits": {},
              "ui": { "label": "Unfloored" }
            },
            {
              "id": "qwen_image_2_1",
              "name": "Qwen Image 2.1",
              "family": "qwen-image-2-1",
              "type": "image",
              "adapter": "qwen_image_2_1",
              "capabilities": ["text_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "Qwen/Qwen-Image-2.1", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": { "steps": 40 },
              "limits": { "hardMinSteps": 2 },
              "ui": { "label": "Qwen Image 2.1" }
            }
          ]
        }
        "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Image Step Floor Project").await;
    let project_id = project["id"].as_str().expect("project id");

    // Under the floor: refused at enqueue, naming the model, the floor and what was asked.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "qwen_image_2_1",
            "prompt": "a lighthouse",
            "advanced": { "steps": 1 }
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "1 step under Qwen Image 2.1's 2-step floor must be refused at enqueue: {body}"
    );
    let detail = body["detail"].as_str().unwrap_or_default();
    assert!(
        detail.contains("qwen_image_2_1"),
        "names the model: {detail}"
    );
    assert!(
        detail.contains("at least 2 sampling steps"),
        "states the floor: {detail}"
    );
    assert!(
        detail.contains("asks for 1."),
        "states what was asked: {detail}"
    );

    // At the floor: admitted, and the count travels VERBATIM — the gate refuses, never rewrites.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "qwen_image_2_1",
            "prompt": "a lighthouse",
            "advanced": { "steps": 2 }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "2 is at the floor: {body}");
    assert_eq!(body["payload"]["advanced"]["steps"], 2);

    // An image model that declares NO floor is untouched: absent means no floor, so every other
    // image model in the catalog is byte-for-byte unchanged by this gate.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "z_image_turbo",
            "prompt": "a lighthouse",
            "advanced": { "steps": 1 }
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "a model with no declared floor must still admit 1 step: {body}"
    );
}

/// sc-26644: the typed `ImageJobRequest` DTO had no `hiresFix` field, so serde silently dropped the
/// web client's top-level `hiresFix` before a job existed — the worker's `parse_hires_fix` never saw
/// the block (the second pass never ran) and its refusals never fired (a POST for a model that
/// should refuse it returned 201). Three halves asserted, the same shape as the floor/menu gates:
/// a capable model is admitted and the block travels VERBATIM to the job payload; a model that
/// neither is SDXL nor advertises `ui.img2img` is refused at enqueue with a 400 naming the model;
/// and a request with no `hiresFix` block creates a payload without the key.
#[tokio::test]
async fn image_hires_fix_is_forwarded_for_capable_models_and_refused_for_others() {
    // The refusal half needs a registered image model that is neither SDXL nor img2img-capable; the
    // compiled z_image_turbo row now advertises img2img, so flux_schnell (which does not) is used.
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "krea_2_raw",
              "name": "Img2Img",
              "family": "krea_2",
              "type": "image",
              "adapter": "mlx_krea",
              "capabilities": ["text_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/img2img", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": {},
              "ui": { "label": "Img2Img", "img2img": true }
            },
            {
              "id": "flux_schnell",
              "name": "Plain",
              "family": "z-image",
              "type": "image",
              "adapter": "z_image_diffusers",
              "capabilities": ["text_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/plain", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": {},
              "ui": { "label": "Plain" }
            }
          ]
        }
        "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Hires Fix Project").await;
    let project_id = project["id"].as_str().expect("project id");

    // A capable model: admitted, and the block travels VERBATIM to the job payload — the DTO
    // forwards it rather than re-shaping it, so the worker parses the same request the web sent.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "krea_2_raw",
            "prompt": "a lighthouse",
            "hiresFix": {
                "enabled": true,
                "steps": 12,
                "denoisingStrength": 0.6,
                "upscaleBy": 1.5
            }
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "an img2img-capable model must admit Hires.fix: {body}"
    );
    assert_eq!(body["payload"]["hiresFix"]["enabled"], true);
    assert_eq!(body["payload"]["hiresFix"]["steps"], 12);
    assert_eq!(body["payload"]["hiresFix"]["denoisingStrength"], 0.6);
    assert_eq!(body["payload"]["hiresFix"]["upscaleBy"], 1.5);
    // The created job must also bind through the worker's resolved execution view. The endpoint
    // stores authored JSON; this checks that the enabled second pass survives typed lowering.
    let stored = body["payload"]
        .as_object()
        .expect("created payload")
        .clone();
    let facts = sceneworks_core::request_validation::facts_for_job(
        &sceneworks_core::contracts::JobType::ImageGenerate,
        &stored,
    );
    let effective = sceneworks_core::request_validation::resolve_request("image", &stored, &facts)
        .expect("created image options resolve");
    let bound = sceneworks_core::image_request::ImageRequest::from_resolved(
        &stored,
        effective.as_payload(),
    )
    .expect("created image options bind");
    assert!(bound.hires_fix.enabled);
    assert_eq!(bound.hires_fix.steps, 12);
    assert!(
        body["payload"]["hiresFix"].get("cfgScale").is_none(),
        "an omitted optional control is not minted: {body}"
    );

    // A model that neither is SDXL nor advertises `ui.img2img`: refused at enqueue, naming the
    // model and the missing capability — the 201-instead-of-refusal the drop produced.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "flux_schnell",
            "prompt": "a lighthouse",
            "hiresFix": { "enabled": true }
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "a non-img2img model must refuse Hires.fix at enqueue: {body}"
    );
    let detail = body["detail"].as_str().unwrap_or_default();
    assert!(detail.contains("flux_schnell"), "names the model: {detail}");
    assert!(
        detail.contains("img2img-capable"),
        "names the missing capability: {detail}"
    );

    // An absent block: the payload carries no `hiresFix` key, so every model without the toggle is
    // byte-for-byte unchanged.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "flux_schnell",
            "prompt": "a lighthouse"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "no block, no gate: {body}");
    assert!(
        body["payload"].get("hiresFix").is_none(),
        "an omitted hiresFix is not minted into the payload: {body}"
    );
}

/// sc-24114: the declared sampler / scheduler MENU is enforced at image enqueue. Qwen-Image 2.1's
/// providers publish a curated solver menu and honour it; a name on no lane's menu would be silently
/// dropped back to the engine default by the worker, so it is a 400 naming the menu. A member is
/// admitted verbatim, and a model that declares no menu is untouched.
#[tokio::test]
async fn image_sampler_off_the_models_menu_is_rejected() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "z_image_turbo",
              "name": "Menuless",
              "family": "z-image",
              "type": "image",
              "adapter": "z_image_diffusers",
              "capabilities": ["text_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/menuless", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": { "steps": 8 },
              "limits": {},
              "ui": { "label": "Menuless" }
            },
            {
              "id": "qwen_image_2_1",
              "name": "Qwen Image 2.1",
              "family": "qwen-image-2-1",
              "type": "image",
              "adapter": "qwen_image_2_1",
              "capabilities": ["text_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "Qwen/Qwen-Image-2.1", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": { "steps": 40 },
              "limits": {
                "samplers": ["default", "euler", "er_sde"],
                "schedulers": ["default", "karras", "beta57"]
              },
              "ui": { "label": "Qwen Image 2.1" }
            }
          ]
        }
        "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Image Sampler Menu Project").await;
    let project_id = project["id"].as_str().expect("project id");
    let post = |model: &'static str, advanced: Value| {
        let app = app.clone();
        let body = json!({
            "projectId": project_id,
            "model": model,
            "prompt": "a lighthouse",
            "advanced": advanced
        });
        async move { request(app, "POST", "/api/v1/image/jobs", body).await }
    };

    let (status, body) = post(
        "qwen_image_2_1",
        json!({ "sampler": "er_sde", "scheduler": "beta57" }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "a menu member is admitted: {body}"
    );
    assert_eq!(body["payload"]["advanced"]["sampler"], "er_sde");

    for advanced in [
        json!({ "sampler": "dpmpp_3m" }),
        json!({ "scheduler": "polyexponential" }),
    ] {
        let (status, body) = post("qwen_image_2_1", advanced.clone()).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{advanced} is off the menu: {body}"
        );
        let detail = body["detail"].as_str().unwrap_or_default();
        assert!(
            detail.contains("qwen_image_2_1") && detail.contains("does not offer"),
            "{detail}"
        );
    }

    // A registered builtin's menu comes from the compiled registry, and z_image_turbo now declares
    // one; realvisxl_lightning is the shipped image model that declares no sampler menu.
    let (status, body) = post("realvisxl_lightning", json!({ "sampler": "dpmpp_3m" })).await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "no declared menu ⇒ untouched: {body}"
    );
}

/// A temp app whose catalog is the SHIPPED `iris_3b` row plus an undeclaring `plain_image`, and
/// a project in it.
async fn iris_and_plain_app() -> (tempfile::TempDir, axum::Router, String) {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let shipped: Value = serde_json::from_str(&sceneworks_core::jsonc::strip_jsonc_comments(
        sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS
            .iter()
            .find(|(name, _)| *name == "builtin.models.jsonc")
            .expect("builtin.models.jsonc embedded")
            .1,
    ))
    .expect("builtin.models.jsonc parses");
    let iris = shipped["models"]
        .as_array()
        .expect("models")
        .iter()
        .find(|model| model["id"] == "iris_3b")
        .expect("iris_3b is shipped")
        .clone();
    let plain = json!({
        "id": "z_image_turbo",
        "name": "Plain",
        "family": "z-image",
        "type": "image",
        "adapter": "z_image_diffusers",
        "capabilities": ["text_to_image"],
        "downloads": [
            { "provider": "huggingface", "repo": "owner/plain", "files": ["*.safetensors"], "default": true }
        ],
        "paths": {},
        "defaults": { "steps": 8, "guidanceScale": 3.0 },
        "limits": {},
        "ui": { "label": "Plain" }
    });
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        json!({ "schemaVersion": 1, "models": [iris, plain] }).to_string(),
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Iris Controls Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    (temp_dir, app, project_id)
}

/// sc-25681: the SHIPPED Iris-3B row's sampling controls at image enqueue. Every control it
/// declares (solver order as a sampler, schedule shift, CFG interval, caption-overflow policy,
/// negative prompt under CFG) is admitted and travels VERBATIM into the job payload; a malformed
/// value, an off-menu policy, and an interval or negative prompt at guidance 1.0 (inert there, and
/// refused by the engine) are 400s before a job exists. A model that declares none of the new
/// controls refuses them by name.
#[tokio::test]
async fn iris_sampling_controls_are_typed_at_image_enqueue() {
    let _hf_cache = isolate_hf_cache();
    let (_temp_dir, app, project_id) = iris_and_plain_app().await;
    let project_id = project_id.as_str();
    let post = |model: &'static str, negative: &'static str, advanced: Value| {
        let app = app.clone();
        let body = json!({
            "projectId": project_id,
            "model": model,
            "prompt": "a lighthouse",
            "negativePrompt": negative,
            "width": 512,
            "height": 768,
            "count": 2,
            "seed": 7,
            "advanced": advanced
        });
        async move { request(app, "POST", "/api/v1/image/jobs", body).await }
    };

    let full = json!({
        "steps": 30,
        "guidanceScale": 4.5,
        "sampler": "euler",
        "schedulerShift": 2.5,
        "cfgInterval": [0.1, 0.9],
        "captionOverflow": "error"
    });
    let (status, body) = post("iris_3b", "blurry", full.clone()).await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "every declared control is admitted: {body}"
    );
    let payload = &body["payload"];
    assert_eq!(payload["advanced"], full, "the controls travel verbatim");
    assert_eq!(payload["negativePrompt"], "blurry");
    assert_eq!(
        (payload["width"].clone(), payload["height"].clone()),
        (json!(512), json!(768))
    );
    assert_eq!(
        (payload["count"].clone(), payload["seed"].clone()),
        (json!(2), json!(7))
    );

    // CFG off with nothing CFG-bound is fine.
    let (status, body) = post("iris_3b", "", json!({ "guidanceScale": 1.0 })).await;
    assert_eq!(status, StatusCode::CREATED, "{body}");

    for (negative, advanced, fragment) in [
        ("blurry", json!({ "guidanceScale": 1.0 }), "negative prompt"),
        (
            "",
            json!({ "guidanceScale": 1.0, "cfgInterval": [0.2, 0.8] }),
            "guidance interval",
        ),
        ("", json!({ "cfgInterval": [0.9, 0.1] }), "0 <= start"),
        (
            "",
            json!({ "captionOverflow": "loud" }),
            "advanced.captionOverflow",
        ),
        ("", json!({ "schedulerShift": -1 }), "> 0"),
        ("", json!({ "sampler": "heun" }), "does not offer"),
    ] {
        let (status, body) = post("iris_3b", negative, advanced.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{advanced}: {body}");
        let detail = body["detail"].as_str().unwrap_or_default();
        assert!(
            (detail.contains("iris_3b") || body["context"]["model"] == "iris_3b")
                && detail.contains(fragment),
            "{advanced}: {detail}"
        );
    }

    for advanced in [
        json!({ "cfgInterval": [0.2, 0.8] }),
        json!({ "captionOverflow": "warn" }),
    ] {
        let (status, body) = post("z_image_turbo", "", advanced.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{advanced}: {body}");
    }
    // The undeclared model keeps its historical behaviour for everything else.
    let (status, body) = post("z_image_turbo", "blurry", json!({ "guidanceScale": 1.0 })).await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
}

/// sc-25681: a NATIVE prompt batch at image enqueue against the shipped Iris-3B row. Admitted
/// (and forwarded verbatim) within the declared `prompts × count <= 8` cap with `prompt ==
/// prompts[0]`; over the cap, a single-entry list, a `prompt` that is not `prompts[0]`, and a model
/// that renders no native batch are 400s before a job exists.
///
/// *Mutation that reds this:* drop the `prompt_batch_error` call in `create_image_job`.
#[tokio::test]
async fn a_native_prompt_batch_is_typed_at_image_enqueue() {
    let _hf_cache = isolate_hf_cache();
    let (_temp_dir, app, project_id) = iris_and_plain_app().await;
    let post = |model: &'static str, prompt: &'static str, prompts: Value, count: u32| {
        let app = app.clone();
        let body = json!({
            "projectId": project_id,
            "model": model,
            "prompt": prompt,
            "prompts": prompts,
            "width": 768,
            "height": 768,
            "count": count,
            "seed": 11
        });
        async move { request(app, "POST", "/api/v1/image/jobs", body).await }
    };
    let (status, body) = post("iris_3b", "a cat", json!(["a cat", "a dog"]), 4).await;
    assert_eq!(status, StatusCode::CREATED, "2 × 4 = 8 fits: {body}");
    assert_eq!(body["payload"]["prompts"], json!(["a cat", "a dog"]));
    assert_eq!(body["payload"]["prompt"], "a cat");
    assert_eq!(body["payload"]["count"], 4);
    // An ordinary request carries no `prompts` key at all.
    let (status, body) = post("iris_3b", "a cat", json!([]), 1).await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    assert!(body["payload"].get("prompts").is_none(), "{body}");
    for (model, prompt, prompts, count, fragment) in [
        (
            "iris_3b",
            "a cat",
            json!(["a cat", "a dog"]),
            5,
            "10 images",
        ),
        ("iris_3b", "a cat", json!(["a cat"]), 1, "at least two"),
        (
            "iris_3b",
            "a bird",
            json!(["a cat", "a dog"]),
            1,
            "prompts[0]",
        ),
        (
            "plain_image",
            "a cat",
            json!(["a cat", "a dog"]),
            1,
            "one job per prompt",
        ),
    ] {
        let (status, body) = post(model, prompt, prompts.clone(), count).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{model} {prompts} ×{count}: {body}"
        );
        let detail = body["detail"].as_str().unwrap_or_default();
        assert!(detail.contains(fragment), "{model} {prompts}: {detail}");
    }
    let (status, body) = post("iris_3b", "a cat", json!(["a cat", ""]), 1).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
}

#[tokio::test]
async fn prompt_lora_directives_are_stripped_before_native_batch_replay_validation() {
    let _hf_cache = isolate_hf_cache();
    let (temp_dir, app, project_id) = iris_and_plain_app().await;
    let adapter = temp_dir.path().join("data/loras/batch.safetensors");
    std::fs::create_dir_all(adapter.parent().unwrap()).unwrap();
    let header = serde_json::to_vec(&json!({"__metadata__":{
        "family":"iris", "irisTask":"generation", "baseModel":"iris_3b",
    }}))
    .unwrap();
    std::fs::write(
        &adapter,
        [(header.len() as u64).to_le_bytes().as_slice(), &header].concat(),
    )
    .unwrap();
    std::fs::write(
        temp_dir.path().join("config/manifests/user.loras.jsonc"),
        json!({"schemaVersion":1,"loras":[{
            "id":"batch_style", "name":"Batch Style", "family":"iris",
            "irisTask":"generation", "baseModel":"iris_3b",
            "source":{"provider":"local","path":"loras/batch.safetensors"},
        }]})
        .to_string(),
    )
    .unwrap();
    advertise_fixture_lora_source(&app, "batch_style", &adapter, "image_generate").await;

    let mut body = json!({
        "projectId":project_id,"model":"iris_3b","prompt":"cat",
        "prompts":["cat","dog"],"width":768,"height":768,"count":1,"seed":11,
        "loras":[{"id":"batch_style","weight":0.25}],
    });
    let (status, original) = request(app.clone(), "POST", "/api/v1/image/jobs", body.clone()).await;
    assert_eq!(status, StatusCode::CREATED, "{original}");
    body["prompt"] = json!("cat<lora:Batch Style:2>");
    body["loras"] = json!([]);
    let (status, fresh) = request(app.clone(), "POST", "/api/v1/image/jobs", body).await;
    assert_eq!(status, StatusCode::CREATED, "{fresh}");
    assert_eq!(fresh["payload"]["loras"][0]["weight"], 2.0);

    for operation in ["retry", "duplicate"] {
        // A retry retains its frozen source selection and UI strength. Clearing the explicit
        // selection on a duplicate resolves the directive again against that same adapter.
        let changes = if operation == "retry" {
            json!({"prompt":"cat<lora:Batch Style:2>"})
        } else {
            json!({"prompt":"cat<lora:Batch Style:2>","loras":[]})
        };
        let (status, replay) = request(
            app.clone(),
            "POST",
            &format!(
                "/api/v1/jobs/{}/{operation}",
                original["id"].as_str().unwrap()
            ),
            json!({"payloadChanges":changes}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{operation}: {replay}");
        assert_eq!(replay["payload"]["prompt"], "cat");
        assert_eq!(replay["payload"]["prompts"], json!(["cat", "dog"]));
        assert_eq!(replay["payload"]["loras"].as_array().unwrap().len(), 1);
        assert_eq!(replay["payload"]["loras"][0]["id"], "batch_style");
        assert_eq!(
            replay["payload"]["loras"][0]["weight"],
            if operation == "retry" { 0.25 } else { 2.0 }
        );
    }
}

/// sc-24113: the rest of Qwen-Image 2.1's declared control surface, enforced at image enqueue —
/// the ORDERED reference ceiling and the FREE-SIZE envelope.
///
/// Both gates are new to the image lane and both had the same hole before this story. The API's
/// `validate_image_job` never looked at `referenceAssetIds` at all (the only image-side caps were
/// per-family constants deep in the worker, which silently TRUNCATE), and it enforced one blanket
/// 256..=4096 with no stride for every model in the catalog. For a native-resolution model that is
/// both too narrow and too wide: 2.1 renders from 32 px — below the blanket floor — up to 2752 — far
/// below the blanket ceiling — on a 32-px grid. An off-grid or over-cap size therefore passed every
/// check in the app and died inside the provider, reaching the user as a failed render rather than
/// a 400 naming the bound.
///
/// The fixture makes the two homes disagree the way the step-floor test above does: one image model
/// that declares nothing, one that declares the full envelope. Every assertion has its admitting
/// twin, so a gate that simply rejected everything could not pass.
#[tokio::test]
async fn image_reference_count_and_free_size_are_bounded_by_the_models_declared_limits() {
    // The registered row names real pinned repositories; resolve them against a tempdir HF
    // cache, never a developer's real cache (sc-13835).
    let _hf = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "qwen_image_2_1_turbo",
              "name": "Unbounded",
              "family": "qwen-image-2-1",
              "type": "image",
              "adapter": "qwen_image_2_1_turbo",
              "capabilities": ["text_to_image", "image_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/unbounded", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": { "steps": 8, "resolution": "1024x1024" },
              "limits": {},
              "ui": { "label": "Unbounded" }
            },
            {
              "id": "qwen_image_2_1",
              "name": "Qwen Image 2.1",
              "family": "qwen-image-2-1",
              "type": "image",
              "adapter": "qwen_image_2_1",
              "capabilities": ["text_to_image", "image_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "Qwen/Qwen-Image-2.1", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": { "steps": 40, "resolution": "2048x2048", "count": 1 },
              "limits": {
                "resolutions": ["2048x2048", "2400x1792", "2752x1536"],
                "count": [1, 2, 4, 8],
                "minDimension": 32,
                "maxDimension": 2752,
                "requiresDimensionsMultipleOf": 32,
                "maxReferenceAssets": 10,
                "hardMinSteps": 2
              },
              "ui": { "label": "Qwen Image 2.1" }
            }
          ]
        }
        "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Qwen 2.1 Controls Project").await;
    let project_id = project["id"].as_str().expect("project id");

    // Eleven REAL raster assets. sc-24110 added a per-entry half to this gate — each ordered
    // reference must actually be a raster image the project owns — so the ids here have to exist
    // for the COUNT and ORDER assertions below to be reading what they claim to read rather than
    // tripping the per-entry check first.
    let mut uploaded: Vec<String> = Vec::new();
    for index in 0..11 {
        let (_, asset) = request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{project_id}/assets"),
            &format!("reference-{index}.png"),
            "image/png",
            b"png-bytes",
        )
        .await;
        uploaded.push(asset["id"].as_str().expect("asset id").to_owned());
    }
    let refs = |count: usize| -> Vec<String> { uploaded[..count].to_vec() };

    // TEN references: admitted, and — the load-bearing half — the list arrives in the SAME ORDER it
    // was sent. Order is semantic for this family: the template numbers the images (<image1> …) and
    // block-causal attention makes each visible only to what follows, so a reordered payload is a
    // different render, not a cosmetic difference.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "qwen_image_2_1",
            "mode": "edit_image",
            "prompt": "swap the sky",
            "referenceAssetIds": refs(10),
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "10 references are legal: {body}"
    );
    assert_eq!(
        body["payload"]["referenceAssetIds"],
        json!(refs(10)),
        "the ordered list must travel verbatim"
    );

    // ... and swapping two of them is a DIFFERENT payload, not a normalized-away one. This is the
    // assertion that would catch a future "sort or de-dupe the references" change.
    let swapped = json!([uploaded[1], uploaded[0], uploaded[2]]);
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "qwen_image_2_1",
            "mode": "edit_image",
            "prompt": "swap the sky",
            "referenceAssetIds": swapped,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    assert_eq!(body["payload"]["referenceAssetIds"], swapped);
    assert_ne!(
        body["payload"]["referenceAssetIds"],
        json!([uploaded[0], uploaded[1], uploaded[2]]),
        "reordering the references must change the request"
    );

    // ELEVEN: refused at enqueue, naming the cap and the count. Refused rather than truncated,
    // because dropping one renumbers every reference after it.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "qwen_image_2_1",
            "mode": "edit_image",
            "prompt": "swap the sky",
            "referenceAssetIds": refs(11),
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "an 11th reference must be refused at enqueue: {body}"
    );
    let detail = body["detail"].as_str().unwrap_or_default();
    assert!(
        detail.contains("qwen_image_2_1"),
        "names the model: {detail}"
    );
    assert!(detail.contains("up to 10"), "states the cap: {detail}");
    assert!(detail.contains("11"), "states what was asked: {detail}");

    // A model that declares NO cap is untouched: absent means no opinion, so every other image
    // model in the catalog is byte-for-byte unchanged by this gate.
    // qwen_image_2_1_turbo is registered and its compiled row declares a reference cap, so a
    // config-dir copy cannot make it uncapped. flux2_klein_9b is the shipped multi-reference
    // edit model that declares none. By design its native route (like every shipped native image
    // route other than Qwen-Image 2.1) owns its own source contract of at most 4 references, so
    // eleven are refused by that ROUTE, never by this declared-cap gate: the gate stays silent.
    let post_uncapped = |count: usize| {
        let app = app.clone();
        let body = json!({
            "projectId": project_id,
            "model": "flux2_klein_9b",
            "mode": "edit_image",
            "prompt": "swap the sky",
            "referenceAssetIds": refs(count),
        });
        async move { request(app, "POST", "/api/v1/image/jobs", body).await }
    };
    let (status, body) = post_uncapped(1).await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "a model with no declared reference cap is unchanged: {body}"
    );
    let (_, body) = post_uncapped(11).await;
    assert!(
        !body["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("reference images, but this request supplies"),
        "a model with no declared reference cap is unchanged by the declared-cap gate: {body}"
    );

    // FREE SIZE — the declared envelope admits a size the blanket 256 floor would have refused
    // outright, with no model ever getting a say.
    for (width, height) in [(32u32, 32u32), (2752, 1536), (1024, 2048)] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            json!({
                "projectId": project_id,
                "model": "qwen_image_2_1",
                "prompt": "a lighthouse",
                "width": width,
                "height": height,
            }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::CREATED,
            "{width}x{height} is inside the declared envelope and on the grid: {body}"
        );
        // The geometry travels VERBATIM — the gate refuses, it never coerces. Image dimensions
        // have silently coerced in this codebase before (sc-12400), which is exactly how a wrong
        // size reached the engine unnoticed.
        assert_eq!(body["payload"]["width"], width);
        assert_eq!(body["payload"]["height"], height);
    }

    // Over the declared ceiling, below the declared floor, and off the declared grid: each a 400
    // naming its own bound, none of them a silent refit.
    for (width, height, needle) in [
        (2784u32, 2048u32, "2752"),
        (2048, 2784, "2752"),
        (2048, 2050, "32-pixel grid"),
        (2050, 2048, "32-pixel grid"),
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            json!({
                "projectId": project_id,
                "model": "qwen_image_2_1",
                "prompt": "a lighthouse",
                "width": width,
                "height": height,
            }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{width}x{height} is outside the declared envelope: {body}"
        );
        let detail = body["detail"].as_str().unwrap_or_default();
        assert!(
            detail.contains(needle),
            "{width}x{height} must name `{needle}`: {detail}"
        );
    }

    // The blanket floor did NOT move for anyone else. A model that declares no `minDimension`
    // still refuses a sub-256 side — the check moved one layer down, it did not loosen.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "z_image_turbo", // registered; its compiled row declares no minDimension
            "prompt": "a lighthouse",
            "width": 64,
            "height": 64,
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "widening the shape check must not lower the floor for an undeclared model: {body}"
    );
    assert!(
        body["detail"].as_str().unwrap_or_default().contains("256"),
        "the historical floor is still the one that refuses it: {body}"
    );

    // COUNT — the declared ladder tops out at 8, which is also the API's blanket ceiling, so both
    // halves are asserted against the same number from opposite sides.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "qwen_image_2_1",
            "prompt": "a lighthouse",
            "count": 8,
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "8 is the declared maximum: {body}"
    );
    assert_eq!(body["payload"]["count"], 8);

    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "qwen_image_2_1",
            "prompt": "a lighthouse",
            "count": 9,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "9 is past the ceiling");

    // SEED and NEGATIVE PROMPT + TRUE-CFG GUIDANCE round-trip verbatim. They are not gated by
    // anything — which is the point: they are part of the declared surface and nothing in this
    // story may have started rewriting them.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "qwen_image_2_1",
            "prompt": "a lighthouse",
            "seed": 4242,
            "negativePrompt": "watermark, blurry",
            "advanced": { "steps": 40, "guidanceScale": 4.0 },
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    assert_eq!(body["payload"]["seed"], 4242);
    assert_eq!(body["payload"]["negativePrompt"], "watermark, blurry");
    assert_eq!(body["payload"]["advanced"]["steps"], 40);
    assert_eq!(body["payload"]["advanced"]["guidanceScale"], 4.0);

    // TRANSPARENCY — the toggle rides `advanced.transparentBackground` and round-trips untouched,
    // so the worker's `qwen_alpha` adapter sees exactly what the user asked for. ⚠️ The key name is
    // stable (it is a SceneWorks request axis); the ENGINE-side names it maps to are provisional
    // pending inference sc-24111 and are spelled only in `crates/sceneworks-worker/src/qwen_alpha.rs`
    // and `apps/web/src/qwenAlpha.js`.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "qwen_image_2_1",
            "prompt": "a cut-out courier on a transparent background",
            "advanced": { "transparentBackground": true },
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    assert_eq!(
        body["payload"]["advanced"]["transparentBackground"],
        json!(true),
        "the transparency request must reach the worker verbatim"
    );

    // ... and an omitted toggle stays omitted. Defaulting it to `false` would write a new key onto
    // every image job in the app for a value that means "the default".
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "model": "qwen_image_2_1",
            "prompt": "an opaque courier",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    assert!(
        body["payload"]["advanced"]
            .get("transparentBackground")
            .is_none(),
        "an opaque render must put nothing new on the wire: {body}"
    );
}

/// sc-24112 — the declared request-geometry ENVELOPE (`admissionGeometry`) is enforced at ENQUEUE,
/// not only in the worker. 2752x2752 passes every per-side check (`maxDimension: 2752`, the 32-px
/// grid) and is still 7.57 Mpx against the 4.30 Mpx largest-preset area; before this the API
/// accepted it and the job failed later in the worker. Driven off the SHIPPED catalog entry, so the
/// envelope under test is the declared one, with an admitting twin at the widest real preset.
///
/// *Mutation that reds this:* removing the `refuse_over_envelope` call from `create_image_job`.
#[tokio::test]
async fn image_jobs_outside_the_declared_admission_envelope_are_refused_at_enqueue() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let shipped: Value = serde_json::from_str(&sceneworks_core::jsonc::strip_jsonc_comments(
        sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS
            .iter()
            .find(|(name, _)| *name == "builtin.models.jsonc")
            .expect("builtin.models.jsonc embedded")
            .1,
    ))
    .expect("builtin.models.jsonc parses");
    let entry = shipped["models"]
        .as_array()
        .expect("models array")
        .iter()
        .find(|model| model["id"] == "qwen_image_2_1")
        .expect("qwen_image_2_1 is in the shipped catalog")
        .clone();
    assert!(
        entry.get("admissionGeometry").is_some(),
        "precondition: the shipped entry declares its envelope"
    );
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        serde_json::to_string(&json!({ "schemaVersion": 1, "models": [entry] }))
            .expect("fixture serializes"),
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Qwen 2.1 Envelope Project").await;
    let project_id = project["id"].as_str().expect("project id");
    let enqueue = |width: u32, height: u32| {
        request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            json!({
                "projectId": project_id,
                "model": "qwen_image_2_1",
                "prompt": "a lighthouse",
                "width": width,
                "height": height,
            }),
        )
    };

    let (status, body) = enqueue(2752, 1536).await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "the widest shipped preset is inside the envelope: {body}"
    );

    let (status, body) = enqueue(2752, 2752).await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "2752x2752 is over the declared area: {body}"
    );
    let detail = body["detail"].as_str().unwrap_or_default();
    assert!(
        detail.contains("4300800"),
        "must name the declared area: {detail}"
    );
    assert!(
        detail.contains("refused rather than silently resized"),
        "{detail}"
    );
}

/// sc-24110 — the parts of the ordered-conditioning contract the count gate above cannot see.
///
/// `image_reference_count_and_free_size_are_bounded_by_the_models_declared_limits` owns the CEILING
/// and the ORDER; both read `limits.maxReferenceAssets`, which stays the single source of truth for
/// the number. What it cannot express is everything else the ordered list can be wrong about, and
/// each of these was a render failure or a silently different render before:
///
///   * the cap is over the FLATTENED list. The engine receives ONE list, and on this model
///     `sourceAssetId` and `maskAssetId` are entries in it — a mask is an ordinary reference the
///     prompt names, not a mask tensor. Counting `referenceAssetIds` alone would admit
///     `source + mask + 9` as "nine references" and hand the worker eleven images.
///   * a conditioned mode with NOTHING to condition on. The conditioned modes ARE the conditioning
///     call; falling back to text-to-image would render something the caller did not ask for.
///   * a per-reference `strength`. Upstream's condition images have no strength at all, and the
///     engine refuses anything but unset-or-1.0 — after the weights are loaded.
///   * an entry that is not a raster image this project owns. The worker would fail the job at
///     decode time, by which point a job exists and a GPU has been claimed.
#[tokio::test]
async fn qwen_image_2_1_edit_validates_the_whole_ordered_conditioning_list() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "qwen_image_2_1_turbo",
              "name": "Unbounded",
              "family": "qwen-image-2-1",
              "type": "image",
              "adapter": "qwen_image_2_1_turbo",
              "capabilities": ["text_to_image", "image_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/unbounded", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": { "steps": 8, "resolution": "1024x1024" },
              "limits": {},
              "ui": { "label": "Unbounded" }
            },
            {
              "id": "qwen_image_2_1",
              "name": "Qwen Image 2.1",
              "family": "qwen-image-2-1",
              "type": "image",
              "adapter": "qwen_image_2_1",
              "capabilities": ["text_to_image", "image_to_image", "edit_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "Qwen/Qwen-Image-2.1", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": { "steps": 40, "resolution": "2048x2048", "count": 1 },
              "limits": { "hardMinSteps": 2, "maxReferenceAssets": 10 },
              "ui": { "label": "Qwen Image 2.1" }
            }
          ]
        }
        "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Qwen 2.1 Ordered Conditioning").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    // TWELVE distinct assets. The count below is over DISTINCT ids — the ordered list is deduped,
    // because the ordinary Image-Editor payload names its working image in both `sourceAssetId` and
    // the head of `referenceAssetIds`. A fixture whose carriers OVERLAP would therefore be counting
    // fewer images than it names, and an "eleven" case built from overlapping slices is really a
    // nine: it would pass against a gate that had no flattening at all.
    let mut assets: Vec<String> = Vec::new();
    for index in 0..12 {
        let (_, asset) = request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{project_id}/assets"),
            &format!("reference-{index}.png"),
            "image/png",
            b"png-bytes",
        )
        .await;
        assets.push(asset["id"].as_str().expect("asset id").to_owned());
    }
    let post = |body: Value| {
        let app = app.clone();
        async move { request(app, "POST", "/api/v1/image/jobs", body).await }
    };

    // ── The cap is over the FLATTENED list: source + mask + 9 is ELEVEN images, not nine.
    let (status, body) = post(json!({
        "projectId": project_id,
        "model": "qwen_image_2_1",
        "mode": "edit_image",
        "prompt": "compose these",
        "sourceAssetId": assets[0],
        "maskAssetId": assets[1],
        "referenceAssetIds": assets[2..11]
    }))
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "source + mask + 9 DISTINCT references is eleven images in ONE ordered list: {body}"
    );
    assert!(
        body["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("up to 10"),
        "{body}"
    );

    // …and the same three carriers at TEN are admitted, so the count is a count and not a
    // blanket refusal of the mask/source carriers.
    let (status, body) = post(json!({
        "projectId": project_id,
        "model": "qwen_image_2_1",
        "mode": "edit_image",
        "prompt": "compose these",
        "sourceAssetId": assets[0],
        "maskAssetId": assets[1],
        "referenceAssetIds": assets[2..10]
    }))
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "source + mask + 8 DISTINCT references is exactly ten: {body}"
    );
    assert_eq!(
        body["payload"]["maskAssetId"], assets[1],
        "the mask travels as an ordinary ordered reference — it is NOT stripped"
    );

    // ── DEDUPE, at the count the cap is measured against. This is the ORDINARY Image-Editor
    // payload: the web leads `referenceAssetIds` with the working image and ALSO sets
    // `sourceAssetId`, so the same asset is named twice. Counting it twice would burn one of the
    // model's ten slots on a duplicate and renumber every reference after it — and would reject a
    // legal ten-image edit as eleven.
    let (status, body) = post(json!({
        "projectId": project_id,
        "model": "qwen_image_2_1",
        "mode": "edit_image",
        "prompt": "compose these",
        "sourceAssetId": assets[0],
        "referenceAssetIds": [assets[0], assets[1], assets[2], assets[3], assets[4],
                              assets[5], assets[6], assets[7], assets[8], assets[9]]
    }))
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "the working image named twice is ONE image — ten distinct ids is at the cap, not over it: {body}"
    );

    // …and the dedupe is not a way to sneak past the cap: eleven DISTINCT ids still refuse, even
    // when one of them is also the source.
    let (status, body) = post(json!({
        "projectId": project_id,
        "model": "qwen_image_2_1",
        "mode": "edit_image",
        "prompt": "compose these",
        "sourceAssetId": assets[0],
        "referenceAssetIds": [assets[0], assets[1], assets[2], assets[3], assets[4], assets[5],
                              assets[6], assets[7], assets[8], assets[9], assets[10]]
    }))
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "eleven distinct images is still eleven: {body}"
    );

    // ── ZERO references on a conditioned mode.
    for mode in ["edit_image", "character_image"] {
        let (status, body) = post(json!({
            "projectId": project_id,
            "model": "qwen_image_2_1",
            "mode": mode,
            "prompt": "compose these"
        }))
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{mode} with nothing to condition on must be refused: {body}"
        );
        let detail = body["detail"].as_str().unwrap_or_default();
        assert!(
            detail.contains("qwen_image_2_1"),
            "names the model: {detail}"
        );
        assert!(detail.contains("supplies none"), "{detail}");
    }

    // ── STRENGTH, refused in the ENGINE's terms. 1.0 IS full weight and is admitted.
    for (advanced, admitted) in [
        (json!({ "strength": 0.5 }), false),
        (json!({ "referenceStrength": 0.8 }), false),
        (json!({ "strength": 1.0 }), true),
    ] {
        let (status, body) = post(json!({
            "projectId": project_id,
            "model": "qwen_image_2_1",
            "mode": "edit_image",
            "prompt": "compose these",
            "referenceAssetIds": [assets[0]],
            "advanced": advanced
        }))
        .await;
        if admitted {
            assert_eq!(
                status,
                StatusCode::CREATED,
                "a strength of exactly 1.0 is what full weight spells: {body}"
            );
        } else {
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{advanced} must be refused: {body}"
            );
            let detail = body["detail"].as_str().unwrap_or_default();
            assert!(
                detail.contains("full weight") && detail.contains("no strength"),
                "the refusal must carry the engine's reason: {detail}"
            );
        }
    }

    // ── PER-ENTRY existence and format, naming the ORDINAL — on a route where position is
    // semantic, "reference 2" is something the caller can act on where a bare id is not.
    let (status, body) = post(json!({
        "projectId": project_id,
        "model": "qwen_image_2_1",
        "mode": "edit_image",
        "prompt": "compose these",
        "referenceAssetIds": [assets[0], "not-an-asset"]
    }))
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("reference 2"),
        "names the ordinal, not just the id: {body}"
    );

    // ── A malformed carrier fails CLOSED rather than reading as "not supplied".
    let (status, body) = post(json!({
        "projectId": project_id,
        "model": "qwen_image_2_1",
        "mode": "edit_image",
        "prompt": "compose these",
        "referenceAssetIds": [assets[0], "  "]
    }))
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    // ── The declared cap applies only to this model. A second native route with no authored
    // reference cap admits both one and eleven valid references through its own source contract.
    // qwen_image_2_1_turbo is registered and its compiled row declares a reference cap, so a
    // config-dir copy cannot make it uncapped. flux2_klein_9b is the shipped multi-reference
    // edit model that declares none.
    // By design flux2_klein_9b's native route admits at most 4 references through its own source
    // contract, so the eleven-reference request is refused by that route, not by the declared cap.
    let body = json!({
        "projectId": project_id, "model": "flux2_klein_9b", "mode": "edit_image",
        "prompt": "compose these", "referenceAssetIds": [assets[0]]
    });
    let (status, response) = post(body.clone()).await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "a model declaring no cap admits its own valid reference request: {body} -> {response}"
    );
    let body = json!({
        "projectId": project_id, "model": "flux2_klein_9b", "mode": "edit_image",
        "prompt": "compose these", "referenceAssetIds": assets[0..11]
    });
    let (_, response) = post(body.clone()).await;
    assert!(
        !response["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("reference images, but this request supplies"),
        "the declared cap applies only to the declaring model: {body} -> {response}"
    );

    // ── And plain text-to-image on the capped model is not this gate's business either.
    let (status, body) = post(json!({
        "projectId": project_id,
        "model": "qwen_image_2_1",
        "prompt": "a lighthouse"
    }))
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
}

/// sc-19426: `limits.hardMinSteps` is enforced at enqueue against the POST-PRESET model's floor,
/// and — the part that makes the key worth existing — a below-floor request is REFUSED rather than
/// raised onto the floor.
///
/// The fixture makes the two plausible homes disagree, exactly as the duration and fps tests above
/// do:
///   * default video model — no floor at all (1 step is fine)
///   * `mochi_1`             — floor 2, the MiniMax-H3 shape
///
/// `advanced.steps: 1` is the discriminator. A gate reading the DTO's stale `payload.model` — i.e.
/// inside `validate_video_job`, which runs BEFORE `apply_recipe_preset_to_video_payload` — sees the
/// default's absent floor, admits it, and enqueues a job whose scheduler cannot build a schedule
/// from a single sigma grid point.
#[tokio::test]
async fn video_steps_under_the_post_preset_models_hard_floor_is_rejected() {
    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    // The shipped default video model (ltx_2_3) is registered and its compiled row declares a fixed
    // 8-step schedule, so a config-dir copy cannot make it step-agnostic. The "no floor / no menu"
    // comparison model is wan_2_2: a registered text-to-video model that declares no step contract.
    let default_video_model = "wan_2_2".to_owned();
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "__DEFAULT_VIDEO_MODEL__",
              "name": "Default Vid",
              "family": "ltx-video",
              "type": "video",
              "adapter": "ltx_video",
              "capabilities": ["text_to_video"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/default-vid", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": { "steps": 8 },
              "limits": {},
              "ui": { "label": "Default Vid" }
            },
            {
              "id": "mochi_1",
              "name": "Preset Vid",
              "family": "minimax-h3",
              "type": "video",
              "adapter": "minimax_h3",
              "capabilities": ["text_to_video"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/mochi_1", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": { "steps": 50 },
              "limits": { "hardMinSteps": 2 },
              "ui": { "label": "Preset Vid" }
            }
          ]
        }
        "#
        .replace("__DEFAULT_VIDEO_MODEL__", &default_video_model),
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "presets": [
            {
              "id": "preset_override",
              "name": "Preset Override",
              "workflow": "text_to_video",
              "model": "mochi_1",
              "defaults": {},
              "prompt": { "prefix": "cinematic", "suffix": "smooth" }
            }
          ]
        }
        "#,
    )
    .expect("builtin recipe presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user recipe presets writes");

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Step Floor Project").await;
    let project_id = project["id"].as_str().expect("project id");

    // 1 step: fine for the default (no floor) but under the preset-resolved model's 2. `model`
    // omitted so the preset's model wins — the sc-12300 shape.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "advanced": { "steps": 1 },
            "recipePresetId": "preset_override"
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "1 step under mochi_1's 2-step floor must be refused at enqueue, not raised: {body}"
    );
    let detail = body["detail"].as_str().unwrap_or_default();
    assert!(
        detail.contains("mochi_1"),
        "names the model whose floor applied — NOT the default's: {detail}"
    );
    assert!(
        detail.contains("at least 2 sampling steps"),
        "states the floor: {detail}"
    );
    assert!(
        detail.contains("asks for 1."),
        "states what was asked: {detail}"
    );

    // At-floor admits: 2 is exactly the floor, and the bound is `<`. This is what keeps the
    // assertion above from passing for a gate that simply rejects everything.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "advanced": { "steps": 2 },
            "recipePresetId": "preset_override"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "2 is at the floor: {body}");
    assert_eq!(body["payload"]["model"], "mochi_1");
    assert_eq!(
        body["payload"]["advanced"]["steps"], 2,
        "the admitted count travels VERBATIM — the gate refuses, it never rewrites"
    );

    // A request naming NO steps is admitted even on the floored model: `advanced` is a passthrough
    // map with no blanket step count, so an omitted `steps` means the engine picks. Refusing it
    // would be the sc-12400 regression on a new axis.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "recipePresetId": "preset_override"
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "a steps-less payload must not be refused by the floor: {body}"
    );

    // ...and the SAME 1-step request against the default model (no floor) is admitted, proving the
    // rejection above came from the per-model floor rather than a blanket step bound.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "advanced": { "steps": 1 },
            "model": default_video_model
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "the default model declares no floor, so 1 step is its own business: {body}"
    );
}

/// sc-19502: `limits.steps` — the EXACT-value menu — is enforced at enqueue, and the half a floor
/// could never express is enforced too: an OVER-menu count is refused.
///
/// This is the reachability half of the story. `limits.steps: [8]` is only a real constraint if a
/// real HTTP request trips it, and `advanced.steps: 30` is the exact payload the story names: it
/// used to be accepted here, then 400 late from the candle engine after dispatch, or — on mlx — be
/// accepted and silently rendered at 8, a control that visibly did nothing.
///
/// The fixture makes the two plausible homes disagree the same way the floor test above does:
///   * default video model — no menu at all (30 steps is its own business)
///   * `mochi_1`           — menu `[8]`, the distilled shape
///
/// Both ids are REAL routed video models, and `mochi_1` is the same id the floor test above uses.
/// The menu model cannot be a made-up id: the sc-19504 no-lane gate runs last on the enqueue path
/// and refuses any video request no backend's claim predicate accepts, so a synthetic id 400s for
/// "no backend implements it" and the ON-menu `201` arm below — the one that keeps the rejections
/// above from passing for a gate that simply refuses every step count — can never be reached.
/// `mochi_1` is `video_mlx_routed` + `candle_video_routed` and serves `text_to_video` only, so both
/// lanes claim it on every platform. The menu itself is fixture-declared, which is the point: this
/// asserts the ENFORCEMENT of `limits.steps`, not any particular model's declaration of it.
///
/// It was `ltx_2_3_eros` until the 2026-08-19 main sync. That id is now a product WITHDRAWAL
/// off-Mac (sc-18902 removed its candle route; `video_model_withdrawn_on_platform` names it
/// literally), so on `parity-rust` the platform gate 400'd first with "available only on macOS" and
/// the catalog read below could not find the row at all — a fixture id that had quietly become
/// platform-dependent. Nothing about the step-menu contract changed; only the id it is asserted on.
#[tokio::test]
async fn video_steps_off_the_post_preset_models_exact_menu_is_rejected() {
    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    // The shipped default video model (ltx_2_3) is registered and its compiled row declares a fixed
    // 8-step schedule, so a config-dir copy cannot make it step-agnostic. The "no floor / no menu"
    // comparison model is wan_2_2: a registered text-to-video model that declares no step contract.
    let default_video_model = "wan_2_2".to_owned();
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "__DEFAULT_VIDEO_MODEL__",
              "name": "Default Vid",
              "family": "ltx-video",
              "type": "video",
              "adapter": "ltx_video",
              "capabilities": ["text_to_video"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/default-vid", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": { "steps": 8 },
              "limits": {},
              "ui": { "label": "Default Vid" }
            },
            {
              "id": "mochi_1",
              "name": "Distilled Vid",
              "family": "ltx-video",
              "type": "video",
              "adapter": "ltx_video",
              "capabilities": ["text_to_video"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/mochi_1", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": { "steps": 8 },
              "limits": { "steps": [8] },
              "ui": { "label": "Distilled Vid" }
            }
          ]
        }
        "#
        .replace("__DEFAULT_VIDEO_MODEL__", &default_video_model),
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "presets": [
            {
              "id": "preset_override",
              "name": "Preset Override",
              "workflow": "text_to_video",
              "model": "mochi_1",
              "defaults": {},
              "prompt": { "prefix": "cinematic", "suffix": "smooth" }
            }
          ]
        }
        "#,
    )
    .expect("builtin recipe presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user recipe presets writes");

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Step Menu Project").await;
    let project_id = project["id"].as_str().expect("project id");

    // THE CASE THE STORY NAMES. 30 steps: over the menu, so a FLOOR-shaped key would have admitted
    // it. `model` omitted so the preset's model wins — the sc-12300 shape.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "advanced": { "steps": 30 },
            "recipePresetId": "preset_override"
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "30 steps is off mochi_1's exact menu and must be refused at enqueue: {body}"
    );
    let detail = body["detail"].as_str().unwrap_or_default();
    assert!(
        detail.contains("mochi_1"),
        "names the model whose menu applied — NOT the default's: {detail}"
    );
    assert!(
        detail.contains("fixed 8-step schedule"),
        "states the legal value: {detail}"
    );
    assert!(
        detail.contains("asks for 30 steps"),
        "states what was asked: {detail}"
    );

    // Under-menu is refused too, so the menu is not secretly a ceiling.
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "advanced": { "steps": 4 },
            "recipePresetId": "preset_override"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "4 is off the menu as well");

    // ON the menu admits, and travels VERBATIM. This is what keeps the assertions above from
    // passing for a gate that simply rejects every step count.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "advanced": { "steps": 8 },
            "recipePresetId": "preset_override"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "8 is the menu: {body}");
    assert_eq!(body["payload"]["model"], "mochi_1");
    assert_eq!(
        body["payload"]["advanced"]["steps"], 8,
        "the admitted count travels VERBATIM — the gate refuses, it never rewrites"
    );

    // A request naming NO steps is admitted: `advanced` is a passthrough map, so an omitted `steps`
    // means the engine runs its baked schedule. Refusing it would make every distilled model
    // unusable without the caller knowing its magic number.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "recipePresetId": "preset_override"
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "a steps-less payload must not be refused by the menu: {body}"
    );

    // ...and the SAME 30-step request against the default model (no menu) is admitted, proving the
    // rejection above came from the per-model menu rather than a blanket step bound.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "advanced": { "steps": 30 },
            "model": default_video_model
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "the default model declares no menu, so 30 steps is its own business: {body}"
    );

    // REACHABILITY FOR THE UI HALF. Video Studio pins its Steps control off `limits.steps`, which
    // only works if the catalog endpoint actually serializes the key — a `limits` block that
    // allowlisted its contents would leave the control free while the gate above still refused, i.e.
    // the UI/gate desync this story exists to remove. Asserted on the wire rather than by reading
    // the serializer.
    let (status, catalog) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "catalog lists: {catalog}");
    let listed = catalog
        .as_array()
        .expect("catalog is an array")
        .iter()
        .find(|model| model["id"] == "mochi_1")
        .expect("mochi_1 is listed");
    assert_eq!(
        listed["limits"]["steps"],
        json!([8]),
        "the catalog must carry limits.steps through to the studio: {listed}"
    );
}

/// sc-12400 — the regression sc-12297 shipped: a request that names **no duration at all** was
/// rejected for "asking for 6s", on 7 of the 10 shipped video models.
///
/// Against the REAL manifest, because the whole bug is that the DTO's blanket 6.0 was never compared
/// to the caps sc-12297 began enforcing — a fixture would let me pick a cap that hides it.
///
/// This is the exact payload the MCP `generate_video` tool sends when its caller names only a model
/// and a prompt (`server.rs` omits every `None` optional), so it is the natural non-UI call, not an
/// edge case. Before the fix: `400 mochi_1 renders clips up to 5s, but this request asks for 6s` —
/// naming a value the caller never set, with a lever for a field they never touched.
#[tokio::test]
async fn a_video_request_naming_no_duration_is_admitted_at_the_models_own_default() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    sceneworks_core::builtin_manifests::seed_builtin_manifests(
        &settings.config_dir,
        sceneworks_core::builtin_manifests::SeedMode::Overwrite,
    )
    .expect("builtin manifests seed");

    let app = create_app(settings).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Duration Default Project").await;
    let project_id = project["id"].as_str().expect("project id");

    // Every shipped video model whose cap is UNDER the old blanket 6.0 — i.e. every model this
    // regression bricked — plus ltx_2_3, whose cap of 15 admitted 6.0 and which therefore stayed
    // green throughout. Listing the survivor alongside the victims is what makes this a per-model
    // assertion rather than "the route works".
    //
    // Each row now carries a mode the model actually SERVES, plus that mode's required media
    // (sc-19504). It used to submit `text_to_video` for all seven, which three of them do not do at
    // all — `scail2_14b` is animate/replace only, `wan_2_2_vace_fun_14b` is replace only — so those
    // rows were asserting a 201 on a job NO lane would have
    // claimed, i.e. one that would have sat queued forever. The enqueue no-lane gate refuses that
    // shape now, and the fix is to drive each model where it lives: the duration default this test
    // is about is resolved from the manifest entry and is mode-independent, so nothing is weakened.
    for (model, mode, media, want_duration) in [
        (
            "scail2_14b",
            "animate_character",
            json!({ "sourceClipAssetId": "clip-1", "referenceAssetIds": ["img-1"] }),
            5.0,
        ),
        ("wan_2_2_t2v_14b", "text_to_video", json!({}), 5.0),
        (
            "wan_2_2_i2v_14b",
            "image_to_video",
            json!({ "sourceAssetId": "img-1" }),
            5.0,
        ),
        (
            "wan_2_2_vace_fun_14b",
            "replace_person",
            json!({
                "sourceClipAssetId": "clip-1",
                "personTrackId": "track-1",
                "characterId": "character-1"
            }),
            5.0,
        ),
        ("ltx_2_3", "text_to_video", json!({}), 6.0),
    ] {
        let mut request_body = json!({
            "projectId": project_id,
            "mode": mode,
            "prompt": "a fox runs",
            "model": model
        });
        request_body
            .as_object_mut()
            .expect("body object")
            .extend(media.as_object().expect("media object").clone());
        let (status, body) = request(app.clone(), "POST", "/api/v1/video/jobs", request_body).await;
        assert_eq!(
            status,
            StatusCode::CREATED,
            "{model}: a request naming no duration must be admitted, not 400'd for a value it \
             never set: {body}"
        );
        assert_eq!(
            body["payload"]["duration"], want_duration,
            "{model}: the enqueued payload records the model's declared defaults.duration, not the \
             blanket 6.0: {body}"
        );
    }

    // A NAMED over-cap duration is still refused — the cap is intact; only the phantom 6.0 is gone.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "model": "wan_2_2_t2v_14b",
            "duration": 30
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "sc-12297's cap must still refuse a duration the caller actually asked for: {body}"
    );
    assert!(body["detail"]
        .as_str()
        .unwrap_or_default()
        .contains("asks for 30s"));

    // The GEOMETRY axis of the same bug — the third dead `defaults.*` key. No 400 to observe here
    // (dimensions coerce), so the observable is the enqueued size itself: `wan_2_2_t2v_14b` must
    // take its declared 1280x720 native bucket (stride 16), NOT the blanket 768x512 it never
    // advertises. `ltx_2_3` (768x512) comes along to prove this reads the per-model value rather
    // than one hardcoded pair.
    for (model, want_w, want_h) in [
        // True 720p since sc-12308 (#1581) lifted the A14B area cap to its real 921,600.
        ("wan_2_2_t2v_14b", 1280, 720),
        ("ltx_2_3", 768, 512),
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/video/jobs",
            json!({
                "projectId": project_id,
                "mode": "text_to_video",
                "prompt": "a fox runs",
                "model": model
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{model}: {body}");
        assert_eq!(
            (
                body["payload"]["width"].as_u64(),
                body["payload"]["height"].as_u64()
            ),
            (Some(want_w), Some(want_h)),
            "{model}: a size-less request must enqueue the model's declared defaults.resolution: \
             {body}"
        );
    }

    // A NAMED size is still honored verbatim — resolution fills a gap, it does not override.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_video",
            "prompt": "a fox runs",
            "model": "ltx_2_3",
            "width": 640,
            "height": 384
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    assert_eq!(
        (
            body["payload"]["width"].as_u64(),
            body["payload"]["height"].as_u64()
        ),
        (Some(640), Some(384)),
        "a caller's own size must not be replaced by the model's default: {body}"
    );
}

/// sc-12400 (image half): a request that names no size renders the MODEL's declared
/// `defaults.resolution`, not a blanket 1024 square.
///
/// The image twin of `a_video_request_naming_no_duration_is_admitted_at_the_models_own_default`,
/// and against the REAL manifest for the same reason: the bug is precisely that the DTO's blanket
/// was never compared to what each model declares, so a fixture would let me pick the values that
/// hide it.
///
/// No 400 to observe on this axis — geometry coerces — so the observable IS the enqueued size. The
/// expectations are transcribed from the manifest, never derived from `default_resolution`: routing
/// them through the function under test is what made the video half's first cut a tautology that
/// survived deleting the feature.
#[tokio::test]
async fn an_image_request_naming_no_size_renders_the_models_own_declared_resolution() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    sceneworks_core::builtin_manifests::seed_builtin_manifests(
        &settings.config_dir,
        sceneworks_core::builtin_manifests::SeedMode::Overwrite,
    )
    .expect("builtin manifests seed");

    let app = create_app(settings).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Image Default Resolution Project")
            .await;
    let project_id = project["id"].as_str().expect("project id");

    // A matrix that pins each axis INDEPENDENTLY. `defaults.resolution` and `defaults.count` are
    // read by separate code, so a fixture where the two always agree cannot tell a working pair
    // from one reader quietly carrying the other.
    //
    // Every id here is verified to exist. The first cut used `flux1_schnell`, which is NOT a model
    // (it is `flux_schnell`): it resolved to `{}`, took the unknown-model blanket, and passed —
    // green, while testing nothing about a declared default. **A typo'd id is a silent no-op in
    // this test by construction**, which is exactly why the control row must be a REAL model whose
    // declarations happen to equal the blankets.
    for (model, want_w, want_h, want_count) in [
        // BOTH axes discriminate. 2048x2048 + count 1: the blankets rendered this at HALF
        // resolution and FOUR times over, on the text/infographic family where pixels are the
        // entire point — and honoring only the size made the bare call 4x MORE expensive.
        ("sensenova_u1_8b_infographic_v3", 2048, 2048, 1),
        ("sensenova_u1_8b_infographic_v3_fast", 2048, 2048, 1),
        // COUNT discriminates, resolution coincides — red if the count reader is dropped, green if
        // only the size reader works.
        ("z_image", 1024, 1024, 1),
        // A resolution BELOW the blanket (the other rows only ever raise it). The resolution-only
        // mirror row was Chroma1 Flash (768x768, count 4); since SW-F408 retired it no shipped
        // image model declares a non-blanket resolution with the blanket count.
        ("supra2_img", 256, 256, 1),
        // NEITHER discriminates: a real model whose declarations equal both blankets. Keeps the
        // rows above from passing for a reader that returns some other model's values.
        ("z_image_turbo", 1024, 1024, 4),
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            json!({
                "projectId": project_id,
                "mode": "text_to_image",
                "prompt": "a fox",
                "model": model
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{model}: {body}");
        assert_eq!(
            (
                body["payload"]["width"].as_u64(),
                body["payload"]["height"].as_u64()
            ),
            (Some(want_w), Some(want_h)),
            "{model}: a size-less request must enqueue the model's declared defaults.resolution: \
             {body}"
        );
        assert_eq!(
            body["payload"]["count"].as_u64(),
            Some(want_count),
            "{model}: a count-less request must enqueue the model's declared defaults.count, not \
             the blanket 4: {body}"
        );
        // The seed batch is generated from the RESOLVED count, so it must agree — otherwise a
        // count-1 model would still carry four seeds and the payload would contradict itself.
        assert_eq!(
            body["payload"]["seeds"].as_array().map(Vec::len),
            Some(want_count as usize),
            "{model}: one seed per image actually rendered: {body}"
        );
    }

    // A NAMED size is honored verbatim — resolution fills a gap, it never overrides.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_image",
            "prompt": "a fox",
            "model": "sensenova_u1_8b_infographic_v3",
            "width": 512,
            "height": 512
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    assert_eq!(
        (
            body["payload"]["width"].as_u64(),
            body["payload"]["height"].as_u64()
        ),
        (Some(512), Some(512)),
        "a caller's own size must not be replaced by the model's default: {body}"
    );
}

// --- sc-13134: server-side Style fold (headless/MCP parity with the web composer) -----------

/// Write the minimal builtin manifests a Style-fold image job needs into `<config>/manifests`:
/// a single image model, empty user models, and a small Style catalog carrying one group with one
/// sub-style. Returns nothing — the caller builds the app from the same temp dir.
fn write_style_test_manifests(config_dir: &std::path::Path) {
    let manifests = config_dir.join("manifests");
    std::fs::create_dir_all(&manifests).expect("manifest dir creates");
    std::fs::write(
        manifests.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "z_image_turbo",
              "name": "Img Model",
              "family": "z-image",
              "type": "image",
              "adapter": "z_image_diffusers",
              "capabilities": ["text_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/img", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": {},
              "loraCompatibility": { "families": ["z-image"] },
              "ui": { "label": "Img" }
            },
            {
              "id": "sdxl",
              "name": "SDXL",
              "family": "sdxl",
              "type": "image",
              "adapter": "sdxl_diffusers",
              "capabilities": ["text_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/sdxl", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": {},
              "ui": { "label": "SDXL" }
            },
            {
              "id": "anima_base",
              "name": "Tag Model",
              "family": "anima",
              "type": "image",
              "adapter": "mlx_anima",
              "captionStyle": "tags",
              "capabilities": ["text_to_image"],
              "downloads": [
                { "provider": "huggingface", "repo": "owner/tag", "files": ["*.safetensors"], "default": true }
              ],
              "paths": {},
              "defaults": {},
              "limits": {},
              "loraCompatibility": { "families": ["anima"] },
              "ui": { "label": "Tag" }
            }
          ]
        }
        "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        manifests.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    // A tiny Style catalog shaped exactly like the shipped builtin.styles.jsonc: one group
    // (its `description` is the group's "overall" style text) with one sub-style (`prompt`).
    std::fs::write(
        manifests.join("builtin.styles.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "source": "documents/style.txt",
          "promptTemplate": "Description: {subject}\nStyle: {style}",
          "groups": [
            {
              "id": "test-anime",
              "name": "Test Anime",
              "description": "broad test anime look",
              "styles": [
                { "id": "test-ghibli", "name": "Test Ghibli", "prompt": "gentle hand-painted" }
              ]
            }
          ]
        }
        "#,
    )
    .expect("builtin styles writes");
}

#[tokio::test]
async fn styled_image_job_folds_style_server_side_from_style_id() {
    // Headless/MCP parity (sc-13134): a client that sends a `styleId` + a RAW prompt gets the
    // exact `Subject:`/`Style:` composition the web composer produces — including the
    // directive-collision splice (a user `Setting:` line stays a top-level sibling, the free text
    // folds into Subject). This is the whole point of the story: the same styled prompt whether
    // the fold happens on the web or on the server.
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_style_test_manifests(&temp_dir.path().join("config"));

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Styled Job Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    // Sub-style id → its `prompt` ("gentle hand-painted"); "a fox" becomes the leading Subject and
    // the user's `Setting:` directive is kept as a trailing sibling — byte-identical to
    // composeStyledPrompt.
    let (status, styled) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_image",
            "prompt": "a fox\nSetting: snowy field",
            "model": "z_image_turbo",
            "count": 1,
            "width": 1024,
            "height": 1024,
            "styleId": "test-ghibli"
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "styled job created: {styled:?}"
    );
    assert_eq!(
        styled["payload"]["prompt"],
        "Subject: a fox\nStyle: gentle hand-painted\nSetting: snowy field",
        "server-side fold must match the web composer output"
    );

    // A GROUP id resolves to that group's `description` (the "overall" style), sc-13171 parity.
    let (status, group_styled) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_image",
            "prompt": "a fox",
            "model": "z_image_turbo",
            "count": 1,
            "width": 1024,
            "height": 1024,
            "styleId": "test-anime"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{group_styled:?}");
    assert_eq!(
        group_styled["payload"]["prompt"],
        "Description: a fox\nStyle: broad test anime look"
    );

    // An unknown styleId is a clean 400, not a silent no-op.
    let (status, err) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_image",
            "prompt": "a fox",
            "model": "z_image_turbo",
            "count": 1,
            "width": 1024,
            "height": 1024,
            "styleId": "no-such-style"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{err:?}");
}

#[tokio::test]
async fn styled_image_job_rejects_a_style_on_a_tag_convention_model() {
    // Booru-tag models (`captionStyle: "tags"`) take comma-separated tags, so the prose Style catalog
    // does not apply. The studio hides the axis; a headless/MCP caller that sends a styleId anyway
    // must get a named 400 rather than a silently prose-wrapped prompt.
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_style_test_manifests(&temp_dir.path().join("config"));

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Tag Model Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let body = json!({
        "projectId": project_id,
        "mode": "text_to_image",
        "prompt": "1girl, solo, pink hair",
        "model": "anima_base",
        "count": 1,
        "width": 1024,
        "height": 1024,
        "styleId": "test-ghibli"
    });
    let (status, err) = request(app.clone(), "POST", "/api/v1/image/jobs", body.clone()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{err:?}");
    let message = err["detail"].as_str().unwrap_or_default().to_owned();
    assert!(
        message.contains("anima_base") && message.contains("tag-style"),
        "the rejection must name the model and the reason: {message}"
    );

    // The gate is a MODEL capability, not a fold detail: it fires even when the caller claims the
    // prompt was already composed client-side (the flag that otherwise short-circuits the fold).
    let mut claimed = body;
    claimed["presetPromptResolvedClientSide"] = json!(true);
    let (status, err) = request(app.clone(), "POST", "/api/v1/image/jobs", claimed).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{err:?}");

    // Same model with NO styleId is untouched — the gate rejects the axis, not the model.
    let (status, plain) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project["id"].as_str().expect("project id"),
            "mode": "text_to_image",
            "prompt": "1girl, solo, pink hair",
            "model": "anima_base",
            "count": 1,
            "width": 1024,
            "height": 1024
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{plain:?}");
    assert_eq!(plain["payload"]["prompt"], "1girl, solo, pink hair");
}

#[tokio::test]
async fn styled_image_job_skips_fold_when_prompt_resolved_client_side() {
    // The web app composes the styled prompt CLIENT-side and sends it verbatim plus
    // presetPromptResolvedClientSide (mirroring the preset skip). The server must take the prompt
    // as-is and NOT re-fold — even when a `styleId` rides along (the studio records it for replay).
    // Otherwise a web-submitted "Subject: …\nStyle: …" would be double-wrapped.
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_style_test_manifests(&temp_dir.path().join("config"));

    let app = pinned_jobs_fixture_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Client Styled Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let already_composed = "Subject: a fox\nStyle: gentle hand-painted";
    let (status, verbatim) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "mode": "text_to_image",
            "prompt": already_composed,
            "model": "z_image_turbo",
            "count": 1,
            "width": 1024,
            "height": 1024,
            // styleId-with-flag: the web records the picked id but has already composed the prompt.
            "styleId": "test-ghibli",
            "presetPromptResolvedClientSide": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{verbatim:?}");
    assert_eq!(
        verbatim["payload"]["prompt"], already_composed,
        "a client-composed styled prompt must be taken verbatim, never double-folded"
    );
}

#[tokio::test]
async fn appearance_catalog_and_job_route_share_model_aware_composition() {
    let _hf_cache = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id) = shipped_manifest_app(&temp_dir).await;
    let (status, catalog) = request(app.clone(), "GET", "/api/v1/appearance", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{catalog:?}");
    assert_eq!(catalog["entries"].as_array().unwrap().len(), 81);
    let selection =
        json!({"film":"film-kodak-portra-400","looks":["look-cool-muted","look-matte-faded-film"]});
    let body = json!({"projectId":project_id,"model":"z_image_turbo","mode":"text_to_image","prompt":"Subject: a fox","appearance":selection,"count":1,"width":1024,"height":1024});
    let (status, job) = request(app.clone(), "POST", "/api/v1/image/jobs", body.clone()).await;
    assert_eq!(status, StatusCode::CREATED, "{job:?}");
    assert!(job["payload"]["prompt"].as_str().unwrap().contains("Film:"));
    assert!(job["payload"]["prompt"].as_str().unwrap().contains("Look:"));
    assert_eq!(job["payload"]["advanced"]["appearance"], selection);
    assert_eq!(
        job["payload"]["advanced"]["appearancePrompt"],
        "Subject: a fox"
    );
    let mut incompatible = body;
    incompatible["appearance"] = json!({"looks":["look-light-leaks"]});
    incompatible["presetPromptResolvedClientSide"] = json!(true);
    let (status, _) = request(app, "POST", "/api/v1/image/jobs", incompatible).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn styles_endpoint_serves_the_builtin_catalog() {
    // GET /api/v1/styles gives headless/MCP clients the same catalog the web reads: the grouped
    // Style picker data they need to choose a styleId.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_style_test_manifests(&temp_dir.path().join("config"));
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, catalog) = request(app.clone(), "GET", "/api/v1/styles", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{catalog:?}");
    assert_eq!(catalog["schemaVersion"], 1);
    assert_eq!(catalog["groups"][0]["id"], "test-anime");
    assert_eq!(catalog["groups"][0]["styles"][0]["id"], "test-ghibli");
    assert_eq!(
        catalog["groups"][0]["styles"][0]["prompt"],
        "gentle hand-painted"
    );
}

/// **THE CLASS GUARD, API half (sc-17159, GH #2074).** Every video mode a shipped model advertises
/// in `capabilities` must be a mode `POST /api/v1/video/jobs` will actually ACCEPT.
///
/// `validate_video_job`'s allow-list is a SEPARATE reachability gate from the catalog: a mode
/// missing from it 400s with "Unsupported video mode" no matter how completely the rest of the
/// stack is wired. That is exactly how SCAIL-2's `animate_character` shipped — catalog,
/// `VIDEO_UI_MODES`, `video_mode_is_mlx_eligible`, the candle claim gate, the worker's
/// `generate_scail2` AND the Video Studio tab, all correct, and every submission rejected.
///
/// Read off BOTH real sources so it cannot go stale: the advertisement comes from the shipped
/// `builtin.models.jsonc` bytes and the admission from [`crate::VIDEO_JOB_MODES`], the constant
/// `validate_video_job` itself consults. A guard that re-typed the mode list would assert against
/// its own copy and stay green through exactly the drift it exists to catch.
///
/// The routing half of the same class is
/// `every_declared_video_capability_is_claimable_by_some_lane` (sceneworks-core routing/catalog.rs),
/// which proves some lane will CLAIM each of these once submitted.
#[test]
fn every_declared_video_capability_is_submittable() {
    let raw = sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS
        .iter()
        .find(|(name, _)| *name == "builtin.models.jsonc")
        .map(|(_, contents)| *contents)
        .expect("builtin.models.jsonc present");
    let manifest: Value = serde_json::from_str(&sceneworks_core::jsonc::strip_jsonc_comments(raw))
        .expect("builtin.models.jsonc parses");
    let videos: Vec<&Value> = manifest["models"]
        .as_array()
        .expect("models array")
        .iter()
        .filter(|entry| entry["type"] == "video")
        .collect();
    // Ten since SW-7541 retired Bernini, Krea Realtime 14B and SVD.
    assert!(
        videos.len() >= 10,
        "only {} shipped video models were read — the manifest parse is wrong and this guard is \
         vacuous",
        videos.len()
    );

    let mut checked = 0_usize;
    for entry in &videos {
        let id = entry["id"].as_str().expect("every model row has an id");
        let capabilities = entry["capabilities"]
            .as_array()
            .unwrap_or_else(|| panic!("{id}: every shipped video model declares capabilities"));
        assert!(!capabilities.is_empty(), "{id}: declares no capability");
        for capability in capabilities {
            let mode = capability
                .as_str()
                .unwrap_or_else(|| panic!("{id}: capabilities entries are strings"));
            checked += 1;
            assert!(
                crate::VIDEO_JOB_MODES.contains(&mode),
                "{id} advertises `{mode}` in builtin.models.jsonc — the Video Studio builds a tab \
                 for it — but `validate_video_job`'s allow-list does not admit it, so every \
                 submission 400s with \"Unsupported video mode\" and the mode is unreachable from \
                 the moment it ships (GH #2074). Add it to VIDEO_JOB_MODES with its per-mode \
                 required-asset arm, or stop advertising it."
            );
        }
    }
    assert!(
        checked >= 30,
        "only {checked} (model, capability) pairs were checked — this guard is vacuous"
    );

    // …and the converse, so the allow-list cannot quietly accumulate modes nothing serves: every
    // admitted mode is advertised by at least one shipped video model.
    let advertised: std::collections::BTreeSet<&str> = videos
        .iter()
        .filter_map(|entry| entry["capabilities"].as_array())
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    for mode in crate::VIDEO_JOB_MODES {
        assert!(
            advertised.contains(mode),
            "`{mode}` is admitted by validate_video_job but no shipped video model advertises it \
             — either a model lost the capability or the allow-list has a dead entry"
        );
    }
}

/// Seed the SHIPPED manifests into a temp config dir and return a live app + project id, so a
/// video-jobs test drives the real `minimax_h3` / `minimax_h3_ref` entries rather than a fixture
/// whose numbers the test itself chose (sc-17159 — a seeded probe would prove the ROUTE works, not
/// that the shipped family is reachable).
async fn shipped_manifest_app(temp_dir: &tempfile::TempDir) -> (axum::Router, String) {
    shipped_manifest_app_on_os(temp_dir, "macos").await
}

/// The same app, told it is running on `os` (sc-19570). The ONLY difference from
/// [`shipped_manifest_app`] is `Settings::host_os`, which production always fills with
/// `std::env::consts::OS`.
///
/// It exists because macOS structurally cannot detect the defect sc-19570 fixed by running on
/// itself: the per-mode reachability sweep terminates exactly what no Windows/Linux lane will
/// claim, and on a Mac that branch never executes. Tagging the fixture with the FOREIGN OS is what
/// makes the check run everywhere, on the sc-17227 precedent.
///
/// What varies with `os` is the JOB's outcome, never the response. `POST /api/v1/video/jobs`
/// answers `201` for the same body on every value passed here — that is asserted directly by
/// [`the_video_enqueue_contract_is_identical_on_every_platform`] — and only the created job's
/// `status` differs. A guard that expects a different STATUS CODE per `os` is asserting the shape
/// this story removed.
///
/// The OS is always passed explicitly — never read from `std::env::consts::OS`. The two lanes that
/// run this suite disagree (`parity-rust` is `ubuntu-latest`, the hosted workspace job is macOS),
/// so reading the runner would make every assertion here mean something different depending on
/// which lane executed it. [`shipped_manifest_app`] therefore pins macOS and these guards pin the
/// foreign OS, and both lanes reach the same verdict.
async fn shipped_manifest_app_on_os(
    temp_dir: &tempfile::TempDir,
    os: &str,
) -> (axum::Router, String) {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let mut settings = test_settings(temp_dir);
    settings.host_os = os.to_owned();
    sceneworks_core::builtin_manifests::seed_builtin_manifests(
        &settings.config_dir,
        sceneworks_core::builtin_manifests::SeedMode::Overwrite,
    )
    .expect("builtin manifests seed");
    let (app, state) = create_app_with_state(settings).expect("app creates");
    install_pinned_jobs_fixture_metadata(&state);
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"MiniMax-H3 Reachability").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    (app, project_id)
}

/// sc-26691. The video route validates `advanced.referenceImageResizeMode` and STAMPS a fresh
/// MiniMax-H3 job with its resolved mode (`match` when the caller named none), so the persisted job
/// is self-describing; a duplicate keeps the recorded mode or takes an explicit change; a misspelt
/// mode, or the key on another family, is refused. (A record that predates the key — the legacy
/// `diffusers` replay — is covered by `legacy_h3_records_replay_as_diffusers_and_new_records_keep_their_mode`
/// in sceneworks-core, since this route can no longer write one.)
#[tokio::test]
async fn video_route_stamps_and_replays_the_h3_reference_resize_mode() {
    let _hf_cache = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id) = shipped_manifest_app(&temp_dir).await;
    let submit = |model: &str, advanced: Value| {
        json!({
            "projectId": project_id,
            "model": model,
            "mode": "text_to_video",
            "prompt": "a lighthouse keeper hums while the storm rolls in",
            "advanced": advanced,
        })
    };

    let (status, fresh) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        submit("minimax_h3", json!({})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{fresh}");
    assert_eq!(
        fresh["payload"]["advanced"]["referenceImageResizeMode"], "match",
        "a fresh request records the engine default it resolves to"
    );

    let (status, named) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        submit("minimax_h3", json!({ "referenceImageResizeMode": "max" })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{named}");
    assert_eq!(
        named["payload"]["advanced"]["referenceImageResizeMode"],
        "max"
    );

    let fresh_id = fresh["id"].as_str().expect("job id");
    let (status, duplicate) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{fresh_id}/duplicate"),
        json!({ "payloadChanges": {} }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{duplicate}");
    assert_eq!(
        duplicate["payload"]["advanced"]["referenceImageResizeMode"], "match",
        "a record written since the key existed replays its own mode"
    );
    let (status, changed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{fresh_id}/duplicate"),
        json!({ "payloadChanges": { "advanced": { "referenceImageResizeMode": "diffusers" } } }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{changed}");
    assert_eq!(
        changed["payload"]["advanced"]["referenceImageResizeMode"],
        "diffusers"
    );

    // The non-H3 refusal is covered at the static policy owner; wan_i2v has no
    // eligible route in this API configuration and the route refuses it first.
    for (model, advanced, needle) in [(
        "minimax_h3",
        json!({ "referenceImageResizeMode": "crop" }),
        "advanced.referenceImageResizeMode must be one of",
    )] {
        let (status, error) = request(
            app.clone(),
            "POST",
            "/api/v1/video/jobs",
            submit(model, advanced),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{model}: {error}");
        assert!(
            error["detail"]
                .as_str()
                .is_some_and(|detail| detail.contains(needle)),
            "{model}: {error}"
        );
    }
}

/// sc-17159 (epic 17137) — every mode MiniMax-H3 DECLARES is submittable end to end against the
/// SHIPPED manifest, and the enqueued payload carries what the worker needs.
///
/// "Declaration is not enforcement is not reachability." sc-17158 declared the two entries and
/// their geometry; this asserts a caller can actually get each of the four declared modes past
/// EVERY gate on the enqueue path — the allow-list, the per-mode required-asset arm, the three
/// reference-list blankets, the payload-sanity duration/fps/dimension bounds, and then the
/// per-model `duration_limit_error` / `fps_limit_error` / `reference_limit_error` that only fire
/// once the manifest entry is resolved. A `201` here is the whole point: asserting the mode string
/// appears in a list is what GH #2074 already passed.
#[tokio::test]
async fn minimax_h3_every_declared_mode_is_accepted_end_to_end() {
    let _hf_cache = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id) = shipped_manifest_app(&temp_dir).await;

    // (label, model, the mode-specific half of the payload). One case per declared capability:
    // `minimax_h3` = [text_to_video, image_to_video, first_last_frame], `minimax_h3_ref` =
    // [reference_to_video]. fl2va is "0, 1 or 2 images", which is three payload shapes across two
    // modes, so all three are driven.
    let cases = [
        ("t2va", "minimax_h3", json!({ "mode": "text_to_video" })),
        (
            "fl2va first frame only",
            "minimax_h3",
            json!({ "mode": "image_to_video", "sourceAssetId": "asset-first" }),
        ),
        (
            "fl2va both frames",
            "minimax_h3",
            json!({
                "mode": "first_last_frame",
                "sourceAssetId": "asset-first",
                "lastFrameAssetId": "asset-last"
            }),
        ),
        (
            "Ref2VA images + clips + audio",
            "minimax_h3_ref",
            json!({
                "mode": "reference_to_video",
                "referenceAssetIds": ["img-0", "img-1", "img-2", "img-3", "img-4", "img-5", "img-6", "img-7", "img-8"],
                "sourceClipAssetIds": ["clip-0", "clip-1"],
                "referenceAudioAssetIds": ["aud-0"]
            }),
        ),
        // Audio references as a COMPANION to a visual one — the shape sc-17159 unblocked, minus
        // the audio-ONLY case it also unblocked by mistake. sc-19574 refused that one again (see
        // `minimax_h3_refusals_each_name_their_own_reason`): upstream's `before_encoder.py` raises
        // on `set(kinds) == {"audio"}`, so it is not a shape the checkpoint serves.
        (
            "Ref2VA one image with three audio references",
            "minimax_h3_ref",
            json!({
                "mode": "reference_to_video",
                "referenceAssetIds": ["img-0"],
                "referenceAudioAssetIds": ["aud-0", "aud-1", "aud-2"]
            }),
        ),
        (
            "Ref2VA video clips only",
            "minimax_h3_ref",
            json!({
                "mode": "reference_to_video",
                "sourceClipAssetIds": ["clip-0", "clip-1", "clip-2"]
            }),
        ),
    ];

    for (label, model, extra) in cases {
        let mut body = json!({
            "projectId": project_id,
            "model": model,
            "prompt": "a lighthouse keeper hums while the storm rolls in"
        });
        body.as_object_mut()
            .expect("body object")
            .extend(extra.as_object().expect("case object").clone());
        let (status, job) = request(app.clone(), "POST", "/api/v1/video/jobs", body).await;
        assert_eq!(
            status,
            StatusCode::CREATED,
            "{label}: a mode the manifest declares must be accepted: {job}"
        );
        // All four modes map to the base job type, which is what routes to `run_video_generate_job`
        // — none of them is an extend/bridge/replace shape.
        assert_eq!(job["type"], "video_generate", "{label}");
        // The resolved geometry the worker will read: the model's own declared defaults, not the
        // route's historical blankets (6.0 s / 25 fps / 768x512 — none of which is on this
        // family's lattice, menu or bucket list).
        assert_eq!(
            job["payload"]["duration"], 5.1667,
            "{label}: defaults.duration is the shortest lattice rung"
        );
        assert_eq!(job["payload"]["fps"], 24, "{label}: the one cadence");
        assert_eq!(job["payload"]["width"], 1344, "{label}");
        assert_eq!(job["payload"]["height"], 768, "{label}");
        // The entry actually resolved — the worker reads geometry off this, so a job enqueued
        // without it silently loses the lattice and the area budget.
        assert_eq!(
            job["payload"]["modelManifestEntry"]["id"], model,
            "{label}: the resolved manifest entry must be the one the caller asked for"
        );
    }

    // The conditioning media reaches the worker verbatim rather than merely validating — all
    // three reference lists survive into the enqueued payload. (These pass-through assertions
    // were withheld together with the route and restored by sc-18650, alongside the same four in
    // `ref2va_reference_caps_refuse_fifteen_files_and_admit_twelve`.)
    let (status, ref2va) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id,
            "model": "minimax_h3_ref",
            "mode": "reference_to_video",
            "prompt": "the subject speaks over the rain",
            "referenceAssetIds": ["img-0", "img-1"],
            "sourceClipAssetIds": ["clip-0"],
            "referenceAudioAssetIds": ["aud-0"]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{ref2va}");
    assert_eq!(
        ref2va["payload"]["referenceAssetIds"],
        json!(["img-0", "img-1"]),
        "the reference images must reach the worker verbatim: {ref2va}"
    );
    assert_eq!(
        ref2va["payload"]["sourceClipAssetIds"],
        json!(["clip-0"]),
        "the source clips must reach the worker verbatim: {ref2va}"
    );
    assert_eq!(
        ref2va["payload"]["referenceAudioAssetIds"],
        json!(["aud-0"]),
        "the audio references must reach the worker verbatim: {ref2va}"
    );

    // A named duration ON the lattice is honoured verbatim — the accepting side of the menu, so
    // the refusals below are not just "everything is rejected".
    let (status, on_rung) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id, "model": "minimax_h3", "mode": "text_to_video",
            "prompt": "a fox", "duration": 20.0417
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{on_rung}");
    assert_eq!(on_rung["payload"]["duration"], 20.0417);
}

/// sc-17159 — the refusals sc-17158 established are INTACT after the family is made reachable, and
/// each one names its OWN reason.
///
/// Pinning the exact `detail` matters more than the status here: a bare "it 400'd" assertion goes
/// inert the moment the request would have been rejected for some other reason (sc-19488). Each
/// case below is constructed to be legal in every respect but the one under test, and the message
/// is compared in full.
#[tokio::test]
async fn minimax_h3_refusals_each_name_their_own_reason() {
    let _hf_cache = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id) = shipped_manifest_app(&temp_dir).await;

    let submit = |model: &str, extra: Value| {
        let app = app.clone();
        let project_id = project_id.clone();
        let model = model.to_owned();
        async move {
            let mut body = json!({
                "projectId": project_id, "model": model, "mode": "text_to_video",
                "prompt": "a fox runs"
            });
            body.as_object_mut()
                .expect("body object")
                .extend(extra.as_object().expect("case object").clone());
            request(app, "POST", "/api/v1/video/jobs", body).await
        }
    };

    // 21 s exceeds the extended 481-frame ceiling and must be refused rather than shortened.
    let (status, over) = submit("minimax_h3", json!({ "duration": 21.0 })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        over["detail"],
        "minimax_h3 renders clips up to 20.0417s, but this request asks for 21s. Shorten the clip \
         to 20.0417s or less, or choose a model that renders longer clips."
    );

    // 3.0 s: under `hardMinDuration`. The floor is checked FIRST, so the message offers the
    // lengthen lever and never the shorten one.
    let (status, under) = submit("minimax_h3", json!({ "duration": 3.0 })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        under["detail"],
        "minimax_h3 renders clips of at least 5.1667s, but this request asks for 3s. Lengthen the \
         clip to 5.1667s or more, or choose a model that renders shorter clips."
    );

    // T = 1. There is NO image lane for this family — `min_duration` is a hardcoded 5.0 upstream,
    // so a single-frame request does not render at all. Both spellings are refused, and they are
    // refused by DIFFERENT gates, so both messages are pinned rather than assumed:
    //   * 1/24 s is below the route's payload-sanity blanket and never reaches the model's floor;
    //   * 1.0 s clears the blanket and is refused by the model's own declared floor.
    let (status, single_frame) = submit("minimax_h3", json!({ "duration": 1.0 / 24.0 })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(single_frame["detail"], "duration must be between 1 and 30");
    let (status, one_second) = submit("minimax_h3", json!({ "duration": 1.0 })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        one_second["detail"],
        "minimax_h3 renders clips of at least 5.1667s, but this request asks for 1s. Lengthen the \
         clip to 5.1667s or more, or choose a model that renders shorter clips."
    );

    // fps: the family declares ONE cadence. 30 is off-menu.
    let (status, fps) = submit("minimax_h3", json!({ "fps": 30 })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        fps["detail"]
            .as_str()
            .unwrap_or_default()
            .starts_with("minimax_h3 renders at 24 fps"),
        "the fps refusal must name the model's own menu: {fps}"
    );

    // Canvas. The AREA budget is 1,032,192 px and it is NOT an enqueue refusal — an over-cap
    // canvas is REFIT by `normalized_dimensions` at the worker, so the route accepts it. What the
    // route refuses is the per-edge blanket. Both halves are pinned so "over-cap canvas" is never
    // read as "rejected at enqueue".
    let (status, square) = submit(
        "minimax_h3",
        json!({ "width": 1344, "height": 1344, "duration": 5.1667 }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "1344x1344 is accepted at enqueue and refit at the worker: {square}"
    );
    let entry = square["payload"]["modelManifestEntry"].clone();
    assert_eq!(entry["limits"]["maxPixels"], 1_032_192);
    let refit = sceneworks_core::video_request::VideoRequest::from_payload(
        square["payload"].as_object().expect("payload object"),
    );
    assert!(
        u64::from(refit.width) * u64::from(refit.height) <= 1_032_192,
        "the enqueued payload must refit under the area budget, got {}x{}",
        refit.width,
        refit.height
    );
    assert_ne!(
        (refit.width, refit.height),
        (1344, 1344),
        "the refit must actually fire, else the cap is decoration"
    );
    let (status, too_wide) = submit("minimax_h3", json!({ "width": 2016, "height": 512 })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(too_wide["detail"], "width must be between 256 and 1920");

    // Reference caps. The base partition declares 0/0/0 precisely because its checkpoint has no
    // reference path — a Ref2VA-shaped request must not reach a checkpoint that would ignore it.
    let (status, base_images) = submit(
        "minimax_h3",
        json!({ "mode": "reference_to_video", "referenceAssetIds": ["img-0"] }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        base_images["detail"],
        "minimax_h3 takes no reference images, but this request supplies 1. Remove \
         referenceAssetIds, or choose a model that conditions on reference images."
    );
    let (status, base_audio) =
        submit("minimax_h3", json!({ "referenceAudioAssetIds": ["aud-0"] })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        base_audio["detail"],
        "minimax_h3 takes no audio references, but this request supplies 1. Remove \
         referenceAudioAssetIds, or choose a model that conditions on audio references."
    );

    // The reference partition's own caps: 9 / 3 / 3 per list and 12 combined. 15 files clears
    // every per-list cap and is refused only by the combined budget.
    let ids = |prefix: &str, count: usize| -> Value {
        (0..count)
            .map(|i| Value::String(format!("{prefix}-{i}")))
            .collect::<Vec<_>>()
            .into()
    };
    let (status, combined) = submit(
        "minimax_h3_ref",
        json!({
            "mode": "reference_to_video",
            "referenceAssetIds": ids("img", 9),
            "sourceClipAssetIds": ids("clip", 3),
            "referenceAudioAssetIds": ids("aud", 3)
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        combined["detail"],
        "minimax_h3_ref takes up to 12 reference files in total, but this request supplies 15 \
         (9 reference images + 3 source clips + 3 audio references). Remove 3 of them."
    );
    // A 10th image is over the payload-sanity blanket, which is one layer ABOVE the per-model cap,
    // so it names the field rather than the model — a different gate, a different message.
    let (status, tenth) = submit(
        "minimax_h3_ref",
        json!({ "mode": "reference_to_video", "referenceAssetIds": ids("img", 10) }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        tenth["detail"],
        "referenceAssetIds must contain at most 9 ids"
    );
    // A 4th audio reference is inside the blanket (3 is the blanket AND the model's cap here, so
    // drive the model's cap through the clips list instead: 4 clips against its declared 3, well
    // inside the blanket 8).
    let (status, clips) = submit(
        "minimax_h3_ref",
        json!({ "mode": "reference_to_video", "sourceClipAssetIds": ids("clip", 4) }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        clips["detail"],
        "minimax_h3_ref takes up to 3 source clips, but this request supplies 4. Reduce \
         sourceClipAssetIds to 3 or fewer, or choose a model that takes more."
    );

    // fl2va's required media is still required: `first_last_frame` means BOTH frames.
    let (status, one_frame) = submit(
        "minimax_h3",
        json!({ "mode": "first_last_frame", "sourceAssetId": "asset-first" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        one_frame["detail"],
        "First/Last Frame requires first and last image assets."
    );
    // SW-6060: on the MiniMax-H3 reference entry a request with NO reference is a plain text
    // render on the reference checkpoint (what a zero-strength comparison needs), so it enqueues;
    // every other model still needs a visual reference for reference_to_video (below).
    let (status, no_refs) = submit("minimax_h3_ref", json!({ "mode": "reference_to_video" })).await;
    assert_eq!(status, StatusCode::CREATED, "{no_refs}");
    // THE sc-19574 SHAPE: audio references and nothing else. sc-17159's widening went one list too
    // far — upstream's `before_encoder.py` raises on `set(kinds) == {"audio"}` because an audio
    // reference never reaches the visual conditioner — so the API accepted a request the worker
    // then refused. It is refused HERE now, which is the first point the user could learn it.
    let (status, audio_only) = submit(
        "minimax_h3_ref",
        json!({ "mode": "reference_to_video", "referenceAudioAssetIds": ["aud-0", "aud-1"] }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "an audio-only reference set must not be admitted: {audio_only}"
    );
    assert_eq!(
        audio_only["detail"],
        "Reference to Video requires at least one reference image or video clip. Audio references \
         condition the soundtrack and cannot be the only reference."
    );
    // …and the SAME audio references alongside one image are accepted, so the refusal above is
    // about the missing visual reference and not about the audio list existing at all.
    let (status, audio_with_image) = submit(
        "minimax_h3_ref",
        json!({
            "mode": "reference_to_video",
            "referenceAssetIds": ["img-0"],
            "referenceAudioAssetIds": ["aud-0", "aud-1"]
        }),
    )
    .await;
    // ACCEPTED — the contrast the pairing draws: the audio-only case above is refused by the
    // ref2va payload rule, while the SAME audio list alongside one image is the shape Ref2VA
    // serves and enqueues (the route is live since sc-18650). If the payload rule ever wrongly
    // rejected audio-alongside-an-image, this arm would surface that refusal and go red.
    assert_eq!(
        status,
        StatusCode::CREATED,
        "audio alongside a visual reference is the shape Ref2VA serves — it must enqueue, never \
         be caught by the reference rule above: {audio_with_image}"
    );
    // The no-reference allowance is MiniMax-H3 Reference's alone: the shape rule refuses a bare
    // reference_to_video on any other model before routing is consulted.
    let (status, other_bare) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project_id, "model": "wan_2_2", "mode": "reference_to_video",
            "prompt": "a fox"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{other_bare}");
    assert_eq!(
        other_bare["detail"],
        "Reference to Video requires at least one reference image or video clip. Audio references \
         condition the soundtrack and cannot be the only reference."
    );
}

/// **THE ENFORCEMENT GUARD (sc-19504).** A video mode NO lane will claim is refused at submission,
/// with a real request, rather than enqueued to wait forever.
///
/// This is the half `every_declared_video_capability_is_claimable_by_some_lane` and
/// `every_declared_video_capability_is_submittable` structurally cannot cover. Both read the
/// manifest, so both only see what a model ADVERTISES — and `VIDEO_JOB_MODES` is global: any
/// caller may name any admitted mode against any model, and the studio is not the only caller
/// (`sceneworks-mcp`'s `submit_video_job` picks `first_last_frame` on its own the moment a
/// `lastFrameAssetId` is present, then POSTs here). Withdrawing `first_last_frame` from
/// `wan_2_2_i2v_14b` removes the TAB; only the enqueue gate removes the HANG.
///
/// Driven against the SHIPPED manifest through the REAL route, because "the mode is in a list" is
/// what GH #2074 already passed. A `queued` job here is the defect: no worker claims it, no sweep
/// fails it (both enforce sweeps default to warn), and the user sees "Waiting for an available
/// worker." forever next to an idle worker (sc-15328).
#[tokio::test]
async fn a_video_mode_no_lane_serves_is_refused_at_submission() {
    let _hf_cache = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id) = shipped_manifest_app(&temp_dir).await;

    let submit = |body: Value| {
        let app = app.clone();
        let project_id = project_id.clone();
        async move {
            let mut full = json!({ "projectId": project_id, "prompt": "a fox runs" });
            full.as_object_mut()
                .expect("body object")
                .extend(body.as_object().expect("case object").clone());
            request(app, "POST", "/api/v1/video/jobs", full).await
        }
    };

    // THE REPORTED DEFECT. Legal in every other respect — the mode is in `VIDEO_JOB_MODES`, both
    // required frames are present, the model exists, the geometry is default — and claimable by
    // nobody: the MLX I2V-A14B descriptor declares `conditioning: [Reference]` with no `Keyframe`,
    // and the candle i2v gate requires `mode == "image_to_video"`.
    let (status, flf) = submit(json!({
        "model": "wan_2_2_i2v_14b",
        "mode": "first_last_frame",
        "sourceAssetId": "img-first",
        "lastFrameAssetId": "img-last"
    }))
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "a first_last_frame request on the 14B I2V must be REFUSED, not enqueued to wait for a \
         worker that will never claim it: {flf}"
    );
    assert_eq!(
        flf["detail"],
        "wan_2_2_i2v_14b cannot render the \"first_last_frame\" mode — no backend implements it, \
         so this job would wait for a worker that will never claim it. Choose a mode this model \
         lists in its capabilities, or a model that supports this one."
    );

    // …and the same shape on the 5B, which DOES have the mask-blend keyframe path, is accepted.
    // Without this the assertion above would be satisfied by a gate that refused every FLF request.
    let (status, five_b) = submit(json!({
        "model": "wan_2_2",
        "mode": "first_last_frame",
        "sourceAssetId": "img-first",
        "lastFrameAssetId": "img-last"
    }))
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "wan_2_2 (TI2V-5B) serves first_last_frame on MLX and must still be accepted: {five_b}"
    );

    // The gate is NOT a platform gate. `extend_clip` on this same model is served only by the
    // candle Wan-VACE lane — no MLX path at all — and must still enqueue, on a Mac included: the
    // two shipped topologies share one queue and a job waits for ITS lane's worker.
    let (status, extend) = submit(json!({
        "model": "wan_2_2_i2v_14b",
        "mode": "extend_clip",
        "sourceClipAssetId": "clip-1"
    }))
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "extend_clip is candle-VACE-served on this model and must still enqueue: {extend}"
    );
    assert_eq!(extend["type"], "video_extend");

    // The gate is NOT a capability gate either, and this case is why it must not become one:
    // `wan_2_2_t2v_14b` does not ADVERTISE `extend_clip`, but the candle VACE lane genuinely
    // renders it. A capabilities-shaped gate would 400 a working shape — a real regression for
    // every non-studio caller — while fixing nothing this gate does not already fix.
    let (status, undeclared) = submit(json!({
        "model": "wan_2_2_t2v_14b",
        "mode": "extend_clip",
        "sourceClipAssetId": "clip-1"
    }))
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "an undeclared but genuinely-served mode must not be refused: {undeclared}"
    );

    // The mode's own required-asset arm still runs FIRST, so a malformed request keeps its own
    // precise message instead of being flattened into "no backend implements it".
    let (status, missing) = submit(json!({
        "model": "wan_2_2_i2v_14b",
        "mode": "first_last_frame",
        "sourceAssetId": "img-first"
    }))
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        missing["detail"],
        "First/Last Frame requires first and last image assets."
    );

    // Every mode `wan_2_2_i2v_14b` still advertises survives the gate, so the withdrawal narrowed
    // exactly one capability and not the model.
    let (status, i2v) = submit(json!({
        "model": "wan_2_2_i2v_14b",
        "mode": "image_to_video",
        "sourceAssetId": "img-first"
    }))
    .await;
    assert_eq!(status, StatusCode::CREATED, "{i2v}");
    let (status, bridge) = submit(json!({
        "model": "wan_2_2_i2v_14b",
        "mode": "video_bridge",
        "sourceClipAssetId": "clip-1",
        "bridgeRightClipAssetId": "clip-2"
    }))
    .await;
    assert_eq!(status, StatusCode::CREATED, "{bridge}");
}

/// The MLX-only, candle-unclaimable pairs (sc-19570), each with the media its mode requires so the
/// row is legal in every OTHER respect — a failure from a missing asset would leave a guard below
/// passing for a reason that has nothing to do with platform.
///
/// It listed ALL TWENTY when sc-19570 measured it. Syncing `main` into this epic branch gave
/// thirteen of them a candle lane, sc-20755 gave the three MiniMax-H3 base modes a Candle lane, and
/// SW-7541 retired Krea Realtime 14B, whose three modes were the last pairs a client could still
/// SUBMIT off-Mac. What remains MLX-only is `ltx_2_3_eros`, whose Candle route SC-18902 withdrew —
/// and the route refuses it off-Mac at submission (`video_model_withdrawn_on_platform`). Its jobs
/// still reach an off-Mac queue the other way: queued on a Mac whose database then moves to a
/// Windows or Linux host. The guards below build exactly that — submitted through the real route on
/// a macOS app, then claimed by an off-Mac app over the same data directory — which is the shape
/// the claim sweep exists to terminate.
fn mlx_only_stranded_pairs() -> Vec<(&'static str, Value)> {
    vec![
        ("ltx_2_3_eros", json!({ "mode": "text_to_video" })),
        (
            "ltx_2_3_eros",
            json!({ "mode": "image_to_video", "sourceAssetId": "img-1" }),
        ),
        (
            "ltx_2_3_eros",
            json!({ "mode": "first_last_frame", "sourceAssetId": "img-1", "lastFrameAssetId": "img-2" }),
        ),
    ]
}

/// Submit each stranded pair through the real route on a macOS app (where it is servable), so each
/// row carries everything a queued job normally does, then drop that app. Returns
/// `(job id, model, mode)` for every row.
async fn queue_stranded_jobs_on_a_mac(
    temp_dir: &tempfile::TempDir,
) -> Vec<(String, String, String)> {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let mut settings = test_settings(temp_dir);
    settings.host_os = "macos".to_owned();
    sceneworks_core::builtin_manifests::seed_builtin_manifests(
        &settings.config_dir,
        sceneworks_core::builtin_manifests::SeedMode::Overwrite,
    )
    .expect("builtin manifests seed");
    let (mac_app, state) = create_app_with_state(settings).expect("app creates");
    install_pinned_jobs_fixture_metadata(&state);
    // The submitting host IS a Mac: the off-Mac withdrawal reads the platform the route runs on.
    *state.test_hooks.video_platform_override.lock() = Some("macos");
    let (_, project) = crate::tests::support::create_project(mac_app.clone(), &"Mac queue").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let mut queued = Vec::new();
    for (model, case) in mlx_only_stranded_pairs() {
        let mode = case["mode"].as_str().expect("case names a mode").to_owned();
        let body_json = video_job_body(&project_id, model, &case);
        let (status, body) =
            request(mac_app.clone(), "POST", "/api/v1/video/jobs", body_json).await;
        assert_eq!(
            status,
            StatusCode::CREATED,
            "{model} + {mode} on macos: {body}"
        );
        assert_eq!(
            body["status"], "queued",
            "{model} + {mode} on macos: {body}"
        );
        queued.push((
            body["id"].as_str().expect("job id").to_owned(),
            model.to_owned(),
            mode,
        ));
    }
    queued
}

/// The pairs the candle lane genuinely serves off-Mac — the other half of every guard below. A
/// mechanism that simply failed everything off-Mac would satisfy the stranded assertions and go red
/// here.
fn candle_served_pairs() -> Vec<(&'static str, Value)> {
    vec![
        ("wan_2_2", json!({ "mode": "text_to_video" })),
        (
            "wan_2_2",
            json!({ "mode": "extend_clip", "sourceClipAssetId": "clip-1" }),
        ),
        (
            "wan_2_2",
            json!({ "mode": "replace_person", "sourceClipAssetId": "clip-1", "personTrackId": "track-1", "characterId": "char-1" }),
        ),
        ("ltx_2_3", json!({ "mode": "text_to_video" })),
        // Two of the thirteen pairs that moved out of `mlx_only_stranded_pairs` when `main` was
        // synced in: `candle_video_engine_id` resolves the LTX pair to `ltx_2_3_distilled`, which
        // serves both of these adapter-free. Asserted on this side rather than merely deleted from
        // the other, so the sync's claim — "these gained a lane" — is proved rather than assumed.
        // The advanced three (extend / bridge / replacement) are deliberately NOT here: they are
        // candle-served only with an IC-LoRA, so an adapter-free body would be refused at enqueue
        // and would prove the opposite of what this table is for.
        (
            "ltx_2_3",
            json!({ "mode": "image_to_video", "sourceAssetId": "img-1" }),
        ),
        (
            "ltx_2_3",
            json!({ "mode": "first_last_frame", "sourceAssetId": "img-1", "lastFrameAssetId": "img-2" }),
        ),
        (
            "wan_2_2_i2v_14b",
            json!({ "mode": "image_to_video", "sourceAssetId": "img-1" }),
        ),
        // MiniMax-H3 base moved here in sc-20755; SC-20756 adds the Ref2VA twin.
        ("minimax_h3", json!({ "mode": "text_to_video" })),
        (
            "minimax_h3",
            json!({ "mode": "image_to_video", "sourceAssetId": "img-1" }),
        ),
        (
            "minimax_h3",
            json!({ "mode": "first_last_frame", "sourceAssetId": "img-1", "lastFrameAssetId": "img-2" }),
        ),
        (
            "minimax_h3_ref",
            json!({ "mode": "reference_to_video", "referenceAssetIds": ["img-1"] }),
        ),
    ]
}

/// Build the full `POST /api/v1/video/jobs` body for one `(model, case)` row.
fn video_job_body(project_id: &str, model: &str, case: &Value) -> Value {
    let mut full = json!({ "projectId": project_id, "prompt": "a fox runs", "model": model });
    full.as_object_mut()
        .expect("body object")
        .extend(case.as_object().expect("case object").clone());
    full
}

/// **THE HTTP CONTRACT GUARD (sc-19570).** `POST /api/v1/video/jobs` answers `201 Created` for
/// byte-identical bodies on macOS, Windows and Linux alike. (Since SW-7541 no MLX-only pair is
/// submittable off-Mac — see [`mlx_only_stranded_pairs`] — so the rows are the served ones.)
///
/// This is the property Michael ruled on: *"http contracts are not platform dependant and never
/// should be."* sc-19570's first shipped fix refused the MLX-only pairs with a `400` off-Mac, so
/// the published surface disagreed with itself across hosts and
/// `test_person_tracking_and_replace_person_contracts` (the cross-runtime parity suite, which runs
/// on Linux) caught it as a 400 where it expected 201.
///
/// The assertion is deliberately status-code-shaped and platform-blind: every row, every OS, one
/// expected value. A future edit that reintroduces ANY platform-conditional refusal on this route
/// — for any subset, with any message — turns this red. The companion guard
/// [`an_mlx_only_video_job_reaches_a_terminal_failed_state_off_mac`] owns the other half, that a
/// queued MLX-only job off-Mac does not hang.
#[tokio::test]
async fn the_video_enqueue_contract_is_identical_on_every_platform() {
    let _hf_cache = isolate_hf_cache();
    let served = candle_served_pairs();
    for os in ["macos", "windows", "linux"] {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let (app, project_id) = shipped_manifest_app_on_os(&temp_dir, os).await;
        for (model, case) in &served {
            let mode = case["mode"].as_str().expect("case names a mode");
            let body_json = video_job_body(&project_id, model, case);
            let (status, body) =
                request(app.clone(), "POST", "/api/v1/video/jobs", body_json).await;
            assert_eq!(
                status,
                StatusCode::CREATED,
                "{model} + {mode} on {os}: the enqueue contract must not vary by platform — the \
                 same body answers 201 everywhere, and what this host can RENDER is reported on \
                 the job, not in the status code: {body}"
            );
            // The response SHAPE is part of the contract too: a job snapshot with an id, on every
            // platform. A host that answered 201 with a different envelope would be just as
            // platform-dependent as one that answered 400.
            assert!(
                body["id"].as_str().is_some_and(|id| !id.is_empty()),
                "{model} + {mode} on {os}: 201 must carry a job snapshot: {body}"
            );
        }
    }
}

/// The cross-runtime PARITY fixture, pinned here so its platform-independence is proved by a test
/// that runs on every lane (sc-19570).
///
/// `tests/test_rust_api_contract_snapshots.py::test_person_tracking_and_replace_person_contracts`
/// submits this exact body and snapshots the whole response, including the job's `status`, `stage`
/// and `error`. That suite runs on `ubuntu-latest` only, so a fixture whose job outcome depends on
/// the host records a Linux-shaped snapshot no other lane can reproduce — and it did: the fixture
/// used to omit `model`, inheriting the catalog default `ltx_2_3`, whose `replace_person` is
/// MLX-only and now terminates at once off-Mac.
///
/// `wan_2_2` serves `replace_person` on both lanes, so this asserts `201` AND `queued` on all
/// three platforms. If someone repoints that fixture at an MLX-only model, this goes red on a Mac
/// developer's machine instead of only on the Linux CI lane hours later.
#[tokio::test]
async fn the_parity_replace_person_fixture_is_platform_independent() {
    let _hf_cache = isolate_hf_cache();
    for os in ["macos", "windows", "linux"] {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let (app, project_id) = shipped_manifest_app_on_os(&temp_dir, os).await;
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/video/jobs",
            json!({
                "projectId": project_id,
                "projectName": "Parity Project",
                "model": "wan_2_2",
                "mode": "replace_person",
                "prompt": "hero walks through rain",
                "sourceClipAssetId": "asset-video",
                "personTrackId": "track_fixture",
                "characterId": "character_fixture",
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "on {os}: {body}");
        assert_eq!(
            body["status"], "queued",
            "the parity fixture must enqueue identically on every platform, or its snapshot is \
             only reproducible on the lane that recorded it — on {os}: {body}"
        );
        assert!(
            body["error"].is_null(),
            "on {os} the parity fixture must carry no error: {body}"
        );
    }
}

/// **THE TERMINAL-STATE GUARD (sc-19570) — the property this story actually owns.** An MLX-only
/// job queued off-Mac must reach a terminal `failed` state with a legible reason, NOT sit `queued`
/// forever.
///
/// That hang is the real defect: such a job is claimed by nothing — no `mlx` worker can register
/// on Windows or Linux — leaving it at `queued` / "Waiting for an available worker." with no error
/// and no terminal state. None of the four pre-existing sweeps rescues it:
/// `fail_stranded_candle_jobs` bails the instant any live candle worker exists (the job is
/// unclaimable, not unserved), its `mlx` twin is inert off-Mac, and both `fail_unsupported_*`
/// sweeps default to warn. So the store sweep runs on every `POST /api/v1/jobs/claim` (and on
/// every video submission).
///
/// Driven by rows queued on a Mac and claimed on BOTH off-Mac platforms (see
/// [`mlx_only_stranded_pairs`]), with
/// a LIVE, capable candle worker polling — the exact condition under which
/// `fail_stranded_candle_jobs` declines to act. Further arms keep it honest:
///   * the failure names WHICH reason (`platform_unreachable:`), because a `status == "failed"`
///     assertion alone would be satisfied by any unrelated failure path;
///   * the claim does not also HAND the unreachable job to the worker;
///   * the same rows stay `queued` on macOS, and the candle-served pairs stay `queued` off-Mac,
///     so a sweep that failed everything cannot pass.
#[tokio::test]
async fn an_mlx_only_video_job_reaches_a_terminal_failed_state_off_mac() {
    let _hf_cache = isolate_hf_cache();
    for os in ["windows", "linux", "macos"] {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let seeded = queue_stranded_jobs_on_a_mac(&temp_dir).await;
        assert_eq!(seeded.len(), 3, "the stranded set is exact");
        // The same data directory, now served on `os`.
        let (app, project_id) = shipped_manifest_app_on_os(&temp_dir, os).await;

        let (status, registered) = request(
            app.clone(),
            "POST",
            "/api/v1/workers/register",
            json!({
                "workerId": "worker-sweep-probe",
                "gpuId": "0",
                "gpuName": "Test GPU",
                "capabilities": ["gpu", "candle", "video_generate"],
                "loadedModels": []
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{registered}");
        let (status, claimed) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs/claim",
            json!({ "workerId": "worker-sweep-probe" }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{claimed}");
        assert!(
            claimed["job"].is_null(),
            "a candle worker must never be handed an MLX-only job on {os}: {claimed}"
        );

        for (job_id, model, mode) in &seeded {
            let (status, job) = request(
                app.clone(),
                "GET",
                &format!("/api/v1/jobs/{job_id}"),
                Value::Null,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{job}");
            if os == "macos" {
                // On a Mac every stranded pair stays QUEUED, because the MLX engine renders it
                // there. Without this arm a sweep that failed these everywhere would pass.
                assert_eq!(
                    job["status"], "queued",
                    "{model} + {mode} renders on macOS and must stay claimable there: {job}"
                );
                assert!(
                    job["error"].as_str().unwrap_or_default().is_empty(),
                    "{model} + {mode} on macOS must carry no error: {job}"
                );
                continue;
            }
            assert_eq!(
                job["status"], "failed",
                "{model} + {mode} on {os} has no lane here — the job must TERMINATE, not sit \
                 queued waiting for a worker that can never exist: {job}"
            );
            let error = job["error"].as_str().unwrap_or_default();
            assert!(
                error.starts_with("platform_unreachable: "),
                "{model} + {mode} on {os} must fail for the PLATFORM reason: {job}"
            );
            assert!(
                error.contains(model.as_str())
                    && error.contains(mode.as_str())
                    && error.contains(os),
                "{model} + {mode} on {os}: the reason must name the model, the mode and the host \
                 so the job card explains itself: {error}"
            );
        }

        if os == "macos" {
            continue;
        }
        // The sweep is not "fail everything off-Mac": a candle-served pair stays queued on the same
        // host, in the same run, waiting for the worker that will claim it.
        for (model, case) in &candle_served_pairs() {
            let mode = case["mode"].as_str().expect("case names a mode");
            let body_json = video_job_body(&project_id, model, case);
            let (status, body) =
                request(app.clone(), "POST", "/api/v1/video/jobs", body_json).await;
            assert_eq!(
                status,
                StatusCode::CREATED,
                "{model} + {mode} on {os}: {body}"
            );
            assert_eq!(
                body["status"], "queued",
                "{model} + {mode} is candle-served on {os} and must stay claimable: {body}"
            );
        }
    }
}

/// **sc-19504 IS INTACT AND DISTINGUISHABLE (sc-19570).** The no-lane-ANYWHERE gate is a correct
/// `400` and stays one: a mode no backend implements is a malformed request on every host, so
/// refusing it is platform-independent. Only the platform-conditional refusal moved.
///
/// The two must never be collapsed again, so this asserts them side by side on the SAME host:
/// `wan_2_2_i2v_14b` + `first_last_frame` (no lane anywhere) is a 400 on macOS, Windows AND Linux
/// with the same wording, while a served pair (`wan_2_2_i2v_14b` + `image_to_video`) is a 201 on
/// all three. (The MLX-only platform case — no lane HERE — is no longer submittable after SW-7541;
/// its terminal verdict is pinned on seeded rows by
/// [`an_mlx_only_video_job_reaches_a_terminal_failed_state_off_mac`].)
/// A future edit that turns either into the other turns this red.
#[tokio::test]
async fn the_no_lane_anywhere_gate_still_400s_and_is_distinct_from_the_platform_case() {
    let _hf_cache = isolate_hf_cache();
    for os in ["macos", "windows", "linux"] {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let (app, project_id) = shipped_manifest_app_on_os(&temp_dir, os).await;

        // NO LANE ANYWHERE → 400, identically on every platform.
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/video/jobs",
            json!({
                "projectId": project_id,
                "prompt": "a fox runs",
                "model": "wan_2_2_i2v_14b",
                "mode": "first_last_frame",
                "sourceAssetId": "img-1",
                "lastFrameAssetId": "img-2",
            }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "the sc-19504 gate is platform-INdependent and must still refuse on {os}: {body}"
        );
        assert_eq!(
            body["detail"],
            "wan_2_2_i2v_14b cannot render the \"first_last_frame\" mode — no backend implements \
             it, so this job would wait for a worker that will never claim it. Choose a mode this \
             model lists in its capabilities, or a model that supports this one.",
            "the no-lane-anywhere refusal must keep its own wording on {os}, never the platform one"
        );
        assert!(
            !body["detail"]
                .as_str()
                .unwrap_or_default()
                .contains("platform"),
            "the two refusals must stay distinguishable to a reader on {os}: {body}"
        );

        // A pair some lane serves → 201 on every platform, queued, so the 400 above is the
        // no-lane-anywhere refusal and not a blanket one.
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/video/jobs",
            json!({
                "projectId": project_id,
                "prompt": "a fox runs",
                "model": "wan_2_2_i2v_14b",
                "mode": "image_to_video",
                "sourceAssetId": "img-1",
            }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::CREATED,
            "a pair some lane serves must never be refused by STATUS CODE on {os}: {body}"
        );
        assert_eq!(body["status"], "queued", "on {os}: {body}");
    }
}

/// The `candleSupport` block itself (sc-19570), read off the real `GET /api/v1/models` response —
/// the off-Mac twin of `macSupport`, and what `candleVideoModeBlock` in the web client reads.
///
/// Emitted on EVERY platform (the client decides whether to act on it from `candleGatingActive`),
/// so this asserts it from a macOS test run too. A block that only appeared off-Mac could never be
/// asserted by the macOS rust lane — which is how the off-Mac half of this defect stayed invisible.
#[tokio::test]
async fn the_models_endpoint_carries_a_candle_support_block_for_every_video_model() {
    let _hf_cache = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, _project_id) = shipped_manifest_app(&temp_dir).await;
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{models}");
    let models = models["models"]
        .as_array()
        .or_else(|| models.as_array())
        .expect("models list");
    let mut video_models = std::collections::BTreeSet::<String>::new();
    for model in models {
        if model["type"].as_str() != Some("video") {
            continue;
        }
        let id = model["id"].as_str().expect("model id");
        video_models.insert(id.to_owned());
        let candle = &model["candleSupport"];
        assert!(
            candle.is_object(),
            "{id}: every video model must carry a candleSupport block"
        );
        // The block must AGREE with the routing predicate, per mode. Restating the verdict here
        // would assert nothing; deriving it from `model_candle_support` is what makes a routing
        // change move this guard with it.
        let expected = serde_json::to_value(sceneworks_core::jobs_store::model_candle_support(
            id, "video",
        ))
        .expect("candle support serializes");
        assert_eq!(
            *candle, expected,
            "{id}: the serialized candleSupport drifted from the predicate"
        );
    }
    // The population is DERIVED from the shipped manifest, never pinned to a number.
    //
    // `GET /api/v1/models` filters the catalog with `retain_models_for_os(std::env::consts::OS)` —
    // the RUNNER's real OS, not the fixture's `host_os` — so the two lanes that run this suite
    // legitimately see different video sets: `ltx_2_3_eros` is a product withdrawal off-Mac
    // (sc-18902), so the macOS workspace job sees it and `parity-rust` on Linux does not. A literal
    // floor was therefore green on one lane and red on the other for no defect at all, and it also
    // went stale every time the catalog grew (MiniMax-H3's two entries, here).
    //
    // Re-deriving through the same withdrawal predicate the endpoint uses keeps the guard exact on
    // both lanes and moves it with the catalog instead of breaking on it.
    let raw = sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS
        .iter()
        .find(|(name, _)| *name == "builtin.models.jsonc")
        .map(|(_, contents)| *contents)
        .expect("builtin.models.jsonc present");
    let manifest: Value = serde_json::from_str(&sceneworks_core::jsonc::strip_jsonc_comments(raw))
        .expect("builtin.models.jsonc parses");
    let expected_video_models = manifest["models"]
        .as_array()
        .expect("models array")
        .iter()
        .filter(|entry| entry["type"].as_str() == Some("video"))
        .filter_map(|entry| {
            let id = entry["id"].as_str().expect("model id");
            (!crate::models::video_model_withdrawn_on_platform(id, entry, std::env::consts::OS))
                .then(|| id.to_owned())
        })
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        video_models, expected_video_models,
        "the catalog's video rows must be exactly the shipped video entries this platform still \
         serves — a mismatch means the catalog read is wrong and every assertion above it is \
         vacuous"
    );
    assert!(
        video_models.len() >= 8,
        "only {} video models were checked — the shipped catalog cannot have shrunk this far, so \
         the manifest read itself is wrong",
        video_models.len()
    );

    // ...and the split itself, BY NAME, because a derived set is only as discriminating as the
    // predicate it derives from: silently swapping which entries the withdrawal covers would keep
    // the equality above green. Exactly one shipped video product is platform-split — the sc-18902
    // `ltx_2_3_eros` withdrawal — and MiniMax-H3's two partitions are NOT part of it. Both are
    // listed on every platform (their off-Mac gap is a LANE gap, reported in `candleSupport`
    // above, which is a different thing from a catalog withdrawal); asserting that here is what
    // keeps "epic 17137's entries went missing off-Mac" from ever being mistaken for this split.
    assert_eq!(
        video_models.contains("ltx_2_3_eros"),
        std::env::consts::OS == "macos",
        "`ltx_2_3_eros` is the one off-Mac product withdrawal: listed on macOS, absent elsewhere"
    );
    for id in ["minimax_h3", "minimax_h3_ref"] {
        assert!(
            video_models.contains(id),
            "{id} must be listed on EVERY platform — it carries no `macOnly` and is not a product \
             withdrawal, so a missing row here is a catalog defect, not a platform split"
        );
    }

    // The two gating switches the client reads, and the reason `candleGatingActive` is
    // platform-intrinsic rather than the `candle_required` rollout flag: the pairs it hides are
    // unreachable off-Mac whether or not a deployment opted into terminal gap reporting.
    let caps = |os: &str| sceneworks_core::jobs_store::mac_capabilities(os, false);
    assert!(!caps("macos").candle_gating_active, "inert on a Mac");
    assert!(!caps("darwin").candle_gating_active, "inert on the alias");
    assert!(caps("windows").candle_gating_active, "engaged on Windows");
    assert!(caps("linux").candle_gating_active, "engaged on Linux");
}

/// The withdrawal itself (sc-19504), read off the SHIPPED manifest bytes rather than restated: the
/// `wan_2_2_i2v_14b` entry must not advertise `first_last_frame` in `capabilities` OR in
/// `ui.recommendedFor` — the Video Studio builds its mode tabs from the first and highlights from
/// the second, and off-Mac (where the Mac gate is inactive) `capabilities` is the ONLY thing
/// standing between a user and the tab that hangs.
///
/// Its siblings assert the CLASS; this asserts the specific advertisement stays withdrawn, so
/// re-adding the string is red here as well as in the class guard.
#[test]
fn the_14b_i2v_no_longer_advertises_first_last_frame() {
    let raw = sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS
        .iter()
        .find(|(name, _)| *name == "builtin.models.jsonc")
        .map(|(_, contents)| *contents)
        .expect("builtin.models.jsonc present");
    let manifest: Value = serde_json::from_str(&sceneworks_core::jsonc::strip_jsonc_comments(raw))
        .expect("builtin.models.jsonc parses");
    let entry = manifest["models"]
        .as_array()
        .expect("models array")
        .iter()
        .find(|entry| entry["id"] == "wan_2_2_i2v_14b")
        .expect("wan_2_2_i2v_14b is a shipped model");

    assert_eq!(
        entry["capabilities"],
        json!(["image_to_video", "extend_clip", "video_bridge"]),
        "the three modes a lane genuinely serves — `extend_clip` / `video_bridge` via the candle \
         Wan-VACE engine, `image_to_video` on both lanes. `first_last_frame` is not one of them."
    );
    assert_eq!(
        entry["ui"]["recommendedFor"],
        json!(["image_to_video", "extend_clip", "video_bridge"]),
        "`recommendedFor` must track `capabilities`: it is the second array the studio reads, so a \
         mode left here re-surfaces the withdrawn advertisement"
    );
}

/// sc-17159 — the resolved-default write-back preserves the manifest's own decimal.
///
/// `contract_number`'s fractional branch had never carried a shipped value: every video model
/// before MiniMax-H3 declares a whole-number `defaults.duration`, so the branch existed only for
/// the integral case's sake. The first fractional default exposed it — `Value::from(5.1667_f32)`
/// widens to `f64` and enqueues `5.1666998863220215`, which is not equal to ANY of the declared
/// entries in that model's `limits.durations`. The duration dropdown preselects by comparing
/// against that menu and a recipe replay is compared against the enqueued row, so the value has to
/// be the declared one, not merely a number that rounds to it.
#[test]
fn a_fractional_resolved_duration_keeps_the_manifests_own_decimal() {
    // The value under test, and the assertion that makes it load-bearing: it must equal the
    // manifest's own number, which the f64-widened form does not.
    assert_eq!(crate::generation::contract_number(5.1667), json!(5.1667));
    assert_ne!(json!(5.1666998863220215), json!(5.1667));
    // Every other lattice rung the menu offers.
    for rung in [
        5.875_f32, 6.5833, 7.2917, 8.7083, 9.4167, 10.125, 10.8333, 11.5417, 12.25, 12.9583,
        13.6667, 14.375, 15.0833, 15.7917, 16.5, 17.2083, 17.9167, 18.625, 19.3333, 20.0417,
    ] {
        let enqueued = crate::generation::contract_number(rung);
        assert_eq!(
            enqueued.as_f64().map(|v| v as f32),
            Some(rung),
            "{rung}: the enqueued row must read back as the same f32"
        );
        assert!(
            enqueued.to_string().len() <= rung.to_string().len(),
            "{rung}: enqueued as {enqueued}, which is longer than the declared decimal"
        );
    }
    // The integral branch is untouched: a whole-number default stays an INT on the wire, because
    // `duration` is a `ContractNumber` that carries int-vs-float across it (the sc-12400 contract).
    assert_eq!(crate::generation::contract_number(5.0), json!(5));
    assert_eq!(crate::generation::contract_number(6.0), json!(6));
    assert!(crate::generation::contract_number(4.0).is_i64());
}

/// **sc-19563 — the declared-partition refusal is reachable from a REAL request.**
///
/// The unit tests in `loras.rs` call `validate_lora_specs_for_model` directly. That proves the
/// function refuses; it does not prove a user can ever reach it. This one goes through the actual
/// route — `POST /api/v1/video/jobs` — with the manifests on disk, the adapter file on disk and the
/// app assembled by `create_app`, and asserts the exact body a client receives.
///
/// The epic's own rule is why this arm exists at all: **declaration ≠ enforcement ≠ reachability.**
/// `loraCompatibility` declared the relationship, the validator enforces it, and only a submission
/// shows the enforcement is on the path a request takes.
///
/// Both directions, plus both positive controls. The controls are load-bearing twice over: they
/// prove the gate is not refusing every H3 LoRA, and they prove the fixture is well-formed enough to
/// reach the LoRA check at all.
#[tokio::test]
async fn cross_selecting_a_minimax_h3_partition_lora_is_refused_by_the_video_job_route() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    // Both H3 partitions, declared exactly as `builtin.models.jsonc` declares them: ONE family,
    // ONE architecture. That identity is the point — the family check passes both ways, so the
    // refusal below can only come from the declared-partition gate.
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            {
              "id": "minimax_h3",
              "name": "MiniMax-H3",
              "family": "minimax-h3",
              "type": "video",
              "adapter": "minimax_h3",
              "capabilities": ["text_to_video", "image_to_video", "first_last_frame"],
              "downloads": [],
              "paths": {},
              "defaults": {},
              "limits": {},
              "loraCompatibility": { "families": ["minimax-h3"] },
              "ui": {}
            },
            {
              "id": "minimax_h3_ref",
              "name": "MiniMax-H3 References",
              "family": "minimax-h3",
              "type": "video",
              "adapter": "minimax_h3",
              "capabilities": ["text_to_video", "reference_to_video"],
              "downloads": [],
              "paths": {},
              "defaults": {},
              "limits": {},
              "loraCompatibility": { "families": ["minimax-h3"] },
              "ui": {}
            }
          ]
        }
        "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    // The two adapters, each declaring the ONE partition it is distilled for — the same shape
    // `builtin.loras.jsonc` now ships.
    std::fs::write(
        config_dir.join("builtin.loras.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "loras": [
            {
              "id": "minimax_h3_turbo_8step",
              "name": "MiniMax-H3 Turbo (8-step)",
              "family": "minimax-h3",
              "modelIds": ["minimax_h3"],
              "triggerWords": [],
              "compatibility": { "families": ["minimax-h3"] },
              "source": { "provider": "local", "path": "loras/h3_fl2v.safetensors" }
            },
            {
              "id": "minimax_h3_ref2v_turbo_4step",
              "name": "MiniMax-H3 Ref2VA Turbo (4-step)",
              "family": "minimax-h3",
              "modelIds": ["minimax_h3_ref"],
              "triggerWords": [],
              "compatibility": { "families": ["minimax-h3"] },
              "source": { "provider": "local", "path": "loras/h3_ref2v.safetensors" }
            }
          ]
        }
        "#,
    )
    .expect("builtin loras writes");
    std::fs::write(
        config_dir.join("user.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("user loras writes");

    let lora_dir = temp_dir.path().join("data/loras");
    std::fs::create_dir_all(&lora_dir).expect("lora dir creates");
    // Real MiniMax-H3 diffusers keys. They are the key space H3-Image shares, so detection is
    // inconclusive (SW-7101) and the DECLARED partition gate is what this test exercises.
    let keys: Vec<String> = ["attn.to_q", "attn.to_out.0", "ff.net.0.proj", "ff.net.2"]
        .iter()
        .flat_map(|target| {
            ["lora_A.default.weight", "lora_B.default.weight"]
                .iter()
                .flat_map(move |suffix| {
                    [
                        format!("transformer_blocks.0.{target}.{suffix}"),
                        format!("token_refiner.refiner_blocks.0.{target}.{suffix}"),
                    ]
                })
                .collect::<Vec<_>>()
        })
        .collect();
    write_test_safetensors_with_keys(&lora_dir.join("h3_fl2v.safetensors"), &keys);
    write_test_safetensors_with_keys(&lora_dir.join("h3_ref2v.safetensors"), &keys);

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project(app.clone(), &"H3 partitions").await;
    let project_id = project["id"].as_str().expect("project id");

    let submit = |model: &'static str, lora: &'static str| {
        let app = app.clone();
        let project_id = project_id.to_owned();
        async move {
            request(
                app,
                "POST",
                "/api/v1/video/jobs",
                json!({
                    "projectId": project_id,
                    "mode": if model == "minimax_h3_ref" { "reference_to_video" } else { "text_to_video" },
                    "referenceAssetIds": if model == "minimax_h3_ref" { vec!["reference-image"] } else { vec![] },
                    "prompt": "a cellist on a rooftop",
                    "model": model,
                    "loras": [{ "id": lora, "weight": 1.0 }]
                }),
            )
            .await
        }
    };

    // ── the ref2v adapter on the fl2v partition.
    let (status, body) = submit("minimax_h3", "minimax_h3_ref2v_turbo_4step").await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "cross-selecting must be refused at submit; got {body:?}"
    );
    let detail = body["detail"].as_str().unwrap_or_default();
    assert!(
        detail.contains("minimax_h3_ref2v_turbo_4step"),
        "the message must name the LoRA; got {detail}"
    );
    // The exact phrase, not a substring search: `minimax_h3_ref2v_turbo_4step` CONTAINS
    // `minimax_h3_ref`, so `detail.contains("minimax_h3_ref")` is satisfied by the LoRA id already
    // in the message and asserts nothing about the partition.
    assert!(
        detail.contains("is declared for model minimax_h3_ref"),
        "the message must name the partition it IS for; got {detail}"
    );

    // ── and the reverse.
    let (status, body) = submit("minimax_h3_ref", "minimax_h3_turbo_8step").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "got {body:?}");
    let detail = body["detail"].as_str().unwrap_or_default();
    assert!(detail.contains("minimax_h3_turbo_8step"), "{detail}");
    assert!(
        detail.contains("is declared for model minimax_h3,"),
        "{detail}"
    );

    // ── the controls. Each adapter on its OWN partition must NOT be refused for a LoRA reason.
    //    A later gate in `create_video_job` (the sc-19504 no-lane check) may still stop a job in a
    //    test environment with no worker, so the assertion is on the REASON rather than on a 201:
    //    what this proves is that the LoRA gate let it past, which is exactly the control needed.
    for (model, lora) in [
        ("minimax_h3", "minimax_h3_turbo_8step"),
        ("minimax_h3_ref", "minimax_h3_ref2v_turbo_4step"),
    ] {
        let (status, body) = submit(model, lora).await;
        let detail = body["detail"].as_str().unwrap_or_default().to_owned();
        assert!(
            !detail.contains("is declared for model"),
            "{lora} on its OWN partition {model} must not trip the partition gate; got \
             {status} {detail}"
        );
    }
}

#[tokio::test]
async fn h3_veda_api_preserves_complete_controls_and_refuses_malformed_or_incompatible_requests() {
    let _hf_cache = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    let (app, project_id) = shipped_manifest_app(&temp).await;
    // This test selects the shipped Turbo LoRA. Seed a small, structurally valid adapter at its
    // immutable manifest source so the real installed-file and receipt/hash checks run without
    // depending on whichever models happen to be cached on the machine running the test.
    let builtin_path = temp.path().join("config/manifests/builtin.loras.jsonc");
    let builtin: Value = serde_json::from_str(&strip_jsonc_comments(
        &std::fs::read_to_string(&builtin_path).unwrap(),
    ))
    .unwrap();
    let turbo = builtin["loras"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["id"] == "minimax_h3_turbo_8step")
        .unwrap();
    let source = &turbo["source"];
    let (repo, revision, filename) = (
        source["repo"].as_str().unwrap(),
        source["revision"].as_str().unwrap(),
        source["file"].as_str().unwrap(),
    );
    let data_dir = temp.path().join("data");
    let snapshot = huggingface_repo_cache_path(&data_dir, repo)
        .unwrap()
        .join("snapshots")
        .join(revision);
    std::fs::create_dir_all(&snapshot).unwrap();
    let turbo_file = snapshot.join(filename);
    write_test_safetensors_with_keys(
        &turbo_file,
        &[
            "transformer_blocks.0.attn.to_q.lora_A.default.weight".into(),
            "transformer_blocks.0.attn.to_q.lora_B.default.weight".into(),
        ],
    );
    let metadata = std::fs::metadata(&turbo_file).unwrap();
    let modified_nanos = metadata
        .modified()
        .unwrap()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
        .to_string();
    use sha2::Digest as _;
    let sha256 = format!(
        "{:x}",
        sha2::Sha256::digest(std::fs::read(&turbo_file).unwrap())
    );
    let receipt_dir = data_dir
        .join("loras")
        .join(safe_download_dir("minimax_h3_turbo_8step"));
    std::fs::create_dir_all(&receipt_dir).unwrap();
    std::fs::write(
        receipt_dir.join(".sceneworks-download-complete.json"),
        serde_json::to_vec(&json!({
            "repo": repo,
            "loraFileName": filename,
            "loraFileBytes": metadata.len(),
            "loraFileModifiedNanos": modified_nanos,
            "loraFileSha256": sha256
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(temp.path().join("config/manifests/user.loras.jsonc"),
        json!({"schemaVersion":1,"loras":[{"id":"user_style","name":"H3 style","family":"minimax-h3","triggerWords":[],"compatibility":{"families":["minimax-h3"]},"source":{"provider":"local","path":"loras/h3_style.safetensors"}}]}).to_string()).unwrap();
    std::fs::create_dir_all(temp.path().join("data/loras")).unwrap();
    write_test_safetensors_with_keys(
        &temp.path().join("data/loras/h3_style.safetensors"),
        &[
            "transformer_blocks.0.attn.to_q.lora_A.default.weight".into(),
            "transformer_blocks.0.attn.to_q.lora_B.default.weight".into(),
        ],
    );
    // Portable admission requires one real worker to advertise the exact installed LoRA closure.
    // Both files are synthetic headers; the test exercises only route admission and never loads
    // either adapter into an inference engine.
    let lora_claim = |id: &str, path: &std::path::Path| {
        use sceneworks_core::model_artifacts::portable_binding::{
            portable_file_ledger_sha256, PortableArtifactFile, PortableSourceClaim,
            PortableSourceProvenance,
        };
        let files = vec![PortableArtifactFile {
            relative_path: path.file_name().unwrap().into(),
            size_bytes: std::fs::metadata(path).unwrap().len(),
            sha256: format!(
                "sha256:{}",
                sceneworks_core::hashing::sha256_file(path).unwrap()
            ),
        }];
        let ledger = portable_file_ledger_sha256(&files).unwrap();
        PortableSourceClaim::new(
            sceneworks_core::portable_sources::registered_digest_claim_id(
                "lora", id, None, &ledger,
            )
            .unwrap(),
            PortableSourceProvenance::OperatorOverride,
            files,
        )
        .unwrap()
    };
    let claims = [
        lora_claim("minimax_h3_turbo_8step", &turbo_file),
        lora_claim(
            "user_style",
            &temp.path().join("data/loras/h3_style.safetensors"),
        ),
    ];
    sceneworks_core::jobs_store::JobsStore::new(test_settings(&temp).jobs_db_path)
        .register_worker_with_portable_sources(
            sceneworks_core::jobs_store::RegisterWorker {
                worker_id: "h3-veda-fixture-worker".into(),
                gpu_id: "mlx".into(),
                gpu_name: None,
                capabilities: vec![WorkerCapability::Gpu, WorkerCapability::VideoGenerate],
                loaded_models: vec![],
                utilization: None,
            },
            Some("macos"),
            Some(&claims),
        )
        .unwrap();
    let controls = json!({"enabled":true,"generated":"32","reference":"0%","fullAttentionLayers":"49,2–0","fullAttentionSteps":"0;7"});
    let payload = json!({"projectId":project_id,"model":"minimax_h3","mode":"text_to_video","prompt":"a lighthouse","loras":[{"id":"minimax_h3_turbo_8step","weight":0.8},{"id":"user_style","weight":0.4}],"advanced":{"veda":controls}});
    let (status, created) =
        request(app.clone(), "POST", "/api/v1/video/jobs", payload.clone()).await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    assert_eq!(created["payload"]["advanced"]["veda"], controls);
    for (index, id) in ["minimax_h3_turbo_8step", "user_style"].iter().enumerate() {
        assert_eq!(created["payload"]["loras"][index]["id"], *id);
        assert_eq!(
            created["payload"]["loras"][index]["weight"],
            payload["loras"][index]["weight"]
        );
    }
    let id = created["id"].as_str().unwrap();
    for changes in [
        json!({"model":"mochi_1"}),
        json!({"advanced":{"veda":{"enabled":true,"generated":"0"}}}),
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{id}/duplicate"),
            json!({"payloadChanges":changes}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body["detail"].as_str().unwrap().contains("advanced.veda"),
            "{body}"
        );
    }
    for wire in [
        json!(null),
        json!({"enabled":"true"}),
        json!({"enabled":false,"generated":"100%"}),
        json!({"enabled":true,"fullAttentionLayers":"50"}),
        json!({"enabled":true,"fullAttentionSteps":"8"}),
        json!({"enabled":true,"reference":"1.5"}),
    ] {
        let mut bad = payload.clone();
        bad["advanced"]["veda"] = wire;
        let (status, body) = request(app.clone(), "POST", "/api/v1/video/jobs", bad).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body["detail"].as_str().unwrap().contains("advanced.veda"),
            "{body}"
        );
    }
    let mut incompatible = payload.clone();
    incompatible["model"] = json!("mochi_1");
    incompatible["loras"] = json!([]);
    let (status, body) = request(app.clone(), "POST", "/api/v1/video/jobs", incompatible).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["detail"].as_str().unwrap().contains("only supported"),
        "{body}"
    );
    let mut overridden = payload.clone();
    overridden["advanced"]["steps"] = json!(4);
    let (status, body) = request(app.clone(), "POST", "/api/v1/video/jobs", overridden).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["detail"].as_str().unwrap().contains("outside 0..4"),
        "{body}"
    );
    let mut off = payload.clone();
    off["advanced"] = json!({});
    let (status, body) = request(app, "POST", "/api/v1/video/jobs", off).await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    assert!(body["payload"]["advanced"].get("veda").is_none());
}

/// A real 2x2 PNG for routes that only need an importable raster.
fn depth_source_png() -> Vec<u8> {
    let mut bytes = Vec::new();
    image::RgbImage::from_pixel(2, 2, image::Rgb([10, 20, 30]))
        .write_to(
            &mut std::io::Cursor::new(&mut bytes),
            image::ImageFormat::Png,
        )
        .expect("png encodes");
    bytes
}

/// sc-25682: the typed `image_depth` route — the default 1024 cap, explicit native, bounds, the
/// task's own catalog carrier (no text encoder), refusing non-image sources, the raw-route contract,
/// and the depth fact persisting as a `type: "depth"` asset through the progress route.
#[tokio::test]
async fn image_depth_route_queues_a_typed_job_and_publishes_a_depth_asset() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Depth").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let project_path = std::path::PathBuf::from(project["path"].as_str().expect("project path"));
    let (_, source) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "photo.png",
        "image/png",
        &depth_source_png(),
    )
    .await;
    let source_id = source["id"].as_str().expect("source id").to_owned();

    let post_depth = |body: Value| {
        let app = app.clone();
        async move { request(app, "POST", "/api/v1/image/depth/jobs", body).await }
    };
    let (status, job) = post_depth(json!({
        "projectId": project_id, "sourceAssetId": source_id, "fromImageEditor": true
    }))
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "image_depth");
    assert!(job["queueRank"].as_i64().is_some_and(|rank| rank > 0));
    assert!(job["payload"].get("fromImageEditor").is_none());
    let job_id = job["id"].as_str().expect("job id").to_owned();
    let (status, stored) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{job_id}"),
        json!(null),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        stored["payload"]["resolution"],
        json!({ "mode": "capped", "maxSide": 1024 }),
        "{stored}"
    );
    // The task's own catalog carrier rides the job (its admission declaration and closure) — and
    // nothing else: no generation backbone, no text encoder.
    let carriers: Vec<&str> = stored["payload"]["modelManifestEntries"]
        .as_array()
        .expect("carriers")
        .iter()
        .filter_map(|entry| entry["id"].as_str())
        .collect();
    assert_eq!(carriers, ["iris_3b_depth"]);

    let (status, native) = post_depth(json!({
        "projectId": project_id, "sourceAssetId": source_id, "resolution": { "mode": "native" }
    }))
    .await;
    assert_eq!(status, StatusCode::CREATED, "{native}");
    assert_eq!(native["queueRank"], 0);
    for bad in [
        json!({ "projectId": project_id, "sourceAssetId": source_id, "resolution": { "mode": "capped", "maxSide": 8 } }),
        json!({ "projectId": project_id, "sourceAssetId": source_id, "resolution": { "mode": "metric" } }),
        json!({ "projectId": project_id, "sourceAssetId": "" }),
    ] {
        let (status, body) = post_depth(bad.clone()).await;
        assert!(
            matches!(
                status,
                StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY
            ),
            "{bad} -> {status} {body}"
        );
    }
    // The raw queue route applies the same contract.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "image_depth", "projectId": project_id, "requestedGpu": "auto",
            "payload": { "projectId": project_id, "sourceAssetId": source_id, "resolution": { "mode": "capped", "maxSide": 0 } }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    // The worker reports the depth fact; the API persists it as a depth asset with its raw map, its
    // separate preview and its reload contract.
    let claim = claim_job_as_worker_on_route(
        &app,
        &job_id,
        "depth-worker",
        &["gpu", "image_depth"],
        TestPortableRoute::MlxMacos,
    )
    .await;
    let npy_rel = "assets/depth/genset_dapi/map.npy";
    let preview_rel = "assets/depth/genset_dapi/map.preview.png";
    std::fs::create_dir_all(project_path.join("assets/depth/genset_dapi")).unwrap();
    std::fs::write(
        project_path.join(npy_rel),
        sceneworks_core::depth_map::encode_npy_f32(2, 2, &[0.0, 0.5, -0.5, 1.0]).unwrap(),
    )
    .unwrap();
    std::fs::write(project_path.join(preview_rel), depth_source_png()).unwrap();
    let fact = json!({
        "assetId": "asset_depthapi", "type": "depth", "mediaPath": npy_rel,
        "mimeType": "application/x-npy", "width": 2, "height": 2,
        "displayName": "photo (depth)", "createdAt": "2026-10-11T00:00:00Z",
        "mode": "image_depth", "model": "iris_3b_depth", "adapter": "mlx",
        "sourceAssetId": source_id, "parents": [source_id],
        "rawAdapterSettings": { "depth": { "resolution": { "mode": "capped", "maxSide": 1024 } } },
        "preview": { "path": preview_rel, "mimeType": "image/png", "width": 2, "height": 2 },
        "depth": { "valueConvention": "relative_log_depth", "shape": [2, 2] },
    });
    let (status, completed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "completed", "stage": "completed", "progress": 1,
                "message": "Depth map ready.", "workerId": "depth-worker",
                "result": { "generationSetId": "genset_dapi", "assetWrites": [fact] }
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{completed}");
    assert_eq!(completed["result"]["assetIds"], json!(["asset_depthapi"]));
    let (status, asset) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/assets/asset_depthapi"),
        json!(null),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{asset}");
    assert_eq!(asset["type"], "depth");
    assert_eq!(asset["file"]["path"], npy_rel);
    assert_eq!(asset["preview"]["path"], preview_rel);
    assert_eq!(asset["depth"]["valueConvention"], "relative_log_depth");
    assert_eq!(asset["lineage"]["sourceAssetId"], json!(source_id));

    // A depth map is not a depth SOURCE.
    let (status, body) =
        post_depth(json!({ "projectId": project_id, "sourceAssetId": "asset_depthapi" })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["detail"]
            .as_str()
            .is_some_and(|d| d.contains("already a depth map")),
        "{body}"
    );
}

/// The SHIPPED Qwen-Image 2.1 base and Turbo catalog entries (sc-25907), written as a fixture
/// catalog so the API under test serves exactly the bytes the product ships.
fn write_shipped_qwen_image_2_1_pair(config_dir: &std::path::Path) {
    let shipped: Value = serde_json::from_str(&sceneworks_core::jsonc::strip_jsonc_comments(
        sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS
            .iter()
            .find(|(name, _)| *name == "builtin.models.jsonc")
            .expect("builtin.models.jsonc embedded")
            .1,
    ))
    .expect("builtin.models.jsonc parses");
    let entries: Vec<Value> = shipped["models"]
        .as_array()
        .expect("models array")
        .iter()
        .filter(|model| model["id"] == "qwen_image_2_1" || model["id"] == "qwen_image_2_1_turbo")
        .cloned()
        .collect();
    assert_eq!(entries.len(), 2, "both 2.1 entries ship");
    std::fs::create_dir_all(config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        serde_json::to_string(&json!({ "schemaVersion": 1, "models": entries }))
            .expect("fixture serializes"),
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
}

/// sc-25907 AC: `GET /api/v1/models` lists `qwen_image_2_1_turbo` with its distilled defaults
/// (8 steps, guidance 1.0), three tier rows and the licence-acknowledgment gate; a download without
/// the accept is refused (and queues nothing), and one with it queues the DEFAULT tier — the
/// published q4 re-host (sc-25909), the lightest installable tier, as on base.
///
/// *Mutation that reds this:* dropping `requiresLicenseAcknowledgment` from the Turbo entry (the
/// bare download is then created), copying base's 40-step default, or leaving `default` on bf16.
#[tokio::test]
async fn qwen_image_2_1_turbo_is_listed_with_its_defaults_tiers_and_licence_gate() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_shipped_qwen_image_2_1_pair(&temp_dir.path().join("config/manifests"));
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, models) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let turbo = models
        .as_array()
        .expect("models array")
        .iter()
        .find(|model| model["id"] == "qwen_image_2_1_turbo")
        .expect("Turbo is listed")
        .clone();
    assert_eq!(turbo["defaults"]["steps"], 8, "{turbo}");
    assert_eq!(turbo["defaults"]["guidanceScale"], 1.0, "{turbo}");
    assert_eq!(turbo["requiresLicenseAcknowledgment"], true, "{turbo}");
    let tiers: Vec<&str> = turbo["variants"]
        .as_array()
        .expect("variants array")
        .iter()
        .filter_map(|variant| variant["variant"].as_str())
        .collect();
    for tier in ["bf16", "q8", "q4"] {
        assert!(tiers.contains(&tier), "{tier} row listed: {tiers:?}");
    }

    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/models/qwen_image_2_1_turbo/download",
        json!({ "requestedGpu": "auto" }),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert_eq!(body["code"], "license_acknowledgment_required");
    let (_, jobs) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert!(
        jobs.as_array().expect("jobs array").is_empty(),
        "a refused download queues nothing: {jobs}"
    );

    let (status, job) = request(
        app,
        "POST",
        "/api/v1/models/qwen_image_2_1_turbo/download",
        json!({ "requestedGpu": "auto", "licenseAcknowledged": true }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    // SW-7285: the packed default installs from the row THIS host carries — the MLX re-host on
    // macOS, its Candle-native GGML twin on Windows/Linux.
    let (default_repo, default_revision) = if cfg!(target_os = "macos") {
        (
            "SceneWorks/qwen-image-2-1-turbo-mlx",
            "9095dfbbb7e3edc753fbeb6bde8b92e0cf803912",
        )
    } else {
        (
            "SceneWorks/qwen-image-2-1-turbo-candle",
            "61ce0852674b911d00ea1d372f97c3cee3a29945",
        )
    };
    assert_eq!(job["payload"]["repo"], default_repo, "{job}");
    assert_eq!(job["payload"]["revision"], default_revision, "{job}");
    assert_eq!(job["payload"]["files"], json!(["q4/*"]), "{job}");
}

/// sc-25907: `create_image_job` gates a Turbo request on Turbo's OWN declarations — the 4-step
/// floor the terminal step sweep measured (sc-25909; base's is 2), base's 10-reference cap and
/// base's scheduler menu — so a request below the floor is a 400 at enqueue, and one it serves is
/// created.
///
/// *Mutation that reds this:* restoring the pre-sweep `hardMinSteps: 1` (the 3-step job is created)
/// or copying base's `hardMinSteps: 2`, or dropping Turbo's `maxReferenceAssets` (the 11-reference
/// job is created).
#[tokio::test]
async fn qwen_image_2_1_turbo_image_jobs_are_gated_on_turbos_declared_limits() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_shipped_qwen_image_2_1_pair(&temp_dir.path().join("config/manifests"));
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Qwen 2.1 Turbo Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let enqueue = |model: &'static str, extra: Value| {
        let mut body = json!({
            "projectId": project_id,
            "model": model,
            "prompt": "a lighthouse at dusk",
            "width": 2048,
            "height": 2048,
        });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().cloned().unwrap_or_default());
        request(app.clone(), "POST", "/api/v1/image/jobs", body)
    };

    // No steps named: created, and the worker resolves the model's own default.
    let (status, body) = enqueue("qwen_image_2_1_turbo", json!({})).await;
    assert_eq!(status, StatusCode::CREATED, "{body}");

    // Four steps: Turbo's floor admits it; three is below it; base refuses one by its own floor.
    let (status, body) = enqueue(
        "qwen_image_2_1_turbo",
        json!({ "advanced": { "steps": 4 } }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "Turbo admits 4 steps: {body}");
    let (status, body) = enqueue(
        "qwen_image_2_1_turbo",
        json!({ "advanced": { "steps": 3 } }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "Turbo refuses 3 steps: {body}"
    );
    // Refused by TURBO's own 4-step floor, not by base's (2) or a generic bound.
    let detail = body["detail"].as_str().unwrap_or_default();
    assert!(
        detail.contains("qwen_image_2_1_turbo"),
        "names the Turbo model: {detail}"
    );
    assert!(
        detail.contains("at least 4 sampling steps"),
        "names Turbo's 4-step floor: {detail}"
    );
    let (status, body) = enqueue("qwen_image_2_1", json!({ "advanced": { "steps": 1 } })).await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "base refuses 1 step: {body}"
    );

    // An off-menu scheduler is refused by name, as on base.
    let (status, body) = enqueue(
        "qwen_image_2_1_turbo",
        json!({ "advanced": { "scheduler": "no_such_scheduler" } }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    // Eleven ordered references exceed the 10 the engine composes.
    let references: Vec<String> = (0..11).map(|index| format!("asset_{index}")).collect();
    let (status, body) = enqueue(
        "qwen_image_2_1_turbo",
        json!({ "mode": "edit_image", "referenceAssetIds": references }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let detail = body["detail"].as_str().unwrap_or_default();
    assert!(
        detail.contains("qwen_image_2_1_turbo") && detail.contains("10"),
        "the refusal names the model and the cap: {detail}"
    );
}

#[test]
fn h3_last_only_typed_video_request_is_valid_and_other_families_still_need_a_source() {
    for (model, has_last, accepted) in [
        ("minimax_h3", true, true),
        ("minimax_h3", false, false),
        ("minimax_h3_ref", true, false),
        ("ltx_2_3", true, false),
    ] {
        let value = serde_json::json!({
            "projectId":"owned", "model":model, "mode":"image_to_video", "prompt":"A cyclist rides",
            "lastFrameAssetId": if has_last { Some("last") } else { None },
        });
        let payload: crate::dto::VideoJobRequest = serde_json::from_value(value.clone()).unwrap();
        // Shape-only admission defers last-only task compatibility until the catalog resolves.
        assert_eq!(crate::validate_video_job(&payload).is_ok(), has_last);
        assert_eq!(
            crate::validate_video_reference_asset_ids_payload(
                value.as_object().unwrap(),
                &serde_json::json!({"id":model}),
            )
            .is_ok(),
            accepted,
            "{model}/{has_last}"
        );
    }
}

#[test]
fn h3_resolved_last_only_import_requires_a_verified_base_partition() {
    let payload = serde_json::json!({"model":"user-choice", "mode":"image_to_video", "lastFrameAssetId":"last"});
    for (partition, accepted) in [
        ("fl2va", true),
        ("hybrid", true),
        ("ref2va", false),
        ("unknown", false),
    ] {
        let base = if partition == "ref2va" {
            "minimax_h3_ref"
        } else {
            "minimax_h3"
        };
        let entry = serde_json::json!({
            "id":"user-choice", "family":"minimax-h3", "baseModel":base,
            "minimaxH3Partition":partition, "importSourceShape":"transformer_directory",
            "importPlan":{"checkpointId":"checkpoint", "assembly":{"schemaVersion":1, "partition":partition}}
        });
        assert_eq!(
            crate::validate_video_reference_asset_ids_payload(payload.as_object().unwrap(), &entry)
                .is_ok(),
            accepted,
            "{partition}"
        );
        let mut unbound = entry.clone();
        unbound.as_object_mut().unwrap().remove("importPlan");
        assert!(crate::validate_video_reference_asset_ids_payload(
            payload.as_object().unwrap(),
            &unbound
        )
        .is_err());
        let mut spoofed = payload.clone();
        spoofed["model"] = serde_json::json!("minimax_h3");
        assert!(crate::validate_video_reference_asset_ids_payload(
            spoofed.as_object().unwrap(),
            &serde_json::json!({"id":"other"})
        )
        .is_err());
    }
}

#[test]
fn h3_empty_last_frame_is_not_a_keyframe_input() {
    for id in ["", " "] {
        let payload: crate::dto::VideoJobRequest = serde_json::from_value(serde_json::json!({
            "projectId":"owned", "model":"minimax_h3", "mode":"image_to_video", "prompt":"A cyclist rides", "lastFrameAssetId":id,
        })).unwrap();
        assert!(crate::validate_video_job(&payload).is_err());
    }
}

/// sc-26241: a FLUX 3 request names exactly one of its packages, the publisher FP8R tier is
/// accepted only for the model that ships it, and everything else is a typed 400 — never a silent
/// re-interpretation at another precision.
#[test]
fn image_job_quant_tiers_are_flux3_packages_and_fp8r_is_flux3_only() {
    let job = |model: &str, advanced: serde_json::Value| -> crate::dto::ImageJobRequest {
        serde_json::from_value(json!({
            "projectId": "project-1",
            "model": model,
            "prompt": "a lighthouse",
            "mode": "text_to_image",
            "advanced": advanced,
        }))
        .expect("image job request parses")
    };
    let validate = |model: &str, advanced: Value| {
        let payload = serde_json::to_value(job(model, advanced)).unwrap();
        sceneworks_core::request_validation::validate(
            "image",
            payload.as_object().unwrap(),
            &serde_json::Map::new(),
        )
    };
    for advanced in [
        json!({}),
        json!({"quantTier": "fp8r"}),
        json!({"quantTier": "nvfp4"}),
        json!({"mlxQuantize": 0}),
        json!({"mlxQuantize": 4}),
        json!({"mlxQuantize": 8, "mlxQuantizeExplicit": true}),
    ] {
        for model in ["flux3_klein", "flux3_klein_base"] {
            assert!(
                validate(model, advanced.clone()).is_ok(),
                "{model}: {advanced}"
            );
        }
    }
    for (model, advanced) in [
        ("z_image_turbo", json!({"quantTier": "fp8r"})),
        (
            "flux3_klein_base",
            json!({"quantTier": "fp8r", "mlxQuantize": 8}),
        ),
        (
            "flux3_klein",
            json!({"quantTier": "fp8r", "mlxQuantize": 8}),
        ),
        ("flux3_klein", json!({"quantTier": "fp8r", "convRot": true})),
        ("flux3_klein", json!({"mlxQuantize": 6})),
        ("flux3_klein", json!({"quantTier": "int8-convrot"})),
    ] {
        let error = validate(model, advanced.clone()).expect_err("tier refusal");
        assert_eq!(
            error.code, "invalid_generation_option",
            "{model} {advanced}"
        );
        assert!(
            error.detail.contains(model),
            "{model} {advanced}: {}",
            error.detail
        );
    }
}

#[tokio::test]
async fn flux3_catalog_tiers_are_canonical_for_both_checkpoints_and_unpinned_derivations_fail_closed(
) {
    let temp = tempfile::tempdir().unwrap();
    let settings = test_settings(&temp);
    sceneworks_core::builtin_manifests::seed_builtin_manifests(
        &settings.config_dir,
        sceneworks_core::builtin_manifests::SeedMode::Overwrite,
    )
    .unwrap();
    let (_app, state) = create_app_with_state(settings).unwrap();
    let mut authoritative_base = None;
    for model in ["flux3_klein", "flux3_klein_base"] {
        for tier in ["bf16", "q4", "q8", "fp8r", "nvfp4"] {
            let mut payload = json!({
                "projectId":"project-1","prompt":"a lighthouse","model":model,"advanced":{"quantTier":tier},
                "modelManifestEntry":{"id":model,"downloads":[{"variant":tier}]}
            })
            .as_object()
            .unwrap()
            .clone();
            let result = crate::jobs::canonicalize_image_model_payload(
                &state,
                &crate::JobType::ImageGenerate,
                &mut payload,
            )
            .await;
            // Both checkpoints declare every tier: base q4/q8 carry genuine local-conversion pins
            // (sc-26243). The forged payload entry never replaces the authoritative catalog.
            let entry = result.unwrap().unwrap();
            assert_eq!(entry["id"], model);
            let declared = entry["downloads"]
                .as_array()
                .unwrap()
                .iter()
                .any(|row| row["variant"] == tier);
            assert!(declared, "{model}/{tier}");
            if model == "flux3_klein_base" {
                authoritative_base = Some(entry);
            }
        }
    }
    // An unpinned derivation still fails closed: strip the conversion pins from the authoritative
    // base entry and the native tier refusal names the missing SHA-256 pins, with no dense
    // fallback and no stale access-denial claim.
    let mut base = authoritative_base.expect("authoritative base entry");
    for row in base["downloads"].as_array_mut().unwrap() {
        row.as_object_mut().unwrap().remove("localDerivation");
    }
    for tier in ["q4", "q8"] {
        let advanced = json!({ "quantTier": tier }).as_object().unwrap().clone();
        let reason = sceneworks_core::image_request::flux3_catalog_tier_refusal(
            "flux3_klein_base",
            None,
            &advanced,
            &base,
        )
        .expect("unpinned base derivation is refused");
        assert!(
            reason.contains(tier) && reason.contains("SHA-256") && !reason.contains("403"),
            "{reason}"
        );
    }
}

/// SW-6132 (Codex P2 on #3528): every enqueue path runs the one lossy-attention guard. On an MLX
/// host no worker can claim `advanced.lossyAttention`, so a fresh create, a retry and a duplicate
/// that add it are all refused with the same typed 400 rather than queued forever.
#[tokio::test]
async fn lossy_attention_is_refused_on_every_mlx_enqueue_path() {
    let _hf_cache = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id) = shipped_manifest_app_on_os(&temp_dir, "macos").await;
    let lossy = json!({ "lossyAttention": { "int8": {} } });
    let video = |advanced: Value| {
        json!({
            "projectId": project_id,
            "model": "wan_2_2",
            "mode": "text_to_video",
            "prompt": "a lighthouse keeper hums while the storm rolls in",
            "advanced": advanced,
        })
    };
    let (status, refused) = request(
        app.clone(),
        "POST",
        "/api/v1/video/jobs",
        video(lossy.clone()),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "fresh create: {refused}");
    assert!(
        refused["detail"].as_str().unwrap().contains("CUDA"),
        "{refused}"
    );
    let (status, job) = request(app.clone(), "POST", "/api/v1/video/jobs", video(json!({}))).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let job_id = job["id"].as_str().expect("job id");
    for operation in ["retry", "duplicate"] {
        let (status, body) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{operation}"),
            json!({ "payloadChanges": { "advanced": lossy } }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{operation}: {body}");
        assert_eq!(
            body["field"], "advanced.lossyAttention",
            "{operation}: {body}"
        );
        assert!(
            body["detail"].as_str().unwrap().contains("CUDA"),
            "{operation}: {body}"
        );
    }
}

/// SW-6132 (Codex P2 on #3528): the standalone engine-named job types go through the full
/// `POST /api/v1/jobs` enqueue path and are admitted or refused by their ENGINE (SeedVR2 and Iris
/// serve the kernels; Real-ESRGAN has no candle attention), never by a generation-model capability
/// they do not have.
#[tokio::test]
async fn standalone_upscale_jobs_admit_lossy_attention_by_engine_through_create_job() {
    let temp = tempfile::tempdir().unwrap();
    let mut settings = test_settings(&temp);
    // A CUDA (candle) host: the engine rule is what this test exercises; the MLX-host refusal is
    // `lossy_attention_is_refused_on_every_mlx_enqueue_path`.
    settings.host_os = "linux".to_owned();
    let app = create_app(settings).unwrap();
    let (_, project) = create_project(app.clone(), "Lossy attention standalone").await;
    let int8 = json!({ "int8": {} });
    let sol = json!({ "sol": { "topkRatio": 0.5 } });
    let enqueue = |job_type: &str, payload: Value| json!({ "type": job_type, "requestedGpu": "auto", "projectId": project["id"], "payload": payload });
    for (job_type, payload) in [
        (
            "image_upscale",
            json!({ "sourceAssetId": "asset-1", "engine": "seedvr2", "advanced": { "lossyAttention": int8 } }),
        ),
        (
            "image_upscale",
            json!({ "sourceAssetId": "asset-1", "engine": "iris", "advanced": { "lossyAttention": sol } }),
        ),
        (
            "video_upscale",
            json!({ "sourceAssetId": "source-clip", "factor": 2, "advanced": { "lossyAttention": int8 } }),
        ),
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            enqueue(job_type, payload.clone()),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{job_type} {payload}: {body}");
        assert_eq!(
            body["payload"]["advanced"]["lossyAttention"],
            payload["advanced"]["lossyAttention"]
        );
    }
    for (job_type, payload, field) in [
        (
            "image_upscale",
            json!({ "sourceAssetId": "asset-1", "advanced": { "lossyAttention": int8 } }),
            "advanced.lossyAttention",
        ),
        (
            "image_upscale",
            json!({ "sourceAssetId": "asset-1", "engine": "real-esrgan", "advanced": { "lossyAttention": sol } }),
            "advanced.lossyAttention",
        ),
        (
            "video_upscale",
            json!({ "sourceAssetId": "source-clip", "factor": 2, "advanced": { "lossyAttention": { "sol": {} } } }),
            "advanced.lossyAttention.sol.topkRatio",
        ),
        (
            "dataset_upscale",
            json!({ "projectId": project["id"], "datasetId": "dataset-1", "advanced": { "lossyAttention": int8 } }),
            "advanced.lossyAttention",
        ),
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            enqueue(job_type, payload.clone()),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{job_type} {payload}: {body}"
        );
        assert_eq!(body["field"], field, "{job_type}: {body}");
    }
}

/// SW-F396 — a DLSS 5 job names no model, so the raw queue route must accept it without one. Only a
/// worker that is set up for DLSS 5 claims it, and its result is saved as an image.
#[tokio::test]
async fn image_dlss5_job_is_queued_without_a_model_and_publishes_an_image() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, _state) = create_app_with_state(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = request(
        app.clone(),
        "POST",
        "/api/v1/projects",
        json!({ "name": "DLSS 5" }),
    )
    .await;
    let project_id = project["id"].as_str().unwrap().to_owned();
    let project_path = std::path::PathBuf::from(project["path"].as_str().unwrap());
    let post = |settings: Value| {
        request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            json!({
                "type": "image_dlss5", "projectId": project_id, "requestedGpu": "auto",
                "payload": {
                    "projectId": project_id, "sourceAssetId": "asset_src", "settings": settings,
                }
            }),
        )
    };
    for bad in [
        json!({ "strength": 2.5 }),
        json!({ "style": "vivid" }),
        // Nothing in a request can say which program runs.
        json!({ "toolDir": "C:/elsewhere" }),
    ] {
        let (status, body) = post(bad.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad} -> {body}");
    }
    let (status, job) = post(json!({ "style": "cinematic", "strength": 1.5 })).await;
    assert!(status.is_success(), "{status} {job}");
    let job_id = job["id"].as_str().unwrap().to_owned();

    let claim = claim_job_as_worker_on_route(
        &app,
        &job_id,
        "dlss5-worker",
        &["gpu", "image_dlss5"],
        TestPortableRoute::CandleWindows,
    )
    .await;
    let media = "assets/images/genset_dlss5/result.png";
    std::fs::create_dir_all(project_path.join("assets/images/genset_dlss5")).unwrap();
    std::fs::write(project_path.join(media), depth_source_png()).unwrap();
    let (status, completed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "completed", "stage": "completed", "progress": 1,
                "message": "DLSS 5 complete.", "workerId": "dlss5-worker",
                "result": { "generationSetId": "genset_dlss5", "assetWrites": [{
                    "assetId": "asset_dlss5", "type": "image", "mediaPath": media,
                    "mimeType": "image/png", "width": 2, "height": 2, "count": 1, "seed": 0,
                    "displayName": "photo (DLSS 5)", "createdAt": "2026-12-04T00:00:00Z",
                    "mode": "image_dlss5", "model": "dlss5", "adapter": "video2dlssnr",
                    "prompt": "", "loras": [], "parents": ["asset_src"],
                }] }
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{completed}");
    assert_eq!(completed["result"]["assetIds"], json!(["asset_dlss5"]));
}

/// Hold every model-file verification `state` starts from now on, and answer requests without
/// waiting for them (SW-7527). Verifications run once the returned sender sends `true`.
fn hold_model_verification(state: &crate::AppState) -> tokio::sync::watch::Sender<bool> {
    let (open, gate) = tokio::sync::watch::channel(false);
    *state.test_hooks.model_verification_gate.lock() = Some(gate);
    *state.test_hooks.model_verification_inline_wait.lock() = Some(std::time::Duration::ZERO);
    open
}

/// SW-7527: a prompt-to-vector workflow canceled while its model files were still being verified
/// froze no bytes. Its retry admits both stages afresh, as a new workflow does, instead of
/// refusing for a missing frozen binding.
#[tokio::test]
async fn a_vector_workflow_canceled_while_verifying_replays_afresh() {
    let (base_url, metadata_server) = vector_workflow_metadata_server().await;
    let _metadata_env = HfCacheEnvGuard::set(&[("SCENEWORKS_HUGGINGFACE_BASE_URL", &base_url)]);
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let _cache_root = write_vector_workflow_test_manifest(
        &temp_dir.path().join("config/manifests"),
        "2222222222222222222222222222222222222222",
    );
    let (app, state) = create_app_with_state(test_settings(&temp_dir)).expect("app creates");
    *state.test_hooks.huggingface_base_url.lock() = Some(base_url.clone());
    let open = hold_model_verification(&state);
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Verifying vectors").await;
    let (status, parent) = request(
        app.clone(),
        "POST",
        "/api/v1/image/vectorize/prompt/jobs",
        json!({
            "projectId": project["id"], "prompt": "a folded paper crane",
            "rasterModel": "flux_schnell", "vectorModel": "starvector_test"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{parent}");
    let parent_id = parent["id"].as_str().expect("parent id").to_owned();
    assert!(state
        .jobs_store
        .portable_model_binding(&parent_id)
        .unwrap()
        .is_none());
    let (status, canceled) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{parent_id}/cancel"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{canceled}");
    open.send(true).unwrap();
    // The parent's and the raster child's verifications finish without binding either.
    crate::tests::model_verification::wait_for_background_verifications(&state, 2).await;
    assert!(state
        .jobs_store
        .portable_model_binding(&parent_id)
        .unwrap()
        .is_none());

    *state.test_hooks.model_verification_inline_wait.lock() =
        Some(crate::server::DEFAULT_MODEL_VERIFICATION_INLINE_WAIT);
    let (status, replay) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{parent_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{replay}");
    assert_eq!(replay["sourceJobId"], parent_id);
    assert!(state
        .jobs_store
        .portable_model_binding(replay["id"].as_str().unwrap())
        .unwrap()
        .is_some());
    let child_id = replay["payload"]["workflow"]["childJobId"]
        .as_str()
        .expect("replayed child id");
    assert_eq!(
        state.jobs_store.get_job(child_id).unwrap().status,
        crate::JobStatus::Queued
    );
    metadata_server.abort();
}

/// SW-7527: an API restart loses an Ideogram job's background verification. The restarted API
/// verifies it again and then does what the request would have: it moves the job to
/// `pending_caption` and starts the caption expansion, rather than queueing the plain prompt.
#[tokio::test]
async fn an_ideogram_job_recovered_after_a_restart_still_gets_its_caption() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let (app, state) = create_app_with_state(settings.clone()).expect("app creates");
    // The first API's verification stays held: the restart loses it.
    let _held = hold_model_verification(&state);
    let (status, image_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": "project-1", "mode": "text_to_image",
            "prompt": "a red fox in a snowy forest", "model": "ideogram_4", "count": 1, "seed": 7
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{image_job}");
    assert_eq!(image_job["status"], "pending_verification", "{image_job}");
    let image_job_id = image_job["id"].as_str().unwrap().to_owned();
    assert_eq!(
        state
            .jobs_store
            .model_verification_next(&image_job_id)
            .unwrap(),
        Some(crate::JobStatus::PendingCaption)
    );

    let (restarted, restarted_state) =
        create_app_with_state(settings).expect("restarted app creates");
    let refine_id = wait_for_prompt_refine_job(&restarted).await;
    let refine = restarted_state.jobs_store.get_job(&refine_id).unwrap();
    assert_eq!(
        refine.payload["prompt"], "a red fox in a snowy forest",
        "{refine:?}"
    );
    assert_eq!(
        restarted_state
            .jobs_store
            .get_job(&image_job_id)
            .unwrap()
            .status,
        crate::JobStatus::PendingCaption
    );
}

/// SW-7527: a vector workflow replay whose original never linked its raster child creates that
/// child from the raster route the original froze. When an API restart loses both background
/// verifications, the restarted API re-verifies the parent's frozen binding and derives the
/// child's binding from it again, exactly as the replay request did.
#[tokio::test]
async fn a_replayed_vector_raster_child_recovered_after_a_restart_derives_its_binding() {
    let (base_url, metadata_server) = vector_workflow_metadata_server().await;
    let _metadata_env = HfCacheEnvGuard::set(&[("SCENEWORKS_HUGGINGFACE_BASE_URL", &base_url)]);
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let _cache_root = write_vector_workflow_test_manifest(
        &temp_dir.path().join("config/manifests"),
        "2222222222222222222222222222222222222222",
    );
    let settings = test_settings(&temp_dir);
    let (app, state) = create_app_with_state(settings.clone()).expect("app creates");
    *state.test_hooks.huggingface_base_url.lock() = Some(base_url.clone());
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Recovered child").await;
    let (status, original) = request(
        app.clone(),
        "POST",
        "/api/v1/image/vectorize/prompt/jobs",
        json!({
            "projectId": project["id"], "prompt": "a geometric hare",
            "rasterModel": "flux_schnell", "vectorModel": "starvector_test"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{original}");
    let original_id = original["id"].as_str().unwrap().to_owned();
    let original_binding = state
        .jobs_store
        .portable_model_binding(&original_id)
        .unwrap()
        .expect("the original parent is bound");
    // The original parent was persisted before its child was linked.
    let connection = rusqlite::Connection::open(&settings.jobs_db_path).unwrap();
    let mut payload = state.jobs_store.get_job(&original_id).unwrap().payload;
    payload["workflow"]["childJobId"] = Value::Null;
    connection
        .execute(
            "UPDATE jobs SET payload_json = ?1 WHERE id = ?2",
            rusqlite::params![Value::Object(payload).to_string(), original_id],
        )
        .unwrap();
    drop(connection);

    let _held = hold_model_verification(&state);
    let (status, replay) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{original_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{replay}");
    let replay_id = replay["id"].as_str().unwrap().to_owned();
    let child_id = replay["payload"]["workflow"]["childJobId"]
        .as_str()
        .expect("replayed child id")
        .to_owned();
    let child = state.jobs_store.get_job(&child_id).unwrap();
    assert_eq!(child.status, crate::JobStatus::PendingVerification);
    assert!(crate::generation::is_replayed_vector_raster_child(&child));

    let (_restarted, restarted) = create_app_with_state(settings).expect("restarted app creates");
    // After the restart the publisher lists no files: a fresh capture of the child cannot bind,
    // while the derivation needs only the bytes the original froze. Set before the first await, so
    // before the recovery task (spawned on this single-threaded test runtime) runs.
    *restarted.test_hooks.huggingface_base_url.lock() = Some(base_url.clone());
    *restarted.test_hooks.pinned_metadata_override.lock() =
        Some(std::sync::Arc::new(|_, _, _| Vec::new()));
    for _ in 0..1000 {
        let child = restarted.jobs_store.get_job(&child_id).unwrap();
        let parent_bound = restarted
            .jobs_store
            .portable_model_binding(&replay_id)
            .unwrap()
            .is_some();
        if child.status != crate::JobStatus::PendingVerification && parent_bound {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let child = restarted.jobs_store.get_job(&child_id).unwrap();
    assert_eq!(child.status, crate::JobStatus::Queued, "{child:?}");
    assert_eq!(
        restarted
            .jobs_store
            .portable_model_binding(&replay_id)
            .unwrap(),
        Some(original_binding.clone()),
        "the replay parent keeps its original's frozen binding"
    );
    let derived = crate::portable_admission::derive_vector_raster_child_binding(
        &restarted,
        &child.job_type,
        &child.payload,
        &child.requested_gpu,
        &serde_json::from_value(original_binding).unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(
        restarted
            .jobs_store
            .portable_model_binding(&child_id)
            .unwrap(),
        Some(serde_json::to_value(derived).unwrap()),
        "the child binding is derived from the original's raster route"
    );
    // The derivation is observable: a fresh capture of the child fails without the publisher.
    metadata_server.abort();
    let fresh = crate::model_verification::capture_binding_value(
        restarted.clone(),
        child.job_type.clone(),
        child.payload.clone(),
        child.requested_gpu.clone(),
    )
    .await;
    assert!(fresh.is_err(), "{fresh:?}");
}

/// SW-7527: a vector workflow whose parent verified but whose raster child was canceled while its
/// own files were still being verified froze the parent's bytes and none of the child's. Its retry
/// derives a new raster child from the raster route the parent froze, instead of refusing for the
/// child's missing binding.
#[tokio::test]
async fn a_vector_workflow_whose_child_was_canceled_while_verifying_replays() {
    let (base_url, metadata_server) = vector_workflow_metadata_server().await;
    let _metadata_env = HfCacheEnvGuard::set(&[("SCENEWORKS_HUGGINGFACE_BASE_URL", &base_url)]);
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let _cache_root = write_vector_workflow_test_manifest(
        &temp_dir.path().join("config/manifests"),
        "2222222222222222222222222222222222222222",
    );
    let settings = test_settings(&temp_dir);
    let (app, state) = create_app_with_state(settings.clone()).expect("app creates");
    *state.test_hooks.huggingface_base_url.lock() = Some(base_url.clone());
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Unverified child").await;
    let (status, original) = request(
        app.clone(),
        "POST",
        "/api/v1/image/vectorize/prompt/jobs",
        json!({
            "projectId": project["id"], "prompt": "a paper boat",
            "rasterModel": "flux_schnell", "vectorModel": "starvector_test"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{original}");
    let original_id = original["id"].as_str().unwrap().to_owned();
    let child_id = original["payload"]["workflow"]["childJobId"]
        .as_str()
        .expect("child id")
        .to_owned();
    let (status, canceled) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{original_id}/cancel"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{canceled}");
    // The parent's verification finished first; the child was canceled before its own finished,
    // so it is left exactly as the store leaves such a child: no binding, its next status kept.
    let connection = rusqlite::Connection::open(&settings.jobs_db_path).unwrap();
    connection
        .execute(
            "UPDATE jobs SET portable_model_binding_json = NULL, \
             model_verification_next = 'queued' WHERE id = ?1",
            rusqlite::params![child_id],
        )
        .unwrap();
    drop(connection);
    assert!(state
        .jobs_store
        .model_verification_unfinished(&child_id)
        .unwrap());
    assert!(!state
        .jobs_store
        .model_verification_unfinished(&original_id)
        .unwrap());

    let (status, replay) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{original_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{replay}");
    let replay_child = replay["payload"]["workflow"]["childJobId"]
        .as_str()
        .expect("replayed child id");
    assert_ne!(replay_child, child_id);
    let child = state.jobs_store.get_job(replay_child).unwrap();
    assert_eq!(child.status, crate::JobStatus::Queued, "{child:?}");
    assert!(crate::generation::is_replayed_vector_raster_child(&child));
    assert!(state
        .jobs_store
        .portable_model_binding(replay_child)
        .unwrap()
        .is_some());
    metadata_server.abort();
}
