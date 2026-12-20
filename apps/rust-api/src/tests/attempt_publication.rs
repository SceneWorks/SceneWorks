//! End-to-end M11 / PLAN §4.4 fault-injection & redelivery integration tests (`SW-7059` / APP-5).
//!
//! Exercises ALL 7 M11 / §4.4 scenarios over the real Axum router, SQLite `JobsStore`,
//! `ProjectStore` (`project.db`), and SSE event bus (`state.events.subscribe()`):
//! 1. First-write failure (multi-image + interleaved `[img_0, img_1, doc.json]`)
//! 2. Final-write failure (multi-image + interleaved `[img_0, img_1, doc.json]`)
//! 3. Pre-commit / pre-receipt failure
//! 4. Canceled attempt (racing user cancel right at commit barrier)
//! 5. Superseded attempt (attempt 1 races stale-sweep / attempt 2 claim + vector & interleaved)
//! 6. Post-commit / pre-promotion AND pre-notify faults + idempotent recovery
//! 7. Post-commit lost acknowledgement + worker redelivery + conflict rejection + single notify
//!
//! Plus startup orphan staging reclamation preserving live and pending-promotion attempts.

use std::path::PathBuf;

use axum::http::StatusCode;
use sceneworks_core::attempt_staging::{
    cleanup_attempt_staging, staged_relative_path, write_attempt_marker, AttemptStagingMarker,
    StagedCompanionFile, ATTEMPT_ID_KEY, ATTEMPT_TOKEN_KEY, FINALIZATION_KEY_KEY,
    STAGED_COMPANIONS_KEY, STAGED_MEDIA_PATH_KEY,
};
use sceneworks_core::contracts::{JobStatus, JobType};
use sceneworks_core::execution_receipt::{
    OutputExecutionBinding, WorkerExecutionReceipt, EXECUTION_RECEIPT_VERSION,
};
use sceneworks_core::jobs_store::CreateJob;
use serde_json::{json, Value};

use super::support::{
    bind_inserted_test_job, create_project, drain_event_names, portable_test_worker_claim,
    portable_test_worker_registration, request, test_settings, with_test_worker_proof,
    TestPortableRoute,
};
use crate::{create_app_with_state, AppState};

struct TestClaim {
    attempt_id: String,
    attempt_token: String,
    capability: String,
}

fn test_route() -> TestPortableRoute {
    if cfg!(target_os = "macos") {
        TestPortableRoute::MlxMacos
    } else {
        TestPortableRoute::CandleLinux
    }
}

fn minimal_png_bytes(tag: u8) -> Vec<u8> {
    let img = image::RgbImage::from_pixel(4, 4, image::Rgb([tag, tag.wrapping_add(30), 200]));
    let mut out = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut out);
    img.write_to(&mut cursor, image::ImageFormat::Png).unwrap();
    out
}

fn setup_app() -> (tempfile::TempDir, axum::Router, AppState) {
    let temp = tempfile::tempdir().unwrap();
    let settings = test_settings(&temp);
    let (app, state) = create_app_with_state(settings).unwrap();
    (temp, app, state)
}

async fn create_test_project(app: axum::Router, name: &str) -> (String, PathBuf) {
    let (status, project) = create_project(app, name).await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "create project failed: {project}"
    );
    let project_id = project["id"].as_str().unwrap().to_owned();
    let project_path = PathBuf::from(project["path"].as_str().unwrap());
    (project_id, project_path)
}

async fn create_generation_job(state: &AppState, project_id: &str, job_type: JobType) -> String {
    let payload = match job_type {
        JobType::ImageInterleave => json!({
            "projectId": project_id,
            "model": "sensenova_u1_8b_infographic_v3_fast",
            "prompt": "sunlit workshop",
            "count": 2,
            "width": 16,
            "height": 16,
        }),
        JobType::VectorGenerate => json!({
            "projectId": project_id,
            "model": "starvector_1b_im2svg",
            "mode": "text_to_svg",
            "prompt": "sunlit icon",
        }),
        JobType::VideoGenerate => json!({
            "projectId": project_id,
            "model": "wan_2_2",
            "mode": "text_to_video",
            "prompt": "sunlit workshop pan",
            "width": 320,
            "height": 240,
            "fps": 16,
            "durationSec": 2,
        }),
        _ => json!({
            "projectId": project_id,
            "model": "sdxl",
            "mode": "text_to_image",
            "prompt": "sunlit workshop",
            "count": 2,
            "width": 16,
            "height": 16,
        }),
    };
    let job = state
        .jobs_store
        .create_job(CreateJob {
            job_type,
            project_id: Some(project_id.to_owned()),
            project_name: None,
            payload: payload.as_object().unwrap().clone(),
            requested_gpu: "auto".into(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .unwrap();
    bind_inserted_test_job(state, &job.id, test_route());
    job.id
}

async fn register_and_claim(
    app: &axum::Router,
    state: &AppState,
    worker_id: &str,
    capabilities: &[&str],
    expected_job_id: &str,
) -> TestClaim {
    let route = test_route();
    let reg = with_test_worker_proof(
        portable_test_worker_registration(worker_id, capabilities, route),
        &state.settings,
        worker_id,
    );
    let (status, body) = request(app.clone(), "POST", "/api/v1/workers/register", reg).await;
    assert_eq!(status, StatusCode::OK, "register failed: {body}");

    let claim_body = with_test_worker_proof(
        portable_test_worker_claim(worker_id, route),
        &state.settings,
        worker_id,
    );
    let (status, claimed) = request(app.clone(), "POST", "/api/v1/jobs/claim", claim_body).await;
    assert_eq!(status, StatusCode::OK, "claim failed: {claimed}");
    assert_eq!(claimed["job"]["id"], expected_job_id, "{claimed}");
    TestClaim {
        attempt_id: claimed[ATTEMPT_ID_KEY]
            .as_str()
            .expect("attemptId always minted")
            .to_owned(),
        attempt_token: claimed[ATTEMPT_TOKEN_KEY]
            .as_str()
            .expect("attemptToken always minted")
            .to_owned(),
        capability: claimed["executionClaimCapability"]
            .as_str()
            .expect("keyed executionClaimCapability")
            .to_owned(),
    }
}

fn stage_file(
    project_path: &std::path::Path,
    job_id: &str,
    attempt_id: &str,
    worker_id: &str,
    target_rel: &str,
    bytes: &[u8],
) -> (String, String) {
    write_attempt_marker(
        project_path,
        &AttemptStagingMarker {
            job_id: job_id.to_owned(),
            attempt_id: attempt_id.to_owned(),
            worker_id: worker_id.to_owned(),
            created_at: "2026-12-05T00:00:00Z".to_owned(),
        },
    )
    .unwrap();
    let staged_rel = staged_relative_path(job_id, attempt_id, target_rel).unwrap();
    let staged_abs = project_path.join(&staged_rel);
    std::fs::create_dir_all(staged_abs.parent().unwrap()).unwrap();
    std::fs::write(&staged_abs, bytes).unwrap();
    let sha = sceneworks_core::hashing::sha256_file(&staged_abs).unwrap();
    (staged_rel, sha)
}

fn image_asset_write(asset_id: &str, index: usize, media_rel: &str, staged_rel: &str) -> Value {
    json!({
        "assetId": asset_id,
        "index": index,
        "type": "image",
        "displayName": format!("Image {index}"),
        "createdAt": "2026-12-05T00:00:00Z",
        "mimeType": "image/png",
        "mediaPath": media_rel,
        STAGED_MEDIA_PATH_KEY: staged_rel,
        "width": 4,
        "height": 4,
        "model": "moss_image_sft",
        "mode": "text_to_image",
        "prompt": "sunlit workshop",
    })
}

fn unavailable_receipt_for(
    outputs: Vec<(usize, Vec<String>, Vec<String>)>,
) -> WorkerExecutionReceipt {
    WorkerExecutionReceipt {
        version: EXECUTION_RECEIPT_VERSION,
        execution: json!({
            "state": "unavailable",
            "reason": {
                "code": "provider_report_unavailable",
                "detail": "integration fixture",
                "missing_facts": ["provider_resolved_execution"]
            }
        }),
        outputs: outputs
            .into_iter()
            .map(
                |(output_index, artifact_ids, artifact_sha256)| OutputExecutionBinding {
                    output_index,
                    execution: None,
                    artifact_ids,
                    artifact_sha256,
                    stages: Vec::new(),
                },
            )
            .collect(),
        stages: Vec::new(),
        low_res_start: None,
        chained_denoise_passes: None,
    }
}

fn count_public_files(project_path: &std::path::Path) -> usize {
    fn walk(dir: &std::path::Path) -> usize {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return 0;
        };
        let mut count = 0;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                count += walk(&path);
            } else if path.is_file() {
                count += 1;
            }
        }
        count
    }
    walk(&project_path.join("assets"))
}

fn project_db_asset_count(state: &AppState, project_id: &str) -> usize {
    state
        .project_store
        .list_assets(
            project_id,
            true,
            true,
            sceneworks_core::project_store::AssetScope::All,
        )
        .unwrap()
        .len()
}

/// M11 Scenario 1: First-write failure (multi-image AND interleaved document `[img_0, img_1, doc.json]`).
/// -> 0 public artifacts, 0 `project.db` rows, owned staging cleaned.
#[tokio::test]
async fn m11_s1_first_write_failure_leaves_zero_public_artifacts_and_zero_db_rows() {
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) = create_test_project(app.clone(), "S1 Project").await;

    for (job_type, worker_id) in [
        (JobType::ImageGenerate, "worker-s1-img"),
        (JobType::ImageInterleave, "worker-s1-doc"),
    ] {
        let job_id = create_generation_job(&state, &project_id, job_type).await;
        let claim = register_and_claim(
            &app,
            &state,
            worker_id,
            &[
                "image_generate",
                "image_interleave",
                "gpu",
                if cfg!(target_os = "macos") {
                    "mlx"
                } else {
                    "candle"
                },
            ],
            &job_id,
        )
        .await;

        // First write fails immediately inside private attempt staging before writing any bytes.
        write_attempt_marker(
            &project_path,
            &AttemptStagingMarker {
                job_id: job_id.clone(),
                attempt_id: claim.attempt_id.clone(),
                worker_id: worker_id.to_owned(),
                created_at: "2026-12-05T00:00:00Z".to_owned(),
            },
        )
        .unwrap();
        // Cleanup owned staging and report terminal Failed.
        cleanup_attempt_staging(&project_path, &job_id, &claim.attempt_id).unwrap();
        let (status, _) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/progress"),
            json!({
                "status": "failed",
                "stage": "failed",
                "progress": 1.0,
                "message": "First artifact write failed.",
                "error": "injected disk full on first write",
                "workerId": worker_id,
                ATTEMPT_ID_KEY: claim.attempt_id,
                ATTEMPT_TOKEN_KEY: claim.attempt_token,
                FINALIZATION_KEY_KEY: format!("fin-{job_id}"),
                "executionClaimCapability": claim.capability,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(count_public_files(&project_path), 0);
        assert_eq!(project_db_asset_count(&state, &project_id), 0);
        assert!(!project_path
            .join(".staging/attempts")
            .join(&job_id)
            .join(&claim.attempt_id)
            .exists());
    }
}

/// M11 Scenario 2: Final-write failure (after writing earlier artifacts, failing on last artifact/document).
/// -> 0 public artifacts, 0 `project.db` rows, owned staging cleaned.
#[tokio::test]
async fn m11_s2_final_write_failure_leaves_zero_public_artifacts_and_zero_db_rows() {
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) = create_test_project(app.clone(), "S2 Project").await;

    let job_id = create_generation_job(&state, &project_id, JobType::ImageInterleave).await;
    let claim = register_and_claim(
        &app,
        &state,
        "worker-s2",
        &[
            "image_interleave",
            "gpu",
            if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            },
        ],
        &job_id,
    )
    .await;

    // Stage img_0 and img_1 privately, then fail while writing final `doc.json`.
    let _ = stage_file(
        &project_path,
        &job_id,
        &claim.attempt_id,
        "worker-s2",
        "assets/images/gs_s2/img_0.png",
        &minimal_png_bytes(10),
    );
    let _ = stage_file(
        &project_path,
        &job_id,
        &claim.attempt_id,
        "worker-s2",
        "assets/images/gs_s2/img_1.png",
        &minimal_png_bytes(20),
    );
    // Non-terminal running update carries zero public assets.
    let (status, running) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "running",
            "stage": "generating",
            "progress": 0.66,
            "message": "Generated image 2/2.",
            "workerId": "worker-s2",
            ATTEMPT_ID_KEY: claim.attempt_id,
            ATTEMPT_TOKEN_KEY: claim.attempt_token,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{running}");
    assert_eq!(count_public_files(&project_path), 0);
    assert_eq!(project_db_asset_count(&state, &project_id), 0);

    // Final doc.json write fails -> worker cleans ONLY its attempt staging and reports Failed.
    cleanup_attempt_staging(&project_path, &job_id, &claim.attempt_id).unwrap();
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "failed",
            "stage": "failed",
            "progress": 1.0,
            "message": "Document write failed.",
            "error": "injected failure writing doc.json",
            "workerId": "worker-s2",
            ATTEMPT_ID_KEY: claim.attempt_id,
            ATTEMPT_TOKEN_KEY: claim.attempt_token,
            FINALIZATION_KEY_KEY: "fin-s2",
            "executionClaimCapability": claim.capability,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(count_public_files(&project_path), 0);
    assert_eq!(project_db_asset_count(&state, &project_id), 0);
    assert!(!project_path
        .join(".staging/attempts")
        .join(&job_id)
        .join(&claim.attempt_id)
        .exists());
}

/// M11 Scenario 3: Pre-commit / pre-receipt failure (after final write + manifest hash, failing
/// before SQLite terminal commit).
/// -> 0 public artifacts, 0 `job.updated` completion events, owned staging cleaned.
#[tokio::test]
async fn m11_s3_pre_commit_pre_receipt_failure_leaves_zero_public_artifacts_and_zero_completion_events(
) {
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) = create_test_project(app.clone(), "S3 Project").await;

    let job_id = create_generation_job(&state, &project_id, JobType::ImageGenerate).await;
    let claim = register_and_claim(
        &app,
        &state,
        "worker-s3",
        &[
            "image_generate",
            "gpu",
            if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            },
        ],
        &job_id,
    )
    .await;

    let (staged_0, sha_0) = stage_file(
        &project_path,
        &job_id,
        &claim.attempt_id,
        "worker-s3",
        "assets/images/gs_s3/a0.png",
        &minimal_png_bytes(31),
    );
    let mut events = state.events.subscribe();

    // Submit a malformed/tampered receipt (wrong artifactId) so SQLite terminal commit rejects
    // BEFORE committing or promoting anything.
    let bad_receipt = unavailable_receipt_for(vec![(0, vec!["wrong_asset".into()], vec![sha_0])]);
    let (status, rejected) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Done.",
            "workerId": "worker-s3",
            ATTEMPT_ID_KEY: claim.attempt_id,
            ATTEMPT_TOKEN_KEY: claim.attempt_token,
            FINALIZATION_KEY_KEY: "fin-s3",
            "executionClaimCapability": claim.capability,
            "executionReceipt": bad_receipt,
            "result": {
                "generationSetId": "gs_s3",
                "expectedCount": 1,
                "assetWrites": [image_asset_write("asset_s3_0", 0, "assets/images/gs_s3/a0.png", &staged_0)],
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{rejected}");
    cleanup_attempt_staging(&project_path, &job_id, &claim.attempt_id).unwrap();

    let emitted = drain_event_names(&mut events).await;
    assert!(
        !emitted.iter().any(|name| name == "job.updated"),
        "pre-commit rejection must emit zero job.updated completion events: {emitted:?}"
    );
    assert_eq!(count_public_files(&project_path), 0);
    assert_eq!(project_db_asset_count(&state, &project_id), 0);
    assert_eq!(
        state.jobs_store.get_job(&job_id).unwrap().status,
        JobStatus::Preparing
    );
    assert!(!project_path
        .join(".staging/attempts")
        .join(&job_id)
        .join(&claim.attempt_id)
        .exists());
}

/// M11 Scenario 4: Canceled attempt (user cancels while attempt is writing or right at commit barrier).
/// -> commit rejected with 409 `attempt_superseded`, 0 public artifacts, 0 `project.db` rows,
/// owned staging cleaned.
#[tokio::test]
async fn m11_s4_canceled_attempt_rejected_at_commit_barrier_with_zero_public_artifacts() {
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) = create_test_project(app.clone(), "S4 Project").await;

    let job_id = create_generation_job(&state, &project_id, JobType::ImageGenerate).await;
    let claim = register_and_claim(
        &app,
        &state,
        "worker-s4",
        &[
            "image_generate",
            "gpu",
            if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            },
        ],
        &job_id,
    )
    .await;

    let (staged_0, sha_0) = stage_file(
        &project_path,
        &job_id,
        &claim.attempt_id,
        "worker-s4",
        "assets/images/gs_s4/a0.png",
        &minimal_png_bytes(41),
    );

    // User requests cancellation right before worker hits the commit barrier!
    let (cancel_status, cancel_body) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    assert_eq!(cancel_status, StatusCode::OK, "{cancel_body}");
    assert_eq!(cancel_body["cancelRequested"], true);

    let receipt = unavailable_receipt_for(vec![(0, vec!["asset_s4_0".into()], vec![sha_0])]);
    let (status, rejected) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Late completion racing cancel.",
            "workerId": "worker-s4",
            ATTEMPT_ID_KEY: claim.attempt_id,
            ATTEMPT_TOKEN_KEY: claim.attempt_token,
            FINALIZATION_KEY_KEY: "fin-s4",
            "executionClaimCapability": claim.capability,
            "executionReceipt": receipt,
            "result": {
                "generationSetId": "gs_s4",
                "expectedCount": 1,
                "assetWrites": [image_asset_write("asset_s4_0", 0, "assets/images/gs_s4/a0.png", &staged_0)],
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{rejected}");
    assert_eq!(rejected["code"], "attempt_superseded");
    assert_eq!(rejected["context"]["reason"], "cancel_requested");

    // Worker cleans its attempt staging and posts terminal Canceled with NO assetWrites.
    cleanup_attempt_staging(&project_path, &job_id, &claim.attempt_id).unwrap();
    let (canceled_status, canceled_job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "canceled",
            "stage": "canceled",
            "progress": 1.0,
            "message": "Image generation canceled by user.",
            "workerId": "worker-s4",
            ATTEMPT_ID_KEY: claim.attempt_id,
            ATTEMPT_TOKEN_KEY: claim.attempt_token,
            FINALIZATION_KEY_KEY: "fin-s4-cancel",
            "executionClaimCapability": claim.capability,
        }),
    )
    .await;
    assert_eq!(canceled_status, StatusCode::OK, "{canceled_job}");
    assert_eq!(canceled_job["status"], "canceled");
    assert_eq!(count_public_files(&project_path), 0);
    assert_eq!(project_db_asset_count(&state, &project_id), 0);
    assert!(!project_path
        .join(".staging/attempts")
        .join(&job_id)
        .join(&claim.attempt_id)
        .exists());
}

/// M11 Scenario 5: Superseded attempt (attempt 1 races stale-sweep / attempt 2 claim) -> attempt 1
/// rejected and cleans ONLY attempt 1's staging (attempt 2's staging untouched!), only winning
/// attempt 2 publishes its ordered IDs (including vector SVG+preview+metadata companions).
#[tokio::test]
async fn m11_s5_superseded_attempt_cleans_only_own_staging_and_winning_attempt_publishes_ordered_ids(
) {
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) = create_test_project(app.clone(), "S5 Project").await;

    let job_id = create_generation_job(&state, &project_id, JobType::VectorGenerate).await;
    let caps = &[
        "vector_generate",
        "vector_text_to_svg",
        "gpu",
        if cfg!(target_os = "macos") {
            "mlx"
        } else {
            "candle"
        },
    ];
    let claim_1 = register_and_claim(&app, &state, "worker-s5-old", caps, &job_id).await;

    // Attempt 1 stages its vector files.
    let (att1_svg_staged, att1_sha) = stage_file(
        &project_path,
        &job_id,
        &claim_1.attempt_id,
        "worker-s5-old",
        "assets/images/gs_s5_1/asset_stale/vector.svg",
        b"<svg xmlns='http://www.w3.org/2000/svg' width='16' height='16'/>",
    );

    // Requeue job so attempt 2 claims the SAME job row (simulating stale sweep + reclaim).
    let conn = rusqlite::Connection::open(state.jobs_store.db_path()).unwrap();
    conn.execute(
        "update jobs set status = 'queued', stage = 'queued', worker_id = null, attempt_token = null where id = ?1",
        rusqlite::params![job_id],
    )
    .unwrap();
    conn.execute(
        "update workers set status = 'idle', current_job_id = null where id = 'worker-s5-old'",
        [],
    )
    .unwrap();
    drop(conn);

    let claim_2 = register_and_claim(&app, &state, "worker-s5-win", caps, &job_id).await;
    assert_ne!(claim_1.attempt_id, claim_2.attempt_id);

    // Attempt 2 stages vector.svg + preview.png + provider-terminal.json in its OWN attempt dir.
    let svg_bytes = b"<svg xmlns='http://www.w3.org/2000/svg' width='16' height='16'><rect width='16' height='16'/></svg>";
    let preview_bytes = minimal_png_bytes(55);
    let transcript_bytes = br#"{"finishReason":"stop"}"#;
    let (att2_svg_staged, att2_sha) = stage_file(
        &project_path,
        &job_id,
        &claim_2.attempt_id,
        "worker-s5-win",
        "assets/images/gs_s5_2/asset_win/vector.svg",
        svg_bytes,
    );
    let (att2_preview_staged, _) = stage_file(
        &project_path,
        &job_id,
        &claim_2.attempt_id,
        "worker-s5-win",
        "assets/images/gs_s5_2/asset_win/preview.png",
        &preview_bytes,
    );
    let (att2_transcript_staged, _) = stage_file(
        &project_path,
        &job_id,
        &claim_2.attempt_id,
        "worker-s5-win",
        "assets/images/gs_s5_2/asset_win/provider-terminal.json",
        transcript_bytes,
    );

    // Attempt 1 tries to commit -> rejected with 409 `attempt_superseded`!
    let receipt_1 = unavailable_receipt_for(vec![(0, vec!["asset_stale".into()], vec![att1_sha])]);
    let (status_1, body_1) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Stale vector.",
            "workerId": "worker-s5-old",
            ATTEMPT_ID_KEY: claim_1.attempt_id,
            ATTEMPT_TOKEN_KEY: claim_1.attempt_token,
            FINALIZATION_KEY_KEY: "fin-s5-1",
            "executionClaimCapability": claim_1.capability,
            "executionReceipt": receipt_1,
            "result": {
                "generationSetId": "gs_s5_1",
                "expectedCount": 1,
                "assetWrites": [{
                    "assetId": "asset_stale",
                    "type": "vector",
                    "mediaPath": "assets/images/gs_s5_1/asset_stale/vector.svg",
                    STAGED_MEDIA_PATH_KEY: att1_svg_staged,
                    "mimeType": "image/svg+xml",
                    "width": 16,
                    "height": 16,
                    "displayName": "Stale",
                    "createdAt": "2026-12-05T00:00:00Z",
                }]
            }
        }),
    )
    .await;
    assert_eq!(status_1, StatusCode::CONFLICT, "{body_1}");

    // Attempt 1 cleans ONLY attempt 1's staging dir; attempt 2's staging MUST remain untouched!
    cleanup_attempt_staging(&project_path, &job_id, &claim_1.attempt_id).unwrap();
    assert!(!project_path
        .join(".staging/attempts")
        .join(&job_id)
        .join(&claim_1.attempt_id)
        .exists());
    assert!(project_path.join(&att2_svg_staged).is_file());
    assert!(project_path.join(&att2_preview_staged).is_file());

    // Winning attempt 2 commits -> promotes vector.svg + preview.png + metadata & cleans empty staging!
    let receipt_2 =
        unavailable_receipt_for(vec![(0, vec!["asset_win".into()], vec![att2_sha.clone()])]);
    let companions = vec![
        StagedCompanionFile {
            staged_path: att2_preview_staged,
            target_path: "assets/images/gs_s5_2/asset_win/preview.png".into(),
        },
        StagedCompanionFile {
            staged_path: att2_transcript_staged,
            target_path: "assets/images/gs_s5_2/asset_win/provider-terminal.json".into(),
        },
    ];
    let (status_2, body_2) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Winning vector.",
            "workerId": "worker-s5-win",
            ATTEMPT_ID_KEY: claim_2.attempt_id,
            ATTEMPT_TOKEN_KEY: claim_2.attempt_token,
            FINALIZATION_KEY_KEY: "fin-s5-2",
            "executionClaimCapability": claim_2.capability,
            "executionReceipt": receipt_2,
            "result": {
                "generationSetId": "gs_s5_2",
                "expectedCount": 1,
                "assetWrites": [{
                    "assetId": "asset_win",
                    "type": "vector",
                    "mediaPath": "assets/images/gs_s5_2/asset_win/vector.svg",
                    STAGED_MEDIA_PATH_KEY: att2_svg_staged,
                    STAGED_COMPANIONS_KEY: companions,
                    "mimeType": "image/svg+xml",
                    "width": 16,
                    "height": 16,
                    "displayName": "Winner",
                    "createdAt": "2026-12-05T00:00:00Z",
                    "preview": {
                        "path": "assets/images/gs_s5_2/asset_win/preview.png",
                        "mimeType": "image/png",
                        "width": 16,
                        "height": 16,
                    }
                }]
            }
        }),
    )
    .await;
    assert_eq!(status_2, StatusCode::OK, "{body_2}");
    assert_eq!(body_2["result"]["assetIds"], json!(["asset_win"]));
    assert_eq!(
        std::fs::read(project_path.join("assets/images/gs_s5_2/asset_win/vector.svg")).unwrap(),
        svg_bytes
    );
    assert_eq!(
        std::fs::read(project_path.join("assets/images/gs_s5_2/asset_win/preview.png")).unwrap(),
        preview_bytes
    );
    assert_eq!(
        std::fs::read(project_path.join("assets/images/gs_s5_2/asset_win/provider-terminal.json"))
            .unwrap(),
        transcript_bytes
    );
    assert!(!project_path
        .join("assets/images/gs_s5_1/asset_stale/vector.svg")
        .exists());
    assert!(!project_path.join(".staging").exists());
    assert_eq!(project_db_asset_count(&state, &project_id), 1);
    let stored_receipt = state
        .jobs_store
        .completed_execution_receipt(&job_id)
        .unwrap()
        .expect("winning vector attempt persisted trusted execution receipt");
    assert_eq!(stored_receipt.outputs[0].artifact_ids, vec!["asset_win"]);
    assert_eq!(stored_receipt.outputs[0].artifact_sha256, vec![att2_sha]);
}

/// M11 Scenario 6: Post-commit / pre-promotion AND pre-notify faults + idempotent recovery.
/// -> durable pending side effects + notification outbox recover cleanly, promoting staged files
/// idempotently (including multi-artifact interleaved `[img_0, img_1, doc.json]`), preserving
/// ordered `assetIds` & immutable receipt, and emitting `"job.updated"` strictly AFTER promotion
/// and indexing commit.
#[tokio::test]
async fn m11_s6_post_commit_pre_promotion_and_pre_notify_faults_recover_idempotently_and_emit_once()
{
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) = create_test_project(app.clone(), "S6 Project").await;

    let job_id = create_generation_job(&state, &project_id, JobType::ImageInterleave).await;
    let claim = register_and_claim(
        &app,
        &state,
        "worker-s6",
        &[
            "image_interleave",
            "gpu",
            if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            },
        ],
        &job_id,
    )
    .await;

    let img0_bytes = minimal_png_bytes(60);
    let img1_bytes = minimal_png_bytes(61);
    let doc_bytes = br#"{"schemaVersion":1,"segments":[{"type":"text","text":"hello"}]}"#;
    let (staged_0, sha_0) = stage_file(
        &project_path,
        &job_id,
        &claim.attempt_id,
        "worker-s6",
        "assets/images/gs_s6/img_0.png",
        &img0_bytes,
    );
    let (staged_1, sha_1) = stage_file(
        &project_path,
        &job_id,
        &claim.attempt_id,
        "worker-s6",
        "assets/images/gs_s6/img_1.png",
        &img1_bytes,
    );
    let (staged_doc, sha_doc) = stage_file(
        &project_path,
        &job_id,
        &claim.attempt_id,
        "worker-s6",
        "assets/documents/doc_s6.json",
        doc_bytes,
    );

    let receipt = unavailable_receipt_for(vec![
        (0, vec!["asset_img_0".into()], vec![sha_0.clone()]),
        (1, vec!["asset_img_1".into()], vec![sha_1.clone()]),
        (2, vec!["asset_doc_0".into()], vec![sha_doc.clone()]),
    ]);
    let mut events = state.events.subscribe();

    // Fault 6A: fail AFTER SQLite terminal commit, BEFORE promotion/indexing.
    *state.test_hooks.progress_side_effects_fail_once.lock() = true;
    let (status, err_body) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Interleaved document ready.",
            "workerId": "worker-s6",
            ATTEMPT_ID_KEY: claim.attempt_id,
            ATTEMPT_TOKEN_KEY: claim.attempt_token,
            FINALIZATION_KEY_KEY: "fin-s6",
            "executionClaimCapability": claim.capability,
            "executionReceipt": receipt,
            "result": {
                "generationSetId": "gs_s6",
                "expectedCount": 3,
                "generationSet": {
                    "id": "gs_s6",
                    "model": "moss_image_sft",
                    "mode": "interleave",
                    "count": 3,
                },
                "assetWrites": [
                    image_asset_write("asset_img_0", 0, "assets/images/gs_s6/img_0.png", &staged_0),
                    image_asset_write("asset_img_1", 1, "assets/images/gs_s6/img_1.png", &staged_1),
                    {
                        "assetId": "asset_doc_0",
                        "index": 2,
                        "type": "document",
                        "displayName": "Interleaved doc",
                        "createdAt": "2026-12-05T00:00:00Z",
                        "mimeType": "application/json",
                        "mediaPath": "assets/documents/doc_s6.json",
                        STAGED_MEDIA_PATH_KEY: staged_doc,
                    }
                ]
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{err_body}");

    // ZERO premature job.updated events, ZERO public files yet, ZERO project.db rows yet!
    let premature = drain_event_names(&mut events).await;
    assert!(
        !premature.iter().any(|name| name == "job.updated"),
        "must not emit job.updated before promotion/indexing: {premature:?}"
    );
    assert_eq!(count_public_files(&project_path), 0);
    assert_eq!(project_db_asset_count(&state, &project_id), 0);
    assert!(state.jobs_store.completion_event_pending(&job_id).unwrap());

    // Fault 6B: recovery promotes & indexes ALL 3 artifacts, then faults RIGHT BEFORE emitting
    // the completion notification!
    *state
        .test_hooks
        .progress_before_completion_notify_fail_once
        .lock() = true;
    let recovered_pre_notify =
        crate::jobs::recover_pending_terminal_progress_side_effects_once(&state)
            .await
            .unwrap();
    assert_eq!(recovered_pre_notify, 0);
    let pre_notify_events = drain_event_names(&mut events).await;
    assert!(
        !pre_notify_events.iter().any(|name| name == "job.updated"),
        "pre-notify fault must still suppress event until outbox clears: {pre_notify_events:?}"
    );
    // Promotion & indexing DID finish durably and empty staging dir was removed!
    assert_eq!(
        std::fs::read(project_path.join("assets/images/gs_s6/img_0.png")).unwrap(),
        img0_bytes
    );
    assert_eq!(
        std::fs::read(project_path.join("assets/images/gs_s6/img_1.png")).unwrap(),
        img1_bytes
    );
    assert_eq!(
        std::fs::read(project_path.join("assets/documents/doc_s6.json")).unwrap(),
        doc_bytes
    );
    assert_eq!(project_db_asset_count(&state, &project_id), 3);
    assert!(!project_path.join(".staging").exists());
    // Outbox bit STILL pending so next recovery pass delivers the notification!
    assert!(state.jobs_store.completion_event_pending(&job_id).unwrap());

    // Next recovery pass (after backoff window) drains the notification outbox ONCE!
    let far_future = sceneworks_core::time::now_unix_seconds() + 3600;
    let recovered_notify =
        crate::jobs::recover_pending_terminal_progress_side_effects_as_of(&state, far_future)
            .await
            .unwrap();
    assert_eq!(recovered_notify, 1);
    let final_events = drain_event_names(&mut events).await;
    assert_eq!(
        final_events
            .iter()
            .filter(|name| name.as_str() == "job.updated")
            .count(),
        1,
        "exactly one terminal job.updated must fire after promotion & indexing: {final_events:?}"
    );
    assert!(!state.jobs_store.completion_event_pending(&job_id).unwrap());

    // Verify exact ordered assetIds and immutable TrustedExecutionReceipt!
    let saved_job = state.jobs_store.get_job(&job_id).unwrap();
    assert_eq!(
        saved_job.result["assetIds"],
        json!(["asset_img_0", "asset_img_1", "asset_doc_0"])
    );
    assert!(saved_job.result.get("assetWrites").is_none());
    let stored_receipt = state
        .jobs_store
        .completed_execution_receipt(&job_id)
        .unwrap()
        .expect("trusted receipt available after recovery");
    assert_eq!(stored_receipt.outputs.len(), 3);
    assert_eq!(stored_receipt.outputs[0].artifact_sha256, vec![sha_0]);
    assert_eq!(stored_receipt.outputs[1].artifact_sha256, vec![sha_1]);
    assert_eq!(stored_receipt.outputs[2].artifact_sha256, vec![sha_doc]);
}

/// M11 Scenario 7: Post-commit lost acknowledgement + worker redelivery.
/// -> worker retries with same `(attempt_id, finalization_key)`, receives exact committed
/// `JobSnapshot` / receipt (does NOT call `fail_job`), conflicting redelivery payload is rejected,
/// and only ONE completion notification fires.
#[tokio::test]
async fn m11_s7_post_commit_lost_ack_redelivery_returns_exact_snapshot_rejects_conflicts_and_notifies_once(
) {
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) = create_test_project(app.clone(), "S7 Project").await;

    let job_id = create_generation_job(&state, &project_id, JobType::ImageGenerate).await;
    let claim = register_and_claim(
        &app,
        &state,
        "worker-s7",
        &[
            "image_generate",
            "gpu",
            if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            },
        ],
        &job_id,
    )
    .await;

    let (staged_0, sha_0) = stage_file(
        &project_path,
        &job_id,
        &claim.attempt_id,
        "worker-s7",
        "assets/images/gs_s7/img_0.png",
        &minimal_png_bytes(70),
    );
    let (staged_1, sha_1) = stage_file(
        &project_path,
        &job_id,
        &claim.attempt_id,
        "worker-s7",
        "assets/images/gs_s7/img_1.png",
        &minimal_png_bytes(71),
    );
    let receipt = unavailable_receipt_for(vec![
        (0, vec!["asset_s7_0".into()], vec![sha_0.clone()]),
        (1, vec!["asset_s7_1".into()], vec![sha_1.clone()]),
    ]);
    let terminal_body = json!({
        "status": "completed",
        "stage": "completed",
        "progress": 1.0,
        "message": "Generated 2 outputs.",
        "workerId": "worker-s7",
        ATTEMPT_ID_KEY: claim.attempt_id,
        ATTEMPT_TOKEN_KEY: claim.attempt_token,
        FINALIZATION_KEY_KEY: "fin-s7-stable",
        "executionClaimCapability": claim.capability,
        "executionReceipt": receipt,
        "result": {
            "generationSetId": "gs_s7",
            "expectedCount": 2,
            "assetWrites": [
                image_asset_write("asset_s7_0", 0, "assets/images/gs_s7/img_0.png", &staged_0),
                image_asset_write("asset_s7_1", 1, "assets/images/gs_s7/img_1.png", &staged_1),
            ]
        }
    });

    let mut events = state.events.subscribe();

    // First delivery succeeds server-side (imagine worker lost the HTTP response on the wire).
    let (s1, first_snap) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        terminal_body.clone(),
    )
    .await;
    assert_eq!(s1, StatusCode::OK, "{first_snap}");
    assert_eq!(
        first_snap["result"]["assetIds"],
        json!(["asset_s7_0", "asset_s7_1"])
    );

    // Worker redelivers the EXACT SAME payload with same `(attemptId, attemptToken, finalizationKey)`.
    let (s2, redelivered_snap) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        terminal_body.clone(),
    )
    .await;
    assert_eq!(s2, StatusCode::OK, "{redelivered_snap}");
    assert_eq!(redelivered_snap["id"], first_snap["id"]);
    assert_eq!(redelivered_snap["status"], "completed");
    assert_eq!(
        redelivered_snap["result"]["assetIds"],
        first_snap["result"]["assetIds"]
    );
    assert_eq!(
        redelivered_snap["result"]["assets"],
        first_snap["result"]["assets"]
    );

    // Conflicting redelivery (reordered artifact_ids) is rejected with 409 conflicting_finalization!
    let mut conflicting_order = terminal_body.clone();
    conflicting_order["result"]["assetWrites"] = json!([
        image_asset_write("asset_s7_1", 0, "assets/images/gs_s7/img_1.png", &staged_1),
        image_asset_write("asset_s7_0", 1, "assets/images/gs_s7/img_0.png", &staged_0),
    ]);
    let (s_conflict, conflict_body) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        conflicting_order,
    )
    .await;
    assert_eq!(s_conflict, StatusCode::CONFLICT, "{conflict_body}");
    assert_eq!(conflict_body["code"], "conflicting_finalization");

    // Conflicting redelivery (different status with same finalizationKey) is rejected with 409!
    let mut conflicting_status = terminal_body;
    conflicting_status["status"] = json!("failed");
    conflicting_status["stage"] = json!("failed");
    conflicting_status
        .as_object_mut()
        .unwrap()
        .remove("executionReceipt");
    let (s_status_conflict, status_conflict_body) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        conflicting_status,
    )
    .await;
    assert_eq!(
        s_status_conflict,
        StatusCode::CONFLICT,
        "{status_conflict_body}"
    );
    assert_eq!(status_conflict_body["code"], "conflicting_finalization");

    // Across initial commit + redelivery + rejected conflicts, ONLY ONE terminal job.updated fired!
    let emitted = drain_event_names(&mut events).await;
    assert_eq!(
        emitted
            .iter()
            .filter(|name| name.as_str() == "job.updated")
            .count(),
        1,
        "exactly one completion notification must fire across lost-ack redelivery: {emitted:?}"
    );
}

/// A worker's terminal commit times out (30 s) while promotion is still running, and hyper drops
/// the handler. The detached terminal-commit tail must still finish promotion + indexing exactly
/// once and emit one completion event; a redelivery that arrives while the tail runs joins it, and
/// one that arrives after it finished returns the committed snapshot without re-running anything.
#[tokio::test]
async fn terminal_commit_survives_client_disconnect_and_redelivery_joins_without_rerun() {
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) = create_test_project(app.clone(), "Disconnect Project").await;

    let job_id = create_generation_job(&state, &project_id, JobType::ImageGenerate).await;
    let claim = register_and_claim(
        &app,
        &state,
        "worker-dc",
        &[
            "image_generate",
            "gpu",
            if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            },
        ],
        &job_id,
    )
    .await;
    let (staged, sha) = stage_file(
        &project_path,
        &job_id,
        &claim.attempt_id,
        "worker-dc",
        "assets/images/gs_dc/img_0.png",
        &minimal_png_bytes(90),
    );
    let receipt = unavailable_receipt_for(vec![(0, vec!["asset_dc_0".into()], vec![sha])]);
    let terminal_body = json!({
        "status": "completed",
        "stage": "completed",
        "progress": 1.0,
        "message": "Generated 1 output.",
        "workerId": "worker-dc",
        ATTEMPT_ID_KEY: claim.attempt_id,
        ATTEMPT_TOKEN_KEY: claim.attempt_token,
        FINALIZATION_KEY_KEY: "fin-dc-stable",
        "executionClaimCapability": claim.capability,
        "executionReceipt": receipt,
        "result": {
            "generationSetId": "gs_dc",
            "expectedCount": 1,
            "assetWrites": [image_asset_write(
                "asset_dc_0",
                0,
                "assets/images/gs_dc/img_0.png",
                &staged,
            )],
        }
    });
    let progress_uri = format!("/api/v1/jobs/{job_id}/progress");
    let mut events = state.events.subscribe();

    // Park the side-effect drain mid-way, then drop the reporting request (the client timed out).
    let pause = std::sync::Arc::new(tokio::sync::Barrier::new(2));
    *state.test_hooks.terminal_side_effects_pause_once.lock() = Some(pause.clone());
    let first = tokio::spawn({
        let (app, uri, body) = (app.clone(), progress_uri.clone(), terminal_body.clone());
        async move { request(app, "POST", &uri, body).await }
    });
    tokio::time::timeout(std::time::Duration::from_secs(30), pause.wait())
        .await
        .expect("terminal side effects reached the mid-drain pause");
    first.abort();
    assert!(
        first.await.unwrap_err().is_cancelled(),
        "the reporting request was dropped mid-side-effect"
    );
    assert!(
        state.terminal_commit_tails.lock().contains_key(&job_id),
        "the terminal-commit tail outlives the dropped request"
    );
    assert!(state.jobs_store.completion_event_pending(&job_id).unwrap());
    assert!(
        !project_path.join("assets/images/gs_dc/img_0.png").exists(),
        "promotion has not run yet"
    );

    // The worker redelivers while the tail is still parked: it joins the running tail.
    let redelivery = tokio::spawn({
        let (app, uri, body) = (app.clone(), progress_uri.clone(), terminal_body.clone());
        async move { request(app, "POST", &uri, body).await }
    });
    for _ in 0..64 {
        tokio::task::yield_now().await;
    }
    pause.wait().await;
    let (joined_status, joined_snapshot) =
        tokio::time::timeout(std::time::Duration::from_secs(30), redelivery)
            .await
            .expect("joined redelivery finished")
            .unwrap();
    assert_eq!(joined_status, StatusCode::OK, "{joined_snapshot}");
    assert_eq!(joined_snapshot["status"], "completed");
    assert_eq!(joined_snapshot["result"]["assetIds"], json!(["asset_dc_0"]));
    assert!(joined_snapshot["result"].get("assetWrites").is_none());

    assert!(project_path.join("assets/images/gs_dc/img_0.png").exists());
    assert_eq!(project_db_asset_count(&state, &project_id), 1);
    assert!(!state.jobs_store.completion_event_pending(&job_id).unwrap());
    assert!(!state.terminal_commit_tails.lock().contains_key(&job_id));

    // A later redelivery returns the committed snapshot and runs nothing again.
    let (late_status, late_snapshot) =
        request(app.clone(), "POST", &progress_uri, terminal_body).await;
    assert_eq!(late_status, StatusCode::OK, "{late_snapshot}");
    assert_eq!(late_snapshot["result"], joined_snapshot["result"]);

    assert_eq!(
        state
            .test_hooks
            .terminal_side_effect_runs
            .lock()
            .get(&job_id)
            .copied(),
        Some(1),
        "promotion ran exactly once across the dropped commit and both redeliveries"
    );
    assert_eq!(project_db_asset_count(&state, &project_id), 1);
    let emitted = drain_event_names(&mut events).await;
    assert_eq!(
        emitted
            .iter()
            .filter(|name| name.as_str() == "job.updated")
            .count(),
        1,
        "exactly one completion notification across the dropped commit and redeliveries: {emitted:?}"
    );
}

/// SW-7481: terminal acceptance commits `completed` before the terminal-commit tail promotes the
/// job's assets into its result. A poller of `GET /api/v1/jobs/:id` must not see `completed`
/// until the result carries its assets: in that window the job reads as `running` at stage
/// `saving`, and once the tail finishes it reads `completed` with its asset file path.
#[tokio::test]
async fn get_job_reports_completed_only_once_its_assets_are_published() {
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) = create_test_project(app.clone(), "Poll Order Project").await;

    let job_id = create_generation_job(&state, &project_id, JobType::ImageGenerate).await;
    let claim = register_and_claim(
        &app,
        &state,
        "worker-poll",
        &[
            "image_generate",
            "gpu",
            if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            },
        ],
        &job_id,
    )
    .await;
    let (staged, sha) = stage_file(
        &project_path,
        &job_id,
        &claim.attempt_id,
        "worker-poll",
        "assets/images/gs_poll/img_0.png",
        &minimal_png_bytes(91),
    );
    let receipt = unavailable_receipt_for(vec![(0, vec!["asset_poll_0".into()], vec![sha])]);
    let terminal_body = json!({
        "status": "completed",
        "stage": "completed",
        "progress": 1.0,
        "message": "Generated 1 output.",
        "workerId": "worker-poll",
        ATTEMPT_ID_KEY: claim.attempt_id,
        ATTEMPT_TOKEN_KEY: claim.attempt_token,
        FINALIZATION_KEY_KEY: "fin-poll",
        "executionClaimCapability": claim.capability,
        "executionReceipt": receipt,
        "result": {
            "generationSetId": "gs_poll",
            "expectedCount": 1,
            "assetWrites": [image_asset_write(
                "asset_poll_0",
                0,
                "assets/images/gs_poll/img_0.png",
                &staged,
            )],
        }
    });
    let progress_uri = format!("/api/v1/jobs/{job_id}/progress");
    let job_uri = format!("/api/v1/jobs/{job_id}");

    let after_accept = std::sync::Arc::new(tokio::sync::Barrier::new(2));
    *state.test_hooks.progress_after_accept_once.lock() = Some(after_accept.clone());
    let timeout = std::time::Duration::from_secs(30);
    let committing = tokio::spawn({
        let (app, uri, body) = (app.clone(), progress_uri.clone(), terminal_body);
        async move { request(app, "POST", &uri, body).await }
    });
    tokio::time::timeout(timeout, after_accept.wait())
        .await
        .expect("terminal request paused after its acceptance commit");

    // The row is committed `completed`, but its assets are not in the result yet.
    let stored = state.jobs_store.get_job(&job_id).unwrap();
    assert_eq!(stored.status, JobStatus::Completed);
    assert!(stored.result.get("assets").is_none(), "{:?}", stored.result);
    let (status, polled) = request(app.clone(), "GET", &job_uri, Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{polled}");
    assert_eq!(polled["status"], "running", "{polled}");
    assert_eq!(polled["stage"], "saving", "{polled}");
    assert!(polled["completedAt"].is_null(), "{polled}");

    after_accept.wait().await;
    let (status, snapshot) = tokio::time::timeout(timeout, committing)
        .await
        .expect("terminal request finished")
        .unwrap();
    assert_eq!(status, StatusCode::OK, "{snapshot}");

    let (status, polled) = request(app.clone(), "GET", &job_uri, Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{polled}");
    assert_eq!(polled["status"], "completed", "{polled}");
    assert!(polled["completedAt"].is_string(), "{polled}");
    assert!(
        polled["result"]["assets"][0]["file"]["path"].is_string(),
        "the completed snapshot carries its asset file path: {polled}"
    );
}

/// A redelivery can register the terminal-commit tail before the request that actually committed
/// the transition resumes from its CAS. The committing request then joins a tail registered with
/// the redelivery's obligations (`applied == false`, no status change); its own `job.updated` and
/// queue refresh must still be published, exactly once.
#[tokio::test]
async fn committing_request_joining_a_redelivery_registered_tail_keeps_its_publications() {
    let (_temp, app, state) = setup_app();
    let (project_id, _project_path) = create_test_project(app.clone(), "Join Order Project").await;

    let job_id = create_generation_job(&state, &project_id, JobType::ImageGenerate).await;
    let claim = register_and_claim(
        &app,
        &state,
        "worker-join",
        &[
            "image_generate",
            "gpu",
            if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            },
        ],
        &job_id,
    )
    .await;
    // A failed generation job is not deferred: its publications are the requests' obligations,
    // not the durable completion-event claim.
    let terminal_body = json!({
        "status": "failed",
        "stage": "failed",
        "progress": 1.0,
        "message": "Decode failed.",
        "error": "injected decode failure",
        "workerId": "worker-join",
        ATTEMPT_ID_KEY: claim.attempt_id,
        ATTEMPT_TOKEN_KEY: claim.attempt_token,
        FINALIZATION_KEY_KEY: "fin-join",
        "executionClaimCapability": claim.capability,
    });
    let progress_uri = format!("/api/v1/jobs/{job_id}/progress");
    let mut events = state.events.subscribe();

    let after_accept = std::sync::Arc::new(tokio::sync::Barrier::new(2));
    let tail_pause = std::sync::Arc::new(tokio::sync::Barrier::new(2));
    *state.test_hooks.progress_after_accept_once.lock() = Some(after_accept.clone());
    *state.test_hooks.terminal_side_effects_pause_once.lock() = Some(tail_pause.clone());
    let timeout = std::time::Duration::from_secs(30);

    // The committing request wins the CAS, then stalls before reaching the tail registry.
    let committing = tokio::spawn({
        let (app, uri, body) = (app.clone(), progress_uri.clone(), terminal_body.clone());
        async move { request(app, "POST", &uri, body).await }
    });
    tokio::time::timeout(timeout, after_accept.wait())
        .await
        .expect("committing request paused after its CAS");
    assert_eq!(
        state.jobs_store.get_job(&job_id).unwrap().status,
        JobStatus::Failed
    );

    // The redelivery sees the committed row (`applied == false`) and registers the tail first.
    let redelivery = tokio::spawn({
        let (app, uri, body) = (app.clone(), progress_uri.clone(), terminal_body.clone());
        async move { request(app, "POST", &uri, body).await }
    });
    tokio::time::timeout(timeout, tail_pause.wait())
        .await
        .expect("redelivery-registered tail reached its side effects");
    assert!(state.terminal_commit_tails.lock().contains_key(&job_id));

    // Now the committing request resumes and joins that tail.
    after_accept.wait().await;
    for _ in 0..64 {
        tokio::task::yield_now().await;
    }
    tail_pause.wait().await;

    for handle in [committing, redelivery] {
        let (status, snapshot) = tokio::time::timeout(timeout, handle)
            .await
            .expect("terminal request finished")
            .unwrap();
        assert_eq!(status, StatusCode::OK, "{snapshot}");
        assert_eq!(snapshot["status"], "failed");
    }
    assert_eq!(
        state
            .test_hooks
            .terminal_side_effect_runs
            .lock()
            .get(&job_id)
            .copied(),
        Some(1)
    );

    let emitted = drain_event_names(&mut events).await;
    assert_eq!(
        emitted
            .iter()
            .filter(|name| name.as_str() == "job.updated")
            .count(),
        1,
        "the committing request's terminal job.updated fires exactly once: {emitted:?}"
    );
    assert!(
        emitted.iter().any(|name| name.as_str() == "queue.updated"),
        "the committing request's status change refreshes the queue: {emitted:?}"
    );
}

/// Startup orphan staging reclamation removes abandoned directories while preserving active and
/// pending-promotion attempts.
#[tokio::test]
async fn m11_startup_orphan_staging_reclamation_preserves_live_and_pending_attempts() {
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) = create_test_project(app.clone(), "Orphan Sweep Project").await;

    // 1. Pending-promotion terminal attempt (side effects pending -> must be preserved).
    // Run this first so its terminal commit releases the shared GPU slot before claiming the
    // live active attempt below.
    let pending_job_id = create_generation_job(&state, &project_id, JobType::ImageGenerate).await;
    let pending_claim = register_and_claim(
        &app,
        &state,
        "worker-orphan-pending",
        &[
            "image_generate",
            "gpu",
            if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            },
        ],
        &pending_job_id,
    )
    .await;
    let (pending_staged, pending_sha) = stage_file(
        &project_path,
        &pending_job_id,
        &pending_claim.attempt_id,
        "worker-orphan-pending",
        "assets/images/gs_pending/pending.png",
        &minimal_png_bytes(82),
    );
    let pending_receipt = unavailable_receipt_for(vec![(
        0,
        vec!["asset_orphan_pending".into()],
        vec![pending_sha],
    )]);
    *state.test_hooks.progress_side_effects_fail_once.lock() = true;
    let (pending_status, pending_err) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{pending_job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Committed pending side effects.",
            "workerId": "worker-orphan-pending",
            ATTEMPT_ID_KEY: pending_claim.attempt_id,
            ATTEMPT_TOKEN_KEY: pending_claim.attempt_token,
            FINALIZATION_KEY_KEY: "fin-orphan-pending",
            "executionClaimCapability": pending_claim.capability,
            "executionReceipt": pending_receipt,
            "result": {
                "generationSetId": "gs_pending",
                "expectedCount": 1,
                "assetWrites": [image_asset_write(
                    "asset_orphan_pending",
                    0,
                    "assets/images/gs_pending/pending.png",
                    &pending_staged,
                )],
            }
        }),
    )
    .await;
    assert_eq!(
        pending_status,
        StatusCode::INTERNAL_SERVER_ERROR,
        "{pending_err}"
    );

    // 2. Live active attempt (must be preserved).
    let live_job_id = create_generation_job(&state, &project_id, JobType::ImageGenerate).await;
    let live_claim = register_and_claim(
        &app,
        &state,
        "worker-orphan-live",
        &[
            "image_generate",
            "gpu",
            if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            },
        ],
        &live_job_id,
    )
    .await;
    let (live_staged, _) = stage_file(
        &project_path,
        &live_job_id,
        &live_claim.attempt_id,
        "worker-orphan-live",
        "assets/images/gs_live/live.png",
        &minimal_png_bytes(80),
    );

    // 3. Orphaned attempt dir for a nonexistent/abandoned job (must be reclaimed).
    let (orphan_staged, _) = stage_file(
        &project_path,
        "job_crashed_orphan",
        "att_dead_1234",
        "worker-crashed",
        "assets/images/gs_dead/dead.png",
        &minimal_png_bytes(81),
    );

    // Verify point-in-time DB liveness check matches expected live/pending/orphan status.
    assert!(state
        .jobs_store
        .is_attempt_staging_live(&live_job_id, &live_claim.attempt_id)
        .unwrap());
    assert!(state
        .jobs_store
        .is_attempt_staging_live(&pending_job_id, &pending_claim.attempt_id)
        .unwrap());
    assert!(!state
        .jobs_store
        .is_attempt_staging_live("job_crashed_orphan", "att_dead_1234")
        .unwrap());

    let reclaimed = crate::jobs::reclaim_orphaned_attempt_staging_once(&state)
        .await
        .unwrap();
    assert_eq!(reclaimed, 1);
    assert!(!project_path.join(&orphan_staged).exists());
    assert!(project_path.join(&live_staged).is_file());
    assert!(project_path.join(&pending_staged).is_file());
}

/// Regression test: HTTP `/api/v1/jobs/{id}/progress` MUST reject requests that omit
/// `attemptId` / `attemptToken` with HTTP 409 `attempt_superseded` whenever the job holds an
/// active server-minted `attempt_token` (both non-terminal and terminal updates).
#[tokio::test]
async fn attempt_progress_rejects_omitted_attempt_credentials_on_non_terminal_and_terminal_updates()
{
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) =
        create_test_project(app.clone(), "Auth Progress Project").await;

    let job_id = create_generation_job(&state, &project_id, JobType::ImageGenerate).await;
    let claim = register_and_claim(
        &app,
        &state,
        "worker-auth-check",
        &[
            "image_generate",
            "gpu",
            if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            },
        ],
        &job_id,
    )
    .await;

    // Non-terminal update omitting both attemptId and attemptToken -> 409 attempt_superseded.
    let (non_term_status, non_term_body) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "running",
            "stage": "generating",
            "progress": 0.4,
            "message": "Unauthenticated running update.",
            "workerId": "worker-auth-check",
        }),
    )
    .await;
    assert_eq!(non_term_status, StatusCode::CONFLICT, "{non_term_body}");
    assert_eq!(non_term_body["code"], "attempt_superseded");

    // Non-terminal update omitting only attemptToken -> 409 attempt_superseded.
    let (partial_status, partial_body) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "running",
            "stage": "generating",
            "progress": 0.5,
            "message": "Missing attemptToken.",
            "workerId": "worker-auth-check",
            ATTEMPT_ID_KEY: claim.attempt_id,
        }),
    )
    .await;
    assert_eq!(partial_status, StatusCode::CONFLICT, "{partial_body}");
    assert_eq!(partial_body["code"], "attempt_superseded");

    let (staged_0, sha_0) = stage_file(
        &project_path,
        &job_id,
        &claim.attempt_id,
        "worker-auth-check",
        "assets/images/gs_auth/img_0.png",
        &minimal_png_bytes(90),
    );
    let receipt = unavailable_receipt_for(vec![(0, vec!["asset_auth_0".into()], vec![sha_0])]);

    // Terminal completion omitting both attemptId and attemptToken -> 409 attempt_superseded,
    // zero public artifacts, zero DB rows, job remains non-terminal.
    let (term_status, term_body) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Unauthenticated completion.",
            "workerId": "worker-auth-check",
            FINALIZATION_KEY_KEY: "fin-auth-0",
            "executionClaimCapability": claim.capability,
            "executionReceipt": receipt,
            "result": {
                "generationSetId": "gs_auth",
                "expectedCount": 1,
                "assetWrites": [image_asset_write(
                    "asset_auth_0",
                    0,
                    "assets/images/gs_auth/img_0.png",
                    &staged_0,
                )],
            }
        }),
    )
    .await;
    assert_eq!(term_status, StatusCode::CONFLICT, "{term_body}");
    assert_eq!(term_body["code"], "attempt_superseded");
    assert_eq!(count_public_files(&project_path), 0);
    assert_eq!(project_db_asset_count(&state, &project_id), 0);
    assert_eq!(
        state.jobs_store.get_job(&job_id).unwrap().status,
        JobStatus::Preparing
    );

    // Supplying matching attemptId + attemptToken succeeds and promotes atomically.
    let (ok_status, ok_body) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Authenticated completion.",
            "workerId": "worker-auth-check",
            ATTEMPT_ID_KEY: claim.attempt_id,
            ATTEMPT_TOKEN_KEY: claim.attempt_token,
            FINALIZATION_KEY_KEY: "fin-auth-0",
            "executionClaimCapability": claim.capability,
            "executionReceipt": receipt,
            "result": {
                "generationSetId": "gs_auth",
                "expectedCount": 1,
                "assetWrites": [image_asset_write(
                    "asset_auth_0",
                    0,
                    "assets/images/gs_auth/img_0.png",
                    &staged_0,
                )],
            }
        }),
    )
    .await;
    assert_eq!(ok_status, StatusCode::OK, "{ok_body}");
    assert_eq!(ok_body["result"]["assetIds"], json!(["asset_auth_0"]));
    assert_eq!(project_db_asset_count(&state, &project_id), 1);
}

/// Regression test: HTTP terminal redelivery MUST reject with 409 `conflicting_finalization` when
/// `finalizationKey` is omitted, `result` is omitted, `mediaPath`/`generationSetId` is mutated
/// despite matching `assetIds`, or `executionReceipt` presence mismatches the committed row.
#[tokio::test]
async fn m11_s7_redelivery_rejects_omitted_key_omitted_result_mutated_paths_and_receipt_mismatch() {
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) =
        create_test_project(app.clone(), "Strict Redelivery Project").await;
    let caps = &[
        "image_generate",
        "gpu",
        if cfg!(target_os = "macos") {
            "mlx"
        } else {
            "candle"
        },
    ];

    // Part A: Completed job committed WITH executionReceipt + result + finalizationKey.
    let job_id = create_generation_job(&state, &project_id, JobType::ImageGenerate).await;
    let claim = register_and_claim(&app, &state, "worker-strict-ok", caps, &job_id).await;
    let (staged_0, sha_0) = stage_file(
        &project_path,
        &job_id,
        &claim.attempt_id,
        "worker-strict-ok",
        "assets/images/gs_strict/img_0.png",
        &minimal_png_bytes(91),
    );
    let receipt = unavailable_receipt_for(vec![(0, vec!["asset_strict_0".into()], vec![sha_0])]);
    let committed_body = json!({
        "status": "completed",
        "stage": "completed",
        "progress": 1.0,
        "message": "Done.",
        "workerId": "worker-strict-ok",
        ATTEMPT_ID_KEY: claim.attempt_id,
        ATTEMPT_TOKEN_KEY: claim.attempt_token,
        FINALIZATION_KEY_KEY: "fin-strict-ok",
        "executionClaimCapability": claim.capability,
        "executionReceipt": receipt,
        "result": {
            "generationSetId": "gs_strict",
            "expectedCount": 1,
            "assetWrites": [image_asset_write(
                "asset_strict_0",
                0,
                "assets/images/gs_strict/img_0.png",
                &staged_0,
            )],
        }
    });

    let (s_init, init_snap) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        committed_body.clone(),
    )
    .await;
    assert_eq!(s_init, StatusCode::OK, "{init_snap}");

    // Exact redelivery still succeeds even though `jobs.result_json` was rewritten post-commit.
    let (s_retry, retry_snap) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        committed_body.clone(),
    )
    .await;
    assert_eq!(s_retry, StatusCode::OK, "{retry_snap}");

    // 1. Omitted finalizationKey -> 409 conflicting_finalization.
    let mut no_key = committed_body.clone();
    no_key.as_object_mut().unwrap().remove(FINALIZATION_KEY_KEY);
    let (s_no_key, b_no_key) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        no_key,
    )
    .await;
    assert_eq!(s_no_key, StatusCode::CONFLICT, "{b_no_key}");
    assert_eq!(b_no_key["code"], "conflicting_finalization");

    // 2. Omitted result -> 409 conflicting_finalization.
    let mut no_result = committed_body.clone();
    no_result.as_object_mut().unwrap().remove("result");
    let (s_no_result, b_no_result) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        no_result,
    )
    .await;
    assert_eq!(s_no_result, StatusCode::CONFLICT, "{b_no_result}");
    assert_eq!(b_no_result["code"], "conflicting_finalization");

    // 3. Altered mediaPath with IDENTICAL assetId -> 409 conflicting_finalization.
    let mut altered_path = committed_body.clone();
    altered_path["result"]["assetWrites"][0]["mediaPath"] =
        json!("assets/images/gs_strict/tampered.png");
    let (s_altered_path, b_altered_path) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        altered_path,
    )
    .await;
    assert_eq!(s_altered_path, StatusCode::CONFLICT, "{b_altered_path}");
    assert_eq!(b_altered_path["code"], "conflicting_finalization");

    // 4. Omitted executionReceipt when committed WITH one -> 409 conflicting_finalization.
    let mut no_receipt = committed_body.clone();
    no_receipt
        .as_object_mut()
        .unwrap()
        .remove("executionReceipt");
    let (s_no_receipt, b_no_receipt) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        no_receipt,
    )
    .await;
    assert_eq!(s_no_receipt, StatusCode::CONFLICT, "{b_no_receipt}");
    assert_eq!(b_no_receipt["code"], "conflicting_finalization");

    // Part B: Failed job committed WITHOUT executionReceipt.
    let fail_job_id = create_generation_job(&state, &project_id, JobType::ImageGenerate).await;
    let fail_claim =
        register_and_claim(&app, &state, "worker-strict-fail", caps, &fail_job_id).await;
    let failed_body = json!({
        "status": "failed",
        "stage": "failed",
        "progress": 1.0,
        "message": "Generation failed.",
        "error": "oom",
        "workerId": "worker-strict-fail",
        ATTEMPT_ID_KEY: fail_claim.attempt_id,
        ATTEMPT_TOKEN_KEY: fail_claim.attempt_token,
        FINALIZATION_KEY_KEY: "fin-strict-fail",
        "executionClaimCapability": fail_claim.capability,
    });
    let (s_fail, b_fail) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{fail_job_id}/progress"),
        failed_body.clone(),
    )
    .await;
    assert_eq!(s_fail, StatusCode::OK, "{b_fail}");

    // Exact failed redelivery succeeds.
    let (s_fail_retry, b_fail_retry) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{fail_job_id}/progress"),
        failed_body.clone(),
    )
    .await;
    assert_eq!(s_fail_retry, StatusCode::OK, "{b_fail_retry}");

    // Failed redelivery omitting finalizationKey -> 409 conflicting_finalization.
    let mut fail_no_key = failed_body.clone();
    fail_no_key
        .as_object_mut()
        .unwrap()
        .remove(FINALIZATION_KEY_KEY);
    let (s_fail_no_key, b_fail_no_key) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{fail_job_id}/progress"),
        fail_no_key,
    )
    .await;
    assert_eq!(s_fail_no_key, StatusCode::CONFLICT, "{b_fail_no_key}");
    assert_eq!(b_fail_no_key["code"], "conflicting_finalization");

    // Failed redelivery adding unexpected executionReceipt -> 409 conflicting_finalization.
    let mut fail_extra_receipt = failed_body;
    fail_extra_receipt["executionReceipt"] = json!(receipt);
    let (s_extra_receipt, b_extra_receipt) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{fail_job_id}/progress"),
        fail_extra_receipt,
    )
    .await;
    assert_eq!(s_extra_receipt, StatusCode::CONFLICT, "{b_extra_receipt}");
    assert_eq!(b_extra_receipt["code"], "conflicting_finalization");
}

/// Codex Round 2 P1 Security (`#discussion_r4814866562`):
/// Attempt staging promotion must enforce a strict generated-output target allowlist so a buggy or
/// compromised worker cannot overwrite `project.db`, `project.json`, or `generation-sets/...` via
/// `mediaPath` or `stagedCompanions[].targetPath`, and a bad companion must never partially promote
/// a valid primary asset.
#[tokio::test]
async fn m11_security_staged_promotion_rejects_project_metadata_targets_and_leaves_db_untouched() {
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) =
        create_test_project(app.clone(), "Security Target Project").await;
    let project_db_path = project_path.join("project.db");
    let project_json_path = project_path.join("project.json");
    let original_db = std::fs::read(&project_db_path).expect("project.db exists");
    let original_json = std::fs::read(&project_json_path).expect("project.json exists");

    let job_id = create_generation_job(&state, &project_id, JobType::ImageGenerate).await;
    let caps = &[
        "image_generate",
        "gpu",
        if cfg!(target_os = "macos") {
            "mlx"
        } else {
            "candle"
        },
    ];
    let claim = register_and_claim(&app, &state, "worker-sec-target", caps, &job_id).await;

    let (staged_good, good_sha) = stage_file(
        &project_path,
        &job_id,
        &claim.attempt_id,
        "worker-sec-target",
        "assets/images/gs_sec/img_0.png",
        &minimal_png_bytes(55),
    );
    let (staged_evil, evil_sha) = stage_file(
        &project_path,
        &job_id,
        &claim.attempt_id,
        "worker-sec-target",
        "assets/images/gs_sec/payload.png",
        b"NOT-A-VALID-SQLITE-HEADER-OVERWRITE",
    );

    // 1. Malicious `mediaPath: "project.db"` is rejected with 400 Bad Request before SQLite commit.
    let evil_media_receipt =
        unavailable_receipt_for(vec![(0, vec!["asset_evil".into()], vec![evil_sha.clone()])]);
    let (s_db, b_db) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Done.",
            "workerId": "worker-sec-target",
            ATTEMPT_ID_KEY: claim.attempt_id,
            ATTEMPT_TOKEN_KEY: claim.attempt_token,
            FINALIZATION_KEY_KEY: "fin-sec-db",
            "executionClaimCapability": claim.capability,
            "executionReceipt": evil_media_receipt,
            "result": {
                "assetWrites": [image_asset_write("asset_evil", 0, "project.db", &staged_evil)],
            },
        }),
    )
    .await;
    assert_eq!(s_db, StatusCode::BAD_REQUEST, "{b_db}");
    assert_eq!(std::fs::read(&project_db_path).unwrap(), original_db);
    assert_eq!(count_public_files(&project_path), 0);

    // 2. Malicious `mediaPath: "project.json"` is also rejected with 400 Bad Request.
    let (s_json, b_json) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Done.",
            "workerId": "worker-sec-target",
            ATTEMPT_ID_KEY: claim.attempt_id,
            ATTEMPT_TOKEN_KEY: claim.attempt_token,
            FINALIZATION_KEY_KEY: "fin-sec-json",
            "executionClaimCapability": claim.capability,
            "executionReceipt": evil_media_receipt,
            "result": {
                "assetWrites": [image_asset_write("asset_evil", 0, "project.json", &staged_evil)],
            },
        }),
    )
    .await;
    assert_eq!(s_json, StatusCode::BAD_REQUEST, "{b_json}");
    assert_eq!(std::fs::read(&project_json_path).unwrap(), original_json);
    assert_eq!(count_public_files(&project_path), 0);

    // 3. Valid primary paired with malicious `stagedCompanions[].targetPath: "project.db"` is
    // rejected with 400 Bad Request, leaving BOTH `project.db` AND public `assets/` untouched.
    let mut good_with_evil_companion = image_asset_write(
        "asset_good",
        0,
        "assets/images/gs_sec/img_0.png",
        &staged_good,
    );
    good_with_evil_companion[STAGED_COMPANIONS_KEY] = json!([StagedCompanionFile {
        staged_path: staged_evil.clone(),
        target_path: "project.db".to_owned(),
    }]);
    let good_receipt =
        unavailable_receipt_for(vec![(0, vec!["asset_good".into()], vec![good_sha])]);
    let (s_comp, b_comp) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Done.",
            "workerId": "worker-sec-target",
            ATTEMPT_ID_KEY: claim.attempt_id,
            ATTEMPT_TOKEN_KEY: claim.attempt_token,
            FINALIZATION_KEY_KEY: "fin-sec-comp",
            "executionClaimCapability": claim.capability,
            "executionReceipt": good_receipt,
            "result": {
                "assetWrites": [good_with_evil_companion],
            },
        }),
    )
    .await;
    assert_eq!(s_comp, StatusCode::BAD_REQUEST, "{b_comp}");
    assert_eq!(std::fs::read(&project_db_path).unwrap(), original_db);
    assert_eq!(std::fs::read(&project_json_path).unwrap(), original_json);
    assert_eq!(
        count_public_files(&project_path),
        0,
        "valid primary must not be partially promoted when companion targetPath is rejected"
    );
    assert_eq!(project_db_asset_count(&state, &project_id), 0);
}

/// SW-7062 / M11 end-to-end fault-injection & redelivery matrix for staged video clips with
/// companion `.poster.jpg` files over the real Axum router, SQLite `JobsStore`, `ProjectStore`,
/// and SSE event bus:
/// 1. Last-write / pre-commit failure (missing staged `.poster.jpg` companion) -> 400 non-publish.
/// 2. Canceled video attempt (`409 cancel_requested`) -> non-publication, 0 public files/DB rows.
/// 3. Superseded attempt (`409 attempt_superseded`) vs winning attempt -> losing attempt rejected;
///    winning attempt promotes both `.mp4` and `.poster.jpg`, indexes 1 clean video row, emits SSE.
/// 4. Post-commit lost-ack redelivery with identical `(attemptId, attemptToken, finalizationKey)`
///    -> idempotent 200 replay with 0 duplicate DB rows and 0 duplicate SSE notifications.
#[tokio::test]
async fn m11_sw7062_video_clip_with_poster_companion_fault_cancel_supersede_and_redelivery() {
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) = create_test_project(app.clone(), "SW7062 Video M11").await;
    let caps = [
        "video_generate",
        "gpu",
        if cfg!(target_os = "macos") {
            "mlx"
        } else {
            "candle"
        },
    ];

    let make_video_fact = |asset_id: &str,
                           media_rel: &str,
                           staged_media_rel: &str,
                           poster_rel: &str,
                           staged_poster_rel: &str| {
        json!({
            "assetId": asset_id,
            "type": "video",
            "displayName": "Video Clip",
            "createdAt": "2026-12-06T00:00:00Z",
            "mimeType": "video/mp4",
            "mediaPath": media_rel,
            STAGED_MEDIA_PATH_KEY: staged_media_rel,
            STAGED_COMPANIONS_KEY: [StagedCompanionFile {
                staged_path: staged_poster_rel.to_owned(),
                target_path: poster_rel.to_owned(),
            }],
            "width": 320,
            "height": 240,
            "fps": 16,
            "durationSec": 2.0,
            "model": "wan_2_2",
            "mode": "text_to_video",
            "prompt": "sunlit workshop pan",
        })
    };

    // --- Case 1: Pre-commit / last-write failure (missing staged `.poster.jpg` companion) ---
    let job_missing_comp = create_generation_job(&state, &project_id, JobType::VideoGenerate).await;
    let claim_missing =
        register_and_claim(&app, &state, "worker-vid-fail", &caps, &job_missing_comp).await;
    let media_rel = "assets/videos/gs_vid_fail/clip.mp4";
    let poster_rel = "assets/videos/gs_vid_fail/clip.poster.jpg";
    let (staged_mp4, mp4_sha) = stage_file(
        &project_path,
        &job_missing_comp,
        &claim_missing.attempt_id,
        "worker-vid-fail",
        media_rel,
        b"ftypmp4-mock-video-bytes",
    );
    let missing_poster_staged =
        staged_relative_path(&job_missing_comp, &claim_missing.attempt_id, poster_rel).unwrap();
    let receipt_fail = unavailable_receipt_for(vec![(0, vec!["vid_fail".into()], vec![mp4_sha])]);
    let (s_fail, b_fail) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_missing_comp}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Generated video.",
            "workerId": "worker-vid-fail",
            ATTEMPT_ID_KEY: claim_missing.attempt_id,
            ATTEMPT_TOKEN_KEY: claim_missing.attempt_token,
            FINALIZATION_KEY_KEY: "fin-vid-missing-poster",
            "executionClaimCapability": claim_missing.capability,
            "executionReceipt": receipt_fail,
            "result": {
                "assetWrites": [make_video_fact(
                    "vid_fail",
                    media_rel,
                    &staged_mp4,
                    poster_rel,
                    &missing_poster_staged,
                )],
            },
        }),
    )
    .await;
    assert_eq!(s_fail, StatusCode::INTERNAL_SERVER_ERROR, "{b_fail}");
    cleanup_attempt_staging(&project_path, &job_missing_comp, &claim_missing.attempt_id).unwrap();
    assert_eq!(
        count_public_files(&project_path),
        0,
        "missing staged .poster.jpg companion must never partially promote primary .mp4"
    );
    assert_eq!(project_db_asset_count(&state, &project_id), 0);

    // --- Case 2: Canceled video attempt (`409 cancel_requested`) -> non-publication ---
    let job_cancel = create_generation_job(&state, &project_id, JobType::VideoGenerate).await;
    let claim_cancel =
        register_and_claim(&app, &state, "worker-vid-cancel", &caps, &job_cancel).await;
    let (staged_c_mp4, c_sha) = stage_file(
        &project_path,
        &job_cancel,
        &claim_cancel.attempt_id,
        "worker-vid-cancel",
        "assets/videos/gs_vid_cancel/clip.mp4",
        b"canceled-video",
    );
    let (staged_c_poster, _) = stage_file(
        &project_path,
        &job_cancel,
        &claim_cancel.attempt_id,
        "worker-vid-cancel",
        "assets/videos/gs_vid_cancel/clip.poster.jpg",
        &minimal_png_bytes(11),
    );
    let (s_req_cancel, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_cancel}/cancel"),
        Value::Null,
    )
    .await;
    assert_eq!(s_req_cancel, StatusCode::OK);
    let receipt_cancel = unavailable_receipt_for(vec![(0, vec!["vid_cancel".into()], vec![c_sha])]);
    let (s_c_commit, b_c_commit) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_cancel}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Generated video.",
            "workerId": "worker-vid-cancel",
            ATTEMPT_ID_KEY: claim_cancel.attempt_id,
            ATTEMPT_TOKEN_KEY: claim_cancel.attempt_token,
            FINALIZATION_KEY_KEY: "fin-vid-cancel",
            "executionClaimCapability": claim_cancel.capability,
            "executionReceipt": receipt_cancel,
            "result": {
                "assetWrites": [make_video_fact(
                    "vid_cancel",
                    "assets/videos/gs_vid_cancel/clip.mp4",
                    &staged_c_mp4,
                    "assets/videos/gs_vid_cancel/clip.poster.jpg",
                    &staged_c_poster,
                )],
            },
        }),
    )
    .await;
    assert_eq!(s_c_commit, StatusCode::CONFLICT, "{b_c_commit}");
    assert_eq!(b_c_commit["code"], "attempt_superseded", "{b_c_commit}");
    assert_eq!(
        b_c_commit["context"]["reason"], "cancel_requested",
        "{b_c_commit}"
    );
    cleanup_attempt_staging(&project_path, &job_cancel, &claim_cancel.attempt_id).unwrap();
    // Worker acknowledges the cancel barrier with terminal Canceled (no assetWrites).
    let (s_c_ack, b_c_ack) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_cancel}/progress"),
        json!({
            "status": "canceled",
            "stage": "canceled",
            "progress": 1.0,
            "message": "Video generation canceled.",
            "workerId": "worker-vid-cancel",
            ATTEMPT_ID_KEY: claim_cancel.attempt_id,
            ATTEMPT_TOKEN_KEY: claim_cancel.attempt_token,
            FINALIZATION_KEY_KEY: "fin-vid-cancel-ack",
            "executionClaimCapability": claim_cancel.capability,
        }),
    )
    .await;
    assert_eq!(s_c_ack, StatusCode::OK, "{b_c_ack}");
    assert_eq!(b_c_ack["status"], "canceled");
    assert_eq!(count_public_files(&project_path), 0);
    assert_eq!(project_db_asset_count(&state, &project_id), 0);

    // --- Case 3 & 4: Superseded attempt rejected (409), winning attempt commits + promotes
    //     both `.mp4` and `.poster.jpg`, and lost-ack redelivery is idempotent with 1 SSE event ---
    let job_win = create_generation_job(&state, &project_id, JobType::VideoGenerate).await;
    let attempt1 = register_and_claim(&app, &state, "worker-vid-1", &caps, &job_win).await;
    let (s1_mp4, s1_sha) = stage_file(
        &project_path,
        &job_win,
        &attempt1.attempt_id,
        "worker-vid-1",
        "assets/videos/gs_vid_win/clip.mp4",
        b"stale-attempt-1-mp4",
    );
    let (s1_poster, _) = stage_file(
        &project_path,
        &job_win,
        &attempt1.attempt_id,
        "worker-vid-1",
        "assets/videos/gs_vid_win/clip.poster.jpg",
        &minimal_png_bytes(1),
    );
    // Simulate stale worker sweep + requeue so worker-vid-2 claims attempt 2.
    let conn = rusqlite::Connection::open(state.jobs_store.db_path()).unwrap();
    conn.execute(
        "update jobs set status = 'queued', stage = 'queued', worker_id = null, attempt_token = null where id = ?1",
        rusqlite::params![job_win],
    )
    .unwrap();
    conn.execute(
        "update workers set status = 'idle', current_job_id = null where id = 'worker-vid-1'",
        [],
    )
    .unwrap();
    drop(conn);
    let attempt2 = register_and_claim(&app, &state, "worker-vid-2", &caps, &job_win).await;
    assert_ne!(attempt1.attempt_id, attempt2.attempt_id);

    let win_mp4_bytes = b"winning-attempt-2-mp4-bytes";
    let win_poster_bytes = minimal_png_bytes(99);
    let (s2_mp4, s2_sha) = stage_file(
        &project_path,
        &job_win,
        &attempt2.attempt_id,
        "worker-vid-2",
        "assets/videos/gs_vid_win/clip.mp4",
        win_mp4_bytes,
    );
    let (s2_poster, _) = stage_file(
        &project_path,
        &job_win,
        &attempt2.attempt_id,
        "worker-vid-2",
        "assets/videos/gs_vid_win/clip.poster.jpg",
        &win_poster_bytes,
    );

    // Stale attempt 1 tries to commit -> 409 attempt_superseded; winning staging stays intact!
    let r1 = unavailable_receipt_for(vec![(0, vec!["vid_loser".into()], vec![s1_sha])]);
    let (s_sup, b_sup) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_win}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Generated video.",
            "workerId": "worker-vid-1",
            ATTEMPT_ID_KEY: attempt1.attempt_id,
            ATTEMPT_TOKEN_KEY: attempt1.attempt_token,
            FINALIZATION_KEY_KEY: "fin-vid-loser",
            "executionClaimCapability": attempt1.capability,
            "executionReceipt": r1,
            "result": {
                "assetWrites": [make_video_fact(
                    "vid_loser",
                    "assets/videos/gs_vid_win/clip.mp4",
                    &s1_mp4,
                    "assets/videos/gs_vid_win/clip.poster.jpg",
                    &s1_poster,
                )],
            },
        }),
    )
    .await;
    assert_eq!(s_sup, StatusCode::CONFLICT, "{b_sup}");
    cleanup_attempt_staging(&project_path, &job_win, &attempt1.attempt_id).unwrap();
    assert_eq!(count_public_files(&project_path), 0);

    // Subscribe to SSE outbox BEFORE winning commit.
    let mut sse_rx = state.events.subscribe();
    let r2 = unavailable_receipt_for(vec![(0, vec!["vid_winner".into()], vec![s2_sha])]);
    let win_payload = json!({
        "status": "completed",
        "stage": "completed",
        "progress": 1.0,
        "message": "Generated video.",
        "workerId": "worker-vid-2",
        ATTEMPT_ID_KEY: attempt2.attempt_id,
        ATTEMPT_TOKEN_KEY: attempt2.attempt_token,
        FINALIZATION_KEY_KEY: "fin-vid-winner",
        "executionClaimCapability": attempt2.capability,
        "executionReceipt": r2,
        "result": {
            "assetWrites": [make_video_fact(
                "vid_winner",
                "assets/videos/gs_vid_win/clip.mp4",
                &s2_mp4,
                "assets/videos/gs_vid_win/clip.poster.jpg",
                &s2_poster,
            )],
        },
    });
    let (s_win, b_win) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_win}/progress"),
        win_payload.clone(),
    )
    .await;
    assert_eq!(s_win, StatusCode::OK, "{b_win}");
    assert_eq!(b_win["status"], "completed");

    // Both primary `.mp4` and companion `.poster.jpg` promoted to public `assets/videos/`.
    assert_eq!(
        std::fs::read(project_path.join("assets/videos/gs_vid_win/clip.mp4")).unwrap(),
        win_mp4_bytes
    );
    assert_eq!(
        std::fs::read(project_path.join("assets/videos/gs_vid_win/clip.poster.jpg")).unwrap(),
        win_poster_bytes
    );
    // Primary `.mp4`, companion `.poster.jpg`, and generated sidecar JSON.
    assert_eq!(count_public_files(&project_path), 3);
    assert_eq!(project_db_asset_count(&state, &project_id), 1);

    let first_events = drain_event_names(&mut sse_rx).await;
    assert!(
        !first_events.is_empty(),
        "winning video commit must emit post-commit SSE event"
    );

    // Lost-ack redelivery with IDENTICAL `(attemptId, attemptToken, finalizationKey)`:
    // idempotent 200 replay, zero duplicate DB rows, zero duplicate SSE events!
    let (s_redeliver, b_redeliver) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_win}/progress"),
        win_payload,
    )
    .await;
    assert_eq!(s_redeliver, StatusCode::OK, "{b_redeliver}");
    assert_eq!(b_redeliver["status"], "completed");
    assert_eq!(project_db_asset_count(&state, &project_id), 1);
    let replay_events = drain_event_names(&mut sse_rx).await;
    assert!(
        replay_events.is_empty(),
        "idempotent redelivery must not emit duplicate SSE events: {replay_events:?}"
    );
}

/// SW-7063 (`M11` / `APP-6`): end-to-end API staged publication for:
/// 1. `JobType::AudioGenerate` mix + source-separated stems (3 WAVs promoted atomically on
///    `Completed`, 0 public files while `Running`, idempotent redelivery with 0 duplicate DB rows
///    or SSE events, and fail-closed refusal when a stem WAV is missing).
/// 2. `JobType::ImageDepth` `.npy` primary + `.preview.png` companion (missing companion refuses
///    with 0 public files; complete pair promotes both atomically).
#[tokio::test]
async fn sw7063_m11_audio_stems_and_depth_companion_staged_commit_and_redelivery() {
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) = create_test_project(app.clone(), "SW7063 Audio+Depth").await;

    let backend = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };

    // --- Part A: AudioGenerate with mix + vocals + instrumental stems ---
    let audio_job_id = create_generation_job(&state, &project_id, JobType::AudioGenerate).await;
    let audio_claim = register_and_claim(
        &app,
        &state,
        "worker-audio-sw7063",
        &["audio_generate", "gpu", backend],
        &audio_job_id,
    )
    .await;

    let mix_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt mix".to_vec();
    let vox_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt vox".to_vec();
    let inst_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt ins".to_vec();
    let (s_mix, sha_mix) = stage_file(
        &project_path,
        &audio_job_id,
        &audio_claim.attempt_id,
        "worker-audio-sw7063",
        "assets/audios/gs_aud/mix.wav",
        &mix_bytes,
    );
    let (s_vox, sha_vox) = stage_file(
        &project_path,
        &audio_job_id,
        &audio_claim.attempt_id,
        "worker-audio-sw7063",
        "assets/audios/gs_aud/mix_vocals.wav",
        &vox_bytes,
    );
    let (s_inst, sha_inst) = stage_file(
        &project_path,
        &audio_job_id,
        &audio_claim.attempt_id,
        "worker-audio-sw7063",
        "assets/audios/gs_aud/mix_instrumental.wav",
        &inst_bytes,
    );

    // Zero public files before terminal commit.
    assert_eq!(count_public_files(&project_path), 0);
    assert_eq!(project_db_asset_count(&state, &project_id), 0);

    let make_audio_fact = |id: &str, target: &str, staged: &str| {
        json!({
            "type": "audio",
            "assetId": id,
            "mediaPath": target,
            STAGED_MEDIA_PATH_KEY: staged,
            "mimeType": "audio/wav",
            "duration": 1.0,
            "sampleRate": 44100,
            "channels": 2,
            "displayName": id,
            "createdAt": "2026-12-06T00:00:00Z",
            "mode": "audio_generate",
            "model": "yue_en_cot",
            "adapter": "yue",
            "prompt": "test song",
        })
    };

    let audio_receipt = unavailable_receipt_for(vec![
        (0, vec!["aud_mix".into()], vec![sha_mix]),
        (1, vec!["aud_vox".into()], vec![sha_vox]),
        (2, vec!["aud_inst".into()], vec![sha_inst]),
    ]);
    let mut sse_rx = state.events.subscribe();
    let audio_payload = json!({
        "status": "completed",
        "stage": "completed",
        "progress": 1.0,
        "message": "Generated audio.",
        "workerId": "worker-audio-sw7063",
        ATTEMPT_ID_KEY: audio_claim.attempt_id,
        ATTEMPT_TOKEN_KEY: audio_claim.attempt_token,
        FINALIZATION_KEY_KEY: "fin-audio-sw7063",
        "executionClaimCapability": audio_claim.capability,
        "executionReceipt": audio_receipt,
        "result": {
            "generationSetId": "gs_aud",
            "expectedCount": 3,
            "assetWrites": [
                make_audio_fact("aud_mix", "assets/audios/gs_aud/mix.wav", &s_mix),
                make_audio_fact("aud_vox", "assets/audios/gs_aud/mix_vocals.wav", &s_vox),
                make_audio_fact("aud_inst", "assets/audios/gs_aud/mix_instrumental.wav", &s_inst),
            ],
        },
    });
    let (status, body) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{audio_job_id}/progress"),
        audio_payload.clone(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], "completed");
    assert_eq!(
        std::fs::read(project_path.join("assets/audios/gs_aud/mix.wav")).unwrap(),
        mix_bytes
    );
    assert_eq!(
        std::fs::read(project_path.join("assets/audios/gs_aud/mix_vocals.wav")).unwrap(),
        vox_bytes
    );
    assert_eq!(
        std::fs::read(project_path.join("assets/audios/gs_aud/mix_instrumental.wav")).unwrap(),
        inst_bytes
    );
    assert_eq!(project_db_asset_count(&state, &project_id), 3);
    let first_events = drain_event_names(&mut sse_rx).await;
    assert!(!first_events.is_empty());

    // Idempotent redelivery: 200 OK, zero duplicate DB rows, zero duplicate SSE events.
    let (s_redeliver, b_redeliver) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{audio_job_id}/progress"),
        audio_payload,
    )
    .await;
    assert_eq!(s_redeliver, StatusCode::OK, "{b_redeliver}");
    assert_eq!(project_db_asset_count(&state, &project_id), 3);
    assert!(drain_event_names(&mut sse_rx).await.is_empty());

    // --- Part B: ImageDepth `.npy` primary + `.preview.png` companion ---
    let depth_job_id = create_generation_job(&state, &project_id, JobType::ImageDepth).await;
    let depth_claim = register_and_claim(
        &app,
        &state,
        "worker-depth-sw7063",
        &["image_depth", "gpu", backend],
        &depth_job_id,
    )
    .await;

    let npy_bytes = b"\x93NUMPY\x01\x00depth-payload".to_vec();
    let preview_bytes = minimal_png_bytes(42);
    let (s_npy, sha_npy) = stage_file(
        &project_path,
        &depth_job_id,
        &depth_claim.attempt_id,
        "worker-depth-sw7063",
        "assets/depth/gs_dep/map.npy",
        &npy_bytes,
    );
    let missing_preview_staged = format!(
        ".staging/attempts/{}/{}/assets/depth/gs_dep/map.preview.png",
        depth_job_id, depth_claim.attempt_id
    );
    let depth_receipt = unavailable_receipt_for(vec![(0, vec!["dep_1".into()], vec![sha_npy])]);

    // Missing companion preview must fail closed WITHOUT promoting `.npy`!
    let (s_bad, b_bad) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{depth_job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Depth map ready.",
            "workerId": "worker-depth-sw7063",
            ATTEMPT_ID_KEY: depth_claim.attempt_id,
            ATTEMPT_TOKEN_KEY: depth_claim.attempt_token,
            FINALIZATION_KEY_KEY: "fin-depth-missing-comp",
            "executionClaimCapability": depth_claim.capability,
            "executionReceipt": depth_receipt,
            "result": {
                "generationSetId": "gs_dep",
                "expectedCount": 1,
                "assetWrites": [{
                    "type": "depth",
                    "assetId": "dep_1",
                    "mediaPath": "assets/depth/gs_dep/map.npy",
                    STAGED_MEDIA_PATH_KEY: s_npy,
                    STAGED_COMPANIONS_KEY: [StagedCompanionFile {
                        staged_path: missing_preview_staged,
                        target_path: "assets/depth/gs_dep/map.preview.png".into(),
                    }],
                    "mimeType": "application/x-npy",
                    "width": 4,
                    "height": 4,
                    "displayName": "Depth",
                    "createdAt": "2026-12-06T00:00:00Z",
                    "mode": "image_depth",
                    "model": "iris_3b_depth",
                    "adapter": "mlx",
                    "preview": { "path": "assets/depth/gs_dep/map.preview.png", "mimeType": "image/png" },
                }],
            },
        }),
    )
    .await;
    assert_ne!(
        s_bad,
        StatusCode::OK,
        "missing companion must fail: {b_bad}"
    );
    assert!(
        !project_path.join("assets/depth/gs_dep/map.npy").exists(),
        "failed companion check must never partially promote .npy"
    );
    assert_eq!(project_db_asset_count(&state, &project_id), 3);

    // Now stage the missing preview companion and redeliver with the IDENTICAL finalizationKey:
    // server recovery idempotently promotes BOTH `.npy` and `.preview.png` cleanly!
    let (s_prev, _) = stage_file(
        &project_path,
        &depth_job_id,
        &depth_claim.attempt_id,
        "worker-depth-sw7063",
        "assets/depth/gs_dep/map.preview.png",
        &preview_bytes,
    );
    let (s_ok, b_ok) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{depth_job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Depth map ready.",
            "workerId": "worker-depth-sw7063",
            ATTEMPT_ID_KEY: depth_claim.attempt_id,
            ATTEMPT_TOKEN_KEY: depth_claim.attempt_token,
            FINALIZATION_KEY_KEY: "fin-depth-missing-comp",
            "executionClaimCapability": depth_claim.capability,
            "executionReceipt": depth_receipt,
            "result": {
                "generationSetId": "gs_dep",
                "expectedCount": 1,
                "assetWrites": [{
                    "type": "depth",
                    "assetId": "dep_1",
                    "mediaPath": "assets/depth/gs_dep/map.npy",
                    STAGED_MEDIA_PATH_KEY: s_npy,
                    STAGED_COMPANIONS_KEY: [StagedCompanionFile {
                        staged_path: s_prev,
                        target_path: "assets/depth/gs_dep/map.preview.png".into(),
                    }],
                    "mimeType": "application/x-npy",
                    "width": 4,
                    "height": 4,
                    "displayName": "Depth",
                    "createdAt": "2026-12-06T00:00:00Z",
                    "mode": "image_depth",
                    "model": "iris_3b_depth",
                    "adapter": "mlx",
                    "preview": { "path": "assets/depth/gs_dep/map.preview.png", "mimeType": "image/png" },
                }],
            },
        }),
    )
    .await;
    assert_eq!(s_ok, StatusCode::OK, "{b_ok}");
    assert_eq!(
        std::fs::read(project_path.join("assets/depth/gs_dep/map.npy")).unwrap(),
        npy_bytes
    );
    assert_eq!(
        std::fs::read(project_path.join("assets/depth/gs_dep/map.preview.png")).unwrap(),
        preview_bytes
    );
    assert_eq!(project_db_asset_count(&state, &project_id), 4);
}

#[tokio::test]
async fn linked_h3_terminal_refuses_corruption_and_recovers_missing_carry_as_failure() {
    linked_h3_terminal_recovery(false).await;
}

#[tokio::test]
async fn linked_h3_terminal_recovers_truncated_movie_with_intact_carry() {
    linked_h3_terminal_recovery(true).await;
}

async fn linked_h3_terminal_recovery(truncated_movie: bool) {
    let (_temp, app, state) = setup_app();
    let (project, root) = create_test_project(app.clone(), "Linked H3 terminal").await;
    let job = state
        .jobs_store
        .create_job(CreateJob {
            job_type: JobType::VideoGenerate,
            project_id: Some(project.clone()),
            project_name: None,
            payload: json!({
                "projectId": project,
                "model": "minimax_h3",
                "mode": "text_to_video",
                "prompt": "moving camera",
                "width": 768,
                "height": 512,
                "fps": 24,
                "duration": 5.1667,
                "advanced": {"h3Continuity": {"captureTailFrames":22}}
            })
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
    bind_inserted_test_job(&state, &job.id, test_route());
    let caps = [
        "video_generate",
        "h3_continuity",
        "gpu",
        if cfg!(target_os = "macos") {
            "mlx"
        } else {
            "candle"
        },
    ];
    let worker = "worker-h3-terminal";
    let claim = register_and_claim(&app, &state, worker, &caps, &job.id).await;
    let media_rel = "assets/videos/gs_h3_terminal/take.mp4";
    let carry_rel = sceneworks_core::project_store::h3_continuity_file_rel("linked-take").unwrap();
    let movie = b"fixture video";
    let (staged_media_rel, media_hash) =
        stage_file(&root, &job.id, &claim.attempt_id, worker, media_rel, movie);
    // This fixture isolates transport and filesystem handling. Native carry serialization and
    // shape validation use their own packed-state fixture in sceneworks-core.
    let mut carry = b"fixture packed H3 carry bytes".to_vec();
    let digest = sceneworks_core::hashing::sha256_bytes(&carry);
    carry.extend(sceneworks_core::hashing::sha256_digest_from_hex(&digest).unwrap());
    let (staged_carry_rel, _) = stage_file(
        &root,
        &job.id,
        &claim.attempt_id,
        worker,
        &carry_rel,
        &carry,
    );
    let staged_carry_path = root.join(&staged_carry_rel);
    let terminal = json!({
        "status": "completed", "stage": "completed", "progress": 1.0,
        "message": "Saved linked take", "workerId": worker,
        ATTEMPT_ID_KEY: claim.attempt_id, ATTEMPT_TOKEN_KEY: claim.attempt_token,
        FINALIZATION_KEY_KEY: "fin-h3-terminal", "executionClaimCapability": claim.capability,
        "executionReceipt": unavailable_receipt_for(vec![(0, vec!["linked-take".into()], vec![media_hash])]),
        "result": {
            "generationSetId":"gs_h3_terminal",
            "expectedCount":1,
            "assetWrites":[{
                "assetId":"linked-take", "model":"minimax_h3", "type":"video",
                "displayName":"Linked take", "createdAt":"2026-12-16T20:00:00Z",
                "encodedFrameCount":124, "hasAudio":true, "mediaPath":media_rel, "byteSize":movie.len(),
                STAGED_MEDIA_PATH_KEY: staged_media_rel,
                STAGED_COMPANIONS_KEY: [{"stagedPath":staged_carry_rel, "targetPath":carry_rel}],
                "h3ContinuitySettings":{"captureTailFrames":22},
                "h3Continuity":{
                    "version":1, "digest":digest, "sceneOriginAssetId":"linked-take",
                    "tailFrames":22, "windowFrames":124, "hasAudio":true
                }
            }]
        }
    });
    let endpoint = format!("/api/v1/jobs/{}/progress", job.id);
    std::fs::write(&staged_carry_path, &carry[..carry.len() - 1]).unwrap();
    let (status, error) = request(app.clone(), "POST", &endpoint, terminal.clone()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "invalid_h3_carry_output");
    let (stored, pending) = state
        .jobs_store
        .get_job_with_side_effects_pending(&job.id)
        .unwrap();
    assert_eq!(stored.status, JobStatus::Preparing);
    assert!(!pending);
    assert!(!root.join(media_rel).exists());

    std::fs::write(&staged_carry_path, &carry).unwrap();
    std::fs::write(root.join(&staged_media_rel), &movie[..3]).unwrap();
    let (status, error) = request(app.clone(), "POST", &endpoint, terminal.clone()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "invalid_h3_carry_output");
    assert_eq!(
        state.jobs_store.get_job(&job.id).unwrap().status,
        JobStatus::Preparing
    );
    assert!(!root.join(media_rel).exists());
    std::fs::write(root.join(&staged_media_rel), movie).unwrap();

    let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(2));
    *state.test_hooks.progress_after_accept_once.lock() = Some(barrier.clone());
    let timeout = std::time::Duration::from_secs(30);
    let submitting = tokio::spawn({
        let app = app.clone();
        async move { request(app, "POST", &endpoint, terminal).await }
    });
    tokio::time::timeout(timeout, barrier.wait()).await.unwrap();
    let stored = state.jobs_store.get_job(&job.id).unwrap();
    assert_eq!(stored.status, JobStatus::Completed);
    assert!(stored.result["assetWrites"][0]
        .get(STAGED_COMPANIONS_KEY)
        .is_some());
    let (status, public) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{}", job.id),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{public}");
    assert_eq!(public["stage"], "saving", "{public}");
    let public_fact = &public["result"]["assetWrites"][0];
    assert!(public_fact.get(STAGED_COMPANIONS_KEY).is_none());
    assert!(public_fact.get(STAGED_MEDIA_PATH_KEY).is_none());

    // Reproduce interrupted publication after the movie's rename. A valid carry alone
    // cannot authorize a damaged movie, and a valid movie cannot authorize a missing carry.
    let media = root.join(media_rel);
    std::fs::create_dir_all(media.parent().unwrap()).unwrap();
    std::fs::rename(root.join(staged_media_rel), &media).unwrap();
    if truncated_movie {
        std::fs::write(&media, &movie[..3]).unwrap();
        assert_eq!(std::fs::read(&staged_carry_path).unwrap(), carry);
    } else {
        std::fs::remove_file(&staged_carry_path).unwrap();
    }
    *state.test_hooks.progress_side_effects_fail_once.lock() = true;
    barrier.wait().await;
    let (status, _) = tokio::time::timeout(timeout, submitting)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    crate::jobs::recover_pending_terminal_progress_side_effects_once(&state)
        .await
        .unwrap();
    let (failed, pending) = state
        .jobs_store
        .get_job_with_side_effects_pending(&job.id)
        .unwrap();
    assert_eq!(failed.status, JobStatus::Failed);
    let expected = if truncated_movie {
        "staged H3 movie"
    } else {
        "ordinary Extend"
    };
    assert!(failed.error.unwrap().contains(expected));
    assert!(!pending);
    assert!(!state.jobs_store.completion_event_pending(&job.id).unwrap());
    assert!(
        !media.exists(),
        "the partially promoted video must be reclaimed"
    );
    assert!(!root.join(carry_rel).exists());
    assert!(!staged_carry_path.exists());
    assert_eq!(project_db_asset_count(&state, &project), 0);
    assert!(!state
        .jobs_store
        .is_attempt_staging_live(&job.id, &claim.attempt_id)
        .unwrap());
    let binding = state.jobs_store.portable_model_binding(&job.id).unwrap();
    let retry = state
        .jobs_store
        .retry_job_with_portable_binding(
            &job.id,
            sceneworks_core::jobs_store::RetryJob {
                payload_changes: Default::default(),
            },
            None,
            None,
            binding.as_ref(),
        )
        .unwrap();
    assert_eq!(retry.source_job_id.as_deref(), Some(job.id.as_str()));
    assert_eq!(
        retry.payload["advanced"]["h3Continuity"],
        job.payload["advanced"]["h3Continuity"]
    );
}

#[tokio::test]
async fn linked_h3_replay_refuses_same_id_parent_replacement() {
    use sceneworks_core::options::h3_continuity::{H3ContinuitySource, H3_CONTINUITY_SOURCE_KEY};

    let (_temp, app, state) = setup_app();
    let (project, root) = create_test_project(app.clone(), "Linked H3 immutable parent").await;
    let file = root.join(sceneworks_core::project_store::h3_continuity_file_rel("parent").unwrap());
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    let persist_parent = |bytes: &[u8]| {
        let digest = sceneworks_core::hashing::sha256_bytes(bytes);
        let mut carry = bytes.to_vec();
        carry.extend(sceneworks_core::hashing::sha256_digest_from_hex(&digest).unwrap());
        std::fs::write(&file, carry).unwrap();
        state
            .project_store
            .persist_generated_asset(
                &project,
                "parent-job",
                "source-set",
                &json!({
                    "assetId":"parent", "type":"video", "model":"minimax_h3",
                    "displayName":"Parent take", "createdAt":"2026-12-16T20:00:00Z",
                    "mediaPath":"assets/videos/source-set/source.mp4", "width":768, "height":512,
                    "h3Continuity":{
                        "version":1, "digest":digest, "sceneOriginAssetId":"parent",
                        "tailFrames":22, "windowFrames":124, "hasAudio":true
                    }
                }),
            )
            .unwrap();
        digest
    };
    let original = persist_parent(b"original");
    let mut payload = json!({
        "projectId":project, "model":"minimax_h3", "mode":"extend_clip",
        "sourceClipAssetId":"parent", "prompt":"keep moving", "width":768, "height":512,
        "duration":5.1667, "fps":24,
        "advanced":{"h3Continuity":{"overlapFrames":22,"captureTailFrames":22}},
        H3_CONTINUITY_SOURCE_KEY: {"digest":"caller cannot choose this"}
    })
    .as_object()
    .unwrap()
    .clone();
    crate::generation::bind_h3_continuity_source(&state, Some(&project), &mut payload, None)
        .await
        .unwrap();
    let binding: H3ContinuitySource =
        serde_json::from_value(payload[H3_CONTINUITY_SOURCE_KEY].clone()).unwrap();
    assert!(binding.matches_parent(&project, "parent", &original));

    let job = state
        .jobs_store
        .create_job(CreateJob {
            job_type: JobType::VideoExtend,
            project_id: Some(project.clone()),
            project_name: None,
            payload: payload.clone(),
            requested_gpu: "auto".into(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .unwrap();
    let replacement = persist_parent(b"replaced");
    assert_ne!(
        original, replacement,
        "the replacement preserves byte length only"
    );
    let mut replay = payload.clone();
    let error = crate::generation::bind_h3_continuity_source(
        &state,
        Some(&project),
        &mut replay,
        Some(&payload),
    )
    .await
    .unwrap_err();
    assert!(error.detail.contains("parent changed"));
    let (status, error) = request(
        app,
        "POST",
        &format!("/api/v1/jobs/{}/exact-replay", job.id),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error["detail"].as_str().unwrap().contains("parent changed"),
        "{error}"
    );
}

#[tokio::test]
async fn linked_h3_export_defers_completion_until_the_render_is_promoted() {
    linked_h3_export_publication(false).await;
}

#[tokio::test]
async fn linked_h3_export_recovers_missing_movie_as_failure() {
    linked_h3_export_publication(true).await;
}

async fn linked_h3_export_publication(lost_movie: bool) {
    use sceneworks_core::h3_sequence::{
        H3SequencePlan, H3SequenceTake, H3_SEQUENCE_KEY, H3_SEQUENCE_TIP_KEY,
    };

    let (_temp, app, state) = setup_app();
    let (project_id, root) = create_test_project(app.clone(), "Linked sequence publication").await;
    let plan = H3SequencePlan::build(
        vec![H3SequenceTake {
            asset_id: "tip".to_owned(),
            media_sha256: Some("a".repeat(64)),
            width: 768,
            height: 512,
            window_frames: 124,
            has_audio: true,
            join: None,
        }],
        0,
    )
    .unwrap();
    let job = state
        .jobs_store
        .create_job(CreateJob {
            job_type: JobType::TimelineExport,
            project_id: Some(project_id.clone()),
            project_name: None,
            payload: json!({
                "projectId":project_id, H3_SEQUENCE_KEY:plan, H3_SEQUENCE_TIP_KEY:"tip"
            })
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
    let worker = "linked-export-worker";
    let claim =
        register_and_claim(&app, &state, worker, &["linked_sequence_export"], &job.id).await;
    let media = "assets/renders/2026-12-17_linked-h3-linktest.mp4";
    let movie = b"export fixture";
    let (staged, digest) = stage_file(&root, &job.id, &claim.attempt_id, worker, media, movie);
    let terminal = json!({
        "status":"completed","stage":"completed","progress":1.0,"message":"Export ready",
        "workerId":worker, ATTEMPT_ID_KEY:claim.attempt_id, ATTEMPT_TOKEN_KEY:claim.attempt_token,
        FINALIZATION_KEY_KEY:"linked-export-final","executionClaimCapability":claim.capability,
        "executionReceipt":unavailable_receipt_for(vec![(0, vec!["asset_linktest".to_owned()], vec![digest])]),
        "result": {
            "renderPath":media,"sequenceTipAssetId":"tip",
            "frameCount":plan.frame_count,"audioSampleCount":plan.audio_sample_count,
            "assetWrites":[{
                "assetId":"asset_linktest","type":"render","mimeType":"video/mp4",
                "width":plan.width,"height":plan.height,"encodedFrameCount":plan.frame_count,
                "encodedFps":plan.fps,"byteSize":movie.len(),"hasAudio":plan.has_audio,
                "sourceClipAssetIds":["tip"],
                "displayName":"Linked render","createdAt":"2026-12-17T00:00:00Z",
                "mediaPath":media, STAGED_MEDIA_PATH_KEY:staged,
            }]
        }
    });
    let endpoint = format!("/api/v1/jobs/{}/progress", job.id);
    let mut wrong_clock = terminal.clone();
    wrong_clock["result"]["audioSampleCount"] = json!(plan.audio_sample_count + 1);
    let (status, refused) = request(app.clone(), "POST", &endpoint, wrong_clock).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
    assert!(refused["detail"]
        .as_str()
        .unwrap()
        .contains("authorized export"));

    let mut events = state.events.subscribe();
    *state.test_hooks.progress_side_effects_fail_once.lock() = true;
    let (status, detail) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{}/progress", job.id),
        terminal.clone(),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{detail}");
    assert!(!root.join(media).exists());
    assert!(state.jobs_store.completion_event_pending(&job.id).unwrap());
    assert!(!drain_event_names(&mut events)
        .await
        .iter()
        .any(|event| event == "job.updated"));
    let (status, detail) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{}", job.id),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, list) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let listed = list
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == job.id)
        .unwrap();
    for snapshot in [&detail, listed] {
        assert_eq!(snapshot["status"], "running");
        assert_eq!(snapshot["stage"], "saving");
        assert!(snapshot["result"].get("renderPath").is_none());
        assert!(snapshot["result"].get("assetIds").is_none());
    }
    if lost_movie {
        std::fs::remove_file(root.join(&staged)).unwrap();
    }
    assert_eq!(
        crate::jobs::recover_pending_terminal_progress_side_effects_once(&state)
            .await
            .unwrap(),
        1
    );
    if lost_movie {
        let (failed, pending) = state
            .jobs_store
            .get_job_with_side_effects_pending(&job.id)
            .unwrap();
        assert_eq!(failed.status, JobStatus::Failed);
        assert!(failed.error.unwrap().contains("staged H3 movie"));
        assert!(!pending);
        assert!(!state.jobs_store.completion_event_pending(&job.id).unwrap());
        assert!(!root.join(media).exists());
        assert_eq!(project_db_asset_count(&state, &project_id), 0);
        let retry = state
            .jobs_store
            .retry_job(
                &job.id,
                sceneworks_core::jobs_store::RetryJob {
                    payload_changes: Default::default(),
                },
            )
            .unwrap();
        assert_eq!(retry.source_job_id.as_deref(), Some(job.id.as_str()));
        assert_eq!(retry.payload[H3_SEQUENCE_KEY], job.payload[H3_SEQUENCE_KEY]);
        return;
    }
    assert_eq!(std::fs::read(root.join(media)).unwrap(), movie);
    assert_eq!(project_db_asset_count(&state, &project_id), 1);
    let (status, completed) = request(
        app,
        "POST",
        &format!("/api/v1/jobs/{}/progress", job.id),
        terminal,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{completed}");
    assert_eq!(completed["status"], "completed");
    assert_eq!(completed["result"]["renderPath"], media);
    assert_eq!(completed["result"]["assetIds"], json!(["asset_linktest"]));
    let asset = &completed["result"]["assets"][0];
    assert_eq!(asset["file"]["frameCount"], plan.frame_count);
    assert_eq!(asset["file"]["fps"], plan.fps);
    assert_eq!(asset["lineage"]["parents"], json!(["tip"]));
    assert_eq!(
        asset["recipe"]["normalizedSettings"]["sourceClipAssetIds"],
        json!(["tip"])
    );
    assert_eq!(
        drain_event_names(&mut events)
            .await
            .iter()
            .filter(|event| event.as_str() == "job.updated")
            .count(),
        1
    );
}

#[tokio::test]
async fn long_video_review_is_project_owned_and_resume_is_single_revision() {
    use axum::body::{to_bytes, Body};
    use axum::http::{header, Request};
    use sceneworks_core::jobs_store::{DuplicateJob, RetryJob};
    use sceneworks_core::project_store::{new_long_video_run_id, LONG_VIDEO_RUN_ID_KEY};
    use tower::ServiceExt;

    let (_temp, app, state) = setup_app();
    let (project_id, root) = create_test_project(app.clone(), "Long video review").await;
    let (foreign_id, _) = create_test_project(app.clone(), "Other project").await;
    let run_id = new_long_video_run_id().unwrap();
    let job = state
        .jobs_store
        .create_job(CreateJob {
            job_type: JobType::VideoGenerate,
            project_id: Some(project_id.clone()),
            project_name: None,
            payload: json!({
                "projectId": project_id, "model": "minimax_h3", "mode": "text_to_video",
                "prompt": "A cyclist crosses the market", "width": 768, "height": 512,
                "fps": 24, "duration": 8,
                LONG_VIDEO_RUN_ID_KEY: run_id, "longVideoRevision": 1,
                "advanced": {"videoWindows": {
                    "totalFrames": 346, "pauseAfterWindow": 1, "previewOnPause": true
                }}
            })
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
    bind_inserted_test_job(&state, &job.id, test_route());
    let worker = "worker-long-review";
    let claim = register_and_claim(
        &app,
        &state,
        worker,
        &[
            "video_generate",
            "video_windows",
            "gpu",
            if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            },
        ],
        &job.id,
    )
    .await;
    let preview_route = format!(
        "/api/v1/projects/{project_id}/long-video/{}/preview",
        job.id
    );
    let workspace = state
        .project_store
        .lock_long_video_workspace(&project_id, &run_id)
        .unwrap();
    let preview = workspace.preview_path(&job.id, &claim.attempt_id).unwrap();
    std::fs::write(&preview, b"fixture review media").unwrap();
    std::fs::write(workspace.path().join("checkpoint.bin"), b"durable state").unwrap();

    let resume_changes = RetryJob {
        payload_changes: json!({"advanced": {"videoWindows": {
            "totalFrames":346, "windows":[{"window":1, "prompt":"The cyclist rings a bell"}]
        }}})
        .as_object()
        .unwrap()
        .clone(),
    };
    let previous_binding = state.jobs_store.portable_model_binding(&job.id).unwrap();
    assert!(state
        .jobs_store
        .retry_job_with_portable_binding(
            &job.id,
            resume_changes.clone(),
            None,
            None,
            previous_binding.as_ref(),
        )
        .is_err());
    let (status, _) = request(app.clone(), "GET", &preview_route, Value::Null).await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "staged preview was exposed before review"
    );

    let progress_route = format!("/api/v1/jobs/{}/progress", job.id);
    let paused = json!({
        "status":"interrupted", "stage":"interrupted", "progress":0.5, "message":"Window ready to review",
        "workerId":worker, ATTEMPT_ID_KEY:claim.attempt_id, ATTEMPT_TOKEN_KEY:claim.attempt_token,
        "executionClaimCapability":claim.capability, FINALIZATION_KEY_KEY:"paused-long-review",
        "result":{"longVideo":{
            "status":"paused", "windowCount":3, "earlyWindows":2, "blendSteps":0,
            "reusedCheckpoints":0, "writtenCheckpoints":2, "auxiliaryEvaluations":1,
            "frameCount":346, "audioSampleCount":461333, "previewWindow":1
        }}
    });
    let mut forged = paused.clone();
    forged["result"]["assetWrites"] = json!([{"assetId":"premature"}]);
    let (status, rejected) = request(app.clone(), "POST", &progress_route, forged).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{rejected}");
    let mut premature_complete = paused.clone();
    premature_complete["status"] = json!("completed");
    premature_complete["stage"] = json!("completed");
    premature_complete["result"]["longVideo"]["status"] = json!("complete");
    let (status, rejected) =
        request(app.clone(), "POST", &progress_route, premature_complete).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{rejected}");
    drop(workspace);
    let (status, reviewed) = request(app.clone(), "POST", &progress_route, paused).await;
    assert_eq!(status, StatusCode::OK, "{reviewed}");
    assert_eq!(reviewed["status"], "interrupted");
    assert_eq!(reviewed["result"]["longVideo"]["previewWindow"], 1);
    assert!(reviewed["payload"].get(LONG_VIDEO_RUN_ID_KEY).is_none());
    assert!(reviewed["result"].get("assetIds").is_none());
    assert_eq!(project_db_asset_count(&state, &project_id), 0);

    let foreign_route = format!(
        "/api/v1/projects/{foreign_id}/long-video/{}/preview",
        job.id
    );
    let (status, _) = request(app.clone(), "HEAD", &foreign_route, Value::Null).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let private_route = format!(
        "/api/v1/projects/{project_id}/files/{}",
        preview
            .strip_prefix(root.canonicalize().unwrap())
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/")
    );
    let (status, _) = request(app.clone(), "GET", &private_route, Value::Null).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let response = app
        .clone()
        .oneshot(
            Request::get(format!(
                "{preview_route}?ticket={}",
                state.media_tickets.issue().ticket
            ))
            .header(header::RANGE, "bytes=0-6")
            .body(Body::empty())
            .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::PARTIAL_CONTENT);
    assert_eq!(
        response.headers()[header::CACHE_CONTROL],
        "private, no-store"
    );
    assert_eq!(
        to_bytes(response.into_body(), 64).await.unwrap().as_ref(),
        b"fixture"
    );

    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{}/clear", job.id),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (_, queue) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs?projectId={project_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(queue, json!([]));
    let history_route = format!("/api/v1/projects/{project_id}/long-video");
    let (status, history) = request(app.clone(), "GET", &history_route, Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{history}");
    assert_eq!(history["jobs"][0]["id"], job.id);
    assert_eq!(
        history["jobs"][0]["result"]["longVideo"]["status"],
        "paused"
    );
    assert!(history["jobs"][0]["payload"]
        .get(LONG_VIDEO_RUN_ID_KEY)
        .is_none());
    let (status, _) = request(app.clone(), "HEAD", &preview_route, Value::Null).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "clearing the Queue hid the review preview"
    );
    let (status, foreign) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{foreign_id}/long-video"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{foreign}");
    assert_eq!(foreign["jobs"], json!([]));

    for action in ["retry", "duplicate"] {
        let (status, refusal) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{}/{action}", job.id),
            json!({"payloadChanges":{"projectId":foreign_id}}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{action}: {refusal}");
        assert_eq!(
            refusal["detail"], "Queue and payload projectId must match",
            "{action}: {refusal}"
        );
    }
    let foreign_changes = json!({"projectId":foreign_id}).as_object().unwrap().clone();
    let retry_refusal = state
        .jobs_store
        .retry_job_with_portable_binding(
            &job.id,
            RetryJob {
                payload_changes: foreign_changes.clone(),
            },
            None,
            None,
            previous_binding.as_ref(),
        )
        .unwrap_err();
    let duplicate_refusal = state
        .jobs_store
        .duplicate_job_with_portable_binding(
            None,
            &job.id,
            DuplicateJob {
                payload_changes: foreign_changes,
                requested_gpu: None,
            },
            None,
            None,
            sceneworks_core::jobs_store::DuplicatePortableBinding {
                binding: previous_binding.as_ref(),
                allow_rebind: false,
                initial_status: None,
            },
        )
        .unwrap_err();
    for refusal in [retry_refusal, duplicate_refusal] {
        assert!(
            matches!(refusal,
                sceneworks_core::jobs_store::JobsStoreError::InvalidResultItem(ref detail)
                    if detail.contains("owning project")
            ),
            "{refusal}"
        );
    }
    let duplicate = state
        .jobs_store
        .duplicate_job_with_portable_binding(
            None,
            &job.id,
            DuplicateJob {
                payload_changes: Default::default(),
                requested_gpu: None,
            },
            None,
            None,
            sceneworks_core::jobs_store::DuplicatePortableBinding {
                binding: previous_binding.as_ref(),
                allow_rebind: false,
                initial_status: None,
            },
        )
        .unwrap();
    assert_ne!(duplicate.payload[LONG_VIDEO_RUN_ID_KEY], run_id);
    assert_eq!(duplicate.payload["longVideoRevision"], 1);
    let retry = state
        .jobs_store
        .retry_job_with_portable_binding(
            &job.id,
            resume_changes.clone(),
            None,
            None,
            previous_binding.as_ref(),
        )
        .unwrap();
    assert_eq!(retry.source_job_id.as_deref(), Some(job.id.as_str()));
    assert_eq!(retry.payload[LONG_VIDEO_RUN_ID_KEY], run_id);
    assert_eq!(retry.payload["longVideoRevision"], 2);
    assert_eq!(
        retry.payload["advanced"]["videoWindows"]["windows"][0]["window"],
        1
    );
    assert!(state
        .jobs_store
        .retry_job_with_portable_binding(
            &job.id,
            resume_changes,
            None,
            None,
            previous_binding.as_ref(),
        )
        .is_err());
    let (status, first_page) = request(
        app.clone(),
        "GET",
        &format!("{history_route}?limit=1"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{first_page}");
    assert_eq!(first_page["jobs"][0]["id"], retry.id);
    assert_eq!(first_page["nextBefore"], retry.id);
    let (_, next_page) = request(
        app.clone(),
        "GET",
        &format!("{history_route}?limit=1&before={}", retry.id),
        Value::Null,
    )
    .await;
    assert_eq!(next_page["jobs"][0]["id"], duplicate.id);
    assert!(next_page.get("nextBefore").is_none(), "{next_page}");
    let (status, _) = request(app, "HEAD", &preview_route, Value::Null).await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "superseded preview remained playable"
    );
    assert_eq!(
        std::fs::read(preview.parent().unwrap().join("checkpoint.bin")).unwrap(),
        b"durable state"
    );
}

#[tokio::test]
async fn long_video_preview_ticket_has_read_only_scope() {
    let temp = tempfile::tempdir().unwrap();
    let mut settings = test_settings(&temp);
    settings.access_token = "required-token".to_owned();
    let (app, state) = create_app_with_state(settings).unwrap();
    let preview = "/api/v1/projects/project-123/long-video/job-123/preview";
    let ticket = state.media_tickets.issue().ticket;
    let valid = format!("{preview}?ticket={ticket}");
    let history = format!("/api/v1/projects/project-123/long-video?ticket={ticket}");
    for (method, uri, expected) in [
        ("GET", preview, StatusCode::UNAUTHORIZED),
        ("GET", valid.as_str(), StatusCode::NOT_FOUND),
        ("HEAD", valid.as_str(), StatusCode::NOT_FOUND),
        ("POST", valid.as_str(), StatusCode::UNAUTHORIZED),
        ("GET", history.as_str(), StatusCode::UNAUTHORIZED),
    ] {
        let (status, _) = request(app.clone(), method, uri, Value::Null).await;
        assert_eq!(status, expected, "{method} {uri}");
    }
}

#[tokio::test]
async fn long_video_terminal_recovery_refuses_truncation_and_keeps_checkpoints() {
    use sceneworks_core::project_store::{new_long_video_run_id, LONG_VIDEO_RUN_ID_KEY};

    let (_temp, app, state) = setup_app();
    let (project_id, root) = create_test_project(app.clone(), "Long movie recovery").await;
    let run_id = new_long_video_run_id().unwrap();
    let job = state
        .jobs_store
        .create_job(CreateJob {
            job_type: JobType::VideoGenerate,
            project_id: Some(project_id.clone()),
            project_name: None,
            payload: json!({
                "model": "minimax_h3", "mode": "text_to_video", "prompt":"Camera crosses the yard",
                "width": 768, "height": 512, "fps":24, "duration":8,
                LONG_VIDEO_RUN_ID_KEY:run_id, "longVideoRevision":1,
                "advanced":{"videoWindows":{"totalFrames":346}}
            })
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
    assert_eq!(job.payload["projectId"], project_id);
    bind_inserted_test_job(&state, &job.id, test_route());
    let worker = "worker-long-terminal";
    let claim = register_and_claim(
        &app,
        &state,
        worker,
        &[
            "video_generate",
            "video_windows",
            "gpu",
            if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            },
        ],
        &job.id,
    )
    .await;
    let work = state
        .project_store
        .lock_long_video_workspace(&project_id, &run_id)
        .unwrap();
    let checkpoint = work.path().join("checkpoint.bin");
    std::fs::write(&checkpoint, b"native slot").unwrap();
    drop(work);

    let media_rel = "assets/videos/gs_long_recovery/movie.mp4";
    let media_bytes = b"fixture encoded movie";
    let (staged_rel, hash) = stage_file(
        &root,
        &job.id,
        &claim.attempt_id,
        worker,
        media_rel,
        media_bytes,
    );
    let terminal = json!({
        "status":"completed", "stage":"completed", "progress":1.0,
        "message":"Rendered continuous movie", "workerId":worker,
        ATTEMPT_ID_KEY:claim.attempt_id, ATTEMPT_TOKEN_KEY:claim.attempt_token,
        FINALIZATION_KEY_KEY:"fin-long-recovery", "executionClaimCapability":claim.capability,
        "executionReceipt":unavailable_receipt_for(vec![(0, vec!["long-movie".into()], vec![hash])]),
        "result":{
            "generationSetId":"gs_long_recovery", "renderPath":media_rel, "expectedCount":1,
            "longVideo":{
                "status":"complete", "windowCount":3, "earlyWindows":3, "blendSteps":25,
                "frameCount":346, "audioSampleCount":461333
            },
            "assetWrites":[{
                "assetId":"long-movie", "model":"minimax_h3", "type":"video",
                "displayName":"Long movie", "createdAt":"2026-12-17T20:00:00Z",
                "encodedFrameCount":346, "encodedFps":24, "hasAudio":true,
                "byteSize":media_bytes.len(), "mediaPath":media_rel,
                STAGED_MEDIA_PATH_KEY:staged_rel
            }]
        }
    });
    let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(2));
    *state.test_hooks.progress_after_accept_once.lock() = Some(barrier.clone());
    let submitting = tokio::spawn({
        let app = app.clone();
        let endpoint = format!("/api/v1/jobs/{}/progress", job.id);
        async move { request(app, "POST", &endpoint, terminal).await }
    });
    let timeout = std::time::Duration::from_secs(30);
    tokio::time::timeout(timeout, barrier.wait()).await.unwrap();
    let (status, pending) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{}", job.id),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{pending}");
    assert_eq!(pending["stage"], "saving");
    for key in ["assetWrites", "assetIds", "renderPath"] {
        assert!(pending["result"].get(key).is_none(), "{pending}");
    }
    // Lose bytes after the winning attempt has been accepted, then interrupt its first handoff.
    std::fs::write(root.join(&staged_rel), &media_bytes[..3]).unwrap();
    *state.test_hooks.progress_side_effects_fail_once.lock() = true;
    barrier.wait().await;
    let (status, _) = tokio::time::timeout(timeout, submitting)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    crate::jobs::recover_pending_terminal_progress_side_effects_once(&state)
        .await
        .unwrap();
    let (failed, pending) = state
        .jobs_store
        .get_job_with_side_effects_pending(&job.id)
        .unwrap();
    assert_eq!(failed.status, JobStatus::Failed);
    assert!(!pending);
    assert!(!state.jobs_store.completion_event_pending(&job.id).unwrap());
    assert!(failed.error.unwrap().contains("saved windows"));
    assert_eq!(project_db_asset_count(&state, &project_id), 0);
    assert!(!root.join(media_rel).exists());
    assert!(!root.join(staged_rel).exists());
    assert_eq!(std::fs::read(checkpoint).unwrap(), b"native slot");
}

#[tokio::test]
async fn linked_ltx_export_refuses_wrong_clock_and_recovers_lost_movie() {
    use sceneworks_core::h3_sequence::{
        H3SequencePlan, H3SequenceTake, LTX_SEQUENCE_KEY, LTX_SEQUENCE_TIP_KEY,
    };

    let (_temp, app, state) = setup_app();
    let (project_id, root) = create_test_project(app.clone(), "LTX sequence publication").await;
    let plan = H3SequencePlan::build_ltx(
        vec![H3SequenceTake {
            asset_id: "tip".to_owned(),
            media_sha256: Some("a".repeat(64)),
            width: 256,
            height: 256,
            window_frames: 65,
            has_audio: true,
            join: None,
        }],
        24,
        0,
    )
    .unwrap();
    let job = state
        .jobs_store
        .create_job(CreateJob {
            job_type: JobType::TimelineExport,
            project_id: Some(project_id.clone()),
            project_name: None,
            payload: json!({
                "projectId":project_id, LTX_SEQUENCE_KEY:plan, LTX_SEQUENCE_TIP_KEY:"tip"
            })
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
    let worker = "linked-ltx-export-worker";
    let claim =
        register_and_claim(&app, &state, worker, &["linked_sequence_export"], &job.id).await;
    let media = "assets/renders/2026-12-17_linked-ltx-linktake.mp4";
    let movie = b"LTX render fixture";
    let (staged, digest) = stage_file(&root, &job.id, &claim.attempt_id, worker, media, movie);
    let terminal = json!({
        "status":"completed","stage":"completed","progress":1.0,"message":"Export ready",
        "workerId":worker, ATTEMPT_ID_KEY:claim.attempt_id, ATTEMPT_TOKEN_KEY:claim.attempt_token,
        FINALIZATION_KEY_KEY:"linked-ltx-export-final","executionClaimCapability":claim.capability,
        "executionReceipt":unavailable_receipt_for(vec![(0, vec!["asset_linktake".to_owned()], vec![digest])]),
        "result": {
            "renderPath":media,"sequenceTipAssetId":"tip","frameCount":65,"audioSampleCount":130_000,
            "assetWrites":[{
                "assetId":"asset_linktake","type":"render","mimeType":"video/mp4",
                "displayName":"LTX render","createdAt":"2026-12-17T00:00:00Z",
                "width":256,"height":256,"encodedFrameCount":65,"encodedFps":24,
                "byteSize":movie.len(),"hasAudio":true,"sourceClipAssetIds":["tip"],
                "mediaPath":media, STAGED_MEDIA_PATH_KEY:staged,
            }]
        }
    });
    let endpoint = format!("/api/v1/jobs/{}/progress", job.id);
    let mut wrong_clock = terminal.clone();
    wrong_clock["result"]["audioSampleCount"] = json!(130_001);
    let (status, refused) = request(app.clone(), "POST", &endpoint, wrong_clock).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
    assert!(refused["detail"]
        .as_str()
        .unwrap()
        .contains("authorized export"));
    assert!(!root.join(media).exists());

    *state.test_hooks.progress_side_effects_fail_once.lock() = true;
    let (status, _) = request(app, "POST", &endpoint, terminal).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(state.jobs_store.completion_event_pending(&job.id).unwrap());
    std::fs::remove_file(root.join(&staged)).unwrap();
    crate::jobs::recover_pending_terminal_progress_side_effects_once(&state)
        .await
        .unwrap();
    let (failed, pending) = state
        .jobs_store
        .get_job_with_side_effects_pending(&job.id)
        .unwrap();
    assert_eq!(failed.status, JobStatus::Failed);
    assert!(!pending);
    assert!(!state.jobs_store.completion_event_pending(&job.id).unwrap());
    assert!(!root.join(media).exists());
    assert_eq!(project_db_asset_count(&state, &project_id), 0);
}

/// A preview or model-backed person track is only made visible after its accepted attempt.
/// Exercise the same private mask path contract with a tiny PNG fixture and a durable redelivery.
#[tokio::test]
async fn media_utility_person_track_publication_is_attempt_owned_and_recoverable() {
    let (_temp, app, state) = setup_app();
    let (project_id, project_path) = create_test_project(app.clone(), "Track publication").await;
    let (status, queued) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/person-tracks/jobs"),
        json!({"sourceAssetId":"source-video", "representativeFrameAssetId":"source-frame",
               "detection":{"id":"person_1", "box":{"x":0.2,"y":0.2,"width":0.2,"height":0.4}},
               "preview":true}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{queued}");
    let job_id = queued["id"].as_str().unwrap();
    let (status, registration) = request(app.clone(), "POST", "/api/v1/workers/register",
        json!({"workerId":"track-worker", "gpuId":"cpu", "capabilities":["person_track_preview"], "loadedModels":[]})).await;
    assert_eq!(status, StatusCode::OK, "{registration}");
    let (status, claimed) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        json!({"workerId":"track-worker"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{claimed}");
    assert_eq!(claimed["job"]["id"], job_id);
    let attempt = claimed[ATTEMPT_ID_KEY].as_str().unwrap();
    let token = claimed[ATTEMPT_TOKEN_KEY].as_str().unwrap();
    let mask = "person-tracks/track_new/masks/frame_000001.png";
    let staged = project_path.join(format!(".staging/attempts/{job_id}/{attempt}/{mask}"));
    write_attempt_marker(
        &project_path,
        &AttemptStagingMarker {
            job_id: job_id.into(),
            attempt_id: attempt.into(),
            worker_id: "track-worker".into(),
            created_at: "2026-12-18T00:00:00Z".into(),
        },
    )
    .unwrap();
    std::fs::create_dir_all(staged.parent().unwrap()).unwrap();
    let pixels = minimal_png_bytes(42);
    std::fs::write(&staged, &pixels).unwrap();
    let sidecar = project_path.join("person-tracks/track_new.sceneworks.person-track.json");
    let progress = json!({"status":"completed", "stage":"completed", "progress":1,
        "message":"track saved", "workerId":"track-worker", ATTEMPT_ID_KEY:attempt,
        ATTEMPT_TOKEN_KEY:token, FINALIZATION_KEY_KEY:"track-final",
        "result":{"personTrackWrite":{"attemptId":attempt,"track":{
            "schemaVersion":1,"id":"track_new","projectId":project_id,"name":"Hero",
            "sourceAssetId":"source-video","representativeFrameAssetId":"source-frame",
            "frames":[{"timestamp":0,"mask":mask}],"corrections":[],
            "lineage":{"jobId":job_id}}}}});
    let path = format!("/api/v1/jobs/{job_id}/progress");
    let mut wrong = progress.clone();
    wrong["result"]["personTrackWrite"]["attemptId"] = json!("other-attempt");
    let (status, error) = request(app.clone(), "POST", &path, wrong).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(!sidecar.exists());
    assert!(!project_path.join(mask).exists());
    let mut wrong_mask = progress.clone();
    wrong_mask["result"]["personTrackWrite"]["track"]["frames"][0]["mask"] = json!("project.json");
    let (status, error) = request(app.clone(), "POST", &path, wrong_mask).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(!sidecar.exists());
    assert!(staged.exists());
    // Fail the accepting request after its durable terminal progress CAS, before project publication.
    *state.test_hooks.progress_side_effects_fail_once.lock() = true;
    let (status, error) = request(app.clone(), "POST", &path, progress.clone()).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{error}");
    assert!(!sidecar.exists());
    assert!(staged.exists());
    assert!(state.jobs_store.completion_event_pending(job_id).unwrap());
    let (status, listed) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{listed}");
    let pending = listed
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == job_id)
        .unwrap();
    assert_eq!(pending["status"], "running", "{pending}");
    assert_eq!(pending["stage"], "saving", "{pending}");
    assert_eq!(pending["result"]["personTrackWrite"], true);
    let (status, done) = request(app.clone(), "POST", &path, progress.clone()).await;
    assert_eq!(status, StatusCode::OK, "{done}");
    assert_eq!(done["result"]["trackId"], "track_new");
    assert_eq!(done["result"]["track"]["frames"][0]["mask"], mask);
    assert!(done["result"].get("personTrackWrite").is_none());
    assert!(!state.jobs_store.completion_event_pending(job_id).unwrap());
    assert!(sidecar.is_file());
    assert_eq!(std::fs::read(project_path.join(mask)).unwrap(), pixels);
    assert!(!staged.exists());
    let (status, repeated) = request(app.clone(), "POST", &path, progress).await;
    assert_eq!(status, StatusCode::OK, "{repeated}");
    assert_eq!(repeated["result"]["trackId"], "track_new");
    assert_eq!(
        state
            .project_store
            .list_person_tracks(&project_id)
            .unwrap()
            .len(),
        1
    );
}
