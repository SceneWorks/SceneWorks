//! SW-6056 — the `ref_mod_create` handler end to end with a fake RefMod engine.
//!
//! `run_ref_mod_create_job_with` is the production body (the plain name passes the linked engine):
//! payload contract, project-confined source resolution + fingerprinting, the blocking extraction
//! under the heartbeat/cancel helper, atomic publication and the completion result all run for
//! real. Only the engine is a fake, so these pin what the worker does with its output, a cancel and
//! an engine failure — publication is atomic and a cancel or failure leaves nothing behind.

use super::*;
use crate::api_client::ApiClient;
use axum::extract::{Path as AxumPath, State};
use axum::response::{IntoResponse, Response};
use axum::Json;
use sceneworks_core::refmod::{
    refmod_artifact_path, RefModArtifactFacts, RefModExtraction, RefModKind,
};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

type Posts = Arc<Mutex<Vec<Value>>>;

/// What the fake engine does on `extract`.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Behavior {
    /// Return a valid artifact.
    Succeed,
    /// Return an artifact the validator refuses.
    InvalidArtifact,
    /// Fail the extraction.
    Fail,
    /// Spin until the cancel flag trips, then report `Canceled` (bounded by a timeout).
    WaitForCancel,
    /// Delegate to the process-wide validator engine, which refuses to extract (extraction is the
    /// worker engine's).
    Unavailable,
}

struct FakeEngine {
    behavior: Behavior,
    seen: Mutex<Option<RefModExtractRequest>>,
}

fn facts() -> RefModArtifactFacts {
    RefModArtifactFacts {
        kind: RefModKind::Video,
        latent_t: 2,
        latent_h: 64,
        latent_w: 64,
        token_count: 2048,
        mode: "encode".to_owned(),
        concept_type: "identity".to_owned(),
        name: "Ada".to_owned(),
    }
}

impl RefModEngine for FakeEngine {
    fn ensure_available(&self) -> Result<(), RefModEngineError> {
        Ok(())
    }

    fn validate_artifact(&self, bytes: &[u8]) -> Result<RefModArtifactFacts, RefModEngineError> {
        if bytes.starts_with(b"RMOD") {
            Ok(facts())
        } else {
            Err(RefModEngineError::InvalidArtifact(
                "latent has 23 channels, expected 24".to_owned(),
            ))
        }
    }

    fn extract(
        &self,
        request: &RefModExtractRequest,
        hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        *self.seen.lock().unwrap() = Some(request.clone());
        (hooks.progress)(0.5, "Encoding image 1 of 2");
        match self.behavior {
            Behavior::Succeed => Ok(RefModExtraction {
                artifact: b"RMOD-latent".to_vec(),
                facts: facts(),
            }),
            Behavior::InvalidArtifact => Ok(RefModExtraction {
                artifact: b"not-a-refmod".to_vec(),
                facts: facts(),
            }),
            Behavior::Fail => Err(RefModEngineError::Extraction(
                "video VAE weights are not installed".to_owned(),
            )),
            Behavior::WaitForCancel => {
                let deadline = Instant::now() + Duration::from_secs(20);
                while !hooks.cancel.is_cancelled() {
                    assert!(Instant::now() < deadline, "cancel never reached the engine");
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(RefModEngineError::Canceled)
            }
            Behavior::Unavailable => {
                sceneworks_core::refmod::linked_refmod_engine().extract(request, hooks)
            }
        }
    }
}

async fn spawn_job_api(cancel_requested: bool) -> (String, Posts) {
    spawn_job_api_with(cancel_requested, false).await
}

/// `reject_completion`: the API answers a `completed` post with 409, as it does for a job that was
/// canceled or reclaimed while the worker finished.
async fn spawn_job_api_with(cancel_requested: bool, reject_completion: bool) -> (String, Posts) {
    type ApiState = (Posts, bool, bool);
    async fn job_route(
        State((_, cancel, _)): State<ApiState>,
        AxumPath(job_id): AxumPath<String>,
    ) -> Response {
        Json(crate::tests::job_snapshot_json(&job_id, cancel)).into_response()
    }
    async fn progress_route(
        State((posts, cancel, reject_completion)): State<ApiState>,
        AxumPath(job_id): AxumPath<String>,
        Json(body): Json<Value>,
    ) -> Response {
        let completing = body["status"] == "completed";
        posts.lock().unwrap().push(body);
        if reject_completion && completing {
            return (
                axum::http::StatusCode::CONFLICT,
                Json(json!({"detail": "Job is already canceled"})),
            )
                .into_response();
        }
        Json(crate::tests::job_snapshot_json(&job_id, cancel)).into_response()
    }
    async fn heartbeat_route(AxumPath(worker_id): AxumPath<String>) -> Response {
        Json(json!({
            "id": worker_id, "gpuId": "cpu", "gpuName": null, "status": "busy",
            "currentJobId": "job-refmod", "capabilities": [], "loadedModels": [],
            "registeredAt": "2026-11-30T00:00:00Z", "lastSeenAt": "2026-11-30T00:00:00Z"
        }))
        .into_response()
    }
    let posts: Posts = Arc::default();
    let app = crate::test_api_stub::job_progress_heartbeat_routes(
        job_route,
        progress_route,
        heartbeat_route,
    )
    .with_state((posts.clone(), cancel_requested, reject_completion));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{address}"), posts)
}

struct Fixture {
    data: tempfile::TempDir,
    project_id: String,
}

/// A real project with two real image assets (and one non-image asset).
fn fixture() -> Fixture {
    let data = tempfile::tempdir().unwrap();
    let store = ProjectStore::new(data.path().to_path_buf(), "test");
    let project = store.create_project("RefMod job").unwrap();
    let project_path = PathBuf::from(&project.path);
    for (asset_id, file, width, height, mime) in [
        ("asset_a", "a.png", 6u32, 4u32, "image/png"),
        ("asset_b", "b.png", 3, 5, "image/png"),
        ("asset_clip", "clip.mp4", 0, 0, "video/mp4"),
    ] {
        let rel = format!("assets/images/refmod/{file}");
        std::fs::create_dir_all(project_path.join("assets/images/refmod")).unwrap();
        if mime == "image/png" {
            image::RgbImage::new(width, height)
                .save(project_path.join(&rel))
                .unwrap();
        } else {
            std::fs::write(project_path.join(&rel), b"not an image").unwrap();
        }
        store
            .persist_generated_asset(
                &project.id,
                "job-src",
                asset_id,
                &json!({
                    "assetId": asset_id, "mediaPath": rel, "mimeType": mime,
                    "width": width, "height": height, "displayName": file,
                    "mode": "text_to_image", "createdAt": "2026-11-30T00:00:00Z",
                    "model": "fixture", "adapter": "fixture", "prompt": "x", "loras": [],
                }),
            )
            .unwrap();
    }
    Fixture {
        data,
        project_id: project.id,
    }
}

fn job(project_id: &str, sources: &[&str]) -> JobSnapshot {
    let mut job: JobSnapshot =
        serde_json::from_value(crate::tests::job_snapshot_json("job-refmod", false)).unwrap();
    job.payload = json!({
        "projectId": project_id,
        "refModId": "refmod_fixture",
        "model": "minimax_h3_ref",
        "sourceAssetIds": sources,
        "recipe": {"name": "Ada", "tags": ["face"]},
        "vae": {"repo": "MiniMaxAI/MiniMax-H3", "revision": "939557dc319dd91227e30195a763f272ba7f8765"},
    })
    .as_object()
    .unwrap()
    .clone();
    job
}

struct Run {
    outcome: WorkerResult<()>,
    posts: Vec<Value>,
    seen: Option<RefModExtractRequest>,
}

fn run(fixture: &Fixture, job: JobSnapshot, behavior: Behavior, cancel_requested: bool) -> Run {
    let engine = Arc::new(FakeEngine {
        behavior,
        seen: Mutex::new(None),
    });
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let (outcome, posts) = runtime.block_on(async {
        let (base_url, posts) = spawn_job_api(cancel_requested).await;
        let mut settings = crate::tests::test_settings("http://127.0.0.1:0".to_owned(), None);
        settings.data_dir = fixture.data.path().to_path_buf();
        settings.api_url = base_url;
        let api = ApiClient::new(&settings);
        let outcome =
            run_ref_mod_create_job_with(&api, &settings, &job, engine.clone(), false).await;
        let posts = posts.lock().unwrap().clone();
        (outcome, posts)
    });
    let seen = engine.seen.lock().unwrap().clone();
    Run {
        outcome,
        posts,
        seen,
    }
}

fn artifact(fixture: &Fixture) -> PathBuf {
    refmod_artifact_path(fixture.data.path(), "refmod_fixture").unwrap()
}

#[test]
fn a_completed_job_publishes_the_validated_artifact_and_reports_provenance() {
    let fixture = fixture();
    let run = run(
        &fixture,
        job(&fixture.project_id, &["asset_b", "asset_a"]),
        Behavior::Succeed,
        false,
    );
    run.outcome.unwrap();
    assert_eq!(std::fs::read(artifact(&fixture)).unwrap(), b"RMOD-latent");

    // The engine received the ordered, fingerprinted sources and the normalized recipe.
    let seen = run.seen.expect("engine ran");
    let order: Vec<_> = seen.sources.iter().map(|s| s.asset_id.as_str()).collect();
    assert_eq!(order, ["asset_b", "asset_a"]);
    assert_eq!((seen.sources[0].width, seen.sources[0].height), (3, 5));
    assert_eq!(seen.sources[0].sha256.len(), 64);
    assert_eq!(seen.recipe.mode, "encode");
    assert_eq!(seen.recipe.max_tokens, 8192);
    assert_eq!(seen.vae.repo, "MiniMaxAI/MiniMax-H3");
    assert_eq!(seen.backend, "mlx");

    let completed = run
        .posts
        .iter()
        .find(|post| post["status"] == "completed")
        .expect("completed post");
    let result = &completed["result"];
    assert_eq!(result["refModId"], "refmod_fixture");
    assert_eq!(
        result["artifactSha256"],
        sceneworks_core::hashing::sha256_bytes(b"RMOD-latent")
    );
    assert_eq!(result["kind"], "video");
    assert_eq!(result["tokenCount"], 2048);
    let provenance = &result["provenance"];
    assert_eq!(provenance["sourceAssets"][0]["assetId"], "asset_b");
    assert_eq!(
        provenance["sourceAssets"][0]["sha256"],
        seen.sources[0].sha256
    );
    assert_eq!(provenance["recipe"]["name"], "Ada");
    assert_eq!(
        provenance["vae"]["revision"],
        "939557dc319dd91227e30195a763f272ba7f8765"
    );
    assert_eq!(
        provenance["engineRevision"],
        sceneworks_core::inference_provenance::INFERENCE_REVISION
    );
    assert_eq!(provenance["backend"], "mlx");
    // Engine progress reached the job.
    // Engine progress reached the job before completion (bursts coalesce to the latest report).
    let saving = run
        .posts
        .iter()
        .position(|post| post["status"] == "running" && post["message"] == "Saving RefMod")
        .expect("the engine's last progress report is posted");
    let completed_at = run
        .posts
        .iter()
        .position(|post| post["status"] == "completed")
        .unwrap();
    assert!(saving < completed_at);
}

#[test]
fn an_engine_failure_fails_the_job_and_publishes_nothing() {
    let fixture = fixture();
    let run = run(
        &fixture,
        job(&fixture.project_id, &["asset_a"]),
        Behavior::Fail,
        false,
    );
    let error = run.outcome.unwrap_err();
    assert!(matches!(error, WorkerError::Engine(_)), "{error}");
    assert!(error.to_string().contains("video VAE weights"));
    assert!(!artifact(&fixture).parent().unwrap().exists());
    assert!(!run.posts.iter().any(|post| post["status"] == "completed"));
}

#[test]
fn an_invalid_artifact_is_never_published() {
    let fixture = fixture();
    let run = run(
        &fixture,
        job(&fixture.project_id, &["asset_a"]),
        Behavior::InvalidArtifact,
        false,
    );
    let error = run.outcome.unwrap_err();
    assert!(error.to_string().contains("23 channels"), "{error}");
    assert!(!artifact(&fixture).parent().unwrap().exists());
}

#[test]
fn a_cancel_during_extraction_ends_canceled_and_publishes_nothing() {
    let fixture = fixture();
    let run = run(
        &fixture,
        job(&fixture.project_id, &["asset_a"]),
        Behavior::WaitForCancel,
        true,
    );
    assert!(
        matches!(run.outcome, Err(WorkerError::Canceled(_))),
        "{:?}",
        run.outcome.err().map(|error| error.to_string())
    );
    assert!(run.posts.iter().any(|post| post["status"] == "canceled"));
    assert!(!run.posts.iter().any(|post| post["status"] == "completed"));
    assert!(!artifact(&fixture).parent().unwrap().exists());
}

#[test]
fn an_engine_that_cannot_extract_fails_the_job_with_its_typed_message() {
    let fixture = fixture();
    let run = run(
        &fixture,
        job(&fixture.project_id, &["asset_a"]),
        Behavior::Unavailable,
        false,
    );
    let error = run.outcome.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("RefMod extraction runs only in a SceneWorks worker"),
        "{error}"
    );
    assert!(!artifact(&fixture).parent().unwrap().exists());
}

#[test]
fn a_retried_job_republishes_the_same_refmod_in_place() {
    let fixture = fixture();
    for _ in 0..2 {
        run(
            &fixture,
            job(&fixture.project_id, &["asset_a"]),
            Behavior::Succeed,
            false,
        )
        .outcome
        .unwrap();
    }
    let dir = artifact(&fixture).parent().unwrap().to_path_buf();
    let entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(
        entries.len(),
        1,
        "one artifact, no temporaries: {entries:?}"
    );
}

#[test]
fn a_non_image_source_is_refused_before_the_engine_runs() {
    let fixture = fixture();
    let run = run(
        &fixture,
        job(&fixture.project_id, &["asset_a", "asset_clip"]),
        Behavior::Succeed,
        false,
    );
    let error = run.outcome.unwrap_err();
    assert!(error.to_string().contains("not a still image"), "{error}");
    assert!(run.seen.is_none(), "the engine must not run");
}

#[test]
fn the_payload_contract_is_validated() {
    let fixture = fixture();
    let valid = job(&fixture.project_id, &["asset_a"]);
    let parsed = parse_ref_mod_create_job(&valid).unwrap();
    assert_eq!(parsed.ref_mod_id, "refmod_fixture");
    assert_eq!(parsed.recipe.short_edge, 1024);
    for (key, value, expected) in [
        ("refModId", json!("../escape"), "not a RefMod id"),
        ("sourceAssetIds", json!([]), "sourceAssetIds"),
        ("sourceAssetIds", json!(["a", " "]), "sourceAssetIds"),
        (
            "recipe",
            json!({"name": "x", "mode": "training"}),
            "not available",
        ),
        ("recipe", json!({"name": ""}), "recipe.name"),
        ("vae", json!(null), "VAE identity"),
    ] {
        let mut broken = valid.clone();
        broken.payload.insert(key.to_owned(), value);
        let error = parse_ref_mod_create_job(&broken).unwrap_err();
        assert!(error.to_string().contains(expected), "{key}: {error}");
    }
}

/// Settle an already-published artifact through `report_published` against a stub API.
fn settle(
    fixture: &Fixture,
    canceled: bool,
    reject_completion: bool,
) -> (WorkerResult<()>, Vec<Value>) {
    let job = job(&fixture.project_id, &["asset_a"]);
    let request_job = parse_ref_mod_create_job(&job).unwrap();
    let engine = FakeEngine {
        behavior: Behavior::Succeed,
        seen: Mutex::new(None),
    };
    let published = publish_refmod_artifact(
        &engine,
        fixture.data.path(),
        &request_job.ref_mod_id,
        b"RMOD-latent",
        &|| false,
    )
    .unwrap();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let (base_url, posts) = spawn_job_api_with(false, reject_completion).await;
        let mut settings = crate::tests::test_settings("http://127.0.0.1:0".to_owned(), None);
        settings.data_dir = fixture.data.path().to_path_buf();
        settings.api_url = base_url;
        let api = ApiClient::new(&settings);
        let outcome = report_published(
            &api,
            &settings,
            &job.id,
            &request_job,
            json!({}),
            &published,
            canceled,
        )
        .await;
        let posts = posts.lock().unwrap().clone();
        (outcome, posts)
    })
}

#[test]
fn a_cancel_that_raced_the_rename_removes_the_published_artifact() {
    let fixture = fixture();
    let (outcome, posts) = settle(&fixture, true, false);
    assert!(matches!(outcome, Err(WorkerError::Canceled(_))));
    assert!(posts.iter().any(|post| post["status"] == "canceled"));
    assert!(!posts.iter().any(|post| post["status"] == "completed"));
    assert!(!artifact(&fixture).parent().unwrap().exists());
}

#[test]
fn a_refused_completion_removes_the_artifact_nothing_will_register() {
    let fixture = fixture();
    let (outcome, posts) = settle(&fixture, false, true);
    assert!(
        matches!(outcome, Err(WorkerError::Api { status, .. }) if status.as_u16() == 409),
        "{:?}",
        outcome.err().map(|error| error.to_string())
    );
    assert!(posts.iter().any(|post| post["status"] == "completed"));
    assert!(!artifact(&fixture).parent().unwrap().exists());

    // An accepted completion keeps it for the registrar.
    let accepted = self::fixture();
    let (outcome, _) = settle(&accepted, false, false);
    outcome.unwrap();
    assert!(artifact(&accepted).exists());
}
