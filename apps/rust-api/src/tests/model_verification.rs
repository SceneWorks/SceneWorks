//! SW-7527: model-file verification that outlasts the request finishes in the background on a
//! `pending_verification` job, which the API then queues with its binding, fails with the
//! verification error, leaves canceled, or verifies again after an API restart.
use super::support::*;
use crate::model_verification::capture_binding_value;
use sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile;
use std::time::Duration;

const REPO: &str = "owner/verify-later";
const FILE: &str = "model.safetensors";
const WEIGHTS: &[u8] = b"weights verified in the background";

fn revision() -> String {
    "b".repeat(40)
}

fn sha(bytes: &[u8]) -> String {
    format!("sha256:{}", sceneworks_core::hashing::sha256_bytes(bytes))
}

/// A pinned user audio model installed with a download receipt, so admission hashes its local
/// file, and publisher metadata that names `pinned` as the file's bytes.
struct Fixture {
    _hf_cache: HfCacheEnvGuard,
    temp: tempfile::TempDir,
    weights: std::path::PathBuf,
    pinned: Vec<u8>,
}

impl Fixture {
    fn new(pinned: &[u8]) -> Self {
        let hf_cache = isolate_hf_cache();
        let temp = tempfile::tempdir().unwrap();
        let manifests = temp.path().join("config/manifests");
        std::fs::create_dir_all(&manifests).unwrap();
        std::fs::write(
            manifests.join("user.models.jsonc"),
            json!({"schemaVersion":2,"models":[{"id":"custom_tts","name":"Custom TTS",
                "type":"audio","family":"kokoro","adapter":"kokoro","downloads":[{
                "provider":"huggingface","repo":REPO,"revision":revision(),"files":[FILE]}]}]})
            .to_string(),
        )
        .unwrap();
        let data_dir = test_settings(&temp).data_dir;
        let snapshot = sceneworks_core::hf_home::huggingface_repo_cache_path(&data_dir, REPO)
            .unwrap()
            .join("snapshots")
            .join(revision());
        std::fs::create_dir_all(&snapshot).unwrap();
        let weights = snapshot.join(FILE);
        std::fs::write(&weights, WEIGHTS).unwrap();
        // Older than the verified-source stamp's racy window, so a recorded verdict stands.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&weights)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - Duration::from_secs(10))
            .unwrap();
        let receipt_dir = data_dir
            .join("models")
            .join(sceneworks_core::model_artifacts::artifact_selection::safe_download_dir(REPO));
        std::fs::create_dir_all(&receipt_dir).unwrap();
        std::fs::write(
            receipt_dir.join(".sceneworks-download-complete.json"),
            json!({"repo":REPO,"snapshotRevision":revision(),"variant":"default",
                "resolvedFiles":[FILE]})
            .to_string(),
        )
        .unwrap();
        Self {
            _hf_cache: hf_cache,
            temp,
            weights: std::fs::canonicalize(weights).unwrap(),
            pinned: pinned.to_vec(),
        }
    }

    /// An API over this data dir that waits `inline_wait` for verification. Every verification a
    /// request starts is held until the returned sender opens it.
    fn app(
        &self,
        inline_wait: Duration,
    ) -> (
        axum::Router,
        crate::AppState,
        tokio::sync::watch::Sender<bool>,
    ) {
        let mut settings = test_settings(&self.temp);
        settings.model_verification_inline_wait = inline_wait;
        let (app, state) = crate::create_app_with_state(settings).unwrap();
        *state
            .test_hooks
            .model_size_estimate_disabled_override
            .lock() = Some(true);
        let pinned = vec![PortableArtifactFile {
            relative_path: FILE.into(),
            size_bytes: self.pinned.len() as u64,
            sha256: sha(&self.pinned),
        }];
        *state.test_hooks.pinned_metadata_override.lock() =
            Some(std::sync::Arc::new(move |_, _, _| pinned.clone()));
        let (open_metadata, gate) = tokio::sync::watch::channel(false);
        *state.test_hooks.model_verification_gate.lock() = Some(gate);
        (app, state, open_metadata)
    }

    fn reads(&self) -> usize {
        sceneworks_core::verified_source_cache::read_counts::of(&self.weights)
    }
}

async fn create_audio_job(app: &axum::Router) -> Value {
    let (_, project) = create_project(app.clone(), &"Verification").await;
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({"projectId": project["id"], "model": "custom_tts", "prompt": "hello"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    job
}

/// Poll the store until `job_id` satisfies `done`, for at most ten seconds.
async fn wait_for_job(
    state: &crate::AppState,
    job_id: &str,
    done: impl Fn(&crate::JobSnapshot) -> bool,
) -> crate::JobSnapshot {
    for _ in 0..1000 {
        let job = state.jobs_store.get_job(job_id).unwrap();
        if done(&job) {
            return job;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!(
        "job {job_id} never reached the expected state: {:?}",
        state.jobs_store.get_job(job_id).unwrap()
    );
}

fn claim_route() -> TestPortableRoute {
    if cfg!(target_os = "macos") {
        TestPortableRoute::MlxMacos
    } else if cfg!(target_os = "windows") {
        TestPortableRoute::CandleWindows
    } else {
        TestPortableRoute::CandleLinux
    }
}

async fn claim(app: &axum::Router) -> Value {
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            "verify-worker",
            &["gpu", "audio_generate"],
            claim_route(),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, claim) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim("verify-worker", claim_route()),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{claim}");
    claim
}

/// A verification that outlasts the inline wait: the POST answers `pending_verification` at once,
/// the job reports `Verifying model files` progress while the file is hashed, and is then queued
/// with exactly the binding a synchronous capture produces, and claimed.
#[tokio::test]
async fn a_slow_verification_creates_the_job_and_queues_it_when_verified() {
    let fixture = Fixture::new(WEIGHTS);
    let (app, state, open_metadata) = fixture.app(Duration::ZERO);
    let mut events = state.events.subscribe();
    let reads = fixture.reads();
    let job = create_audio_job(&app).await;
    assert_eq!(job["status"], "pending_verification", "{job}");
    assert_eq!(job["message"], "Verifying model files.", "{job}");
    let job_id = job["id"].as_str().unwrap().to_owned();
    assert!(state
        .jobs_store
        .portable_model_binding(&job_id)
        .unwrap()
        .is_none());
    assert!(
        claim(&app).await["job"].is_null(),
        "a verifying job is not claimable"
    );

    open_metadata.send(true).unwrap();
    let queued = wait_for_job(&state, &job_id, |job| {
        job.status == crate::JobStatus::Queued
    })
    .await;
    assert_eq!(fixture.reads(), reads + 1, "the file is hashed once");

    // Progress went out on `job.updated` while the job was still verifying.
    let mut progress = None;
    while let Ok(Some(event)) = tokio::time::timeout(Duration::from_secs(1), events.next()).await {
        let data: Value = serde_json::from_str(&event.data).unwrap();
        if event.event == "job.updated"
            && data["id"] == job_id
            && data["status"] == "pending_verification"
            && data["progress"].as_f64() == Some(1.0)
        {
            progress = Some(data);
        }
    }
    let progress = progress.expect("a verification progress event");
    assert_eq!(
        progress["message"],
        format!(
            "Verifying model files — {len}.0 / {len}.0 bytes ({FILE})",
            len = WEIGHTS.len()
        ),
        "{progress}"
    );

    let bound = state
        .jobs_store
        .portable_model_binding(&job_id)
        .unwrap()
        .expect("the queued job holds its binding");
    let synchronous = capture_binding_value(
        state.clone(),
        queued.job_type.clone(),
        queued.payload.clone(),
        queued.requested_gpu.clone(),
    )
    .await
    .unwrap();
    assert_eq!(
        Some(bound),
        synchronous,
        "the same binding a request would bind"
    );
    assert_eq!(claim(&app).await["job"]["id"], json!(job_id));
}

/// A background verification that finds other bytes fails the job with the verification's own
/// message, which names the file; the job is never bound or claimable.
#[tokio::test]
async fn a_failed_background_verification_fails_the_job_naming_the_file() {
    let fixture = Fixture::new(b"the bytes the publisher pinned");
    let (app, state, open_metadata) = fixture.app(Duration::ZERO);
    let job = create_audio_job(&app).await;
    assert_eq!(job["status"], "pending_verification", "{job}");
    let job_id = job["id"].as_str().unwrap().to_owned();
    open_metadata.send(true).unwrap();
    let failed = wait_for_job(&state, &job_id, |job| {
        job.status == crate::JobStatus::Failed
    })
    .await;
    let error = failed.error.as_deref().unwrap_or_default();
    assert!(
        error.contains(&format!("{FILE} does not match its pinned SHA-256")),
        "{failed:?}"
    );
    assert!(state
        .jobs_store
        .portable_model_binding(&job_id)
        .unwrap()
        .is_none());
    assert!(claim(&app).await["job"].is_null());
}

/// Canceling a verifying job keeps it canceled: the verification finishes and records its verdict,
/// but never promotes the job.
#[tokio::test]
async fn a_canceled_verifying_job_is_never_promoted() {
    let fixture = Fixture::new(WEIGHTS);
    let (app, state, open_metadata) = fixture.app(Duration::ZERO);
    let job = create_audio_job(&app).await;
    let job_id = job["id"].as_str().unwrap().to_owned();
    let (status, canceled) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{canceled}");
    assert_eq!(canceled["status"], "canceled", "{canceled}");

    let reads = fixture.reads();
    open_metadata.send(true).unwrap();
    for _ in 0..1000 {
        if fixture.reads() > reads {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(fixture.reads(), reads + 1, "the verification still ran");
    // Give the finished verification time to attempt its promotion.
    tokio::time::sleep(Duration::from_millis(500)).await;
    let job = state.jobs_store.get_job(&job_id).unwrap();
    assert_eq!(job.status, crate::JobStatus::Canceled, "{job:?}");
    assert!(state
        .jobs_store
        .portable_model_binding(&job_id)
        .unwrap()
        .is_none());
}

/// An API restart loses the background verification; the new API verifies the job again and
/// queues it.
#[tokio::test]
async fn a_restarted_api_verifies_and_queues_a_pending_verification_job() {
    let fixture = Fixture::new(WEIGHTS);
    // The first API's verification stays held: it is "lost".
    let (app, state, _held) = fixture.app(Duration::ZERO);
    let job = create_audio_job(&app).await;
    let job_id = job["id"].as_str().unwrap().to_owned();
    assert_eq!(job["status"], "pending_verification");

    // The restarted API recovers the job when it starts. Recovery runs on the runtime, after this
    // synchronous setup has opened the new API's metadata lookup.
    let (_app, restarted, open_metadata) = fixture.app(Duration::ZERO);
    open_metadata.send(true).unwrap();
    let queued = wait_for_job(&restarted, &job_id, |job| {
        job.status == crate::JobStatus::Queued
    })
    .await;
    assert!(restarted
        .jobs_store
        .portable_model_binding(&queued.id)
        .unwrap()
        .is_some());
    drop(state);
}

/// Verified records answer within the inline wait: the job is created `queued` with its binding,
/// exactly as before, and no verification runs in the background.
#[tokio::test]
async fn verified_files_still_queue_the_job_within_the_request() {
    let fixture = Fixture::new(WEIGHTS);
    let (app, state, open_metadata) =
        fixture.app(crate::server::DEFAULT_MODEL_VERIFICATION_INLINE_WAIT);
    open_metadata.send(true).unwrap();
    // Record the file's verdict first, as an earlier job would.
    let first = create_audio_job(&app).await;
    assert_eq!(first["status"], "queued", "{first}");
    let reads = fixture.reads();
    let job = create_audio_job(&app).await;
    assert_eq!(job["status"], "queued", "{job}");
    assert!(state
        .jobs_store
        .portable_model_binding(job["id"].as_str().unwrap())
        .unwrap()
        .is_some());
    assert_eq!(fixture.reads(), reads, "the recorded verdict is reused");
}

/// A retry re-verifies the files its original job froze. When that outlasts the inline wait, the
/// retry is created `pending_verification` carrying the frozen binding, and queued with that same
/// binding once the files verify.
#[tokio::test]
async fn a_retry_that_verifies_in_the_background_keeps_its_frozen_binding() {
    let fixture = Fixture::new(WEIGHTS);
    let (app, state, open_metadata) = fixture.app(Duration::ZERO);
    open_metadata.send(true).unwrap();
    let original = create_audio_job(&app).await;
    let original_id = original["id"].as_str().unwrap().to_owned();
    wait_for_job(&state, &original_id, |job| {
        job.status == crate::JobStatus::Queued
    })
    .await;
    let frozen = state
        .jobs_store
        .portable_model_binding(&original_id)
        .unwrap()
        .expect("the original job is bound");
    rusqlite::Connection::open(&state.settings.jobs_db_path)
        .unwrap()
        .execute(
            "update jobs set status = 'failed', stage = 'failed' where id = ?1",
            [&original_id],
        )
        .unwrap();

    open_metadata.send(false).unwrap();
    let (status, retry) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{original_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{retry}");
    assert_eq!(retry["status"], "pending_verification", "{retry}");
    let retry_id = retry["id"].as_str().unwrap().to_owned();
    assert_eq!(
        state.jobs_store.portable_model_binding(&retry_id).unwrap(),
        Some(frozen.clone()),
        "the pending retry carries the binding it replays"
    );
    open_metadata.send(true).unwrap();
    wait_for_job(&state, &retry_id, |job| {
        job.status == crate::JobStatus::Queued
    })
    .await;
    assert_eq!(
        state.jobs_store.portable_model_binding(&retry_id).unwrap(),
        Some(frozen)
    );
}
