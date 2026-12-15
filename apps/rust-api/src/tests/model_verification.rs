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
    file: String,
    pinned: Vec<u8>,
}

/// How the pinned model's file sits in its snapshot.
#[derive(Clone, Copy, PartialEq)]
enum Layout {
    /// A regular file.
    PlainFile,
    /// A link into the repository's content-addressed `blobs/<sha>`, as the Hugging Face hub
    /// stores every file.
    #[cfg(unix)]
    HubBlob,
}

impl Fixture {
    fn new(pinned: &[u8]) -> Self {
        Self::with_layout(pinned, FILE, Layout::PlainFile)
    }

    /// `file` is the model file's path within its snapshot.
    fn with_layout(pinned: &[u8], file: &str, layout: Layout) -> Self {
        let hf_cache = isolate_hf_cache();
        let temp = tempfile::tempdir().unwrap();
        let manifests = temp.path().join("config/manifests");
        std::fs::create_dir_all(&manifests).unwrap();
        let data_dir = test_settings(&temp).data_dir;
        // A second, user-registered model whose files are a local directory with no publisher.
        let local = data_dir.join("models/local-tts");
        std::fs::create_dir_all(&local).unwrap();
        std::fs::write(local.join(FILE), WEIGHTS).unwrap();
        std::fs::write(
            manifests.join("user.models.jsonc"),
            json!({"schemaVersion":2,"models":[{"id":"custom_tts","name":"Custom TTS",
                "type":"audio","family":"kokoro","adapter":"kokoro","downloads":[{
                "provider":"huggingface","repo":REPO,"revision":revision(),"files":[file]}]},
                {"id":"local_tts","name":"Local TTS","type":"audio","family":"kokoro",
                "adapter":"kokoro","catalogScope":"user","downloads":[],
                "paths":{"model":local}}]})
            .to_string(),
        )
        .unwrap();
        let repo_cache =
            sceneworks_core::hf_home::huggingface_repo_cache_path(&data_dir, REPO).unwrap();
        let weights = repo_cache.join("snapshots").join(revision()).join(file);
        std::fs::create_dir_all(weights.parent().unwrap()).unwrap();
        let stored = match layout {
            Layout::PlainFile => weights.clone(),
            #[cfg(unix)]
            Layout::HubBlob => {
                let blob = repo_cache
                    .join("blobs")
                    .join(sceneworks_core::hashing::sha256_bytes(WEIGHTS));
                std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
                // Relative, as the hub links it: up from the file's directory to the repo cache.
                let up = "../".repeat(file.split('/').count() + 1);
                let target = format!("{up}blobs/{}", blob.file_name().unwrap().to_str().unwrap());
                std::os::unix::fs::symlink(target, &weights).unwrap();
                blob
            }
        };
        std::fs::write(&stored, WEIGHTS).unwrap();
        // Older than the verified-source stamp's racy window, so a recorded verdict stands.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&stored)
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
                "resolvedFiles":[file]})
            .to_string(),
        )
        .unwrap();
        Self {
            _hf_cache: hf_cache,
            temp,
            weights: std::fs::canonicalize(weights).unwrap(),
            file: file.to_owned(),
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
            relative_path: self.file.clone().into(),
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
    create_audio_job_in(app, &project["id"]).await
}

async fn create_audio_job_in(app: &axum::Router, project_id: &Value) -> Value {
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({"projectId": project_id, "model": "custom_tts", "prompt": "hello"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    job
}

/// Wait until `count` background verifications of this API have applied their outcome.
pub(crate) async fn wait_for_background_verifications(state: &crate::AppState, count: u64) {
    let hooks = &state.test_hooks;
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let notified = hooks.model_verification_completed_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if hooks
                .model_verification_completed
                .load(std::sync::atomic::Ordering::SeqCst)
                >= count
            {
                return;
            }
            notified.await;
        }
    })
    .await
    .expect("the background verifications finished");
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

/// A worker on this host's route advertises its lane: a Candle worker carries the `candle`
/// capability, as the shipped Candle worker does, or no Candle route treats it as Candle.
fn worker_is_candle() -> bool {
    !matches!(claim_route(), TestPortableRoute::MlxMacos)
}

async fn claim(app: &axum::Router) -> Value {
    let mut capabilities = vec!["gpu", "audio_generate"];
    if worker_is_candle() {
        capabilities.push("candle");
    }
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration("verify-worker", &capabilities, claim_route()),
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

/// SW-7528: the hub stores every snapshot file as a link into `blobs/<sha>`, and verification reads
/// the blob; the progress line still names the file by its path in the snapshot, never the digest.
#[cfg(unix)]
#[tokio::test]
async fn verification_progress_names_a_hub_blob_by_its_snapshot_path() {
    const NESTED: &str = "transformer/diffusion_pytorch_model-00001-of-00004.safetensors";
    let fixture = Fixture::with_layout(WEIGHTS, NESTED, Layout::HubBlob);
    let digest = sceneworks_core::hashing::sha256_bytes(WEIGHTS);
    assert_eq!(
        fixture.weights.file_name().unwrap().to_str(),
        Some(digest.as_str()),
        "verification reads the blob"
    );
    let (app, state, open_metadata) = fixture.app(Duration::ZERO);
    let mut events = state.events.subscribe();
    let job = create_audio_job(&app).await;
    assert_eq!(job["status"], "pending_verification", "{job}");
    let job_id = job["id"].as_str().unwrap().to_owned();
    open_metadata.send(true).unwrap();
    wait_for_job(&state, &job_id, |job| {
        job.status == crate::JobStatus::Queued
    })
    .await;
    let mut messages = Vec::new();
    while let Ok(Some(event)) = tokio::time::timeout(Duration::from_secs(1), events.next()).await {
        let data: Value = serde_json::from_str(&event.data).unwrap();
        if event.event == "job.updated"
            && data["id"] == job_id
            && data["status"] == "pending_verification"
            && data["progress"]
                .as_f64()
                .is_some_and(|progress| progress > 0.0)
        {
            messages.push(data["message"].as_str().unwrap_or_default().to_owned());
        }
    }
    assert_eq!(
        messages.last().map(String::as_str),
        Some(
            format!(
                "Verifying model files — {len}.0 / {len}.0 bytes ({NESTED})",
                len = WEIGHTS.len()
            )
            .as_str()
        ),
        "{messages:?}"
    );
    assert!(
        messages.iter().all(|message| !message.contains(&digest)),
        "{messages:?}"
    );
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
    wait_for_background_verifications(&state, 1).await;
    assert_eq!(fixture.reads(), reads + 1, "the verification still ran");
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

/// Two Generate requests for one model whose files have no verdict yet: the second request's
/// verification waits for the first one's read of each file and takes its digest, so every file
/// is read once, and both jobs queue.
#[tokio::test]
async fn two_concurrent_requests_for_one_unverified_model_read_each_file_once() {
    use sceneworks_core::verified_source_cache::{held_reads, shared_hash_waits};
    let fixture = Fixture::new(WEIGHTS);
    let (app, state, open_metadata) = fixture.app(Duration::ZERO);
    let (_, project) = create_project(app.clone(), &"Two requests").await;
    let reads = fixture.reads();
    let waits = shared_hash_waits::of(&fixture.weights);
    // The first read of the file stays open until the second verification has joined it.
    let held = held_reads::hold(&fixture.weights);
    let (first, second) = tokio::join!(
        create_audio_job_in(&app, &project["id"]),
        create_audio_job_in(&app, &project["id"])
    );
    for job in [&first, &second] {
        assert_eq!(job["status"], "pending_verification", "{job}");
    }
    open_metadata.send(true).unwrap();
    for _ in 0..1000 {
        if shared_hash_waits::of(&fixture.weights) > waits {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    drop(held);
    for job in [&first, &second] {
        let id = job["id"].as_str().unwrap();
        wait_for_job(&state, id, |job| job.status == crate::JobStatus::Queued).await;
    }
    assert_eq!(fixture.reads(), reads + 1, "the file is read once for both");
}

/// A worker on this host's route that holds the local model's bytes, so a request can bind them.
fn register_local_source_worker(state: &crate::AppState) {
    use sceneworks_core::model_artifacts::portable_binding::{
        portable_file_ledger_sha256, PortableSourceClaim, PortableSourceProvenance,
    };
    let files = vec![PortableArtifactFile {
        relative_path: FILE.into(),
        size_bytes: WEIGHTS.len() as u64,
        sha256: sha(WEIGHTS),
    }];
    let source_id = sceneworks_core::portable_sources::registered_digest_claim_id(
        "model",
        "local_tts",
        None,
        &portable_file_ledger_sha256(&files).unwrap(),
    )
    .unwrap();
    let claim =
        PortableSourceClaim::new(source_id, PortableSourceProvenance::OperatorOverride, files)
            .unwrap();
    let (gpu_id, platform) = match claim_route() {
        TestPortableRoute::MlxMacos => ("mlx", "macos"),
        TestPortableRoute::CandleLinux => ("0", "linux"),
        TestPortableRoute::CandleWindows => ("0", "windows"),
    };
    let mut capabilities = vec![
        sceneworks_core::contracts::WorkerCapability::Gpu,
        sceneworks_core::contracts::WorkerCapability::AudioGenerate,
    ];
    if worker_is_candle() {
        capabilities.push(sceneworks_core::contracts::WorkerCapability::Unknown(
            "candle".into(),
        ));
    }
    state
        .jobs_store
        .register_worker_with_portable_sources(
            sceneworks_core::jobs_store::RegisterWorker {
                worker_id: "local-source-worker".into(),
                gpu_id: gpu_id.into(),
                gpu_name: None,
                capabilities,
                loaded_models: vec![],
                utilization: None,
            },
            Some(platform),
            Some(&[claim]),
        )
        .unwrap();
}

/// A job canceled while its files were still being verified froze no bytes. Its retry is admitted
/// afresh, exactly as a new submission, even for a local model with no publisher, whose
/// historical (unbound) replay would be refused for having no immutable byte authority.
#[tokio::test]
async fn a_retry_of_a_job_canceled_while_verifying_is_admitted_afresh() {
    let fixture = Fixture::new(WEIGHTS);
    let (app, state, open_metadata) = fixture.app(Duration::ZERO);
    register_local_source_worker(&state);
    let (_, project) = create_project(app.clone(), &"Local retry").await;
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/audio/jobs",
        json!({"projectId": project["id"], "model": "local_tts", "prompt": "hello"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["status"], "pending_verification", "{job}");
    let job_id = job["id"].as_str().unwrap().to_owned();
    let (status, canceled) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{canceled}");
    open_metadata.send(true).unwrap();
    wait_for_background_verifications(&state, 1).await;

    *state.test_hooks.model_verification_inline_wait.lock() =
        Some(crate::server::DEFAULT_MODEL_VERIFICATION_INLINE_WAIT);
    let (status, retry) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{retry}");
    assert_eq!(retry["status"], "queued", "{retry}");
    assert!(state
        .jobs_store
        .portable_model_binding(retry["id"].as_str().unwrap())
        .unwrap()
        .is_some());
}

/// A verified binding the store refuses to record fails the job with that error instead of
/// leaving it `pending_verification`.
#[tokio::test]
async fn a_verified_binding_the_store_refuses_fails_the_job() {
    let fixture = Fixture::new(WEIGHTS);
    let (_app, state, open_metadata) = fixture.app(Duration::ZERO);
    let job = state
        .jobs_store
        .create_job(crate::CreateJob {
            job_type: crate::JobType::ModelDownload,
            project_id: None,
            project_name: None,
            payload: serde_json::Map::new(),
            requested_gpu: "auto".to_owned(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: Some(crate::JobStatus::PendingVerification),
            memory_warning: None,
        })
        .unwrap();
    let admitted = crate::model_verification::admit(&state, async {
        Ok(Some(json!({"not": "a portable binding"})))
    })
    .await
    .unwrap();
    assert!(matches!(
        admitted,
        crate::model_verification::AdmittedBinding::Pending(_)
    ));
    admitted.continue_for(&state, &job);
    open_metadata.send(true).unwrap();
    wait_for_background_verifications(&state, 1).await;
    let failed = state.jobs_store.get_job(&job.id).unwrap();
    assert_eq!(failed.status, crate::JobStatus::Failed, "{failed:?}");
    assert!(
        failed
            .error
            .as_deref()
            .unwrap_or_default()
            .starts_with("Could not record the verified model files"),
        "{failed:?}"
    );
}

/// The same for a prompt-to-vector workflow: a verified binding its parent cannot record fails
/// the parent instead of leaving it waiting in `pending_workflow` for a binding.
#[tokio::test]
async fn a_verified_workflow_binding_the_store_refuses_fails_the_parent() {
    let fixture = Fixture::new(WEIGHTS);
    let (_app, state, _open_metadata) = fixture.app(Duration::ZERO);
    let parent = state
        .jobs_store
        .create_job(crate::CreateJob {
            job_type: crate::JobType::VectorGenerate,
            project_id: None,
            project_name: None,
            payload: json!({"workflow": {"kind": "create_from_prompt", "childJobId": null}})
                .as_object()
                .unwrap()
                .clone(),
            requested_gpu: "auto".to_owned(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: Some(crate::JobStatus::PendingWorkflow),
            memory_warning: None,
        })
        .unwrap();
    crate::generation::finish_vector_parent_verification(
        &state,
        &parent.id,
        Ok(Some(json!({"not": "a portable binding"}))),
    )
    .await;
    let failed = state.jobs_store.get_job(&parent.id).unwrap();
    assert_eq!(failed.status, crate::JobStatus::Failed, "{failed:?}");
    assert!(
        failed
            .error
            .as_deref()
            .unwrap_or_default()
            .starts_with("Could not record the verified model files"),
        "{failed:?}"
    );
}

/// A source-proof timeout recorded on a job that already exists asks for a retry of that job,
/// not a new Generate; any other verification error is recorded as it is.
#[test]
fn a_background_verification_timeout_asks_to_retry_the_job() {
    let timeout = crate::portable_admission::background_verification_error(
        crate::portable_admission::source_capture_timeout(),
    );
    assert!(
        timeout.detail.contains("retry the job"),
        "{}",
        timeout.detail
    );
    assert!(
        !timeout.detail.contains("retry Generate"),
        "{}",
        timeout.detail
    );
    let other = crate::portable_admission::background_verification_error(
        crate::ApiError::bad_request("model.safetensors does not match its pinned SHA-256"),
    );
    assert_eq!(
        other.detail,
        "model.safetensors does not match its pinned SHA-256"
    );
}
