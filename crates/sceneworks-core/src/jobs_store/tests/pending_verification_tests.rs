//! SW-7527: a job whose model files the API is still verifying waits in `pending_verification`,
//! unclaimable, until the API binds and queues it, fails it, or the user cancels it.
use super::*;
use serde_json::json;

fn store() -> (tempfile::TempDir, JobsStore) {
    let directory = tempfile::tempdir().expect("temp directory");
    let store = JobsStore::new(directory.path().join("jobs.db"));
    store.initialize().expect("store initializes");
    (directory, store)
}

/// A model-free job, so a worker may claim it without a portable binding once it is queued.
fn verifying_download(store: &JobsStore) -> JobSnapshot {
    store
        .create_job(CreateJob {
            job_type: JobType::ModelDownload,
            project_id: None,
            project_name: None,
            payload: json!({"model": "example", "repo": "fixture/model", "files": ["weights"]})
                .as_object()
                .expect("payload object")
                .clone(),
            requested_gpu: "auto".to_owned(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: Some(JobStatus::PendingVerification),
            memory_warning: None,
        })
        .expect("job creates in pending_verification")
}

fn register_download_worker(store: &JobsStore) {
    store
        .register_worker(RegisterWorker {
            worker_id: "w".into(),
            gpu_id: "gpu-0".into(),
            gpu_name: None,
            capabilities: vec![crate::contracts::WorkerCapability::ModelDownload],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");
}

#[test]
fn a_verifying_job_is_unclaimable_until_promoted_and_survives_a_restart_sweep() {
    let (_directory, store) = store();
    let job = verifying_download(&store);
    assert_eq!(job.status, JobStatus::PendingVerification);
    assert_eq!(job.stage, ProgressStage::PendingVerification);
    assert_eq!(job.message, "Verifying model files.");
    register_download_worker(&store);
    assert_eq!(store.claim_next_job("w").expect("claim scan"), None);

    let progress = store
        .update_pending_verification_progress(&job.id, 0.5, "Verifying model files — 1.0 / 2.0 GB")
        .expect("progress writes");
    assert!(progress.changed);
    assert_eq!(progress.job.progress.as_f64(), Some(0.5));
    assert_eq!(progress.job.message, "Verifying model files — 1.0 / 2.0 GB");

    // The API restarts this job's verification; the core sweep neither interrupts nor queues it.
    assert!(store
        .mark_interrupted_on_startup()
        .expect("restart sweep")
        .is_empty());
    assert_eq!(
        store.pending_verification_jobs().expect("recovery list")[0].id,
        job.id
    );

    let promoted = store
        .promote_pending_verification_job(&job.id, None, JobStatus::Queued)
        .expect("promotes");
    assert!(promoted.changed);
    assert_eq!(promoted.job.status, JobStatus::Queued);
    assert_eq!(promoted.job.progress.as_f64(), Some(0.0));
    assert_eq!(
        store.claim_next_job("w").expect("claim").map(|job| job.id),
        Some(job.id.clone())
    );
    let again = store
        .promote_pending_verification_job(&job.id, None, JobStatus::Queued)
        .expect("a second promotion is a no-op");
    assert!(!again.changed);
}

#[test]
fn promotion_writes_the_verified_binding_with_the_status() {
    let (_directory, store) = store();
    let job = verifying_download(&store);
    let binding = super::portable_binding_tests::binding();
    let promoted = store
        .promote_pending_verification_job(&job.id, Some(&binding), JobStatus::PendingCaption)
        .expect("promotes");
    assert_eq!(promoted.job.status, JobStatus::PendingCaption);
    assert_eq!(
        store
            .portable_model_binding(&job.id)
            .expect("binding reads"),
        Some(binding)
    );
    assert!(store
        .promote_pending_verification_job(&job.id, None, JobStatus::Running)
        .is_err());
}

#[test]
fn a_canceled_or_failed_verification_job_is_never_promoted() {
    let (_directory, store) = store();
    let canceled = verifying_download(&store);
    assert_eq!(
        store.cancel_job(&canceled.id).expect("cancels").status,
        JobStatus::Canceled
    );
    let promotion = store
        .promote_pending_verification_job(&canceled.id, None, JobStatus::Queued)
        .expect("guarded promotion");
    assert!(!promotion.changed);
    assert_eq!(promotion.job.status, JobStatus::Canceled);
    assert!(
        !store
            .fail_pending_verification_job(&canceled.id, "late failure")
            .expect("guarded failure")
            .changed
    );

    let failed = verifying_download(&store);
    let failure = store
        .fail_pending_verification_job(&failed.id, "installed weights.safetensors differs")
        .expect("fails");
    assert!(failure.changed);
    assert_eq!(failure.job.status, JobStatus::Failed);
    assert_eq!(
        failure.job.error.as_deref(),
        Some("installed weights.safetensors differs")
    );
    assert!(
        !store
            .promote_pending_verification_job(&failed.id, None, JobStatus::Queued)
            .expect("guarded promotion")
            .changed
    );
    register_download_worker(&store);
    assert_eq!(store.claim_next_job("w").expect("claim scan"), None);
}

/// A client-id repeat that arrives after the first request created its job in
/// `pending_verification` is the same operation: the repeat's own verification may already have
/// finished, but the stored job has no binding until its own finishes. A repeat once the job left
/// verification without a binding is still refused.
#[test]
fn an_idempotent_repeat_during_verification_returns_the_verifying_job() {
    let (_directory, store) = store();
    let request = || CreateJob {
        job_type: JobType::ModelDownload,
        project_id: None,
        project_name: None,
        payload: json!({"model": "example", "repo": "fixture/model", "files": ["weights"]})
            .as_object()
            .expect("payload object")
            .clone(),
        requested_gpu: "auto".to_owned(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    };
    let verifying = store
        .create_job_verifying_once(
            request(),
            None,
            None,
            JobStatus::Queued,
            Some("client-1"),
            false,
        )
        .expect("verifying job creates");
    assert_eq!(verifying.status, JobStatus::PendingVerification);
    let binding = json!({"verified": "elsewhere"});
    let repeat = store
        .create_job_with_portable_binding_once(
            request(),
            None,
            None,
            Some(&binding),
            Some("client-1"),
            false,
        )
        .expect("a bound repeat during verification is the same job");
    assert_eq!(repeat.id, verifying.id);
    let repeat = store
        .create_job_verifying_once(
            request(),
            None,
            None,
            JobStatus::Queued,
            Some("client-1"),
            false,
        )
        .expect("a verifying repeat is the same job");
    assert_eq!(repeat.id, verifying.id);

    store.cancel_job(&verifying.id).expect("cancels");
    let refused = store.create_job_with_portable_binding_once(
        request(),
        None,
        None,
        Some(&binding),
        Some("client-1"),
        false,
    );
    assert!(
        matches!(&refused, Err(JobsStoreError::InvalidStatus(message)) if message == "Idempotent job authorization changed"),
        "{refused:?}"
    );
}
