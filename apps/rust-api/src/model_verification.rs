//! Model-file verification that outlasts its request (SW-7527).
//!
//! A job-creating request binds the exact installed model files it admits (portable admission).
//! On a data dir with no verification records that means hashing every weight file, which for a
//! large model takes minutes. The request starts that verification at once and waits
//! [`Settings::model_verification_inline_wait`](crate::Settings) for it: a verification that
//! finishes in time creates the job exactly as before (including an immediate 4xx for missing or
//! mismatched files). One that does not creates the job in `pending_verification` without a
//! binding, answers the request, and keeps the same verification running here. When it finishes,
//! the job is bound and queued in one store transaction, or failed with the verification's own
//! message. A `pending_verification` job is never claimable, shows `Verifying model files` progress,
//! cancels like a queued job, and restarts its verification after an API restart.
use super::*;
use sceneworks_core::verification_progress::{VerificationProgress, VerificationProgressSink};
use std::future::Future;
use std::time::Duration;
use tokio::task::JoinHandle;

/// The shortest interval between two progress writes for one verifying job.
const PROGRESS_INTERVAL: Duration = Duration::from_secs(1);

tokio::task_local! {
    /// The progress sink of the verification this task runs, if any. Blocking hash tasks install
    /// it on their thread ([`progress_sink`]).
    static VERIFICATION_PROGRESS: VerificationProgressSink;
}

/// The verification progress sink of the current task, for a blocking task to install on its
/// thread. `None` outside a verification started here.
pub(crate) fn progress_sink() -> Option<VerificationProgressSink> {
    VERIFICATION_PROGRESS.try_with(Clone::clone).ok()
}

/// The latest progress observation of one verification, shared by its hashing threads and the
/// task that publishes it.
#[derive(Default)]
struct ProgressCell {
    latest: Mutex<Option<VerificationProgress>>,
    changed: tokio::sync::Notify,
}

impl ProgressCell {
    fn set(&self, progress: VerificationProgress) {
        *self.latest.lock() = Some(progress);
        self.changed.notify_one();
    }

    fn latest(&self) -> Option<VerificationProgress> {
        self.latest.lock().clone()
    }
}

/// The portable binding a job-creating request admitted: verified within the request, or still
/// being verified.
pub(crate) enum AdmittedBinding {
    /// Verified inside the request: create the job exactly as before.
    Ready(Option<Value>),
    /// Still verifying: create the job in `pending_verification` without a binding, then hand it
    /// to [`AdmittedBinding::continue_for`].
    Pending(PendingVerification),
}

impl AdmittedBinding {
    /// The binding to create the job with now: the verified one, or none while verification runs.
    pub(crate) fn binding(&self) -> Option<&Value> {
        match self {
            Self::Ready(binding) => binding.as_ref(),
            Self::Pending(_) => None,
        }
    }

    /// The status to create the job in: `ready` once verified, else `pending_verification`.
    pub(crate) fn initial_status(&self, ready: Option<JobStatus>) -> Option<JobStatus> {
        match self {
            Self::Ready(_) => ready,
            Self::Pending(_) => Some(JobStatus::PendingVerification),
        }
    }

    /// After the job row exists: finish a pending verification in the background, then queue the
    /// job (or fail it with the verification error). A ready binding needs nothing more.
    pub(crate) fn continue_for(self, state: &AppState, job: &JobSnapshot) {
        if let Self::Pending(pending) = self {
            pending.finish(state.clone(), Completion::queue(job.id.clone()));
        }
    }
}

/// A verification still running after the request's inline wait.
pub(crate) struct PendingVerification {
    capture: JoinHandle<Result<Option<Value>, ApiError>>,
    progress: Arc<ProgressCell>,
}

/// Work that needs a job's verified binding in place (an Ideogram caption watcher, for one).
pub(crate) type OnBound = Box<dyn FnOnce(AppState, JobSnapshot) + Send>;

/// What a finished background verification does with its job.
pub(crate) enum Completion {
    /// Promote a `pending_verification` job to `next` with its binding, then run `then` on the
    /// promoted job (or fail the job with the verification error).
    Promote {
        job_id: String,
        next: JobStatus,
        then: Option<OnBound>,
    },
    /// Bind a prompt-to-vector workflow parent that waits in `pending_workflow` for its raster
    /// child (or fail the workflow with the verification error).
    WorkflowParent { parent_id: String },
}

impl Completion {
    pub(crate) fn queue(job_id: String) -> Self {
        Self::Promote {
            job_id,
            next: JobStatus::Queued,
            then: None,
        }
    }
}

/// Start `capture` with a progress sink and wait for it up to the inline budget.
pub(crate) async fn admit<F>(state: &AppState, capture: F) -> Result<AdmittedBinding, ApiError>
where
    F: Future<Output = Result<Option<Value>, ApiError>> + Send + 'static,
{
    #[cfg(test)]
    let capture = {
        let gate = state.test_hooks.model_verification_gate.lock().clone();
        async move {
            if let Some(mut gate) = gate {
                let _ = gate.wait_for(|open| *open).await;
            }
            capture.await
        }
    };
    let mut pending = start(capture);
    match tokio::time::timeout(
        state.settings.model_verification_inline_wait,
        &mut pending.capture,
    )
    .await
    {
        Ok(joined) => Ok(AdmittedBinding::Ready(joined_capture(joined)?)),
        Err(_) => Ok(AdmittedBinding::Pending(pending)),
    }
}

/// [`admit`] for the ordinary admission capture of `job_type` + `payload`.
pub(crate) async fn admit_portable_binding(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
    requested_gpu: &str,
) -> Result<AdmittedBinding, ApiError> {
    let capture = capture_binding_value(
        state.clone(),
        job_type.clone(),
        payload.clone(),
        requested_gpu.to_owned(),
    );
    admit(state, capture).await
}

/// The portable admission capture, serialized for the store.
pub(crate) async fn capture_binding_value(
    state: AppState,
    job_type: JobType,
    payload: JsonObject,
    requested_gpu: String,
) -> Result<Option<Value>, ApiError> {
    crate::portable_admission::capture_portable_model_binding(
        &state,
        &job_type,
        &payload,
        &requested_gpu,
    )
    .await?
    .map(serde_json::to_value)
    .transpose()
    .map_err(|error| ApiError::internal(format!("Serialize portable model binding: {error}")))
}

fn start<F>(capture: F) -> PendingVerification
where
    F: Future<Output = Result<Option<Value>, ApiError>> + Send + 'static,
{
    let progress = Arc::new(ProgressCell::default());
    let sink = VerificationProgressSink::new({
        let progress = progress.clone();
        move |update| progress.set(update)
    });
    PendingVerification {
        capture: tokio::spawn(VERIFICATION_PROGRESS.scope(sink, capture)),
        progress,
    }
}

fn joined_capture(
    joined: Result<Result<Option<Value>, ApiError>, tokio::task::JoinError>,
) -> Result<Option<Value>, ApiError> {
    joined.map_err(|error| {
        ApiError::internal(format!("Model-file verification task failed: {error}"))
    })?
}

impl PendingVerification {
    /// Keep verifying in a detached task, publishing progress on the job, then apply `completion`.
    pub(crate) fn finish(self, state: AppState, completion: Completion) {
        tokio::spawn(async move {
            let publish_progress = match &completion {
                Completion::Promote { job_id, .. } => Some(job_id.clone()),
                Completion::WorkflowParent { .. } => None,
            };
            let outcome = self.wait(&state, publish_progress.as_deref()).await;
            complete(&state, completion, outcome).await;
        });
    }

    /// Wait for the capture, writing its progress on `job_id` (when given) at most once per
    /// [`PROGRESS_INTERVAL`], and always once more for the last observation before it returns.
    async fn wait(
        mut self,
        state: &AppState,
        job_id: Option<&str>,
    ) -> Result<Option<Value>, ApiError> {
        let mut published = None;
        let mut next_write = tokio::time::Instant::now();
        loop {
            tokio::select! {
                joined = &mut self.capture => {
                    if let Some(job_id) = job_id {
                        write_progress(state, job_id, &self.progress, &mut published).await;
                    }
                    return joined_capture(joined);
                }
                () = self.progress.changed.notified() => {}
            }
            tokio::select! {
                joined = &mut self.capture => {
                    if let Some(job_id) = job_id {
                        write_progress(state, job_id, &self.progress, &mut published).await;
                    }
                    return joined_capture(joined);
                }
                () = tokio::time::sleep_until(next_write) => {}
            }
            if let Some(job_id) = job_id {
                write_progress(state, job_id, &self.progress, &mut published).await;
            }
            next_write = tokio::time::Instant::now() + PROGRESS_INTERVAL;
        }
    }
}

/// Write the latest progress observation on a `pending_verification` job when it changed since
/// the last write, and publish the updated job.
async fn write_progress(
    state: &AppState,
    job_id: &str,
    progress: &ProgressCell,
    published: &mut Option<VerificationProgress>,
) {
    let Some(latest) = progress.latest() else {
        return;
    };
    if published.as_ref() == Some(&latest) {
        return;
    }
    let written = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        let latest = latest.clone();
        move |store, _timeout| {
            store.update_pending_verification_progress(&job_id, latest.fraction, &latest.message)
        }
    })
    .await;
    match written {
        Ok(transition) => {
            *published = Some(latest);
            if transition.changed {
                publish(state, "job.updated", &public_job_snapshot(transition.job));
            }
        }
        // Progress is informational: the verification and its promotion carry on, and the next
        // observation tries the write again.
        Err(error) => tracing::warn!(
            event = "model_verification_progress_write_failed",
            job = %job_id,
            error = %error.detail,
            "could not record model-file verification progress"
        ),
    }
}

async fn complete(
    state: &AppState,
    completion: Completion,
    outcome: Result<Option<Value>, ApiError>,
) {
    match completion {
        Completion::Promote { job_id, next, then } => {
            promote_or_fail(state, &job_id, next, then, outcome).await
        }
        Completion::WorkflowParent { parent_id } => {
            crate::generation::finish_vector_parent_verification(state, &parent_id, outcome).await
        }
    }
}

async fn promote_or_fail(
    state: &AppState,
    job_id: &str,
    next: JobStatus,
    then: Option<OnBound>,
    outcome: Result<Option<Value>, ApiError>,
) {
    let verified = outcome.is_ok();
    let transition = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _timeout| match outcome {
            Ok(binding) => store.promote_pending_verification_job(&job_id, binding.as_ref(), next),
            Err(error) => store.fail_pending_verification_job(&job_id, &error.detail),
        }
    })
    .await;
    match transition {
        Ok(transition) if transition.changed => {
            tracing::info!(
                event = "model_verification_finished",
                job = %job_id,
                verified,
                status = %transition.job.status.as_str(),
                "model-file verification finished in the background"
            );
            publish(
                state,
                "job.updated",
                &public_job_snapshot(transition.job.clone()),
            );
            request_queue_publish(state);
            if verified {
                if let Some(then) = then {
                    then(state.clone(), transition.job);
                }
            }
        }
        // The job left `pending_verification` first (canceled): it keeps its status. The
        // verification's records stay, so a later submission reuses them.
        Ok(transition) => tracing::info!(
            event = "model_verification_promotion_skipped",
            job = %job_id,
            status = %transition.job.status.as_str(),
            "job left pending_verification before its verification finished"
        ),
        // The job stays `pending_verification` (never claimable); startup recovery verifies it
        // again on the next API restart.
        Err(error) => tracing::error!(
            event = "model_verification_promotion_failed",
            job = %job_id,
            error = %error.detail,
            "could not record the outcome of a background model-file verification"
        ),
    }
}

/// Restart the verification of every job an API restart left in `pending_verification`, and of
/// every prompt-to-vector workflow parent still waiting for its binding.
pub(crate) fn spawn_recovery(state: AppState) {
    tokio::spawn(async move {
        let pending = store_call(state.clone(), |store, _timeout| {
            Ok((
                store.pending_verification_jobs()?,
                store.unbound_pending_workflow_jobs()?,
            ))
        })
        .await;
        let (jobs, parents) = match pending {
            Ok(pending) => pending,
            Err(error) => {
                tracing::error!(
                    event = "model_verification_recovery_failed",
                    error = %error.detail,
                    "could not list jobs whose model-file verification was interrupted"
                );
                return;
            }
        };
        for job in jobs {
            tracing::info!(
                event = "model_verification_resumed",
                job = %job.id,
                "restarting the model-file verification interrupted by an API restart"
            );
            resume(state.clone(), job, Completion::queue);
        }
        for parent in parents {
            if crate::generation::is_vector_prompt_workflow_parent(&parent) {
                resume(state.clone(), parent, |parent_id| {
                    Completion::WorkflowParent { parent_id }
                });
            }
        }
    });
}

/// Verify `job` again from its persisted request: a frozen replay re-verifies the binding written
/// with it, any other job captures its binding afresh, exactly as the request did.
fn resume(state: AppState, job: JobSnapshot, completion: impl FnOnce(String) -> Completion) {
    let job_id = job.id.clone();
    let capture = {
        let state = state.clone();
        async move {
            let frozen = store_call(state.clone(), {
                let job_id = job.id.clone();
                move |store, _timeout| store.portable_model_binding(&job_id)
            })
            .await?;
            match frozen {
                Some(frozen) => {
                    crate::jobs::verify_frozen_replay(
                        &state,
                        &job.job_type,
                        &job.payload,
                        &job.requested_gpu,
                        &frozen,
                    )
                    .await?;
                    Ok(Some(frozen))
                }
                None => {
                    capture_binding_value(state, job.job_type, job.payload, job.requested_gpu).await
                }
            }
        }
    };
    start(capture).finish(state, completion(job_id));
}
