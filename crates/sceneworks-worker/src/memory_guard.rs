//! In-process MLX runtime memory guard (SW-7426 / E12).
//!
//! While an MLX job runs, a dedicated polling thread reads macOS system memory pressure and the
//! worker's physical footprint (`proc_pid_rusage` `ri_phys_footprint`) ~4x/sec:
//! - Elevated (`Warning`) pressure does NOT stop the job.
//! - Critical (`Critical`) pressure records a typed [`OutOfMemoryFailure`] (naming peak footprint,
//!   minimum, and budget), cancels the job cooperatively via its registered [`gen_core::CancelFlag`]
//!   handles (no signal mid-Metal-command-buffer), and writes the handoff file
//!   [`sceneworks_core::app_paths::mlx_oom_guard_file`] so the desktop supervisor's last-resort
//!   watchdog can terminate and restart ONLY the MLX worker if pressure stays critical past the
//!   ~10s grace period (D13).
//! - Once the job stops cooperatively, the worker drops its cached models, clears the handoff file,
//!   fails the job with `WorkerError::OutOfMemory(failure)`, and stays up to run the next job.
#![cfg_attr(not(any(target_os = "macos", test)), allow(dead_code, unused_imports))]

use std::future::Future;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use sceneworks_core::contracts::JobSnapshot;
#[cfg(all(target_os = "macos", not(test)))]
use sceneworks_core::memory_guard::MLX_MEMORY_GUARD_POLL_INTERVAL;
pub(crate) use sceneworks_core::memory_guard::{
    clear_mlx_oom_guard_state, write_mlx_oom_guard_state, MemoryProbe, MemorySample,
    MlxOomGuardState, OutOfMemoryFailure,
};
use serde_json::Value;

use crate::Settings;

/// Reason a running job's cooperative cancel flag was tripped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CancelReason {
    UserOrShutdown,
    OutOfMemory(OutOfMemoryFailure),
}

/// Known minimum and budget memory bounds (bytes) for the active job, surfaced in
/// [`OutOfMemoryFailure`] when critical pressure stops the run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct JobMemoryContext {
    pub minimum_bytes: Option<u64>,
    pub budget_bytes: Option<u64>,
}

struct GuardState {
    job_id: String,
    worker_id: String,
    backend: String,
    minimum_bytes: Option<u64>,
    budget_bytes: Option<u64>,
    peak_footprint_bytes: u64,
    triggered: Option<OutOfMemoryFailure>,
    canceled_intercepted: bool,
    cancel_flags: Vec<gen_core::CancelFlag>,
    handoff_path: Option<PathBuf>,
    triggered_at_unix_ms: u64,
    last_handoff_peak_bytes: u64,
}

struct GuardInner {
    state: Mutex<GuardState>,
    stop: Mutex<bool>,
    stop_cv: Condvar,
}

/// Shareable handle to the active job's in-process memory guard.
#[derive(Clone)]
pub(crate) struct MlxMemoryGuardHandle {
    inner: Arc<GuardInner>,
}

impl MlxMemoryGuardHandle {
    /// Attach a job/engine [`gen_core::CancelFlag`] to this guard so critical memory pressure
    /// trips it immediately without waiting for a heartbeat tick. If OOM cancellation has already
    /// fired, `flag` is cancelled at once.
    pub(crate) fn register_cancel_flag(&self, flag: &gen_core::CancelFlag) {
        let already_triggered = {
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            state.cancel_flags.push(flag.clone());
            state.triggered.is_some()
        };
        if already_triggered {
            flag.cancel();
        }
    }

    /// Record or refine the active job's minimum and/or budget (bytes) once admission prices it.
    pub(crate) fn update_memory_context(
        &self,
        minimum_bytes: Option<u64>,
        budget_bytes: Option<u64>,
    ) {
        let mut state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(min) = minimum_bytes {
            state.minimum_bytes = Some(min);
        }
        if let Some(budget) = budget_bytes {
            state.budget_bytes = Some(budget);
        }
        let updated_min = state.minimum_bytes;
        let updated_budget = state.budget_bytes;
        if let Some(failure) = state.triggered.as_mut() {
            failure.minimum_bytes = updated_min;
            failure.budget_bytes = updated_budget;
        }
    }

    pub(crate) fn is_oom_triggered(&self) -> bool {
        self.inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .triggered
            .is_some()
    }

    pub(crate) fn oom_failure(&self) -> Option<OutOfMemoryFailure> {
        let state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state.triggered.as_ref().map(|failure| {
            let mut snapshot = failure.clone();
            snapshot.peak_footprint_bytes = snapshot
                .peak_footprint_bytes
                .max(state.peak_footprint_bytes);
            snapshot.minimum_bytes = state.minimum_bytes;
            snapshot.budget_bytes = state.budget_bytes;
            snapshot
        })
    }

    pub(crate) fn cancel_reason(&self) -> CancelReason {
        match self.oom_failure() {
            Some(failure) => CancelReason::OutOfMemory(failure),
            None => CancelReason::UserOrShutdown,
        }
    }

    /// If critical pressure triggered OOM cancellation for `job_id`, mark that a downstream
    /// `JobStatus::Canceled` write was intercepted and return the typed [`OutOfMemoryFailure`].
    pub(crate) fn intercept_cancel_for_job(&self, job_id: &str) -> Option<OutOfMemoryFailure> {
        let mut state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if state.job_id != job_id {
            return None;
        }
        let failure = state.triggered.as_ref().map(|failure| {
            let mut snapshot = failure.clone();
            snapshot.peak_footprint_bytes = snapshot
                .peak_footprint_bytes
                .max(state.peak_footprint_bytes);
            snapshot.minimum_bytes = state.minimum_bytes;
            snapshot.budget_bytes = state.budget_bytes;
            snapshot
        })?;
        state.canceled_intercepted = true;
        Some(failure)
    }

    pub(crate) fn was_cancel_intercepted(&self) -> bool {
        self.inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .canceled_intercepted
    }

    #[cfg(test)]
    pub(crate) fn peak_footprint_bytes(&self) -> u64 {
        self.inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .peak_footprint_bytes
    }

    /// Process one [`MemorySample`] from the probe. Pure state transition (plus flag trips and
    /// handoff persistence when critical) so both the background polling thread and unit tests
    /// share the exact same logic.
    fn observe_sample(&self, sample: MemorySample) {
        let (flags_to_cancel, handoff_update, first_trigger_log) = {
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if sample.footprint_bytes > state.peak_footprint_bytes {
                state.peak_footprint_bytes = sample.footprint_bytes;
            }
            if !sample.pressure.is_critical() {
                return;
            }
            let peak = state.peak_footprint_bytes;
            let min_bytes = state.minimum_bytes;
            let budget_bytes = state.budget_bytes;
            if state.triggered.is_some() {
                let updated_failure = {
                    let existing = state.triggered.as_mut().expect("checked is_some");
                    existing.peak_footprint_bytes = peak;
                    existing.minimum_bytes = min_bytes;
                    existing.budget_bytes = budget_bytes;
                    existing.clone()
                };
                let handoff = if peak > state.last_handoff_peak_bytes {
                    state.last_handoff_peak_bytes = peak;
                    state.handoff_path.clone().map(|path| {
                        (
                            path,
                            MlxOomGuardState {
                                worker_pid: std::process::id(),
                                worker_id: state.worker_id.clone(),
                                job_id: state.job_id.clone(),
                                triggered_at_unix_ms: state.triggered_at_unix_ms,
                                failure: updated_failure,
                            },
                        )
                    })
                } else {
                    None
                };
                (Vec::new(), handoff, None)
            } else {
                let failure = OutOfMemoryFailure::new(
                    state.backend.clone(),
                    peak,
                    state.minimum_bytes,
                    state.budget_bytes,
                );
                let triggered_at = MlxOomGuardState::now_unix_ms();
                state.triggered = Some(failure.clone());
                state.triggered_at_unix_ms = triggered_at;
                state.last_handoff_peak_bytes = peak;
                let flags = state.cancel_flags.clone();
                let handoff = state.handoff_path.clone().map(|path| {
                    (
                        path,
                        MlxOomGuardState {
                            worker_pid: std::process::id(),
                            worker_id: state.worker_id.clone(),
                            job_id: state.job_id.clone(),
                            triggered_at_unix_ms: triggered_at,
                            failure: failure.clone(),
                        },
                    )
                });
                (flags, handoff, Some((state.job_id.clone(), failure)))
            }
        };

        // Persist the worker-to-desktop handoff BEFORE tripping the cooperative cancel flags so
        // the desktop watchdog (and any test observing `cancel.is_cancelled()`) immediately sees
        // the recorded state on disk with no write-after-cancel race.
        if let Some((path, handoff_state)) = handoff_update {
            if let Err(error) = write_mlx_oom_guard_state(&path, &handoff_state) {
                tracing::warn!(
                    event = "mlx_oom_guard_handoff_write_failed",
                    path = %path.display(),
                    error = %error,
                    "failed to write MLX OOM guard handoff file"
                );
            }
        }
        for flag in flags_to_cancel {
            flag.cancel();
        }
        if let Some((job_id, failure)) = first_trigger_log {
            tracing::warn!(
                event = "mlx_oom_guard_critical_pressure_cancel",
                jobId = %job_id,
                peakFootprintBytes = failure.peak_footprint_bytes,
                minimumBytes = failure.minimum_bytes,
                budgetBytes = failure.budget_bytes,
                error = %failure,
                "critical system memory pressure detected; cancelling MLX job cooperatively"
            );
        }
    }
}

/// Running guard session for one MLX job. Stops its polling thread and cleans its handoff file on
/// [`Self::finish`] or [`Drop`].
pub(crate) struct MlxMemoryGuardSession {
    handle: MlxMemoryGuardHandle,
    thread: Option<std::thread::JoinHandle<()>>,
    handoff_path: Option<PathBuf>,
}

impl MlxMemoryGuardSession {
    pub(crate) fn start(
        job_id: impl Into<String>,
        worker_id: impl Into<String>,
        initial_context: JobMemoryContext,
        probe: Arc<dyn MemoryProbe>,
        poll_interval: Duration,
        handoff_path: Option<PathBuf>,
    ) -> Self {
        let inner = Arc::new(GuardInner {
            state: Mutex::new(GuardState {
                job_id: job_id.into(),
                worker_id: worker_id.into(),
                backend: "mlx".to_owned(),
                minimum_bytes: initial_context.minimum_bytes,
                budget_bytes: initial_context.budget_bytes,
                peak_footprint_bytes: 0,
                triggered: None,
                canceled_intercepted: false,
                cancel_flags: Vec::new(),
                handoff_path: handoff_path.clone(),
                triggered_at_unix_ms: 0,
                last_handoff_peak_bytes: 0,
            }),
            stop: Mutex::new(false),
            stop_cv: Condvar::new(),
        });
        let handle = MlxMemoryGuardHandle {
            inner: Arc::clone(&inner),
        };
        let thread_handle = handle.clone();
        let interval = poll_interval.max(Duration::from_millis(1));
        let thread = std::thread::Builder::new()
            .name("mlx-memory-guard".to_owned())
            .spawn(move || loop {
                thread_handle.observe_sample(probe.sample());
                let stopped = inner.stop.lock().unwrap_or_else(PoisonError::into_inner);
                if *stopped {
                    break;
                }
                let (stopped, _) = inner
                    .stop_cv
                    .wait_timeout(stopped, interval)
                    .unwrap_or_else(PoisonError::into_inner);
                if *stopped {
                    break;
                }
            })
            .ok();
        Self {
            handle,
            thread,
            handoff_path,
        }
    }

    /// Start the production MLX memory guard for `job` when running on an MLX worker on macOS (or
    /// when a test has scoped a stubbed [`TestMemoryGuardConfig`]).
    pub(crate) fn start_for_job(settings: &Settings, job: &JobSnapshot) -> Option<Self> {
        #[cfg(test)]
        if let Some(test_cfg) = current_test_guard_config() {
            let initial = extract_initial_memory_context(
                job,
                test_cfg
                    .default_budget_bytes
                    .or_else(default_mlx_budget_bytes),
            );
            let initial = JobMemoryContext {
                minimum_bytes: test_cfg.default_minimum_bytes.or(initial.minimum_bytes),
                budget_bytes: initial.budget_bytes,
            };
            return Some(Self::start(
                job.id.clone(),
                settings.worker_id.clone(),
                initial,
                test_cfg.probe,
                test_cfg.poll_interval,
                test_cfg.handoff_path,
            ));
        }

        if settings.gpu_id != "mlx" {
            return None;
        }
        #[cfg(all(target_os = "macos", not(test)))]
        {
            let initial = extract_initial_memory_context(job, default_mlx_budget_bytes());
            let handoff_path = Some(sceneworks_core::app_paths::mlx_oom_guard_file(
                &settings.config_dir,
            ));
            Some(Self::start(
                job.id.clone(),
                settings.worker_id.clone(),
                initial,
                Arc::new(sceneworks_core::memory_guard::SystemMemoryProbe::current_process()),
                MLX_MEMORY_GUARD_POLL_INTERVAL,
                handoff_path,
            ))
        }
        #[cfg(not(all(target_os = "macos", not(test))))]
        {
            let _ = (settings, job);
            None
        }
    }

    pub(crate) fn handle(&self) -> MlxMemoryGuardHandle {
        self.handle.clone()
    }

    fn stop_thread(&mut self) {
        {
            let mut stopped = self
                .handle
                .inner
                .stop
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *stopped = true;
            self.handle.inner.stop_cv.notify_all();
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        if let Some(path) = self.handoff_path.as_deref() {
            clear_mlx_oom_guard_state(path);
        }
    }

    /// Stop monitoring, clear any handoff file, and return `(oom_failure, cancel_intercepted)`.
    pub(crate) fn finish(mut self) -> (Option<OutOfMemoryFailure>, bool) {
        self.stop_thread();
        (
            self.handle.oom_failure(),
            self.handle.was_cancel_intercepted(),
        )
    }
}

impl Drop for MlxMemoryGuardSession {
    fn drop(&mut self) {
        self.stop_thread();
    }
}

tokio::task_local! {
    static ACTIVE_MEMORY_GUARD: Option<MlxMemoryGuardHandle>;
}

thread_local! {
    /// Per-thread fallback for [`ACTIVE_MEMORY_GUARD`], installed by
    /// [`crate::load_progress::Context::install`] (and [`install_thread_memory_guard`]) so owner OS
    /// threads (`generator_cache`, `transform_cache`, `refine_model_cache`) and instrumented
    /// `spawn_blocking` closures propagate Run-phase admission context cleanly with full test
    /// isolation.
    static THREAD_MEMORY_GUARD: std::cell::RefCell<Option<MlxMemoryGuardHandle>> =
        const { std::cell::RefCell::new(None) };
}

/// Process-wide fallback for single-active-job worker execution (production non-test builds) so
/// even uninstrumented `spawn_blocking` or OS threads outside [`ACTIVE_MEMORY_GUARD`] and
/// [`THREAD_MEMORY_GUARD`] still reach the active job's memory guard.
static PROCESS_ACTIVE_MEMORY_GUARD: Mutex<Option<MlxMemoryGuardHandle>> = Mutex::new(None);

pub(crate) struct ThreadMemoryGuardScope {
    previous: Option<MlxMemoryGuardHandle>,
}

impl Drop for ThreadMemoryGuardScope {
    fn drop(&mut self) {
        THREAD_MEMORY_GUARD.with(|slot| *slot.borrow_mut() = self.previous.take());
    }
}

pub(crate) fn install_thread_memory_guard(
    guard: Option<MlxMemoryGuardHandle>,
) -> ThreadMemoryGuardScope {
    ThreadMemoryGuardScope {
        previous: THREAD_MEMORY_GUARD.with(|slot| slot.replace(guard)),
    }
}

#[cfg_attr(test, allow(dead_code))]
struct ProcessActiveGuardScope<'a> {
    slot: &'a Mutex<Option<MlxMemoryGuardHandle>>,
    installed: Option<MlxMemoryGuardHandle>,
}

#[cfg_attr(test, allow(dead_code))]
impl<'a> ProcessActiveGuardScope<'a> {
    fn install_in(
        slot: &'a Mutex<Option<MlxMemoryGuardHandle>>,
        guard: Option<MlxMemoryGuardHandle>,
    ) -> Self {
        if let Some(ref handle) = guard {
            *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(handle.clone());
        }
        Self {
            slot,
            installed: guard,
        }
    }
}

impl Drop for ProcessActiveGuardScope<'_> {
    fn drop(&mut self) {
        if let Some(ref installed) = self.installed {
            let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if slot
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(&current.inner, &installed.inner))
            {
                *slot = None;
            }
        }
    }
}

fn resolve_active_memory_guard_with_fallback(
    fallback: &Mutex<Option<MlxMemoryGuardHandle>>,
) -> Option<MlxMemoryGuardHandle> {
    if let Ok(guard) = ACTIVE_MEMORY_GUARD.try_with(Clone::clone) {
        return guard;
    }
    if let Some(guard) = THREAD_MEMORY_GUARD.with(|slot| slot.borrow().clone()) {
        return Some(guard);
    }
    fallback
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// Resolve the active job's MLX memory guard from the current Tokio task, installed thread context,
/// or process-wide active-job fallback.
pub(crate) fn current_active_memory_guard() -> Option<MlxMemoryGuardHandle> {
    resolve_active_memory_guard_with_fallback(&PROCESS_ACTIVE_MEMORY_GUARD)
}

/// Scope `guard` as the active job's memory guard for the duration of `future`.
pub(crate) async fn with_active_memory_guard<F>(
    guard: Option<MlxMemoryGuardHandle>,
    future: F,
) -> F::Output
where
    F: Future,
{
    // In production a worker runs one job at a time; install the process-wide fallback so any
    // blocking/owner OS thread without an explicit `load_progress::Context` still updates the
    // active guard. In tests keep the process-wide slot untouched so parallel unit tests never
    // cross-contaminate one another.
    #[cfg(not(test))]
    let _process_guard =
        ProcessActiveGuardScope::install_in(&PROCESS_ACTIVE_MEMORY_GUARD, guard.clone());
    ACTIVE_MEMORY_GUARD.scope(guard, future).await
}

/// Register `flag` on the active job's MLX memory guard (if any).
pub(crate) fn register_active_cancel_flag(flag: &gen_core::CancelFlag) {
    if let Some(guard) = current_active_memory_guard() {
        guard.register_cancel_flag(flag);
    }
}

/// Record the active job's known minimum and/or budget (bytes) on the active MLX memory guard.
pub(crate) fn record_active_job_memory_context(
    minimum_bytes: Option<u64>,
    budget_bytes: Option<u64>,
) {
    if let Some(guard) = current_active_memory_guard() {
        guard.update_memory_context(minimum_bytes, budget_bytes);
    }
}

/// Whether the active job's MLX memory guard has triggered cooperative OOM cancellation.
pub(crate) fn oom_cancel_requested() -> bool {
    current_active_memory_guard()
        .as_ref()
        .is_some_and(MlxMemoryGuardHandle::is_oom_triggered)
}

/// Current cooperative cancel reason for the active job.
#[allow(dead_code)]
pub(crate) fn active_cancel_reason() -> CancelReason {
    current_active_memory_guard()
        .map_or(CancelReason::UserOrShutdown, |guard| guard.cancel_reason())
}

/// Intercept a downstream `JobStatus::Canceled` write for `job_id` when the active MLX memory
/// guard triggered cancellation due to critical memory pressure.
pub(crate) fn intercept_oom_cancel_for_job(job_id: &str) -> Option<OutOfMemoryFailure> {
    current_active_memory_guard().and_then(|guard| guard.intercept_cancel_for_job(job_id))
}

/// Extract any already-known minimum / budget bytes from the job record (e.g. from MMA-1's
/// `memory_warning`, `result.memoryWarning`, or `advanced.memoryStrategy`), falling back to
/// `default_budget_bytes`.
pub(crate) fn extract_initial_memory_context(
    job: &JobSnapshot,
    default_budget_bytes: Option<u64>,
) -> JobMemoryContext {
    let minimum_bytes = job
        .memory_warning
        .as_ref()
        .map(|warning| warning.minimum_bytes)
        .or_else(|| {
            job.result
                .get("memoryWarning")
                .and_then(|warning| warning.get("minimumBytes"))
                .and_then(Value::as_u64)
        })
        .or_else(
            || match sceneworks_core::resolved_options::RouteOptionFacts::from_payload_syntax(
                &job.payload,
            )
            .memory_strategy
            {
                sceneworks_core::resolved_options::RouteField::Valid(strategy) => {
                    strategy.minimum_bytes
                }
                _ => None,
            },
        );
    let budget_bytes = job
        .memory_warning
        .as_ref()
        .map(|warning| warning.budget_bytes)
        .or_else(|| {
            job.result
                .get("memoryWarning")
                .and_then(|warning| warning.get("budgetBytes"))
                .and_then(Value::as_u64)
        })
        .or(default_budget_bytes);
    JobMemoryContext {
        minimum_bytes,
        budget_bytes,
    }
}

fn default_mlx_budget_bytes() -> Option<u64> {
    if let Some(limit) = crate::generator_cache::applied_mlx_memory_limit_bytes() {
        return Some(limit);
    }
    #[cfg(target_os = "macos")]
    {
        crate::admission::budget::raw_unified_memory_bytes()
            .map(crate::fit_gate::unified_available_bytes)
            .filter(|bytes| *bytes > 0)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Drop all resident cached models and flush MLX's freed-buffer cache after a cooperative
/// out-of-memory stop so the worker stays up and the next job can run (E12 / AC1).
pub(crate) async fn drop_cached_models_after_oom() {
    #[cfg(test)]
    if let Some(hook) = current_test_drop_cache_hook() {
        hook();
        return;
    }

    #[cfg(native_lane)]
    let generator = crate::generator_cache::evict_cached_generator()
        .await
        .unwrap_or(false);
    #[cfg(not(native_lane))]
    let generator = false;
    let transform = crate::transform_cache::evict_resident_transform()
        .await
        .unwrap_or(false);
    let refiner = crate::refine_model_cache::evict_resident_refiner()
        .await
        .unwrap_or(false);
    #[cfg(all(target_os = "macos", not(test)))]
    if crate::owner_device_cleanup_allowed() {
        crate::inference_runtime::mlx::clear_cache();
    }
    tracing::info!(
        event = "mlx_oom_guard_dropped_cached_models",
        evictedGenerator = generator,
        evictedTransform = transform,
        evictedRefiner = refiner,
        "dropped resident cached models after MLX out-of-memory stop"
    );
}

#[cfg(test)]
#[derive(Clone)]
pub(crate) struct TestMemoryGuardConfig {
    pub probe: Arc<dyn MemoryProbe>,
    pub poll_interval: Duration,
    pub handoff_path: Option<PathBuf>,
    pub default_minimum_bytes: Option<u64>,
    pub default_budget_bytes: Option<u64>,
    pub on_drop_cached_models: Option<Arc<dyn Fn() + Send + Sync>>,
}

#[cfg(test)]
tokio::task_local! {
    static TEST_MEMORY_GUARD_CONFIG: Option<TestMemoryGuardConfig>;
}

#[cfg(test)]
pub(crate) async fn with_test_memory_guard_config<F>(
    config: TestMemoryGuardConfig,
    future: F,
) -> F::Output
where
    F: Future,
{
    TEST_MEMORY_GUARD_CONFIG.scope(Some(config), future).await
}

#[cfg(test)]
fn current_test_guard_config() -> Option<TestMemoryGuardConfig> {
    TEST_MEMORY_GUARD_CONFIG
        .try_with(Clone::clone)
        .ok()
        .flatten()
}

#[cfg(test)]
fn current_test_drop_cache_hook() -> Option<Arc<dyn Fn() + Send + Sync>> {
    current_test_guard_config().and_then(|cfg| cfg.on_drop_cached_models)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};

    use sceneworks_core::contracts::JobType;
    use sceneworks_core::memory_guard::{
        read_mlx_oom_guard_state, MemoryPressureLevel, OUT_OF_MEMORY_RESULT_KEY,
    };
    use serde_json::{json, Value};

    use super::*;

    fn placeholder_job(job_id: &str, payload: serde_json::Map<String, Value>) -> JobSnapshot {
        serde_json::from_value(json!({
            "id": job_id,
            "type": JobType::Placeholder,
            "status": "running",
            "projectId": null,
            "projectName": null,
            "payload": payload,
            "result": {},
            "requestedGpu": "mlx",
            "assignedGpu": "mlx",
            "workerId": "test-worker",
            "progress": 0.1,
            "stage": "running",
            "message": "running",
            "error": null,
            "etaSeconds": null,
            "elapsedSeconds": null,
            "attempts": 1,
            "sourceJobId": null,
            "duplicateOfJobId": null,
            "cancelRequested": false,
            "createdAt": "2026-05-18T00:00:00Z",
            "updatedAt": "2026-05-18T00:00:00Z",
            "startedAt": null,
            "completedAt": null,
            "canceledAt": null,
            "lastHeartbeatAt": null
        }))
        .expect("valid JobSnapshot")
    }

    struct StubMemoryProbe {
        pressure: AtomicU8,
        footprint_bytes: AtomicU64,
    }

    impl StubMemoryProbe {
        fn new(pressure: MemoryPressureLevel, footprint_bytes: u64) -> Self {
            Self {
                pressure: AtomicU8::new(Self::encode(pressure)),
                footprint_bytes: AtomicU64::new(footprint_bytes),
            }
        }

        fn encode(level: MemoryPressureLevel) -> u8 {
            match level {
                MemoryPressureLevel::Normal => 0,
                MemoryPressureLevel::Warning => 1,
                MemoryPressureLevel::Critical => 2,
            }
        }

        fn set(&self, pressure: MemoryPressureLevel, footprint_bytes: u64) {
            self.footprint_bytes
                .store(footprint_bytes, Ordering::SeqCst);
            self.pressure
                .store(Self::encode(pressure), Ordering::SeqCst);
        }
    }

    impl MemoryProbe for StubMemoryProbe {
        fn sample(&self) -> MemorySample {
            let pressure = match self.pressure.load(Ordering::SeqCst) {
                2 => MemoryPressureLevel::Critical,
                1 => MemoryPressureLevel::Warning,
                _ => MemoryPressureLevel::Normal,
            };
            MemorySample {
                pressure,
                footprint_bytes: self.footprint_bytes.load(Ordering::SeqCst),
            }
        }
    }

    #[test]
    fn warning_pressure_tracks_peak_footprint_without_stopping_job() {
        let gib = 1_u64 << 30;
        let probe = Arc::new(StubMemoryProbe::new(MemoryPressureLevel::Warning, 40 * gib));
        let dir = tempfile::tempdir().expect("tempdir");
        let handoff = dir.path().join("mlx_oom_guard.json");
        let session = MlxMemoryGuardSession::start(
            "job-warn",
            "mlx-worker-1",
            JobMemoryContext {
                minimum_bytes: Some(32 * gib),
                budget_bytes: Some(48 * gib),
            },
            probe.clone(),
            Duration::from_millis(5),
            Some(handoff.clone()),
        );
        let cancel = gen_core::CancelFlag::new();
        session.handle().register_cancel_flag(&cancel);

        std::thread::sleep(Duration::from_millis(30));
        probe.set(MemoryPressureLevel::Warning, 44 * gib);
        std::thread::sleep(Duration::from_millis(30));

        assert!(
            !cancel.is_cancelled(),
            "elevated/warning pressure must never stop a running job (E12)"
        );
        assert_eq!(
            session.handle().cancel_reason(),
            CancelReason::UserOrShutdown
        );
        assert_eq!(session.handle().peak_footprint_bytes(), 44 * gib);
        assert!(
            read_mlx_oom_guard_state(&handoff).is_none(),
            "handoff must not be written for non-critical pressure"
        );

        let (oom, intercepted) = session.finish();
        assert!(oom.is_none());
        assert!(!intercepted);
    }

    #[test]
    fn critical_pressure_cancels_at_next_eval_point_writes_handoff_and_clears_on_finish() {
        let gib = 1_u64 << 30;
        let probe = Arc::new(StubMemoryProbe::new(MemoryPressureLevel::Normal, 20 * gib));
        let dir = tempfile::tempdir().expect("tempdir");
        let handoff = dir.path().join("mlx_oom_guard.json");
        let session = MlxMemoryGuardSession::start(
            "job-crit",
            "mlx-worker-1",
            JobMemoryContext {
                minimum_bytes: Some(50 * gib),
                budget_bytes: Some(46 * gib),
            },
            probe.clone(),
            Duration::from_millis(5),
            Some(handoff.clone()),
        );
        let cancel = gen_core::CancelFlag::new();
        session.handle().register_cancel_flag(&cancel);

        // Simulate an engine running eval steps until cancel trips mid-job.
        let mut eval_steps = 0_u32;
        while !cancel.is_cancelled() && eval_steps < 50 {
            eval_steps += 1;
            if eval_steps == 3 {
                probe.set(MemoryPressureLevel::Critical, 58 * gib);
            }
            std::thread::sleep(Duration::from_millis(5));
        }

        assert!(
            cancel.is_cancelled(),
            "critical pressure must set the job cancel flag"
        );
        assert!((3..50).contains(&eval_steps));

        let recorded_handoff =
            read_mlx_oom_guard_state(&handoff).expect("handoff written on critical pressure");
        assert_eq!(recorded_handoff.job_id, "job-crit");
        assert_eq!(recorded_handoff.worker_pid, std::process::id());
        assert_eq!(recorded_handoff.failure.peak_footprint_bytes, 58 * gib);
        assert_eq!(recorded_handoff.failure.minimum_bytes, Some(50 * gib));
        assert_eq!(recorded_handoff.failure.budget_bytes, Some(46 * gib));

        let (oom, _) = session.finish();
        let oom = oom.expect("typed OutOfMemoryFailure recorded");
        assert_eq!(oom.code, "out_of_memory");
        assert_eq!(oom.peak_footprint_bytes, 58 * gib);
        assert_eq!(oom.minimum_bytes, Some(50 * gib));
        assert_eq!(oom.budget_bytes, Some(46 * gib));
        assert!(
            read_mlx_oom_guard_state(&handoff).is_none(),
            "handoff must be removed after cooperative stop finishes"
        );
    }

    /// AC1 end-to-end worker test:
    /// 1. Stubbed pressure source turns critical mid-job on an MLX job.
    /// 2. Job stops cooperatively at its next engine eval point and fails with the typed
    ///    `OutOfMemoryFailure` naming peak footprint, minimum, and budget (NOT `Canceled`).
    /// 3. Worker drops its cached models and stays alive.
    /// 4. Next job runs to completion cleanly on the same worker.
    #[tokio::test]
    async fn ac1_critical_pressure_fails_job_with_typed_oom_drops_caches_and_next_job_runs() {
        let gib = 1_u64 << 30;
        let probe = Arc::new(StubMemoryProbe::new(MemoryPressureLevel::Normal, 16 * gib));
        let cache_drops = Arc::new(AtomicUsize::new(0));
        let dir = tempfile::tempdir().expect("tempdir");
        let handoff = dir.path().join("mlx_oom_guard.json");

        // Local stub API recording progress POSTs for both jobs.
        let posts: Arc<Mutex<Vec<(String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
        let posts_srv = Arc::clone(&posts);
        let app = axum::Router::new()
            .route(
                "/api/v1/jobs/:job_id/progress",
                axum::routing::post(
                    move |axum::extract::Path(job_id): axum::extract::Path<String>,
                          axum::Json(body): axum::Json<Value>| {
                        let posts = Arc::clone(&posts_srv);
                        async move {
                            posts
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .push((job_id.clone(), body.clone()));
                            let mut job = placeholder_job(&job_id, serde_json::Map::new());
                            if let Some(status) = body.get("status").and_then(Value::as_str) {
                                if let Ok(parsed) =
                                    serde_json::from_value(Value::String(status.to_owned()))
                                {
                                    job.status = parsed;
                                }
                            }
                            axum::Json(job)
                        }
                    },
                ),
            )
            .route(
                "/api/v1/jobs/:job_id/generation-metrics",
                axum::routing::post(|| async { axum::http::StatusCode::OK }),
            )
            .route(
                "/api/v1/workers/:worker_id/heartbeat",
                axum::routing::post(|| async { axum::http::StatusCode::OK }),
            )
            .route(
                "/api/v1/jobs/:job_id",
                axum::routing::get(
                    |axum::extract::Path(job_id): axum::extract::Path<String>| async move {
                        axum::Json(placeholder_job(&job_id, serde_json::Map::new()))
                    },
                ),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut settings = crate::Settings::for_test(dir.path().to_path_buf());
        settings.api_url = format!("http://{addr}");
        settings.config_dir = dir.path().to_path_buf();
        settings.gpu_id = "mlx".to_owned();
        let api = crate::ApiClient::new(&settings);
        let http = reqwest::Client::new();

        // Job 1: runs a placeholder job across stages; mid-job stub turns critical.
        let mut payload1 = serde_json::Map::new();
        payload1.insert("testStepDelayMs".to_owned(), json!(25));
        let job1 = placeholder_job("job-oom-1", payload1);

        let probe_flip = Arc::clone(&probe);
        let flip_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(30)).await;
            probe_flip.set(MemoryPressureLevel::Critical, 92 * gib);
        });

        let drops_hook = Arc::clone(&cache_drops);
        let config1 = TestMemoryGuardConfig {
            probe: Arc::clone(&probe) as Arc<dyn MemoryProbe>,
            poll_interval: Duration::from_millis(5),
            handoff_path: Some(handoff.clone()),
            default_minimum_bytes: Some(80 * gib),
            default_budget_bytes: Some(64 * gib),
            on_drop_cached_models: Some(Arc::new(move || {
                drops_hook.fetch_add(1, Ordering::SeqCst);
            })),
        };

        with_test_memory_guard_config(
            config1,
            crate::run_utility_job(
                &api,
                &settings,
                &http,
                job1,
                None,
                gen_core::CancelFlag::new(),
            ),
        )
        .await;
        flip_task.await.expect("flip task");

        assert_eq!(
            cache_drops.load(Ordering::SeqCst),
            1,
            "AC1: worker must drop its cached models after cooperative OOM stop"
        );
        assert!(
            read_mlx_oom_guard_state(&handoff).is_none(),
            "handoff file must be cleaned up after cooperative stop"
        );

        let job1_terminal = posts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .rfind(|(id, _)| id == "job-oom-1")
            .cloned()
            .expect("job-oom-1 posted terminal update");
        assert_eq!(
            job1_terminal.1["status"], "failed",
            "AC1: OOM stop must fail the job, not mark it canceled: {:?}",
            job1_terminal.1
        );
        let error_text = job1_terminal.1["error"].as_str().expect("error text");
        assert!(error_text.contains("[out_of_memory]"), "got: {error_text}");
        assert!(
            error_text.contains("peak footprint 92.00 GiB"),
            "got: {error_text}"
        );
        assert!(
            error_text.contains("minimum 80.00 GiB"),
            "got: {error_text}"
        );
        assert!(error_text.contains("budget 64.00 GiB"), "got: {error_text}");
        let typed = &job1_terminal.1["result"][OUT_OF_MEMORY_RESULT_KEY];
        assert_eq!(typed["code"], "out_of_memory");
        assert_eq!(typed["peakFootprintBytes"], 92 * gib);
        assert_eq!(typed["minimumBytes"], 80 * gib);
        assert_eq!(typed["budgetBytes"], 64 * gib);
        assert_eq!(typed["workerRestarted"], false);

        // Job 2: pressure returns to Normal; next job runs cleanly on the same worker!
        probe.set(MemoryPressureLevel::Normal, 8 * gib);
        let mut payload2 = serde_json::Map::new();
        payload2.insert("testStepDelayMs".to_owned(), json!(5));
        let job2 = placeholder_job("job-next-2", payload2);

        let config2 = TestMemoryGuardConfig {
            probe: Arc::clone(&probe) as Arc<dyn MemoryProbe>,
            poll_interval: Duration::from_millis(5),
            handoff_path: Some(handoff),
            default_minimum_bytes: Some(12 * gib),
            default_budget_bytes: Some(64 * gib),
            on_drop_cached_models: None,
        };
        with_test_memory_guard_config(
            config2,
            crate::run_utility_job(
                &api,
                &settings,
                &http,
                job2,
                None,
                gen_core::CancelFlag::new(),
            ),
        )
        .await;

        let job2_terminal = posts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .rfind(|(id, _)| id == "job-next-2")
            .cloned()
            .expect("job-next-2 posted terminal update");
        assert_eq!(
            job2_terminal.1["status"], "completed",
            "AC1: next job must run cleanly after OOM stop + cache drop: {:?}",
            job2_terminal.1
        );

        server.abort();
    }

    /// AC1 (StreamSupervisor / engine eval-point path): when a streaming GPU job registers its
    /// `gen_core::CancelFlag` via `StreamSupervisor::new`, critical pressure trips the flag
    /// directly so the engine stops at its VERY NEXT eval point — well before the next heartbeat
    /// interval — and `intercept_oom_cancel_for_job` turns a `Canceled` ack into the typed
    /// `OutOfMemoryFailure`.
    #[tokio::test]
    async fn ac1_stream_supervisor_stops_at_next_engine_eval_point_on_critical_pressure() {
        let gib = 1_u64 << 30;
        let probe = Arc::new(StubMemoryProbe::new(MemoryPressureLevel::Normal, 30 * gib));
        let session = MlxMemoryGuardSession::start(
            "job-eval-1",
            "mlx-worker-1",
            JobMemoryContext {
                minimum_bytes: Some(48 * gib),
                budget_bytes: Some(40 * gib),
            },
            probe.clone(),
            Duration::from_millis(5),
            None,
        );
        let handle = session.handle();
        let completed_evals = Arc::new(AtomicUsize::new(0));
        let evals_for_engine = Arc::clone(&completed_evals);
        let probe_for_engine = Arc::clone(&probe);

        let result = with_active_memory_guard(Some(handle), async move {
            let cancel = gen_core::CancelFlag::new();
            let engine_cancel = cancel.clone();
            let producer = tokio::task::spawn_blocking(move || -> crate::WorkerResult<()> {
                for step in 1..=100 {
                    if engine_cancel.is_cancelled() {
                        return Err(crate::WorkerError::Canceled(
                            "engine stopped at eval point".to_owned(),
                        ));
                    }
                    evals_for_engine.fetch_add(1, Ordering::SeqCst);
                    if step == 3 {
                        probe_for_engine.set(MemoryPressureLevel::Critical, 54 * gib);
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Ok(())
            });
            // Long heartbeat (60s) proves the stop came from the guard's direct CancelFlag trip
            // at the engine's next eval point, NOT from waiting on a heartbeat poll.
            let supervisor = crate::stream_supervision::StreamSupervisor::new(
                cancel,
                producer,
                Duration::from_secs(60),
                None,
            );
            let (_canceled, join_res) = supervisor.finish(Ok(())).await?;
            let engine_res = join_res.expect("producer thread joined");
            assert!(
                matches!(engine_res, Err(crate::WorkerError::Canceled(_))),
                "engine must return cooperative Canceled: {engine_res:?}"
            );
            // Any downstream Canceled write for this job is intercepted into OutOfMemoryFailure.
            let oom = intercept_oom_cancel_for_job("job-eval-1")
                .expect("oom cancel must be intercepted for job-eval-1");
            Ok::<_, crate::WorkerError>(oom)
        })
        .await
        .expect("supervisor finished cleanly");

        let (final_oom, intercepted) = session.finish();
        assert!(intercepted);
        let steps = completed_evals.load(Ordering::SeqCst);
        assert!(
            (3..20).contains(&steps),
            "engine must stop promptly at next eval point after step 3, ran {steps} steps"
        );
        assert_eq!(result.code, "out_of_memory");
        assert_eq!(result.peak_footprint_bytes, 54 * gib);
        assert_eq!(result.minimum_bytes, Some(48 * gib));
        assert_eq!(result.budget_bytes, Some(40 * gib));
        assert_eq!(final_oom, Some(result));
    }

    #[tokio::test]
    async fn admission_context_propagates_across_image_dual_domain_and_spawn_blocking() {
        use gen_core::{MemoryCacheState, MemoryStrategy, MemoryStrategyParameters};
        use sceneworks_core::admission::{
            AdmissionDecision, AdmissionPhase, AdmissionRouteFamily, BudgetDomain, DomainBudget,
            EvidenceBasis, EvidenceCoverage, MarginPolicy, MemoryBudgetSnapshot,
            RouteFailurePolicy,
        };

        use crate::admission::admit_dual_domain_bytes;
        use crate::admission::image::{
            admit_image_plan, admit_image_run, admit_mlx_residency_policy, ImagePlanAdmissionInput,
            SnapshotBackendBudget,
        };

        let gib = 1_u64 << 30;
        let probe = Arc::new(StubMemoryProbe::new(
            MemoryPressureLevel::Critical,
            70 * gib,
        ));
        let session = MlxMemoryGuardSession::start(
            "job-ctx-prop",
            "mlx-worker-1",
            JobMemoryContext::default(),
            probe,
            Duration::from_millis(5),
            None,
        );
        let handle = session.handle();

        // Wait briefly for the guard thread to record the initial critical sample so
        // `handle.oom_failure()` reflects every context update immediately.
        for _ in 0..40 {
            if handle.is_oom_triggered() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(handle.is_oom_triggered());

        let handle_for_scope = handle.clone();
        let handle_for_body = handle.clone();
        with_active_memory_guard(Some(handle_for_scope), async move {
            // 1. Primary image Plan admission propagates minimum + budget.
            let plan_input = ImagePlanAdmissionInput {
                route_id: "flux1_dev".to_owned(),
                backend: "mlx".to_owned(),
                tier: "q4".to_owned(),
                domain: BudgetDomain::UnifiedMemory,
                strategy: MemoryStrategy::Resident,
                parameters: MemoryStrategyParameters::default(),
                predicted_peak_bytes: Some(24 * gib),
                evidence_basis: EvidenceBasis::Measured,
                evidence_coverage: EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                is_new_recipe: false,
                recipe_id: None,
                exact_replay: None,
                failure_policy: RouteFailurePolicy::legacy_ordinary(),
                tried_tiers: vec!["q4".to_owned()],
                suggestions: Vec::new(),
                fallback_candidates: Vec::new(),
            };
            let plan_budget = SnapshotBackendBudget::single(
                "mlx",
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(BudgetDomain::UnifiedMemory, 48 * gib, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            let plan_admitted = admit_image_plan(&plan_input, &plan_budget).expect("plan admits");
            let oom = handle_for_body
                .oom_failure()
                .expect("oom snapshot after plan");
            assert_eq!(oom.minimum_bytes, Some(24 * gib));
            assert_eq!(oom.budget_bytes, Some(48 * gib));

            // 2. MLX residency policy propagates minimum + budget.
            let residency =
                admit_mlx_residency_policy("flux1_dev", Some(30.0), Some(20.0), true, Some(64.0));
            assert!(matches!(residency, AdmissionDecision::Admit(_)));
            let oom = handle_for_body
                .oom_failure()
                .expect("oom snapshot after residency");
            assert_eq!(oom.minimum_bytes, Some(30 * gib));
            assert_eq!(oom.budget_bytes, Some(64 * gib));

            // 3. Dual-domain admission propagates binding minimum + budget.
            let dual_snapshot = MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(BudgetDomain::UnifiedMemory, 56 * gib, 0, 0, 0),
                MemoryCacheState::Warm,
            )
            .with_domain(DomainBudget::new(BudgetDomain::HostRam, 64 * gib, 0, 0, 0));
            let dual_budget =
                SnapshotBackendBudget::single("mlx", Ok(dual_snapshot), 0, MarginPolicy::ZERO);
            let dual = admit_dual_domain_bytes(
                AdmissionRouteFamily::VideoScail2Plural,
                AdmissionPhase::Run,
                "scail2_14b",
                "mlx",
                "plural",
                "scail2_plural_fit",
                BudgetDomain::UnifiedMemory,
                34 * gib,
                16 * gib,
                EvidenceBasis::Measured,
                &dual_budget,
            );
            assert!(matches!(dual, AdmissionDecision::Admit(_)));
            let oom = handle_for_body
                .oom_failure()
                .expect("oom snapshot after dual-domain");
            assert_eq!(oom.minimum_bytes, Some(34 * gib));
            assert_eq!(oom.budget_bytes, Some(56 * gib));

            // 4. Run-phase image admission on a `spawn_blocking` OS thread (propagated via
            //    `load_progress::Context`, the exact carrier `generator_cache` / `cache_thread`
            //    use for owner OS threads) updates the active guard cleanly.
            let ctx = crate::load_progress::Context::capture();
            let mut run_input = plan_input.clone();
            run_input.predicted_peak_bytes = Some(28 * gib);
            let run_budget = SnapshotBackendBudget::single(
                "mlx",
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(BudgetDomain::UnifiedMemory, 44 * gib, 0, 0, 0),
                    MemoryCacheState::Warm,
                )),
                0,
                MarginPolicy::ZERO,
            );
            tokio::task::spawn_blocking(move || {
                let _installed = ctx.install();
                admit_image_run(&plan_admitted, &run_input, &run_budget).expect("run admits");
            })
            .await
            .expect("spawn_blocking joins");
            let oom = handle_for_body
                .oom_failure()
                .expect("oom snapshot after spawn_blocking run");
            assert_eq!(oom.minimum_bytes, Some(28 * gib));
            assert_eq!(oom.budget_bytes, Some(44 * gib));
        })
        .await;

        // 5. Bare `spawn_blocking` thread without `load_progress::Context` resolves through the
        //    process-wide fallback scope (`ProcessActiveGuardScope`) and cleans up on drop.
        let fallback_slot: Arc<Mutex<Option<MlxMemoryGuardHandle>>> = Arc::new(Mutex::new(None));
        {
            let _scope = ProcessActiveGuardScope::install_in(&fallback_slot, Some(handle.clone()));
            let slot_for_blocking = Arc::clone(&fallback_slot);
            tokio::task::spawn_blocking(move || {
                let guard = resolve_active_memory_guard_with_fallback(&slot_for_blocking)
                    .expect("blocking thread must resolve process-wide fallback guard");
                guard.update_memory_context(Some(36 * gib), Some(52 * gib));
            })
            .await
            .expect("blocking fallback joins");
        }
        assert!(
            resolve_active_memory_guard_with_fallback(&fallback_slot).is_none(),
            "dropping ProcessActiveGuardScope must clear the fallback slot"
        );
        let (final_oom, _) = session.finish();
        let final_oom = final_oom.expect("final oom");
        assert_eq!(final_oom.minimum_bytes, Some(36 * gib));
        assert_eq!(final_oom.budget_bytes, Some(52 * gib));
    }

    #[test]
    fn extract_initial_memory_context_reads_typed_job_memory_warning() {
        let gib = 1_u64 << 30;
        let mut job = placeholder_job("job-warning-context", serde_json::Map::new());
        job.memory_warning = Some(crate::admission::MemoryWarning::below_minimum(
            Some("minimax_h3_image".to_owned()),
            Some("q4".to_owned()),
            Some("mlx".to_owned()),
            crate::admission::BudgetDomain::UnifiedMemory,
            24 * gib,
            crate::admission::EvidenceBasis::Measured,
            16 * gib,
            crate::admission::MemoryWarningPhase::Submit,
        ));

        let ctx = extract_initial_memory_context(&job, Some(64 * gib));
        assert_eq!(ctx.minimum_bytes, Some(24 * gib));
        assert_eq!(ctx.budget_bytes, Some(16 * gib));
    }
}
