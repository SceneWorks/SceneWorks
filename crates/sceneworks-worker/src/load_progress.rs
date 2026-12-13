//! One request-scoped, latest-wins model I/O progress path for every worker lane.
//!
//! Floor callbacks only replace a small in-memory slot. Network writes run on an async task,
//! are rate limited, and share an ordering lock with ordinary job progress, so an old loading
//! report can never land after a newer compute/terminal phase.
use crate::{ApiClient, JobSnapshot, JobStatus, ProgressRequest, ProgressStage, WorkerResult};
use gen_core::{LoadActivity, LoadActivityContext, LoadActivityObserver, LoadActivityPhase};
use std::cell::RefCell;
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{watch, Mutex as AsyncMutex};

pub(crate) const PREPARING_MODEL: &str = "Preparing model.";

const POST_INTERVAL: Duration = Duration::from_millis(200);

#[derive(Default)]
struct Latest {
    revision: u64,
    activity: Option<LoadActivity>,
    pending: bool,
    baseline: Option<Arc<ProgressRequest>>,
    cancellation: Option<Arc<ProgressRequest>>,
    compute: Option<(String, ProgressStage)>,
    prompt_encoding: bool,
    closed: bool,
}

pub(crate) struct Session {
    job_id: String,
    model_keys: Vec<String>,
    generator_key: Option<String>,
    state: Mutex<Latest>,
    changed: watch::Sender<u64>,
    post_order: AsyncMutex<()>,
}

fn terminal(status: &JobStatus) -> bool {
    matches!(
        status,
        JobStatus::Completed | JobStatus::Failed | JobStatus::Canceled | JobStatus::Interrupted
    )
}

impl Session {
    fn observe(&self, activity: Option<LoadActivity>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed || state.cancellation.is_some() {
            return;
        }
        state.activity = activity;
        state.pending = true;
        state.revision = state.revision.wrapping_add(1);
        self.changed.send_replace(state.revision);
    }

    pub(crate) async fn post(
        &self,
        api: &ApiClient,
        payload: ProgressRequest,
    ) -> WorkerResult<JobSnapshot> {
        self.post_with_control(api, payload, false, false).await
    }

    pub(crate) async fn post_terminal(
        &self,
        api: &ApiClient,
        payload: ProgressRequest,
    ) -> WorkerResult<JobSnapshot> {
        self.post_with_control(api, payload, false, true).await
    }

    #[cfg(any(test, native_lane))]
    pub(crate) async fn post_cancelling(
        &self,
        api: &ApiClient,
        payload: ProgressRequest,
    ) -> WorkerResult<JobSnapshot> {
        self.post_with_control(api, payload, true, false).await
    }

    async fn post_with_control(
        &self,
        api: &ApiClient,
        mut payload: ProgressRequest,
        cancelling: bool,
        redeliver_terminal: bool,
    ) -> WorkerResult<JobSnapshot> {
        let phase_update = matches!(
            payload.stage,
            ProgressStage::LoadingModel
                | ProgressStage::Generating
                | ProgressStage::Training
                | ProgressStage::CachingLatents
                | ProgressStage::Checkpointing
        ) && !terminal(&payload.status);
        // Clone potentially large result/provenance fields outside the floor callback's lock.
        let baseline = Arc::new(payload.clone());
        // Invalidate queued I/O reports BEFORE awaiting an already-running slow POST.
        let previous = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.pending = false;
            // This typed acknowledgement is authoritative before waiting on an in-flight POST.
            // No status/stage or human-readable message can identify cancellation by itself.
            if cancelling && !state.closed && state.cancellation.is_none() {
                state.cancellation = Some(baseline.clone());
            }
            let previous = state.baseline.replace(baseline);
            if terminal(&payload.status) {
                state.closed = true;
            }
            if !phase_update || state.cancellation.is_some() {
                state.activity = None;
                state.compute = None;
                state.prompt_encoding = false;
            }
            state.revision = state.revision.wrapping_add(1);
            previous
        };
        drop(previous);
        let _order = self.post_order.lock().await;
        // Re-read AFTER network ordering: callbacks may have advanced while an earlier POST was
        // in flight. Never send a phase snapshot prepared before that wait.
        {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(control) = state
                .cancellation
                .as_ref()
                .filter(|_| !terminal(&payload.status))
            {
                // Retain fresh results/provenance, but a late ordinary or observer phase must not
                // replace cancellation's nonterminal control state while the task winds down.
                payload.message = control.message.clone();
                payload.status = control.status.clone();
                payload.stage = control.stage.clone();
                payload.progress = control.progress.clone();
                payload.eta_seconds = control.eta_seconds.clone();
            } else if phase_update {
                if let Some(activity) = &state.activity {
                    payload.message = message(Some(activity));
                    payload.status = JobStatus::LoadingModel;
                    payload.stage = ProgressStage::LoadingModel;
                } else if let Some((message, stage)) = &state.compute {
                    payload.message = message.clone();
                    payload.stage = stage.clone();
                    payload.status = if *stage == ProgressStage::LoadingModel {
                        JobStatus::LoadingModel
                    } else {
                        JobStatus::Running
                    };
                }
            }
        }
        let is_terminal = terminal(&payload.status);
        let result = if redeliver_terminal && is_terminal {
            crate::progress::post_job_terminal_with_redelivery(api, &self.job_id, payload).await
        } else {
            crate::progress::post_job_progress(api, &self.job_id, payload).await
        };
        if is_terminal && result.is_ok() {
            // Keep the latch while earlier queued requests drain. The terminal acknowledgement,
            // rather than merely scheduling its POST, ends cancellation's control precedence.
            let previous = self
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .cancellation
                .take();
            drop(previous);
        }
        result
    }

    async fn publish(self: Arc<Self>, api: ApiClient, mut changed: watch::Receiver<u64>) {
        let mut next_post = tokio::time::Instant::now();
        loop {
            if changed.changed().await.is_err() {
                return;
            }
            tokio::time::sleep_until(next_post).await;
            let _order = self.post_order.lock().await;
            let (baseline, activity, compute) = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if state.closed || state.cancellation.is_some() {
                    return;
                }
                if !state.pending {
                    continue;
                }
                state.pending = false;
                (
                    state.baseline.clone(),
                    state.activity.clone(),
                    state.compute.clone(),
                )
            };
            // Formatting, large payload clones, serialization and HTTP run outside the IO lock.
            let mut payload = baseline.as_deref().cloned().unwrap_or_else(|| {
                let mut payload = crate::progress::progress_payload(
                    JobStatus::LoadingModel,
                    ProgressStage::LoadingModel,
                    0.0,
                    PREPARING_MODEL,
                    None,
                    None,
                    None,
                );
                // The API's first non-null backend sticks; admission must never guess CPU.
                payload.backend = None;
                payload
            });
            if let Some(activity) = &activity {
                payload.message = message(Some(activity));
                payload.status = JobStatus::LoadingModel;
                payload.stage = ProgressStage::LoadingModel;
            } else if let Some((message, stage)) = compute {
                payload.message = message;
                payload.stage = stage;
                payload.status = JobStatus::Running;
            }
            if let Err(error) =
                crate::progress::post_job_progress(&api, &self.job_id, payload).await
            {
                tracing::debug!(event = "model_load_progress_post_failed", job_id = %self.job_id,
                    %error, "the next ordinary job progress reports its outcome");
            }
            next_post = tokio::time::Instant::now() + POST_INTERVAL;
        }
    }
}

tokio::task_local! { static JOB: Arc<Session>; }
thread_local! { static THREAD_JOB: RefCell<Option<Arc<Session>>> = const { RefCell::new(None) }; }

fn current_session() -> Option<Arc<Session>> {
    JOB.try_with(Arc::clone)
        .ok()
        .or_else(|| THREAD_JOB.with(|slot| slot.borrow().clone()))
}

pub(crate) fn current(job_id: &str) -> Option<Arc<Session>> {
    current_session().filter(|session| session.job_id == job_id)
}

pub(crate) fn model_affinity_keys() -> Vec<String> {
    current_session().map_or_else(Vec::new, |session| session.model_keys.clone())
}

/// The generator this job asked for. Kept apart from [`model_affinity_keys`] because one image job
/// can load both a generator and a prompt-expansion LLM, and each cache may only publish its own.
pub(crate) fn generator_affinity_key() -> Option<String> {
    current_session().and_then(|session| session.generator_key.clone())
}

#[cfg(any(native_lane, test))]
fn note_compute(message: String, stage: ProgressStage) {
    note_compute_phase(message, stage, false);
}

fn note_compute_phase(message: String, stage: ProgressStage, prompt_encoding: bool) {
    let Some(session) = current_session() else {
        return;
    };
    let mut state = session.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed || state.cancellation.is_some() {
        return;
    }
    state.activity = None;
    state.compute = Some((message, stage));
    state.prompt_encoding = prompt_encoding;
    state.pending = true;
    state.revision = state.revision.wrapping_add(1);
    session.changed.send_replace(state.revision);
}

/// Called at the producer's universal callback, before a possibly backpressured event channel.
/// A slow ordinary progress POST therefore cannot leave an earlier I/O label current.
pub(crate) fn generator_progress(progress: &gen_core::Progress) {
    // This logical end only retires the underlying prompt label. Actual file I/O may still
    // override it, and a later compute phase must survive a delayed completion callback.
    if matches!(progress, gen_core::Progress::PromptEncodingComplete) {
        let Some(session) = current_session() else {
            return;
        };
        let mut state = session.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed || state.cancellation.is_some() || !state.prompt_encoding {
            return;
        }
        state.prompt_encoding = false;
        state.compute = Some((
            "Preparing generation.".to_owned(),
            ProgressStage::Generating,
        ));
        state.pending = true;
        state.revision = state.revision.wrapping_add(1);
        session.changed.send_replace(state.revision);
        return;
    }
    let (message, stage) = match progress {
        gen_core::Progress::PromptEncodingComplete => unreachable!("handled above"),
        gen_core::Progress::Loading(phase) => (
            generator_phase(*phase).to_owned(),
            if matches!(phase, gen_core::LoadPhase::EncodingPrompt) {
                ProgressStage::Generating
            } else {
                ProgressStage::LoadingModel
            },
        ),
        gen_core::Progress::Step { current, total } => (
            format!("Generating step {current}/{total}."),
            ProgressStage::Generating,
        ),
        gen_core::Progress::Decoding => ("Decoding.".to_owned(), ProgressStage::Generating),
        gen_core::Progress::PostProcessing => {
            ("Finishing output.".to_owned(), ProgressStage::Generating)
        }
        gen_core::Progress::Upsampling { tokens, max_tokens } => (
            format!("Enhancing prompt ({tokens}/{max_tokens} tokens)."),
            ProgressStage::Generating,
        ),
        gen_core::Progress::ConditioningComplete => {
            ("Generating.".to_owned(), ProgressStage::Generating)
        }
        gen_core::Progress::PromptUpsamplingComplete => (
            "Preparing generation.".to_owned(),
            ProgressStage::Generating,
        ),
    };
    note_compute_phase(
        message,
        stage,
        matches!(
            progress,
            gen_core::Progress::Loading(gen_core::LoadPhase::EncodingPrompt)
        ),
    );
}

#[cfg(native_lane)]
pub(crate) fn training_progress(progress: &gen_core::TrainingProgress) {
    let (message, stage) = match progress {
        gen_core::TrainingProgress::Preparing => {
            ("Preparing dataset.".to_owned(), ProgressStage::Preparing)
        }
        gen_core::TrainingProgress::LoadingModel => {
            (PREPARING_MODEL.to_owned(), ProgressStage::LoadingModel)
        }
        gen_core::TrainingProgress::Caching { current, total } => (
            format!("Caching training data ({current}/{total})."),
            ProgressStage::CachingLatents,
        ),
        gen_core::TrainingProgress::Training { step, total, loss } => (
            format!("Training step {step} of {total} (loss {loss:.4})."),
            ProgressStage::Training,
        ),
        gen_core::TrainingProgress::Checkpoint { step } => (
            format!("Saved checkpoint at step {step}."),
            ProgressStage::Checkpointing,
        ),
        gen_core::TrainingProgress::Sample { .. } => return,
        gen_core::TrainingProgress::Saving => ("Saving adapter.".to_owned(), ProgressStage::Saving),
    };
    note_compute(message, stage);
}

/// Attach one request-local callback when a universal text request is built. The captured
/// context also covers decoder threads; it never consults another job's current observer.
#[cfg(any(native_lane, test))]
pub(crate) fn text_observer() -> gen_core::core_llm::GenerationProgressObserver {
    let context = Context::capture();
    gen_core::core_llm::GenerationProgressObserver::new(move |phase| {
        let _guard = context.install();
        let message = match phase {
            Some(gen_core::core_llm::GenerationPhase::EncodingPrompt) => "Encoding prompt.",
            Some(gen_core::core_llm::GenerationPhase::Prefilling) => "Prefilling prompt.",
            Some(gen_core::core_llm::GenerationPhase::Generating) => "Generating text.",
            None => "Preparing text generation.",
        };
        note_compute(message.to_owned(), ProgressStage::Generating);
    })
}

/// Universal text execution starts with preparation; the request's phase observer supplies actual
/// tokenization/prefill/decode boundaries. Token counts use the same current-state slot.
#[cfg(native_lane)]
pub(crate) fn generate_text(
    model: &dyn gen_core::core_llm::TextLlm,
    request: &gen_core::core_llm::TextLlmRequest,
    on_event: &mut dyn FnMut(gen_core::core_llm::StreamEvent),
) -> gen_core::core_llm::Result<gen_core::core_llm::TextLlmOutput> {
    note_compute(
        "Preparing text generation.".to_owned(),
        ProgressStage::Generating,
    );
    model.generate(request, &mut |event| {
        if let gen_core::core_llm::StreamEvent::Token { index, .. } = &event {
            note_compute(
                format!("Generating text ({} tokens).", index + 1),
                ProgressStage::Generating,
            );
        }
        on_event(event);
    })
}

/// Batched universal text execution (`SW-7359`): dispatches admitted multi-item chunks through
/// `TextLlm::generate_batch` while keeping the worker's live progress slot moving on every
/// streamed token across slots.
#[cfg(native_lane)]
pub(crate) fn generate_text_batch(
    model: &dyn gen_core::core_llm::TextLlm,
    requests: &[gen_core::core_llm::TextLlmRequest],
    on_event: &mut dyn FnMut(usize, gen_core::core_llm::StreamEvent),
) -> Vec<gen_core::core_llm::Result<gen_core::core_llm::TextLlmOutput>> {
    note_compute(
        format!(
            "Preparing batch text generation ({} items).",
            requests.len()
        ),
        ProgressStage::Generating,
    );
    let mut total_tokens = 0_u64;
    model.generate_batch(requests, &mut |slot, event| {
        if matches!(event, gen_core::core_llm::StreamEvent::Token { .. }) {
            total_tokens += 1;
            note_compute(
                format!(
                    "Generating batch ({} items, {total_tokens} tokens).",
                    requests.len()
                ),
                ProgressStage::Generating,
            );
        }
        on_event(slot, event);
    })
}

/// Captures the inference floor callback, quantization cache, progress-ordering session,
/// active claiming attempt credentials, and active MLX memory guard so spawned publishers,
/// cache owner threads, and forwarders preserve them.
#[derive(Clone)]
pub(crate) struct Context {
    activity: LoadActivityContext,
    quantization: gen_core::QuantizationCacheContext,
    session: Option<Arc<Session>>,
    attempt: Option<crate::generation_lane::staging::AttemptContext>,
    memory_guard: Option<crate::memory_guard::MlxMemoryGuardHandle>,
}
impl Context {
    pub(crate) fn capture() -> Self {
        Self {
            activity: LoadActivityContext::capture(),
            quantization: gen_core::QuantizationCacheContext::capture(),
            session: JOB
                .try_with(Arc::clone)
                .ok()
                .or_else(|| THREAD_JOB.with(|slot| slot.borrow().clone())),
            attempt: crate::progress::current_attempt_context(),
            memory_guard: crate::memory_guard::current_active_memory_guard(),
        }
    }
    pub(crate) fn install(&self) -> impl Drop + '_ {
        struct Guard<Q> {
            previous: Option<Arc<Session>>,
            _attempt: crate::progress::ThreadActiveAttemptGuard,
            _memory_guard: crate::memory_guard::ThreadMemoryGuardScope,
            _observer: LoadActivityObserver,
            _quantization: Q,
        }
        impl<Q> Drop for Guard<Q> {
            fn drop(&mut self) {
                THREAD_JOB.with(|slot| *slot.borrow_mut() = self.previous.take());
            }
        }
        let quantization = self.quantization.install();
        let runtime_weights = crate::inference_runtime::install_quantization_cache_context();
        Guard {
            previous: THREAD_JOB.with(|slot| slot.replace(self.session.clone())),
            _attempt: crate::progress::install_thread_active_attempt(self.attempt.clone()),
            _memory_guard: crate::memory_guard::install_thread_memory_guard(
                self.memory_guard.clone(),
            ),
            _observer: self.activity.install(),
            _quantization: (quantization, runtime_weights),
        }
    }
    pub(crate) fn scope<F: Future>(&self, future: F) -> ScopedFuture<F> {
        self.scope_boxed(Box::pin(future))
    }

    fn scope_boxed<F: Future>(&self, future: std::pin::Pin<Box<F>>) -> ScopedFuture<F> {
        ScopedFuture {
            context: self.clone(),
            future,
        }
    }
}

/// Keep a potentially large dispatch future off the caller's stack while preserving per-poll TLS.
/// Boxing happens when the scope is constructed, before an async wrapper can retain F inline.
pub(crate) struct ScopedFuture<F: Future> {
    context: Context,
    future: std::pin::Pin<Box<F>>,
}
impl<F: Future> Future for ScopedFuture<F> {
    type Output = F::Output;

    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let this = self.get_mut();
        // Install on each poll: Tokio may move the task to another runtime thread.
        let _guard = this.context.install();
        this.future.as_mut().poll(cx)
    }
}

pub(crate) fn spawn_blocking<F, R>(run: F) -> tokio::task::JoinHandle<R>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    let context = Context::capture();
    tokio::task::spawn_blocking(move || {
        let _guard = context.install();
        run()
    })
}

pub(crate) fn spawn<F>(future: F) -> tokio::task::JoinHandle<F::Output>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    let context = Context::capture();
    let attempt = context.attempt.clone();
    tokio::spawn(crate::progress::with_active_attempt(
        attempt,
        context.scope(future),
    ))
}

/// Add the verified source's cache without replacing the job's progress session.
pub(crate) fn with_quantization_cache<F: Future>(
    cache: Option<Arc<sceneworks_core::quantization_cache::SavedQuantizations>>,
    future: F,
) -> impl Future<Output = F::Output> {
    let future = Box::pin(future);
    let mut context = Context::capture();
    context.quantization = cache
        .as_ref()
        .map(|cache| gen_core::QuantizationCacheContext::new(cache.clone()))
        .unwrap_or_default();
    async move {
        let result = context.scope_boxed(future).await;
        note_saved_quantizations(cache.as_deref());
        result
    }
}

fn note_saved_quantizations(
    cache: Option<&sceneworks_core::quantization_cache::SavedQuantizations>,
) {
    if let Some(cache) = cache {
        let (hits, writes) = cache.counts();
        tracing::info!(
            quantization_cache_hits = hits,
            quantization_cache_writes = writes,
            "Saved weight quantization reuse"
        );
    }
}

/// Covers route preparation and dispatch with one progress observer and a fresh cache scope.
#[cfg(test)]
pub(crate) fn with_job<F: Future>(
    api: &ApiClient,
    job_id: &str,
    future: F,
) -> impl Future<Output = F::Output> {
    with_job_model_keys(api, job_id, Vec::new(), None, future)
}

pub(crate) fn with_job_model_keys<F: Future>(
    api: &ApiClient,
    job_id: &str,
    model_keys: Vec<String>,
    generator_key: Option<String>,
    future: F,
) -> impl Future<Output = F::Output> {
    // The handler contains the platform's complete job dispatch. Heap-own it before constructing
    // this async state machine, rather than duplicating its inline storage through nested scopes.
    let future = Box::pin(future);
    let api = api.clone();
    let job_id = job_id.to_owned();
    async move {
        let (changed, rx) = watch::channel(0);
        let attempt = crate::progress::current_attempt_context();
        let session = Arc::new(Session {
            job_id,
            model_keys,
            generator_key,
            state: Mutex::new(Latest::default()),
            changed,
            post_order: AsyncMutex::new(()),
        });
        let observed = session.clone();
        let context = {
            let _observer = LoadActivityObserver::new(move |activity| observed.observe(activity));
            Context {
                activity: LoadActivityContext::capture(),
                quantization: gen_core::QuantizationCacheContext::default(),
                session: Some(session.clone()),
                attempt: attempt.clone(),
                memory_guard: crate::memory_guard::current_active_memory_guard(),
            }
        };
        let poster = tokio::spawn(crate::progress::with_active_attempt(
            attempt,
            session.clone().publish(api, rx),
        ));
        struct Close(Arc<Session>, tokio::task::JoinHandle<()>);
        impl Drop for Close {
            fn drop(&mut self) {
                self.0
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .closed = true;
                self.1.abort();
            }
        }
        let _close = Close(session.clone(), poster);
        JOB.scope(session, context.scope_boxed(future)).await
    }
}

pub(crate) fn message(activity: Option<&LoadActivity>) -> String {
    let Some(activity) = activity else {
        return "Preparing model.".to_owned();
    };
    if activity.phase == LoadActivityPhase::Checking {
        return match activity.total_files {
            Some(total) => format!("Checking model files ({}/{total}).", activity.files_checked),
            None => "Checking model files.".to_owned(),
        };
    }
    let verb = match activity.phase {
        LoadActivityPhase::Checking => unreachable!(),
        LoadActivityPhase::Verifying => "Verifying",
        LoadActivityPhase::Loading => "Loading",
    };
    let mut component = activity.component.replace(['_', '-'], " ");
    if activity.component_total_bytes.is_none() {
        if let Some(file) = activity.file.file_name().and_then(|name| name.to_str()) {
            if file != activity.component {
                component.push_str(&format!(" ({file})"));
            }
        }
    }
    let read = if activity.component_total_bytes.is_some() {
        activity.component_bytes_read
    } else {
        activity.bytes_read
    };
    let total = activity.component_total_bytes.or(activity.total_bytes);
    let bytes = total.map_or_else(
        || byte_count(read),
        |total| {
            let unit = byte_unit(total);
            format!(
                "{:.1} / {:.1} {}",
                read as f64 / unit.0,
                total as f64 / unit.0,
                unit.1
            )
        },
    );
    format!("{verb} {component} — {bytes}")
}
fn byte_unit(bytes: u64) -> (f64, &'static str) {
    if bytes >= 1_000_000_000 {
        (1_000_000_000.0, "GB")
    } else if bytes >= 1_000_000 {
        (1_000_000.0, "MB")
    } else if bytes >= 1_000 {
        (1_000.0, "KB")
    } else {
        (1.0, "bytes")
    }
}
fn byte_count(bytes: u64) -> String {
    let (divisor, unit) = byte_unit(bytes);
    format!("{:.1} {unit}", bytes as f64 / divisor)
}

pub(crate) fn generator_phase_stage(phase: gen_core::LoadPhase) -> (JobStatus, ProgressStage) {
    if matches!(phase, gen_core::LoadPhase::EncodingPrompt) {
        (JobStatus::Running, ProgressStage::Generating)
    } else {
        (JobStatus::LoadingModel, ProgressStage::LoadingModel)
    }
}

/// Universal Generator compute phases. Weight-read labels come exclusively from floor reports.
pub(crate) fn generator_phase(phase: gen_core::LoadPhase) -> &'static str {
    match phase {
        gen_core::LoadPhase::TextEncoder => "Preparing text encoder.",
        gen_core::LoadPhase::Renderer => "Preparing generation.",
        gen_core::LoadPhase::EncodingPrompt => "Encoding prompt.",
    }
}

/// Coalesced process bridge. Used by rank workers whose I/O reports cross stdout, rather than
/// sharing the coordinator's observer. The sink runs on its own thread; it never blocks readers.
#[cfg(any(test, native_lane))]
pub(crate) struct ProcessBridge {
    state: Arc<Mutex<(bool, Option<Option<LoadActivity>>)>>,
    wake: std::sync::mpsc::SyncSender<()>,
    post_order: Arc<Mutex<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
    _observer: LoadActivityObserver,
}
#[cfg(any(test, native_lane))]
impl ProcessBridge {
    pub(crate) fn new(sink: impl Fn(Option<LoadActivity>) + Send + 'static) -> Self {
        let state = Arc::new(Mutex::new((false, None)));
        let (wake, rx) = std::sync::mpsc::sync_channel(1);
        let pending = state.clone();
        let post_order = Arc::new(Mutex::new(()));
        let order = post_order.clone();
        let thread = std::thread::spawn(move || {
            while rx.recv().is_ok() {
                let order = order.lock().unwrap_or_else(|e| e.into_inner());
                let (closed, activity) = {
                    let mut state = pending.lock().unwrap_or_else(|e| e.into_inner());
                    (state.0, state.1.take())
                };
                if let Some(activity) = activity {
                    sink(activity);
                }
                if closed {
                    return;
                }
                drop(order);
                std::thread::sleep(POST_INTERVAL);
            }
        });
        let observed = state.clone();
        let notify = wake.clone();
        let observer = LoadActivityObserver::new(move |activity| {
            let mut state = observed.lock().unwrap_or_else(|e| e.into_inner());
            if !state.0 {
                state.1 = Some(activity);
                let _ = notify.try_send(());
            }
        });
        Self {
            state,
            wake,
            post_order,
            thread: Some(thread),
            _observer: observer,
        }
    }
    pub(crate) fn regular<T>(&self, write: impl FnOnce() -> T) -> T {
        let _order = self.post_order.lock().unwrap_or_else(|e| e.into_inner());
        self.state.lock().unwrap_or_else(|e| e.into_inner()).1 = None;
        write()
    }
}
#[cfg(any(test, native_lane))]
impl Drop for ProcessBridge {
    fn drop(&mut self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).0 = true;
        let _ = self.wake.try_send(());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        extract::{Path, State},
        routing::post,
        Json, Router,
    };
    use serde_json::Value;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::sync::Notify;

    fn report(component: &str, bytes: u64) -> LoadActivity {
        LoadActivity {
            phase: LoadActivityPhase::Loading,
            component: component.to_owned(),
            file: std::path::PathBuf::from(format!("{component}/model.safetensors")),
            bytes_read: bytes,
            total_bytes: Some(2_000_000_000),
            component_bytes_read: bytes,
            component_total_bytes: Some(2_000_000_000),
            files_checked: 0,
            total_files: None,
        }
    }
    #[test]
    fn one_formatter_distinguishes_hashing_checks_unknown_and_shard_totals() {
        let mut activity = report("text_encoder", 1_000_000_000);
        assert_eq!(
            message(Some(&activity)),
            "Loading text encoder — 1.0 / 2.0 GB"
        );
        activity.phase = LoadActivityPhase::Verifying;
        assert!(message(Some(&activity)).starts_with("Verifying text encoder —"));
        activity.phase = LoadActivityPhase::Checking;
        activity.files_checked = 3;
        activity.total_files = Some(7);
        assert_eq!(message(Some(&activity)), "Checking model files (3/7).");
        activity.phase = LoadActivityPhase::Loading;
        activity.component_total_bytes = None;
        activity.total_bytes = None;
        assert_eq!(
            message(Some(&activity)),
            "Loading text encoder (model.safetensors) — 1.0 GB"
        );
        assert_eq!(
            generator_phase(gen_core::LoadPhase::EncodingPrompt),
            "Encoding prompt."
        );
    }

    #[derive(Clone, Default)]
    struct Recorded {
        posts: Arc<Mutex<Vec<(String, Value, std::time::Instant)>>>,
        changed: Arc<Notify>,
        slow: Arc<AtomicBool>,
        entered: Arc<Notify>,
        release: Arc<Notify>,
    }
    async fn receive(
        Path(job): Path<String>,
        State(state): State<Recorded>,
        Json(payload): Json<Value>,
    ) -> Json<Value> {
        if state.slow.swap(false, Ordering::SeqCst) {
            state.entered.notify_one();
            state.release.notified().await;
        }
        state
            .posts
            .lock()
            .unwrap()
            .push((job.clone(), payload, std::time::Instant::now()));
        // Job-specific predicates share this signal, so every waiter must recheck its own posts.
        state.changed.notify_waiters();
        Json(crate::tests::job_snapshot_json(&job, false))
    }
    async fn api() -> (ApiClient, Recorded, tokio::task::JoinHandle<()>) {
        let state = Recorded::default();
        let app = Router::new()
            .route("/api/v1/jobs/:job/progress", post(receive))
            .with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut settings = crate::tests::test_settings("http://unused".to_owned(), None);
        settings.api_url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (ApiClient::new(&settings), state, server)
    }
    async fn wait_for(
        state: &Recorded,
        predicate: impl Fn(&[(String, Value, std::time::Instant)]) -> bool,
    ) {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let notified = state.changed.notified();
                if predicate(&state.posts.lock().unwrap()) {
                    return;
                }
                notified.await;
            }
        })
        .await
        .expect("progress should arrive without running a model");
    }
    fn normal(message: &str) -> ProgressRequest {
        crate::progress::progress_payload(
            JobStatus::Running,
            ProgressStage::Generating,
            0.4,
            message,
            None,
            None,
            None,
        )
    }

    #[tokio::test]
    async fn model_affinity_context_reaches_async_and_blocking_cache_owners() {
        let (api, _, server) = api().await;
        let keys = vec!["llm:requested-tier".to_owned()];
        with_job_model_keys(&api, "affinity-job", keys.clone(), None, async {
            assert_eq!(model_affinity_keys(), keys);
            let on_async = spawn(async { spawn_blocking(model_affinity_keys).await.unwrap() })
                .await
                .unwrap();
            assert_eq!(on_async, keys);
        })
        .await;
        assert!(model_affinity_keys().is_empty());
        server.abort();
    }

    #[tokio::test]
    async fn cancellation_control_survives_every_phase_until_terminal_without_message_matching() {
        let (api, recorded, server) = api().await;
        for (stage, terminal_status, terminal_stage) in [
            (
                ProgressStage::Generating,
                JobStatus::Canceled,
                ProgressStage::Canceled,
            ),
            (
                ProgressStage::Training,
                JobStatus::Failed,
                ProgressStage::Failed,
            ),
            (
                ProgressStage::Running,
                JobStatus::Completed,
                ProgressStage::Completed,
            ),
            (
                ProgressStage::Generating,
                JobStatus::Interrupted,
                ProgressStage::Interrupted,
            ),
        ] {
            with_job(&api, "job", async {
                generator_progress(&gen_core::Progress::Step {
                    current: 1,
                    total: 5,
                });
                crate::progress::update_job(&api, "job", normal("ordinary"))
                    .await
                    .unwrap();
                let mut acknowledgement = normal("authoritative control");
                acknowledgement.stage = stage.clone();
                crate::progress::update_job_cancelling(&api, "job", acknowledgement)
                    .await
                    .unwrap();
                let session = current("job").unwrap();
                gen_core::LoadActivityContext::capture().report(Some(report("transformer", 1)));
                generator_progress(&gen_core::Progress::Loading(
                    gen_core::LoadPhase::EncodingPrompt,
                ));
                generator_progress(&gen_core::Progress::PromptEncodingComplete);
                let request = gen_core::core_llm::TextLlmRequest {
                    progress: Some(text_observer()),
                    ..Default::default()
                };
                {
                    let _guard = request.install_progress();
                    gen_core::core_llm::report_generation_phase(
                        gen_core::core_llm::GenerationPhase::Prefilling,
                    );
                }
                {
                    let state = session.state.lock().unwrap();
                    assert!(!state.pending);
                    assert!(state.activity.is_none() && state.compute.is_none());
                }
                let mut late = normal("late ordinary progress");
                late.status = JobStatus::Saving;
                late.stage = ProgressStage::Saving;
                late.progress = serde_json::Number::from(1);
                late.eta_seconds = Some(serde_json::Number::from(99));
                late.result =
                    Some(serde_json::from_value(serde_json::json!({"freshAsset": true})).unwrap());
                crate::progress::update_job(&api, "job", late)
                    .await
                    .unwrap();
                {
                    let posts = recorded.posts.lock().unwrap();
                    let last = &posts.last().unwrap().1;
                    assert_eq!(last["message"], "authoritative control");
                    assert_eq!(last["status"], "running");
                    assert_eq!(last["stage"], serde_json::to_value(stage).unwrap());
                    assert_eq!(last["progress"], 0.4);
                    assert!(last.get("etaSeconds").is_none());
                    assert_eq!(
                        last["result"]["freshAsset"], true,
                        "control precedence retains fresh result data"
                    );
                }
                let mut done = normal("terminal outcome");
                done.status = terminal_status.clone();
                done.stage = terminal_stage;
                crate::progress::update_job(&api, "job", done)
                    .await
                    .unwrap();
                gen_core::LoadActivityContext::capture().report(Some(report("vae", 2)));
                generator_progress(&gen_core::Progress::Decoding);
                let state = session.state.lock().unwrap();
                assert!(state.closed && !state.pending);
                assert!(state.cancellation.is_none());
                let posts = recorded.posts.lock().unwrap();
                let last = &posts.last().unwrap().1;
                assert_eq!(last["message"], "terminal outcome");
                assert_eq!(
                    last["status"],
                    serde_json::to_value(terminal_status).unwrap()
                );
            })
            .await;
        }
        server.abort();
    }

    #[tokio::test]
    async fn cancellation_latches_before_slow_posts_and_cannot_be_replaced_by_queued_progress() {
        let (api, recorded, server) = api().await;
        with_job(&api, "job", async {
            recorded.slow.store(true, Ordering::SeqCst);
            let first_api = api.clone();
            let first = spawn(async move {
                crate::progress::update_job(&first_api, "job", normal("in flight")).await
            });
            tokio::time::timeout(Duration::from_secs(5), recorded.entered.notified())
                .await
                .unwrap();
            let ack_api = api.clone();
            let acknowledgement = spawn(async move {
                crate::progress::update_job_cancelling(
                    &ack_api,
                    "job",
                    normal("control acknowledgement"),
                )
                .await
            });
            let session = current("job").unwrap();
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let latched = session.state.lock().unwrap().cancellation.is_some();
                    if latched {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            // Both I/O and compute callbacks arrive while the acknowledgement waits for HTTP order.
            gen_core::LoadActivityContext::capture().report(Some(report("transformer", 1)));
            generator_progress(&gen_core::Progress::Step {
                current: 2,
                total: 5,
            });
            let late_api = api.clone();
            let late = spawn(async move {
                crate::progress::update_job(&late_api, "job", normal("obsolete queued phase")).await
            });
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let queued = session
                        .state
                        .lock()
                        .unwrap()
                        .baseline
                        .as_ref()
                        .is_some_and(|p| p.message == "obsolete queued phase");
                    if queued {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            let terminal_api = api.clone();
            let terminal_post = spawn(async move {
                let mut done = normal("terminal cancellation");
                done.status = JobStatus::Canceled;
                done.stage = ProgressStage::Canceled;
                crate::progress::update_job(&terminal_api, "job", done).await
            });
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let closed = session.state.lock().unwrap().closed;
                    if closed {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            recorded.release.notify_one();
            first.await.unwrap().unwrap();
            acknowledgement.await.unwrap().unwrap();
            late.await.unwrap().unwrap();
            terminal_post.await.unwrap().unwrap();
            let posts = recorded.posts.lock().unwrap();
            assert_eq!(
                posts.len(),
                4,
                "observer callbacks must not schedule a post after cancellation"
            );
            assert_eq!(posts[0].1["message"], "in flight");
            assert!(posts[1..3]
                .iter()
                .all(|post| post.1["message"] == "control acknowledgement"));
            assert_eq!(posts[3].1["message"], "terminal cancellation");
            assert_eq!(posts[3].1["status"], "canceled");
            let state = session.state.lock().unwrap();
            assert!(state.closed && !state.pending && state.cancellation.is_none());
        })
        .await;
        server.abort();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn blocking_async_and_cache_boundaries_share_one_observer_without_inference() {
        let (api, state, server) = api().await;
        with_job(&api, "job", async {
            spawn(async {
                spawn_blocking(|| {
                    gen_core::LoadActivityContext::capture()
                        .report(Some(report("audio", 1_000_000_000)));
                })
                .await
                .unwrap();
            })
            .await
            .unwrap();
            wait_for(&state, |posts| {
                posts
                    .iter()
                    .any(|p| p.1["message"] == "Loading audio — 1.0 / 2.0 GB")
            })
            .await;
            // Exercise the actual dedicated-cache submission mechanism with a plain integer model.
            let (tx, rx) = std::sync::mpsc::channel();
            let thread = std::thread::spawn(move || {
                let mut cache = crate::cache_thread::CacheThread::new(false);
                let job: crate::cache_thread::CacheJob<u8, u8> = rx.recv().unwrap();
                job(&mut cache);
            });
            crate::cache_thread::run_cached_with_access_after_cold_admission(
                &tx,
                1u8,
                |_| Ok(()),
                || {
                    gen_core::LoadActivityContext::capture()
                        .report(Some(report("training", 1_000_000_000)));
                    Ok(7u8)
                },
                |model, _| {
                    assert_eq!(*model, 7);
                    Ok(())
                },
                crate::cache_thread::SeamMessages {
                    entry_missing: "missing",
                    panic_reset: "panic",
                    worker_stopped: "stopped",
                    worker_dropped: "dropped",
                },
            )
            .await
            .unwrap();
            thread.join().unwrap();
            wait_for(&state, |posts| {
                posts
                    .iter()
                    .any(|p| p.1["message"] == "Loading training — 1.0 / 2.0 GB")
            })
            .await;
            generator_progress(&gen_core::Progress::Loading(
                gen_core::LoadPhase::EncodingPrompt,
            ));
            crate::progress::update_job(&api, "job", normal("Encoding prompt."))
                .await
                .unwrap();
        })
        .await;
        assert_eq!(
            state.posts.lock().unwrap().last().unwrap().1["message"],
            "Encoding prompt."
        );
        server.abort();
    }

    #[tokio::test]
    async fn active_prompt_resumes_after_internal_io_until_its_paired_end() {
        let (api, recorded, server) = api().await;
        with_job(&api, "job", async {
            generator_progress(&gen_core::Progress::Loading(
                gen_core::LoadPhase::EncodingPrompt,
            ));
            crate::progress::update_job(&api, "job", normal("ordinary prompt snapshot"))
                .await
                .unwrap();
            let context = gen_core::LoadActivityContext::capture();
            for bytes in [1, 2] {
                // Lazy text-weight reads belong to the still-active encoding call. There is no
                // new compute callback when the read returns; only the paired end retires it.
                context.report(Some(report("text_encoder", bytes)));
                crate::progress::update_job(&api, "job", normal("ordinary prompt snapshot"))
                    .await
                    .unwrap();
                assert!(recorded.posts.lock().unwrap().last().unwrap().1["message"]
                    .as_str()
                    .unwrap()
                    .starts_with("Loading text encoder"));
                context.report(None);
                crate::progress::update_job(&api, "job", normal("ordinary prompt snapshot"))
                    .await
                    .unwrap();
                assert_eq!(
                    recorded.posts.lock().unwrap().last().unwrap().1["message"],
                    "Encoding prompt."
                );
            }
            generator_progress(&gen_core::Progress::PromptEncodingComplete);
            crate::progress::update_job(&api, "job", normal("ordinary prompt snapshot"))
                .await
                .unwrap();
            assert_eq!(
                recorded.posts.lock().unwrap().last().unwrap().1["message"],
                "Preparing generation."
            );
        })
        .await;
        server.abort();
    }

    #[tokio::test]
    async fn active_step_resumes_after_internal_io_without_guessing_completion_from_its_counter() {
        let (api, recorded, server) = api().await;
        with_job(&api, "job", async {
            let context = gen_core::LoadActivityContext::capture();
            for current in [1, 2] {
                // Universal Step is a schedule position, not an end-of-compute signal, even
                // when current == total. Lazy reads may interrupt the same position repeatedly.
                generator_progress(&gen_core::Progress::Step { current, total: 2 });
                for bytes in [1, 2] {
                    context.report(Some(report("transformer", bytes)));
                    crate::progress::update_job(&api, "job", normal("ordinary step snapshot"))
                        .await
                        .unwrap();
                    assert!(recorded.posts.lock().unwrap().last().unwrap().1["message"]
                        .as_str()
                        .unwrap()
                        .starts_with("Loading transformer"));
                    context.report(None);
                    crate::progress::update_job(&api, "job", normal("ordinary step snapshot"))
                        .await
                        .unwrap();
                    assert_eq!(
                        recorded.posts.lock().unwrap().last().unwrap().1["message"],
                        format!("Generating step {current}/2.")
                    );
                }
            }
            generator_progress(&gen_core::Progress::Decoding);
            crate::progress::update_job(&api, "job", normal("ordinary step snapshot"))
                .await
                .unwrap();
            assert_eq!(
                recorded.posts.lock().unwrap().last().unwrap().1["message"],
                "Decoding."
            );
        })
        .await;
        server.abort();
    }

    #[tokio::test]
    async fn explicit_renderer_construction_replaces_sampling_across_lazy_decode_weight_io() {
        let (api, recorded, server) = api().await;
        with_job(&api, "job", async {
            generator_progress(&gen_core::Progress::Step {
                current: 2,
                total: 2,
            });
            let mut snapshot = normal("ordinary final step snapshot");
            crate::progress::update_job(&api, "job", snapshot.clone())
                .await
                .unwrap();
            // The producer owns the phase transition: sampling returned, then construction of
            // the decode component starts. The existing Renderer event must precede that read.
            generator_progress(&gen_core::Progress::Loading(gen_core::LoadPhase::Renderer));
            let context = gen_core::LoadActivityContext::capture();
            context.report(Some(report("vae", 25_200_000)));
            snapshot.progress = serde_json::Number::from_f64(0.95).unwrap();
            snapshot.eta_seconds = Some(serde_json::Number::from(7));
            crate::progress::update_job(&api, "job", snapshot.clone())
                .await
                .unwrap();
            assert!(recorded.posts.lock().unwrap().last().unwrap().1["message"]
                .as_str()
                .unwrap()
                .starts_with("Loading vae"));
            context.report(None);
            for eta in [6, 5] {
                // Delayed consumer snapshots (including ETA-only polls) cannot replace a newer
                // producer phase, even after HTTP ordering has delayed the ordinary event.
                snapshot.eta_seconds = Some(serde_json::Number::from(eta));
                crate::progress::update_job(&api, "job", snapshot.clone())
                    .await
                    .unwrap();
                assert_eq!(
                    recorded.posts.lock().unwrap().last().unwrap().1["message"],
                    "Preparing generation."
                );
            }
            generator_progress(&gen_core::Progress::Decoding);
            crate::progress::update_job(&api, "job", snapshot)
                .await
                .unwrap();
            assert_eq!(
                recorded.posts.lock().unwrap().last().unwrap().1["message"],
                "Decoding."
            );
        })
        .await;
        let posts = recorded.posts.lock().unwrap();
        let read = posts
            .iter()
            .position(|p| {
                p.1["message"]
                    .as_str()
                    .is_some_and(|m| m.starts_with("Loading vae"))
            })
            .unwrap();
        assert!(posts[read..]
            .iter()
            .all(|p| p.1["message"] != "Generating step 2/2."));
        server.abort();
    }

    #[tokio::test]
    async fn postprocessing_retires_steps_before_io_and_survives_io_completion() {
        let settings = crate::tests::test_settings("http://unused".to_owned(), None);
        let api = ApiClient::new(&settings);
        with_job(&api, "job", async {
            let context = gen_core::LoadActivityContext::capture();
            generator_progress(&gen_core::Progress::Step {
                current: 3,
                total: 3,
            });
            generator_progress(&gen_core::Progress::PostProcessing);
            let session = current("job").unwrap();
            assert_eq!(
                session.state.lock().unwrap().compute.as_ref().unwrap().0,
                "Finishing output."
            );
            context.report(Some(report("output_processor", 1_000_000)));
            {
                let state = session.state.lock().unwrap();
                assert!(state.activity.is_some());
                assert_eq!(state.compute.as_ref().unwrap().0, "Finishing output.");
            }
            generator_progress(&gen_core::Progress::PromptEncodingComplete);
            context.report(None);
            let state = session.state.lock().unwrap();
            assert!(state.activity.is_none());
            assert_eq!(state.compute.as_ref().unwrap().0, "Finishing output.");
            assert_eq!(state.compute.as_ref().unwrap().1, ProgressStage::Generating);
        })
        .await;
    }

    #[tokio::test]
    async fn prompt_end_retires_only_prompt_label_and_preserves_actual_io() {
        let settings = crate::tests::test_settings("http://unused".to_owned(), None);
        let api = ApiClient::new(&settings);
        with_job(&api, "job", async {
            let context = gen_core::LoadActivityContext::capture();
            generator_progress(&gen_core::Progress::Loading(
                gen_core::LoadPhase::EncodingPrompt,
            ));
            context.report(Some(report("transformer", 1_000_000_000)));
            generator_progress(&gen_core::Progress::PromptEncodingComplete);
            let session = current("job").unwrap();
            {
                let state = session.state.lock().unwrap();
                assert_eq!(state.activity.as_ref().unwrap().component, "transformer");
                assert_eq!(state.compute.as_ref().unwrap().0, "Preparing generation.");
                assert!(!state.prompt_encoding);
            }
            context.report(None);
            let state = session.state.lock().unwrap();
            assert!(state.activity.is_none());
            assert_eq!(state.compute.as_ref().unwrap().0, "Preparing generation.");
        })
        .await;
    }

    #[tokio::test]
    async fn late_prompt_end_preserves_newer_compute_and_other_prompt_contracts() {
        let settings = crate::tests::test_settings("http://unused".to_owned(), None);
        let api = ApiClient::new(&settings);
        with_job(&api, "job", async {
            for (progress, expected) in [
                (
                    gen_core::Progress::Step {
                        current: 4,
                        total: 8,
                    },
                    "Generating step 4/8.",
                ),
                (gen_core::Progress::Decoding, "Decoding."),
                (gen_core::Progress::PostProcessing, "Finishing output."),
                (
                    gen_core::Progress::Loading(gen_core::LoadPhase::Renderer),
                    "Preparing generation.",
                ),
                (gen_core::Progress::ConditioningComplete, "Generating."),
            ] {
                generator_progress(&gen_core::Progress::Loading(
                    gen_core::LoadPhase::EncodingPrompt,
                ));
                generator_progress(&progress);
                let session = current("job").unwrap();
                let revision = session.state.lock().unwrap().revision;
                generator_progress(&gen_core::Progress::PromptEncodingComplete);
                let state = session.state.lock().unwrap();
                assert_eq!(state.compute.as_ref().unwrap().0, expected);
                assert_eq!(state.revision, revision, "late completion must be a no-op");
            }
            // LLM prompt encoding uses the same display text, but a separate typed contract.
            generator_progress(&gen_core::Progress::Loading(
                gen_core::LoadPhase::EncodingPrompt,
            ));
            let request = gen_core::core_llm::TextLlmRequest {
                progress: Some(text_observer()),
                ..Default::default()
            };
            let _guard = request.install_progress();
            gen_core::core_llm::report_generation_phase(
                gen_core::core_llm::GenerationPhase::EncodingPrompt,
            );
            generator_progress(&gen_core::Progress::PromptEncodingComplete);
            let session = current("job").unwrap();
            assert_eq!(
                session.state.lock().unwrap().compute.as_ref().unwrap().0,
                "Encoding prompt."
            );
        })
        .await;
    }

    #[tokio::test]
    async fn slow_posts_and_queued_prompt_updates_cannot_restore_completed_encoding() {
        let (api, state, server) = api().await;
        state.slow.store(true, Ordering::SeqCst);
        with_job(&api, "job", async {
            generator_progress(&gen_core::Progress::Loading(
                gen_core::LoadPhase::EncodingPrompt,
            ));
            tokio::time::timeout(Duration::from_secs(5), state.entered.notified())
                .await
                .unwrap();
            let context = gen_core::LoadActivityContext::capture();
            context.report(Some(report("transformer", 1_000_000_000)));
            generator_progress(&gen_core::Progress::PromptEncodingComplete);
            // Model an older ordinary channel event already waiting behind the slow POST.
            let queued = spawn({
                let api = api.clone();
                async move {
                    crate::progress::update_job(&api, "job", normal("Encoding prompt."))
                        .await
                        .unwrap();
                }
            });
            tokio::task::yield_now().await;
            state.release.notify_one();
            queued.await.unwrap();
            wait_for(&state, |posts| {
                posts
                    .last()
                    .is_some_and(|p| p.1["message"] == "Loading transformer — 1.0 / 2.0 GB")
            })
            .await;
            context.report(None);
            wait_for(&state, |posts| {
                posts
                    .last()
                    .is_some_and(|p| p.1["message"] == "Preparing generation.")
            })
            .await;
            crate::progress::update_job(&api, "job", normal("Encoding prompt."))
                .await
                .unwrap();
            assert_eq!(
                state.posts.lock().unwrap().last().unwrap().1["message"],
                "Preparing generation."
            );
            generator_progress(&gen_core::Progress::Step {
                current: 5,
                total: 8,
            });
            generator_progress(&gen_core::Progress::PromptEncodingComplete);
            crate::progress::update_job(&api, "job", normal("Encoding prompt."))
                .await
                .unwrap();
            assert_eq!(
                state.posts.lock().unwrap().last().unwrap().1["message"],
                "Generating step 5/8."
            );
        })
        .await;
        let posts = state.posts.lock().unwrap();
        let transformer = posts
            .iter()
            .position(|p| p.1["message"] == "Loading transformer — 1.0 / 2.0 GB")
            .unwrap();
        assert!(posts[transformer..]
            .iter()
            .all(|p| p.1["message"] != "Encoding prompt."));
        server.abort();
    }

    #[tokio::test]
    async fn observer_scopes_keep_large_future_storage_off_the_parent_stack() {
        struct LargeFuture([u8; 64 * 1024]);
        impl Future for LargeFuture {
            type Output = u8;
            fn poll(
                self: std::pin::Pin<&mut Self>,
                _: &mut std::task::Context<'_>,
            ) -> std::task::Poll<u8> {
                std::task::Poll::Ready(self.0[0])
            }
        }
        let context = Context::capture();
        let scoped = context.scope(LargeFuture([7; 64 * 1024]));
        assert!(
            std::mem::size_of_val(&scoped) < 1024,
            "a scope must not inline the handler's storage"
        );
        assert_eq!(scoped.await, 7);
        assert_eq!(spawn(LargeFuture([8; 64 * 1024])).await.unwrap(), 8);
        let (api, _, server) = api().await;
        let job = with_job(&api, "job", LargeFuture([9; 64 * 1024]));
        assert!(
            std::mem::size_of_val(&job) < 1024,
            "the job observer must not inline the handler's storage"
        );
        assert_eq!(job.await, 9);
        server.abort();
    }

    #[tokio::test]
    async fn universal_text_request_observer_reports_real_phase_changes_without_model_compute() {
        let (api, state, server) = api().await;
        with_job(&api, "job", async {
            let observer = text_observer();
            let (tx, rx) = std::sync::mpsc::channel();
            let task = spawn_blocking(move || {
                let request = gen_core::core_llm::TextLlmRequest {
                    progress: Some(observer),
                    ..Default::default()
                };
                let _guard = request.install_progress();
                while let Ok(phase) = rx.recv() {
                    gen_core::core_llm::report_generation_phase(phase);
                }
            });
            for (phase, expected) in [
                (
                    gen_core::core_llm::GenerationPhase::EncodingPrompt,
                    "Encoding prompt.",
                ),
                (
                    gen_core::core_llm::GenerationPhase::Prefilling,
                    "Prefilling prompt.",
                ),
                (
                    gen_core::core_llm::GenerationPhase::Generating,
                    "Generating text.",
                ),
            ] {
                tx.send(phase).unwrap();
                wait_for(&state, |posts| {
                    posts.last().is_some_and(|p| p.1["message"] == expected)
                })
                .await;
            }
            drop(tx);
            task.await.unwrap();
            wait_for(&state, |posts| {
                posts
                    .last()
                    .is_some_and(|p| p.1["message"] == "Preparing text generation.")
            })
            .await;
        })
        .await;
        server.abort();
    }

    #[tokio::test]
    async fn slow_posts_never_block_io_and_obsolete_reports_cannot_follow_compute() {
        let (api, state, server) = api().await;
        state.slow.store(true, Ordering::SeqCst);
        with_job(&api, "job", async {
            let context = gen_core::LoadActivityContext::capture();
            context.report(Some(report("transformer", 1)));
            state.entered.notified().await;
            let start = std::time::Instant::now();
            for bytes in 2..1_000 {
                context.report(Some(report("transformer", bytes)));
            }
            assert!(
                start.elapsed() < Duration::from_secs(1),
                "HTTP backpressure reached I/O callback"
            );
            let compute = spawn({
                let api = api.clone();
                async move {
                    generator_progress(&gen_core::Progress::Loading(
                        gen_core::LoadPhase::EncodingPrompt,
                    ));
                    crate::progress::update_job(&api, "job", normal("Encoding prompt."))
                        .await
                        .unwrap();
                }
            });
            tokio::task::yield_now().await;
            state.release.notify_one();
            compute.await.unwrap();
            context.report(None);
            wait_for(&state, |posts| posts.len() >= 3).await;
        })
        .await;
        let posts = state.posts.lock().unwrap();
        let compute = posts
            .iter()
            .position(|p| p.1["message"] == "Encoding prompt.")
            .unwrap();
        assert!(posts[compute..]
            .iter()
            .all(|p| p.1["message"] == "Encoding prompt."));
        assert!(
            posts.len() <= 3,
            "obsolete byte updates must coalesce: {} posts",
            posts.len()
        );
        server.abort();
    }

    #[tokio::test]
    async fn each_job_waiter_observes_its_recorded_progress() {
        fn poll_once<F: Future<Output = ()>>(future: std::pin::Pin<&mut F>) -> std::task::Poll<()> {
            let mut context = std::task::Context::from_waker(std::task::Waker::noop());
            future.poll(&mut context)
        }

        let state = Recorded::default();
        let mut b = Box::pin(wait_for(&state, |posts| {
            posts.iter().any(|post| post.0 == "job-b")
        }));
        let mut a = Box::pin(wait_for(&state, |posts| {
            posts.iter().any(|post| post.0 == "job-a")
        }));
        // Register B first, so a single-consumer notification for A wakes the wrong predicate.
        assert!(poll_once(b.as_mut()).is_pending());
        assert!(poll_once(a.as_mut()).is_pending());
        let _ = receive(
            Path("job-a".to_owned()),
            State(state.clone()),
            Json(serde_json::json!({"message":"alpha"})),
        )
        .await;
        assert!(
            poll_once(b.as_mut()).is_pending(),
            "job B has not reported yet"
        );
        let _ = receive(
            Path("job-b".to_owned()),
            State(state.clone()),
            Json(serde_json::json!({"message":"beta"})),
        )
        .await;
        assert_eq!(
            state.posts.lock().unwrap().len(),
            2,
            "both progress callbacks arrived"
        );
        assert!(
            poll_once(a.as_mut()).is_ready(),
            "job A must observe its recorded post"
        );
        assert!(
            poll_once(b.as_mut()).is_ready(),
            "job B must observe its recorded post after its earlier wake was for job A"
        );
    }

    async fn isolation() {
        let (api, state, server) = api().await;
        let a = with_job(&api, "job-a", async {
            for _ in 0..10 {
                spawn(async {
                    tokio::task::yield_now().await;
                    spawn_blocking(|| {
                        gen_core::LoadActivityContext::capture().report(Some(report("alpha", 9)))
                    })
                    .await
                    .unwrap();
                })
                .await
                .unwrap();
            }
            wait_for(&state, |posts| posts.iter().any(|p| p.0 == "job-a")).await;
        });
        let b = with_job(&api, "job-b", async {
            for _ in 0..10 {
                spawn(async {
                    tokio::task::yield_now().await;
                    spawn_blocking(|| {
                        gen_core::LoadActivityContext::capture().report(Some(report("beta", 9)))
                    })
                    .await
                    .unwrap();
                })
                .await
                .unwrap();
            }
            wait_for(&state, |posts| posts.iter().any(|p| p.0 == "job-b")).await;
        });
        tokio::join!(a, b);
        for (job, payload, _) in state.posts.lock().unwrap().iter() {
            let component = if job == "job-a" { "alpha" } else { "beta" };
            assert!(
                payload["message"].as_str().unwrap().contains(component),
                "{job}: {payload}"
            );
        }
        assert!(!gen_core::LoadActivityContext::capture().is_observed());
        server.abort();
    }
    #[tokio::test]
    async fn interleaved_jobs_on_one_runtime_thread_keep_their_own_context() {
        isolation().await;
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn migrated_jobs_keep_their_own_context() {
        isolation().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn saved_quantization_context_reaches_loader_threads_without_leaking() {
        let (api, _, server) = api().await;
        let data = tempfile::tempdir().unwrap();
        let source = tempfile::tempdir().unwrap();
        let cache = Arc::new(
            sceneworks_core::quantization_cache::SavedQuantizations::new(
                data.path(),
                source.path().to_owned(),
                "test".into(),
                "test/checkpoint".into(),
            ),
        );
        let expected: Arc<dyn gen_core::QuantizationArtifactCache> = cache.clone();
        let nested_api = api.clone();
        assert!(gen_core::QuantizationCacheContext::capture()
            .cache()
            .is_none());
        with_job(&api, "cached-job", async move {
            assert!(gen_core::QuantizationCacheContext::capture()
                .cache()
                .is_none());
            with_quantization_cache(Some(cache), async move {
                assert_eq!(current_session().unwrap().job_id, "cached-job");
                with_job(&nested_api, "uncached-job", async {
                    assert!(gen_core::QuantizationCacheContext::capture()
                        .cache()
                        .is_none());
                })
                .await;
                assert!(gen_core::QuantizationCacheContext::capture()
                    .cache()
                    .is_some());
                spawn(async move {
                    tokio::task::yield_now().await;
                    spawn_blocking(move || {
                        let context = gen_core::QuantizationCacheContext::capture();
                        assert!(Arc::ptr_eq(context.cache().unwrap(), &expected));
                        assert_eq!(current_session().unwrap().job_id, "cached-job");
                    })
                    .await
                    .unwrap();
                })
                .await
                .unwrap();
            })
            .await;
            assert!(gen_core::QuantizationCacheContext::capture()
                .cache()
                .is_none());
        })
        .await;
        assert!(gen_core::QuantizationCacheContext::capture()
            .cache()
            .is_none());
        tokio::task::spawn_blocking(|| {
            assert!(gen_core::QuantizationCacheContext::capture()
                .cache()
                .is_none());
        })
        .await
        .unwrap();
        server.abort();
    }

    #[test]
    fn rank_bridge_drops_obsolete_loads_and_finishes_before_terminal_output() {
        let received = Arc::new(Mutex::new(Vec::new()));
        let messages = received.clone();
        let bridge = ProcessBridge::new(move |activity| {
            messages.lock().unwrap().push(message(activity.as_ref()));
        });
        let context = gen_core::LoadActivityContext::capture();
        for bytes in 0..1000 {
            context.report(Some(report("transformer", bytes)));
        }
        bridge.regular(|| received.lock().unwrap().push("Training step 1".to_owned()));
        drop(bridge);
        received.lock().unwrap().push("Done".to_owned());
        let received = received.lock().unwrap();
        let compute = received
            .iter()
            .position(|v| v == "Training step 1")
            .unwrap();
        assert_eq!(&received[compute..], &["Training step 1", "Done"]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn observer_and_spawned_forwarder_stamp_attempt_credentials_on_claimed_job() {
        use axum::http::StatusCode;
        use axum::response::IntoResponse;
        use sceneworks_core::attempt_staging::{
            ATTEMPT_ID_KEY, ATTEMPT_TOKEN_KEY, FINALIZATION_KEY_KEY,
        };
        use sceneworks_core::contracts::{JobType, WorkerCapability};
        use sceneworks_core::jobs_store::{
            AttemptProgressBinding, CreateJob, JobsStore, ProgressUpdate, RegisterWorker,
        };

        #[derive(Clone)]
        struct ClaimedApiState {
            store: Arc<JobsStore>,
            posts: Arc<Mutex<Vec<(StatusCode, Value)>>>,
            changed: Arc<Notify>,
        }

        async fn claimed_progress(
            State(state): State<ClaimedApiState>,
            Path(job_id): Path<String>,
            Json(body): Json<Value>,
        ) -> impl IntoResponse {
            let parsed: ProgressRequest =
                serde_json::from_value(body.clone()).expect("valid progress request");
            let attempt_id = parsed.extra.get(ATTEMPT_ID_KEY).and_then(Value::as_str);
            let attempt_token = parsed.extra.get(ATTEMPT_TOKEN_KEY).and_then(Value::as_str);
            let finalization_key = parsed
                .extra
                .get(FINALIZATION_KEY_KEY)
                .and_then(Value::as_str);
            let binding = AttemptProgressBinding {
                attempt_id,
                attempt_token,
                finalization_key,
            };
            let update = ProgressUpdate {
                status: parsed.status,
                stage: parsed.stage,
                progress: parsed.progress.as_f64().unwrap_or(0.0),
                message: parsed.message,
                error: parsed.error,
                result: parsed.result,
                eta_seconds: parsed.eta_seconds.as_ref().and_then(|n| n.as_f64()),
                peak_gpu_memory_pct: parsed.peak_gpu_memory_pct.as_ref().and_then(|n| n.as_f64()),
                peak_gpu_load_pct: parsed.peak_gpu_load_pct.as_ref().and_then(|n| n.as_f64()),
                backend: parsed.backend,
                worker_id: parsed.worker_id,
            };
            let response = match state.store.update_job_progress_with_attempt(
                &job_id,
                update,
                Some(&binding),
                None,
                None,
            ) {
                Ok(outcome) => (
                    StatusCode::OK,
                    Json(serde_json::to_value(&outcome.job).unwrap()),
                ),
                Err(error) => (
                    StatusCode::CONFLICT,
                    Json(serde_json::json!({ "error": error.to_string() })),
                ),
            };
            state.posts.lock().unwrap().push((response.0, body));
            state.changed.notify_waiters();
            response
        }

        let temp = tempfile::tempdir().unwrap();
        let store = Arc::new(JobsStore::new(temp.path().join("jobs.sqlite")));
        store.initialize().unwrap();
        store
            .register_worker(RegisterWorker {
                worker_id: "worker-test".into(),
                gpu_id: "cpu".into(),
                gpu_name: None,
                capabilities: vec![WorkerCapability::ModelImport],
                loaded_models: vec![],
                utilization: None,
            })
            .unwrap();
        let created = store
            .create_job(CreateJob {
                job_type: JobType::ModelImport,
                project_id: None,
                project_name: None,
                payload: serde_json::json!({ "modelId": "test-model" })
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
        let claimed = store
            .claim_next_job("worker-test")
            .unwrap()
            .expect("worker claims queued job");
        assert_eq!(claimed.id, created.id);
        let attempt_claim = store
            .active_attempt_claim(&claimed.id, "worker-test")
            .unwrap()
            .expect("claimed job must hold server-minted attemptId and attemptToken");

        let state = ClaimedApiState {
            store: store.clone(),
            posts: Arc::new(Mutex::new(Vec::new())),
            changed: Arc::new(Notify::new()),
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/api/v1/jobs/:job_id/progress", post(claimed_progress))
            .with_state(state.clone());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut settings = crate::tests::test_settings("http://unused".to_owned(), None);
        settings.api_url = format!("http://{addr}");
        settings.worker_id = "worker-test".to_owned();
        let api = ApiClient::new(&settings);
        let job_id = claimed.id.clone();

        // Negative control: without ACTIVE_ATTEMPT, the store rejects observer updates with 409.
        with_job(&api, &job_id, async {
            gen_core::LoadActivityContext::capture().report(Some(report("unscoped", 512)));
            tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    let notified = state.changed.notified();
                    if !state.posts.lock().unwrap().is_empty() {
                        break;
                    }
                    notified.await;
                }
            })
            .await
            .expect("unscoped observer post observed");
        })
        .await;
        {
            let posts = state.posts.lock().unwrap();
            assert_eq!(posts.len(), 1);
            assert_eq!(posts[0].0, StatusCode::CONFLICT);
        }

        // With ACTIVE_ATTEMPT scoped around with_job, BOTH observer-driven Session::publish
        // updates (before any baseline) AND load_progress::spawn forwarders (matching
        // upscale_jobs.rs's Iris tile forwarder) must stamp attemptId + attemptToken and
        // succeed with 200 OK against the claimed job.
        let attempt_ctx = crate::generation_lane::staging::AttemptContext::from_claim(
            Some(attempt_claim.attempt_id.clone()),
            Some(attempt_claim.attempt_token.clone()),
        );
        crate::progress::with_active_attempt(Some(attempt_ctx), async {
            with_job(&api, &job_id, async {
                gen_core::LoadActivityContext::capture()
                    .report(Some(report("transformer", 1_000_000_000)));
                tokio::time::timeout(Duration::from_secs(2), async {
                    loop {
                        let notified = state.changed.notified();
                        if state.posts.lock().unwrap().len() >= 2 {
                            break;
                        }
                        notified.await;
                    }
                })
                .await
                .expect("scoped observer post observed");

                let after_load = store.get_job(&job_id).unwrap();
                assert_eq!(after_load.status, JobStatus::LoadingModel);
                assert_eq!(after_load.message, "Loading transformer — 1.0 / 2.0 GB");

                let forward_api = api.clone();
                let forward_job = job_id.clone();
                let forwarded = spawn(async move {
                    crate::progress::update_job(
                        &forward_api,
                        &forward_job,
                        crate::progress::progress_payload(
                            JobStatus::Running,
                            ProgressStage::Running,
                            0.25,
                            "Restoring image (tile 1/4).",
                            None,
                            None,
                            None,
                        ),
                    )
                    .await
                })
                .await
                .unwrap()
                .expect("spawned forwarder progress update must succeed with 200 OK");
                assert_eq!(forwarded.status, JobStatus::Running);
                assert_eq!(forwarded.message, "Restoring image (tile 1/4).");
            })
            .await;
        })
        .await;

        let posts = state.posts.lock().unwrap();
        assert_eq!(
            posts.len(),
            3,
            "expected unscoped + observer + forwarder posts"
        );
        for idx in [1usize, 2usize] {
            assert_eq!(posts[idx].0, StatusCode::OK, "post {idx}: {:?}", posts[idx]);
            assert_eq!(
                posts[idx].1[ATTEMPT_ID_KEY].as_str(),
                Some(attempt_claim.attempt_id.as_str()),
                "post {idx} must stamp attemptId"
            );
            assert_eq!(
                posts[idx].1[ATTEMPT_TOKEN_KEY].as_str(),
                Some(attempt_claim.attempt_token.as_str()),
                "post {idx} must stamp attemptToken"
            );
        }
        let persisted = store.get_job(&job_id).unwrap();
        assert_eq!(persisted.status, JobStatus::Running);
        assert_eq!(persisted.message, "Restoring image (tile 1/4).");

        server.abort();
    }
}
