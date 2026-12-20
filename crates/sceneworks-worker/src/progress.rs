//! Job status/progress plumbing: building [`ProgressRequest`]s and posting terminal/cancel states.
use super::*;

/// Grace window the [`CancelJoinGuard::cancel_and_join`] teardown gives the tripped engine to wind
/// down cooperatively (sc-8804, F-003) before it force-abandons the task. The converted consumers
/// wrap `tokio::task::spawn_blocking`, and `JoinHandle::abort()` is INERT on an already-running
/// blocking task — so the teardown's real job is to AWAIT the task long enough for the engine's
/// between-steps cancel-flag poll (a denoise step, a VAE decode, a checkpoint save, or the cold
/// `crate::inference_runtime::load()`/quantize) to actually stop the GPU work before the consumer returns and the
/// worker claims the next job. 30s covers a between-steps cooperative stop for the slowest of those
/// ops without being so long a genuinely wedged engine can hang the worker for minutes.
pub(crate) const CANCEL_JOIN_GRACE: std::time::Duration = std::time::Duration::from_secs(30);

/// Hard abandon deadline (sc-8804, F-003): once the grace window elapses the teardown `abort()`s the
/// handle (best-effort — inert on a running blocking task) and waits at most this long for the
/// runtime to reap a cooperative task before giving up and letting the worker proceed regardless. A
/// wedged blocking task can outlive this; the bound guarantees the worker is never blocked forever.
pub(crate) const CANCEL_JOIN_ABANDON: std::time::Duration = std::time::Duration::from_secs(5);

/// RAII guard binding a running blocking/GPU task to the `select!`-loop that streams its progress
/// (sc-8804, F-003). Every streaming consumer spawns a blocking task that owns a long GPU denoise
/// or training run, then sits in a `select! { channel, interval }` loop posting progress via
/// `update_job(...).await?` / `heartbeat(...).await?`. On a transient POST failure or a 409 (the
/// stale-sweep reclaimed the job) that `?` returns the consumer early — but a bare
/// `JoinHandle` does NOT stop its task when dropped, so the GPU/training thread keeps burning
/// unified memory while the worker returns and claims the next job. That is two concurrent GPU
/// workloads on one Metal device (the sc-8390 SIGKILL/OOM class).
///
/// This guard closes that gap. The PRIMARY teardown is [`Self::cancel_and_join`]: on any error path
/// (the `?`-return shapes) the consumer calls it explicitly to trip the engine [`CancelFlag`] and
/// then AWAIT a bounded join ([`CANCEL_JOIN_GRACE`] + [`CANCEL_JOIN_ABANDON`]) so the blocking GPU
/// task has actually wound down (or hit the hard abandon deadline) before the job function yields
/// and the worker claims the next job. `abort()` alone can't do this — it is inert on a running
/// blocking task, so an awaited bounded join is the only teardown that satisfies "worker does not
/// claim the next job until the GPU task wound down". The synchronous `Drop` remains as a
/// best-effort backstop (trip + `abort()`) for any path that forgets the explicit teardown, but it
/// cannot await and so must not be relied on as the primary mechanism. The happy path calls
/// [`Self::into_handle`] to reclaim the raw handle and `.await` it normally — the guard is then
/// inert (its `Drop` is a no-op), so a clean completion never aborts anything.
///
/// A cooperative cancel flag the guard can trip on drop. `gen_core::CancelFlag` and
/// `gen_core::core_llm::CancelFlag` are the same unified type, so one trait impl covers every
/// streaming consumer (image/video/training/analysis/LLM) without duplicate wrappers.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) trait CancelHandle {
    fn cancel(&self);

    /// Return the underlying [`gen_core::CancelFlag`] when backed by one, so
    /// [`StreamSupervisor`] and [`CancelJoinGuard`] can register it with the active MLX memory
    /// guard (SW-7426 / E12) for immediate cooperative cancellation on critical pressure.
    fn as_cancel_flag(&self) -> Option<&gen_core::CancelFlag> {
        None
    }
}

impl CancelHandle for gen_core::CancelFlag {
    fn cancel(&self) {
        gen_core::CancelFlag::cancel(self)
    }

    fn as_cancel_flag(&self) -> Option<&gen_core::CancelFlag> {
        Some(self)
    }
}

/// Gated to the job handlers that use it (`native_lane`);
/// on the plain-Linux parity build it is unused, so allow dead_code only there.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) struct CancelJoinGuard<C: CancelHandle, R> {
    cancel: Option<C>,
    handle: Option<tokio::task::JoinHandle<R>>,
}

#[cfg_attr(not(native_lane), allow(dead_code))]
impl<C: CancelHandle, R> CancelJoinGuard<C, R> {
    /// Bind a spawned blocking task to its engine cancel flag. On an error path the consumer calls
    /// [`Self::cancel_and_join`] to trip the flag and awaited-bounded-join the task before the job
    /// function unwinds.
    ///
    /// Pass `None` for the flag ONLY when the task's engine exposes no cooperative cancel. In that
    /// case there is a HONEST RESIDUAL: `cancel_and_join` still awaits the task for the grace window
    /// (so the consumer does not drop-and-run), but with no flag to trip, a `spawn_blocking` task
    /// that ignores `abort()` runs to its natural end — it is NOT stopped, only waited-for up to the
    /// bounded deadline. Do not read the old "abort-on-drop still applies" as protection: `abort()`
    /// is inert on a running blocking task. The remaining `None`-cancel callers are single-shot
    /// bounded operations with nothing to interrupt (kps/SCRFD, person-detect/YOLO11, ArcFace
    /// compare, the interleave document write) — a deliberate per-engine decision, see
    /// [`run_blocking_with_heartbeat`]. Everything loop-shaped passes `Some` (sc-9123): the
    /// multi-minute engine-API-locked case (SenseNova VQA/interleave) got a real per-token/per-step
    /// cancel flag, and the worker-side pose loops (DWPose batch detect + skeleton render) check a
    /// real flag between images/persons.
    pub(crate) fn new(cancel: impl Into<Option<C>>, handle: tokio::task::JoinHandle<R>) -> Self {
        let cancel = cancel.into();
        if let Some(flag) = cancel.as_ref().and_then(CancelHandle::as_cancel_flag) {
            crate::memory_guard::register_active_cancel_flag(flag);
        }
        Self {
            cancel,
            handle: Some(handle),
        }
    }

    /// Reclaim the raw [`JoinHandle`] on the success path so the caller can `.await` it. This
    /// disarms the guard — its `Drop` becomes a no-op — so a clean completion never aborts the task.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn into_handle(mut self) -> tokio::task::JoinHandle<R> {
        // Disarm the guard: clear the cancel flag too so the ensuing `Drop` is a total no-op — a
        // clean completion must neither cancel nor abort the reclaimed task.
        self.cancel = None;
        self.handle.take().expect("guard handle taken exactly once")
    }

    /// Mutable access to the wrapped [`JoinHandle`] so a consumer that owns its own `select!` loop
    /// can poll the task in-place (`&mut *guard.handle_mut()`) while the guard keeps the
    /// cancel-and-abort-on-drop protection armed for every early `?` return in that loop.
    pub(crate) fn handle_mut(&mut self) -> &mut tokio::task::JoinHandle<R> {
        self.handle.as_mut().expect("guard handle present")
    }

    /// Disarm the guard after the wrapped task has already resolved through `handle_mut()`: drop
    /// the (finished) handle and clear the cancel flag so the ensuing `Drop` neither cancels nor
    /// aborts. Used by the two heartbeat helpers, which poll the task in-place and then need to
    /// stand the guard down once its arm has completed.
    pub(crate) fn disarm(&mut self) {
        self.cancel = None;
        // The task has resolved; drop its handle without touching the flag. (A resolved handle's
        // drop is a no-op teardown, and dropping the raw handle here avoids a future-drop lint.)
        drop(self.handle.take());
    }

    /// PRIMARY error-path teardown (sc-8804, F-003). Trip the engine cancel flag (cooperative bail),
    /// then AWAIT a bounded join of the blocking task so the GPU/training work has actually wound
    /// down before the consumer returns and the worker claims the next job. `abort()` is inert on an
    /// already-running blocking task, so the awaited join — NOT the abort — is what closes the
    /// double-GPU window: it holds the job function until the engine's between-steps cancel poll
    /// stops the work, up to [`CANCEL_JOIN_GRACE`]. If the grace window elapses (a wedged / not-yet-
    /// cancellable op) it `abort()`s (best effort) and waits at most [`CANCEL_JOIN_ABANDON`] more for
    /// a cooperative task to be reaped, then returns regardless so a stuck engine can never hang the
    /// worker forever. Idempotent: after it runs, the guard is disarmed (its `Drop` is a no-op).
    ///
    /// Must be called on EVERY error path — the `?` on a progress/heartbeat POST failure and the
    /// channel-close path alike — before the error propagates out of the job function.
    pub(crate) async fn cancel_and_join(&mut self) {
        let _ = self.cancel_and_join_result().await;
    }

    /// The same bounded teardown, retaining a completed task result for consumers that must
    /// distinguish a fatal owner fault from the error that initiated cancellation.
    pub(crate) async fn cancel_and_join_result(
        &mut self,
    ) -> Option<Result<R, tokio::task::JoinError>> {
        if let Some(cancel) = self.cancel.take() {
            cancel.cancel();
        }
        let mut handle = self.handle.take()?;
        // Bounded cooperative wind-down: await the task itself so the consumer does not return while
        // the GPU work is still live. A between-steps cancel poll resolves the handle here.
        if let Ok(result) = tokio::time::timeout(CANCEL_JOIN_GRACE, &mut handle).await {
            return Some(result);
        }
        // Grace exceeded — the op did not reach a cancel checkpoint in time. `abort()` (inert on a
        // running blocking task, effective on a cooperative async one), then give the runtime a
        // bounded window to reap it before we abandon the wait and let the worker proceed.
        handle.abort();
        tokio::time::timeout(CANCEL_JOIN_ABANDON, handle).await.ok()
    }
}

impl<C: CancelHandle, R> Drop for CancelJoinGuard<C, R> {
    fn drop(&mut self) {
        // Reached only on an early/error return that never called `into_handle` — trip the engine
        // cancel flag (cooperative bail) and abort the task (non-cooperative teardown) so the GPU
        // work stops instead of leaking alongside the next claimed job (sc-8804).
        if let Some(cancel) = self.cancel.take() {
            cancel.cancel();
        }
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

pub(crate) async fn fail_job(
    api: &ApiClient,
    job_id: &str,
    message: &str,
    error: Option<String>,
) -> WorkerResult<()> {
    update_job(
        api,
        job_id,
        progress_payload(
            JobStatus::Failed,
            ProgressStage::Failed,
            1.0,
            message,
            error,
            None,
            None,
        ),
    )
    .await?;
    Ok(())
}

pub(crate) async fn check_cancel(api: &ApiClient, job_id: &str, message: &str) -> WorkerResult<()> {
    if let Some(oom) = crate::memory_guard::intercept_oom_cancel_for_job(job_id) {
        return Err(WorkerError::OutOfMemory(oom));
    }
    let job: JobSnapshot = api.get_json(&format!("/api/v1/jobs/{job_id}")).await?;
    if job.cancel_requested {
        mark_job_canceled(api, job_id, message).await?;
        return Err(WorkerError::Canceled(message.to_owned()));
    }
    Ok(())
}

pub(crate) async fn mark_job_canceled(
    api: &ApiClient,
    job_id: &str,
    message: &str,
) -> WorkerResult<()> {
    update_job(
        api,
        job_id,
        progress_payload(
            JobStatus::Canceled,
            ProgressStage::Canceled,
            1.0,
            message,
            None,
            None,
            None,
        ),
    )
    .await?;
    Ok(())
}

/// Run a long, self-contained blocking `task` while keeping the worker's heartbeat alive (and,
/// when given a `cancel` flag, honoring a user cancel). This is the SHARED keepalive every
/// long-inline compute path should use: the Rust worker sends no periodic heartbeat on its own
/// during a job, and posting job *progress* does NOT refresh the worker's `last_seen` (only a
/// terminal status does), so without a `Busy` ping every `progress_report_interval` (5–15s) a job
/// that runs silently past the API's worker-timeout (default 90s) gets swept to `interrupted`
/// mid-flight — then the worker's next post is 409'd and the job looks "stuck" (sc-8200, sc-8390).
///
/// Before this existed the same `select!` was open-coded per handler, so new paths (LoRA training,
/// VQA, pose/kps/person-detect) were missed — exactly the gap that hung a Krea2 LoRA run at a slow
/// step-500 checkpoint save. Streaming consumers that already own an event loop
/// (`training_jobs::consume_training_events`, caption/model/prompt/media/video) inline the same
/// interval arm instead; this helper is for the single-blocking-task shape.
///
/// `task` must own all its work — it cannot report progress between ticks. The helper pings
/// `WorkerStatus::Busy` every interval without posting any intermediate job status. When `cancel`
/// is `Some`, it also polls the API for a user cancel and trips the flag; un-interruptible compute
/// finishes its current op, then we post the terminal `Canceled` (`cancel_message`) and return
/// `WorkerError::Canceled`. On a heartbeat POST failure it performs the F-003 teardown
/// (`guard.cancel_and_join()`) before returning the error, so a `Some(cancel)` task is bounded-
/// joined rather than dropped-and-run (sc-8804).
///
/// Pass `None` ONLY for paths whose work is a single bounded operation with no loop for a flag to
/// interrupt. HONEST RESIDUAL: with `None` there is no flag to trip, so the teardown can only
/// AWAIT the task (up to the grace window) — a `spawn_blocking` task that ignores `abort()` still
/// runs to its natural end. The COMPLETE list of remaining `None` callers, each an explicit
/// per-engine decision documented at its call site (sc-9123): the single-shot detectors
/// (kps/SCRFD, person-detect/YOLO11) and the ArcFace embedding compare — each is one bounded
/// forward pass on one image/frame (plus a cold weight load), so threading cancel through those
/// engine surfaces would buy nothing the bounded join doesn't already give — the smart-select SAM3
/// image ops (box/points, `segment_jobs`, sc-8908 / F-106), likewise one bounded SAM3 forward pass
/// on one image with no per-step loop for a flag to poll (the video `propagate` path DOES thread a
/// real flag) — and the interleave document write (bounded PNG encode + fs rename, where a mid-write
/// abort is worse than finishing). Everything loop-shaped passes `Some`: SenseNova VQA/interleave threads a REAL
/// `CancelFlag` the engines poll per decoded token and per denoise step (mlx-gen #634 + the candle
/// sc-9123 sibling), and the worker-side pose loops (DWPose multi-image batch detect + the
/// per-person skeleton render) check a real flag between iterations in worker code — no engine
/// change needed (sc-9123). If you add a `None` caller, add it to this list and document the
/// decision at the call site. Do NOT re-add a "abort-on-drop still applies" claim — abort is inert
/// on a running blocking task.
///
/// Every consumer is a job handler gated behind `any(target_os = "macos", feature =
/// "backend-candle")`, so on the plain-Linux parity build (neither) this is unused — allow
/// dead_code there only, keeping real dead-code detection on the configs that do call it.
/// The instant a user cancel is first observed (the flag has just been tripped), the optional
/// `on_cancel_acknowledged` closure runs once — before the terminal `Canceled` is posted. Callers
/// use it to post an intermediate "Canceling…" job update so the UI acknowledges the cancel while an
/// un-interruptible op finishes, instead of appearing frozen until it flips terminal (the image
/// upscale path, sc-8928). Its error is treated exactly like a heartbeat POST failure: bounded-join
/// teardown, then propagate. Pass [`no_cancel_ack`] when there's nothing extra to post.
///
/// A cancel first observed after the task has already resolved did not cancel anything: the
/// task's result is returned as if the cancel had arrived just after this function returned — the
/// case every caller's own later cancel checks already handle (sc-22999). A cancel observed while
/// the task is still running trips its flag; if the task then returns `Ok` anyway (it had passed
/// its last cancel checkpoint) the finished work is discarded and the job posts `Canceled`. A task
/// whose `Ok` is a committed side effect uses [`run_blocking_with_heartbeat_keeping_ok`] instead.
#[cfg_attr(not(native_lane), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_blocking_with_heartbeat<R, F, Fut>(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    cancel: Option<gen_core::CancelFlag>,
    cancel_message: &str,
    task_label: &'static str,
    on_cancel_acknowledged: Option<F>,
    task: tokio::task::JoinHandle<WorkerResult<R>>,
) -> WorkerResult<R>
where
    R: Send + 'static,
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = WorkerResult<()>>,
{
    heartbeat_until_resolved(
        api,
        settings,
        job_id,
        cancel,
        cancel_message,
        task_label,
        on_cancel_acknowledged,
        task,
        false,
    )
    .await
}

/// [`run_blocking_with_heartbeat`] for a task whose `Ok` is a committed side effect: the YuE2
/// engine publishes its run directory before it returns `Ok` (sc-22999). A cancel observed while
/// the task runs still trips its flag, and a task that honors it still ends the job `Canceled`;
/// but a task that returns `Ok` (it had passed its last cancel checkpoint and published) has its
/// result returned instead of discarded — discarding it would end the job canceled with a
/// published run no job owns.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_blocking_with_heartbeat_keeping_ok<R, F, Fut>(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    cancel: Option<gen_core::CancelFlag>,
    cancel_message: &str,
    task_label: &'static str,
    on_cancel_acknowledged: Option<F>,
    task: tokio::task::JoinHandle<WorkerResult<R>>,
) -> WorkerResult<R>
where
    R: Send + 'static,
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = WorkerResult<()>>,
{
    heartbeat_until_resolved(
        api,
        settings,
        job_id,
        cancel,
        cancel_message,
        task_label,
        on_cancel_acknowledged,
        task,
        true,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn heartbeat_until_resolved<R, F, Fut>(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    cancel: Option<gen_core::CancelFlag>,
    cancel_message: &str,
    task_label: &'static str,
    on_cancel_acknowledged: Option<F>,
    task: tokio::task::JoinHandle<WorkerResult<R>>,
    keep_ok_after_cancel: bool,
) -> WorkerResult<R>
where
    R: Send + 'static,
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = WorkerResult<()>>,
{
    let mut on_cancel_acknowledged = on_cancel_acknowledged;
    // Bind the blocking task to its cancel flag. On any heartbeat/`?` early return below we perform
    // the explicit awaited bounded-join teardown (`guard.cancel_and_join()`) BEFORE the error
    // propagates, so the still-running GPU task is actually wound down (or hard-abandoned) before
    // this function yields and the worker claims the next job — a bare `abort()` on drop is inert on
    // a running blocking task and would leak it (sc-8804, F-003).
    let mut guard: CancelJoinGuard<gen_core::CancelFlag, WorkerResult<R>> =
        CancelJoinGuard::new(cancel.clone(), task);
    let mut canceled = false;
    let mut interval = tokio::time::interval(progress_report_interval(settings));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            result = &mut *guard.handle_mut() => {
                // The task has RESOLVED. Disarm the guard first (before any `?`) so a task/join
                // error never drops an armed guard and re-aborts an already-finished handle
                // (reviewer note: `??` used to precede disarm). The reclaimed value is handled
                // below; the guard is now inert.
                guard.disarm();
                let value = result.map_err(|error| task_join_error(task_label, error))?;
                // An engine that honors the tripped `cancel` flag itself (the per-frame video
                // cancel contract, gen-core d8038beb) surfaces `WorkerError::Canceled` from
                // inside the task; post the terminal `Canceled` here exactly like the
                // poll-detected path below so the job never dangles non-terminal (sc-8807).
                if let Err(WorkerError::Canceled(message)) = &value {
                    let message = message.clone();
                    mark_job_canceled(api, job_id, &message).await?;
                    return Err(WorkerError::Canceled(message));
                }
                let value = value?;
                if (canceled || crate::memory_guard::oom_cancel_requested())
                    && !keep_ok_after_cancel
                {
                    mark_job_canceled(api, job_id, cancel_message).await?;
                    return Err(WorkerError::Canceled(cancel_message.to_owned()));
                }
                return Ok(value);
            }
            _ = interval.tick() => {
                // A heartbeat POST failure / 409 here must NOT drop-and-run: bounded-join the task
                // first so the GPU work has wound down before we return the error (sc-8804).
                if let Err(error) =
                    heartbeat(api, settings, WorkerStatus::Busy, Some(job_id)).await
                {
                    guard.cancel_and_join().await;
                    return Err(error);
                }
                if let Some(flag) = &cancel {
                    // sc-9618: a process shutdown is a cancel checkpoint too — short-circuit the API
                    // poll (a local flag read) so a quit trips the blocking task's engine cancel at the
                    // next heartbeat tick instead of winding down only at the loop grace window.
                    if !canceled
                        && (shutdown_requested()
                            || crate::memory_guard::oom_cancel_requested()
                            || cancel_requested_peek(api, job_id).await)
                    {
                        // sc-22999: the task can resolve while this arm awaits its heartbeat POST and
                        // cancel peek. A cancel observed after that raced a finished task: leave the
                        // flag and `canceled` alone so the next iteration returns its result.
                        if guard.handle_mut().is_finished() {
                            continue;
                        }
                        flag.cancel();
                        canceled = true;
                        // Fire the one-shot cancel-acknowledged hook (e.g. post an intermediate
                        // "Canceling…" update). Its failure is teardown-then-propagate like a
                        // heartbeat POST failure (sc-8928).
                        if let Some(hook) = on_cancel_acknowledged.take() {
                            if let Err(error) = hook().await {
                                guard.cancel_and_join().await;
                                return Err(error);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// A well-typed `None` for [`run_blocking_with_heartbeat`]'s `on_cancel_acknowledged` param, for the
/// callers with no intermediate "Canceling…" update to post. Naming a concrete future type lets the
/// compiler infer `F`/`Fut` at the `None` call sites without a turbofish (sc-8928).
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn no_cancel_ack() -> Option<fn() -> std::future::Ready<WorkerResult<()>>> {
    None
}

/// Await a bounded blocking task while keeping the worker's heartbeat alive on the progress
/// interval. Cross-platform, cancel-free sibling of [`run_blocking_with_heartbeat`]: use it for a
/// SINGLE bounded pass with nothing to interrupt — the post-download SHA-256 of one file, or one
/// blob copy — where the only hazard is that the pass can outlast the stale-worker timeout
/// (`jobs_store::mark_stale_workers_interrupted`) and get the still-healthy worker swept to
/// `interrupted` mid-op. A multi-GB weight hash routinely exceeds that 90s window, which is exactly
/// how a model import froze with "No heartbeat from the worker for 90s" even though the worker was
/// alive and hashing (sc-13856 / GitHub #1690, the verify/finalize half the sc-11939 transfer
/// watchdog didn't cover).
///
/// It carries NO [`gen_core::CancelFlag`]/teardown machinery precisely because there is no per-step
/// loop to trip: the task runs to its natural end either way (same posture as the `None`-cancel
/// bounded callers of [`run_blocking_with_heartbeat`]). Unlike a long GPU/training run, a read-only
/// hash or a file copy holds no GPU/unified-memory contention, so on the early-return path (a
/// heartbeat POST transport failure, or a 409 from the stale sweep having already reclaimed the job)
/// the bounded task is simply left to finish on the blocking pool rather than force-joined. For work
/// that MUST wind down on cancel, use [`run_blocking_with_heartbeat`] instead.
pub(crate) async fn heartbeat_while_blocking<R: Send + 'static>(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    task_label: &'static str,
    task: tokio::task::JoinHandle<WorkerResult<R>>,
) -> WorkerResult<R> {
    let mut task = task;
    let period = progress_report_interval(settings);
    let now = tokio::time::Instant::now();
    // Schedule the first beat one period after the worker's LAST heartbeat, not one period after
    // this call. Callers run this in loops — one call per shard when verifying a resumed
    // multi-shard download — and a per-call clock that each sub-interval hash resets never fires:
    // a Wan2.2 14B verify of ~3s shards posted progress every 3s yet sent no heartbeat, and the
    // sweep interrupted it exactly 90s after its claim. An overdue beat fires immediately; a
    // recent one is not repeated, so a lone fast hash still costs no redundant POST.
    let first = crate::last_heartbeat_sent(&settings.worker_id)
        .map_or(now + period, |sent| (sent + period).max(now));
    let mut interval = tokio::time::interval_at(first, period);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            result = &mut task => {
                return result.map_err(|error| task_join_error(task_label, error))?;
            }
            _ = interval.tick() => {
                heartbeat(api, settings, WorkerStatus::Busy, Some(job_id)).await?;
            }
        }
    }
}

/// Keep the worker's heartbeat alive across a REGION rather than around a single task.
///
/// [`heartbeat_while_blocking`] covers one bounded `JoinHandle`, and the streaming consumers cover
/// their own `select!` loop with an interval arm (sc-4276). Between those two lies the stretch a job
/// spends after its "Preparing" post and before the generation stream opens: the route's pre-load
/// admission pass — provider footprint queries, the tier ladder's residency probes, decode-quality
/// binding. Nothing there is one awaitable task and nothing there is a loop, so neither existing
/// mechanism reaches it, and it went unheartbeated.
///
/// It is not a small window. On an Apple-Silicon host loading a 33 GB Krea bundle that pass measured
/// 95 s between the source guard returning and `image_pipeline_load_start` — five seconds past the
/// 90 s stale-worker sweep (`jobs_store::mark_stale_workers_interrupted`), which marked the job
/// `interrupted` under a worker that was healthy and working. The job then died on its next progress
/// POST with `409 ... is already interrupted`.
///
/// Held as an RAII guard so it covers whatever it is scoped over, including the `?` and cancel paths.
/// Overlapping a consumer's own interval arm is deliberate and harmless — a heartbeat is an
/// idempotent `last_seen_at` stamp — and overlap is what makes one guard at the dispatch seam cover
/// every route instead of each route having to remember its own admission pass.
///
/// The pump is a spawned task, not an arm of the caller's loop, precisely because the region it
/// covers is synchronous: an admission pass that blocks its runtime thread cannot poll anything, so
/// the ticks have to come from elsewhere. That is sound on the worker's multi-threaded runtime
/// (`#[tokio::main]` in `apps/rust-worker`) and on the API's in-process pool.
///
/// Heartbeat failures are logged and swallowed. There is no caller to return them to, and the two
/// realistic causes — a transport blip, or a 409 because the sweep already reclaimed the job — are
/// both handled where the job's next real progress POST lands.
pub(crate) struct HeartbeatPump {
    handle: tokio::task::JoinHandle<()>,
}

impl HeartbeatPump {
    pub(crate) fn start(api: &ApiClient, settings: &Settings, job_id: &str) -> Self {
        // The caller has just posted a Busy heartbeat of its own alongside the status update
        // this guard is scoped from, so an immediate first beat would be a redundant POST.
        let first = tokio::time::Instant::now() + progress_report_interval(settings);
        Self::start_at(api, settings, job_id, first)
    }

    /// Like [`Self::start`], but schedules the first beat one period after the worker's LAST
    /// heartbeat (immediately when that is already overdue), as [`heartbeat_while_blocking`] does.
    /// For a region entered after an unknown stretch without one, such as a terminal commit.
    pub(crate) fn start_overdue(api: &ApiClient, settings: &Settings, job_id: &str) -> Self {
        let now = tokio::time::Instant::now();
        let period = progress_report_interval(settings);
        let first = crate::last_heartbeat_sent(&settings.worker_id)
            .map_or(now + period, |sent| (sent + period).max(now));
        Self::start_at(api, settings, job_id, first)
    }

    fn start_at(
        api: &ApiClient,
        settings: &Settings,
        job_id: &str,
        first: tokio::time::Instant,
    ) -> Self {
        let api = api.clone();
        let settings = settings.clone();
        let job_id = job_id.to_owned();
        let period = progress_report_interval(&settings);
        let handle = crate::load_progress::spawn(async move {
            let mut interval = tokio::time::interval_at(first, period);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                interval.tick().await;
                if let Err(error) =
                    heartbeat(&api, &settings, WorkerStatus::Busy, Some(&job_id)).await
                {
                    tracing::debug!(
                        event = "heartbeat_pump_post_failed",
                        jobId = %job_id,
                        error = %error,
                        "region heartbeat failed; the job's next progress post reports the outcome"
                    );
                }
            }
        });
        Self { handle }
    }
}

impl Drop for HeartbeatPump {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

/// Await one region of job work under a [`HeartbeatPump`]. A managed model import copies the whole
/// checkpoint into staging before it hashes anything; that copy emits no progress, and a multi-GB
/// copy outlasts the 90s stale-worker sweep (`jobs_store::mark_stale_workers_interrupted`). The
/// H3 terminal campaign's import copy took about two minutes and the healthy job was swept to
/// `interrupted` with "No heartbeat from the worker for 90s" (run 40560917627).
pub(crate) async fn with_job_heartbeat<T>(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    work: impl std::future::Future<Output = WorkerResult<T>>,
) -> WorkerResult<T> {
    let _heartbeat = HeartbeatPump::start(api, settings, job_id);
    work.await
}

/// Check-only cancel poll (sc-5515): returns `true` when the user requested
/// cancellation, WITHOUT posting any status. Unlike [`check_cancel`] this never
/// writes the terminal `Canceled`. In-loop generation/training pollers that sit in
/// front of a long, un-interruptible compute use this so the job stays non-terminal
/// ("Cancelling…") until the in-flight work actually stops; they post the terminal
/// `Canceled` themselves only once it does (sc-5515 image, sc-5516 video/training/detail).
/// Posting terminal at acknowledgement time frees the worker row
/// (`jobs_store::update_job_progress`) while the worker process is still busy, so
/// the next queued job is told a worker is free that isn't — deferring the
/// terminal write to actual-stop keeps the two in sync. Transient GET failures are
/// tolerated (read as "not canceled", retried on the next poll) so an API hiccup
/// never aborts a multi-minute run by being misread as a user cancel (sc-4174).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) async fn cancel_requested_peek(api: &ApiClient, job_id: &str) -> bool {
    let outcome: WorkerResult<JobSnapshot> = api.get_json(&format!("/api/v1/jobs/{job_id}")).await;
    match outcome {
        Ok(job) => job.cancel_requested,
        Err(error) => {
            tracing::warn!(
                event = "cancel_poll_failed",
                jobId = %job_id,
                error = %error,
                "cancel poll failed; retrying on the next poll"
            );
            false
        }
    }
}

tokio::task_local! {
    /// The process-shutdown [`gen_core::CancelFlag`] for the in-flight job (sc-9618, F-043 follow-up).
    /// `run_job_with_shutdown` trips a shared flag on SIGTERM/Ctrl-C and awaits the un-dropped job
    /// future (bounded by `shutdown_timeout_seconds`) — that guarantees correctness (no dangling
    /// `running`) for EVERY handler regardless of whether it observes the flag. This task-local lets the
    /// per-engine GPU consumer loops ALSO honor it at their existing per-step cancel checkpoints so a
    /// prompt/gen stops mid-step on quit instead of waiting out the grace window, WITHOUT threading the
    /// flag through ~30 stream-handler signatures (and desyncing an MLX/candle twin in the process).
    /// `run_utility_job` scopes it via [`with_shutdown_flag`] around its whole dispatch, and every
    /// consumer loop (image `consume_gen_events`, video `generate_video`, training
    /// `consume_training_events`, `run_batched_analysis_job`, image-detail) runs inside that same task
    /// (the only `tokio::spawn`s below it are the model-producer tasks, which poll the ENGINE flag), so
    /// the scope reaches every checkpoint. Unset outside a job (e.g. unit tests) ⇒ [`shutdown_requested`]
    /// reads `false`.
    pub(crate) static SHUTDOWN_FLAG: gen_core::CancelFlag;
    /// The private capability minted by the accepted claim. It is scoped to one
    /// job future and leaves the worker only on that job's terminal progress POST.
    pub(crate) static EXECUTION_CLAIM_CAPABILITY: Option<String>;
    /// Immutable receipt supplied only by the exact-replay claim. Route
    /// preflight compares this with the chosen plan before inference starts.
    pub(crate) static EXACT_REPLAY_EXPECTED: Option<sceneworks_core::execution_receipt::TrustedExecutionReceipt>;
    /// Project root resolved by the worker rather than an output fact.
    pub(crate) static EXECUTION_PROJECT_ROOT: Option<PathBuf>;
    /// Active server-minted attempt identity, private token, and idempotent finalization key
    /// (`SW-7059` / APP-5 / §4.4). Scoped to one claimed job future.
    pub(crate) static ACTIVE_ATTEMPT: Option<crate::generation_lane::staging::AttemptContext>;
    /// Active attempt-owned output stager scoped across one generation job (`SW-7059`).
    pub(crate) static ACTIVE_ATTEMPT_STAGER: Option<crate::generation_lane::staging::SharedAttemptStager>;
    /// The settings of the worker running the claimed job, scoped by `run_job_with_shutdown`, so a
    /// terminal commit reached through `update_job_terminal_with_redelivery` (which carries only an
    /// [`ApiClient`]) can keep the worker's heartbeat alive while it redelivers.
    pub(crate) static JOB_SETTINGS: Settings;
}

/// Run one claimed job with [`JOB_SETTINGS`] bound for the whole dispatch.
pub(crate) async fn with_job_settings<F>(settings: Settings, future: F) -> F::Output
where
    F: std::future::Future,
{
    JOB_SETTINGS.scope(settings, future).await
}

thread_local! {
    /// Per-poll / blocking-thread fallback for [`ACTIVE_ATTEMPT`], installed by
    /// [`crate::load_progress::Context::install`] so spawned forwarders and blocking helpers retain
    /// the claiming attempt's `(attemptId, attemptToken)` credentials alongside the load observer.
    static THREAD_ACTIVE_ATTEMPT: std::cell::RefCell<Option<crate::generation_lane::staging::AttemptContext>> =
        const { std::cell::RefCell::new(None) };
}

pub(crate) struct ThreadActiveAttemptGuard {
    previous: Option<crate::generation_lane::staging::AttemptContext>,
}

impl Drop for ThreadActiveAttemptGuard {
    fn drop(&mut self) {
        THREAD_ACTIVE_ATTEMPT.with(|slot| *slot.borrow_mut() = self.previous.take());
    }
}

pub(crate) fn install_thread_active_attempt(
    attempt: Option<crate::generation_lane::staging::AttemptContext>,
) -> ThreadActiveAttemptGuard {
    ThreadActiveAttemptGuard {
        previous: THREAD_ACTIVE_ATTEMPT.with(|slot| slot.replace(attempt)),
    }
}

pub(crate) async fn with_active_attempt<F>(
    attempt: Option<crate::generation_lane::staging::AttemptContext>,
    future: F,
) -> F::Output
where
    F: std::future::Future,
{
    ACTIVE_ATTEMPT.scope(attempt, future).await
}

pub(crate) fn current_attempt_context() -> Option<crate::generation_lane::staging::AttemptContext> {
    match ACTIVE_ATTEMPT.try_with(Clone::clone) {
        Ok(attempt) => attempt,
        Err(_) => THREAD_ACTIVE_ATTEMPT.with(|slot| slot.borrow().clone()),
    }
}

pub(crate) async fn with_active_attempt_stager<F>(
    stager: Option<crate::generation_lane::staging::SharedAttemptStager>,
    future: F,
) -> F::Output
where
    F: std::future::Future,
{
    ACTIVE_ATTEMPT_STAGER.scope(stager, future).await
}

pub(crate) fn current_attempt_stager(
) -> Option<crate::generation_lane::staging::SharedAttemptStager> {
    ACTIVE_ATTEMPT_STAGER.try_with(Clone::clone).ok().flatten()
}

pub(crate) async fn with_execution_project_root<F>(root: Option<PathBuf>, future: F) -> F::Output
where
    F: std::future::Future,
{
    EXECUTION_PROJECT_ROOT.scope(root, future).await
}

pub(crate) async fn with_exact_replay_expected<F>(
    expected: Option<sceneworks_core::execution_receipt::TrustedExecutionReceipt>,
    future: F,
) -> F::Output
where
    F: std::future::Future,
{
    EXACT_REPLAY_EXPECTED.scope(expected, future).await
}

pub(crate) async fn with_execution_claim_capability<F>(
    capability: Option<String>,
    future: F,
) -> F::Output
where
    F: std::future::Future,
{
    EXECUTION_CLAIM_CAPABILITY.scope(capability, future).await
}

/// Run `future` with the process-shutdown [`SHUTDOWN_FLAG`] task-local bound to `shutdown`, so every
/// consumer loop awaited within it can consult [`shutdown_requested`] at its cancel checkpoints
/// (sc-9618). Scoped once around `run_utility_job`'s dispatch.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) async fn with_shutdown_flag<F>(shutdown: gen_core::CancelFlag, future: F) -> F::Output
where
    F: std::future::Future,
{
    SHUTDOWN_FLAG.scope(shutdown, future).await
}

/// Whether a process shutdown has been requested for the in-flight job (sc-9618). Reads the
/// [`SHUTDOWN_FLAG`] task-local scoped by [`with_shutdown_flag`]; `false` when unset (outside a job, or
/// a unit test that calls a consumer directly). Consumer-loop cancel checkpoints OR this in alongside
/// the API `cancel_requested_peek` user-cancel poll, so a shutdown trips the engine cancel at the next
/// step exactly like a user cancel would.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn shutdown_requested() -> bool {
    SHUTDOWN_FLAG
        .try_with(|flag| flag.is_cancelled())
        .unwrap_or(false)
}

pub(crate) async fn update_job(
    api: &ApiClient,
    job_id: &str,
    payload: ProgressRequest,
) -> WorkerResult<JobSnapshot> {
    if payload.status == JobStatus::Canceled {
        if let Some(oom) = crate::memory_guard::intercept_oom_cancel_for_job(job_id) {
            return Err(WorkerError::OutOfMemory(oom));
        }
    }
    if let Some(session) = crate::load_progress::current(job_id) {
        return session.post(api, payload).await;
    }
    post_job_progress(api, job_id, payload).await
}

/// Commit a terminal progress report with idempotent redelivery over transient transport / 5xx /
/// lost-ack failures using the active attempt's `(attempt_id, attempt_token, finalization_key)`
/// (`SW-7059` / AC2). Serializes behind `load_progress::Session` when active.
pub(crate) async fn update_job_terminal_with_redelivery(
    api: &ApiClient,
    job_id: &str,
    payload: ProgressRequest,
) -> WorkerResult<JobSnapshot> {
    if payload.status == JobStatus::Canceled {
        if let Some(oom) = crate::memory_guard::intercept_oom_cancel_for_job(job_id) {
            return Err(WorkerError::OutOfMemory(oom));
        }
    }
    if let Some(session) = crate::load_progress::current(job_id) {
        return session.post_terminal(api, payload).await;
    }
    post_job_terminal_with_redelivery(api, job_id, payload).await
}

/// Post a nonterminal cancellation acknowledgement with precedence over later phase reports.
/// The explicit control channel avoids inferring cancellation from a UI message or shared stage.
#[cfg(any(test, native_lane))]
pub(crate) async fn update_job_cancelling(
    api: &ApiClient,
    job_id: &str,
    payload: ProgressRequest,
) -> WorkerResult<JobSnapshot> {
    if let Some(session) = crate::load_progress::current(job_id) {
        return session.post_cancelling(api, payload).await;
    }
    post_job_progress(api, job_id, payload).await
}

async fn prepare_job_progress_payload(
    api: &ApiClient,
    mut payload: ProgressRequest,
) -> WorkerResult<ProgressRequest> {
    // Stamp the reporting worker so the server can reject the write if this
    // worker no longer owns the job (swept stale / canceled / reclaimed). The
    // resulting 409 propagates as WorkerError::Api and aborts the local job
    // handling — i.e. the worker abandons the job (sc-4172).
    payload.worker_id = Some(api.worker_id.clone());
    let is_terminal = JobStatus::terminal_statuses().contains(&payload.status.as_str());
    if let Some(attempt) = current_attempt_context() {
        attempt.stamp_progress_request(&mut payload, is_terminal);
    }
    if is_terminal {
        if let Some(capability) = EXECUTION_CLAIM_CAPABILITY
            .try_with(Clone::clone)
            .ok()
            .flatten()
        {
            payload.extra.insert(
                "executionClaimCapability".to_owned(),
                Value::String(capability),
            );
            if payload.status == JobStatus::Completed
                && !payload.extra.contains_key("executionReceipt")
            {
                if let Some(result) = payload.result.clone() {
                    let root = EXECUTION_PROJECT_ROOT.try_with(Clone::clone).ok().flatten();
                    let receipt = crate::load_progress::spawn_blocking(move || {
                        unavailable_completed_receipt(&result, root.as_deref())
                    })
                    .await
                    .map_err(|error| crate::task_join_error("completed media receipt", error))??;
                    if let Some(receipt) = receipt {
                        payload.extra.insert("executionReceipt".to_owned(), receipt);
                    }
                }
            }
        }
    }
    Ok(payload)
}

pub(crate) async fn post_job_progress(
    api: &ApiClient,
    job_id: &str,
    payload: ProgressRequest,
) -> WorkerResult<JobSnapshot> {
    let payload = prepare_job_progress_payload(api, payload).await?;
    api.post_json(&format!("/api/v1/jobs/{job_id}/progress"), &payload)
        .await
}

pub(crate) async fn post_job_terminal_with_redelivery(
    api: &ApiClient,
    job_id: &str,
    payload: ProgressRequest,
) -> WorkerResult<JobSnapshot> {
    // Binding the receipt can hash a large output before the transport even starts.
    // A terminal commit can outlast the 90s stale-worker sweep: the API promotes and indexes the
    // job's assets before it answers, and redelivery retries up to five 30s timeouts. A worker that
    // sends no heartbeat meanwhile is marked offline, and the stranded-job sweep then fails every
    // queued candle job (`candle_unavailable`) although the worker is alive and about to claim them.
    let _heartbeat = JOB_SETTINGS
        .try_with(|settings| HeartbeatPump::start_overdue(api, settings, job_id))
        .ok();
    let payload = prepare_job_progress_payload(api, payload).await?;
    let attempt = current_attempt_context();
    let transport = crate::generation_lane::staging::ApiTerminalTransport::new(api);
    crate::generation_lane::staging::commit_terminal_with_redelivery(
        &transport,
        job_id,
        payload,
        attempt.as_ref().map(|a| a.attempt_id.as_str()),
        attempt.as_ref().and_then(|a| a.attempt_token.as_deref()),
        attempt.as_ref().map(|a| a.finalization_key.as_str()),
        crate::generation_lane::staging::TerminalCommitPolicy::default(),
    )
    .await
}

/// A completed route without the provider's report still records its claimed
/// attempt and output association. It cannot qualify for exact replay. Native
/// routes replace this with their actual completed provider report and file
/// digests at their terminal boundary.
fn unavailable_completed_receipt(
    result: &JsonObject,
    project_root: Option<&Path>,
) -> WorkerResult<Option<Value>> {
    use sceneworks_core::execution_receipt::{OutputExecutionBinding, WorkerExecutionReceipt};
    use std::io::Read;
    let writes = result
        .get("assetWrites")
        .or_else(|| result.get("datasetWrites"))
        .and_then(Value::as_array);
    let expected_count = result
        .get("expectedCount")
        .and_then(Value::as_u64)
        .and_then(|count| usize::try_from(count).ok())
        .or_else(|| writes.map(|writes| writes.len()))
        .unwrap_or(1);
    let output_count = writes
        .filter(|writes| !writes.is_empty())
        .and_then(|writes| {
            writes
                .iter()
                .map(|write| {
                    write
                        .get("index")
                        .and_then(Value::as_u64)
                        .and_then(|index| usize::try_from(index).ok())
                })
                .collect::<Option<Vec<_>>>()
        })
        .and_then(|indices| indices.into_iter().max()?.checked_add(1))
        .unwrap_or(expected_count);
    if output_count == 0 || output_count > 10_000 {
        return Ok(None);
    }
    let mut outputs = (0..output_count)
        .map(|output_index| OutputExecutionBinding {
            output_index,
            execution: None,
            artifact_ids: Vec::new(),
            artifact_sha256: Vec::new(),
            stages: Vec::new(),
        })
        .collect::<Vec<_>>();
    if let Some(writes) = writes {
        let confined_root = project_root.map(Path::canonicalize).transpose()?;
        for (position, fact) in writes.iter().enumerate() {
            let Some(id) = fact.get("assetId").and_then(Value::as_str) else {
                return Ok(None);
            };
            let output_index = fact
                .get("index")
                .and_then(Value::as_u64)
                .and_then(|index| usize::try_from(index).ok())
                .unwrap_or(position);
            let Some(output) = outputs.get_mut(output_index) else {
                return Ok(None);
            };
            output.artifact_ids.push(id.to_owned());
            if let Some(report) = fact.get("workerExecutionReport") {
                if output
                    .execution
                    .as_ref()
                    .is_some_and(|previous| previous != report)
                {
                    return Err(WorkerError::InvalidPayload(
                        "completed output has conflicting provider reports".into(),
                    ));
                }
                output.execution = Some(report.clone());
            }
            if let Some(stages) = fact.get("workerExecutionStages") {
                let stages: Vec<sceneworks_core::execution_receipt::ExecutionStageBinding> =
                    serde_json::from_value(stages.clone()).map_err(WorkerError::Json)?;
                if !output.stages.is_empty() && output.stages != stages {
                    return Err(WorkerError::InvalidPayload(
                        "completed output has conflicting provider stages".into(),
                    ));
                }
                output.stages = stages;
            }
            if let Some(relative) = fact
                .get(sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY)
                .or_else(|| fact.get("mediaPath"))
                .and_then(Value::as_str)
            {
                let root = confined_root.as_ref().ok_or_else(|| {
                    WorkerError::InvalidPayload("completed media has no project root".into())
                })?;
                let path = root.join(relative).canonicalize()?;
                if !path.starts_with(root) || !path.is_file() {
                    return Err(WorkerError::InvalidPayload(
                        "completed media escapes the project".into(),
                    ));
                }
                let mut file = std::fs::File::open(path)?;
                let mut digest = Sha256::new();
                let mut buffer = [0u8; 64 * 1024];
                loop {
                    let count = file.read(&mut buffer)?;
                    if count == 0 {
                        break;
                    }
                    digest.update(&buffer[..count]);
                }
                output
                    .artifact_sha256
                    .push(sceneworks_core::hashing::hex(&digest.finalize()));
            }
        }
    }
    for output in &mut outputs {
        if output.artifact_sha256.len() != output.artifact_ids.len() {
            output.artifact_sha256.clear();
        }
    }
    let receipt = WorkerExecutionReceipt {
        version: sceneworks_core::execution_receipt::EXECUTION_RECEIPT_VERSION,
        execution: result
            .get("workerExecutionReport")
            .cloned()
            .unwrap_or_else(|| {
                serde_json::json!({
                    "state":"unavailable",
                    "reason":{
                        "code":"provider_report_unavailable",
                        "detail":"completed route did not publish a provider execution report",
                        "missing_facts":["provider_resolved_execution"]
                    }
                })
            }),
        outputs,
        stages: result
            .get("workerExecutionStages")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(WorkerError::Json)?
            .unwrap_or_default(),
        low_res_start: crate::image_jobs::extract_low_res_start_receipt_value(
            &serde_json::Value::Object(result.clone()),
        )
        .or_else(|| {
            writes
                .and_then(|w| w.first())
                .and_then(crate::image_jobs::extract_low_res_start_receipt_value)
        })
        .map(serde_json::from_value)
        .transpose()
        .map_err(WorkerError::Json)?,
        chained_denoise_passes: crate::image_jobs::extract_chained_denoise_passes_receipt_value(
            &serde_json::Value::Object(result.clone()),
        )
        .or_else(|| {
            writes
                .and_then(|w| w.first())
                .and_then(crate::image_jobs::extract_chained_denoise_passes_receipt_value)
        })
        .map(serde_json::from_value)
        .transpose()
        .map_err(WorkerError::Json)?,
    };
    if sceneworks_core::execution_receipt::validate_worker_receipt(&receipt, result).is_err() {
        return Ok(None);
    }
    Ok(serde_json::to_value(receipt).ok())
}

#[cfg(test)]
#[test]
fn unavailable_receipt_keeps_each_completed_output_association() {
    let result = serde_json::json!({
        "expectedCount":3,
        "assetWrites":[
            {"assetId":"base-a","index":0},
            {"assetId":"base-b","index":1},
            {"assetId":"variant-a","index":0}
        ]
    });
    let receipt = unavailable_completed_receipt(result.as_object().unwrap(), None)
        .unwrap()
        .unwrap();
    assert_eq!(receipt["execution"]["state"], "unavailable");
    assert_eq!(
        receipt["outputs"][0]["artifactIds"],
        serde_json::json!(["base-a", "variant-a"])
    );
    assert_eq!(
        receipt["outputs"][1]["artifactIds"],
        serde_json::json!(["base-b"])
    );
}

#[cfg(test)]
#[test]
fn completed_media_receipt_keeps_the_provider_report_with_its_asset() {
    let report =
        serde_json::to_value(gen_core::generator::ExecutionIdentity::provider_default()).unwrap();
    let result = serde_json::json!({
        "expectedCount":1,
        "assetWrites":[{"assetId":"svg","index":0,"workerExecutionReport":report}]
    });
    let receipt = unavailable_completed_receipt(result.as_object().unwrap(), None)
        .unwrap()
        .unwrap();
    assert_eq!(receipt["outputs"][0]["execution"], report);
    let answer = serde_json::json!({"answer":"yes","workerExecutionReport":report});
    let answer_receipt = unavailable_completed_receipt(answer.as_object().unwrap(), None)
        .unwrap()
        .unwrap();
    assert_eq!(answer_receipt["execution"], report);
}

#[cfg(test)]
#[test]
fn terminal_media_receipt_hashes_audio_video_vector_and_document_files() {
    let project = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let names = ["clip.mp4", "track.wav", "vector.svg", "document.json"];
    for name in names {
        std::fs::write(project.path().join(name), name.as_bytes()).unwrap();
    }
    std::fs::write(outside.path().join("elsewhere.mp4"), b"escape").unwrap();
    let writes = names
        .iter()
        .enumerate()
        .map(|(index, name)| {
            serde_json::json!({
                "assetId":format!("asset-{index}"), "index":index, "mediaPath":name
            })
        })
        .collect::<Vec<_>>();
    let result = serde_json::json!({"expectedCount":4,"assetWrites":writes});
    let receipt = unavailable_completed_receipt(result.as_object().unwrap(), Some(project.path()))
        .unwrap()
        .unwrap();
    for (index, name) in names.iter().enumerate() {
        assert_eq!(
            receipt["outputs"][index]["artifactSha256"][0],
            sceneworks_core::hashing::hex(&Sha256::digest(name.as_bytes()))
        );
    }
    let escaped = serde_json::json!({"expectedCount":1,"assetWrites":[{
        "assetId":"escape", "index":0, "mediaPath":outside.path().join("elsewhere.mp4")
    }]});
    assert!(
        unavailable_completed_receipt(escaped.as_object().unwrap(), Some(project.path())).is_err()
    );
}

#[cfg(test)]
#[test]
fn seedvr2_upscale_receipt_binds_window_order_and_final_mp4_bytes() {
    let project = tempfile::tempdir().unwrap();
    let bytes = b"final encoded and muxed clip";
    std::fs::write(project.path().join("upscaled.mp4"), bytes).unwrap();
    let report =
        serde_json::to_value(gen_core::generator::ExecutionIdentity::provider_default()).unwrap();
    let stages = [0, 1]
        .into_iter()
        .map(|index| {
            serde_json::json!({"stage":format!("seedvr2_window_{index}"),"execution":report.clone()})
        })
        .collect::<Vec<_>>();
    let result = serde_json::json!({
        "expectedCount":1,
        "generationSet":{"mode":"video_upscale"},
        "assetWrites":[{"assetId":"upscaled","index":0,"mediaPath":"upscaled.mp4"}],
        "workerExecutionStages":stages,
    });
    let receipt = unavailable_completed_receipt(result.as_object().unwrap(), Some(project.path()))
        .unwrap()
        .unwrap();
    assert_eq!(receipt["stages"], result["workerExecutionStages"]);
    assert_eq!(receipt["outputs"][0]["artifactIds"][0], "upscaled");
    assert_eq!(
        receipt["outputs"][0]["artifactSha256"][0],
        sceneworks_core::hashing::hex(&Sha256::digest(bytes))
    );
}

#[cfg(test)]
#[test]
fn detail_receipt_binds_tile_order_and_final_composite_png() {
    let project = tempfile::tempdir().unwrap();
    let bytes = b"encoded detail composite";
    std::fs::write(project.path().join("detail.png"), bytes).unwrap();
    let report =
        serde_json::to_value(gen_core::generator::ExecutionIdentity::provider_default()).unwrap();
    let stages = [0, 1]
        .into_iter()
        .map(|index| {
            serde_json::json!({"stage":format!("detail_tile_{index}"),"execution":report.clone()})
        })
        .collect::<Vec<_>>();
    let result = serde_json::json!({
        "expectedCount":1,
        "generationSet":{"mode":"image_detail"},
        "assetWrites":[{"assetId":"detail","index":0,"mediaPath":"detail.png",
            "rawAdapterSettings":{"detail":{"tiles":2}}}],
        "workerExecutionStages":stages,
    });
    let receipt = unavailable_completed_receipt(result.as_object().unwrap(), Some(project.path()))
        .unwrap()
        .unwrap();
    assert_eq!(receipt["stages"], result["workerExecutionStages"]);
    assert_eq!(
        receipt["outputs"][0]["artifactSha256"][0],
        sceneworks_core::hashing::hex(&Sha256::digest(bytes))
    );
}

#[cfg(test)]
#[test]
fn dataset_upscale_receipt_hashes_ordered_derivatives_without_gallery_writes() {
    let project = tempfile::tempdir().unwrap();
    std::fs::write(project.path().join("a.png"), b"first dataset png").unwrap();
    std::fs::write(project.path().join("b.png"), b"second dataset png").unwrap();
    let result = serde_json::json!({
        "expectedCount":2,
        "datasetWrites":[
            {"assetId":"dataset:d:a","index":0,"mediaPath":"a.png"},
            {"assetId":"dataset:d:b","index":1,"mediaPath":"b.png"}
        ],
        "workerExecutionReport":gen_core::generator::ExecutionIdentity::provider_default(),
    });
    let receipt = unavailable_completed_receipt(result.as_object().unwrap(), Some(project.path()))
        .unwrap()
        .unwrap();
    assert_eq!(
        receipt["outputs"][0]["artifactIds"],
        serde_json::json!(["dataset:d:a"])
    );
    assert_eq!(
        receipt["outputs"][1]["artifactIds"],
        serde_json::json!(["dataset:d:b"])
    );
    assert_eq!(
        receipt["outputs"][1]["artifactSha256"][0],
        sceneworks_core::hashing::hex(&Sha256::digest(b"second dataset png"))
    );
    let mut missing = result;
    missing["datasetWrites"][1]["mediaPath"] = serde_json::json!("missing.png");
    assert!(
        unavailable_completed_receipt(missing.as_object().unwrap(), Some(project.path())).is_err()
    );
}

pub(crate) fn progress_payload(
    status: JobStatus,
    stage: ProgressStage,
    progress: f64,
    message: &str,
    error: Option<String>,
    result: Option<JsonObject>,
    eta_seconds: Option<ContractNumber>,
) -> ProgressRequest {
    ProgressRequest {
        status,
        stage,
        progress: number_from_f64(progress),
        message: message.to_owned(),
        error,
        result,
        eta_seconds,
        // The Rust utility worker doesn't run GPU work, so it never reports
        // per-job peak GPU stats. The native GPU worker (MLX/candle) sets
        // these (sc-2086). Same for `backend` — utility jobs run on the CPU
        // worker which never advertises a GPU runtime.
        peak_gpu_memory_pct: None,
        peak_gpu_load_pct: None,
        backend: Some("cpu".to_owned()),
        // Stamped by update_job before posting (sc-4172).
        worker_id: None,
        memory_warning: None,
        extra: BTreeMap::new(),
    }
}

/// Shared GPU/analysis constructor; the utility constructor keeps its CPU defaults.
pub(crate) fn progress_payload_for_backend(
    status: JobStatus,
    stage: ProgressStage,
    progress: f64,
    message: &str,
    result: Option<JsonObject>,
    backend: &str,
) -> ProgressRequest {
    let mut payload = progress_payload(status, stage, progress, message, None, result, None);
    payload.backend = Some(backend.to_owned());
    payload
}

/// Report a below-minimum [`sceneworks_core::admission::MemoryWarning`] to the API so it persists
/// on the job record outside `payload` and broadcasts to UI job cards (`SW-7417`, `E5`).
pub(crate) async fn report_memory_warning(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    warning: &sceneworks_core::admission::MemoryWarning,
) {
    let backend = crate::portable_runtime_backend(settings);
    let mut payload = progress_payload_for_backend(
        JobStatus::Running,
        ProgressStage::Preparing,
        0.0,
        "Checking memory requirements",
        None,
        backend,
    );
    payload.memory_warning = Some(warning.clone());
    if let Err(error) = update_job(api, job_id, payload).await {
        tracing::warn!(
            event = "memory_warning_report_failed",
            job_id,
            phase = warning.phase.as_key(),
            error = %error,
            "failed to report below-minimum memory warning to API"
        );
    }
}

/// Non-blocking spawn helper for reporting a `Run`-phase [`sceneworks_core::admission::MemoryWarning`]
/// from inside a synchronous generator-cache closure (`SW-7419`, `E5`).
///
/// Captures and scopes the caller's [`crate::load_progress::Context`] so active attempt
/// credentials (`attemptId` / `attemptToken`) and load-progress state propagate into the spawned
/// progress request instead of being rejected with `attempt_credentials_required`.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn spawn_report_memory_warning(
    runtime: &tokio::runtime::Handle,
    api: ApiClient,
    settings: Settings,
    job_id: String,
    warning: sceneworks_core::admission::MemoryWarning,
) {
    let context = crate::load_progress::Context::capture();
    runtime.spawn(context.scope(async move {
        report_memory_warning(&api, &settings, &job_id, &warning).await;
    }));
}

pub(crate) fn number_from_f64(value: f64) -> ContractNumber {
    Number::from_f64(value).unwrap_or_else(|| Number::from(0))
}

#[cfg(test)]
mod shutdown_flag_tests {
    use super::*;

    #[test]
    fn backend_progress_constructor_preserves_shared_defaults() {
        let result = Some(JsonObject::from_iter([("count".to_owned(), json!(3))]));
        let mut expected = progress_payload(
            JobStatus::Running,
            ProgressStage::Running,
            0.25,
            "working",
            None,
            result.clone(),
            None,
        );
        expected.backend = Some("candle".to_owned());
        let actual = progress_payload_for_backend(
            JobStatus::Running,
            ProgressStage::Running,
            0.25,
            "working",
            result,
            "candle",
        );
        assert_eq!(
            serde_json::to_value(actual).expect("actual"),
            serde_json::to_value(expected).expect("expected")
        );
    }

    /// sc-9618: outside a scoped job the task-local is unset, so a consumer loop's checkpoint reads
    /// "no shutdown" and keeps running (never spuriously cancels a job in a unit test).
    #[tokio::test]
    async fn shutdown_requested_is_false_when_unscoped() {
        assert!(!shutdown_requested());
    }

    /// sc-9618: inside `with_shutdown_flag`, the checkpoint reads the scoped flag — `false` until it is
    /// tripped, `true` once the process-shutdown flag is cancelled — exactly what
    /// `run_job_with_shutdown` does on SIGTERM/Ctrl-C. This is the observable both `consume_gen_events`
    /// and every twin consult at each per-step cancel checkpoint.
    #[tokio::test]
    async fn shutdown_requested_tracks_the_scoped_flag() {
        let flag = gen_core::CancelFlag::new();
        let flag_for_scope = flag.clone();
        with_shutdown_flag(flag_for_scope, async {
            // Not yet tripped inside the scope.
            assert!(!shutdown_requested());
            // Tripping the (shared clone of the) flag is observed at the next checkpoint read.
            flag.cancel();
            assert!(shutdown_requested());
        })
        .await;
        // Back outside the scope, the task-local is gone again.
        assert!(!shutdown_requested());
    }

    /// sc-9618: the caption (`caption_jobs::run_training_caption_job`) and prompt-refine
    /// (`prompt_refine_jobs`) GPU consumer loops both short-circuit their `check_cancel` API poll with
    /// `if shutdown_requested() { cancel.cancel() }` at the heartbeat checkpoint. This asserts the exact
    /// semantics that arm relies on: outside a shutdown, the engine `cancel` flag is left untouched
    /// (normal operation is unaffected); once the process-shutdown flag trips, the checkpoint fires the
    /// engine cancel so the captioner/decode bails at its next per-item/per-token check.
    #[tokio::test]
    async fn shutdown_checkpoint_trips_the_engine_cancel_only_on_shutdown() {
        let shutdown = gen_core::CancelFlag::new();
        let shutdown_for_scope = shutdown.clone();
        with_shutdown_flag(shutdown_for_scope, async {
            // The engine-side cancel flag the producer (blocking captioner / decode) polls.
            let engine_cancel = gen_core::CancelFlag::new();
            // Before shutdown, the checkpoint's `if shutdown_requested()` is false — no spurious cancel.
            if shutdown_requested() {
                engine_cancel.cancel();
            }
            assert!(!engine_cancel.is_cancelled());
            // A process shutdown trips the task-local; the next checkpoint tick fires the engine cancel.
            shutdown.cancel();
            if shutdown_requested() {
                engine_cancel.cancel();
            }
            assert!(engine_cancel.is_cancelled());
        })
        .await;
    }

    #[tokio::test]
    async fn heartbeat_until_resolved_rejects_partial_ok_after_oom_cancel_before_heartbeat_tick() {
        use std::sync::atomic::{AtomicU8, Ordering};
        use std::sync::Arc;

        use sceneworks_core::memory_guard::{MemoryPressureLevel, MemoryProbe, MemorySample};

        struct FlipProbe {
            pressure: AtomicU8,
            footprint_bytes: u64,
        }
        impl MemoryProbe for FlipProbe {
            fn sample(&self) -> MemorySample {
                let pressure = match self.pressure.load(Ordering::SeqCst) {
                    2 => MemoryPressureLevel::Critical,
                    1 => MemoryPressureLevel::Warning,
                    _ => MemoryPressureLevel::Normal,
                };
                MemorySample {
                    pressure,
                    footprint_bytes: self.footprint_bytes,
                }
            }
        }

        let gib = 1_u64 << 30;
        let (base_url, posts) = crate::tests::spawn_no_user_cancel_capture_stub().await;
        let mut settings = crate::tests::test_settings(base_url, None);
        // Very long heartbeat interval so the blocking task observes the guard's direct CancelFlag
        // trip and returns `Ok(partial)` BEFORE the next heartbeat tick sets local `canceled`.
        settings.heartbeat_seconds = 15;
        let api = ApiClient::new(&settings);

        let probe = Arc::new(FlipProbe {
            pressure: AtomicU8::new(0),
            footprint_bytes: 72 * gib,
        });
        let session = crate::memory_guard::MlxMemoryGuardSession::start(
            "job-hb-oom",
            "mlx-worker-1",
            crate::memory_guard::JobMemoryContext {
                minimum_bytes: Some(60 * gib),
                budget_bytes: Some(48 * gib),
            },
            Arc::clone(&probe) as Arc<dyn MemoryProbe>,
            Duration::from_millis(5),
            None,
        );
        let handle = session.handle();

        let probe_for_flip = Arc::clone(&probe);
        let settings_first = settings.clone();
        let outcome = crate::memory_guard::with_active_memory_guard(Some(handle), async move {
            let cancel = gen_core::CancelFlag::new();
            let task_cancel = cancel.clone();
            let task = tokio::task::spawn_blocking(move || -> WorkerResult<&'static str> {
                // Trigger critical pressure after a short beat so the memory guard trips `cancel`
                // directly, then return `Ok("partial")` immediately before any heartbeat tick.
                std::thread::sleep(Duration::from_millis(10));
                probe_for_flip.pressure.store(2, Ordering::SeqCst);
                for _ in 0..100 {
                    if task_cancel.is_cancelled() {
                        return Ok("partial");
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
                Ok("completed_without_cancel")
            });
            run_blocking_with_heartbeat(
                &api,
                &settings_first,
                "job-hb-oom",
                Some(cancel),
                "Canceled.",
                "oom partial test",
                no_cancel_ack(),
                task,
            )
            .await
        })
        .await;

        let err = outcome.expect_err("Ok(partial) after OOM cancel must fail, not succeed");
        assert!(
            matches!(err, WorkerError::OutOfMemory(ref oom) if oom.peak_footprint_bytes == 72 * gib),
            "expected intercepted WorkerError::OutOfMemory, got: {err:?}"
        );
        assert!(
            posts.lock().expect("posts lock").iter().all(|body| body
                .get("status")
                .and_then(serde_json::Value::as_str)
                != Some("canceled")),
            "OOM cancel interception must not post JobStatus::Canceled"
        );
        let (oom, intercepted) = session.finish();
        assert!(oom.is_some());
        assert!(intercepted);

        // Companion check: `run_blocking_with_heartbeat_keeping_ok` still preserves `Ok` when
        // `keep_ok_after_cancel` is true.
        let session_keep = crate::memory_guard::MlxMemoryGuardSession::start(
            "job-hb-keep",
            "mlx-worker-1",
            crate::memory_guard::JobMemoryContext::default(),
            Arc::new(FlipProbe {
                pressure: AtomicU8::new(2),
                footprint_bytes: 72 * gib,
            }),
            Duration::from_millis(5),
            None,
        );
        let handle_keep = session_keep.handle();
        for _ in 0..40 {
            if handle_keep.is_oom_triggered() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let api_keep = ApiClient::new(&settings);
        let keep_res =
            crate::memory_guard::with_active_memory_guard(Some(handle_keep), async move {
                let cancel = gen_core::CancelFlag::new();
                let task = tokio::task::spawn_blocking(move || Ok::<_, WorkerError>("finished"));
                run_blocking_with_heartbeat_keeping_ok(
                    &api_keep,
                    &settings,
                    "job-hb-keep",
                    Some(cancel),
                    "Canceled.",
                    "oom keep-ok test",
                    no_cancel_ack(),
                    task,
                )
                .await
            })
            .await;
        assert_eq!(keep_res.expect("keep_ok preserves Ok"), "finished");
        let _ = session_keep.finish();
    }

    #[tokio::test]
    async fn spawn_report_memory_warning_propagates_active_attempt_credentials() {
        use axum::{
            extract::{Path, State},
            http::StatusCode,
            response::IntoResponse,
            routing::post,
            Json, Router,
        };
        use sceneworks_core::admission::{
            BudgetDomain, EvidenceBasis, MemoryWarning, MemoryWarningPhase,
        };
        use sceneworks_core::attempt_staging::{
            ATTEMPT_ID_KEY, ATTEMPT_TOKEN_KEY, FINALIZATION_KEY_KEY,
        };
        use sceneworks_core::contracts::{ProgressRequest, WorkerCapability};
        use sceneworks_core::jobs_store::{
            AttemptProgressBinding, CreateJob, JobsStore, ProgressUpdate, RegisterWorker,
        };
        use std::sync::{Arc, Mutex};
        use tokio::sync::Notify;

        #[derive(Clone)]
        struct WarningApiState {
            store: Arc<JobsStore>,
            posts: Arc<Mutex<Vec<(StatusCode, serde_json::Value)>>>,
            changed: Arc<Notify>,
        }

        async fn claimed_progress(
            State(state): State<WarningApiState>,
            Path(job_id): Path<String>,
            Json(body): Json<serde_json::Value>,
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
            let response = match state
                .store
                .update_job_progress_for_attempt_with_memory_warning(
                    &job_id,
                    update,
                    Some(&binding),
                    None,
                    None,
                    parsed.memory_warning.as_ref(),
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
                worker_id: "worker-warning-test".into(),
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
                payload: serde_json::json!({ "modelId": "z_image" })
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
            .claim_next_job("worker-warning-test")
            .unwrap()
            .expect("worker claims queued job");
        assert_eq!(claimed.id, created.id);
        let attempt_claim = store
            .active_attempt_claim(&claimed.id, "worker-warning-test")
            .unwrap()
            .expect("claimed job must hold attemptId and attemptToken");

        let state = WarningApiState {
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
        settings.worker_id = "worker-warning-test".to_owned();
        let api = ApiClient::new(&settings);
        let job_id = claimed.id.clone();
        let warning = MemoryWarning::below_minimum(
            Some("z_image".to_owned()),
            Some("q4".to_owned()),
            Some("mlx".to_owned()),
            BudgetDomain::UnifiedMemory,
            12 * (1_u64 << 30),
            EvidenceBasis::Measured,
            8 * (1_u64 << 30),
            MemoryWarningPhase::Run,
        );

        let attempt_ctx = crate::generation_lane::staging::AttemptContext::from_claim(
            Some(attempt_claim.attempt_id.clone()),
            Some(attempt_claim.attempt_token.clone()),
        );
        let runtime = tokio::runtime::Handle::current();
        with_active_attempt(Some(attempt_ctx), async {
            let api_for_blocking = api.clone();
            let settings_for_blocking = settings.clone();
            let job_id_for_blocking = job_id.clone();
            let warning_for_blocking = warning.clone();
            // Simulate a synchronous generator-cache closure running on a blocking thread with
            // `load_progress::spawn_blocking` (which propagates `load_progress::Context`).
            crate::load_progress::spawn_blocking(move || {
                spawn_report_memory_warning(
                    &runtime,
                    api_for_blocking,
                    settings_for_blocking,
                    job_id_for_blocking,
                    warning_for_blocking,
                );
            })
            .await
            .expect("blocking closure completed");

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
            .expect("warning progress post observed");
        })
        .await;

        {
            let posts = state.posts.lock().unwrap();
            assert_eq!(posts.len(), 1);
            assert_eq!(
                posts[0].0,
                StatusCode::OK,
                "token-bound claimed job must accept Run-phase warning update: {:?}",
                posts[0].1
            );
            assert_eq!(
                posts[0].1.get(ATTEMPT_ID_KEY).and_then(Value::as_str),
                Some(attempt_claim.attempt_id.as_str())
            );
            assert_eq!(
                posts[0].1.get(ATTEMPT_TOKEN_KEY).and_then(Value::as_str),
                Some(attempt_claim.attempt_token.as_str())
            );
            assert_eq!(
                posts[0]
                    .1
                    .pointer("/memoryWarning/phase")
                    .and_then(Value::as_str),
                Some("run")
            );
        }

        let persisted = store.get_job(&job_id).expect("persisted job");
        let saved_warning = persisted
            .memory_warning
            .expect("Run-phase memory_warning must be persisted on claimed job");
        assert_eq!(saved_warning.phase, MemoryWarningPhase::Run);
        assert_eq!(saved_warning.minimum_bytes, 12 * (1_u64 << 30));
        assert_eq!(saved_warning.budget_bytes, 8 * (1_u64 << 30));

        server.abort();
    }
}
