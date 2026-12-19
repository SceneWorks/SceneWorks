//! Shared task/stream supervision. Lane handlers retain their event and progress semantics.
use super::*;
use std::future::Future;
use std::pin::Pin;

pub(crate) enum StreamSignal<E> {
    Event(E),
    ProgressTick,
    CancelRequested,
    Finished,
}

/// Control plane used by [`StreamSupervisor`] to pump heartbeats and check cancellation.
///
/// Production callers use [`ApiStreamControl`]; deterministic unit tests can inject a synthetic
/// implementation without spinning up an HTTP stub server.
pub(crate) trait StreamControl: Send {
    fn heartbeat(&mut self) -> Pin<Box<dyn Future<Output = WorkerResult<()>> + Send + '_>>;
    fn cancel_requested(&mut self) -> Pin<Box<dyn Future<Output = bool> + Send + '_>>;
}

/// Production [`StreamControl`] backed by the worker's [`ApiClient`], shutdown flags, and cancel
/// peek endpoint.
pub(crate) struct ApiStreamControl<'a> {
    api: &'a ApiClient,
    settings: &'a Settings,
    job_id: &'a str,
}

impl<'a> ApiStreamControl<'a> {
    pub(crate) const fn new(api: &'a ApiClient, settings: &'a Settings, job_id: &'a str) -> Self {
        Self {
            api,
            settings,
            job_id,
        }
    }
}

impl StreamControl for ApiStreamControl<'_> {
    fn heartbeat(&mut self) -> Pin<Box<dyn Future<Output = WorkerResult<()>> + Send + '_>> {
        Box::pin(async move {
            heartbeat(
                self.api,
                self.settings,
                WorkerStatus::Busy,
                Some(self.job_id),
            )
            .await
        })
    }

    fn cancel_requested(&mut self) -> Pin<Box<dyn Future<Output = bool> + Send + '_>> {
        Box::pin(async move {
            crate::progress::shutdown_requested()
                || crate::shutdown_requested()
                || crate::memory_guard::oom_cancel_requested()
                || cancel_requested_peek(self.api, self.job_id).await
        })
    }
}

/// Own the producer until it has actually stopped. Cancellation only trips the flag; the caller
/// writes its lane-specific terminal acknowledgment after `finish` joins. Errors also cancel and
/// join, so neither a processing lease nor a worker slot is released around a detached producer.
pub(crate) struct StreamSupervisor<C: CancelHandle, F: Future> {
    cancel: C,
    task: Pin<Box<F>>,
    result: Option<F::Output>,
    heartbeat: tokio::time::Interval,
    progress: Option<tokio::time::Interval>,
    error_join_grace: Duration,
    error_join_abandon: Duration,
    stream_closed: bool,
    canceled: bool,
    finished: bool,
}

impl<C: CancelHandle, F: Future> StreamSupervisor<C, F> {
    pub(crate) fn new(cancel: C, task: F, heartbeat: Duration, progress: Option<Duration>) -> Self {
        if let Some(flag) = cancel.as_cancel_flag() {
            crate::memory_guard::register_active_cancel_flag(flag);
        }
        let interval = |period| {
            let mut interval = tokio::time::interval(period);
            interval.set_missed_tick_behavior(MissedTickBehavior::Delay);
            interval
        };
        Self {
            cancel,
            task: Box::pin(task),
            result: None,
            heartbeat: interval(heartbeat),
            progress: progress.map(interval),
            error_join_grace: crate::progress::CANCEL_JOIN_GRACE,
            error_join_abandon: crate::progress::CANCEL_JOIN_ABANDON,
            stream_closed: false,
            canceled: false,
            finished: false,
        }
    }

    #[allow(dead_code)] // Used by consume_stream_events stall-grace policy and tests.
    pub(crate) fn with_error_join_deadlines(mut self, grace: Duration, abandon: Duration) -> Self {
        self.error_join_grace = grace;
        self.error_join_abandon = abandon;
        self
    }

    pub(crate) fn request_cancel(&mut self) {
        self.cancel.cancel();
        self.canceled = true;
    }

    pub(crate) async fn next<E>(
        &mut self,
        api: &ApiClient,
        settings: &Settings,
        job_id: &str,
        rx: Option<&mut tokio::sync::mpsc::Receiver<E>>,
    ) -> WorkerResult<StreamSignal<E>> {
        let mut control = ApiStreamControl::new(api, settings, job_id);
        self.next_with_control(rx, &mut control).await
    }

    /// Advance stream supervision using an injectable [`StreamControl`] for heartbeats and
    /// cancellation checks.
    pub(crate) async fn next_with_control<E, Ctrl: StreamControl + ?Sized>(
        &mut self,
        mut rx: Option<&mut tokio::sync::mpsc::Receiver<E>>,
        control: &mut Ctrl,
    ) -> WorkerResult<StreamSignal<E>> {
        loop {
            if self.result.is_some() && (rx.is_none() || self.stream_closed) {
                return Ok(StreamSignal::Finished);
            }
            tokio::select! {
                result = &mut self.task, if self.result.is_none() => {
                    self.result = Some(result);
                }
                event = async { rx.as_mut().expect("enabled receiver").recv().await },
                    if rx.is_some() && !self.stream_closed => {
                    match event {
                        Some(event) => return Ok(StreamSignal::Event(event)),
                        None => self.stream_closed = true,
                    }
                }
                _ = async { self.progress.as_mut().expect("enabled progress timer").tick().await },
                    if self.progress.is_some() => return Ok(StreamSignal::ProgressTick),
                _ = self.heartbeat.tick() => {
                    control.heartbeat().await?;
                    if !self.canceled && self.result.is_none() && control.cancel_requested().await {
                        // The task may have finished while the heartbeat/cancel HTTP requests
                        // were in flight. Prefer that completed result over a late cancel.
                        if let std::task::Poll::Ready(result) = futures_util::poll!(&mut self.task) {
                            self.result = Some(result);
                            continue;
                        }
                        self.request_cancel();
                        return Ok(StreamSignal::CancelRequested);
                    }
                }
            }
        }
    }

    /// Supervise a task with no event stream or lane-specific progress hook.
    pub(crate) async fn wait(
        mut self,
        api: &ApiClient,
        settings: &Settings,
        job_id: &str,
    ) -> WorkerResult<(bool, F::Output)> {
        let handling = async {
            loop {
                if matches!(
                    self.next::<()>(api, settings, job_id, None).await?,
                    StreamSignal::Finished
                ) {
                    break;
                }
            }
            Ok(())
        }
        .await;
        self.finish(handling).await
    }

    /// Stop accepting stream events before joining after handler failure. Closing the receiver
    /// wakes a native producer blocked in `blocking_send`, so cancellation cannot deadlock teardown.
    #[cfg(any(test, native_lane))]
    pub(crate) async fn finish_stream<E>(
        self,
        handling: WorkerResult<()>,
        rx: &mut tokio::sync::mpsc::Receiver<E>,
    ) -> WorkerResult<(bool, F::Output)> {
        rx.close();
        self.finish(handling).await
    }

    /// Always await the producer, including after a failed event/progress/heartbeat handler. Unlike
    /// dropping or aborting a spawn_blocking handle this establishes that native work has stopped.
    pub(crate) async fn finish(
        mut self,
        handling: WorkerResult<()>,
    ) -> WorkerResult<(bool, F::Output)> {
        if handling.is_err() {
            self.request_cancel();
        }
        let result = match self.result.take() {
            Some(result) => result,
            None => self.task.as_mut().await,
        };
        self.finished = true;
        handling?;
        Ok((self.canceled, result))
    }
}

/// Outcome of joining a supervised producer handle after its stream or control loop finishes.
pub(crate) struct StreamFinishOutcome<R> {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) canceled: bool,
    pub(crate) joined: Option<Result<R, tokio::task::JoinError>>,
    pub(crate) handling: WorkerResult<()>,
    /// True when error teardown exceeded `error_join_grace` and had to `abort()` the producer
    /// handle — even when aborting an async wrapper around blocking cache-thread/GPU work
    /// immediately returns `Some(Err(JoinError::Cancelled))` while the underlying work remains
    /// wedged.
    pub(crate) grace_exceeded: bool,
}

impl<C: CancelHandle, R> StreamSupervisor<C, tokio::task::JoinHandle<R>> {
    /// Join the producer with bounded teardown on handler error (`error_join_grace` plus a
    /// best-effort `abort()` and `error_join_abandon`), matching
    /// `CancelJoinGuard::cancel_and_join_result` so a wedged task cannot hang the worker
    /// indefinitely while still capturing fatal producer outcomes (such as
    /// `WorkerError::ProcessPoisoned`) that land within the grace window.
    pub(crate) async fn finish_with_output(
        mut self,
        handling: WorkerResult<()>,
    ) -> StreamFinishOutcome<R> {
        if handling.is_err() {
            self.request_cancel();
            let (joined, grace_exceeded) = match self.result.take() {
                Some(result) => (Some(result), false),
                None => match tokio::time::timeout(self.error_join_grace, self.task.as_mut()).await
                {
                    Ok(result) => (Some(result), false),
                    Err(_) => {
                        self.task.abort();
                        let abandoned =
                            tokio::time::timeout(self.error_join_abandon, self.task.as_mut())
                                .await
                                .ok();
                        (abandoned, true)
                    }
                },
            };
            self.finished = true;
            return StreamFinishOutcome {
                canceled: self.canceled,
                joined,
                handling,
                grace_exceeded,
            };
        }
        let joined = match self.result.take() {
            Some(result) => Some(result),
            None => Some(self.task.as_mut().await),
        };
        self.finished = true;
        StreamFinishOutcome {
            canceled: self.canceled,
            joined,
            handling,
            grace_exceeded: false,
        }
    }

    /// Stop accepting stream events and join the producer, returning the cancel flag, optional
    /// producer output, `grace_exceeded` flag, and `handling` result together so callers can
    /// inspect fatal producer outcomes (such as `WorkerError::ProcessPoisoned`) and detect
    /// grace-exceeded aborts even when the aborted handle is an async wrapper.
    pub(crate) async fn finish_stream_with_output<E>(
        self,
        handling: WorkerResult<()>,
        rx: &mut tokio::sync::mpsc::Receiver<E>,
    ) -> StreamFinishOutcome<R> {
        rx.close();
        self.finish_with_output(handling).await
    }
}

impl<C: CancelHandle, F: Future> Drop for StreamSupervisor<C, F> {
    fn drop(&mut self) {
        if !self.finished {
            self.cancel.cancel();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn finish_stream_with_output_bounds_wedged_async_producer_on_handler_error() {
        let cancel = gen_core::CancelFlag::new();
        let producer = tokio::spawn(std::future::pending::<WorkerResult<()>>());
        let (_tx, mut rx) = tokio::sync::mpsc::channel::<()>(1);
        let supervisor =
            StreamSupervisor::new(cancel.clone(), producer, Duration::from_secs(60), None)
                .with_error_join_deadlines(Duration::from_millis(25), Duration::from_millis(25));

        let started = std::time::Instant::now();
        let StreamFinishOutcome {
            canceled,
            joined,
            handling,
            grace_exceeded,
        } = tokio::time::timeout(
            Duration::from_secs(2),
            supervisor.finish_stream_with_output(
                Err(WorkerError::Engine("progress post failed".into())),
                &mut rx,
            ),
        )
        .await
        .expect("finish_stream_with_output must return promptly rather than hanging");

        assert!(canceled);
        assert!(cancel.is_cancelled());
        assert!(handling.is_err());
        assert!(
            grace_exceeded,
            "exceeding error_join_grace must set grace_exceeded even when aborting an async wrapper yields JoinError::Cancelled"
        );
        assert!(
            matches!(joined, Some(Err(ref join_err)) if join_err.is_cancelled()),
            "expected aborted JoinHandle cancellation, got {joined:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "expected bounded teardown, elapsed={:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn finish_stream_with_output_abandons_wedged_blocking_producer_on_handler_error() {
        let cancel = gen_core::CancelFlag::new();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let producer = tokio::task::spawn_blocking(move || -> WorkerResult<()> {
            let _ = ready_tx.send(());
            let _ = release_rx.recv_timeout(Duration::from_secs(30));
            let _ = done_tx.send(());
            Ok(())
        });
        // Aborting a queued spawn_blocking task is legitimately different from abandoning a
        // running one. Wait for the real closure before starting the lifecycle grace clocks.
        tokio::time::timeout(Duration::from_secs(30), ready_rx)
            .await
            .expect("blocking producer must start")
            .expect("producer signals readiness");
        let (_tx, mut rx) = tokio::sync::mpsc::channel::<()>(1);
        let supervisor =
            StreamSupervisor::new(cancel.clone(), producer, Duration::from_secs(60), None)
                .with_error_join_deadlines(Duration::from_millis(25), Duration::from_millis(25));

        tokio::time::pause();
        let started = tokio::time::Instant::now();
        let outcome = {
            let finish = supervisor.finish_stream_with_output(
                Err(WorkerError::Engine("heartbeat failed".into())),
                &mut rx,
            );
            tokio::pin!(finish);
            // A running blocking task prevents Tokio's paused-clock auto-advance. Drive each
            // grace timer explicitly while the underlying closure remains blocked on release.
            assert!(futures_util::poll!(&mut finish).is_pending());
            tokio::time::advance(Duration::from_millis(30)).await;
            assert!(futures_util::poll!(&mut finish).is_pending());
            tokio::time::advance(Duration::from_millis(30)).await;
            futures_util::poll!(&mut finish)
        };
        let elapsed = started.elapsed();
        tokio::time::resume();
        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(30), done_rx)
            .await
            .expect("released producer must drain")
            .expect("producer signals completion");
        let StreamFinishOutcome {
            canceled,
            joined,
            handling,
            grace_exceeded,
        } = match outcome {
            std::task::Poll::Ready(outcome) => outcome,
            std::task::Poll::Pending => {
                panic!("both grace deadlines elapsed without abandoning the producer")
            }
        };
        assert!(canceled);
        assert!(cancel.is_cancelled());
        assert!(handling.is_err());
        assert!(grace_exceeded);
        assert!(
            joined.is_none(),
            "wedged blocking producer should be abandoned after grace + abandon, got {joined:?}"
        );
        assert!(
            elapsed >= Duration::from_millis(50) && elapsed < Duration::from_secs(1),
            "bounded logical teardown elapsed={elapsed:?}"
        );
    }

    #[tokio::test]
    async fn finish_stream_with_output_preserves_fatal_producer_error_within_grace() {
        let cancel = gen_core::CancelFlag::new();
        let task_cancel = cancel.clone();
        let producer = tokio::spawn(async move {
            while !task_cancel.is_cancelled() {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            Err::<(), WorkerError>(WorkerError::ProcessPoisoned("owner device lost".into()))
        });
        let (_tx, mut rx) = tokio::sync::mpsc::channel::<()>(1);
        let supervisor =
            StreamSupervisor::new(cancel.clone(), producer, Duration::from_secs(60), None)
                .with_error_join_deadlines(Duration::from_millis(250), Duration::from_millis(50));

        let StreamFinishOutcome {
            canceled,
            joined,
            handling,
            grace_exceeded,
        } = supervisor
            .finish_stream_with_output(
                Err(WorkerError::Engine("progress post failed".into())),
                &mut rx,
            )
            .await;

        assert!(canceled);
        assert!(!grace_exceeded);
        assert!(handling.is_err());
        assert!(
            matches!(
                joined,
                Some(Ok(Err(WorkerError::ProcessPoisoned(ref detail)))) if detail == "owner device lost"
            ),
            "expected ProcessPoisoned from producer finishing within grace, got {joined:?}"
        );
    }
}
