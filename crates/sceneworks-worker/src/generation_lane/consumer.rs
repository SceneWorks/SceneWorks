//! Shared `StreamSupervisor`-backed event consumer (`SW-7057` / `LANE-4`).
//!
//! Serves image, video, and audio generation streams through one supervision loop parameterized
//! by [`OutputSink`], [`StreamControl`], and [`WatchdogPolicy`]. Built directly on
//! [`crate::stream_supervision::StreamSupervisor`], guaranteeing producer cancellation and join
//! on every exit path (normal completion, user cancel, shutdown, stall timeout, consumer I/O
//! error, and fatal `ProcessPoisoned` recovery).

// Frozen cross-platform SW-7057/SW-7058/SW-7059 consumer seam; non-native Linux lib builds
// compile this module without `native_lane` callers.
#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use gen_core::{CancelFlag, LoadPhase, PreviewFrame, PromptEnhancementReport};
use sceneworks_core::checkpoint_weight_facts::CheckpointWeightFactsV1;
use sceneworks_core::contracts::{JobStatus, JsonObject, ProgressStage};
use sceneworks_core::request_validation::prompt_enhancement::FACT_KEY as PROMPT_ENHANCEMENT_FACT_KEY;
use serde_json::Value;

use crate::mlx_worker_recovery::MlxWorkerRecovery;
use crate::stream_supervision::{StreamControl, StreamSignal, StreamSupervisor};
use crate::{task_join_error, WorkerError, WorkerResult};

use super::{
    GenerationExecutionReport, LivePreviewFrame, OutputSink, ProgressUpdate, StagedOutputInput,
    TypedGenerationOutput, WatchdogPolicy,
};

#[cfg(any(test, native_lane))]
use crate::face_likeness::FACE_LIKENESS_FACT_KEY;
#[cfg(not(any(test, native_lane)))]
const FACE_LIKENESS_FACT_KEY: &str = "faceLikeness";

pub(crate) type PromptEnhancementReports = HashMap<usize, (String, PromptEnhancementReport)>;

/// Events produced by a generation stream and consumed by [`consume_stream_events`] (`LANE-4`).
#[allow(dead_code)] // Modality-general variants (StageProgress/Warning/TypedOutput) serve video/audio/tests.
pub(crate) enum StreamEvent {
    /// Completed native work that resets the stall watchdog without changing UI progress.
    Activity,
    /// A durable boundary after which verified cache I/O may remain quiet for this interval.
    CheckpointActivity {
        cache_read_budget: std::time::Duration,
    },
    AssetWritten {
        index: usize,
        fact: JsonObject,
    },
    Step {
        index: usize,
        current: u32,
        total: u32,
    },
    Decoding {
        index: usize,
    },
    PostProcessing {
        index: usize,
    },
    Upsampling {
        index: usize,
        tokens: u32,
        max_tokens: u32,
    },
    Loading {
        index: usize,
        phase: LoadPhase,
    },
    Preview {
        index: usize,
        frame: PreviewFrame,
    },
    PromptEnhancement {
        index: usize,
        expected_prompt: String,
        report: PromptEnhancementReport,
    },
    CheckpointWeightFacts {
        facts: CheckpointWeightFactsV1,
    },
    ImageFacts {
        index: usize,
        facts: JsonObject,
    },
    Image {
        index: usize,
        seed: Option<i64>,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
        face_likeness: Option<JsonObject>,
    },
    StageProgress {
        index: usize,
        status: JobStatus,
        stage: ProgressStage,
        progress: f64,
        message: String,
    },
    Warning {
        message: String,
    },
    TypedOutput {
        index: usize,
        fact: JsonObject,
        output: TypedGenerationOutput,
    },
    /// Chunked/incremental or single-terminal batch output delivered through the shared `PIPE-16`
    /// [`gen_core::OutputChunk`] contract. Enforces strict monotone `sequence` from `0`, terminal
    /// `is_final = true` sealing, residency policy validation, and zero-copy handoff into
    /// [`OutputSink::stage_output`].
    OutputChunk {
        index: usize,
        chunk: gen_core::OutputChunk<StagedOutputInput>,
    },
}

/// Lane-specific progress formatting applied by [`consume_stream_events`] so image, video, and
/// interleaved document lanes share one `StreamSupervisor` loop while preserving exact legacy
/// progress percentages, stage labels, and messages (`LANE-4`, `B2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum ProgressStyle {
    #[default]
    Image,
    Video,
    Interleave,
}

/// Optional stall watchdog telemetry & abandon policy attached to a video/native stream.
#[derive(Clone, Debug)]
pub(crate) struct StallWatchdogMeta {
    pub(crate) job_id: String,
    pub(crate) engine_id: String,
    /// When `Some(code)`, an abandoned producer that ignores cancel past `stall_grace` exits the
    /// worker process with `code` so the supervisor can reclaim the wedged GPU device (matches
    /// legacy `video_jobs/wan.rs` exit code 70). Leave `None` in tests.
    pub(crate) exit_on_abandon: Option<i32>,
}

/// Configuration for one [`consume_stream_events`] invocation.
#[derive(Clone, Debug)]
pub(crate) struct StreamConsumerConfig {
    pub(crate) total: usize,
    pub(crate) one_pass: bool,
    pub(crate) prompt_enhancement_expected: bool,
    pub(crate) raw_settings: JsonObject,
    pub(crate) auto_tier_streaming_disclosure: Option<String>,
    pub(crate) watchdog: WatchdogPolicy,
    pub(crate) cancel_message: String,
    pub(crate) progress_style: ProgressStyle,
    pub(crate) stall_meta: Option<StallWatchdogMeta>,
    /// When `true` (e.g. YuE2 where the engine atomically publishes a run directory before returning
    /// `Ok`), a late cancel observed after the producer has already completed `Ok(())` keeps the
    /// completed outcome instead of discarding finished published work (matches legacy
    /// `run_blocking_with_heartbeat_keeping_ok`).
    pub(crate) keep_ok_on_late_cancel: bool,
}

impl StreamConsumerConfig {
    pub(crate) fn for_lane(
        total: usize,
        watchdog: WatchdogPolicy,
        cancel_message: impl Into<String>,
    ) -> Self {
        Self {
            total,
            one_pass: false,
            prompt_enhancement_expected: false,
            raw_settings: JsonObject::new(),
            auto_tier_streaming_disclosure: None,
            watchdog,
            cancel_message: cancel_message.into(),
            progress_style: ProgressStyle::Image,
            stall_meta: None,
            keep_ok_on_late_cancel: false,
        }
    }

    pub(crate) fn with_keep_ok_on_late_cancel(mut self, keep_ok: bool) -> Self {
        self.keep_ok_on_late_cancel = keep_ok;
        self
    }

    pub(crate) fn for_video(
        watchdog: WatchdogPolicy,
        cancel_message: impl Into<String>,
        stall_meta: Option<StallWatchdogMeta>,
    ) -> Self {
        Self {
            total: 1,
            one_pass: false,
            prompt_enhancement_expected: false,
            raw_settings: JsonObject::new(),
            auto_tier_streaming_disclosure: None,
            watchdog,
            cancel_message: cancel_message.into(),
            progress_style: ProgressStyle::Video,
            stall_meta,
            keep_ok_on_late_cancel: false,
        }
    }

    pub(crate) fn for_interleave(
        watchdog: WatchdogPolicy,
        cancel_message: impl Into<String>,
    ) -> Self {
        Self {
            total: 1,
            one_pass: false,
            prompt_enhancement_expected: false,
            raw_settings: JsonObject::new(),
            auto_tier_streaming_disclosure: None,
            watchdog,
            cancel_message: cancel_message.into(),
            progress_style: ProgressStyle::Interleave,
            stall_meta: None,
            keep_ok_on_late_cancel: false,
        }
    }

    #[cfg(any(test, native_lane))]
    pub(crate) fn for_image(
        total: usize,
        one_pass: bool,
        raw_settings: JsonObject,
        auto_tier_streaming_disclosure: Option<String>,
        watchdog: WatchdogPolicy,
    ) -> Self {
        let prompt_enhancement_expected = raw_settings
            .get("enhancePrompt")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Self {
            total,
            one_pass,
            prompt_enhancement_expected,
            raw_settings,
            auto_tier_streaming_disclosure,
            watchdog,
            cancel_message: "Image generation canceled by user.".to_owned(),
            progress_style: ProgressStyle::Image,
            stall_meta: None,
            keep_ok_on_late_cancel: false,
        }
    }
}

/// Result of driving one generation stream to completion or cancellation.
#[derive(Clone, Debug)]
pub(crate) enum StreamConsumeOutcome {
    Completed(GenerationExecutionReport),
    Canceled {
        message: String,
        partial_asset_writes: Vec<Value>,
    },
}

/// Map a `(item_index, current_step, total_steps, slice_count)` tuple into the `[0.10, 0.95]`
/// progress band used by generation jobs.
pub(crate) fn step_fraction(index: usize, current: u32, total: u32, count: u32) -> f64 {
    let per = 0.85 / count.max(1) as f64;
    let within = if total > 0 {
        (current as f64 / total as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (0.1 + per * (index as f64 + within)).min(0.95)
}

/// Coalesce prompt-upsampling token updates to avoid flooding progress POSTs.
pub(crate) fn publish_upsampling_progress(tokens: u32, max_tokens: u32) -> bool {
    tokens == 0 || tokens.is_multiple_of(32) || (max_tokens > 0 && tokens >= max_tokens)
}

/// Choose the authoritative failure after joining a canceled/errored producer: a fatal
/// `ProcessPoisoned` result or a newly latched process fault takes precedence over a secondary
/// progress/heartbeat I/O failure.
pub(crate) fn consumer_failure_after_join(
    error: WorkerError,
    joined: Option<Result<WorkerResult<()>, tokio::task::JoinError>>,
    process_fault_at_start: Option<&str>,
    recovery: &MlxWorkerRecovery,
) -> WorkerError {
    if let Some(Ok(Err(fatal @ WorkerError::ProcessPoisoned(_)))) = joined {
        return fatal;
    }
    if process_fault_at_start.is_none() {
        if let Some(detail) = recovery.process_fault_detail() {
            return WorkerError::ProcessPoisoned(detail);
        }
    }
    error
}

pub(crate) fn record_prompt_enhancement_report(
    reports: &mut PromptEnhancementReports,
    enhancement_expected: bool,
    image_count: usize,
    index: usize,
    expected_prompt: String,
    report: PromptEnhancementReport,
) -> WorkerResult<()> {
    if !enhancement_expected {
        return Err(WorkerError::Engine(
            "provider emitted a prompt-enhancement report for a disabled request".to_owned(),
        ));
    }
    if index >= image_count {
        return Err(WorkerError::Engine(
            "provider emitted a prompt-enhancement report for an unknown image".to_owned(),
        ));
    }
    match reports.entry(index) {
        std::collections::hash_map::Entry::Vacant(entry) => {
            entry.insert((expected_prompt, report));
        }
        std::collections::hash_map::Entry::Occupied(_) => {
            return Err(WorkerError::Engine(format!(
                "provider emitted duplicate prompt-enhancement reports for image {index}"
            )));
        }
    }
    Ok(())
}

/// Encode one latent-resolution preview frame (~128×128 RGB8) as a `data:image/jpeg` URL,
/// ~10 KB at quality 70. Decorative by contract: any failure drops the frame, never the job.
pub(crate) fn encode_preview_data_url(frame: &PreviewFrame) -> Option<String> {
    use base64::Engine as _;
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut std::io::Cursor::new(&mut jpeg), 70)
        .encode(
            &frame.image.pixels,
            frame.image.width,
            frame.image.height,
            image::ExtendedColorType::Rgb8,
        )
        .inspect_err(|error| {
            tracing::debug!(%error, "preview frame JPEG encode failed; dropping frame");
        })
        .ok()?;
    Some(format!(
        "data:image/jpeg;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&jpeg)
    ))
}

/// A finished image is still private until terminal commit. Produce a small display-only
/// thumbnail from borrowed pixels, without cloning the full image or exposing its staging path.
pub(crate) fn encode_output_preview_data_url(
    width: u32,
    height: u32,
    pixels: &[u8],
) -> Option<String> {
    let pixel_count = usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)?;
    if pixel_count == 0 {
        return None;
    }
    let longest = width.max(height);
    let edge = longest.min(256);
    let preview_width = (u64::from(width) * u64::from(edge) / u64::from(longest)).max(1) as u32;
    let preview_height = (u64::from(height) * u64::from(edge) / u64::from(longest)).max(1) as u32;
    let thumbnail = if pixels.len() == pixel_count.checked_mul(3)? {
        let source = image::ImageBuffer::<image::Rgb<u8>, _>::from_raw(width, height, pixels)?;
        image::imageops::thumbnail(&source, preview_width, preview_height)
    } else if pixels.len() == pixel_count.checked_mul(4)? {
        let source = image::ImageBuffer::<image::Rgba<u8>, _>::from_raw(width, height, pixels)?;
        image::DynamicImage::ImageRgba8(image::imageops::thumbnail(
            &source,
            preview_width,
            preview_height,
        ))
        .to_rgb8()
    } else {
        return None;
    };
    encode_preview_data_url(&PreviewFrame {
        image: gen_core::Image {
            width: thumbnail.width(),
            height: thumbnail.height(),
            pixels: thumbnail.into_raw(),
        },
        current: 1,
        total: 1,
    })
}

fn format_with_auto_tier_disclosure(progress: &str, disclosure: Option<&str>) -> String {
    match disclosure {
        Some(text) => format!("{progress} {text}"),
        None => progress.to_owned(),
    }
}

/// Share one cancel-poll throttle across both `StreamSupervisor`'s heartbeat ticks and fast
/// per-step checkpoints while always honoring local process shutdown immediately (sc-9618).
struct ThrottledCancelControl<'a, Ctrl: StreamControl + ?Sized> {
    inner: &'a mut Ctrl,
    min_interval: std::time::Duration,
    last_poll: Instant,
}

impl<'a, Ctrl: StreamControl + ?Sized> ThrottledCancelControl<'a, Ctrl> {
    fn new(inner: &'a mut Ctrl, min_interval: std::time::Duration) -> Self {
        Self {
            inner,
            min_interval,
            last_poll: Instant::now(),
        }
    }
}

impl<Ctrl: StreamControl + ?Sized> StreamControl for ThrottledCancelControl<'_, Ctrl> {
    fn heartbeat(
        &mut self,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = WorkerResult<()>> + Send + '_>> {
        self.inner.heartbeat()
    }

    fn cancel_requested(
        &mut self,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = bool> + Send + '_>> {
        if crate::progress::shutdown_requested()
            || crate::shutdown_requested()
            || crate::memory_guard::oom_cancel_requested()
        {
            return Box::pin(async { true });
        }
        if self.last_poll.elapsed() < self.min_interval {
            return Box::pin(async { false });
        }
        self.last_poll = Instant::now();
        self.inner.cancel_requested()
    }
}

/// Drive one generation stream through [`StreamSupervisor`] into `sink`, returning a typed
/// [`StreamConsumeOutcome`] (with [`GenerationExecutionReport`] on completion).
pub(crate) async fn consume_stream_events<S, Ctrl>(
    config: StreamConsumerConfig,
    rx: tokio::sync::mpsc::Receiver<StreamEvent>,
    cancel: CancelFlag,
    producer: tokio::task::JoinHandle<WorkerResult<()>>,
    control: &mut Ctrl,
    sink: &mut S,
    recovery: &MlxWorkerRecovery,
) -> WorkerResult<StreamConsumeOutcome>
where
    S: OutputSink + ?Sized,
    Ctrl: StreamControl + ?Sized,
{
    consume_stream_events_with_abandon_handler(
        config,
        rx,
        cancel,
        producer,
        control,
        sink,
        recovery,
        |exit_code| std::process::exit(exit_code),
    )
    .await
}

/// Core stream consumer loop with an injectable `on_abandon` hook so tests can verify
/// stall-grace abandonment (including aborted async wrappers around blocked cache-thread work)
/// without terminating the test runner process.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn consume_stream_events_with_abandon_handler<S, Ctrl, F>(
    config: StreamConsumerConfig,
    mut rx: tokio::sync::mpsc::Receiver<StreamEvent>,
    cancel: CancelFlag,
    producer: tokio::task::JoinHandle<WorkerResult<()>>,
    control: &mut Ctrl,
    sink: &mut S,
    recovery: &MlxWorkerRecovery,
    on_abandon: F,
) -> WorkerResult<StreamConsumeOutcome>
where
    S: OutputSink + ?Sized,
    Ctrl: StreamControl + ?Sized,
    F: FnOnce(i32),
{
    let process_fault_at_start = recovery.process_fault_detail();
    let total = config.total;
    let total_u32 = total as u32;
    let (step_slices, step_label) = if config.one_pass {
        (1, format!("Batch of {total}"))
    } else {
        (total_u32, String::new())
    };
    let step_text = |index: usize, detail: String| {
        if config.one_pass {
            format!("{step_label} — {detail}.")
        } else {
            format!("Image {}/{total} — {detail}.", index + 1)
        }
    };

    let mut supervisor = StreamSupervisor::new(
        cancel,
        producer,
        config.watchdog.heartbeat_interval,
        config.watchdog.progress_tick_interval,
    );
    if let Some(stall_grace) = config.watchdog.stall_grace {
        supervisor =
            supervisor.with_error_join_deadlines(stall_grace, crate::progress::CANCEL_JOIN_ABANDON);
    }
    let mut throttled_control =
        ThrottledCancelControl::new(control, config.watchdog.cancel_poll_min_interval);
    let mut canceled = false;
    let mut stalled = false;
    let mut first_step_seen = false;
    let mut last_activity = tokio::time::Instant::now();
    let mut cache_read_budget = std::time::Duration::ZERO;
    let mut started: HashSet<usize> = HashSet::new();
    let mut phase_timer = crate::job_metrics::PhaseTimer::new(Instant::now());
    let mut effective_steps: Option<u32> = None;
    let mut actual_outer_steps: u32 = 0;
    let mut reported_final_steps: Option<u32> = None;
    let mut expected_chunk_sequence: u64 = 0;
    let mut chunks_delivered: u64 = 0;
    let mut terminal_chunk_delivered = false;
    let mut latest_preview: Option<LivePreviewFrame> = None;
    let mut prompt_enhancement_reports = PromptEnhancementReports::new();
    let mut measured_checkpoint_facts: Option<CheckpointWeightFactsV1> = None;
    let mut pending_image_facts: HashMap<usize, JsonObject> = HashMap::new();
    let mut pending_execution_reports: HashMap<usize, Value> = HashMap::new();
    let mut pending_execution_stages: HashMap<usize, Value> = HashMap::new();
    let mut completed_execution_reports: BTreeMap<usize, Value> = BTreeMap::new();
    let mut completed_execution_stages: BTreeMap<usize, Value> = BTreeMap::new();
    let mut outputs: Vec<TypedGenerationOutput> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut progress_ticks: usize = 0;

    let loop_result: WorkerResult<()> = async {
        loop {
            let active_stall_limit = if !first_step_seen {
                config
                    .watchdog
                    .load_stall_timeout
                    .or(config.watchdog.stall_timeout)
            } else {
                config.watchdog.stall_timeout
            }
            .map(|limit| limit.max(cache_read_budget));
            let signal = if let (Some(limit), false) = (active_stall_limit, canceled) {
                let deadline = last_activity + limit;
                match tokio::time::timeout_at(
                    deadline,
                    supervisor.next_with_control(Some(&mut rx), &mut throttled_control),
                )
                .await
                {
                    Ok(result) => result?,
                    Err(_elapsed) => {
                        stalled = true;
                        supervisor.request_cancel();
                        if let Some(meta) = &config.stall_meta {
                            tracing::warn!(
                                event = "rust_worker_video_stalled",
                                jobId = %meta.job_id,
                                engine = %meta.engine_id,
                                stallSeconds = limit.as_secs(),
                                firstStepSeen = first_step_seen,
                                "no progress within the stall window — requesting engine cancel"
                            );
                        }
                        let message = if config.progress_style == ProgressStyle::Video {
                            format!(
                                "Video generation stalled: no progress for {}s. The job was canceled.",
                                limit.as_secs()
                            )
                        } else {
                            format!(
                                "generation stream stalled after {}ms with no progress events",
                                limit.as_millis()
                            )
                        };
                        return Err(WorkerError::Engine(message));
                    }
                }
            } else {
                supervisor
                    .next_with_control(Some(&mut rx), &mut throttled_control)
                    .await?
            };

            let event = match signal {
                StreamSignal::Finished => break,
                StreamSignal::ProgressTick => {
                    if canceled {
                        continue;
                    }
                    progress_ticks += 1;
                    sink.on_progress_tick().await?;
                    continue;
                }
                StreamSignal::CancelRequested => {
                    sink.on_cancel_detected().await;
                    canceled = true;
                    continue;
                }
                StreamSignal::Event(event) => {
                    last_activity = tokio::time::Instant::now();
                    cache_read_budget = match &event {
                        StreamEvent::CheckpointActivity { cache_read_budget } => *cache_read_budget,
                        _ => std::time::Duration::ZERO,
                    };
                    event
                }
            };

            if canceled {
                // Drain remaining events while the producer winds down so blocking senders never deadlock.
                continue;
            }

            match event {
                StreamEvent::Activity | StreamEvent::CheckpointActivity { .. } => {}
                StreamEvent::Step {
                    index,
                    current,
                    total: step_total,
                } => {
                    if started.insert(index) {
                        sink.on_item_started(index);
                    }
                    first_step_seen = true;
                    phase_timer.mark_sample_step(Instant::now());
                    if effective_steps.is_none() {
                        effective_steps = Some(step_total);
                    }
                    if config.progress_style == ProgressStyle::Interleave
                        && step_total > 0
                        && current == step_total
                        && actual_outer_steps.saturating_add(1) < step_total
                    {
                        // B2 / PLAN §6.10: early-finish terminal bar fill (e.g. 12/12 after 8 actual
                        // outer steps). Record the terminal fill separately from actual_outer_steps.
                        reported_final_steps = Some(step_total);
                    } else {
                        actual_outer_steps = actual_outer_steps.saturating_add(1);
                    }
                    if throttled_control.cancel_requested().await {
                        supervisor.request_cancel();
                        sink.on_cancel_detected().await;
                        canceled = true;
                        continue;
                    }
                    let (progress, message, slim_step) = match config.progress_style {
                        ProgressStyle::Image => (
                            step_fraction(index, current, step_total, step_slices),
                            format_with_auto_tier_disclosure(
                                &step_text(index, format!("step {current}/{step_total}")),
                                config.auto_tier_streaming_disclosure.as_deref(),
                            ),
                            true,
                        ),
                        ProgressStyle::Video => (
                            0.25 + 0.30 * (current as f64 / step_total.max(1) as f64),
                            format!("Generating frames — step {current}/{step_total}."),
                            false,
                        ),
                        ProgressStyle::Interleave => (
                            0.45 + 0.43 * (current as f64 / step_total.max(1) as f64).clamp(0.0, 1.0),
                            format!("Composing interleaved document — step {current}/{step_total}."),
                            false,
                        ),
                    };
                    sink.on_progress(ProgressUpdate {
                        status: JobStatus::Running,
                        stage: ProgressStage::Generating,
                        progress,
                        message,
                        slim_step,
                        preview: latest_preview.clone(),
                    })
                    .await?;
                }
                StreamEvent::Upsampling {
                    index,
                    tokens,
                    max_tokens,
                } => {
                    if started.insert(index) {
                        sink.on_item_started(index);
                    }
                    if publish_upsampling_progress(tokens, max_tokens) {
                        sink.on_progress(ProgressUpdate {
                            status: JobStatus::Running,
                            stage: ProgressStage::Generating,
                            progress: step_fraction(index, 0, 1, step_slices),
                            message: step_text(
                                index,
                                format!("enhancing prompt ({tokens}/{max_tokens} tokens)"),
                            ),
                            slim_step: false,
                            preview: None,
                        })
                        .await?;
                    }
                }
                StreamEvent::Decoding { index } => {
                    if started.insert(index) {
                        sink.on_item_started(index);
                    }
                    phase_timer.mark_decoding(Instant::now());
                    let (progress, message) = match config.progress_style {
                        ProgressStyle::Image => (
                            step_fraction(index, 1, 1, step_slices),
                            step_text(index, "decoding".to_owned()),
                        ),
                        ProgressStyle::Video => (0.58, "Decoding frames.".to_owned()),
                        ProgressStyle::Interleave => {
                            (0.88, "Decoding interleaved images.".to_owned())
                        }
                    };
                    sink.on_progress(ProgressUpdate {
                        status: JobStatus::Running,
                        stage: ProgressStage::Generating,
                        progress,
                        message,
                        slim_step: false,
                        preview: None,
                    })
                    .await?;
                }
                StreamEvent::PostProcessing { index } => {
                    if started.insert(index) {
                        sink.on_item_started(index);
                    }
                    let (progress, message) = match config.progress_style {
                        ProgressStyle::Video => (0.58, "Finishing output.".to_owned()),
                        _ => (
                            step_fraction(index, 1, 1, step_slices),
                            "Finishing output.".to_owned(),
                        ),
                    };
                    sink.on_progress(ProgressUpdate {
                        status: JobStatus::Running,
                        stage: ProgressStage::Generating,
                        progress,
                        message,
                        slim_step: false,
                        preview: None,
                    })
                    .await?;
                }
                StreamEvent::Loading { index, phase } => {
                    if started.insert(index) {
                        sink.on_item_started(index);
                    }
                    let (status, stage) = crate::load_progress::generator_phase_stage(phase);
                    let (progress, message) = match config.progress_style {
                        ProgressStyle::Image => (
                            step_fraction(index, 0, 1, total_u32),
                            format_with_auto_tier_disclosure(
                                &format!(
                                    "Image {}/{total} — {}",
                                    index + 1,
                                    crate::load_progress::generator_phase(phase)
                                ),
                                config.auto_tier_streaming_disclosure.as_deref(),
                            ),
                        ),
                        ProgressStyle::Video => (
                            0.24,
                            crate::load_progress::generator_phase(phase).to_owned(),
                        ),
                        ProgressStyle::Interleave => (
                            0.35,
                            crate::load_progress::generator_phase(phase).to_owned(),
                        ),
                    };
                    sink.on_progress(ProgressUpdate {
                        status,
                        stage,
                        progress,
                        message,
                        slim_step: false,
                        preview: None,
                    })
                    .await?;
                }
                StreamEvent::Preview { index, frame } => {
                    if started.insert(index) {
                        sink.on_item_started(index);
                    }
                    let encoded = crate::load_progress::spawn_blocking(move || {
                        let data_url = encode_preview_data_url(&frame)?;
                        Some(LivePreviewFrame {
                            item_index: index,
                            current: frame.current,
                            total: frame.total,
                            data_url,
                        })
                    })
                    .await
                    .map_err(|error| task_join_error("preview frame encode task", error))?;
                    if let Some(slot) = encoded {
                        latest_preview = Some(slot);
                    }
                }
                StreamEvent::CheckpointWeightFacts { facts } => {
                    measured_checkpoint_facts = Some(facts);
                }
                StreamEvent::ImageFacts { index, mut facts } => {
                    if let Some(report) = facts.remove("workerExecutionReport") {
                        pending_execution_reports.insert(index, report);
                    }
                    if let Some(stages) = facts.remove("workerExecutionStages") {
                        pending_execution_stages.insert(index, stages);
                    }
                    super::merge_trusted_item_facts(
                        pending_image_facts.entry(index).or_default(),
                        facts,
                    );
                }
                StreamEvent::AssetWritten { index, fact } => {
                    phase_timer.mark_item_done(Instant::now());
                    let width = fact.get("width").and_then(Value::as_u64).unwrap_or(0) as u32;
                    let height = fact.get("height").and_then(Value::as_u64).unwrap_or(0) as u32;
                    let staged = sink
                        .stage_output(StagedOutputInput::PrewrittenAsset {
                            index,
                            fact,
                            output: TypedGenerationOutput::Images {
                                count: 1,
                                width,
                                height,
                            },
                        })
                        .await?;
                    outputs.push(staged.output);
                    sink.on_progress(ProgressUpdate {
                        status: JobStatus::Running,
                        stage: ProgressStage::Generating,
                        progress: 0.1 + 0.85 * ((index + 1) as f64 / total.max(1) as f64),
                        message: format!("Generated output {}/{total}.", index + 1),
                        slim_step: false,
                        preview: None,
                    })
                    .await?;
                    throttled_control.heartbeat().await?;
                }
                StreamEvent::PromptEnhancement {
                    index,
                    expected_prompt,
                    report,
                } => {
                    record_prompt_enhancement_report(
                        &mut prompt_enhancement_reports,
                        config.prompt_enhancement_expected,
                        total,
                        index,
                        expected_prompt,
                        report,
                    )?;
                }
                StreamEvent::Image {
                    index,
                    seed,
                    width,
                    height,
                    pixels,
                    face_likeness,
                } => {
                    phase_timer.mark_item_done(Instant::now());
                    if latest_preview
                        .as_ref()
                        .is_some_and(|slot| slot.item_index == index)
                    {
                        latest_preview = None;
                    }
                    let mut image_raw_settings = config.raw_settings.clone();
                    image_raw_settings.remove(PROMPT_ENHANCEMENT_FACT_KEY);
                    // Always scrub worker-owned provenance keys before handing raw_settings to
                    // any OutputSink so neither default nor custom sinks can accept forged keys.
                    super::scrub_worker_owned_provenance_keys(&mut image_raw_settings);
                    if config.prompt_enhancement_expected {
                        let (expected_prompt, report) =
                            prompt_enhancement_reports.remove(&index).ok_or_else(|| {
                                WorkerError::Engine(format!(
                                "provider emitted no prompt-enhancement report for image {index}"
                            ))
                            })?;
                        let fact = sink.build_prompt_enhancement_fact(&expected_prompt, report)?;
                        image_raw_settings.insert(PROMPT_ENHANCEMENT_FACT_KEY.to_owned(), fact);
                    }
                    if let Some(block) = face_likeness {
                        image_raw_settings
                            .insert(FACE_LIKENESS_FACT_KEY.to_owned(), Value::Object(block));
                    }
                    sink.prepare_item_raw_settings(
                        &mut image_raw_settings,
                        pending_image_facts.remove(&index),
                        measured_checkpoint_facts.as_ref(),
                    );
                    let execution_report = pending_execution_reports.remove(&index);
                    let execution_stages = pending_execution_stages.remove(&index);
                    if let Some(report) = execution_report.as_ref() {
                        completed_execution_reports.insert(index, report.clone());
                    }
                    if let Some(stages) = execution_stages.as_ref() {
                        completed_execution_stages.insert(index, stages.clone());
                    }
                    // Emit one display-only thumbnail after staging succeeds. Full output
                    // pixels and paths remain private until the attempt's terminal commit.
                    let (pixels, output_preview) = crate::load_progress::spawn_blocking(move || {
                        let preview = encode_output_preview_data_url(width, height, &pixels)
                            .map(|data_url| LivePreviewFrame {
                                item_index: index,
                                current: 1,
                                total: 1,
                                data_url,
                            });
                        (pixels, preview)
                    })
                    .await
                    .map_err(|error| task_join_error("output thumbnail encode task", error))?;
                    let staged = sink
                        .stage_output(StagedOutputInput::ImagePixels {
                            index,
                            seed,
                            width,
                            height,
                            pixels,
                            raw_settings: image_raw_settings,
                            execution_report,
                            execution_stages,
                        })
                        .await?;
                    outputs.push(staged.output);
                    sink.on_progress(ProgressUpdate {
                        status: JobStatus::Running,
                        stage: ProgressStage::Generating,
                        progress: 0.1 + 0.85 * ((index + 1) as f64 / total.max(1) as f64),
                        message: format!("Generated image {}/{total}.", index + 1),
                        slim_step: false,
                        preview: output_preview,
                    })
                    .await?;
                    throttled_control.heartbeat().await?;
                }
                StreamEvent::StageProgress {
                    index,
                    status,
                    stage,
                    progress,
                    message,
                } => {
                    if started.insert(index) {
                        sink.on_item_started(index);
                    }
                    if throttled_control.cancel_requested().await {
                        supervisor.request_cancel();
                        sink.on_cancel_detected().await;
                        canceled = true;
                        continue;
                    }
                    sink.on_progress(ProgressUpdate {
                        status,
                        stage,
                        progress,
                        message,
                        slim_step: false,
                        preview: latest_preview.clone(),
                    })
                    .await?;
                    throttled_control.heartbeat().await?;
                }
                StreamEvent::Warning { message } => {
                    warnings.push(message);
                }
                StreamEvent::TypedOutput {
                    index,
                    fact,
                    output,
                } => {
                    phase_timer.mark_item_done(Instant::now());
                    let staged = sink
                        .stage_output(StagedOutputInput::PrewrittenAsset {
                            index,
                            fact,
                            output,
                        })
                        .await?;
                    outputs.push(staged.output);
                    sink.on_progress(ProgressUpdate {
                        status: JobStatus::Running,
                        stage: ProgressStage::Generating,
                        progress: 0.1 + 0.85 * ((index + 1) as f64 / total.max(1) as f64),
                        message: format!("Generated output {}/{total}.", index + 1),
                        slim_step: false,
                        preview: None,
                    })
                    .await?;
                    throttled_control.heartbeat().await?;
                }
                StreamEvent::OutputChunk { index, chunk } => {
                    if let Some(policy) = chunk.residency_policy {
                        policy
                            .validate()
                            .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
                    }
                    if terminal_chunk_delivered {
                        return Err(WorkerError::Engine(
                            "chunk stream cannot accept chunks after a terminal chunk (is_final = true)"
                                .to_owned(),
                        ));
                    }
                    if chunk.sequence != expected_chunk_sequence {
                        return Err(WorkerError::Engine(format!(
                            "chunk stream sequence mismatch: expected {}, got {}",
                            expected_chunk_sequence, chunk.sequence
                        )));
                    }
                    expected_chunk_sequence =
                        expected_chunk_sequence.checked_add(1).ok_or_else(|| {
                            WorkerError::Engine("chunk stream sequence counter overflow".to_owned())
                        })?;
                    chunks_delivered = chunks_delivered.saturating_add(1);
                    if chunk.is_final {
                        terminal_chunk_delivered = true;
                        phase_timer.mark_item_done(Instant::now());
                    }
                    let staged = sink.stage_output(chunk.payload).await?;
                    outputs.push(staged.output);
                    if config.progress_style != ProgressStyle::Video {
                        sink.on_progress(ProgressUpdate {
                            status: JobStatus::Running,
                            stage: ProgressStage::Generating,
                            progress: 0.1 + 0.85 * ((index + 1) as f64 / total.max(1) as f64),
                            message: if chunk.is_final {
                                format!("Generated output {}/{total}.", index + 1)
                            } else {
                                format!("Generated output chunk {}.", chunk.sequence + 1)
                            },
                            slim_step: false,
                            preview: None,
                        })
                        .await?;
                    }
                    throttled_control.heartbeat().await?;
                }
            }
        }
        Ok(())
    }
    .await;

    let crate::stream_supervision::StreamFinishOutcome {
        joined,
        handling,
        grace_exceeded,
        ..
    } = supervisor
        .finish_stream_with_output(loop_result, &mut rx)
        .await;

    if stalled && grace_exceeded {
        if let Some(meta) = &config.stall_meta {
            if let Some(exit_code) = meta.exit_on_abandon {
                let grace_secs = config
                    .watchdog
                    .stall_grace
                    .unwrap_or(crate::progress::CANCEL_JOIN_GRACE)
                    .as_secs();
                tracing::error!(
                    event = "rust_worker_video_abandoned",
                    jobId = %meta.job_id,
                    engine = %meta.engine_id,
                    graceSeconds = grace_secs,
                    "engine did not respond to cancellation within the grace window — exiting the worker \
                     so the supervisor can recover the wedged GPU task"
                );
                on_abandon(exit_code);
            }
        }
    }

    if let Err(error) = handling {
        return Err(consumer_failure_after_join(
            error,
            joined,
            process_fault_at_start.as_deref(),
            recovery,
        ));
    }

    let task_result = joined
        .expect("happy path awaits producer to completion")
        .map_err(|error| task_join_error("generation task join", error))?;

    // A cancel can race an in-flight owner fault. The poisoned process must report its
    // truthful failure through handle_job_failure, not a terminal Canceled write.
    if canceled && matches!(&task_result, Err(WorkerError::ProcessPoisoned(_))) {
        return Err(task_result.unwrap_err());
    }

    if canceled && !(config.keep_ok_on_late_cancel && task_result.is_ok()) {
        sink.on_canceled(&config.cancel_message).await?;
        return Ok(StreamConsumeOutcome::Canceled {
            message: config.cancel_message,
            partial_asset_writes: sink.asset_writes().to_vec(),
        });
    }

    // A producer that honors cooperative cancel before the next consumer poll returns
    // `WorkerError::Canceled`. Report terminal Canceled through the sink so the job never
    // dangles non-terminal (`sc-8807` parity with `run_blocking_with_heartbeat`).
    if let Err(WorkerError::Canceled(message)) = task_result {
        sink.on_canceled(&message).await?;
        return Ok(StreamConsumeOutcome::Canceled {
            message,
            partial_asset_writes: sink.asset_writes().to_vec(),
        });
    }

    if !prompt_enhancement_reports.is_empty() {
        return Err(WorkerError::Engine(
            "provider emitted a prompt-enhancement report without a completed image".to_owned(),
        ));
    }

    let phase = phase_timer.into_metrics(Instant::now());
    let phase_tuple = phase
        .as_ref()
        .map(|metrics| (metrics.load_ms, metrics.sample_ms, metrics.decode_ms));
    sink.on_stream_completed(
        effective_steps,
        measured_checkpoint_facts.as_ref(),
        phase_tuple,
    )
    .await;

    task_result?;

    if chunks_delivered > 0 && !terminal_chunk_delivered {
        return Err(WorkerError::Engine(
            "chunk stream ended without a terminal chunk (is_final = true)".to_owned(),
        ));
    }

    Ok(StreamConsumeOutcome::Completed(GenerationExecutionReport {
        effective_steps,
        actual_outer_steps,
        reported_final_steps,
        chunks_delivered,
        terminal_chunk_delivered,
        outputs,
        asset_writes: sink.asset_writes().to_vec(),
        warnings,
        phase_load_ms: phase.as_ref().and_then(|m| m.load_ms),
        phase_sample_ms: phase.as_ref().and_then(|m| m.sample_ms),
        phase_decode_ms: phase.as_ref().and_then(|m| m.decode_ms),
        execution_reports: completed_execution_reports,
        execution_stages: completed_execution_stages,
        progress_ticks,
    }))
}

/// Configuration for supervising a single-shot blocking or async task that returns one typed
/// result `T` without emitting intermediate stream events (`SW-7063` / `LANE-4`).
#[derive(Clone)]
pub(crate) struct SingleShotSupervisionConfig {
    /// Human-readable task label used by [`task_join_error`] if the task panics or is aborted.
    pub(crate) task_label: String,
    /// Terminal cancellation message posted when the user cancels or the worker shuts down.
    pub(crate) cancel_message: String,
    /// Error message returned if the producer reports completion without storing its typed result.
    pub(crate) missing_output_error: String,
    /// Heartbeat, cancel-poll, and optional stall watchdog policy.
    pub(crate) watchdog: WatchdogPolicy,
    /// Optional cooperative [`CancelFlag`] shared with the supervised task. When `None`, the
    /// adapter creates an internal non-cooperative flag and discards the result if cancel fires
    /// before completion.
    pub(crate) cancel: Option<CancelFlag>,
    /// Optional non-terminal progress payload sent best-effort via `update_job_cancelling` when
    /// cancellation is first detected while waiting for the task to wind down.
    pub(crate) cancelling_progress: Option<sceneworks_core::contracts::ProgressRequest>,
}

impl SingleShotSupervisionConfig {
    pub(crate) fn new(
        task_label: impl Into<String>,
        cancel_message: impl Into<String>,
        missing_output_error: impl Into<String>,
        watchdog: WatchdogPolicy,
    ) -> Self {
        Self {
            task_label: task_label.into(),
            cancel_message: cancel_message.into(),
            missing_output_error: missing_output_error.into(),
            watchdog,
            cancel: None,
            cancelling_progress: None,
        }
    }

    pub(crate) fn with_cancel(mut self, cancel: CancelFlag) -> Self {
        self.cancel = Some(cancel);
        self
    }

    pub(crate) fn with_cancelling_progress(
        mut self,
        payload: sceneworks_core::contracts::ProgressRequest,
    ) -> Self {
        self.cancelling_progress = Some(payload);
        self
    }
}

/// Shared single-shot supervision core built on [`consume_stream_events`] (`SW-7063` / `LANE-4`).
///
/// Serves every single-shot lane (`segment_jobs`, `depth_jobs`, `upscale_jobs`) through one
/// no-output sink, typed result slot, and cancellation/poisoning contract while allowing unit
/// tests to inject synthetic [`StreamControl`] and cancellation hooks without HTTP.
pub(crate) async fn supervise_single_shot_task_with_hooks<
    T,
    Ctrl,
    OnDetect,
    OnDetectFut,
    OnCancel,
    OnCancelFut,
>(
    config: SingleShotSupervisionConfig,
    task: tokio::task::JoinHandle<WorkerResult<T>>,
    control: &mut Ctrl,
    recovery: &MlxWorkerRecovery,
    on_cancel_detected: OnDetect,
    on_canceled: OnCancel,
) -> WorkerResult<T>
where
    T: Send + 'static,
    Ctrl: StreamControl + ?Sized,
    OnDetect: FnMut() -> OnDetectFut + Send,
    OnDetectFut: std::future::Future<Output = ()> + Send,
    OnCancel: FnMut(String) -> OnCancelFut + Send,
    OnCancelFut: std::future::Future<Output = WorkerResult<()>> + Send,
{
    struct SingleShotStreamSink<OnDetect, OnCancel> {
        on_cancel_detected: OnDetect,
        on_canceled: OnCancel,
    }

    impl<OnDetect, OnDetectFut, OnCancel, OnCancelFut> OutputSink
        for SingleShotStreamSink<OnDetect, OnCancel>
    where
        OnDetect: FnMut() -> OnDetectFut + Send,
        OnDetectFut: std::future::Future<Output = ()> + Send,
        OnCancel: FnMut(String) -> OnCancelFut + Send,
        OnCancelFut: std::future::Future<Output = WorkerResult<()>> + Send,
    {
        fn on_progress(
            &mut self,
            _update: ProgressUpdate,
        ) -> super::BoxFuture<'_, WorkerResult<()>> {
            Box::pin(async { Ok(()) })
        }

        fn stage_output(
            &mut self,
            _input: StagedOutputInput,
        ) -> super::BoxFuture<'_, WorkerResult<super::StagedOutputArtifact>> {
            Box::pin(async {
                Err(WorkerError::InvalidPayload(
                    "single-shot stream sink does not stage inline outputs".to_owned(),
                ))
            })
        }

        fn on_cancel_detected(&mut self) -> super::BoxFuture<'_, ()> {
            Box::pin(async move {
                (self.on_cancel_detected)().await;
            })
        }

        fn on_canceled(&mut self, message: &str) -> super::BoxFuture<'_, WorkerResult<()>> {
            let message = message.to_owned();
            Box::pin(async move { (self.on_canceled)(message).await })
        }

        fn asset_writes(&self) -> &[Value] {
            &[]
        }
    }

    let result_slot: std::sync::Arc<std::sync::Mutex<Option<T>>> =
        std::sync::Arc::new(std::sync::Mutex::new(None));
    let slot_for_task = result_slot.clone();
    let (event_tx, event_rx) = tokio::sync::mpsc::channel::<StreamEvent>(1);
    drop(event_tx);
    let task_label = config.task_label;
    let producer = crate::load_progress::spawn(async move {
        let value = task
            .await
            .map_err(|error| task_join_error(&task_label, error))??;
        *slot_for_task
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Some(value);
        Ok(())
    });
    let cancel = config.cancel.unwrap_or_default();
    let stream_config = StreamConsumerConfig::for_lane(1, config.watchdog, config.cancel_message);
    let mut sink = SingleShotStreamSink {
        on_cancel_detected,
        on_canceled,
    };
    match consume_stream_events(
        stream_config,
        event_rx,
        cancel,
        producer,
        control,
        &mut sink,
        recovery,
    )
    .await?
    {
        StreamConsumeOutcome::Canceled { message, .. } => Err(WorkerError::Canceled(message)),
        StreamConsumeOutcome::Completed(_) => result_slot
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take()
            .ok_or_else(|| WorkerError::Engine(config.missing_output_error)),
    }
}

/// Supervise a single-shot task through [`StreamSupervisor`] / [`consume_stream_events`], pumping
/// worker heartbeats via [`crate::stream_supervision::ApiStreamControl`], posting optional
/// cancelling progress on first cancel detection, and reporting terminal `Canceled` with
/// idempotent redelivery after the producer joins.
#[cfg(any(test, native_lane))]
pub(crate) async fn supervise_single_shot_task<T>(
    api: &crate::ApiClient,
    settings: &crate::Settings,
    job_id: &str,
    config: SingleShotSupervisionConfig,
    task: tokio::task::JoinHandle<WorkerResult<T>>,
) -> WorkerResult<T>
where
    T: Send + 'static,
{
    let cancelling_progress = config.cancelling_progress.clone();
    let mut control = crate::stream_supervision::ApiStreamControl::new(api, settings, job_id);
    supervise_single_shot_task_with_hooks(
        config,
        task,
        &mut control,
        crate::mlx_worker_recovery::global(),
        move || {
            let payload = cancelling_progress.clone();
            async move {
                if let Some(payload) = payload {
                    let _ = crate::progress::update_job_cancelling(api, job_id, payload).await;
                }
            }
        },
        move |message| async move {
            crate::progress::update_job_terminal_with_redelivery(
                api,
                job_id,
                crate::progress_payload(
                    JobStatus::Canceled,
                    ProgressStage::Canceled,
                    1.0,
                    &message,
                    None,
                    None,
                    None,
                ),
            )
            .await?;
            Ok(())
        },
    )
    .await
}

/// Shared coalescing + monotonic progress gate for stream sinks that receive both buffered
/// `StageProgress` events and periodic `on_progress_tick` flushes from a shared latest-value slot
/// (`audio_jobs`, `yue2_jobs`, `yue2_transcription`).
pub(crate) struct CoalescedMonotonicProgress<T> {
    interval: std::time::Duration,
    last_sent: Option<(f64, T)>,
    last_post: Option<Instant>,
}

impl<T: PartialEq> CoalescedMonotonicProgress<T> {
    pub(crate) fn new(interval: std::time::Duration) -> Self {
        Self {
            interval,
            last_sent: None,
            last_post: None,
        }
    }

    fn accept(&self, update: (f64, T)) -> Option<(f64, T)> {
        if let Some((prev_fraction, prev_payload)) = self.last_sent.as_ref() {
            if update.0 < *prev_fraction
                || (update.0 == *prev_fraction && &update.1 == prev_payload)
            {
                return None;
            }
        }
        Some(update)
    }

    /// Resolve a periodic `on_progress_tick` against the shared latest slot, coalescing to at most
    /// one post per `interval` and rejecting regressions or exact duplicates.
    pub(crate) fn select_tick(&self, latest: Option<(f64, T)>) -> Option<(f64, T)> {
        if self
            .last_post
            .is_some_and(|at| at.elapsed() < self.interval)
        {
            return None;
        }
        self.accept(latest?)
    }

    /// Resolve a queued `StageProgress` event against the shared latest slot, preferring the
    /// fresher slot when it is at least as far along so an earlier tick overtaking a queued event
    /// can never move reported progress backwards.
    pub(crate) fn select_event(
        &self,
        event: (f64, T),
        latest: Option<(f64, T)>,
    ) -> Option<(f64, T)> {
        let candidate = match latest {
            Some(latest) if latest.0 >= event.0 => latest,
            _ => event,
        };
        self.accept(candidate)
    }

    /// Resolve the final flush on stream completion without applying the tick interval throttle,
    /// while still preventing regressions or duplicate posts.
    pub(crate) fn select_final(&self, latest: Option<(f64, T)>) -> Option<(f64, T)> {
        self.accept(latest?)
    }

    pub(crate) fn mark_sent(&mut self, update: (f64, T)) {
        self.last_post = Some(Instant::now());
        self.last_sent = Some(update);
    }
}
