#[cfg(target_os = "macos")]
use super::artifact_resolution::model_repo;
#[cfg(target_os = "macos")]
use super::artifact_resolution::resolve_weights_dir;
#[cfg(target_os = "macos")]
use super::mlx_model;
#[cfg(target_os = "macos")]
use super::resolved_tier_is_complete;
use super::sampling::emit_load_event;
use super::CancelFlag;
use super::Generator;
#[cfg(target_os = "macos")]
use super::ImageRequest;
use super::LoadPhase;
use super::LoadSpec;
use super::Progress;
use crate::heartbeat_while_blocking;
use crate::ApiClient;
use crate::JsonObject;
use crate::Settings;
use crate::WorkerError;
use crate::WorkerResult;
#[cfg(native_lane)]
use sceneworks_core::checkpoint_weight_facts::CheckpointWeightFactsV1;
use std::sync::atomic::{AtomicU64, Ordering};

static FLUX_OWNER_TRACE_SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn trace_flux_owner(job_id: &str, engine_id: &str, phase: &'static str) {
    if !matches!(engine_id, "flux1_dev" | "flux1_schnell") {
        return;
    }
    tracing::info!(
        event = "flux1_owner_turn",
        job_id,
        engine_id,
        phase,
        owner_thread = ?std::thread::current().id(),
        sequence = FLUX_OWNER_TRACE_SEQUENCE.fetch_add(1, Ordering::Relaxed) + 1,
    );
}

pub(super) enum GenEvent {
    /// An output already encoded by its producing lane, persisted through shared assetWrites.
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
    Upsampling {
        index: usize,
        tokens: u32,
        max_tokens: u32,
    },
    Loading {
        index: usize,
        phase: LoadPhase,
    },
    /// One latent-resolution preview frame of image `index`'s developing render (epic 16624,
    /// sc-16904). Forwarded from a [`gen_core::PreviewSink`] by [`preview_sink_for`]; engines
    /// that don't emit previews simply never produce this variant.
    Preview {
        index: usize,
        frame: gen_core::PreviewFrame,
    },
    /// Typed, provider-authored account of the prompt that actually reached image `index`'s
    /// renderer. Only an active request-local sink can produce this event.
    PromptEnhancement {
        index: usize,
        expected_prompt: String,
        report: gen_core::PromptEnhancementReport,
    },
    /// The re-assembled three checkpoint facts of THIS load (sc-11045): the runtime handle only
    /// answers `Generator::checkpoint_weight_facts()` after a materialization, which is strictly
    /// after the route stamped its pre-load raw settings, so the producing lane rebuilds the fact
    /// set on the blocking thread once the engine's receipt exists and sends the finished receipt
    /// object here. Job-scoped rather than per-image: the consumer keeps the latest value
    /// (publication is last-write-wins engine-side too) and applies it to every subsequent asset
    /// write, replacing the pre-load `no-runtime-receipt` stamp. Lanes that hold no handle simply
    /// never produce this variant.
    //
    #[cfg(native_lane)]
    CheckpointWeightFacts {
        facts: CheckpointWeightFactsV1,
    },
    /// Per-image provenance facts of image `index` (sc-25681): the engine's non-fatal warnings and
    /// the applied adapter stack (`lane_controls::image_facts`). Sent before that image's
    /// [`GenEvent::Image`] on the same channel; the consumer merges the block into that image's
    /// `rawAdapterSettings`. Lanes with nothing to report never produce it.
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
        /// Pre-built `faceLikeness` sidecar block (epic 4406, sc-4409) for this image, or `None`
        /// when the producing path did not score it. `consume_gen_events` inserts a `Some` block
        /// verbatim into the per-image `rawAdapterSettings` under
        /// [`face_likeness::FACE_LIKENESS_FACT_KEY`] — the omit-when-absent persistence seam, so a
        /// path that doesn't score (every non-angle-set path) is untouched.
        face_likeness: Option<JsonObject>,
    },
}

/// Correlate directory and sharded loaders with the prepared backbone. Their generators also
/// report text encoders and other companions, which may use the same source codec.
#[cfg(native_lane)]
pub(super) struct ImportedCheckpointPublisher {
    entry: JsonObject,
    primary: gen_core::PinnedWeightsFile,
}

#[cfg(native_lane)]
impl ImportedCheckpointPublisher {
    pub(super) fn new(entry: &JsonObject, primary: &gen_core::PinnedWeightsFile) -> Self {
        Self {
            entry: entry.clone(),
            primary: primary.clone(),
        }
    }

    pub(super) fn publish(&self, tx: &tokio::sync::mpsc::Sender<GenEvent>, model: &dyn Generator) {
        self.publish_from(tx, || model.checkpoint_weight_facts_by_source());
    }

    pub(super) fn publish_from<I: IntoIterator<Item = gen_core::CheckpointWeightFacts>>(
        &self,
        tx: &tokio::sync::mpsc::Sender<GenEvent>,
        available: impl FnOnce() -> I,
    ) {
        if let Some(facts) = crate::checkpoint_weight_facts_host::runtime_checkpoint_facts_for_pin(
            &self.entry,
            &self.primary,
            available,
        ) {
            let _ = tx.blocking_send(GenEvent::CheckpointWeightFacts { facts });
        }
    }
}

pub(super) type GeneratedImage = (i64, u32, u32, Vec<u8>);

/// A generated image plus its optional pre-built `faceLikeness` sidecar block (sc-4409). Returned by
/// the per-item closure of [`drive_gen_items_scored`] so the identity-likeness post-pass (used by all
/// four angle-set lanes — InstantID, FLUX.2 edit, Qwen-Edit, SenseNova-U1) can attach a per-image
/// score without disturbing the shared [`GeneratedImage`] tuple every other generator returns.
type ScoredGeneratedImage = (i64, u32, u32, Vec<u8>, Option<JsonObject>);

/// Per-image preview sink for a [`GenerationRequest`](gen_core::GenerationRequest) (sc-16904).
///
/// `PreviewSink::emit` runs synchronously on the denoise thread, so the closure must never block:
/// `try_send` drops the frame when the channel is momentarily full. The consumer keeps only the
/// latest frame per job (single-slot, latest-wins), so a dropped intermediate frame is invisible.
/// Contrast with [`send_gen_progress`]'s `blocking_send`, which is correct for `Progress` events
/// (they are load-bearing for cancel polling) but would stall the GPU here.
pub(super) fn preview_sink_for(
    tx: &tokio::sync::mpsc::Sender<GenEvent>,
    index: usize,
) -> gen_core::PreviewSink {
    let tx = tx.clone();
    gen_core::PreviewSink::new(move |frame| {
        let _ = tx.try_send(GenEvent::Preview { index, frame });
    })
}

#[derive(Clone)]
pub(super) struct PromptEnhancementEventSink {
    tx: tokio::sync::mpsc::Sender<GenEvent>,
    index: usize,
}

impl PromptEnhancementEventSink {
    pub(super) fn for_prompt(&self, prompt: &str) -> gen_core::PromptEnhancementSink {
        let tx = self.tx.clone();
        let index = self.index;
        let expected_prompt = prompt.to_owned();
        gen_core::PromptEnhancementSink::new(move |report| {
            // One small load-bearing provenance event per image. Unlike decorative previews this
            // must not be dropped under channel pressure: a missing report fails the enabled
            // request closed.
            let _ = tx.blocking_send(GenEvent::PromptEnhancement {
                index,
                expected_prompt: expected_prompt.clone(),
                report,
            });
        })
    }
}

impl PromptEnhancementEventSink {
    /// Report image `index`'s provenance facts (sc-25681) on the same per-item channel the
    /// prompt-enhancement report rides. Load-bearing like that report, so it blocks rather than
    /// dropping under channel pressure; it is sent before the image itself, so the consumer holds
    /// it when the image is written.
    pub(super) fn send_image_facts(&self, facts: JsonObject) {
        let _ = self.tx.blocking_send(GenEvent::ImageFacts {
            index: self.index,
            facts,
        });
    }
}

fn prompt_enhancement_event_sink_for(
    tx: &tokio::sync::mpsc::Sender<GenEvent>,
    index: usize,
) -> PromptEnhancementEventSink {
    PromptEnhancementEventSink {
        tx: tx.clone(),
        index,
    }
}

/// Source checks can hash multi-GB files. The job-wide observer follows the blocking task;
/// the shared poster reports the latest I/O state while this helper keeps heartbeats alive.
pub(super) async fn prepare_image_route_with_progress<T: Send + 'static>(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    prepare: impl FnOnce() -> WorkerResult<T> + Send + 'static,
) -> WorkerResult<T> {
    let task = crate::load_progress::spawn_blocking(prepare);
    heartbeat_while_blocking(api, settings, job_id, "image source preparation", task).await
}

pub(super) fn send_gen_progress(
    tx: &tokio::sync::mpsc::Sender<GenEvent>,
    index: usize,
    progress: Progress,
) {
    crate::load_progress::generator_progress(&progress);
    // Internal resource boundary: never extend the worker wire protocol or synthesize Step 0.
    if matches!(
        progress,
        Progress::ConditioningComplete
            | Progress::PromptEncodingComplete
            | Progress::PostProcessing
    ) {
        return;
    }
    // The prompt-upsampling COMPLETION boundary has no consumer on this lane and stays internal
    // exactly like the conditioning boundary. Incremental token counts DO reach the job wire: the
    // FLUX 3 prompt-enhancement surface renders them (sc-26233).
    if matches!(progress, Progress::PromptUpsamplingComplete) {
        return;
    }
    let event = match progress {
        Progress::Step { current, total } => GenEvent::Step {
            index,
            current,
            total,
        },
        Progress::ConditioningComplete
        | Progress::PostProcessing
        | Progress::PromptEncodingComplete
        | Progress::PromptUpsamplingComplete => {
            unreachable!("internal boundary filtered above")
        }
        Progress::Decoding => GenEvent::Decoding { index },
        Progress::Loading(phase) => GenEvent::Loading { index, phase },
        Progress::Upsampling { tokens, max_tokens } => GenEvent::Upsampling {
            index,
            tokens,
            max_tokens,
        },
    };
    let _ = tx.blocking_send(event);
}

pub(super) fn send_generated_image(
    tx: &tokio::sync::mpsc::Sender<GenEvent>,
    index: usize,
    image: GeneratedImage,
) -> bool {
    let (seed, width, height, pixels) = image;
    tx.blocking_send(GenEvent::Image {
        index,
        seed: Some(seed),
        width,
        height,
        pixels,
        face_likeness: None,
    })
    .is_ok()
}

/// Like [`send_generated_image`] but carries the optional pre-built `faceLikeness` block (sc-4409).
fn send_scored_generated_image(
    tx: &tokio::sync::mpsc::Sender<GenEvent>,
    index: usize,
    image: ScoredGeneratedImage,
) -> bool {
    let (seed, width, height, pixels, face_likeness) = image;
    tx.blocking_send(GenEvent::Image {
        index,
        seed: Some(seed),
        width,
        height,
        pixels,
        face_likeness,
    })
    .is_ok()
}

/// Stop a multi-item driver once a typed process fault is latched (SW-7171): no further item may
/// start GPU work, and the job fails with that fatal cause even if the fault was swallowed below.
fn stop_on_process_fault() -> WorkerResult<()> {
    match crate::latched_process_fault() {
        Some(detail) => Err(WorkerError::ProcessPoisoned(detail)),
        None => Ok(()),
    }
}

pub(super) fn drive_gen_items<I, Item, F>(
    tx: tokio::sync::mpsc::Sender<GenEvent>,
    items: I,
    mut generate: F,
) -> WorkerResult<()>
where
    I: IntoIterator<Item = Item>,
    F: FnMut(
        usize,
        Item,
        gen_core::PreviewSink,
        &mut dyn FnMut(Progress),
    ) -> WorkerResult<Option<GeneratedImage>>,
{
    for (index, item) in items.into_iter().enumerate() {
        stop_on_process_fault()?;
        let _cache_release = RequestCacheRelease;
        let mut on_progress = |progress| send_gen_progress(&tx, index, progress);
        let Some(image) = generate(index, item, preview_sink_for(&tx, index), &mut on_progress)?
        else {
            break;
        };
        stop_on_process_fault()?;
        if !send_generated_image(&tx, index, image) {
            break;
        }
        // Return image N's retained Metal buffer cache to the system before image N+1
        // allocates, so a multi-image batch doesn't stack each image's transient working
        // set on top of the already-resident model weights and cross the unified-memory
        // ceiling — an OS memory-pressure SIGKILL (Jetsam) that the dense SenseNova-U1 8B
        // family hits first (sc-5567). Frees only freed/retained buffers; the cached
        // generator's live weight arrays are untouched.
    }
    Ok(())
}

/// Prompt-reporting sibling of [`drive_gen_items`]. Kept separate so the additive inference
/// contract changes only the FLUX.2-dev-capable generic lanes; every other producer remains source-
/// and behavior-identical.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn drive_gen_items_reported<I, Item, F>(
    tx: tokio::sync::mpsc::Sender<GenEvent>,
    items: I,
    mut generate: F,
) -> WorkerResult<()>
where
    I: IntoIterator<Item = Item>,
    F: FnMut(
        usize,
        Item,
        gen_core::PreviewSink,
        PromptEnhancementEventSink,
        &mut dyn FnMut(Progress),
    ) -> WorkerResult<Option<GeneratedImage>>,
{
    for (index, item) in items.into_iter().enumerate() {
        stop_on_process_fault()?;
        let _cache_release = RequestCacheRelease;
        let mut on_progress = |progress| send_gen_progress(&tx, index, progress);
        let Some(image) = generate(
            index,
            item,
            preview_sink_for(&tx, index),
            prompt_enhancement_event_sink_for(&tx, index),
            &mut on_progress,
        )?
        else {
            break;
        };
        stop_on_process_fault()?;
        if !send_generated_image(&tx, index, image) {
            break;
        }
    }
    Ok(())
}

/// Like [`drive_gen_items`] but the per-item closure additionally returns an optional pre-built
/// `faceLikeness` sidecar block (sc-4409), carried through to `consume_gen_events` for per-image
/// persistence. Used by all four angle-set lanes — InstantID, FLUX.2 edit, Qwen-Edit, and
/// SenseNova-U1 — each of which scores every finished view against the per-job cached source identity
/// embedding on its generation thread (the `!Send` face stack lives there). Every non-scoring path
/// keeps using [`drive_gen_items`].
//
// The scored producers are all face-backend paths; off-Mac they compile only with the candle backend
// (the angle-set scorer's backend legs are cfg-gated the same way). The native include owns
// that boundary; no inverse dead-code suppression is needed here.
pub(super) fn drive_gen_items_scored<I, Item, F>(
    tx: tokio::sync::mpsc::Sender<GenEvent>,
    items: I,
    mut generate: F,
) -> WorkerResult<()>
where
    I: IntoIterator<Item = Item>,
    F: FnMut(
        usize,
        Item,
        gen_core::PreviewSink,
        &mut dyn FnMut(Progress),
    ) -> WorkerResult<Option<ScoredGeneratedImage>>,
{
    for (index, item) in items.into_iter().enumerate() {
        stop_on_process_fault()?;
        let _cache_release = RequestCacheRelease;
        let mut on_progress = |progress| send_gen_progress(&tx, index, progress);
        let Some(image) = generate(index, item, preview_sink_for(&tx, index), &mut on_progress)?
        else {
            break;
        };
        stop_on_process_fault()?;
        if !send_scored_generated_image(&tx, index, image) {
            break;
        }
    }
    Ok(())
}

/// [`drive_gen_items_scored`] plus the request-local prompt-report sink used by shared native lanes.
/// Face likeness and prompt provenance remain independent per-image facts. Both the MLX and
/// Candle registry callers use this helper; the native stream include owns its availability.
pub(super) fn drive_gen_items_scored_reported<I, Item, F>(
    tx: tokio::sync::mpsc::Sender<GenEvent>,
    items: I,
    mut generate: F,
) -> WorkerResult<()>
where
    I: IntoIterator<Item = Item>,
    F: FnMut(
        usize,
        Item,
        gen_core::PreviewSink,
        PromptEnhancementEventSink,
        &mut dyn FnMut(Progress),
    ) -> WorkerResult<Option<ScoredGeneratedImage>>,
{
    for (index, item) in items.into_iter().enumerate() {
        stop_on_process_fault()?;
        let _cache_release = RequestCacheRelease;
        let mut on_progress = |progress| send_gen_progress(&tx, index, progress);
        let Some(image) = generate(
            index,
            item,
            preview_sink_for(&tx, index),
            prompt_enhancement_event_sink_for(&tx, index),
            &mut on_progress,
        )?
        else {
            break;
        };
        stop_on_process_fault()?;
        if !send_scored_generated_image(&tx, index, image) {
            break;
        }
    }
    Ok(())
}

/// Drive ONE engine call that renders a whole native prompt batch (sc-25681): its progress rides
/// image 0's channel, then each returned image `k` (engine order — prompt-minor) is published as
/// image `k` on seed `seed + k`, the seed the engine drew its noise from, after its provenance
/// `facts`. A cancel or an engine failure inside the call returns before any image is sent, so a
/// partial batch is never published; a count that is not `expected` is a typed engine failure.
pub(super) fn drive_native_prompt_batch<F>(
    tx: tokio::sync::mpsc::Sender<GenEvent>,
    seed: i64,
    expected: usize,
    generate: F,
) -> WorkerResult<()>
where
    F: FnOnce(
        gen_core::PreviewSink,
        &mut dyn FnMut(Progress),
    ) -> WorkerResult<(Vec<(u32, u32, Vec<u8>)>, Option<JsonObject>)>,
{
    let _cache_release = RequestCacheRelease;
    let mut on_progress = |progress| send_gen_progress(&tx, 0, progress);
    let (images, facts) = generate(preview_sink_for(&tx, 0), &mut on_progress)?;
    if images.len() != expected {
        return Err(WorkerError::Engine(format!(
            "the prompt batch returned {} images, expected {expected}",
            images.len()
        )));
    }
    for (index, (width, height, pixels)) in images.into_iter().enumerate() {
        if let Some(facts) = facts.clone() {
            let _ = tx.blocking_send(GenEvent::ImageFacts { index, facts });
        }
        let image = (seed.wrapping_add(index as i64), width, height, pixels);
        stop_on_process_fault()?;
        if !send_generated_image(&tx, index, image) {
            break;
        }
    }
    Ok(())
}

/// Release MLX's freed-buffer cache between batch images so peak memory doesn't carry
/// forward across a `drive_gen_items` loop (sc-5567). `clear_cache()` returns only the
/// retained-for-reuse buffers to the OS — live arrays (the cached model weights) are not
/// touched — so the one-time reallocation cost on the next image is negligible against a
/// tens-of-seconds generation, and far cheaper than an OOM kill. No-op off macOS: the
/// Windows/CUDA candle lane shares this loop but has no `mlx_rs` dependency.
#[cfg(target_os = "macos")]
pub(super) fn release_gen_cache_between_items() {
    #[cfg(test)]
    TEST_MLX_CACHE_RELEASE_ATTEMPTS.with(|attempts| attempts.set(attempts.get() + 1));
    #[cfg(test)]
    if SUPPRESS_TEST_MLX_CACHE_RELEASE.with(std::cell::Cell::get) {
        return;
    }
    mlx_rs::memory::clear_cache();
}

#[cfg(all(test, target_os = "macos"))]
std::thread_local! {
    /// Headless unit-test escape hatch for drivers whose provider work is fully faked. The real
    /// allocator call hard-exits when no Metal device exists, so those tests suppress only this
    /// ancillary release while still exercising the exact production item loop. Hardware tests do
    /// not enter this scope and continue to verify the real `clear_cache` behavior.
    static SUPPRESS_TEST_MLX_CACHE_RELEASE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TEST_MLX_CACHE_RELEASE_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, target_os = "macos"))]
pub(super) fn without_mlx_cache_release_for_headless_test<T>(run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            SUPPRESS_TEST_MLX_CACHE_RELEASE.with(|suppressed| suppressed.set(self.0));
        }
    }

    let previous = SUPPRESS_TEST_MLX_CACHE_RELEASE.with(|suppressed| suppressed.replace(true));
    let _restore = Restore(previous);
    run()
}

#[cfg(not(target_os = "macos"))]
pub(super) fn release_gen_cache_between_items() {}

/// Always release allocator-cache buffers at the end of an item, including cancellation and error
/// exits. Provider scopes synchronize/release active graphs and windows first; this guard then
/// removes freed scratch so the next warm request observes an independent cache state.
struct RequestCacheRelease;

impl Drop for RequestCacheRelease {
    fn drop(&mut self) {
        if crate::owner_device_cleanup_allowed() {
            release_gen_cache_between_items();
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn typed_process_fault_skips_request_cache_release() {
    without_mlx_cache_release_for_headless_test(|| {
        TEST_MLX_CACHE_RELEASE_ATTEMPTS.with(|attempts| attempts.set(0));
        drop(RequestCacheRelease);
        assert_eq!(
            TEST_MLX_CACHE_RELEASE_ATTEMPTS.with(std::cell::Cell::get),
            1
        );

        let panic_result = std::panic::catch_unwind(|| {
            let _guard = RequestCacheRelease;
            panic!("owner panic");
        });
        assert!(panic_result.is_err());
        assert_eq!(
            TEST_MLX_CACHE_RELEASE_ATTEMPTS.with(std::cell::Cell::get),
            1
        );

        let fatal = crate::classify_engine_error(
            "generation failed",
            gen_core::Error::ProcessPoisoned("device lost".into()),
        );
        assert!(matches!(fatal, WorkerError::ProcessPoisoned(_)));
        drop(RequestCacheRelease);
        assert_eq!(
            TEST_MLX_CACHE_RELEASE_ATTEMPTS.with(std::cell::Cell::get),
            1
        );
    });
}

// Shared by the macOS MLX paths and the Windows/CUDA candle InstantID lane (sc-5491): both load a
// `!Send` engine on the blocking thread and stream per-item events back. `G` is the loaded model
// (MLX `Box<dyn Generator>` or candle `InstantId`) — created and consumed inside the one
// `spawn_blocking`, so it never needs to be `Send`.
#[cfg(native_lane)]
pub(super) fn start_gen_stream<G, L, D>(
    job_id: String,
    engine_id: &'static str,
    adapter_count: usize,
    load: L,
    drive: D,
) -> (
    CancelFlag,
    tokio::sync::mpsc::Receiver<GenEvent>,
    tokio::task::JoinHandle<WorkerResult<()>>,
)
where
    L: FnOnce() -> WorkerResult<G> + Send + 'static,
    D: FnOnce(G, tokio::sync::mpsc::Sender<GenEvent>, CancelFlag) -> WorkerResult<()>
        + Send
        + 'static,
{
    let cancel = CancelFlag::new();
    let (tx, rx) = tokio::sync::mpsc::channel::<GenEvent>(64);
    let blocking_cancel = cancel.clone();
    let blocking = crate::load_progress::spawn_blocking(move || -> WorkerResult<()> {
        emit_load_event(
            "image_pipeline_load_start",
            &job_id,
            engine_id,
            adapter_count,
        );
        let generator = load()?;
        emit_load_event(
            "image_pipeline_load_complete",
            &job_id,
            engine_id,
            adapter_count,
        );
        drive(generator, tx, blocking_cancel)
    });
    (cancel, rx, blocking)
}

/// Bespoke routes compile their source-bound plans in the owner command before loading weights.
/// The preparation closure receives the stream's actual cancellation flag.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn start_gen_stream_with_cancel<G, L, D>(
    job_id: String,
    engine_id: &'static str,
    adapter_count: usize,
    load: L,
    drive: D,
) -> (
    CancelFlag,
    tokio::sync::mpsc::Receiver<GenEvent>,
    tokio::task::JoinHandle<WorkerResult<()>>,
)
where
    L: FnOnce(&CancelFlag) -> WorkerResult<G> + Send + 'static,
    D: FnOnce(G, tokio::sync::mpsc::Sender<GenEvent>, CancelFlag) -> WorkerResult<()>
        + Send
        + 'static,
{
    let cancel = CancelFlag::new();
    let (tx, rx) = tokio::sync::mpsc::channel::<GenEvent>(64);
    let blocking_cancel = cancel.clone();
    let blocking = crate::load_progress::spawn_blocking(move || -> WorkerResult<()> {
        emit_load_event(
            "image_pipeline_load_start",
            &job_id,
            engine_id,
            adapter_count,
        );
        let generator = load(&blocking_cancel)?;
        emit_load_event(
            "image_pipeline_load_complete",
            &job_id,
            engine_id,
            adapter_count,
        );
        drive(generator, tx, blocking_cancel)
    });
    (cancel, rx, blocking)
}

pub(super) fn start_cached_gen_stream<D>(
    job_id: String,
    engine_id: &'static str,
    adapter_count: usize,
    spec: LoadSpec,
    load_error_context: String,
    drive: D,
) -> (
    CancelFlag,
    tokio::sync::mpsc::Receiver<GenEvent>,
    tokio::task::JoinHandle<WorkerResult<()>>,
)
where
    D: FnOnce(&dyn Generator, tokio::sync::mpsc::Sender<GenEvent>, CancelFlag) -> WorkerResult<()>
        + Send
        + 'static,
{
    start_cached_gen_stream_with_request_state(
        job_id,
        engine_id,
        adapter_count,
        spec,
        load_error_context,
        move |generator,
              _cache_state,
              _loaded_policy,
              warm_policy: crate::execution_planner::WarmPolicyProposal,
              _external_committed_bytes,
              tx,
              cancel| {
            // `start_cached_gen_stream` exposes only the generator, so this route has no
            // request-scoped memory block a policy switch could act through. Decline truthfully.
            warm_policy
                .decline(crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory);
            drive(generator, tx, cancel)
        },
    )
}

/// The reclaimable-byte estimate and the gate that consumes resident-entry credit for one cold load.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) struct ColdLoadAdmission<A> {
    incoming_reclaimable_weight_bytes: u64,
    admit: A,
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
impl<A> ColdLoadAdmission<A> {
    pub(super) fn new(incoming_reclaimable_weight_bytes: u64, admit: A) -> Self {
        Self {
            incoming_reclaimable_weight_bytes,
            admit,
        }
    }
}

/// Cached stream whose pre-load admission belongs to the cache miss rather than the route preamble.
/// The admission closure is invoked by the cache loader only for a cold/different-key load; an exact
/// warm hit goes straight to `drive` without re-gating or evicting itself.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn start_cached_gen_stream_after_cold_admission<A, D>(
    job_id: String,
    engine_id: &'static str,
    adapter_count: usize,
    spec: LoadSpec,
    load_error_context: String,
    cold_admission: ColdLoadAdmission<A>,
    drive: D,
) -> (
    CancelFlag,
    tokio::sync::mpsc::Receiver<GenEvent>,
    tokio::task::JoinHandle<WorkerResult<()>>,
)
where
    A: FnOnce(u64) -> WorkerResult<()> + Send + 'static,
    D: FnOnce(&dyn Generator, tokio::sync::mpsc::Sender<GenEvent>, CancelFlag) -> WorkerResult<()>
        + Send
        + 'static,
{
    start_cached_gen_stream_after_cold_admission_with_placement(
        job_id,
        engine_id,
        adapter_count,
        spec,
        load_error_context,
        cold_admission,
        move |generator, _, _, tx, cancel| drive(generator, tx, cancel),
    )
}

/// The same cached cold-admission transaction, exposing the generator's loaded placement to a
/// planned render.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn start_cached_gen_stream_after_cold_admission_with_placement<A, D>(
    job_id: String,
    engine_id: &'static str,
    adapter_count: usize,
    spec: LoadSpec,
    load_error_context: String,
    cold_admission: ColdLoadAdmission<A>,
    drive: D,
) -> (
    CancelFlag,
    tokio::sync::mpsc::Receiver<GenEvent>,
    tokio::task::JoinHandle<WorkerResult<()>>,
)
where
    A: FnOnce(u64) -> WorkerResult<()> + Send + 'static,
    D: FnOnce(
            &dyn Generator,
            gen_core::MemoryCacheState,
            crate::generator_cache::ExecutionPolicy,
            tokio::sync::mpsc::Sender<GenEvent>,
            CancelFlag,
        ) -> WorkerResult<()>
        + Send
        + 'static,
{
    start_cached_gen_stream_after_cold_admission_with_placement_using(
        job_id,
        engine_id,
        adapter_count,
        spec,
        load_error_context,
        cold_admission,
        crate::inference_runtime::load,
        drive,
    )
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
// Keep the ordinary stream arguments together; this seam adds only its loader factory.
#[allow(clippy::too_many_arguments)]
pub(super) fn start_cached_gen_stream_after_cold_admission_with_placement_using<A, D>(
    job_id: String,
    engine_id: &'static str,
    adapter_count: usize,
    spec: LoadSpec,
    load_error_context: String,
    cold_admission: ColdLoadAdmission<A>,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    drive: D,
) -> (
    CancelFlag,
    tokio::sync::mpsc::Receiver<GenEvent>,
    tokio::task::JoinHandle<WorkerResult<()>>,
)
where
    A: FnOnce(u64) -> WorkerResult<()> + Send + 'static,
    D: FnOnce(
            &dyn Generator,
            gen_core::MemoryCacheState,
            crate::generator_cache::ExecutionPolicy,
            tokio::sync::mpsc::Sender<GenEvent>,
            CancelFlag,
        ) -> WorkerResult<()>
        + Send
        + 'static,
{
    let ColdLoadAdmission {
        incoming_reclaimable_weight_bytes,
        admit: cold_admission,
    } = cold_admission;
    let cancel = CancelFlag::new();
    let (tx, rx) = tokio::sync::mpsc::channel::<GenEvent>(64);
    let blocking_cancel = cancel.clone();
    let blocking = crate::load_progress::spawn(async move {
        emit_load_event(
            "image_pipeline_load_start",
            &job_id,
            engine_id,
            adapter_count,
        );
        crate::generator_cache::with_cached_generator_for_request_after_cold_admission(
            engine_id,
            spec,
            load_error_context,
            incoming_reclaimable_weight_bytes,
            cold_admission,
            load_generator,
            move |generator,
                  cache_state,
                  loaded_policy,
                  warm_policy: crate::execution_planner::WarmPolicyProposal,
                  _external_committed_bytes,
                  _provider_resident_bytes| {
                warm_policy.decline(
                    crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory,
                );
                emit_load_event(
                    "image_pipeline_load_complete",
                    &job_id,
                    engine_id,
                    adapter_count,
                );
                drive(generator, cache_state, loaded_policy, tx, blocking_cancel)
            },
        )
        .await
    });
    (cancel, rx, blocking)
}

/// Cached stream seam that exposes cold/warm state, the LOADED execution policy, and this request's
/// vetted [`crate::execution_planner::WarmPolicyProposal`] to the callback. Geometry and request
/// strategy remain absent from the generator load identity.
///
/// The two policy slots have different jobs and must not be swapped: `loaded_policy` is what the
/// resident weights actually are, so it is the ADMISSION input; the proposal carries this request's
/// own policy intent after vetting, and the callback owes it exactly one settlement — thread it into
/// `mlx_fit_gate::evaluate_request` (which floors the memory ladder with it and reports what the
/// selection did) or `decline` it. It is `#[must_use]`, so forgetting is a compiler warning.
pub(super) fn start_cached_gen_stream_with_request_state<D>(
    job_id: String,
    engine_id: &'static str,
    adapter_count: usize,
    spec: LoadSpec,
    load_error_context: String,
    drive: D,
) -> (
    CancelFlag,
    tokio::sync::mpsc::Receiver<GenEvent>,
    tokio::task::JoinHandle<WorkerResult<()>>,
)
where
    D: FnOnce(
            &dyn Generator,
            gen_core::MemoryCacheState,
            crate::generator_cache::ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            tokio::sync::mpsc::Sender<GenEvent>,
            CancelFlag,
        ) -> WorkerResult<()>
        + Send
        + 'static,
{
    start_cached_gen_stream_with_request_state_using(
        job_id,
        engine_id,
        adapter_count,
        spec,
        load_error_context,
        crate::inference_runtime::load,
        drive,
    )
}

/// [`start_cached_gen_stream_with_request_state`] with the generator loader supplied by the caller
/// — the `_using` loader-injection seam (`generator_cache::with_cached_generator_for_request_using`)
/// lifted to the image stream, so a test can drive a whole image job arm (`generate_stream_using`)
/// against a stub `Generator` with no tensor backend or weights. Production passes
/// `crate::inference_runtime::load` through the plain name.
pub(super) fn start_cached_gen_stream_with_request_state_using<D>(
    job_id: String,
    engine_id: &'static str,
    adapter_count: usize,
    spec: LoadSpec,
    load_error_context: String,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    drive: D,
) -> (
    CancelFlag,
    tokio::sync::mpsc::Receiver<GenEvent>,
    tokio::task::JoinHandle<WorkerResult<()>>,
)
where
    D: FnOnce(
            &dyn Generator,
            gen_core::MemoryCacheState,
            crate::generator_cache::ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            tokio::sync::mpsc::Sender<GenEvent>,
            CancelFlag,
        ) -> WorkerResult<()>
        + Send
        + 'static,
{
    start_cached_gen_stream_with_request_state_using_owned(
        job_id,
        engine_id,
        adapter_count,
        spec,
        load_error_context,
        CachedGeneratorFactory {
            cache: crate::generator_cache::GeneratorCacheHandle::global(),
            load: load_generator,
        },
        move |generator, state, policy, warm, external, _owned, tx, cancel| {
            drive(generator, state, policy, warm, external, tx, cancel)
        },
    )
}

/// The cache owner and loader form one private dependency for the existing stream transaction.
pub(super) struct CachedGeneratorFactory<L> {
    pub(super) cache: crate::generator_cache::GeneratorCacheHandle,
    pub(super) load: L,
}

#[cfg(native_lane)]
pub(super) type PreparedRenderPlans = Box<
    dyn FnOnce(&gen_core::CancelFlag) -> WorkerResult<Vec<super::render::PreparedRender>> + Send,
>;

#[allow(clippy::too_many_arguments)]
pub(super) fn start_cached_gen_stream_with_request_state_using_prepared<P, D>(
    job_id: String,
    engine_id: &'static str,
    adapter_count: usize,
    spec: LoadSpec,
    load_error_context: String,
    prepare: impl FnOnce(&CancelFlag) -> WorkerResult<P> + Send + 'static,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    drive: D,
) -> (
    CancelFlag,
    tokio::sync::mpsc::Receiver<GenEvent>,
    tokio::task::JoinHandle<WorkerResult<()>>,
)
where
    P: 'static,
    D: FnOnce(
            &dyn Generator,
            gen_core::MemoryCacheState,
            crate::generator_cache::ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            u64,
            P,
            tokio::sync::mpsc::Sender<GenEvent>,
            CancelFlag,
        ) -> WorkerResult<()>
        + Send
        + 'static,
{
    start_cached_gen_stream_with_request_state_using_owned_prepared(
        job_id,
        engine_id,
        adapter_count,
        spec,
        load_error_context,
        CachedGeneratorFactory {
            cache: crate::generator_cache::GeneratorCacheHandle::global(),
            load: load_generator,
        },
        prepare,
        move |generator, state, policy, warm, external, resident, prepared, tx, cancel| {
            drive(
                generator, state, policy, warm, external, resident, prepared, tx, cancel,
            )
        },
    )
}

pub(super) fn start_cached_gen_stream_with_request_state_using_owned<D, L>(
    job_id: String,
    engine_id: &'static str,
    adapter_count: usize,
    spec: LoadSpec,
    load_error_context: String,
    factory: CachedGeneratorFactory<L>,
    drive: D,
) -> (
    CancelFlag,
    tokio::sync::mpsc::Receiver<GenEvent>,
    tokio::task::JoinHandle<WorkerResult<()>>,
)
where
    L: FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>> + Send + 'static,
    D: FnOnce(
            &dyn Generator,
            gen_core::MemoryCacheState,
            crate::generator_cache::ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            u64,
            tokio::sync::mpsc::Sender<GenEvent>,
            CancelFlag,
        ) -> WorkerResult<()>
        + Send
        + 'static,
{
    start_cached_gen_stream_with_request_state_using_owned_prepared(
        job_id,
        engine_id,
        adapter_count,
        spec,
        load_error_context,
        factory,
        |_| Ok(()),
        move |generator, state, policy, warm, external, resident, (), tx, cancel| {
            drive(
                generator, state, policy, warm, external, resident, tx, cancel,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn start_cached_gen_stream_with_request_state_using_owned_prepared<P, D, L>(
    job_id: String,
    engine_id: &'static str,
    adapter_count: usize,
    spec: LoadSpec,
    load_error_context: String,
    factory: CachedGeneratorFactory<L>,
    prepare: impl FnOnce(&CancelFlag) -> WorkerResult<P> + Send + 'static,
    drive: D,
) -> (
    CancelFlag,
    tokio::sync::mpsc::Receiver<GenEvent>,
    tokio::task::JoinHandle<WorkerResult<()>>,
)
where
    P: 'static,
    L: FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>> + Send + 'static,
    D: FnOnce(
            &dyn Generator,
            gen_core::MemoryCacheState,
            crate::generator_cache::ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            u64,
            P,
            tokio::sync::mpsc::Sender<GenEvent>,
            CancelFlag,
        ) -> WorkerResult<()>
        + Send
        + 'static,
{
    let cancel = CancelFlag::new();
    let prepare_cancel = cancel.clone();
    let prepare_job_id = job_id.clone();
    let drive_job_id = job_id.clone();
    let (tx, rx) = tokio::sync::mpsc::channel::<GenEvent>(64);
    let blocking_cancel = cancel.clone();
    let blocking = crate::load_progress::spawn(async move {
        emit_load_event(
            "image_pipeline_load_start",
            &job_id,
            engine_id,
            adapter_count,
        );
        crate::generator_cache::with_cached_generator_for_request_using_cache_prepared(
            factory.cache,
            engine_id,
            spec,
            load_error_context,
            move || {
                trace_flux_owner(&prepare_job_id, engine_id, "prepare_begin");
                let result = (|| {
                    if prepare_cancel.is_cancelled() {
                        return Err(crate::WorkerError::Canceled(
                            "Image generation canceled before owner preparation.".to_owned(),
                        ));
                    }
                    let prepared = prepare(&prepare_cancel)?;
                    if prepare_cancel.is_cancelled() {
                        return Err(crate::WorkerError::Canceled(
                            "Image generation canceled before generator load.".to_owned(),
                        ));
                    }
                    Ok(prepared)
                })();
                trace_flux_owner(
                    &prepare_job_id,
                    engine_id,
                    if result.is_ok() {
                        "prepare_end"
                    } else {
                        "prepare_failed"
                    },
                );
                result
            },
            factory.load,
            move |generator,
                  cache_state,
                  loaded_policy,
                  warm_policy,
                  external_committed_bytes,
                  provider_resident_bytes,
                  prepared| {
                trace_flux_owner(&drive_job_id, engine_id, "drive_begin");
                emit_load_event(
                    "image_pipeline_load_complete",
                    &job_id,
                    engine_id,
                    adapter_count,
                );
                let result = drive(
                    generator,
                    cache_state,
                    loaded_policy,
                    warm_policy,
                    external_committed_bytes,
                    provider_resident_bytes,
                    prepared,
                    tx,
                    blocking_cancel,
                );
                trace_flux_owner(
                    &drive_job_id,
                    engine_id,
                    if result.is_ok() {
                        "drive_end"
                    } else {
                        "drive_failed"
                    },
                );
                result
            },
        )
        .await
    });
    (cancel, rx, blocking)
}

/// True when this job can run real in-process inference: the model is a linked,
/// engine-backed family and its weights resolve locally.
/// Fail-loud gate for the stub fallback (sc-4176): Some(message) when the
/// requested model id is a known MLX engine model but its weights snapshot
/// can't be resolved (partially deleted HF cache, stale refs, missing
/// modelPath). None when the model isn't engine-backed (the stub is its
/// intended path) or the weights resolve. MLX-only (uses `mlx_model` + the macOS
/// `resolve_weights_dir`); the candle lane's narrower twin is `candle_weights_gap`
/// (base.rs, sc-20529), which covers the unconverted convert-at-install class only —
/// candle has no general tier-completeness probe to mirror the arm above.
#[cfg(target_os = "macos")]
pub(crate) fn mlx_weights_gap(request: &ImageRequest, settings: &Settings) -> Option<String> {
    let model = mlx_model(&request.model)?;
    match resolve_weights_dir(request, settings) {
        Ok(Some(dir)) => {
            // The resolvers fall back to a COMPLETE sibling tier whenever one exists (sc-12279
            // generalized), so reaching here with an incomplete `dir` means NO complete tier is
            // installed for this model — the load would die mid-generation on the first missing file.
            // Turn that into an actionable pre-flight message naming the tier, directing the user to
            // Model Manager or to pick an installed tier, instead of a raw "No such file or directory".
            if !resolved_tier_is_complete(request, &dir) {
                let tier = dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("selected");
                return Some(format!(
                    "{}: the '{tier}' quant tier isn't fully installed on this machine (some weight \
                     files are missing). Re-download or repair it in Model Manager, or pick a tier \
                     you have already installed from the studio's Quant tier menu, then retry.",
                    request.model,
                ));
            }
            return None;
        }
        Err(error) => return Some(error.to_string()),
        Ok(None) => {}
    }
    Some(format!(
        "{}: MLX weights not found or incomplete (Hugging Face repo {}). \
         Re-download the model in Model Manager, then retry.",
        request.model,
        model_repo(request, &model),
    ))
}

#[cfg(test)]
#[path = "tests/stream_tests.rs"]
mod tests;
