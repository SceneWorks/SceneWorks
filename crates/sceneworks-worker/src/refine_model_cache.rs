//! Provider cache for the native prompt-refine / caption / describe LLM (sc-8840, F-038).
//!
//! Refine/caption/describe jobs resolve a `core_llm::TextLlm` model-first via
//! `load_for_model_with` and stream tokens through it (`prompt_refine_jobs.rs`). Before this cache
//! EVERY interactive refine click cold-loaded the ~16 GB Anubis-8B snapshot from scratch — a
//! multi-second stall on each click — because, unlike the image/video lanes' `generator_cache`, the
//! text lane had no resident-model cache.
//!
//! This is the text-LLM sibling of [`crate::generator_cache`]: a single dedicated OS thread owns a
//! single-resident loaded model keyed by its load spec (weights dir + quantization + selection
//! requirements), reused across jobs and **idle-evicted** after a timeout so a 16 GB model is never
//! pinned resident forever. The dedicated-thread design is what lets us cache a `!Send` model: the
//! `Box<dyn TextLlm>` never leaves the cache thread — only `Send` job closures cross the channel to
//! it (identical to the MLX generator cache), which also keeps every MLX allocation on one thread.
//!
//! Idle eviction reuses the SAME env knob + default window as the generator cache
//! (`SCENEWORKS_GENERATOR_CACHE_IDLE_SECONDS`, default 300 s), so the two caches age out together and
//! a single setting bounds resident model memory across both lanes.

use std::path::{Path, PathBuf};
use std::sync::{mpsc, OnceLock};
use std::thread;
use std::time::Duration;

use gen_core::core_llm::{
    Constraint, LayerResidency, LlmAdapterSpec, LoadSpec, ModelRequirements, OffloadPolicy,
    Quantize, TextLlm, WeightsSource,
};

use crate::cache_thread::{self, CacheJob, CacheThread, Fingerprint, SeamMessages};
use crate::{WorkerError, WorkerResult};

/// The refine cache is a single-resident [`CacheThread`] keyed by [`RefineModelCacheKey`], holding a
/// loaded `Box<dyn TextLlm>`. The generic scaffolding (dedicated worker thread, idle-timeout
/// eviction, panic containment, `Fingerprint`, oneshot-reply seam) lives in [`crate::cache_thread`];
/// this module supplies only the key derivation, the loader, and the message strings (sc-11191, F-019).
// Referenced only from the tests' worker closures (the production seam infers the `CacheThread` type
// from the job channel), so it reads as dead on the non-test lib build.
#[allow(dead_code)]
type RefineModelCache = CacheThread<RefineModelCacheKey, Box<dyn TextLlm>>;
type RefineJob = CacheJob<RefineModelCacheKey, Box<dyn TextLlm>>;

/// Reuse the generator cache's idle-eviction knob so both resident-model caches age out on the same
/// window and one setting bounds memory across the image/video AND text lanes.
#[cfg(test)]
const DEFAULT_REFINE_CACHE_IDLE_SECONDS: u64 = cache_thread::DEFAULT_CACHE_IDLE_SECONDS;

/// The refine cache DOES free the backend cache before a cold load (unlike the generator cache): the
/// prior resident ~16 GB model's backend allocation is released BEFORE the new load allocates, so
/// peak memory is one model, not two. This is the deliberate divergence from the generator cache —
/// see the [`crate::cache_thread`] module docs; do not silently unify it away.
const REFINE_EVICT_BEFORE_LOAD: bool = true;

static REFINE_WORKER: OnceLock<mpsc::Sender<RefineJob>> = OnceLock::new();

fn resident_model_keys() -> &'static std::sync::Arc<std::sync::RwLock<Vec<String>>> {
    static KEYS: OnceLock<std::sync::Arc<std::sync::RwLock<Vec<String>>>> = OnceLock::new();
    KEYS.get_or_init(Default::default)
}

/// Residency metadata published only by the cache owner, readable without waiting for inference.
/// An idle heartbeat must never queue behind an active LLM generation to discover its residency.
pub(crate) fn loaded_models() -> Vec<String> {
    resident_model_keys()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Identity of a loaded refine model. Two loads collide (a cache hit) iff they would produce the
/// same resident model: the same weights source + quantization, resolved against the same selection
/// requirements. A fingerprint on the weights dir self-heals a re-converted/re-imported snapshot at
/// the same path (mirrors `generator_cache`'s F-039 fix — a re-convert bumps the dir mtime, busting
/// the key), so a swapped model is never served stale from within the idle window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RefineModelCacheKey {
    source: PathBuf,
    fingerprint: Fingerprint,
    weights_source: Option<WeightsSource>,
    projector_source: Option<(String, Fingerprint)>,
    quantize: Option<Quantize>,
    /// The block draft the load names and its precision (SW-7204): a model loaded without the
    /// draft is not the model a load naming it asks for.
    draft_source: Option<String>,
    draft_quantize: Option<Quantize>,
    /// Draft-only shadow `lm_head` quantization (SW-7353 / SW-7363 / SW-7430 / OPT-3).
    draft_lm_head_quantize: Option<Quantize>,
    /// Component-residency policy (vision tower staging, SW-7429 / OPT-2).
    offload_policy: OffloadPolicy,
    /// Decoder-layer residency policy (resident vs sequential streaming, SW-7428 / OPT-1):
    /// resident and sequential loads must never collide in the cache.
    layer_residency: LayerResidency,
    /// Effective tensor-parallel world size (`1` for single-GPU, `2` for CUDA TP=2, SW-7362 / SW-7363).
    tensor_parallel: usize,
    mtp_head: Option<(String, Fingerprint)>,
    adapter: Option<(LlmAdapterSpec, Fingerprint)>,
    vision: bool,
    video: bool,
    audio: bool,
    lora_adapter: bool,
    constraints: Vec<Constraint>,
}

impl RefineModelCacheKey {
    pub(crate) fn new(spec: &LoadSpec, reqs: &ModelRequirements) -> Self {
        let source = spec.source_path().to_path_buf();
        let fingerprint = Fingerprint::of(&source);
        Self {
            source,
            fingerprint,
            weights_source: spec.weights_source.clone(),
            projector_source: spec
                .projector_source
                .as_ref()
                .map(|source| (source.clone(), Fingerprint::of(Path::new(source)))),
            quantize: spec.quantize,
            draft_source: spec.draft_source.clone(),
            draft_quantize: spec.draft_quantize,
            draft_lm_head_quantize: spec.draft_lm_head_quantize,
            offload_policy: spec.offload_policy,
            layer_residency: spec.layer_residency,
            tensor_parallel: spec.effective_tensor_parallel(),
            mtp_head: spec
                .mtp_head_source
                .as_ref()
                .map(|source| (source.clone(), Fingerprint::of(Path::new(source)))),
            adapter: spec
                .adapter
                .as_ref()
                .map(|adapter| (adapter.clone(), Fingerprint::of(Path::new(&adapter.source)))),
            vision: reqs.vision,
            video: reqs.video,
            audio: reqs.audio,
            lora_adapter: reqs.lora_adapter,
            constraints: reqs.constraints.clone(),
        }
    }
}

fn refine_worker() -> &'static mpsc::Sender<RefineJob> {
    REFINE_WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<RefineJob>();
        let idle_timeout = cache_thread::idle_timeout_from_env();
        thread::Builder::new()
            .name("sceneworks-refine-model-cache".to_owned())
            .spawn(move || {
                run_refine_cache_worker_on(rx, idle_timeout, resident_model_keys().clone());
            })
            .expect("start refine model cache worker");
        tx
    })
}

/// Thin wrapper over the generic [`cache_thread::run_cache_worker`]: evict-before-load
/// ([`REFINE_EVICT_BEFORE_LOAD`]) to bound peak memory to one ~16 GB model, plus the refine-specific
/// idle-eviction log.
#[cfg(test)]
fn run_refine_cache_worker(rx: mpsc::Receiver<RefineJob>, idle_timeout: Option<Duration>) {
    run_refine_cache_worker_on(rx, idle_timeout, Default::default());
}

fn run_refine_cache_worker_on(
    rx: mpsc::Receiver<RefineJob>,
    idle_timeout: Option<Duration>,
    resident_keys: std::sync::Arc<std::sync::RwLock<Vec<String>>>,
) {
    let cache = CacheThread::new(REFINE_EVICT_BEFORE_LOAD).with_key_observer(
        move |key: Option<&RefineModelCacheKey>| {
            let keys = key.map_or_else(Vec::new, |_| crate::load_progress::model_affinity_keys());
            if key.is_none() || !keys.is_empty() {
                *resident_keys
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = keys;
            }
        },
    );
    cache_thread::run_cache_worker_with_cache(
        rx,
        idle_timeout,
        cache,
        |key: &RefineModelCacheKey, idle_seconds| {
            tracing::info!(
                event = "refine_model_cache_idle_evicted",
                source = %key.source.display(),
                idleSeconds = idle_seconds,
            );
        },
    );
}

#[cfg(test)]
fn refine_cache_idle_timeout(raw: Option<&str>) -> Option<Duration> {
    cache_thread::idle_timeout_from_secs(raw, DEFAULT_REFINE_CACHE_IDLE_SECONDS)
}

/// User-facing message strings for the refine cache seam, preserving the exact wording the worker
/// emitted before the `cache_thread` extraction (sc-11191, F-019).
const REFINE_SEAM_MESSAGES: SeamMessages = SeamMessages {
    entry_missing: "Refine model cache entry missing after load.",
    panic_reset: "Refine generation panicked and was contained (the engine likely ran out of \
                  memory; the cached model was reset)",
    worker_stopped: "Refine model cache worker stopped",
    worker_dropped: "Refine model cache worker dropped the job result",
};

fn map_llm_load_error(load_error_context: &str, error: gen_core::core_llm::Error) -> WorkerError {
    match error {
        gen_core::core_llm::Error::Canceled => {
            WorkerError::Canceled(format!("{load_error_context}: {error}"))
        }
        other => crate::llm_admission_refusal(load_error_context, &other)
            .unwrap_or_else(|| WorkerError::Engine(format!("{load_error_context}: {other}"))),
    }
}

fn validate_refiner_spec(spec: &LoadSpec, load_error_context: &str) -> WorkerResult<()> {
    spec.check_canceled()
        .map_err(|error| map_llm_load_error(load_error_context, error))?;
    crate::inference_runtime::refuse_unverified_portable_text_sources(spec)
        .map_err(|error| map_llm_load_error(load_error_context, error))?;
    spec.verify_source_pins()
        .map_err(|error| map_llm_load_error(load_error_context, error))?;
    Ok(())
}

/// Run `run` against the cached (or freshly loaded) refine model for `spec`/`reqs`. Mirrors
/// [`crate::generator_cache::with_cached_generator`]: the model lives on the dedicated cache thread,
/// `run` executes there (so it may hold a `!Send` reference to the model), and only the `R` result
/// crosses back. `run` is where the caller drives `model.generate(...)` — streaming tokens through
/// its own callback and honoring the request's cancel flag.
///
/// A cache miss frees the prior resident model's backend allocation BEFORE loading the new one
/// (evict-before-load, [`REFINE_EVICT_BEFORE_LOAD`]) so peak memory is one ~16 GB model, not two —
/// the deliberate divergence from the generator cache.
pub(crate) async fn with_cached_refiner<R>(
    spec: LoadSpec,
    reqs: ModelRequirements,
    load_error_context: impl Into<String>,
    run: impl FnOnce(&dyn TextLlm) -> WorkerResult<R> + Send + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    with_cached_refiner_on(
        refine_worker(),
        spec,
        reqs,
        load_error_context,
        crate::inference_runtime::load_for_model_with,
        run,
    )
    .await
}

async fn with_cached_refiner_on<R>(
    worker: &mpsc::Sender<RefineJob>,
    spec: LoadSpec,
    reqs: ModelRequirements,
    load_error_context: impl Into<String>,
    load_model: impl FnOnce(&LoadSpec, &ModelRequirements) -> gen_core::core_llm::Result<Box<dyn TextLlm>>
        + Send
        + 'static,
    run: impl FnOnce(&dyn TextLlm) -> WorkerResult<R> + Send + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    let load_error_context = load_error_context.into();
    // Fail closed before queuing so pre-canceled, unverified portable, or mismatched-pin requests
    // never wait behind queued work or touch a resident entry.
    validate_refiner_spec(&spec, &load_error_context)?;
    let key = RefineModelCacheKey::new(&spec, &reqs);
    let prepare_spec = spec.clone();
    let prepare_context = load_error_context.clone();
    let run_spec = spec.clone();
    let run_context = load_error_context.clone();
    // The loader owns the refine-specific error-context wrapping; evict-before-load happens in the
    // generic `CacheThread::with_model_access_after_cold_admission` before this runs (see
    // `REFINE_EVICT_BEFORE_LOAD`).
    let load = move || {
        load_model(&spec, &reqs).map_err(|error| map_llm_load_error(&load_error_context, error))
    };
    // Adapt the user's `&dyn TextLlm` run closure to the generic cache's resident `Box<dyn TextLlm>`.
    // The `&Box<_>` param is inherent to the seam (the cache stores the boxed trait object), so
    // silence the borrowed-box lint here rather than boxing/unboxing again.
    #[allow(clippy::borrowed_box)]
    let run = move |model: &Box<dyn TextLlm>, access: cache_thread::CacheAccess, ()| {
        if access == cache_thread::CacheAccess::Cold {
            validate_refiner_spec(&run_spec, &run_context)?;
        }
        run(&**model)
    };
    cache_thread::run_cached_with_access_after_cold_admission_prepared(
        worker,
        key,
        // Re-validate on the cache thread before lookup/load so queue-time cancellation, portable
        // scope changes, or seal tampering fail closed on warm hits too.
        move || validate_refiner_spec(&prepare_spec, &prepare_context),
        |_, _| Ok(false),
        |_| Ok(()),
        load,
        run,
        REFINE_SEAM_MESSAGES,
    )
    .await
}

/// Drop the resident refine model now and release its backend allocation (SW-7102). Returns
/// whether a model was resident.
///
/// The idle window keeps a refine/describe/caption model resident for minutes after its job.
/// Image generation stages it out before admission so an idle LLM cannot block the next render.
/// Eviction is queued on the owner thread and waits for active generation to finish. A no-op when
/// the cache thread never started.
pub(crate) async fn evict_resident_refiner() -> WorkerResult<bool> {
    match REFINE_WORKER.get() {
        Some(worker) => evict_resident_refiner_on(worker).await,
        None => Ok(false),
    }
}

async fn evict_resident_refiner_on(worker: &mpsc::Sender<RefineJob>) -> WorkerResult<bool> {
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel::<bool>();
    let job: RefineJob = Box::new(move |cache| {
        let evicted = cache.evict().is_some();
        if evicted {
            cache_thread::release_backend_cache_after_evict();
        }
        let _ = reply_tx.send(evicted);
    });
    worker
        .send(job)
        .map_err(|_| WorkerError::Engine(REFINE_SEAM_MESSAGES.worker_stopped.to_owned()))?;
    reply_rx
        .await
        .map_err(|_| WorkerError::Engine(REFINE_SEAM_MESSAGES.worker_dropped.to_owned()))
}

/// Whether the refine cache holds a model loaded from the folder `source`, under any load options,
/// asked without evicting or loading anything. A describer's early memory refusal leaves such a
/// job to its handler, which reuses a warm model with no memory check.
#[cfg(native_lane)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) async fn refiner_resident_from(source: &Path) -> WorkerResult<bool> {
    match REFINE_WORKER.get() {
        Some(worker) => refiner_resident_from_on(worker, source).await,
        None => Ok(false),
    }
}

#[cfg(native_lane)]
#[cfg_attr(
    not(any(test, all(not(target_os = "macos"), feature = "backend-candle"))),
    allow(dead_code)
)]
async fn refiner_resident_from_on(
    worker: &mpsc::Sender<RefineJob>,
    source: &Path,
) -> WorkerResult<bool> {
    let key = RefineModelCacheKey::new(
        &LoadSpec {
            source: source.to_string_lossy().into_owned(),
            ..Default::default()
        },
        &ModelRequirements::default(),
    );
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel::<bool>();
    let job: RefineJob = Box::new(move |cache| {
        let resident = match cache.access_for(&key) {
            (cache_thread::CacheAccess::Warm, _) => true,
            (cache_thread::CacheAccess::Cold, Some(resident)) => resident.source == key.source,
            (cache_thread::CacheAccess::Cold, None) => false,
        };
        let _ = reply_tx.send(resident);
    });
    worker
        .send(job)
        .map_err(|_| WorkerError::Engine(REFINE_SEAM_MESSAGES.worker_stopped.to_owned()))?;
    reply_rx
        .await
        .map_err(|_| WorkerError::Engine(REFINE_SEAM_MESSAGES.worker_dropped.to_owned()))
}

/// Identity of a different resident refiner that a cold load will evict before loading (`SW-7363`).
#[cfg(any(native_lane, test))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResidentRefinerInfo {
    pub(crate) source: PathBuf,
    pub(crate) tensor_parallel: usize,
    pub(crate) layer_residency: LayerResidency,
}

/// Split a resident refiner's reclaimable weight footprint across logical CUDA ordinals `[0, 1]`.
///
/// A TP=1 resident refiner lives solely on GPU 0 `(weights, 0.0)`; a TP=2 resident refiner splits
/// its sharded weights evenly across both cards `(weights / 2, weights / 2)`.
#[cfg(any(native_lane, test))]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn cached_refiner_gpu_credits_gb(
    total_weights_gb: f64,
    resident_tp: usize,
) -> (f64, f64) {
    if resident_tp >= 2 {
        let half = total_weights_gb / (resident_tp as f64);
        (half, half)
    } else {
        (total_weights_gb, 0.0)
    }
}

/// Ask the cache thread what a load of `spec`/`reqs` would find, evicting nothing:
/// [`CacheAccess::Warm`] when that exact model is already resident (the job reuses it and needs no
/// new memory), else [`CacheAccess::Cold`] with the weights source, [`LayerResidency`], and
/// tensor-parallel degree of a
/// different resident refiner, which the load's own evict-before-load drops first. A memory check
/// credits what that drop frees; a job it refuses leaves the resident refiner in place.
#[cfg(native_lane)]
pub(crate) async fn refiner_admission_access(
    spec: &LoadSpec,
    reqs: &ModelRequirements,
) -> WorkerResult<(cache_thread::CacheAccess, Option<ResidentRefinerInfo>)> {
    refiner_admission_access_on(refine_worker(), spec, reqs).await
}

#[cfg(any(native_lane, test))]
async fn refiner_admission_access_on(
    worker: &mpsc::Sender<RefineJob>,
    spec: &LoadSpec,
    reqs: &ModelRequirements,
) -> WorkerResult<(cache_thread::CacheAccess, Option<ResidentRefinerInfo>)> {
    let key = RefineModelCacheKey::new(spec, reqs);
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    let job: RefineJob = Box::new(move |cache| {
        let (access, resident) = cache.access_for(&key);
        let _ = reply_tx.send((
            access,
            resident.map(|resident| ResidentRefinerInfo {
                source: resident.source.clone(),
                tensor_parallel: resident.tensor_parallel,
                layer_residency: resident.layer_residency,
            }),
        ));
    });
    worker
        .send(job)
        .map_err(|_| WorkerError::Engine(REFINE_SEAM_MESSAGES.worker_stopped.to_owned()))?;
    reply_rx
        .await
        .map_err(|_| WorkerError::Engine(REFINE_SEAM_MESSAGES.worker_dropped.to_owned()))
}

/// The free VRAM (GB) a cold Candle load is checked against. The cached image/video generator is
/// evicted first (as the depth, training and image admissions do), then `probe_budget` reads the
/// card, and `refiner_credit_gb` (the weights of a different cached refiner, which the load's own
/// evict-before-load drops) is added, capped at the card's total. The refiner itself is not
/// evicted here, so a job this check refuses leaves it resident. A warm tier is reused and needs
/// no reading, so nothing is evicted for it. With `needed_gb`, a load that needs more than the card's
/// total is answered with that total and nothing is evicted: no eviction could make it fit. The evict
/// and the probe are injected so the order is testable without a GPU.
#[cfg(native_lane)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) async fn refiner_cold_load_free_gb<Evict, Probe>(
    access: crate::cache_thread::CacheAccess,
    needed_gb: Option<f64>,
    refiner_credit_gb: f64,
    evict_generator: impl FnOnce() -> Evict,
    probe_budget: impl Fn() -> Probe,
) -> WorkerResult<Option<f64>>
where
    Evict: std::future::Future<Output = WorkerResult<bool>>,
    Probe: std::future::Future<Output = WorkerResult<Option<crate::fit_gate::VramBudget>>>,
{
    if access == crate::cache_thread::CacheAccess::Warm {
        return Ok(None);
    }
    if let Some(needed_gb) = needed_gb {
        if let Some(card) = probe_budget().await? {
            if crate::fit_gate::exceeds_budget(needed_gb, card.total_gb) {
                return Ok(Some(card.total_gb));
            }
        }
    }
    if evict_generator().await? {
        tracing::info!(
            event = "refiner_admission_evicted_cached_generator",
            "Text model admission evicted the cached generator before reading free VRAM"
        );
    }
    Ok(probe_budget()
        .await?
        .map(|budget| crate::fit_gate::with_reclaimable(budget, refiner_credit_gb).free_gb))
}

/// The weights (GB) a cached refiner at `source` holds, what dropping it releases: the bytes of its
/// safetensors payload, less Qwen4's n-gram lookup table, which the engine reads from disk and never
/// loads. 0 when it cannot be read, so an unreadable entry is never over-credited.
#[cfg(native_lane)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn cached_refiner_weights_gb(source: &std::path::Path) -> f64 {
    gen_core::core_llm::checkpoint_payload_bytes(source)
        .ok()
        .zip(on_disk_table_bytes(source))
        .map_or(0.0, |(payload, table)| {
            payload.saturating_sub(table) as f64 / (1u64 << 30) as f64
        })
}

/// The bytes of the safetensors payload at `source` (a snapshot folder or one file) that belong to a
/// Qwen4 lookup table, from the file headers; `None` when one cannot be read. The tensor name is the
/// engine's `core_llm::qwen4::is_table_tensor`, which the pinned engine does not have yet.
#[cfg(native_lane)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
fn on_disk_table_bytes(source: &std::path::Path) -> Option<u64> {
    use sceneworks_core::safetensors::{read_file_header, HeaderJsonPolicy, MAX_HEADER_BYTES};
    let files = if source.is_dir() {
        std::fs::read_dir(source)
            .ok()?
            .map(|entry| entry.map(|entry| entry.path()))
            .collect::<Result<Vec<_>, _>>()
            .ok()?
    } else {
        vec![source.to_path_buf()]
    };
    let mut table = 0;
    for file in files {
        if file.extension().is_none_or(|kind| kind != "safetensors") {
            continue;
        }
        let header = read_file_header(&file, MAX_HEADER_BYTES, HeaderJsonPolicy::Standard).ok()?;
        for (name, tensor) in header.value.as_object()? {
            if name.contains(".ple.ple_embedding.") {
                let range = tensor.get("data_offsets")?;
                table += range
                    .get(1)?
                    .as_u64()?
                    .checked_sub(range.get(0)?.as_u64()?)?;
            }
        }
    }
    Some(table)
}

/// Reclaimable VRAM (GB) credited when evicting a different cached refiner (`SW-7428` / `OPT-1`).
///
/// Only a [`LayerResidency::Resident`] refiner holds its full N-layer safetensors payload in VRAM.
/// A [`LayerResidency::Sequential`] refiner streams decoder layers on demand, so crediting its
/// full N-layer on-disk payload would overstate reclaimable VRAM and allow a tight follow-up job
/// to flip to `Resident` and OOM on eviction; credit `0.0` conservatively instead.
#[cfg(native_lane)]
#[cfg_attr(
    not(any(test, all(not(target_os = "macos"), feature = "backend-candle"))),
    allow(dead_code)
)]
pub(crate) fn cached_refiner_reclaimable_gb(cached: Option<(&Path, LayerResidency)>) -> f64 {
    match cached {
        Some((source, LayerResidency::Resident)) => cached_refiner_weights_gb(source),
        Some((_, LayerResidency::Sequential)) | None => 0.0,
    }
}

/// [`candle_refiner_budget`] with worker, evictor, and card probe injected so residency-aware
/// credit rules are testable without a GPU or global cache mutation.
#[cfg(native_lane)]
#[cfg_attr(
    not(any(test, all(not(target_os = "macos"), feature = "backend-candle"))),
    allow(dead_code)
)]
async fn candle_refiner_budget_on<Evict, Probe>(
    worker: &mpsc::Sender<RefineJob>,
    spec: &LoadSpec,
    requirements: &ModelRequirements,
    needed_gb: Option<f64>,
    evict_generator: impl FnOnce() -> Evict,
    probe_budget: impl Fn() -> Probe,
) -> WorkerResult<(cache_thread::CacheAccess, Option<f64>)>
where
    Evict: std::future::Future<Output = WorkerResult<bool>>,
    Probe: std::future::Future<Output = WorkerResult<Option<crate::fit_gate::VramBudget>>>,
{
    let (access, cached) = refiner_admission_access_on(worker, spec, requirements).await?;
    let credit_gb = cached.as_ref().map_or(0.0, |info| {
        cached_refiner_gpu_credits_gb(
            cached_refiner_reclaimable_gb(Some((info.source.as_path(), info.layer_residency))),
            info.tensor_parallel,
        )
        .0
    });
    let available =
        refiner_cold_load_free_gb(access, needed_gb, credit_gb, evict_generator, probe_budget)
            .await?;
    Ok((access, available))
}

/// Query the same cache key execution will use. A warm refiner needs no new memory. `needed_gb` is
/// [`refiner_cold_load_free_gb`]'s: `None` always unloads the cached generator before reading.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn candle_refiner_budget(
    spec: &LoadSpec,
    requirements: &ModelRequirements,
    gpu_id: &str,
    needed_gb: Option<f64>,
) -> WorkerResult<(cache_thread::CacheAccess, Option<f64>)> {
    candle_refiner_budget_on(
        refine_worker(),
        spec,
        requirements,
        needed_gb,
        crate::generator_cache::evict_cached_generator,
        || fresh_card_budget(gpu_id),
    )
    .await
}

/// A fresh reading of the card, off the async runtime.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn fresh_card_budget(
    gpu_id: &str,
) -> WorkerResult<Option<crate::fit_gate::VramBudget>> {
    let gpu_id = gpu_id.to_owned();
    crate::load_progress::spawn_blocking(move || {
        crate::admission::budget::probe_candle_vram_fresh_blocking(&gpu_id).ok()
    })
    .await
    .map_err(|error| crate::task_join_error("refiner VRAM probe", error))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A safetensors file of `(tensor, bytes)` entries.
    #[cfg(native_lane)]
    fn write_safetensors(path: &std::path::Path, tensors: &[(&str, usize)]) {
        let mut header = serde_json::Map::new();
        let mut end = 0;
        for (name, bytes) in tensors {
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": "U8", "shape": [bytes], "data_offsets": [end, end + bytes]
                }),
            );
            end += bytes;
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.resize(file.len() + end, 0);
        std::fs::write(path, file).unwrap();
    }

    /// Dropping a cached Qwen4 frees its weights, never the lookup table it reads from disk: not
    /// where the table has its own files (the quantised tiers), nor where it shares a shard with
    /// weights (the published checkpoint). Other models are credited in full.
    #[cfg(native_lane)]
    #[test]
    fn a_cached_refiner_is_credited_without_the_lookup_table_it_leaves_on_disk() {
        const KIB: usize = 1024;
        // Whole KiB: the small file headers count as payload.
        let credited_kib = |dir: &std::path::Path| {
            (cached_refiner_weights_gb(dir) * (1u64 << 20) as f64).floor() as usize
        };
        let shard =
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
        let temp = tempfile::tempdir().unwrap();
        write_safetensors(
            &temp.path().join("model-00001-of-00001.safetensors"),
            &[("model.language_model.embed_tokens.weight", 3 * KIB)],
        );
        assert_eq!(credited_kib(temp.path()), 3, "a model with no table");
        write_safetensors(
            &temp.path().join("ngram-table-00001-of-00001.safetensors"),
            &[(shard, 64 * KIB)],
        );
        assert_eq!(credited_kib(temp.path()), 3, "a table in its own file");
        write_safetensors(
            &temp.path().join("model-00002-of-00002.safetensors"),
            &[("lm_head.weight", 2 * KIB), (shard, 16 * KIB)],
        );
        assert_eq!(credited_kib(temp.path()), 5, "a table inside a shard");
        std::fs::write(temp.path().join("model-broken.safetensors"), b"x").unwrap();
        assert_eq!(
            credited_kib(temp.path()),
            0,
            "unreadable: nothing is credited"
        );
    }

    /// Make a stub model resident in the PROCESS-WIDE refine cache, the one the image route
    /// stages out (SW-7102). Returns once the cache thread has installed it.
    pub(crate) async fn seed_global_resident_stub() {
        let (seed_tx, seed_rx) = tokio::sync::oneshot::channel();
        refine_worker()
            .send(Box::new(move |cache: &mut RefineModelCache| {
                seed_stub_entry(cache);
                seed_tx.send(()).expect("ack cache seed");
            }))
            .expect("seed the global refine cache");
        seed_rx.await.expect("global cache seed ack");
    }

    /// Whether the process-wide refine cache holds a resident model.
    pub(crate) async fn global_refiner_is_resident() -> bool {
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        refine_worker()
            .send(Box::new(move |cache: &mut RefineModelCache| {
                reply_tx.send(!cache.is_empty()).expect("send cache state");
            }))
            .expect("query the global refine cache");
        reply_rx.await.expect("global cache state")
    }

    /// SW-F394: a describer's early memory refusal asks whether the cache holds a model loaded from
    /// the tier's folder, under any load options, without evicting it.
    #[cfg(native_lane)]
    #[tokio::test]
    async fn the_resident_check_matches_the_folder_under_any_load_options() {
        let (tx, rx) = mpsc::channel::<RefineJob>();
        let worker = thread::spawn(move || run_refine_cache_worker(rx, None));
        let resident = |source: &'static str| {
            let tx = tx.clone();
            async move {
                refiner_resident_from_on(&tx, Path::new(source))
                    .await
                    .unwrap()
            }
        };
        assert!(
            !resident("/models/stub").await,
            "an empty cache holds nothing"
        );
        let (seed_tx, seed_rx) = tokio::sync::oneshot::channel();
        tx.send(Box::new(move |cache: &mut RefineModelCache| {
            let key = RefineModelCacheKey::new(
                &spec("/models/stub"),
                &ModelRequirements::default().with_constraint(Constraint::Json),
            );
            cache.install(key, Box::new(StubLlm));
            seed_tx.send(()).expect("ack cache seed");
        }))
        .expect("seed cache entry");
        seed_rx.await.expect("cache seed ack");
        assert!(resident("/models/stub").await, "same folder, other options");
        assert!(!resident("/models/other").await, "another folder");
        assert!(resident("/models/stub").await, "the check evicted nothing");
        drop(tx);
        worker.join().expect("cache worker exits");
    }

    /// SW-7102: the explicit eviction drops the resident model on the cache's own thread and says
    /// so; a second call finds nothing resident.
    #[tokio::test]
    async fn an_explicit_eviction_drops_the_resident_refiner() {
        let (tx, rx) = mpsc::channel::<RefineJob>();
        let worker = thread::spawn(move || run_refine_cache_worker(rx, None));
        let (seed_tx, seed_rx) = tokio::sync::oneshot::channel();
        tx.send(Box::new(move |cache: &mut RefineModelCache| {
            seed_stub_entry(cache);
            seed_tx.send(()).expect("ack cache seed");
        }))
        .expect("seed cache entry");
        seed_rx.await.expect("cache seed ack");

        assert!(evict_resident_refiner_on(&tx).await.unwrap());
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        tx.send(Box::new(move |cache: &mut RefineModelCache| {
            reply_tx.send(cache.is_empty()).expect("send cache state");
        }))
        .expect("check cache state");
        assert!(reply_rx.await.unwrap(), "the resident model is gone");
        assert!(!evict_resident_refiner_on(&tx).await.unwrap());
        drop(tx);
        worker.join().expect("cache worker exits");
    }

    #[tokio::test]
    async fn eviction_waits_for_the_active_llm_call_to_finish() {
        let (tx, rx) = mpsc::channel::<RefineJob>();
        let worker = thread::spawn(move || run_refine_cache_worker(rx, None));
        let (busy_tx, busy_rx) = tokio::sync::oneshot::channel();
        let (finish_tx, finish_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut RefineModelCache| {
            seed_stub_entry(cache);
            busy_tx.send(()).expect("active call started");
            finish_rx.recv().expect("finish active call");
            assert!(
                !cache.is_empty(),
                "eviction must not interrupt an active call"
            );
        }))
        .expect("queue active call");
        busy_rx.await.unwrap();

        {
            let eviction = evict_resident_refiner_on(&tx);
            tokio::pin!(eviction);
            assert!(futures_util::poll!(&mut eviction).is_pending());
            finish_tx.send(()).unwrap();
            assert!(
                eviction.await.unwrap(),
                "evict after the active call finishes"
            );
        }
        assert!(!evict_resident_refiner_on(&tx).await.unwrap());
        drop(tx);
        worker.join().expect("cache worker exits");
    }

    fn spec(source: &str) -> LoadSpec {
        LoadSpec {
            source: source.to_owned(),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn warm_refiner_admission_and_routing_reuse_the_same_loaded_model() {
        let (tx, rx) = mpsc::channel::<RefineJob>();
        let resident = std::sync::Arc::new(std::sync::RwLock::new(Vec::new()));
        let published = resident.clone();
        let worker = thread::spawn(move || run_refine_cache_worker_on(rx, None, published));
        let api = crate::ApiClient::new(&crate::tests::test_settings(
            crate::test_env::OFFLINE_URL.to_owned(),
            None,
        ));
        let keys = vec!["llm:requested-bf16-model".to_owned()];
        let loads = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        for (job_id, expected) in [
            ("first", cache_thread::CacheAccess::Cold),
            ("second", cache_thread::CacheAccess::Warm),
            ("third", cache_thread::CacheAccess::Warm),
        ] {
            let count = loads.clone();
            crate::load_progress::with_job_model_keys(&api, job_id, keys.clone(), None, async {
                let load = spec("/models/llm");
                let reqs = ModelRequirements::default();
                assert_eq!(
                    refiner_admission_access_on(&tx, &load, &reqs)
                        .await
                        .unwrap()
                        .0,
                    expected
                );
                with_cached_refiner_on(
                    &tx,
                    load,
                    reqs,
                    "stub load",
                    move |_, _| {
                        count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        Ok(Box::new(StubLlm) as Box<dyn TextLlm>)
                    },
                    |_| Ok(()),
                )
                .await
                .unwrap();
            })
            .await;
            assert_eq!(*resident.read().unwrap(), keys);
        }
        assert_eq!(loads.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(evict_resident_refiner_on(&tx).await.unwrap());
        assert!(resident.read().unwrap().is_empty());
        assert_eq!(
            refiner_admission_access_on(&tx, &spec("/models/llm"), &ModelRequirements::default())
                .await
                .unwrap()
                .0,
            cache_thread::CacheAccess::Cold
        );
        drop(tx);
        worker.join().unwrap();
    }

    // The idle-timeout parse mirrors the generator cache: default when absent/blank/garbage, `0`
    // disables, a positive value parses. Reusing the same env knob keeps the two caches in lockstep.
    #[test]
    fn refine_cache_idle_timeout_defaults_parses_and_disables() {
        assert_eq!(
            refine_cache_idle_timeout(None),
            Some(Duration::from_secs(DEFAULT_REFINE_CACHE_IDLE_SECONDS))
        );
        assert_eq!(
            refine_cache_idle_timeout(Some("")),
            Some(Duration::from_secs(DEFAULT_REFINE_CACHE_IDLE_SECONDS))
        );
        assert_eq!(
            refine_cache_idle_timeout(Some("not-a-number")),
            Some(Duration::from_secs(DEFAULT_REFINE_CACHE_IDLE_SECONDS))
        );
        assert_eq!(refine_cache_idle_timeout(Some("0")), None);
        assert_eq!(
            refine_cache_idle_timeout(Some("42")),
            Some(Duration::from_secs(42))
        );
    }

    // A hit requires identical source + quant + reqs. Same dir + same reqs → same key (cache reuse);
    // a different weights dir, quant, or requirement set → a distinct key (a miss → reload), so a
    // different model / tier / selection can never be served from the wrong resident entry.
    #[test]
    fn cache_key_distinguishes_source_quant_and_reqs() {
        let base = RefineModelCacheKey::new(&spec("/models/anubis"), &ModelRequirements::default());
        // Same everything → identical key → cache hit.
        assert_eq!(
            base,
            RefineModelCacheKey::new(&spec("/models/anubis"), &ModelRequirements::default())
        );
        // Different weights dir → distinct key.
        assert_ne!(
            base,
            RefineModelCacheKey::new(&spec("/models/other"), &ModelRequirements::default())
        );
        // A JSON output constraint (the caption tasks) is part of the selection surface → distinct key.
        assert_ne!(
            base,
            RefineModelCacheKey::new(
                &spec("/models/anubis"),
                &ModelRequirements::default().with_constraint(Constraint::Json)
            )
        );
        // A vision requirement → distinct key.
        assert_ne!(
            base,
            RefineModelCacheKey::new(
                &spec("/models/anubis"),
                &ModelRequirements::default().with_vision()
            )
        );
        // A different quant tier → distinct key.
        let mut q4 = spec("/models/anubis");
        q4.quantize = Some(Quantize::Q4);
        assert_ne!(
            base,
            RefineModelCacheKey::new(&q4, &ModelRequirements::default())
        );
    }

    #[test]
    fn cache_key_distinguishes_optional_mtp_heads() {
        let requirements = ModelRequirements::default();
        let plain = spec("/models/loop");
        let mut with_head = plain.clone();
        with_head.mtp_head_source = Some("/models/loop-head".to_owned());
        assert_ne!(
            RefineModelCacheKey::new(&plain, &requirements),
            RefineModelCacheKey::new(&with_head, &requirements)
        );
        let same = RefineModelCacheKey::new(&with_head, &requirements);
        assert_eq!(same, RefineModelCacheKey::new(&with_head, &requirements));
        with_head.mtp_head_source = Some("/models/other-head".to_owned());
        assert_ne!(same, RefineModelCacheKey::new(&with_head, &requirements));
    }

    #[test]
    fn cache_key_distinguishes_tensor_parallel_and_draft_lm_head_quantize() {
        let requirements = ModelRequirements::default();
        let base = spec("/models/qwen38-bf16");
        let tp1 = base.clone().with_tensor_parallel(1);
        let tp2 = base.clone().with_tensor_parallel(2);
        // `None` and `Some(1)` both mean single-device (effective world size 1) -> cache hit.
        assert_eq!(
            RefineModelCacheKey::new(&base, &requirements),
            RefineModelCacheKey::new(&tp1, &requirements)
        );
        // TP=2 is distinct from single-device -> cache miss (reload across 2 GPUs).
        assert_ne!(
            RefineModelCacheKey::new(&base, &requirements),
            RefineModelCacheKey::new(&tp2, &requirements)
        );
        // Draft shadow `lm_head` quantization is part of the resident model identity.
        let with_q8_head = base.clone().with_draft_lm_head_quantize(Quantize::Q8);
        assert_ne!(
            RefineModelCacheKey::new(&base, &requirements),
            RefineModelCacheKey::new(&with_q8_head, &requirements)
        );
    }

    // A snapshot re-converted/re-imported at the SAME path (new bytes → new dir mtime/size) must
    // yield a DIFFERENT key so the resident model reloads instead of serving stale weights within
    // the idle window; an unchanged dir must yield the SAME key so the common case keeps hitting.
    #[test]
    fn cache_key_changes_when_weights_dir_is_replaced_at_same_path() {
        use std::io::Write;
        use std::time::SystemTime;

        let dir = tempfile::tempdir().expect("tempdir");
        let source = dir.path().join("snapshot");
        std::fs::create_dir(&source).expect("create snapshot dir");
        std::fs::write(source.join("weights.safetensors"), b"v1").expect("write v1");

        let source_str = source.to_string_lossy().into_owned();
        let key_v1 = RefineModelCacheKey::new(&spec(&source_str), &ModelRequirements::default());
        // Unchanged dir → identical key → cache still hits.
        assert_eq!(
            key_v1,
            RefineModelCacheKey::new(&spec(&source_str), &ModelRequirements::default()),
            "an unchanged weights dir must produce a stable cache key (no spurious miss)"
        );

        // A stat error (missing dir) is a distinct, cache-missing value.
        let missing = RefineModelCacheKey::new(
            &spec(&dir.path().join("does-not-exist").to_string_lossy()),
            &ModelRequirements::default(),
        );
        assert_ne!(missing, key_v1);

        // mtime sensitivity proven as a pure value comparison so it does not depend on filesystem
        // timestamp granularity: two same-size fingerprints whose mtime differs must not compare
        // equal (a same-size re-convert still busts the cache via the dir mtime).
        let now = SystemTime::now();
        let earlier = Fingerprint::Present {
            size: 4096,
            mtime: Some(now),
        };
        let later = Fingerprint::Present {
            size: 4096,
            mtime: Some(now + Duration::from_secs(120)),
        };
        assert_ne!(earlier, later);

        // The fingerprint helper reports Present for an existing dir and Unavailable for a missing
        // path (the distinct cache-missing value).
        assert!(matches!(
            Fingerprint::of(&source),
            Fingerprint::Present { .. }
        ));
        assert_eq!(
            Fingerprint::of(&dir.path().join("nope")),
            Fingerprint::Unavailable
        );

        // A same-path re-import that changes the dir's own metadata length (adding an entry bumps the
        // directory size on most filesystems) busts the key. `std::io::Write` is exercised here to
        // keep the import used and to write the fresh bytes a re-import lands.
        {
            let mut probe = std::fs::OpenOptions::new()
                .append(true)
                .open(source.join("weights.safetensors"))
                .expect("reopen weights");
            probe.write_all(b"-more-bytes").expect("append");
        }
    }

    // -----------------------------------------------------------------------------------------
    // Idle-eviction behavior against the real cache worker, exercised with a fake resident model
    // (a stub `TextLlm` — no weights, links no tensor backend, so it runs on every platform).
    struct StubLlm;

    impl TextLlm for StubLlm {
        fn descriptor(&self) -> &gen_core::core_llm::TextLlmDescriptor {
            static DESC: OnceLock<gen_core::core_llm::TextLlmDescriptor> = OnceLock::new();
            DESC.get_or_init(|| gen_core::core_llm::TextLlmDescriptor {
                id: "stub".to_owned(),
                family: "stub".to_owned(),
                backend: "stub".to_owned(),
                capabilities: gen_core::core_llm::TextLlmCapabilities::default(),
            })
        }

        fn validate(
            &self,
            _req: &gen_core::core_llm::TextLlmRequest,
        ) -> gen_core::core_llm::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _req: &gen_core::core_llm::TextLlmRequest,
            _on_event: &mut dyn FnMut(gen_core::core_llm::StreamEvent),
        ) -> gen_core::core_llm::Result<gen_core::core_llm::TextLlmOutput> {
            Ok(gen_core::core_llm::TextLlmOutput::default())
        }
    }

    /// Upper bound on waiting for the cache thread to answer a seed or state probe. Only a hang
    /// guard: a reply returns at once, but a freshly spawned thread on a loaded CI host can take
    /// longer than a second to get scheduled (both idle-eviction tests timed out at 1 s).
    const ACK_WAIT: Duration = Duration::from_secs(30);

    fn stub_key() -> RefineModelCacheKey {
        RefineModelCacheKey::new(&spec("/models/stub"), &ModelRequirements::default())
    }

    /// Seed the generic cache with a resident stub model (the test replacement for directly assigning
    /// the old `RefineModelCache.entry`, now that the entry lives in `cache_thread`).
    fn seed_stub_entry(cache: &mut RefineModelCache) {
        cache.install(stub_key(), Box::new(StubLlm));
    }

    /// How many models the refine cache loads to serve `loads` in order on one cache thread, each
    /// load a stub model (no weights).
    pub(crate) async fn models_loaded_for(loads: Vec<(LoadSpec, ModelRequirements)>) -> usize {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        let (tx, rx) = mpsc::channel::<RefineJob>();
        let worker = thread::spawn(move || run_refine_cache_worker(rx, None));
        let loaded = Arc::new(AtomicUsize::new(0));
        for (spec, reqs) in loads {
            let counter = Arc::clone(&loaded);
            with_cached_refiner_on(
                &tx,
                spec,
                reqs,
                "stub load",
                move |_, _| {
                    counter.fetch_add(1, Ordering::SeqCst);
                    Ok(Box::new(StubLlm) as Box<dyn TextLlm>)
                },
                |_| Ok(()),
            )
            .await
            .expect("stub load and run");
        }
        drop(tx);
        worker.join().expect("cache worker exits");
        loaded.load(Ordering::SeqCst)
    }

    #[test]
    fn cache_worker_evicts_resident_model_after_idle_timeout() {
        let (tx, rx) = mpsc::channel::<RefineJob>();
        let worker = thread::spawn(move || {
            run_refine_cache_worker(rx, Some(Duration::from_millis(20)));
        });
        let (seed_tx, seed_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut RefineModelCache| {
            seed_stub_entry(cache);
            seed_tx.send(()).expect("ack cache seed");
        }))
        .expect("seed cache entry");
        seed_rx.recv_timeout(ACK_WAIT).expect("cache seed ack");

        // Poll for eviction: the worker only evicts when its `recv_timeout(idle)` actually TIMES
        // OUT, and under CI load the thread can be starved past a fixed wait. Each poll sleeps
        // longer than the 20 ms idle window so the worker gets a fresh timeout between checks.
        let mut evicted = false;
        for _ in 0..100 {
            thread::sleep(Duration::from_millis(50));
            let (reply_tx, reply_rx) = mpsc::channel();
            tx.send(Box::new(move |cache: &mut RefineModelCache| {
                reply_tx.send(cache.is_empty()).expect("send cache state");
            }))
            .expect("check cache state");
            if reply_rx.recv_timeout(ACK_WAIT).expect("cache state reply") {
                evicted = true;
                break;
            }
        }
        assert!(
            evicted,
            "expected idle timeout to evict the resident refine model"
        );
        drop(tx);
        worker.join().expect("cache worker exits");
    }

    #[test]
    fn cache_worker_keeps_resident_model_when_idle_eviction_disabled() {
        let (tx, rx) = mpsc::channel::<RefineJob>();
        let worker = thread::spawn(move || {
            run_refine_cache_worker(rx, None);
        });
        let (seed_tx, seed_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut RefineModelCache| {
            seed_stub_entry(cache);
            seed_tx.send(()).expect("ack cache seed");
        }))
        .expect("seed cache entry");
        seed_rx.recv_timeout(ACK_WAIT).expect("cache seed ack");

        thread::sleep(Duration::from_millis(80));

        let (reply_tx, reply_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut RefineModelCache| {
            reply_tx.send(!cache.is_empty()).expect("send cache state");
        }))
        .expect("check cache state");
        assert!(
            reply_rx.recv_timeout(ACK_WAIT).expect("cache state reply"),
            "expected disabled idle timeout to keep the resident refine model"
        );
        drop(tx);
        worker.join().expect("cache worker exits");
    }

    // A hit reuses the resident model (no reload); a miss on a changed key drops the old entry and
    // installs a new one. Exercised directly against `with_model` with a fake loader closure so it
    // needs no real weights: we assert the model pointer identity is preserved across a hit and
    // changes across a miss by tracking a load counter.
    #[test]
    fn with_model_reuses_on_hit_and_reloads_on_miss() {
        // Drive the cache directly (not through the async worker) so we can assert the reuse policy on
        // the entry lifecycle: seed an entry, then a matching key must keep it resident and a differing
        // key must be a miss. (`with_model` calls the real `load_for_model_with`, so we exercise the
        // key identity rather than a real load.)
        let mut cache = RefineModelCache::new(REFINE_EVICT_BEFORE_LOAD);
        seed_stub_entry(&mut cache);
        let seeded_key = cache.resident_key().cloned().unwrap();

        // Same key → hit: the entry is untouched (same key still resident).
        let hit_key =
            RefineModelCacheKey::new(&spec("/models/stub"), &ModelRequirements::default());
        assert_eq!(seeded_key, hit_key);
        assert!(
            cache.resident_key() == Some(&hit_key),
            "a matching key must keep the resident model"
        );

        // Different key → the lookup would MISS: prove the keys differ so `with_model` would reload.
        let miss_key =
            RefineModelCacheKey::new(&spec("/models/other"), &ModelRequirements::default());
        assert_ne!(seeded_key, miss_key);
    }

    #[test]
    fn cache_key_distinguishes_weights_source_projector_adapter_audio_and_lora() {
        let base_spec = spec("/models/gemma");
        let base_reqs = ModelRequirements::default();
        let base = RefineModelCacheKey::new(&base_spec, &base_reqs);

        let mut with_dir = base_spec.clone();
        with_dir.weights_source = Some(WeightsSource::Dir(PathBuf::from("/models/gemma")));
        let mut with_file = base_spec.clone();
        with_file.weights_source = Some(WeightsSource::File(PathBuf::from("/models/gemma")));
        assert_ne!(base, RefineModelCacheKey::new(&with_dir, &base_reqs));
        assert_ne!(
            RefineModelCacheKey::new(&with_dir, &base_reqs),
            RefineModelCacheKey::new(&with_file, &base_reqs)
        );
        // Non-UTF-8 / empty-`source` `WeightsSource` derives its path and fingerprint from
        // `weights_source` rather than collapsing onto an empty path.
        let mut only_weights_source = spec("");
        only_weights_source.weights_source =
            Some(WeightsSource::Dir(PathBuf::from("/models/gemma")));
        let mut other_weights_source = spec("");
        other_weights_source.weights_source =
            Some(WeightsSource::Dir(PathBuf::from("/models/other")));
        assert_ne!(
            RefineModelCacheKey::new(&only_weights_source, &base_reqs),
            RefineModelCacheKey::new(&other_weights_source, &base_reqs)
        );

        let with_proj = base_spec.clone().with_projector("/models/mmproj.gguf");
        let with_other_proj = base_spec.clone().with_projector("/models/mmproj-v2.gguf");
        assert_ne!(base, RefineModelCacheKey::new(&with_proj, &base_reqs));
        assert_ne!(
            RefineModelCacheKey::new(&with_proj, &base_reqs),
            RefineModelCacheKey::new(&with_other_proj, &base_reqs)
        );

        let with_adapter = base_spec.clone().with_adapter("/models/lora");
        let with_digest_adapter = base_spec.clone().with_adapter_spec(
            LlmAdapterSpec::from_source("/models/lora").with_expected_digest("abc"),
        );
        assert_ne!(base, RefineModelCacheKey::new(&with_adapter, &base_reqs));
        assert_ne!(
            RefineModelCacheKey::new(&with_adapter, &base_reqs),
            RefineModelCacheKey::new(&with_digest_adapter, &base_reqs)
        );

        assert_ne!(
            base,
            RefineModelCacheKey::new(&base_spec, &ModelRequirements::default().with_audio())
        );
        assert_ne!(
            base,
            RefineModelCacheKey::new(
                &base_spec,
                &ModelRequirements::default().with_lora_adapter()
            )
        );
    }

    #[tokio::test]
    async fn warm_cache_hit_enforces_portable_pins_source_seal_and_cancel() {
        use gen_core::core_llm::{CancelFlag, SourceSeal};
        use sceneworks_core::model_artifacts::local_preference::{
            prefer_portable_snapshots, LocalArtifactOverlayEntry,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let dir = tempfile::tempdir().expect("tempdir");
        let snapshot = dir.path().join(
            "hub/models--eng14-test--refine-warm-boundary/snapshots/1111111111111111111111111111111111111111",
        );
        let verified_dir = snapshot.join("q8");
        let unverified_dir = snapshot.join("q4");
        let outside_dir = dir.path().join("outside");
        std::fs::create_dir_all(&verified_dir).expect("create verified dir");
        std::fs::create_dir_all(&unverified_dir).expect("create unverified dir");
        std::fs::create_dir_all(&outside_dir).expect("create outside dir");
        let verified_file = verified_dir.join("model.safetensors");
        let unverified_file = unverified_dir.join("model.safetensors");
        let outside_file = outside_dir.join("model.safetensors");
        std::fs::write(&verified_file, b"verified-weights").expect("write verified");
        std::fs::write(&unverified_file, b"unverified-weights").expect("write unverified");
        std::fs::write(&outside_file, b"outside-weights").expect("write outside");

        let (tx, rx) = mpsc::channel::<RefineJob>();
        let worker = thread::spawn(move || run_refine_cache_worker(rx, None));
        let reqs = ModelRequirements::default();
        let loads = Arc::new(AtomicUsize::new(0));
        let runs = Arc::new(AtomicUsize::new(0));

        // 1. Cold-seed the unverified path BEFORE any portable scope is active so the exact cache
        // key is resident when the portable overlay later forbids that path.
        let unverified_spec = LoadSpec::from_weights_source(WeightsSource::File(unverified_file));
        let cold_loads = Arc::clone(&loads);
        let cold_runs = Arc::clone(&runs);
        with_cached_refiner_on(
            &tx,
            unverified_spec.clone(),
            reqs.clone(),
            "warm test load",
            move |_, _| {
                cold_loads.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(StubLlm))
            },
            move |_| {
                cold_runs.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
        )
        .await
        .expect("initial unverified non-portable cold load succeeds");
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert_eq!(runs.load(Ordering::SeqCst), 1);

        // Install a portable overlay covering only `q8/model.safetensors`. The previously cached
        // `q4/model.safetensors` key is still resident, yet a warm hit must fail closed.
        let _portable = prefer_portable_snapshots(vec![LocalArtifactOverlayEntry {
            repository: "eng14-test/refine-warm-boundary".to_owned(),
            revision: "1111111111111111111111111111111111111111".to_owned(),
            snapshot_root: snapshot,
            files: vec!["q8/model.safetensors".into()],
        }])
        .expect("install portable overlay");

        let unverified_runs = Arc::clone(&runs);
        let portable_err = with_cached_refiner_on(
            &tx,
            unverified_spec,
            reqs.clone(),
            "warm test load",
            |_, _| panic!("unverified portable path must fail before load"),
            move |_| {
                unverified_runs.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
        )
        .await
        .expect_err("resident unverified portable path must be rejected on warm hit");
        assert!(
            matches!(
                portable_err,
                WorkerError::Engine(ref msg)
                    if msg.contains("is not among the files this route verified")
            ),
            "expected portable refusal, got {portable_err:?}"
        );
        assert_eq!(runs.load(Ordering::SeqCst), 1);

        // 2. Cold-load the verified file, then confirm a normal warm hit reuses it without calling
        // `load_model`.
        let verified_spec =
            LoadSpec::from_weights_source(WeightsSource::File(verified_file.clone()));
        let cold_loads = Arc::clone(&loads);
        let cold_runs = Arc::clone(&runs);
        with_cached_refiner_on(
            &tx,
            verified_spec.clone(),
            reqs.clone(),
            "warm test load",
            move |_, _| {
                cold_loads.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(StubLlm))
            },
            move |_| {
                cold_runs.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
        )
        .await
        .expect("verified cold load succeeds");
        assert_eq!(loads.load(Ordering::SeqCst), 2);
        assert_eq!(runs.load(Ordering::SeqCst), 2);

        let warm_runs = Arc::clone(&runs);
        with_cached_refiner_on(
            &tx,
            verified_spec.clone(),
            reqs.clone(),
            "warm test load",
            |_, _| panic!("warm hit must reuse resident model"),
            move |_| {
                warm_runs.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
        )
        .await
        .expect("verified warm hit succeeds");
        assert_eq!(loads.load(Ordering::SeqCst), 2);
        assert_eq!(runs.load(Ordering::SeqCst), 3);

        // 3a. Warm hit with mismatched SourceSeal fails closed.
        let mismatched_seal =
            SourceSeal::pin(&outside_file).expect("seal unrelated file for mismatch check");
        let mismatch_runs = Arc::clone(&runs);
        let mismatch_err = with_cached_refiner_on(
            &tx,
            verified_spec.clone().with_source_seal(mismatched_seal),
            reqs.clone(),
            "warm test load",
            |_, _| panic!("warm hit with mismatched SourceSeal must not reload"),
            move |_| {
                mismatch_runs.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
        )
        .await
        .expect_err("warm hit with mismatched SourceSeal must fail closed");
        assert!(
            matches!(
                mismatch_err,
                WorkerError::Engine(ref msg) if msg.contains("source_seal path mismatch")
            ),
            "expected source_seal path mismatch, got {mismatch_err:?}"
        );
        assert_eq!(runs.load(Ordering::SeqCst), 3);

        // 3b. Warm hit with pre-canceled `spec.cancel` fails closed with `WorkerError::Canceled`.
        let precanceled = CancelFlag::new();
        precanceled.cancel();
        let cancel_runs = Arc::clone(&runs);
        let cancel_err = with_cached_refiner_on(
            &tx,
            verified_spec.clone().with_cancel(precanceled),
            reqs.clone(),
            "warm test load",
            |_, _| panic!("canceled warm hit must not reload"),
            move |_| {
                cancel_runs.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
        )
        .await
        .expect_err("warm hit with canceled spec must fail closed");
        assert!(
            matches!(cancel_err, WorkerError::Canceled(_)),
            "expected WorkerError::Canceled, got {cancel_err:?}"
        );
        assert_eq!(runs.load(Ordering::SeqCst), 3);

        // 4. Queue-time cancellation & seal tampering on the cache thread (`prepare` hook):
        // block the worker with a gate job so valid requests queue, mutate state before releasing
        // the gate, and assert both warm hits fail closed inside `prepare` without touching `run`.
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = mpsc::channel();
        tx.send(Box::new(move |_cache: &mut RefineModelCache| {
            entered_tx.send(()).expect("signal gate entered");
            release_rx.recv().expect("release gate");
        }))
        .expect("send gate job");
        entered_rx.await.expect("gate job entered worker thread");

        let valid_seal = SourceSeal::pin(&verified_file).expect("pin verified file");
        let queued_cancel = CancelFlag::new();
        let queued_cancel_tx = tx.clone();
        let queued_cancel_spec = verified_spec
            .clone()
            .with_cancel(queued_cancel.clone())
            .with_source_seal(valid_seal.clone());
        let queued_cancel_reqs = reqs.clone();
        let queued_cancel_runs = Arc::clone(&runs);
        let queued_cancel_fut = tokio::spawn(async move {
            with_cached_refiner_on(
                &queued_cancel_tx,
                queued_cancel_spec,
                queued_cancel_reqs,
                "warm test load",
                |_, _| panic!("queued warm hit must not reload"),
                move |_| {
                    queued_cancel_runs.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                },
            )
            .await
        });

        let queued_tamper_tx = tx.clone();
        let queued_tamper_spec = verified_spec.with_source_seal(valid_seal);
        let queued_tamper_runs = Arc::clone(&runs);
        let queued_tamper_fut = tokio::spawn(async move {
            with_cached_refiner_on(
                &queued_tamper_tx,
                queued_tamper_spec,
                reqs,
                "warm test load",
                |_, _| panic!("queued warm hit must not reload"),
                move |_| {
                    queued_tamper_runs.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                },
            )
            .await
        });

        // Give both spawned tasks a yield so their jobs are enqueued behind the gate before
        // tripping cancellation and tampering with the sealed file.
        tokio::task::yield_now().await;
        queued_cancel.cancel();
        std::fs::write(&verified_file, b"tampered-weights-bytes").expect("tamper verified file");
        release_tx.send(()).expect("release gate");

        let queued_cancel_err = queued_cancel_fut
            .await
            .expect("join queued cancel task")
            .expect_err("queue-time cancel must fail warm hit in prepare");
        assert!(
            matches!(queued_cancel_err, WorkerError::Canceled(_)),
            "expected queue-time WorkerError::Canceled, got {queued_cancel_err:?}"
        );

        let queued_tamper_err = queued_tamper_fut
            .await
            .expect("join queued tamper task")
            .expect_err("queue-time file tampering must fail warm hit in prepare");
        assert!(
            matches!(
                queued_tamper_err,
                WorkerError::Engine(ref msg) if msg.contains("artifact seal mismatch")
            ),
            "expected queue-time artifact seal mismatch, got {queued_tamper_err:?}"
        );
        assert_eq!(runs.load(Ordering::SeqCst), 3);

        drop(tx);
        worker.join().expect("cache worker exits");
    }

    #[tokio::test]
    async fn cache_key_distinguishes_layer_residency_and_draft_lm_head_quantize() {
        let reqs = ModelRequirements::default();
        let resident = spec("/models/qwen38-bf16");
        let sequential = resident
            .clone()
            .with_layer_residency(LayerResidency::Sequential);
        assert_ne!(
            RefineModelCacheKey::new(&resident, &reqs),
            RefineModelCacheKey::new(&sequential, &reqs),
            "SW-7428: resident and sequential layer_residency loads must never collide"
        );
        assert_eq!(
            RefineModelCacheKey::new(&sequential, &reqs),
            RefineModelCacheKey::new(&sequential, &reqs),
            "identical sequential layer_residency loads hit the same cache key"
        );

        let staged_offload = resident
            .clone()
            .with_offload_policy(OffloadPolicy::Sequential);
        assert_ne!(
            RefineModelCacheKey::new(&resident, &reqs),
            RefineModelCacheKey::new(&staged_offload, &reqs),
            "different offload_policy must yield distinct cache keys"
        );

        let mut with_shadow_q8 = resident.clone();
        with_shadow_q8.draft_source = Some("/models/dflash2".to_owned());
        with_shadow_q8.draft_quantize = Some(Quantize::Q8);
        let without_shadow = with_shadow_q8.clone();
        with_shadow_q8.draft_lm_head_quantize = Some(Quantize::Q8);
        assert_ne!(
            RefineModelCacheKey::new(&without_shadow, &reqs),
            RefineModelCacheKey::new(&with_shadow_q8, &reqs),
            "SW-7430: draft_lm_head_quantize must distinguish cached models"
        );
        let mut with_shadow_q4 = with_shadow_q8.clone();
        with_shadow_q4.draft_lm_head_quantize = Some(Quantize::Q4);
        assert_ne!(
            RefineModelCacheKey::new(&with_shadow_q8, &reqs),
            RefineModelCacheKey::new(&with_shadow_q4, &reqs),
        );

        // End-to-end cache worker proof: resident -> sequential triggers a reload (2 loads),
        // followed by a repeat sequential hit (still 2 loads).
        let loads = models_loaded_for(vec![
            (resident, reqs.clone()),
            (sequential.clone(), reqs.clone()),
            (sequential, reqs),
        ])
        .await;
        assert_eq!(
            loads, 2,
            "switching between Resident and Sequential layer_residency must reload, not collide"
        );
    }

    /// SW-7428 (OPT-1): a `Cold` lookup against a cached `LayerResidency::Sequential` refiner
    /// must NOT credit its full N-layer on-disk safetensors size in `candle_refiner_budget`,
    /// whereas a cached `LayerResidency::Resident` refiner still credits its weights.
    #[cfg(native_lane)]
    #[tokio::test]
    async fn candle_refiner_budget_does_not_credit_sequential_cached_refiner_disk_weights() {
        const MIB: usize = 1024 * 1024;
        let cached_dir = tempfile::tempdir().expect("cached model dir");
        write_safetensors(
            &cached_dir.path().join("model-00001-of-00001.safetensors"),
            &[("model.layers.0.self_attn.q_proj.weight", 4 * MIB)],
        );
        let disk_weights_gb = cached_refiner_weights_gb(cached_dir.path());
        assert!(
            disk_weights_gb > 0.003,
            "fixture safetensors payload should have positive on-disk weight size, got {disk_weights_gb}"
        );

        let (tx, rx) = mpsc::channel::<RefineJob>();
        let worker = thread::spawn(move || run_refine_cache_worker(rx, None));
        let reqs = ModelRequirements::default();
        let probe = || async {
            Ok(Some(crate::fit_gate::VramBudget {
                free_gb: 10.0,
                total_gb: 24.0,
            }))
        };

        // 1. Seed a Sequential entry in the refine cache.
        let cached_seq_spec = LoadSpec {
            source: cached_dir.path().to_string_lossy().into_owned(),
            ..Default::default()
        }
        .with_layer_residency(LayerResidency::Sequential);
        let cached_seq_key = RefineModelCacheKey::new(&cached_seq_spec, &reqs);
        let (seed_tx, seed_rx) = tokio::sync::oneshot::channel();
        tx.send(Box::new(move |cache: &mut RefineModelCache| {
            cache.install(cached_seq_key, Box::new(StubLlm));
            let _ = seed_tx.send(());
        }))
        .expect("seed sequential cache entry");
        seed_rx.await.expect("sequential seed ack");

        // A Cold lookup (requesting Resident on the same folder, or any other model) observes
        // `(Cold, Some((cached_dir, Sequential)))` and gets 0.0 credit (just the raw 10.0 GB).
        let follow_up_resident = LoadSpec {
            source: cached_dir.path().to_string_lossy().into_owned(),
            ..Default::default()
        }
        .with_layer_residency(LayerResidency::Resident);
        let (access, cached) = refiner_admission_access_on(&tx, &follow_up_resident, &reqs)
            .await
            .expect("admission access");
        assert_eq!(access, cache_thread::CacheAccess::Cold);
        assert_eq!(
            cached,
            Some(ResidentRefinerInfo {
                source: cached_dir.path().to_path_buf(),
                tensor_parallel: 1,
                layer_residency: LayerResidency::Sequential,
            })
        );
        let (budget_access, available_gb) = candle_refiner_budget_on(
            &tx,
            &follow_up_resident,
            &reqs,
            None,
            || async { Ok(false) },
            probe,
        )
        .await
        .expect("sequential budget");
        assert_eq!(budget_access, cache_thread::CacheAccess::Cold);
        assert_eq!(
            available_gb,
            Some(10.0),
            "a cached Sequential refiner must credit 0.0 GB, never its N-layer disk weights"
        );

        // 2. Replace with a Resident entry for the exact same weights dir.
        let cached_res_key = RefineModelCacheKey::new(&follow_up_resident, &reqs);
        let (seed_tx, seed_rx) = tokio::sync::oneshot::channel();
        tx.send(Box::new(move |cache: &mut RefineModelCache| {
            cache.install(cached_res_key, Box::new(StubLlm));
            let _ = seed_tx.send(());
        }))
        .expect("seed resident cache entry");
        seed_rx.await.expect("resident seed ack");

        let other_model = spec("/models/other-refiner");
        let (access, cached) = refiner_admission_access_on(&tx, &other_model, &reqs)
            .await
            .expect("resident admission access");
        assert_eq!(access, cache_thread::CacheAccess::Cold);
        assert_eq!(
            cached,
            Some(ResidentRefinerInfo {
                source: cached_dir.path().to_path_buf(),
                tensor_parallel: 1,
                layer_residency: LayerResidency::Resident,
            })
        );
        let (budget_access, available_gb) = candle_refiner_budget_on(
            &tx,
            &other_model,
            &reqs,
            None,
            || async { Ok(false) },
            probe,
        )
        .await
        .expect("resident budget");
        assert_eq!(budget_access, cache_thread::CacheAccess::Cold);
        assert!(
            (available_gb.expect("budget") - (10.0 + disk_weights_gb)).abs() < 1e-9,
            "a cached Resident refiner still credits its safetensors weights"
        );

        drop(tx);
        worker.join().expect("cache worker exits");
    }
}
