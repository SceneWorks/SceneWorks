//! Off-macOS / Candle+CUDA platform backend boundary (`SW-7064` / `LANE-5`).
//!
//! All direct `runtime_cuda` crate references in `sceneworks-worker` are confined to this module
//! and `inference_runtime.rs`. Every other worker module consumes Candle/CUDA capabilities through
//! `crate::inference_runtime`.

use std::path::Path;

// Named bundle facades only (REG-6: never `runtime_cuda::providers`, never glob `runtime_cuda::*`).
#[cfg(feature = "test-support")]
pub(crate) use runtime_cuda::test_support;
pub(crate) use runtime_cuda::{
    attention, audio_providers, calibration, converters, cv, media, memory_helpers, utilities,
};

#[cfg(test)]
pub(crate) use runtime_cuda::{vae_tiling, BACKEND, PLATFORM};

pub(crate) use gen_core::Image as MediaImage;
pub(crate) use runtime_cuda::conservative_video_decode_memory_profile;

impl crate::error::ProviderError for runtime_cuda::media::CandleError {
    fn is_process_poisoned(&self) -> bool {
        matches!(self, Self::ProcessPoisoned(_))
    }
}

#[cfg(not(test))]
pub(crate) type CudaPrimaryContextLease =
    std::sync::Arc<runtime_cuda::media::candle_core::cuda::cudarc::driver::CudaContext>;

#[cfg(not(test))]
pub(crate) fn bind_cuda_primary_context() -> crate::WorkerResult<CudaPrimaryContextLease> {
    let context = runtime_cuda::media::candle_core::cuda::cudarc::driver::CudaContext::new(0)
        .map_err(|error| {
            crate::WorkerError::Engine(format!(
                "CUDA context for the generator load failed: {error}"
            ))
        })?;
    context.bind_to_thread().map_err(|error| {
        crate::WorkerError::Engine(format!(
            "binding the CUDA context to the generator cache thread failed: {error}"
        ))
    })?;
    Ok(context)
}

#[cfg(not(test))]
pub(crate) fn driver_mem_get_info() -> Result<(u64, u64), String> {
    runtime_cuda::media::candle_core::cuda::cudarc::driver::result::mem_get_info()
        .map(|(free, total)| (free as u64, total as u64))
        .map_err(|error| error.to_string())
}

pub(crate) fn device_0_name_and_uuid() -> Option<(String, [u8; 16])> {
    use runtime_cuda::media::candle_core::cuda::cudarc::driver::result;
    result::init().ok()?;
    let device = result::device::get(0).ok()?;
    let native = result::device::get_name(device).ok()?;
    let uuid = result::device::get_uuid(device)
        .ok()?
        .bytes
        .map(|byte| byte as u8);
    Some((native, uuid))
}

pub(crate) fn current_pool_reserved_bytes() -> Option<u64> {
    runtime_cuda::media::cuda_mempool::MemPool::device_current(0)?.reserved()
}

pub(crate) fn run_cuda_preflight_probe() -> Result<(), String> {
    use runtime_cuda::media::candle_core::{DType, Tensor};
    let device = runtime_cuda::media::default_device().map_err(|error| error.to_string())?;
    let op = || -> Result<Vec<f32>, runtime_cuda::media::candle_core::Error> {
        Tensor::new(&[1.0f32], &device)?
            .to_dtype(DType::F16)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()
    };
    op().map(|_| ()).map_err(|error| error.to_string())
}

pub(crate) fn record_h3_proof_pool(job_id: &str, stage: &str) -> crate::WorkerResult<()> {
    let snapshot = runtime_cuda::media::candle_core::cuda_backend::proof_pool::snapshot(0)
        .map_err(|error| crate::WorkerError::Engine(format!("H3 CUDA proof pool: {error}")))?;
    if let Some(pool) = snapshot {
        let (free, total) =
            runtime_cuda::media::candle_core::cuda::cudarc::driver::result::mem_get_info()
                .map_err(|error| {
                    crate::WorkerError::Engine(format!(
                        "H3 CUDA device memory observation: {error}"
                    ))
                })?;
        let device_used_bytes = total.checked_sub(free).ok_or_else(|| {
            crate::WorkerError::Engine(
                "H3 CUDA device memory observation returned free above total".into(),
            )
        })? as u64;
        tracing::info!(
            event = "h3_cuda_proof_pool_snapshot",
            jobId = job_id,
            stage,
            logical_ordinal = pool.logical_ordinal,
            cap_bytes = pool.cap_bytes,
            device_used_bytes,
            used_bytes = pool.used_bytes,
            used_high_bytes = pool.used_high_bytes,
            reserved_bytes = pool.reserved_bytes,
            reserved_high_bytes = pool.reserved_high_bytes,
            "observed the bounded CUDA allocator"
        );
    }
    Ok(())
}

pub(crate) fn install_quantization_cache_context() -> impl Drop {
    runtime_cuda::media::quantization_cache::install_runtime_cache_context()
}

pub(crate) fn host_native_execution_capability(
    compute_cap: Option<f32>,
) -> sceneworks_core::checkpoint_weight_facts::NativeExecutionCapabilityFact {
    if let Some(cap) = compute_cap.filter(|cap| cap.is_finite() && *cap >= 0.0) {
        let capability =
            runtime_cuda::media::logical_weights::CandleCodecResidency::from_cuda_compute_cap((
                cap.trunc() as i32,
                (cap.fract() * 10.0).round() as i32,
            ))
            .native_execution_capability();
        return sceneworks_core::checkpoint_weight_facts::NativeExecutionCapabilityFact::new(
            capability.native_codec_ids(),
        )
        .expect("the backend produces canonical codec ids");
    }
    sceneworks_core::checkpoint_weight_facts::NativeExecutionCapabilityFact::dense_only()
}

pub(crate) fn bespoke_memory_route_waivers(
) -> Vec<crate::engine_capability_facts::BespokeMemoryRouteWaiverFact> {
    let mut waivers: Vec<_> = runtime_cuda::BESPOKE_MEMORY_ROUTE_WAIVERS
        .iter()
        .map(
            |waiver| crate::engine_capability_facts::BespokeMemoryRouteWaiverFact {
                provider_id: waiver.provider_id.to_owned(),
                crate_name: waiver.crate_name.to_owned(),
                owner: waiver.owner.to_owned(),
                reason: waiver.reason.to_owned(),
                contract_path: waiver.contract_path.to_owned(),
                verification_path: waiver.verification_path.to_owned(),
            },
        )
        .collect();
    waivers.sort_by(|left, right| left.provider_id.cmp(&right.provider_id));
    waivers
}

pub(crate) fn qwen_image_2_1_prefix_kv_cache_demand_bytes(
    tier_quant: Option<gen_core::Quant>,
    width: u32,
    height: u32,
    reference_count: u32,
    negative_branch: bool,
) -> Option<u64> {
    let _ = tier_quant;
    Some(
        runtime_cuda::memory_helpers::qwen_image_2_1::memory_strategy::prefix_kv_cache_demand_bytes(
            width,
            height,
            reference_count,
            negative_branch,
        ),
    )
}

pub(crate) fn minimax_h3_vae_tile() -> (u64, u64) {
    let defaults = gen_core::h3_conditioning_memory::H3ConditioningMemoryFacts::default();
    (defaults.tile_edge, defaults.tile_overlap)
}

pub(crate) fn validate_ltx25_training_request(
    engine_id: &str,
    request: &gen_core::TrainingRequest,
) -> crate::WorkerResult<()> {
    runtime_cuda::converters::ltx::training::validate_ltx25_training_request(request).map_err(
        |error| {
            crate::provider_error(error, |error| {
                crate::WorkerError::InvalidPayload(format!(
                    "{engine_id} trainer rejected the LTX-2.5 plan before model load: {error}"
                ))
            })
        },
    )
}

pub(crate) fn normalize_training_cfg(value: &str) -> String {
    runtime_cuda::media::train::flow_match::normalize_cfg(value)
}

pub(crate) fn validate_new_family_training_request(
    label: &str,
    normalized: &gen_core::TrainingRequest,
) -> crate::WorkerResult<()> {
    runtime_cuda::media::train::flow_match::validate_flow_match_request(normalized, label)
        .map_err(|error| crate::WorkerError::InvalidPayload(error.to_string()))
}

pub(crate) fn convert_flux2_klein_diffusers(
    source_file: &Path,
    base_dir: &Path,
    out_dir: &Path,
) -> Result<(), String> {
    runtime_cuda::converters::flux2::convert_and_assemble(source_file, base_dir, out_dir)
        .map(|_| ())
        .map_err(|error| error.to_string())
}

pub(crate) fn convert_flux3_ggml(
    source: &gen_core_flux3::native_convert::ConversionSource,
    storage: gen_core_flux3::artifacts::NativeDitStorage,
    out_dir: &Path,
    cancel: &gen_core::CancelFlag,
) -> Result<gen_core_flux3::conversion::ConversionReceipt, String> {
    runtime_cuda::converters::flux3::convert::convert_ggml(source, storage, out_dir, cancel)
        .map_err(|error| error.to_string())
}

pub(crate) type KreaTokenizer = runtime_cuda::utilities::krea::KreaTokenizer;

pub(crate) fn load_krea_tokenizer(root: &Path) -> Result<KreaTokenizer, String> {
    KreaTokenizer::from_snapshot(root, &runtime_cuda::media::candle_core::Device::Cpu)
        .map_err(|error| error.to_string())
}

pub(crate) fn load_iris_depth_estimator(
    spec: &gen_core::LoadSpec,
) -> gen_core::Result<Box<dyn gen_core_iris::depth::IrisDepthEstimator>> {
    runtime_cuda::utilities::iris_depth::load(spec)
}

/// A CUDA graph's parameter/upload caches can keep the context alive after the model is dropped.
/// Finish its queued asynchronous frees and return cached-free pool pages before acknowledging
/// eviction. Dropping the model alone does not guarantee driver-visible free VRAM in that case.
pub(crate) fn release_cuda_backend_cache_after_evict() {
    use runtime_cuda::media::candle_core::cuda::cudarc::driver::result;

    if !crate::owner_device_cleanup_allowed() {
        return;
    }
    // Stay on the cache owner's existing context. With no current context, its last reference
    // already went away (or this was a CPU model); creating a new device here would be unnecessary.
    match result::ctx::get_current() {
        Ok(Some(_)) => {}
        Ok(None) => return,
        Err(error) => {
            tracing::warn!(%error, "Could not inspect CUDA context after cache eviction");
            return;
        }
    }
    if let Err(error) = result::ctx::synchronize() {
        tracing::warn!(%error, "Could not synchronize CUDA cache eviction");
        return;
    }
    // The per-GPU worker's CUDA_VISIBLE_DEVICES maps its physical card to logical device 0,
    // just as runtime_cuda::media::default_device does. Use the current pool, including a custom
    // pool, and trim only unused pages; other resident models' live allocations remain valid.
    if let Some(pool) = runtime_cuda::media::cuda_mempool::MemPool::device_current(0) {
        if !pool.trim() {
            tracing::warn!("Could not trim CUDA memory pool after cache eviction");
        }
    }
}

/// Isolated CUDA device probe exercised by
/// `cache_thread::tests::cuda_eviction_returns_freed_pages_with_a_retained_context`.
#[cfg(test)]
pub(crate) fn verify_cuda_eviction_returns_freed_pages_with_a_retained_context() {
    use runtime_cuda::media::candle_core::cuda::cudarc::driver::{result, CudaContext};
    use runtime_cuda::media::cuda_mempool::MemPool;

    struct RestoreThreshold(MemPool, u64);
    impl Drop for RestoreThreshold {
        fn drop(&mut self) {
            assert!(self.0.set_release_threshold(self.1));
            result::ctx::synchronize().expect("restore pool synchronization");
            assert!(self.0.trim());
        }
    }

    let context = CudaContext::new(0).expect("CUDA context");
    let stream = context.default_stream();
    let pool = MemPool::device_current(0).expect("current CUDA pool");
    let _restore = RestoreThreshold(pool, pool.release_threshold().expect("release threshold"));
    let live = stream.alloc_zeros::<u8>(4096).expect("live allocation");
    const BYTES: usize = 256 * 1024 * 1024;
    // Exercise both queued frees under the default policy and a pool retaining free pages.
    for threshold in [0, u64::MAX] {
        assert!(pool.set_release_threshold(threshold));
        let model = stream.alloc_zeros::<u8>(BYTES).expect("model allocation");
        stream.synchronize().expect("allocation completion");
        drop(model);
        // No synchronization here: admission must see completed frees after cleanup itself.
        let reserved = pool.reserved().expect("reserved before cleanup");
        let (free_before, _) = result::mem_get_info().expect("free before cleanup");

        release_cuda_backend_cache_after_evict();

        let after = pool.reserved().expect("reserved after cleanup");
        assert!(reserved.saturating_sub(after) >= BYTES as u64);
        let (free_after, _) = result::mem_get_info().expect("free after cleanup");
        assert!(free_after.saturating_sub(free_before) >= BYTES);
        println!(
            "threshold={threshold} released_pool_bytes={} driver_free_increase={}",
            reserved - after,
            free_after - free_before,
        );
    }
    assert!(stream
        .clone_dtoh(&live)
        .expect("live allocation survives")
        .iter()
        .all(|b| *b == 0));
}
