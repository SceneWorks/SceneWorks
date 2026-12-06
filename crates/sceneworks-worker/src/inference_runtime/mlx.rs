//! macOS / MLX platform backend boundary (`SW-7064` / `LANE-5`).
//!
//! All direct `runtime_macos` and `mlx_rs` crate references in `sceneworks-worker` are confined
//! to this module and `inference_runtime.rs`. Every other worker module consumes MLX capabilities
//! through `crate::inference_runtime`.

use std::path::Path;

// Named bundle facades only (REG-6: never `runtime_macos::providers`, never glob `runtime_macos::*`).
#[cfg(test)]
pub(crate) use runtime_macos::audio;
#[cfg(feature = "test-support")]
pub(crate) use runtime_macos::test_support;
pub(crate) use runtime_macos::{
    audio_providers, calibration, converters, cv, media, memory_helpers, utilities,
};

pub(crate) use runtime_macos::media::Image as MediaImage;
pub(crate) use runtime_macos::{
    budgeted_video_decode_memory_profile, conservative_video_decode_memory_profile,
    conservative_video_encode_memory_profile, resolved_video_memory_numeric_tier,
    selected_video_decode_memory_profile,
};

#[cfg(feature = "test-support")]
pub(crate) use mlx_rs::Stream;
#[cfg(test)]
pub(crate) use mlx_rs::StreamOrDevice;
pub(crate) use mlx_rs::{ops as tensor_ops, Array, Dtype};
#[cfg(any(test, feature = "test-support"))]
pub(crate) use mlx_rs::{Device, DeviceType};

impl crate::error::ProviderError for runtime_macos::media::Error {
    fn is_process_poisoned(&self) -> bool {
        matches!(self, Self::ProcessPoisoned(_))
    }
}

pub(crate) fn clear_cache() {
    mlx_rs::memory::clear_cache();
}

pub(crate) fn active_memory_bytes() -> u64 {
    mlx_rs::memory::get_active_memory() as u64
}

pub(crate) fn peak_memory_bytes() -> u64 {
    mlx_rs::memory::get_peak_memory() as u64
}

pub(crate) fn cache_memory_bytes() -> u64 {
    mlx_rs::memory::get_cache_memory() as u64
}

pub(crate) fn reset_peak_memory() {
    mlx_rs::memory::reset_peak_memory();
}

pub(crate) fn memory_limit_bytes() -> usize {
    mlx_rs::memory::get_memory_limit()
}

pub(crate) fn set_memory_limit_bytes(limit: usize) -> usize {
    mlx_rs::memory::set_memory_limit(limit)
}

pub(crate) fn set_wired_limit_bytes(limit: usize) -> usize {
    mlx_rs::memory::set_wired_limit(limit)
}

#[cfg(test)]
pub(crate) fn set_cache_limit_bytes(limit: usize) -> usize {
    mlx_rs::memory::set_cache_limit(limit)
}

#[cfg(test)]
pub(crate) fn eval_arrays<'a>(
    arrays: impl IntoIterator<Item = &'a Array>,
) -> Result<(), mlx_rs::error::Exception> {
    mlx_rs::transforms::eval(arrays)
}

pub(crate) fn run_metal_preflight_probe() -> Result<(), String> {
    mlx_rs::Array::from_slice(&[1.0f32], &[1])
        .as_dtype(mlx_rs::Dtype::Float16)
        .and_then(|array| array.eval())
        .map_err(|error| error.to_string())
}

pub(crate) fn qwen_image_2_1_prefix_kv_cache_demand_bytes(
    tier_quant: Option<gen_core::Quant>,
    width: u32,
    height: u32,
    reference_count: u32,
    negative_branch: bool,
) -> Option<u64> {
    use runtime_macos::memory_helpers::qwen_image_2_1 as provider;
    let tier = match tier_quant {
        None => provider::quant::Tier::Bf16,
        Some(gen_core::Quant::Q8) => provider::quant::Tier::Q8,
        Some(gen_core::Quant::Q4) => provider::quant::Tier::Q4,
        // No other tier is installable on this route; pricing one would be a guess.
        Some(_) => return None,
    };
    Some(
        provider::memory_strategy::derived::prefix_kv_cache_demand_bytes(
            tier,
            width,
            height,
            reference_count,
            negative_branch,
        ),
    )
}

pub(crate) fn qwen_image_2_1_request_transient_budget_bytes(
    tier_quant: Option<gen_core::Quant>,
    width: u32,
    height: u32,
    reference_count: u32,
    negative_branch: bool,
    forced_tile_edge: Option<u32>,
) -> Option<u64> {
    use runtime_macos::memory_helpers::qwen_image_2_1 as provider;
    let tier = match tier_quant {
        None => provider::quant::Tier::Bf16,
        Some(gen_core::Quant::Q8) => provider::quant::Tier::Q8,
        Some(gen_core::Quant::Q4) => provider::quant::Tier::Q4,
        Some(_) => return None,
    };
    let derived = provider::memory_strategy::derived::request_transient_budget_bytes;
    Some(derived(
        tier,
        width,
        height,
        provider::memory_strategy::derived::TABLE_CONDITIONING_TOKENS,
        reference_count,
        negative_branch,
        forced_tile_edge,
    ))
}

pub(crate) fn minimax_h3_vae_tile() -> (u64, u64) {
    use runtime_macos::memory_helpers::minimax_h3::memory_strategy::{
        DECODE_OVERLAP, DECODE_TILE_EDGE,
    };
    (u64::from(DECODE_TILE_EDGE), u64::from(DECODE_OVERLAP))
}

pub(crate) fn validate_ltx25_training_request(
    engine_id: &str,
    request: &gen_core::TrainingRequest,
) -> crate::WorkerResult<()> {
    runtime_macos::converters::ltx::training::validate_ltx25_training_request(request).map_err(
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
    runtime_macos::media::train::vocab::normalize_cfg(value)
}

pub(crate) fn validate_new_family_training_request(
    label: &str,
    normalized: &gen_core::TrainingRequest,
) -> crate::WorkerResult<()> {
    runtime_macos::media::train::vocab::validate_common_request(label, normalized)
        .map_err(|error| crate::WorkerError::InvalidPayload(error.to_string()))
}

pub(crate) fn convert_flux2_klein_diffusers(
    source_file: &Path,
    base_dir: &Path,
    out_dir: &Path,
) -> Result<(), String> {
    runtime_macos::converters::flux2::convert_and_assemble(source_file, base_dir, out_dir)
        .map(|_| ())
        .map_err(|error| error.to_string())
}

pub(crate) type KreaTokenizer = runtime_macos::converters::krea::KreaTokenizer;

pub(crate) fn load_krea_tokenizer(root: &Path) -> Result<KreaTokenizer, String> {
    KreaTokenizer::from_snapshot(root).map_err(|error| error.to_string())
}

pub(crate) fn load_iris_depth_estimator(
    spec: &gen_core::LoadSpec,
) -> gen_core::Result<Box<dyn gen_core_iris::depth::IrisDepthEstimator>> {
    runtime_macos::utilities::iris_depth::load(spec)
}
