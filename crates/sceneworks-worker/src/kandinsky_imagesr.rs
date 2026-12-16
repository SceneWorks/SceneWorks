//! Kandinsky ImageSR 2.0 (`kandinsky_imagesr_2`, epic SW-F380, story SW-7280).
//!
//! Owns the product/runtime asset boundary for the baked zero-text super-resolution bundle
//! (`kandinskylab/Kandinsky-ImageSR-2.0` @ `124c46dec91d01085e2f13cb791bb8ca04ff5722`):
//!
//! * **pinned closure** ([`KANDINSKY_IMAGESR_MODEL_ID`], [`KANDINSKY_IMAGESR_REPO`],
//!   [`KANDINSKY_IMAGESR_REVISION`], [`KANDINSKY_IMAGESR_FILES`]) — anchored directly to
//!   `gen_core_kandinsky_imagesr` and verified by test against
//!   `builtin_model_pin("kandinsky_imagesr_2")`;
//! * **cache-only local-path resolution** ([`resolve_kandinsky_imagesr_dir`],
//!   [`build_kandinsky_imagesr_load_spec`]) — resolves all six pinned files strictly from
//!   installed local paths with zero runtime downloads, checks non-empty/valid `SOURCE.json`
//!   provenance, structurally validates safetensors headers without reading multi-GiB bodies, and
//!   runs `gen_core_kandinsky_imagesr::ImageSrResources::from_spec` to enforce every structural
//!   and cross-component invariant before anything loads;
//! * **checked memory & output bounds** ([`check_output_bounds`], [`needed_gb`],
//!   [`min_memory_gb`]) — derived from `gen_core_kandinsky_imagesr` plus the declared per-lane
//!   device floors mirrored in `config/manifests/registry/evidence.json` (ready for `SW-7281`
//!   worker execution).

use std::path::{Path, PathBuf};

use gen_core::runtime::{LoadSpec, WeightsSource};
use gen_core_kandinsky_imagesr::{
    estimate_canvas_bytes, estimate_working_memory_bytes, ImageSrResources, COMPONENT_MODEL_INDEX,
    COMPONENT_TRANSFORMER, COMPONENT_TRANSFORMER_CONFIG, COMPONENT_VAE, COMPONENT_VAE_CONFIG,
    CONFIG_JSON_FILE, DEFAULT_TILE_BATCH_SIZE, DEFAULT_TILE_SIZE, MAX_OUTPUT_DIMENSION,
    MAX_OUTPUT_PIXELS, MODEL_ID, MODEL_INDEX_FILE, TRANSFORMER_SUBDIR, UPSTREAM_WEIGHTS_REPO,
    UPSTREAM_WEIGHTS_REVISION, VAE_SUBDIR, WEIGHTS_SAFETENSORS_FILE,
};
use serde_json::Value;

use crate::{Settings, WorkerError, WorkerResult};

/// Registered transform id and builtin catalog id.
pub const KANDINSKY_IMAGESR_MODEL_ID: &str = MODEL_ID;

/// Pinned upstream Hugging Face repository (`MIT` transformer + bundled `Apache-2.0` FLUX.1-schnell VAE).
pub const KANDINSKY_IMAGESR_REPO: &str = UPSTREAM_WEIGHTS_REPO;

/// Pinned 40-hex commit SHA on [`KANDINSKY_IMAGESR_REPO`].
pub const KANDINSKY_IMAGESR_REVISION: &str = UPSTREAM_WEIGHTS_REVISION;

/// Relative filename of the upstream provenance manifest (`SOURCE.json`).
pub const KANDINSKY_IMAGESR_SOURCE_FILE: &str = "SOURCE.json";

/// Exact six pinned files installed by the `kandinsky_imagesr_2` Model Manager entry.
pub const KANDINSKY_IMAGESR_FILES: [&str; 6] = [
    MODEL_INDEX_FILE,
    KANDINSKY_IMAGESR_SOURCE_FILE,
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
];

/// Display label shown in Model Manager and user-facing install/repair guidance.
pub const KANDINSKY_IMAGESR_DISPLAY_NAME: &str = "Kandinsky ImageSR 2.0";

/// Optional explicit local-path component overrides for [`build_kandinsky_imagesr_load_spec`].
///
/// Every override is a strictly local filesystem path — no URLs, Hugging Face repo identifiers,
/// or runtime downloads are ever accepted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KandinskyComponentOverrides {
    pub model_index: Option<PathBuf>,
    pub source_json: Option<PathBuf>,
    /// Either a transformer `.safetensors` file or a directory holding `diffusion_pytorch_model.safetensors`
    /// (and `config.json` when `transformer_config` is omitted).
    pub transformer: Option<PathBuf>,
    pub transformer_config: Option<PathBuf>,
    /// Either a VAE `.safetensors` file or a directory holding `diffusion_pytorch_model.safetensors`
    /// (and `config.json` when `vae_config` is omitted).
    pub vae: Option<PathBuf>,
    pub vae_config: Option<PathBuf>,
}

/// Validated, local-only installation ready to pass into either native lane (`mlx` or `candle`).
#[derive(Clone, Debug)]
pub struct ResolvedKandinskyInstall {
    pub snapshot_dir: PathBuf,
    pub source_json_path: PathBuf,
    pub load_spec: LoadSpec,
    pub resources: ImageSrResources,
}

/// Native execution lane for Kandinsky ImageSR 2.0 memory floors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KandinskyLane {
    /// Apple Silicon unified memory (MLX).
    Mlx,
    /// Dedicated NVIDIA VRAM (Candle/CUDA).
    Candle,
}

impl KandinskyLane {
    pub const fn this_build() -> Self {
        if cfg!(target_os = "macos") {
            Self::Mlx
        } else {
            Self::Candle
        }
    }
}

/// Conservative per-lane working-set floor (GiB) before the worker gate reserve:
///
/// * MLX BF16 real-weight peak measured at 15.90 GiB with staged VAE evaluation -> 16 GiB floor
///   (+ 2 GiB unified reserve = 18 GiB `minMemoryGb` in `evidence.json`).
/// * Candle CUDA BF16 working set (~7.54 GiB weights + tile activations) -> 12 GiB floor
///   (+ 2 GiB VRAM reserve = 14 GiB `minMemoryGb` in `evidence.json`).
pub const MLX_FLOOR_GB: f64 = 16.0;
pub const CANDLE_FLOOR_GB: f64 = 12.0;

/// Reserve each lane's memory gate keeps free on top of the floor (2 GiB in this worker).
pub const MLX_RESERVE_GB: f64 = crate::fit_gate::LEGACY_UNIFIED_FALLBACK_RESERVE_GB;
pub const CANDLE_RESERVE_GB: f64 = crate::fit_gate::dedicated_vram_reserve().gb;

const BYTES_PER_GIB: f64 = crate::fit_gate::BYTES_PER_GIB;

/// Total memory guidance (floor + reserve, GiB) matching `config/manifests/registry/evidence.json`.
pub const fn min_memory_gb(lane: KandinskyLane) -> f64 {
    match lane {
        KandinskyLane::Mlx => MLX_FLOOR_GB + MLX_RESERVE_GB,
        KandinskyLane::Candle => CANDLE_FLOOR_GB + CANDLE_RESERVE_GB,
    }
}

/// Validate that `(out_w, out_h)` is non-zero and within `gen_core_kandinsky_imagesr` bounds,
/// returning the checked F32 accumulation canvas byte size (`out_w * out_h * 16`).
pub fn check_output_bounds(out_w: u32, out_h: u32) -> WorkerResult<u64> {
    if out_w == 0 || out_h == 0 {
        return Err(WorkerError::InvalidPayload(format!(
            "{KANDINSKY_IMAGESR_DISPLAY_NAME}: output dimensions must be positive, got {out_w}x{out_h}."
        )));
    }
    let pixels = u64::from(out_w).checked_mul(u64::from(out_h)).ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "{KANDINSKY_IMAGESR_DISPLAY_NAME}: output dimensions {out_w}x{out_h} overflow pixel bounds."
        ))
    })?;
    if out_w > MAX_OUTPUT_DIMENSION || out_h > MAX_OUTPUT_DIMENSION || pixels > MAX_OUTPUT_PIXELS {
        return Err(WorkerError::InvalidPayload(format!(
            "{KANDINSKY_IMAGESR_DISPLAY_NAME}: output size {out_w}x{out_h} ({pixels} px) exceeds \
             the maximum supported {MAX_OUTPUT_DIMENSION}px-per-side / {MAX_OUTPUT_PIXELS}-pixel \
             output budget. Choose a smaller upscale factor or smaller source image."
        )));
    }
    estimate_canvas_bytes(out_w, out_h).ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "{KANDINSKY_IMAGESR_DISPLAY_NAME}: output canvas bytes overflowed for {out_w}x{out_h}."
        ))
    })
}

/// Checked memory requirement (GiB, excluding the lane reserve) for an output of `(out_w, out_h)`
/// tiled at `tile_size` with `tile_batch_size`.
///
/// * On unified memory (`Mlx`), host accumulation canvas and tile batch buffers beyond the
///   single-tile `1024x1024` reference baseline draw from the same pool as weights and are added
///   to [`MLX_FLOOR_GB`].
/// * On dedicated VRAM (`Candle`), the host accumulation canvas lives in system RAM and the GPU
///   working set is per-tile bounded at [`CANDLE_FLOOR_GB`].
pub fn needed_gb(
    lane: KandinskyLane,
    out_w: u32,
    out_h: u32,
    tile_size: u32,
    tile_batch_size: u32,
) -> WorkerResult<f64> {
    check_output_bounds(out_w, out_h)?;
    if tile_size == 0 || tile_batch_size == 0 {
        return Err(WorkerError::InvalidPayload(format!(
            "{KANDINSKY_IMAGESR_DISPLAY_NAME}: tile_size ({tile_size}) and tile_batch_size \
             ({tile_batch_size}) must be positive."
        )));
    }
    let working = estimate_working_memory_bytes(out_w, out_h, tile_size, tile_batch_size)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "{KANDINSKY_IMAGESR_DISPLAY_NAME}: working memory estimate overflowed for \
                 {out_w}x{out_h} (tile {tile_size}, batch {tile_batch_size})."
            ))
        })?;
    let reference = estimate_working_memory_bytes(
        DEFAULT_TILE_SIZE,
        DEFAULT_TILE_SIZE,
        DEFAULT_TILE_SIZE,
        DEFAULT_TILE_BATCH_SIZE,
    )
    .expect("reference 1024x1024 working memory fits in u64");
    Ok(match lane {
        KandinskyLane::Mlx => {
            let extra = working.saturating_sub(reference);
            MLX_FLOOR_GB + extra as f64 / BYTES_PER_GIB
        }
        KandinskyLane::Candle => CANDLE_FLOOR_GB,
    })
}

/// Resolve the pinned `kandinsky_imagesr_2` snapshot from the local Hugging Face cache — **strictly
/// cache-only**, with zero hidden runtime downloads.
///
/// Uses the shared pinned-snapshot contract (`huggingface_pinned_snapshot_dir`) for
/// `kandinskylab/Kandinsky-ImageSR-2.0` @ `124c46dec91d01085e2f13cb791bb8ca04ff5722`, then
/// validates all six pinned files and returns a [`LoadSpec`] + [`ImageSrResources`] accepted
/// identically by both MLX and Candle native providers.
pub fn resolve_kandinsky_imagesr_dir(
    settings: &Settings,
) -> WorkerResult<ResolvedKandinskyInstall> {
    let Some(snapshot_dir) = crate::model_jobs::huggingface_pinned_snapshot_dir(
        &settings.data_dir,
        KANDINSKY_IMAGESR_REPO,
        KANDINSKY_IMAGESR_REVISION,
    ) else {
        return Err(not_installed_error(None));
    };
    build_kandinsky_imagesr_load_spec(&snapshot_dir, &KandinskyComponentOverrides::default())
}

/// Build and validate a local-only [`LoadSpec`] + [`ImageSrResources`] from `snapshot_dir` plus
/// any explicit local component overrides.
///
/// Validation checks run before any weights are loaded:
/// 1. Every required file (`model_index.json`, `SOURCE.json`, `transformer/config.json`,
///    `transformer/diffusion_pytorch_model.safetensors`, `vae/config.json`,
///    `vae/diffusion_pytorch_model.safetensors`) must exist as a non-empty regular file; missing
///    or empty files are all reported together in one actionable error.
/// 2. `SOURCE.json` must parse as valid UTF-8 JSON recording `"zero_text_baked": true` and a
///    non-empty `"vae_source"`.
/// 3. Both `.safetensors` weight files must pass bounded structural header validation (catches
///    truncated/placeholder downloads without reading multi-GiB tensor payloads).
/// 4. `gen_core_kandinsky_imagesr::ImageSrResources::from_spec(&load_spec)` must validate all
///    JSON configs and cross-component invariants (transformer visual dims vs VAE latent channels,
///    `tile_size == baked_latent_size * 8`, default timesteps present in `baked_timesteps`).
pub fn build_kandinsky_imagesr_load_spec(
    snapshot_dir: &Path,
    overrides: &KandinskyComponentOverrides,
) -> WorkerResult<ResolvedKandinskyInstall> {
    if !snapshot_dir.is_dir() {
        return Err(not_installed_error(Some(snapshot_dir)));
    }

    let model_index_path = overrides
        .model_index
        .clone()
        .unwrap_or_else(|| snapshot_dir.join(MODEL_INDEX_FILE));
    let source_json_path = overrides
        .source_json
        .clone()
        .unwrap_or_else(|| snapshot_dir.join(KANDINSKY_IMAGESR_SOURCE_FILE));

    let (transformer_weights_path, transformer_config_default) = resolve_component_pair(
        snapshot_dir,
        TRANSFORMER_SUBDIR,
        overrides.transformer.as_deref(),
    );
    let transformer_config_path = overrides
        .transformer_config
        .clone()
        .unwrap_or(transformer_config_default);

    let (vae_weights_path, vae_config_default) =
        resolve_component_pair(snapshot_dir, VAE_SUBDIR, overrides.vae.as_deref());
    let vae_config_path = overrides.vae_config.clone().unwrap_or(vae_config_default);

    let required: [(&str, &Path); 6] = [
        (MODEL_INDEX_FILE, &model_index_path),
        (KANDINSKY_IMAGESR_SOURCE_FILE, &source_json_path),
        ("transformer/config.json", &transformer_config_path),
        (
            "transformer/diffusion_pytorch_model.safetensors",
            &transformer_weights_path,
        ),
        ("vae/config.json", &vae_config_path),
        ("vae/diffusion_pytorch_model.safetensors", &vae_weights_path),
    ];

    let mut missing = Vec::new();
    let mut empty = Vec::new();
    for (label, path) in required {
        match std::fs::metadata(path) {
            Ok(meta) if meta.is_file() => {
                if meta.len() == 0 {
                    empty.push(label);
                }
            }
            _ => missing.push(label),
        }
    }

    if missing.len() == required.len() {
        return Err(not_installed_error(Some(snapshot_dir)));
    }
    if !missing.is_empty() {
        return Err(WorkerError::InvalidPayload(format!(
            "The {KANDINSKY_IMAGESR_DISPLAY_NAME} install is incomplete: missing {} in {} \
             (expected {KANDINSKY_IMAGESR_REPO}@{KANDINSKY_IMAGESR_REVISION}). Repair \
             \"{KANDINSKY_IMAGESR_DISPLAY_NAME}\" in the Model Manager.",
            missing.join(", "),
            snapshot_dir.display(),
        )));
    }
    if !empty.is_empty() {
        return Err(WorkerError::InvalidPayload(format!(
            "The {KANDINSKY_IMAGESR_DISPLAY_NAME} install is corrupt: empty file(s) {} in {}. \
             Repair \"{KANDINSKY_IMAGESR_DISPLAY_NAME}\" in the Model Manager.",
            empty.join(", "),
            snapshot_dir.display(),
        )));
    }

    validate_source_json(&source_json_path)?;
    validate_safetensors_weight(
        &transformer_weights_path,
        "transformer/diffusion_pytorch_model.safetensors",
    )?;
    validate_safetensors_weight(&vae_weights_path, "vae/diffusion_pytorch_model.safetensors")?;

    let mut load_spec = LoadSpec::new(WeightsSource::Dir(snapshot_dir.to_path_buf()));
    if let Some(path) = &overrides.model_index {
        load_spec =
            load_spec.with_component(COMPONENT_MODEL_INDEX, WeightsSource::File(path.clone()));
    }
    if let Some(path) = &overrides.transformer {
        let source = if path.is_dir() {
            WeightsSource::Dir(path.clone())
        } else {
            WeightsSource::File(path.clone())
        };
        load_spec = load_spec.with_component(COMPONENT_TRANSFORMER, source);
    }
    if let Some(path) = &overrides.transformer_config {
        load_spec = load_spec.with_component(
            COMPONENT_TRANSFORMER_CONFIG,
            WeightsSource::File(path.clone()),
        );
    }
    if let Some(path) = &overrides.vae {
        let source = if path.is_dir() {
            WeightsSource::Dir(path.clone())
        } else {
            WeightsSource::File(path.clone())
        };
        load_spec = load_spec.with_component(COMPONENT_VAE, source);
    }
    if let Some(path) = &overrides.vae_config {
        load_spec =
            load_spec.with_component(COMPONENT_VAE_CONFIG, WeightsSource::File(path.clone()));
    }

    let resources = ImageSrResources::from_spec(&load_spec).map_err(|error| {
        WorkerError::InvalidPayload(format!(
            "{KANDINSKY_IMAGESR_DISPLAY_NAME} component set is invalid or incompatible ({error}). \
             Repair \"{KANDINSKY_IMAGESR_DISPLAY_NAME}\" in the Model Manager."
        ))
    })?;

    Ok(ResolvedKandinskyInstall {
        snapshot_dir: snapshot_dir.to_path_buf(),
        source_json_path,
        load_spec,
        resources,
    })
}

fn resolve_component_pair(
    snapshot_dir: &Path,
    subdir: &str,
    override_path: Option<&Path>,
) -> (PathBuf, PathBuf) {
    let default_dir = snapshot_dir.join(subdir);
    match override_path {
        Some(path) if path.is_dir() => (
            path.join(WEIGHTS_SAFETENSORS_FILE),
            path.join(CONFIG_JSON_FILE),
        ),
        Some(path) => (path.to_path_buf(), default_dir.join(CONFIG_JSON_FILE)),
        None => (
            default_dir.join(WEIGHTS_SAFETENSORS_FILE),
            default_dir.join(CONFIG_JSON_FILE),
        ),
    }
}

fn not_installed_error(dir: Option<&Path>) -> WorkerError {
    let location = dir
        .map(|d| format!(" (checked {})", d.display()))
        .unwrap_or_default();
    WorkerError::InvalidPayload(format!(
        "{KANDINSKY_IMAGESR_DISPLAY_NAME} is not installed{location}. Install \
         \"{KANDINSKY_IMAGESR_DISPLAY_NAME}\" from the Model Manager \
         ({KANDINSKY_IMAGESR_REPO}@{KANDINSKY_IMAGESR_REVISION}, ~7.54 GB; includes baked \
         zero-text transformer and FLUX.1-schnell VAE, no text encoder)."
    ))
}

fn validate_source_json(path: &Path) -> WorkerResult<()> {
    let bytes = std::fs::read(path).map_err(|error| {
        WorkerError::InvalidPayload(format!(
            "{KANDINSKY_IMAGESR_DISPLAY_NAME}: could not read {KANDINSKY_IMAGESR_SOURCE_FILE} at \
             {}: {error}. Repair \"{KANDINSKY_IMAGESR_DISPLAY_NAME}\" in the Model Manager.",
            path.display()
        ))
    })?;
    let text = std::str::from_utf8(&bytes).map_err(|error| {
        WorkerError::InvalidPayload(format!(
            "{KANDINSKY_IMAGESR_DISPLAY_NAME}: {KANDINSKY_IMAGESR_SOURCE_FILE} is not valid UTF-8 \
             ({error}). Repair \"{KANDINSKY_IMAGESR_DISPLAY_NAME}\" in the Model Manager."
        ))
    })?;
    let value: Value = serde_json::from_str(text).map_err(|error| {
        WorkerError::InvalidPayload(format!(
            "{KANDINSKY_IMAGESR_DISPLAY_NAME}: invalid {KANDINSKY_IMAGESR_SOURCE_FILE} ({error}). \
             Repair \"{KANDINSKY_IMAGESR_DISPLAY_NAME}\" in the Model Manager."
        ))
    })?;
    let Some(obj) = value.as_object() else {
        return Err(WorkerError::InvalidPayload(format!(
            "{KANDINSKY_IMAGESR_DISPLAY_NAME}: {KANDINSKY_IMAGESR_SOURCE_FILE} must be a JSON \
             object. Repair \"{KANDINSKY_IMAGESR_DISPLAY_NAME}\" in the Model Manager."
        )));
    };
    if obj.get("zero_text_baked").and_then(Value::as_bool) != Some(true) {
        return Err(WorkerError::InvalidPayload(format!(
            "{KANDINSKY_IMAGESR_DISPLAY_NAME}: {KANDINSKY_IMAGESR_SOURCE_FILE} does not declare \
             \"zero_text_baked\": true (incompatible checkpoint). Repair \
             \"{KANDINSKY_IMAGESR_DISPLAY_NAME}\" in the Model Manager."
        )));
    }
    let has_vae_source = obj
        .get("vae_source")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    if !has_vae_source {
        return Err(WorkerError::InvalidPayload(format!(
            "{KANDINSKY_IMAGESR_DISPLAY_NAME}: {KANDINSKY_IMAGESR_SOURCE_FILE} is missing a \
             non-empty \"vae_source\" provenance field. Repair \"{KANDINSKY_IMAGESR_DISPLAY_NAME}\" \
             in the Model Manager."
        )));
    }
    Ok(())
}

fn validate_safetensors_weight(path: &Path, label: &str) -> WorkerResult<()> {
    if !sceneworks_core::safetensors::file_is_structurally_valid(path) {
        return Err(WorkerError::InvalidPayload(format!(
            "The {KANDINSKY_IMAGESR_DISPLAY_NAME} install is corrupt: {label} ({}) is not a valid \
             safetensors file (truncated or malformed header). Repair \
             \"{KANDINSKY_IMAGESR_DISPLAY_NAME}\" in the Model Manager.",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const MODEL_INDEX_JSON: &str = r#"{
  "_class_name": "KandinskyImageSRPipeline",
  "_diffusers_version": "0.41.0",
  "transformer": ["kandinsky_image_sr", "KandinskyImageSRBakedTransformer3DModel"],
  "vae": ["diffusers", "AutoencoderKL"],
  "upscale_factors": [1, 2, 4],
  "one_step_t_by_factor": {"1": 0.05, "2": 0.15, "4": 0.244},
  "tile_size": 1024,
  "overlap": 0.25,
  "text_sequence_length": 4,
  "scale_factor": [1.0, 1.0, 1.0]
}"#;

    const SOURCE_JSON: &str = r#"{
  "vae_source": "black-forest-labs/FLUX.1-schnell",
  "zero_text_baked": true,
  "baked_timesteps": [0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38],
  "bake_latent_size": 128,
  "bake_tile_size": 1024,
  "x1_creativity_timesteps": [0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.1],
  "baked_visual_modulation": true
}"#;

    const TRANSFORMER_CONFIG_JSON: &str = r#"{
  "_class_name": "KandinskyImageSRBakedTransformer3DModel",
  "_diffusers_version": "0.41.0",
  "attention_type": "regular",
  "axes_dims": [32, 48, 48],
  "baked_latent_size": 128,
  "baked_timesteps": [0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38],
  "ff_dim": 10240,
  "in_visual_dim": 16,
  "model_dim": 2560,
  "num_visual_blocks": 50,
  "out_visual_dim": 16,
  "patch_size": [1, 2, 2],
  "time_dim": 512,
  "visual_cond": false,
  "baked_visual_modulation": true
}"#;

    const VAE_CONFIG_JSON: &str = r#"{
  "_class_name": "AutoencoderKL",
  "_diffusers_version": "0.41.0",
  "_name_or_path": "black-forest-labs/FLUX.1-schnell",
  "act_fn": "silu",
  "block_out_channels": [128, 256, 512, 512],
  "down_block_types": ["DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D"],
  "force_upcast": true,
  "in_channels": 3,
  "latent_channels": 16,
  "latents_mean": null,
  "latents_std": null,
  "layers_per_block": 2,
  "mid_block_add_attention": true,
  "norm_num_groups": 32,
  "out_channels": 3,
  "sample_size": 1024,
  "scaling_factor": 0.3611,
  "shift_factor": 0.1159,
  "up_block_types": ["UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D"],
  "use_post_quant_conv": false,
  "use_quant_conv": false
}"#;

    fn minimal_valid_safetensors(tensor_name: &str) -> Vec<u8> {
        let header = json!({
            tensor_name: {
                "dtype": "BF16",
                "shape": [1],
                "data_offsets": [0, 2]
            }
        });
        let header_bytes = serde_json::to_vec(&header).expect("serialize safetensors header");
        let mut out = Vec::with_capacity(8 + header_bytes.len() + 2);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&[0u8, 0u8]);
        out
    }

    fn isolate_hf_env() -> crate::test_env::EnvVars {
        crate::test_env::EnvVars::set(&[
            ("HF_HUB_CACHE", ""),
            ("HUGGINGFACE_HUB_CACHE", ""),
            ("HF_HOME", ""),
        ])
    }

    fn snapshot_dir(data_dir: &Path) -> PathBuf {
        sceneworks_core::hf_home::huggingface_repo_cache_path(data_dir, KANDINSKY_IMAGESR_REPO)
            .expect("repo cache path")
            .join("snapshots")
            .join(KANDINSKY_IMAGESR_REVISION)
    }

    fn stage_complete_install(root: &Path) {
        std::fs::create_dir_all(root.join(TRANSFORMER_SUBDIR)).unwrap();
        std::fs::create_dir_all(root.join(VAE_SUBDIR)).unwrap();
        std::fs::write(root.join(MODEL_INDEX_FILE), MODEL_INDEX_JSON).unwrap();
        std::fs::write(root.join(KANDINSKY_IMAGESR_SOURCE_FILE), SOURCE_JSON).unwrap();
        std::fs::write(
            root.join(TRANSFORMER_SUBDIR).join(CONFIG_JSON_FILE),
            TRANSFORMER_CONFIG_JSON,
        )
        .unwrap();
        std::fs::write(
            root.join(TRANSFORMER_SUBDIR).join(WEIGHTS_SAFETENSORS_FILE),
            minimal_valid_safetensors("visual_embeddings.in_layer.weight"),
        )
        .unwrap();
        std::fs::write(
            root.join(VAE_SUBDIR).join(CONFIG_JSON_FILE),
            VAE_CONFIG_JSON,
        )
        .unwrap();
        std::fs::write(
            root.join(VAE_SUBDIR).join(WEIGHTS_SAFETENSORS_FILE),
            minimal_valid_safetensors("encoder.conv_in.weight"),
        )
        .unwrap();
    }

    #[test]
    fn manifest_pin_matches_contract_and_resolver_closure() {
        let pin = crate::manifest_pins::builtin_model_pin(KANDINSKY_IMAGESR_MODEL_ID);
        assert_eq!(pin.repo, KANDINSKY_IMAGESR_REPO);
        assert_eq!(pin.repo, "kandinskylab/Kandinsky-ImageSR-2.0");
        assert_eq!(pin.revision, KANDINSKY_IMAGESR_REVISION);
        assert_eq!(pin.revision, "124c46dec91d01085e2f13cb791bb8ca04ff5722");

        let mut declared = pin.files.clone();
        declared.sort();
        let mut expected: Vec<String> = KANDINSKY_IMAGESR_FILES
            .iter()
            .map(|f| (*f).to_owned())
            .collect();
        expected.sort();
        assert_eq!(declared, expected);

        let entry = Value::Object(crate::test_env::shipped_catalog_entry(
            KANDINSKY_IMAGESR_MODEL_ID,
        ));
        assert_eq!(entry["type"], json!("utility"));
        assert_eq!(entry["family"], json!("kandinsky-imagesr"));
        assert_eq!(entry["macOnly"], json!(false));
        let downloads = entry["downloads"].as_array().unwrap();
        assert_eq!(
            downloads.len(),
            1,
            "baked zero-text checkpoint ships without any separate text-encoder co-requisite"
        );
        assert_eq!(downloads[0]["estimatedSizeBytes"], json!(8097600763u64));
    }

    #[test]
    fn declared_memory_floors_match_shipped_evidence() {
        let entry = Value::Object(crate::test_env::shipped_catalog_entry(
            KANDINSKY_IMAGESR_MODEL_ID,
        ));
        assert_eq!(
            entry["mlx"]["minMemoryGb"].as_f64(),
            Some(min_memory_gb(KandinskyLane::Mlx))
        );
        assert_eq!(
            entry["candle"]["minMemoryGb"].as_f64(),
            Some(min_memory_gb(KandinskyLane::Candle))
        );
        assert_eq!(entry["candle"]["measured"], json!(false));
    }

    #[test]
    fn valid_installed_snapshot_resolves_to_load_spec_accepted_by_contract() {
        let _env = isolate_hf_env();
        let temp = tempfile::tempdir().unwrap();
        let snap = snapshot_dir(temp.path());
        stage_complete_install(&snap);

        let resolved =
            resolve_kandinsky_imagesr_dir(&Settings::for_test(temp.path().to_path_buf()))
                .expect("complete pinned install must resolve");
        assert_eq!(resolved.snapshot_dir, snap);
        assert_eq!(resolved.resources.root_dir.as_deref(), Some(snap.as_path()));
        assert_eq!(resolved.resources.model_index.tile_size, 1024);
        assert_eq!(resolved.resources.transformer.num_visual_blocks, 50);
        assert_eq!(resolved.resources.vae.latent_channels, 16);

        // Round-trip the returned LoadSpec through the contract crate directly.
        let reparsed = ImageSrResources::from_spec(&resolved.load_spec)
            .expect("LoadSpec must be accepted by gen_core_kandinsky_imagesr");
        assert_eq!(reparsed, resolved.resources);
    }

    #[test]
    fn explicit_component_overrides_resolve_without_hidden_downloads() {
        let temp = tempfile::tempdir().unwrap();
        let snap = temp.path().join("snapshot");
        let alt_vae = temp.path().join("alt_vae");
        stage_complete_install(&snap);
        // Remove the in-snapshot VAE and provide an explicit local override dir instead.
        std::fs::remove_dir_all(snap.join(VAE_SUBDIR)).unwrap();
        std::fs::create_dir_all(&alt_vae).unwrap();
        std::fs::write(alt_vae.join(CONFIG_JSON_FILE), VAE_CONFIG_JSON).unwrap();
        std::fs::write(
            alt_vae.join(WEIGHTS_SAFETENSORS_FILE),
            minimal_valid_safetensors("decoder.conv_out.weight"),
        )
        .unwrap();

        let resolved = build_kandinsky_imagesr_load_spec(
            &snap,
            &KandinskyComponentOverrides {
                vae: Some(alt_vae.clone()),
                ..Default::default()
            },
        )
        .expect("explicit local VAE dir override should resolve cleanly");
        assert_eq!(
            resolved.resources.vae_weights_path,
            alt_vae.join(WEIGHTS_SAFETENSORS_FILE)
        );
        assert_eq!(
            resolved.resources.vae_config_path,
            alt_vae.join(CONFIG_JSON_FILE)
        );
    }

    #[test]
    fn missing_or_empty_snapshot_returns_actionable_not_installed_error() {
        let _env = isolate_hf_env();
        let temp = tempfile::tempdir().unwrap();
        let err = resolve_kandinsky_imagesr_dir(&Settings::for_test(temp.path().to_path_buf()))
            .expect_err("absent snapshot must fail");
        let text = err.to_string();
        assert!(
            text.contains("not installed") && text.contains(KANDINSKY_IMAGESR_DISPLAY_NAME),
            "{text}"
        );

        // Empty directory also reports not installed.
        let empty_dir = temp.path().join("empty_snapshot");
        std::fs::create_dir_all(&empty_dir).unwrap();
        let err =
            build_kandinsky_imagesr_load_spec(&empty_dir, &KandinskyComponentOverrides::default())
                .expect_err("empty dir must fail");
        let text = err.to_string();
        assert!(
            text.contains("not installed") && text.contains("Model Manager"),
            "{text}"
        );
    }

    #[test]
    fn missing_transformer_vae_or_model_index_names_exact_missing_files() {
        for missing_rel in [
            "transformer/diffusion_pytorch_model.safetensors",
            "vae/diffusion_pytorch_model.safetensors",
            "model_index.json",
            "SOURCE.json",
        ] {
            let temp = tempfile::tempdir().unwrap();
            let snap = temp.path().join("snap");
            stage_complete_install(&snap);
            std::fs::remove_file(snap.join(missing_rel)).unwrap();

            let err =
                build_kandinsky_imagesr_load_spec(&snap, &KandinskyComponentOverrides::default())
                    .expect_err("incomplete install must fail");
            let text = err.to_string();
            assert!(
                text.contains("incomplete")
                    && text.contains(missing_rel)
                    && text.contains("Repair"),
                "for {missing_rel}, got: {text}"
            );
        }
    }

    #[test]
    fn corrupt_or_incompatible_config_and_weights_fail_with_actionable_error() {
        // 1. Incompatible transformer/config.json (mismatched in_visual_dim != VAE latent_channels).
        let temp = tempfile::tempdir().unwrap();
        let snap = temp.path().join("bad_config");
        stage_complete_install(&snap);
        let bad_tf =
            TRANSFORMER_CONFIG_JSON.replace("\"in_visual_dim\": 16", "\"in_visual_dim\": 32");
        std::fs::write(snap.join("transformer/config.json"), bad_tf).unwrap();
        let err = build_kandinsky_imagesr_load_spec(&snap, &KandinskyComponentOverrides::default())
            .expect_err("incompatible transformer config must fail");
        let text = err.to_string();
        assert!(
            text.contains("incompatible")
                && text.contains("latent_channels")
                && text.contains("Model Manager"),
            "{text}"
        );

        // 2. Corrupt/truncated safetensors file.
        let snap_corrupt = temp.path().join("corrupt_weights");
        stage_complete_install(&snap_corrupt);
        std::fs::write(
            snap_corrupt.join("transformer/diffusion_pytorch_model.safetensors"),
            b"not-a-safetensors-file",
        )
        .unwrap();
        let err = build_kandinsky_imagesr_load_spec(
            &snap_corrupt,
            &KandinskyComponentOverrides::default(),
        )
        .expect_err("corrupt safetensors must fail");
        let text = err.to_string();
        assert!(
            text.contains("corrupt") && text.contains("safetensors") && text.contains("Repair"),
            "{text}"
        );

        // 3. Incompatible SOURCE.json (zero_text_baked: false).
        let snap_src = temp.path().join("bad_source");
        stage_complete_install(&snap_src);
        std::fs::write(
            snap_src.join(KANDINSKY_IMAGESR_SOURCE_FILE),
            r#"{"vae_source": "black-forest-labs/FLUX.1-schnell", "zero_text_baked": false}"#,
        )
        .unwrap();
        let err =
            build_kandinsky_imagesr_load_spec(&snap_src, &KandinskyComponentOverrides::default())
                .expect_err("non-baked SOURCE.json must fail");
        let text = err.to_string();
        assert!(
            text.contains("zero_text_baked") && text.contains("Repair"),
            "{text}"
        );
    }

    #[test]
    fn checked_memory_and_output_bounds_behave_per_lane() {
        assert_eq!(check_output_bounds(2048, 2048).unwrap(), 2048 * 2048 * 16);
        assert!(check_output_bounds(0, 1024).is_err());
        assert!(check_output_bounds(MAX_OUTPUT_DIMENSION + 1, 1024).is_err());
        assert!(check_output_bounds(10_000, 10_000).is_err());

        // Single-tile reference stays at the base floor on both lanes.
        assert_eq!(
            needed_gb(
                KandinskyLane::Mlx,
                DEFAULT_TILE_SIZE,
                DEFAULT_TILE_SIZE,
                DEFAULT_TILE_SIZE,
                DEFAULT_TILE_BATCH_SIZE,
            )
            .unwrap(),
            MLX_FLOOR_GB
        );
        assert_eq!(
            needed_gb(
                KandinskyLane::Candle,
                4096,
                4096,
                DEFAULT_TILE_SIZE,
                DEFAULT_TILE_BATCH_SIZE,
            )
            .unwrap(),
            CANDLE_FLOOR_GB
        );
        // Large output increases unified MLX requirement above MLX_FLOOR_GB.
        let large_mlx = needed_gb(
            KandinskyLane::Mlx,
            8192,
            8192,
            DEFAULT_TILE_SIZE,
            DEFAULT_TILE_BATCH_SIZE,
        )
        .unwrap();
        assert!(large_mlx > MLX_FLOOR_GB + 1.0, "got {large_mlx}");
    }
}
