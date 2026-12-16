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
use gen_core::{CancelFlag, KandinskyImageSrOptions, TargetSize, TransformRequest};
use gen_core_kandinsky_imagesr::{
    estimate_canvas_bytes, estimate_working_memory_bytes, ImageSrPlan, ImageSrResources,
    COMPONENT_MODEL_INDEX, COMPONENT_TRANSFORMER, COMPONENT_TRANSFORMER_CONFIG, COMPONENT_VAE,
    COMPONENT_VAE_CONFIG, CONFIG_JSON_FILE, DEFAULT_CREATIVITY, DEFAULT_TILE_BATCH_SIZE,
    DEFAULT_TILE_SIZE, MAX_OUTPUT_DIMENSION, MAX_OUTPUT_PIXELS, MODEL_ID, MODEL_INDEX_FILE,
    TRANSFORMER_SUBDIR, UPSTREAM_WEIGHTS_REPO, UPSTREAM_WEIGHTS_REVISION, VAE_SUBDIR,
    WEIGHTS_SAFETENSORS_FILE,
};
use sceneworks_core::kandinsky_imagesr::{KandinskyImageSrParams, KANDINSKY_IMAGESR_ENGINE};
use serde_json::{json, Value};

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

/// Conservative extra GPU VRAM (GiB) reserved per additional concurrent tile when
/// `tile_batch_size > 1` on Candle/CUDA, where batched VAE encode/decode and DiT activations
/// scale linearly with batch size.
pub const CANDLE_EXTRA_BATCH_TILE_GB: f64 = 3.0;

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
/// * On dedicated VRAM (`Candle`), the host accumulation canvas lives in system RAM; the GPU
///   working set starts at [`CANDLE_FLOOR_GB`] for a single tile and scales by
///   [`CANDLE_EXTRA_BATCH_TILE_GB`] for each additional concurrent tile in `tile_batch_size > 1`.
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
        KandinskyLane::Candle => {
            let extra_tiles = f64::from(tile_batch_size.saturating_sub(1));
            CANDLE_FLOOR_GB + extra_tiles * CANDLE_EXTRA_BATCH_TILE_GB
        }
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

// ---------------------------------------------------------------------------------------------
// Request building, admission, and native execution (SW-7281)
// ---------------------------------------------------------------------------------------------

/// Build the engine [`TransformRequest`] for one Kandinsky ImageSR 2.0 pass.
///
/// When `params.one_step_t` is absent, `creativity` resolves to `params.creativity.unwrap_or(4)`.
/// `seed`, `strength`, `steps`, and `color_fix` remain `None` (refused by the provider if set).
pub(crate) fn transform_request(
    image: gen_core::Image,
    factor: u8,
    params: &KandinskyImageSrParams,
    cancel: CancelFlag,
) -> TransformRequest {
    let creativity = if params.one_step_t.is_some() {
        None
    } else {
        Some(params.creativity.unwrap_or(DEFAULT_CREATIVITY))
    };
    TransformRequest {
        image,
        target: TargetSize::Scale(f32::from(factor)),
        kandinsky_imagesr: Some(KandinskyImageSrOptions {
            creativity,
            one_step_t: params.one_step_t,
            tile_size: params.tile_size,
            overlap: params.overlap,
            tile_batch_size: params.tile_batch_size,
        }),
        cancel,
        ..Default::default()
    }
}

/// Minimum-aware memory admission for Kandinsky ImageSR 2.0 (`SW-7281`).
///
/// Validates checked output bounds (`MAX_OUTPUT_DIMENSION` / `MAX_OUTPUT_PIXELS`) first — never
/// inheriting Real-ESRGAN's 8192 or SeedVR2's 4096 caps — then checks per-lane working memory
/// plus reserve against `total_gb` (unified memory on MLX, dedicated VRAM on Candle/CUDA).
#[allow(clippy::too_many_arguments)]
pub(crate) fn admission_with_minimum(
    lane: KandinskyLane,
    out_w: u32,
    out_h: u32,
    tile_size: u32,
    tile_batch_size: u32,
    total_gb: Option<f64>,
    minimum: Option<&crate::admission::ComputedMinimum>,
    exact_replay: Option<&sceneworks_core::admission::ExactReplayPin>,
) -> Result<Option<sceneworks_core::admission::MemoryWarning>, WorkerError> {
    let (backend, reserve) = match lane {
        KandinskyLane::Mlx => ("mlx", MLX_RESERVE_GB),
        KandinskyLane::Candle => ("candle", CANDLE_RESERVE_GB),
    };
    let needed = needed_gb(lane, out_w, out_h, tile_size, tile_batch_size)?;
    let resolved = crate::admission::utility::admit_kandinsky_imagesr_with_minimum(
        backend,
        needed,
        reserve,
        total_gb,
        None,
        minimum,
        exact_replay,
    );
    let crate::admission::AdmissionDecision::Refuse(refusal) = resolved.decision else {
        return Ok(resolved.warning);
    };
    let total_gb = total_gb.unwrap_or(0.0);
    let (memory, device, lever) = match lane {
        KandinskyLane::Mlx => (
            "unified memory",
            "this Mac",
            " Choose a smaller upscale factor or source image to shrink the output canvas, or run \
             on a Mac with more unified memory.",
        ),
        KandinskyLane::Candle => (
            "VRAM",
            "this GPU",
            " Kandinsky ImageSR tiles are a fixed 1024 px, so a smaller factor does not lower \
             model VRAM; run on a GPU with more VRAM.",
        ),
    };
    let message = format!(
        "{KANDINSKY_IMAGESR_DISPLAY_NAME} ({out_w}x{out_h}) needs ~{:.0} GB of {memory} plus a \
         {reserve:.0} GB reserve, but {device} has ~{total_gb:.0} GB.{lever}",
        needed.ceil(),
    );
    Err(crate::admission::refusal_to_worker_error(
        refusal.with_message(message),
    ))
}

/// Live lane memory budget (unified total on macOS MLX, physical/capped VRAM on Candle/CUDA).
pub(crate) async fn live_total_gb(settings: &Settings) -> Option<f64> {
    crate::iris_restore::live_total_gb(settings).await
}

/// Completed native Kandinsky ImageSR 2.0 pass: RGB pixels, validated plan, and provider execution
/// identity.
#[derive(Debug)]
pub(crate) struct KandinskyOutcome {
    pub image: image::RgbImage,
    pub plan: ImageSrPlan,
    pub execution: gen_core::generator::ExecutionIdentity,
}

/// Run Kandinsky ImageSR 2.0 through the shared resident [`crate::transform_cache`] (evicting any
/// resident generator or other transform before cold load), validating the request against the
/// installed bundle BEFORE entering the cache, forwarding real per-tile `Progress::Step` updates,
/// and honoring cooperative [`CancelFlag`] cancellation.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn upscale_image_using(
    loader: crate::iris_restore::TransformLoader,
    load_spec: LoadSpec,
    resources: &ImageSrResources,
    factor: u8,
    params: KandinskyImageSrParams,
    source: image::RgbImage,
    cancel: CancelFlag,
    on_tile: impl FnMut(u32, u32) + Send + 'static,
) -> WorkerResult<KandinskyOutcome> {
    let (width, height) = (source.width(), source.height());
    let request = transform_request(
        gen_core::Image {
            width,
            height,
            pixels: source.into_raw(),
        },
        factor,
        &params,
        cancel,
    );
    let plan = ImageSrPlan::from_request(&request, &resources.model_index, &resources.transformer)
        .map_err(|error| {
            crate::provider_error(error, |error| {
                WorkerError::InvalidPayload(format!("{KANDINSKY_IMAGESR_DISPLAY_NAME}: {error}"))
            })
        })?;
    let mut on_tile = on_tile;
    let completed = crate::transform_cache::with_cached_transform_using(
        KANDINSKY_IMAGESR_MODEL_ID,
        load_spec,
        "Kandinsky ImageSR 2.0 load",
        loader,
        move |transform| {
            transform.validate(&request).map_err(|error| {
                crate::classify_engine_error("Kandinsky ImageSR 2.0 refused the request", error)
            })?;
            transform
                .apply_with_execution_report(&request, &mut |progress| {
                    if let gen_core::Progress::Step { current, total } = progress {
                        on_tile(current, total);
                    }
                })
                .map_err(|error| match error {
                    gen_core::Error::Canceled => WorkerError::Canceled(
                        "Kandinsky ImageSR 2.0 upscale canceled by user.".to_owned(),
                    ),
                    other => {
                        crate::classify_engine_error("Kandinsky ImageSR 2.0 upscale failed", other)
                    }
                })
        },
    )
    .await?;
    let gen_core::CompletedTransform { image, execution } = completed;
    if (image.width, image.height) != (plan.output.width, plan.output.height) {
        return Err(WorkerError::Engine(format!(
            "{KANDINSKY_IMAGESR_DISPLAY_NAME} returned {}x{} but the plan promised {}x{}",
            image.width, image.height, plan.output.width, plan.output.height
        )));
    }
    let image =
        image::RgbImage::from_raw(image.width, image.height, image.pixels).ok_or_else(|| {
            WorkerError::Engine(format!(
                "{KANDINSKY_IMAGESR_DISPLAY_NAME} buffer size mismatch"
            ))
        })?;
    Ok(KandinskyOutcome {
        image,
        plan,
        execution,
    })
}

/// Sidecar `rawAdapterSettings.upscale` record describing one completed Kandinsky ImageSR 2.0 pass.
pub(crate) fn applied_settings_record(
    plan: &ImageSrPlan,
    params: &KandinskyImageSrParams,
) -> Value {
    let mut record = json!({
        "enabled": true,
        "engine": KANDINSKY_IMAGESR_ENGINE,
        "model": KANDINSKY_IMAGESR_MODEL_ID,
        "factor": plan.upscale_factor,
        "timestep": plan.timestep,
        "overlap": plan.overlap,
        "tileBatchSize": plan.tile_batch_size,
        "tileSize": plan.tile_size,
        "tileCount": plan.tile_count(),
        "sourceWidth": plan.source.width,
        "sourceHeight": plan.source.height,
        "width": plan.output.width,
        "height": plan.output.height,
    });
    if let Some(creativity) = plan.creativity {
        record["creativity"] = json!(creativity);
    } else if params.one_step_t.is_some() {
        record["oneStepT"] = json!(plan.timestep);
    }
    record
}

/// Portable `sceneworks:workflow` PNG chunk `upscale` overlay for a completed Kandinsky ImageSR
/// 2.0 pass (only reopenable recipe controls, keeping `creativity` and `oneStepT` mutually
/// exclusive).
pub(crate) fn kandinsky_upscale_overlay(
    plan: &ImageSrPlan,
    params: &KandinskyImageSrParams,
) -> Value {
    let mut overlay = json!({
        "enabled": true,
        "engine": KANDINSKY_IMAGESR_ENGINE,
        "factor": plan.upscale_factor,
    });
    if let Some(creativity) = plan.creativity {
        overlay["creativity"] = json!(creativity);
    } else if params.one_step_t.is_some() {
        overlay["oneStepT"] = json!(plan.timestep);
    }
    if let Some(overlap) = params.overlap {
        overlay["overlap"] = json!(overlap);
    }
    if let Some(tile_batch_size) = params.tile_batch_size {
        overlay["tileBatchSize"] = json!(tile_batch_size);
    }
    if let Some(tile_size) = params.tile_size {
        overlay["tileSize"] = json!(tile_size);
    }
    overlay
}

#[cfg(test)]
pub(crate) mod tests {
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
        // Candle VRAM scales linearly when tile_batch_size > 1.
        assert_eq!(
            needed_gb(KandinskyLane::Candle, 4096, 4096, DEFAULT_TILE_SIZE, 3,).unwrap(),
            CANDLE_FLOOR_GB + 2.0 * CANDLE_EXTRA_BATCH_TILE_GB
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

        // Distinct from Real-ESRGAN (8192px) and SeedVR2 (4096px): a 16384x4096 panorama stays
        // within Kandinsky's 16384px-per-side and 67,108,864-pixel budget.
        assert_eq!(
            check_output_bounds(16_384, 4096).unwrap(),
            16_384u64 * 4096 * 16
        );
    }

    #[test]
    fn portable_baked_timesteps_and_tile_size_match_inference_contract() {
        assert_eq!(
            sceneworks_core::kandinsky_imagesr::BAKED_TIMESTEPS,
            gen_core_kandinsky_imagesr::BAKED_TIMESTEPS
        );
        assert_eq!(
            sceneworks_core::kandinsky_imagesr::REQUIRED_TILE_SIZE,
            gen_core_kandinsky_imagesr::DEFAULT_TILE_SIZE
        );
    }

    #[test]
    fn admission_checks_per_lane_floor_without_inheriting_other_engines() {
        // Under-budget MLX refuses with Kandinsky-specific guidance.
        let err = admission_with_minimum(
            KandinskyLane::Mlx,
            2048,
            2048,
            DEFAULT_TILE_SIZE,
            DEFAULT_TILE_BATCH_SIZE,
            Some(12.0),
            None,
            None,
        )
        .expect_err("12 GB unified memory must refuse 18 GB MLX Kandinsky floor");
        let text = err.to_string();
        assert!(
            text.contains(KANDINSKY_IMAGESR_DISPLAY_NAME) && text.contains("unified memory"),
            "{text}"
        );

        // Sufficient MLX admits cleanly.
        assert!(admission_with_minimum(
            KandinskyLane::Mlx,
            2048,
            2048,
            DEFAULT_TILE_SIZE,
            DEFAULT_TILE_BATCH_SIZE,
            Some(24.0),
            None,
            None,
        )
        .is_ok());

        // Under-budget Candle refuses with VRAM guidance.
        let err = admission_with_minimum(
            KandinskyLane::Candle,
            2048,
            2048,
            DEFAULT_TILE_SIZE,
            DEFAULT_TILE_BATCH_SIZE,
            Some(10.0),
            None,
            None,
        )
        .expect_err("10 GB VRAM must refuse 14 GB Candle Kandinsky floor");
        let text = err.to_string();
        assert!(
            text.contains(KANDINSKY_IMAGESR_DISPLAY_NAME) && text.contains("VRAM"),
            "{text}"
        );

        // Sufficient Candle admits cleanly.
        assert!(admission_with_minimum(
            KandinskyLane::Candle,
            4096,
            4096,
            DEFAULT_TILE_SIZE,
            DEFAULT_TILE_BATCH_SIZE,
            Some(16.0),
            None,
            None,
        )
        .is_ok());

        // Output beyond Kandinsky bounds is refused upfront regardless of host RAM.
        let err = admission_with_minimum(
            KandinskyLane::Mlx,
            MAX_OUTPUT_DIMENSION + 1,
            1024,
            DEFAULT_TILE_SIZE,
            DEFAULT_TILE_BATCH_SIZE,
            Some(128.0),
            None,
            None,
        )
        .expect_err("over-bound dimensions must fail");
        assert!(err.to_string().contains("16384"), "{err}");
    }

    #[tokio::test]
    async fn stub_transform_runs_progress_execution_report_and_cancel() {
        use std::sync::{Arc, Mutex};

        struct StubKandinsky {
            descriptor: gen_core::TransformDescriptor,
            resources: ImageSrResources,
            cancel_after_first_tile: bool,
        }

        impl gen_core::Transform for StubKandinsky {
            fn descriptor(&self) -> &gen_core::TransformDescriptor {
                &self.descriptor
            }

            fn validate(&self, req: &TransformRequest) -> gen_core::Result<()> {
                ImageSrPlan::from_request(
                    req,
                    &self.resources.model_index,
                    &self.resources.transformer,
                )
                .map(|_| ())
            }

            fn apply(
                &self,
                req: &TransformRequest,
                on_progress: &mut dyn FnMut(gen_core::Progress),
            ) -> gen_core::Result<gen_core::Image> {
                let plan = ImageSrPlan::from_request(
                    req,
                    &self.resources.model_index,
                    &self.resources.transformer,
                )?;
                let total = plan.tile_count() as u32;
                for tile in 1..=total {
                    if req.cancel.is_cancelled() {
                        return Err(gen_core::Error::Canceled);
                    }
                    on_progress(gen_core::Progress::Step {
                        current: tile,
                        total,
                    });
                    if self.cancel_after_first_tile {
                        req.cancel.cancel();
                    }
                }
                if req.cancel.is_cancelled() {
                    return Err(gen_core::Error::Canceled);
                }
                let out_w = plan.output.width;
                let out_h = plan.output.height;
                Ok(gen_core::Image {
                    width: out_w,
                    height: out_h,
                    pixels: vec![127u8; (out_w * out_h * 3) as usize],
                })
            }

            fn apply_with_execution_report(
                &self,
                req: &TransformRequest,
                on_progress: &mut dyn FnMut(gen_core::Progress),
            ) -> gen_core::Result<gen_core::CompletedTransform> {
                let plan = ImageSrPlan::from_request(
                    req,
                    &self.resources.model_index,
                    &self.resources.transformer,
                )?;
                let image = self.apply(req, on_progress)?;
                let execution = gen_core_kandinsky_imagesr::completed_execution_identity(
                    &plan,
                    &image,
                    "stub",
                    "stub-kandinsky:v1",
                    json!({ "device": "stub_gpu" }),
                )?;
                gen_core::CompletedTransform::new(image, execution, self.descriptor())
            }
        }

        fn stub_descriptor() -> gen_core::TransformDescriptor {
            gen_core::TransformDescriptor {
                id: KANDINSKY_IMAGESR_MODEL_ID,
                family: "kandinsky_imagesr",
                backend: "stub",
                capabilities: gen_core::TransformCapabilities {
                    scale: true,
                    min_edge: false,
                    resolution: false,
                    max_scale: 4.0,
                    is_diffusion: false,
                    supports_strength: false,
                    mac_only: false,
                    default_scale: 2.0,
                    input_budget: None,
                    supports_color_fix: false,
                },
            }
        }

        fn load_ok(_id: &str, spec: &LoadSpec) -> gen_core::Result<Box<dyn gen_core::Transform>> {
            let resources = ImageSrResources::from_spec(spec)?;
            Ok(Box::new(StubKandinsky {
                descriptor: stub_descriptor(),
                resources,
                cancel_after_first_tile: false,
            }))
        }

        fn load_cancel(
            _id: &str,
            spec: &LoadSpec,
        ) -> gen_core::Result<Box<dyn gen_core::Transform>> {
            let resources = ImageSrResources::from_spec(spec)?;
            Ok(Box::new(StubKandinsky {
                descriptor: stub_descriptor(),
                resources,
                cancel_after_first_tile: true,
            }))
        }

        let temp = tempfile::tempdir().unwrap();
        let snap = temp.path().join("snap_run");
        stage_complete_install(&snap);
        let resolved =
            build_kandinsky_imagesr_load_spec(&snap, &KandinskyComponentOverrides::default())
                .unwrap();

        // 1. Multi-tile 4x run with creativity = 6 reports per-tile Progress::Step and execution identity.
        let source = image::RgbImage::from_pixel(512, 512, image::Rgb([10, 20, 30]));
        let params = KandinskyImageSrParams {
            creativity: Some(6),
            overlap: Some(0.25),
            tile_batch_size: Some(1),
            one_step_t: None,
            tile_size: Some(1024),
        };
        let ticks = Arc::new(Mutex::new(Vec::<(u32, u32)>::new()));
        let ticks_cb = ticks.clone();
        let outcome = upscale_image_using(
            load_ok,
            resolved.load_spec.clone(),
            &resolved.resources,
            4,
            params,
            source,
            CancelFlag::new(),
            move |cur, total| ticks_cb.lock().unwrap().push((cur, total)),
        )
        .await
        .expect("stub kandinsky 4x run succeeds");

        assert_eq!(
            (outcome.image.width(), outcome.image.height()),
            (2048, 2048)
        );
        assert_eq!(outcome.plan.creativity, Some(6));
        assert_eq!(outcome.plan.upscale_factor, 4);
        assert_eq!(outcome.plan.tile_size, 1024);
        let recorded_ticks = ticks.lock().unwrap().clone();
        assert!(
            recorded_ticks.len() > 1,
            "expected multi-tile progress: {recorded_ticks:?}"
        );
        assert_eq!(
            recorded_ticks.last().unwrap().0,
            recorded_ticks.last().unwrap().1
        );
        assert!(
            matches!(
                outcome.execution,
                gen_core::generator::ExecutionIdentity::Resolved { .. }
            ),
            "expected resolved execution report, got {:?}",
            outcome.execution
        );

        // Workflow share round-trip preserves creativity/overlap/tileBatchSize/tileSize and source dims.
        let job_payload = json!({
            "sourceAssetId": "src-asset-1",
            "engine": "kandinsky-imagesr",
            "factor": 4,
            "creativity": 6,
            "overlap": 0.25,
            "tileBatchSize": 1,
            "tileSize": 1024,
        })
        .as_object()
        .cloned()
        .unwrap();
        let share = crate::image_jobs::standalone_kandinsky_workflow_share(
            &job_payload,
            &outcome.plan,
            &params,
        )
        .expect("standalone workflow share");
        let serialized = serde_json::to_value(&share).unwrap();
        let parsed = sceneworks_core::workflow_share::parse_workflow_share(&serialized).unwrap();
        let up = parsed.upscale.expect("upscale block survives round-trip");
        assert_eq!(up.engine.as_deref(), Some("kandinsky-imagesr"));
        assert_eq!(up.factor, Some(4));
        assert_eq!(up.creativity, Some(6));
        assert_eq!(up.one_step_t, None);
        assert_eq!(up.overlap, Some(0.25));
        assert_eq!(up.tile_batch_size, Some(1));
        assert_eq!(up.tile_size, Some(1024));
        assert_eq!(parsed.width, Some(512));
        assert_eq!(parsed.height, Some(512));

        // 2. Cooperative cancellation returns WorkerError::Canceled.
        let snap_cancel = temp.path().join("snap_cancel");
        stage_complete_install(&snap_cancel);
        let resolved_cancel = build_kandinsky_imagesr_load_spec(
            &snap_cancel,
            &KandinskyComponentOverrides::default(),
        )
        .unwrap();
        let cancel_source = image::RgbImage::from_pixel(512, 512, image::Rgb([10, 20, 30]));
        let err = upscale_image_using(
            load_cancel,
            resolved_cancel.load_spec,
            &resolved_cancel.resources,
            4,
            KandinskyImageSrParams::default(),
            cancel_source,
            CancelFlag::new(),
            |_, _| {},
        )
        .await
        .expect_err("canceled run must return WorkerError::Canceled");
        assert!(matches!(err, WorkerError::Canceled(_)), "got {err:?}");
    }

    pub(crate) fn stage_pinned_install(data_dir: &Path) {
        stage_complete_install(&snapshot_dir(data_dir));
    }

    struct SharedStubKandinsky {
        descriptor: gen_core::TransformDescriptor,
        resources: ImageSrResources,
        cancel_after_first_tile: bool,
    }

    impl gen_core::Transform for SharedStubKandinsky {
        fn descriptor(&self) -> &gen_core::TransformDescriptor {
            &self.descriptor
        }

        fn validate(&self, req: &TransformRequest) -> gen_core::Result<()> {
            ImageSrPlan::from_request(
                req,
                &self.resources.model_index,
                &self.resources.transformer,
            )
            .map(|_| ())
        }

        fn apply(
            &self,
            req: &TransformRequest,
            on_progress: &mut dyn FnMut(gen_core::Progress),
        ) -> gen_core::Result<gen_core::Image> {
            let plan = ImageSrPlan::from_request(
                req,
                &self.resources.model_index,
                &self.resources.transformer,
            )?;
            let total = plan.tile_count().max(1) as u32;
            for tile in 1..=total {
                if req.cancel.is_cancelled() {
                    return Err(gen_core::Error::Canceled);
                }
                on_progress(gen_core::Progress::Step {
                    current: tile,
                    total,
                });
                if self.cancel_after_first_tile {
                    return Err(gen_core::Error::Canceled);
                }
            }
            let w = plan.output.width;
            let h = plan.output.height;
            let mut pixels = vec![0u8; (w * h * 3) as usize];
            for px in pixels.as_chunks_mut::<3>().0 {
                *px = [72, 144, 216];
            }
            Ok(gen_core::Image {
                width: w,
                height: h,
                pixels,
            })
        }

        fn apply_with_execution_report(
            &self,
            req: &TransformRequest,
            on_progress: &mut dyn FnMut(gen_core::Progress),
        ) -> gen_core::Result<gen_core::CompletedTransform> {
            let plan = ImageSrPlan::from_request(
                req,
                &self.resources.model_index,
                &self.resources.transformer,
            )?;
            let image = self.apply(req, on_progress)?;
            let execution = gen_core_kandinsky_imagesr::completed_execution_identity(
                &plan,
                &image,
                "stub",
                "stub-kandinsky:v1",
                json!({ "device": "stub_gpu" }),
            )?;
            gen_core::CompletedTransform::new(image, execution, self.descriptor())
        }
    }

    fn shared_stub_descriptor() -> gen_core::TransformDescriptor {
        gen_core::TransformDescriptor {
            id: KANDINSKY_IMAGESR_MODEL_ID,
            family: "kandinsky_imagesr",
            backend: "stub",
            capabilities: gen_core::TransformCapabilities {
                scale: true,
                min_edge: false,
                resolution: false,
                max_scale: 4.0,
                is_diffusion: false,
                supports_strength: false,
                mac_only: false,
                default_scale: 2.0,
                input_budget: None,
                supports_color_fix: false,
            },
        }
    }

    pub(crate) fn reporting_stub_loader(
        _id: &str,
        spec: &LoadSpec,
    ) -> gen_core::Result<Box<dyn gen_core::Transform>> {
        let resources = ImageSrResources::from_spec(spec)?;
        Ok(Box::new(SharedStubKandinsky {
            descriptor: shared_stub_descriptor(),
            resources,
            cancel_after_first_tile: false,
        }))
    }

    pub(crate) fn canceling_stub_loader(
        _id: &str,
        spec: &LoadSpec,
    ) -> gen_core::Result<Box<dyn gen_core::Transform>> {
        let resources = ImageSrResources::from_spec(spec)?;
        Ok(Box::new(SharedStubKandinsky {
            descriptor: shared_stub_descriptor(),
            resources,
            cancel_after_first_tile: true,
        }))
    }

    #[cfg(native_lane)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn standalone_kandinsky_job_handles_one_step_t_alpha_cancel_and_validation() {
        use crate::iris_restore::tests as harness;
        use sceneworks_core::project_store::ProjectStore;

        let _env = harness::isolate();
        let temp = tempfile::tempdir().unwrap();
        let data_dir = temp.path().join("data");
        stage_pinned_install(&data_dir);

        let store = ProjectStore::new(data_dir.clone(), "test");
        let project = store.create_project("Kandinsky Standalone").unwrap();
        let project_path = PathBuf::from(&project.path);
        let source_upload = temp.path().join("rgba_source.png");
        let mut rgba = image::RgbaImage::from_pixel(64, 48, image::Rgba([20, 40, 60, 128]));
        rgba.put_pixel(0, 0, image::Rgba([255, 0, 0, 0]));
        rgba.save(&source_upload).unwrap();
        let imported = store
            .import_asset(
                &project.id,
                sceneworks_core::project_store::UploadAsset {
                    filename: "rgba_source.png".to_owned(),
                    content_type: Some("image/png".to_owned()),
                    source_path: source_upload.clone(),
                    source_asset_id: None,
                    provenance: None,
                },
            )
            .unwrap();
        let source_id = imported["id"].as_str().unwrap().to_owned();

        // 1. Standalone 2x with explicit raw oneStepT + tileSize + RGBA source preserves alpha,
        //    lineage, execution report, and workflow chunk.
        let payload = json!({
            "projectId": project.id,
            "sourceAssetId": source_id,
            "engine": "kandinsky-imagesr",
            "factor": 2,
            "oneStepT": 0.21,
            "overlap": 0.25,
            "tileBatchSize": 1,
            "tileSize": 1024,
            "displayName": "Badge",
        });
        let job_value = harness::job_json("job-kandinsky-standalone", payload);
        let (api_url, posts) = harness::spawn_job_api(job_value.clone()).await;
        let mut settings = Settings::for_test(data_dir.clone());
        settings.api_url = api_url;
        let api = crate::ApiClient::new(&settings);
        let job: sceneworks_core::contracts::JobSnapshot =
            serde_json::from_value(job_value).unwrap();

        crate::upscale_jobs::run_kandinsky_imagesr_job_using(
            &api,
            &settings,
            &job,
            reporting_stub_loader,
        )
        .await
        .expect("standalone Kandinsky job succeeds");

        let recorded_posts = posts.lock().unwrap().clone();
        let completed = recorded_posts
            .iter()
            .find(|post| post["status"] == "completed")
            .expect("completed post");
        let asset = &completed["result"]["assetWrites"][0];
        assert_eq!(
            (asset["width"].as_u64(), asset["height"].as_u64()),
            (Some(128), Some(96))
        );
        assert_eq!(asset["sourceAssetId"], json!(source_id));
        assert_eq!(asset["parents"], json!([source_id]));
        assert_eq!(asset["workerExecutionReport"]["state"], json!("resolved"));
        assert_eq!(
            asset["rawAdapterSettings"]["upscale"]["oneStepT"],
            json!(0.21f32)
        );
        assert_eq!(
            asset["rawAdapterSettings"]["upscale"]["tileSize"],
            json!(1024)
        );
        assert!(asset["rawAdapterSettings"]["upscale"]
            .get("creativity")
            .is_none());

        let out_rel = asset
            .get("stagedMediaPath")
            .or_else(|| asset.get("mediaPath"))
            .and_then(Value::as_str)
            .expect("staged or final media path");
        let out_abs = project_path.join(out_rel);
        let decoded = image::open(&out_abs).unwrap();
        assert!(
            decoded.color().has_alpha(),
            "upscaled RGBA source must keep alpha channel"
        );
        assert_eq!((decoded.width(), decoded.height()), (128, 96));
        let share = sceneworks_core::workflow_png::read_workflow_chunk_file(&out_abs)
            .unwrap()
            .expect("standalone PNG embeds sceneworks:workflow");
        let up = share.upscale.expect("workflow upscale");
        assert_eq!(up.creativity, None);
        assert!((up.one_step_t.unwrap() - 0.21).abs() < 1e-6);
        assert_eq!(up.tile_size, Some(1024));

        // 2. Malformed non-integer factor is rejected rather than coerced to 2.
        let bad_factor_job: sceneworks_core::contracts::JobSnapshot =
            serde_json::from_value(harness::job_json(
                "job-kandinsky-bad-factor",
                json!({
                    "projectId": project.id,
                    "sourceAssetId": source_id,
                    "engine": "kandinsky-imagesr",
                    "factor": "4",
                }),
            ))
            .unwrap();
        let err = crate::upscale_jobs::run_kandinsky_imagesr_job_using(
            &api,
            &settings,
            &bad_factor_job,
            reporting_stub_loader,
        )
        .await
        .expect_err("string factor must be refused");
        assert!(matches!(err, WorkerError::InvalidPayload(_)), "got {err:?}");

        // 2b. Non-square JPEG with EXIF Orientation 6 (Rotate90) is decoded upright before upscaling.
        let rotated_upload = temp.path().join("exif_orient6_40x20.jpg");
        std::fs::write(&rotated_upload, harness::rotated_jpeg(40, 20)).unwrap();
        let rotated_imported = store
            .import_asset(
                &project.id,
                sceneworks_core::project_store::UploadAsset {
                    filename: "exif_orient6_40x20.jpg".to_owned(),
                    content_type: Some("image/jpeg".to_owned()),
                    source_path: rotated_upload,
                    source_asset_id: None,
                    provenance: None,
                },
            )
            .unwrap();
        let rotated_source_id = rotated_imported["id"].as_str().unwrap().to_owned();
        let rotated_job_val = harness::job_json(
            "job-kandinsky-exif-6",
            json!({
                "projectId": project.id,
                "sourceAssetId": rotated_source_id,
                "engine": "kandinsky-imagesr",
                "factor": 2,
                "creativity": 4,
            }),
        );
        let (rot_api_url, rot_posts) = harness::spawn_job_api(rotated_job_val.clone()).await;
        let mut rot_settings = settings.clone();
        rot_settings.api_url = rot_api_url;
        let rot_api = crate::ApiClient::new(&rot_settings);
        let rot_job: sceneworks_core::contracts::JobSnapshot =
            serde_json::from_value(rotated_job_val).unwrap();
        crate::upscale_jobs::run_kandinsky_imagesr_job_using(
            &rot_api,
            &rot_settings,
            &rot_job,
            reporting_stub_loader,
        )
        .await
        .expect("EXIF orientation 6 standalone job succeeds");
        let rot_completed = rot_posts
            .lock()
            .unwrap()
            .iter()
            .rev()
            .find(|p| p["status"] == "completed")
            .cloned()
            .expect("completed post for rotated JPEG");
        let rot_asset = &rot_completed["result"]["assetWrites"][0];
        let rot_out_rel = rot_asset
            .get("stagedMediaPath")
            .or_else(|| rot_asset.get("mediaPath"))
            .and_then(Value::as_str)
            .expect("rotated staged media path");
        let rot_decoded = image::open(project_path.join(rot_out_rel)).unwrap();
        assert_eq!(
            (rot_decoded.width(), rot_decoded.height()),
            (40, 80),
            "40x20 EXIF-6 JPEG must rotate upright to 20x40 before 2x upscale -> 40x80"
        );

        // 3. Cancellation returns WorkerError::Canceled and writes no completed post.
        let cancel_data_dir = temp.path().join("cancel_data");
        stage_pinned_install(&cancel_data_dir);
        let cancel_store = ProjectStore::new(cancel_data_dir.clone(), "test");
        let cancel_proj = cancel_store.create_project("Kandinsky Cancel").unwrap();
        let cancel_upload = temp.path().join("rgba_cancel.png");
        rgba.save(&cancel_upload).unwrap();
        let cancel_imported = cancel_store
            .import_asset(
                &cancel_proj.id,
                sceneworks_core::project_store::UploadAsset {
                    filename: "rgba_source.png".to_owned(),
                    content_type: Some("image/png".to_owned()),
                    source_path: cancel_upload,
                    source_asset_id: None,
                    provenance: None,
                },
            )
            .unwrap();
        let cancel_source_id = cancel_imported["id"].as_str().unwrap().to_owned();
        let cancel_job_val = harness::job_json(
            "job-kandinsky-cancel",
            json!({
                "projectId": cancel_proj.id,
                "sourceAssetId": cancel_source_id,
                "engine": "kandinsky-imagesr",
                "factor": 2,
            }),
        );
        let (cancel_url, cancel_posts) = harness::spawn_job_api(cancel_job_val.clone()).await;
        let mut cancel_settings = Settings::for_test(cancel_data_dir);
        cancel_settings.api_url = cancel_url;
        let cancel_api = crate::ApiClient::new(&cancel_settings);
        let cancel_job: sceneworks_core::contracts::JobSnapshot =
            serde_json::from_value(cancel_job_val).unwrap();
        let err = crate::upscale_jobs::run_kandinsky_imagesr_job_using(
            &cancel_api,
            &cancel_settings,
            &cancel_job,
            canceling_stub_loader,
        )
        .await
        .expect_err("canceled job must return WorkerError::Canceled");
        assert!(matches!(err, WorkerError::Canceled(_)), "got {err:?}");
        assert!(cancel_posts
            .lock()
            .unwrap()
            .iter()
            .all(|post| post["status"] != "completed"));

        // 4. Missing installation fails with clear install guidance (never falls back).
        let empty_dir = temp.path().join("empty_data");
        let empty_store = ProjectStore::new(empty_dir.clone(), "test");
        let empty_proj = empty_store.create_project("No Install").unwrap();
        let missing_upload = temp.path().join("rgba_missing.png");
        rgba.save(&missing_upload).unwrap();
        let missing_imported = empty_store
            .import_asset(
                &empty_proj.id,
                sceneworks_core::project_store::UploadAsset {
                    filename: "rgba_source.png".to_owned(),
                    content_type: Some("image/png".to_owned()),
                    source_path: missing_upload,
                    source_asset_id: None,
                    provenance: None,
                },
            )
            .unwrap();
        let missing_source_id = missing_imported["id"].as_str().unwrap().to_owned();
        let mut missing_settings = Settings::for_test(empty_dir);
        missing_settings.api_url = settings.api_url.clone();
        let missing_job: sceneworks_core::contracts::JobSnapshot =
            serde_json::from_value(harness::job_json(
                "job-kandinsky-missing",
                json!({
                    "projectId": empty_proj.id,
                    "sourceAssetId": missing_source_id,
                    "engine": "kandinsky-imagesr",
                    "factor": 2,
                }),
            ))
            .unwrap();
        let err = crate::upscale_jobs::run_kandinsky_imagesr_job_using(
            &api,
            &missing_settings,
            &missing_job,
            reporting_stub_loader,
        )
        .await
        .expect_err("missing install must fail");
        assert!(err.to_string().contains("not installed"), "got: {err}");
    }

    /// Minimal 5x7 crisp bitmap glyphs for text-preservation / hallucination acceptance checks.
    #[cfg(native_lane)]
    fn glyph_5x7(ch: char) -> [u8; 7] {
        match ch {
            'A' => [
                0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
            ],
            'B' => [
                0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
            ],
            'C' => [
                0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
            ],
            'D' => [
                0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100,
            ],
            'E' => [
                0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
            ],
            'F' => [
                0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
            ],
            'G' => [
                0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
            ],
            'H' => [
                0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
            ],
            'K' => [
                0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
            ],
            'N' => [
                0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
            ],
            'O' => [
                0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
            ],
            'R' => [
                0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
            ],
            'S' => [
                0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
            ],
            'W' => [
                0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001,
            ],
            '0' => [
                0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
            ],
            '1' => [
                0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
            ],
            '2' => [
                0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
            ],
            '3' => [
                0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
            ],
            '4' => [
                0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
            ],
            '5' => [
                0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
            ],
            '6' => [
                0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110,
            ],
            '7' => [
                0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
            ],
            '8' => [
                0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
            ],
            '9' => [
                0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
            ],
            '.' => [
                0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
            ],
            _ => [0; 7],
        }
    }

    #[cfg(native_lane)]
    fn make_text_and_repeating_detail_card(width: u32, height: u32) -> image::RgbImage {
        let mut img = image::RgbImage::from_pixel(width, height, image::Rgb([244, 242, 236]));

        // Bottom half: high-frequency repeating detail regions (louver bars, 2px checkerboard,
        // diagonal weave, and concentric rings) spanning tile boundaries.
        let mid_y = height / 2;
        for y in mid_y..height {
            for x in 0..width {
                let px = if x < width / 3 {
                    // Fine vertical + horizontal architectural louver bars.
                    if x % 4 == 0 || y % 12 == 0 {
                        image::Rgb([32, 36, 44])
                    } else {
                        image::Rgb([224, 226, 230])
                    }
                } else if x < (2 * width) / 3 {
                    // High-frequency 2px checkerboard + diagonal weave accent.
                    if ((x / 2) + (y / 2)) % 2 == 0 {
                        image::Rgb([28, 48, 86])
                    } else {
                        image::Rgb([236, 232, 220])
                    }
                } else {
                    // Concentric fine rings around quadrant center.
                    let cx = (5 * width) / 6;
                    let cy = (mid_y + height) / 2;
                    let dx = x as f32 - cx as f32;
                    let dy = y as f32 - cy as f32;
                    let r = (dx * dx + dy * dy).sqrt();
                    if (r as u32 / 3).is_multiple_of(2) {
                        image::Rgb([168, 44, 40])
                    } else {
                        image::Rgb([242, 240, 234])
                    }
                };
                img.put_pixel(x, y, px);
            }
        }

        // Top half: crisp typography at large (4x), medium (2x), and fine (1x) pixel scales.
        let mut draw_text = |text: &str, x0: u32, y0: u32, scale: u32, color: image::Rgb<u8>| {
            for (ci, ch) in text.chars().enumerate() {
                let rows = glyph_5x7(ch);
                for (ry, &bits) in rows.iter().enumerate() {
                    for rx in 0..5u32 {
                        if (bits >> (4 - rx)) & 1 == 1 {
                            for sy in 0..scale {
                                for sx in 0..scale {
                                    let px = x0 + (ci as u32) * 6 * scale + rx * scale + sx;
                                    let py = y0 + (ry as u32) * scale + sy;
                                    if px < width && py < height {
                                        img.put_pixel(px, py, color);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
        draw_text("SCENEWORKS 2.0", 20, 18, 4, image::Rgb([18, 22, 28]));
        draw_text("0123456789 ABCDEFGH", 20, 70, 3, image::Rgb([24, 62, 118]));
        draw_text(
            "SCENEWORKS 0123456789 ABCDEFGH",
            20,
            118,
            2,
            image::Rgb([130, 30, 30]),
        );
        draw_text(
            "0123456789 ABCDEFGH SCENEWORKS 2.0",
            20,
            152,
            1,
            image::Rgb([20, 20, 20]),
        );
        img
    }

    /// Installed macOS MLX and Windows/CUDA product acceptance smoke (`SW-7282`): exercises the
    /// REAL `sceneworks-worker` standalone (`run_image_upscale_job`) and inline Image Studio
    /// (`apply_inline_kandinsky_upscale`) paths against the locally cached
    /// `kandinskylab/Kandinsky-ImageSR-2.0@124c46dec91d01085e2f13cb791bb8ca04ff5722` snapshot.
    ///
    /// Covers real photo, real illustration (small input), crisp text + fine repeating detail at
    /// odd rectangular multi-tile geometry (`513x385`), factors 2x & 4x, creativity boundaries
    /// 0 / 4 / 8, real tile progress posts, embedded `sceneworks:workflow` chunk round-trip, and
    /// distinct base-output index + child execution report.
    #[cfg(native_lane)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "real weights; explicit GPU smoke"]
    async fn kandinsky_worker_gpu_smoke() {
        use crate::iris_restore::tests as harness;
        use sceneworks_core::project_store::ProjectStore;

        let hf_hub_cache = PathBuf::from(
            std::env::var("HF_HUB_CACHE").expect("set $HF_HUB_CACHE to the real-weights hub"),
        );
        assert!(hf_hub_cache.is_dir(), "HF_HUB_CACHE is not a directory");

        let out_dir = std::env::var("KANDINSKY_SMOKE_OUT_DIR")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(PathBuf::from);
        if let Some(dir) = &out_dir {
            std::fs::create_dir_all(dir).expect("create KANDINSKY_SMOKE_OUT_DIR");
        }

        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let photo_src = image::open(
            repo_root.join("apps/web/public/prompt-builder/appearance/film-kodak-portra-400.webp"),
        )
        .expect("repo real photo sample opens")
        .to_rgb8();
        let illus_src =
            image::open(repo_root.join("apps/web/public/style-thumbs/adventure-illustration.png"))
                .expect("repo real illustration sample opens")
                .to_rgb8();
        let text_detail_src = make_text_and_repeating_detail_card(513, 385);

        let temp = tempfile::tempdir().expect("smoke tempdir");
        let data_dir = temp.path().join("data");
        let mut settings = Settings::for_test(data_dir.clone());
        settings.config_dir = temp.path().join("config");
        settings.worker_id = "kandinsky-smoke-worker".to_owned();
        #[cfg(not(target_os = "macos"))]
        {
            settings.gpu_id = "cuda".to_owned();
            settings.backend_candle_enabled = true;
        }
        settings.heartbeat_seconds = 30;
        let resolved = resolve_kandinsky_imagesr_dir(&settings)
            .expect("HF_HUB_CACHE must hold kandinskylab/Kandinsky-ImageSR-2.0@124c46dec91d01085e2f13cb791bb8ca04ff5722");
        let backend = if cfg!(target_os = "macos") {
            "mlx"
        } else {
            "candle"
        };

        let store = ProjectStore::new(data_dir.clone(), "kandinsky-smoke");
        let project = store
            .create_project("Kandinsky ImageSR 2.0 Acceptance")
            .expect("smoke project");
        let project_path = PathBuf::from(&project.path);

        let import_img = |name: &str, img: &image::RgbImage| -> String {
            let p = temp.path().join(format!("{name}.png"));
            img.save(&p).expect("save source png");
            if let Some(dir) = &out_dir {
                img.save(dir.join(format!("input_{name}.png")))
                    .expect("save scratch input png");
            }
            let asset = store
                .import_asset(
                    &project.id,
                    sceneworks_core::project_store::UploadAsset {
                        filename: format!("{name}.png"),
                        content_type: Some("image/png".to_owned()),
                        source_path: p,
                        source_asset_id: None,
                        provenance: None,
                    },
                )
                .expect("import source asset");
            asset["id"].as_str().expect("asset id").to_owned()
        };

        let photo_id = import_img("photo_256x256", &photo_src);
        let illus_id = import_img("illustration_128x128", &illus_src);
        let text_id = import_img("text_detail_513x385", &text_detail_src);

        struct SmokeCase<'a> {
            label: &'a str,
            source_id: &'a str,
            factor: u32,
            creativity: u8,
            expected_dims: (u32, u32),
            expected_tiles: usize,
        }

        let cases = [
            SmokeCase {
                label: "photo_2x_c0",
                source_id: &photo_id,
                factor: 2,
                creativity: 0,
                expected_dims: (512, 512),
                expected_tiles: 1,
            },
            SmokeCase {
                label: "photo_2x_c4",
                source_id: &photo_id,
                factor: 2,
                creativity: 4,
                expected_dims: (512, 512),
                expected_tiles: 1,
            },
            SmokeCase {
                label: "photo_2x_c8",
                source_id: &photo_id,
                factor: 2,
                creativity: 8,
                expected_dims: (512, 512),
                expected_tiles: 1,
            },
            SmokeCase {
                label: "photo_4x_c4",
                source_id: &photo_id,
                factor: 4,
                creativity: 4,
                expected_dims: (1024, 1024),
                expected_tiles: 1,
            },
            SmokeCase {
                label: "illustration_2x_c4",
                source_id: &illus_id,
                factor: 2,
                creativity: 4,
                expected_dims: (256, 256),
                expected_tiles: 1,
            },
            SmokeCase {
                label: "illustration_4x_c4",
                source_id: &illus_id,
                factor: 4,
                creativity: 4,
                expected_dims: (512, 512),
                expected_tiles: 1,
            },
            SmokeCase {
                label: "text_detail_odd_2x_c0",
                source_id: &text_id,
                factor: 2,
                creativity: 0,
                expected_dims: (1026, 770),
                expected_tiles: 2,
            },
            SmokeCase {
                label: "text_detail_odd_2x_c8",
                source_id: &text_id,
                factor: 2,
                creativity: 8,
                expected_dims: (1026, 770),
                expected_tiles: 2,
            },
            SmokeCase {
                label: "text_detail_odd_4x_c4",
                source_id: &text_id,
                factor: 4,
                creativity: 4,
                expected_dims: (2052, 1540),
                expected_tiles: 6,
            },
        ];

        let mut photo_c0_pixels: Option<Vec<u8>> = None;
        let mut photo_c8_pixels: Option<Vec<u8>> = None;

        for SmokeCase {
            label,
            source_id,
            factor,
            creativity,
            expected_dims,
            expected_tiles,
        } in cases
        {
            let job_val = harness::job_json(
                &format!("job-kandinsky-{label}"),
                json!({
                    "projectId": project.id,
                    "sourceAssetId": source_id,
                    "engine": "kandinsky-imagesr",
                    "factor": factor,
                    "creativity": creativity,
                    "overlap": 0.25,
                    "tileBatchSize": 1,
                    "tileSize": 1024,
                    "displayName": label,
                }),
            );
            let (api_url, posts) = harness::spawn_job_api(job_val.clone()).await;
            let mut case_settings = settings.clone();
            case_settings.api_url = api_url;
            let api = crate::ApiClient::new(&case_settings);
            let job: sceneworks_core::contracts::JobSnapshot =
                serde_json::from_value(job_val).expect("job snapshot");

            let started = std::time::Instant::now();
            crate::upscale_jobs::run_image_upscale_job(&api, &case_settings, &job)
                .await
                .unwrap_or_else(|e| panic!("Kandinsky standalone case {label} failed: {e}"));
            let elapsed = started.elapsed();

            let recorded = posts.lock().unwrap().clone();
            let tile_posts = recorded
                .iter()
                .filter(|p| {
                    p.get("message")
                        .and_then(Value::as_str)
                        .is_some_and(|m| m.starts_with("Upscaling tile"))
                })
                .count();
            assert_eq!(
                tile_posts, expected_tiles,
                "{label}: expected {expected_tiles} tile progress posts, got {tile_posts}"
            );
            let completed = recorded
                .iter()
                .rev()
                .find(|p| p["status"] == "completed")
                .expect("completed post");
            let asset = &completed["result"]["assetWrites"][0];
            assert_eq!(asset["workerExecutionReport"]["state"], json!("resolved"));
            assert_eq!(asset["sourceAssetId"], json!(source_id));
            assert_eq!(asset["parents"], json!([source_id]));
            assert_eq!(
                asset["rawAdapterSettings"]["upscale"]["creativity"],
                json!(creativity)
            );
            assert_eq!(
                asset["rawAdapterSettings"]["upscale"]["tileSize"],
                json!(1024)
            );

            let out_rel = asset
                .get(sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY)
                .or_else(|| asset.get("mediaPath"))
                .and_then(Value::as_str)
                .expect("media path");
            let out_abs = project_path.join(out_rel);
            let decoded = image::open(&out_abs).expect("open upscaled png").to_rgb8();
            assert_eq!(
                decoded.dimensions(),
                expected_dims,
                "{label}: exact scaled dimensions"
            );
            let share = sceneworks_core::workflow_png::read_workflow_chunk_file(&out_abs)
                .expect("read workflow chunk")
                .expect("embedded sceneworks:workflow chunk");
            let up = share.upscale.expect("workflow upscale");
            assert_eq!(up.engine.as_deref(), Some("kandinsky-imagesr"));
            assert_eq!(up.factor, Some(factor));
            assert_eq!(up.creativity, Some(creativity));
            assert_eq!(up.tile_size, Some(1024));

            if let Some(dir) = &out_dir {
                std::fs::copy(&out_abs, dir.join(format!("output_{label}.png")))
                    .expect("copy output png to scratch");
            }
            let raw = decoded.into_raw();
            let std = crate::smoke_support::image_std(&gen_core::Image {
                width: expected_dims.0,
                height: expected_dims.1,
                pixels: raw.clone(),
            });
            assert!(
                std > crate::smoke_support::DEGENERATE_STD_FLOOR_DEFAULT,
                "{label}: degenerate output std={std:.3}"
            );
            if label == "photo_2x_c0" {
                photo_c0_pixels = Some(raw);
            } else if label == "photo_2x_c8" {
                photo_c8_pixels = Some(raw);
            }
            eprintln!(
                "RESULT status=pass model=kandinsky_imagesr_2 flow=standalone backend={backend} \
                 case={label} factor={factor} creativity={creativity} dims={}x{} \
                 tiles={expected_tiles} elapsed_s={:.2} rgb_std={std:.3} snapshot={}",
                expected_dims.0,
                expected_dims.1,
                elapsed.as_secs_f64(),
                resolved.snapshot_dir.display()
            );
        }

        // Verify creativity 0 vs creativity 8 produces meaningfully different detail on the same photo.
        let c0 = photo_c0_pixels.expect("c0 pixels");
        let c8 = photo_c8_pixels.expect("c8 pixels");
        let mae_c0_c8: f64 = c0
            .iter()
            .zip(c8.iter())
            .map(|(&a, &b)| f64::from(a.abs_diff(b)))
            .sum::<f64>()
            / c0.len() as f64;
        assert!(
            mae_c0_c8 > 0.5,
            "expected creativity 0 vs 8 to differ meaningfully, got MAE={mae_c0_c8:.3}/255"
        );
        eprintln!("RESULT creativity_delta case=photo_2x_c0_vs_c8 mae_255={mae_c0_c8:.3}");

        // Exercise real inline Image Studio post-generation upscale flow (`apply_inline_kandinsky_upscale`)
        // using the real native `registry_transform_loader`.
        let inline_payload: sceneworks_core::contracts::JsonObject =
            serde_json::from_value(json!({
                "projectId": project.id,
                "model": "z_image_turbo",
                "mode": "text_to_image",
                "prompt": "Portrait in warm Kodak Portra light",
                "count": 1,
                "width": 256,
                "height": 256,
                "seed": 42,
                "upscale": {
                    "enabled": true,
                    "engine": "kandinsky-imagesr",
                    "factor": 2,
                    "creativity": 4,
                    "overlap": 0.25,
                    "tileBatchSize": 1,
                    "tileSize": 1024
                },
                "modelManifestEntry": { "family": "z-image" }
            }))
            .unwrap();
        let req = sceneworks_core::image_request::ImageRequest::from_resolved(
            &inline_payload,
            &inline_payload,
        )
        .expect("inline ImageRequest");
        let plan = crate::image_jobs::ImagePlan::with_count(
            &req,
            1,
            Some(std::sync::Arc::new(inline_payload)),
        );
        let base_fact = crate::image_jobs::write_image_asset(
            &plan,
            0,
            42,
            256,
            256,
            photo_src.into_raw(),
            "test_inline_base",
            serde_json::Map::new(),
            &project_path,
        )
        .expect("write base image asset");
        let base_id = base_fact["assetId"].as_str().unwrap().to_owned();
        let inline_job_val =
            harness::job_json("job-kandinsky-inline", json!({ "projectId": project.id }));
        let (inline_api_url, _inline_posts) = harness::spawn_job_api(inline_job_val.clone()).await;
        let mut inline_settings = settings.clone();
        inline_settings.api_url = inline_api_url;
        let inline_api = crate::ApiClient::new(&inline_settings);
        let inline_job: sceneworks_core::contracts::JobSnapshot =
            serde_json::from_value(inline_job_val).unwrap();

        let mut asset_writes = vec![Value::Object(base_fact)];
        let started = std::time::Instant::now();
        crate::image_jobs::apply_inline_kandinsky_upscale(
            &inline_api,
            &inline_settings,
            &inline_job,
            &plan,
            &project_path,
            backend,
            &mut asset_writes,
            crate::iris_restore::registry_transform_loader,
        )
        .await
        .expect("real inline Kandinsky upscale succeeds");
        let inline_elapsed = started.elapsed();

        assert_eq!(asset_writes.len(), 2, "base + inline upscaled variant");
        let variant = asset_writes[1].as_object().unwrap();
        assert_eq!(variant["index"], json!(0));
        assert_ne!(variant["assetId"], json!(base_id));
        assert_eq!(variant["sourceAssetId"], json!(base_id));
        assert_eq!(variant["parents"], json!([base_id]));
        assert_eq!(variant["width"], json!(512));
        assert_eq!(variant["height"], json!(512));
        assert_eq!(
            variant["workerChildExecutionReport"]["state"],
            json!("resolved")
        );
        let variant_abs = project_path.join(variant["mediaPath"].as_str().unwrap());
        let share = sceneworks_core::workflow_png::read_workflow_chunk_file(&variant_abs)
            .unwrap()
            .expect("inline variant embeds sceneworks:workflow");
        assert_eq!(
            share.upscale.as_ref().and_then(|u| u.engine.as_deref()),
            Some("kandinsky-imagesr")
        );
        eprintln!(
            "RESULT status=pass model=kandinsky_imagesr_2 flow=inline backend={backend} \
             dims=512x512 elapsed_s={:.2}",
            inline_elapsed.as_secs_f64()
        );
    }
}
