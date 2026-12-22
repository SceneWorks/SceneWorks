//! Native MLX image generation jobs — runtime pipeline + Z-Image inference (epic 3018).
//!
//! Parses the job into an [`ImageRequest`], generates `count` images, saves each PNG
//! into the project's `assets/images/`, and reports flat "facts" the Rust API turns
//! into indexed assets. The API's `persist_reported_assets` (apps/rust-api jobs.rs)
//! runs on EVERY progress update — idempotently building each sidecar via
//! `build_image_sidecar_parts` and indexing project.db — so emitting the accumulating
//! `assetWrites` per image is what streams results into the gallery as they land.
//!
//! On macOS, engine-backed families (`z_image_turbo` — sc-3022; `flux_schnell` /
//! `flux_dev` — sc-3023; `qwen_image` — sc-3024 / strict pose sc-3575) run **real**
//! in-process inference via the linked mlx-gen
//! engine; other models (and non-macOS) fall back to a procedural stub (sc-3020), so
//! the pipeline stays cross-platform-testable and each new family just adds a row to
//! the [`crate::engines::MODEL_TABLE`] dispatch table + links its provider crate.

use super::*;
// The metrics owner uses this contract type only in the native image lanes.
// Keep the parent binding behind that same gate so the Linux default build
// retains its strict unused-import check.
#[cfg(native_lane)]
use sceneworks_core::contracts::GenerationMetrics;
use sceneworks_core::image_request::ImageRequest;
use sceneworks_core::workflow_png::write_workflow_chunk;
#[cfg(any(native_lane, test))]
use sceneworks_core::workflow_share::trusted_lora_for_share;
use sceneworks_core::workflow_share::{
    embeddable_workflow_share, WorkflowAssetFacts, WorkflowLora, OMITTED_PHASES,
};
use std::sync::Arc;

/// The destination shared by a native image route's artifact writer and receipt.
#[cfg(native_lane)]
#[derive(Clone, Copy)]
struct ImageOutputTarget<'a> {
    project_path: &'a std::path::Path,
    backend: &'a str,
}

// Backend-neutral contract types come from the canonical inference release. The selected runtime
// bundle explicitly owns its provider catalog; this product module names only contract types and
// the few bespoke utility APIs that do not implement the general registry traits.
// Contract types for the generation harness — shared by the macOS MLX path AND the Windows candle
// lane (sc-3675), so broadened from macOS-only. `gen_core` is a direct worker dep on every platform.
#[cfg(native_lane)]
use gen_core::{
    AdapterKind, AdapterSpec, CancelFlag, Conditioning, GenerationOutput, GenerationRequest,
    Generator, Image, LoadSpec, Progress, Quant, WeightsSource,
};
// These helpers are tensor-neutral and identical in the two native lanes. CPU unit tests compile
// this same implementation without pulling in an accelerator runtime bundle.
#[cfg(any(test, native_lane))]
pub(crate) mod flux3_references;
#[cfg(any(test, native_lane))]
pub(crate) mod prompt_upsampling;
// sc-26241: FLUX 3 package selection (bf16 / derived q4 q8 / publisher fp8r nvfp4). The request
// check compiles on every lane, so the worker trust-boundary refusal holds even without a native
// backend; package resolution compiles with the native lanes.
pub(crate) mod flux3_precision;
#[cfg(all(test, native_lane))]
use prompt_upsampling::prompt_enhancement_fact;
#[cfg(native_lane)]
use prompt_upsampling::{attach_prompt_upsampler, PromptEnhance};

// `IdentityWeights` (the PuLID-FLUX `LoadSpec::identity` seam, sc-8827) is used only by the macOS MLX
// PuLID path (`image_jobs/pulid.rs`); gate it so the candle lane's `-D warnings` sees no unused import.
#[cfg(target_os = "macos")]
use gen_core::IdentityWeights;
// `AdapterKind` (LoRA/LoKr classification) was MLX-only until sc-5126 introduced the first candle
// adapter lane; it now serves the shared MLX and candle adapter loaders, so the import lives in the
// shared block above. `ControlKind` (ControlNet conditioning) was MLX-only until sc-8304: the candle
// strict-control trio (`candle_strict_control.rs`) now shares the cross-platform `strict_control.rs`
// `(engine_id, supported_kinds)` table + `preprocess_control_entry`, so `ControlKind` is in scope on the
// candle build too.
#[cfg(native_lane)]
use gen_core::ControlKind;

// Provider-specific utilities below are explicit exports of the selected runtime bundle; ordinary
// generators, trainers, captioners, and embedders are reached only through `inference_runtime`.
// InstantID (sc-3345) is a bespoke provider, not a general `Generator`, so it is reached through
// the runtime bundle's named utility export. The `runtime_macos::media::weights::Weights` loader and
// concrete InstantID API stay MLX-typed until the face stack moves onto a neutral contract.
#[cfg(target_os = "macos")]
use crate::inference_runtime::mlx::media::weights::Weights;

/// Load an MLX safetensors file and read its bytes now, before any GPU kernel consumes them
/// (sc-24245). MLX loads lazily on its CPU stream; a model built over an unread load makes its
/// first Metal command buffers wait on the disk read, which trips the GPU watchdog
/// (`kIOGPUCommandBufferCallbackErrorTimeout`, then `SubmissionsIgnored`) on a cold page cache.
#[cfg(target_os = "macos")]
pub(crate) fn read_weights(
    path: impl AsRef<std::path::Path>,
) -> Result<Weights, impl std::fmt::Display + std::fmt::Debug> {
    Weights::from_file(path).and_then(|weights| weights.materialize().map(|()| weights))
}
#[cfg(target_os = "macos")]
use crate::inference_runtime::mlx::calibration::instantid::{
    InstantId, InstantIdPaths, InstantIdRequest,
};
#[cfg(target_os = "macos")]
use crate::inference_runtime::mlx::utilities::instantid_geometry::{
    BodyPoint, FACE_RESTORE_PROMPT,
};
// The Windows/CUDA sibling: the candle InstantID provider (sc-5491, epic 5480), retiring the Python
// `_vendor/instantid` off-Mac. The same bespoke by-name reference (`InstantId::load`) is owned by
// `runtime-cuda` rather than the general media registry. The SCRFD + ArcFace FaceEmbedder the model
// composes (`candle-gen-face`, sc-5490) rides in transitively
// via `candle-gen-instantid` and is used directly (not through the registry), so it needs no direct
// worker dep. The candle `with_face` loads the face pair from THEIR DIRECTORY, so there is no
// `Weights::from_file` import on this lane (the MLX `Weights` loader above stays macOS-only).
// `InstantIdPaths`/`InstantIdRequest`/`BodyPoint` resolve to the candle crate's types, but the
// conditioning types they carry (`WeightsSource`, `Image`, `CancelFlag`, `Progress`) are the SHARED
// `gen_core` contract — the single-rev skew gate (sc-4482) is what makes the worker's `gen_core::Image`
// the exact type `InstantId::generate` consumes.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use crate::inference_runtime::cuda::calibration::instantid::{
    InstantId, InstantIdPaths, InstantIdRequest, SdxlComponents, COMPONENT_TOKENIZER_CLIP_BIGG,
    COMPONENT_TOKENIZER_CLIP_L, COMPONENT_VAE_FP16_FIX,
};
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use crate::inference_runtime::cuda::utilities::instantid_geometry::{
    BodyPoint, FACE_RESTORE_PROMPT,
};
// Admitted `LaneHooks` compatibility bridge imports (`SW-7058`, `REG-6`):
// At pinned `inference c254600cc656`, the 12 bespoke Candle/InstantID `dyn Generator` route
// wrappers (`sdxl_detail`, `sdxl_edit`, `sdxl_ip_adapter`, `flux2_dev_edit`, `flux2_klein_9b_edit`,
// `pulid_flux`, `instantid`, `kolors_ip_adapter`, `kolors_control`, `flux1_dev_control`,
// `flux1_dev_ip_adapter`/`flux1_schnell_ip_adapter`, `flux2_dev_control`,
// `z_image_turbo_control`/`z_image_control`) omit `memory_strategy_contract()` /
// `prepare_memory_execution()` / admitted `load_with_memory_context*`. Routing them through
// cached `dyn Generator` would drop `StagedResidency`, `decode_tiling`, `enter_attention_memory`,
// and load-time `GenerationMemory`. Keep them routed via `DataDrivenImageRouteResolver`,
// `GenerationLane::plan`, and `StreamSupervisor`-backed consumers while executing through their
// admitted `load_admitted` / `load_with_memory_context*` / `generate_with_memory_context*` hooks
// imported from the `inference_runtime::cuda::calibration` facade (zero `runtime_*::providers` imports).
// Candle `qwen_image_edit*`, `qwen_image_control`, `krea_2_turbo_control`, `sdxl_control`,
// `starvector_*`, and all standard T2I/I2I/imported/MLX routes stay on cached `dyn Generator`.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use crate::inference_runtime::cuda::calibration::flux::{
    Flux1ControlPaths, Flux1ControlRequest, Flux1DevControl, IpAdapterFlux, IpAdapterFluxPaths,
    IpAdapterFluxRequest,
};
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use crate::inference_runtime::cuda::calibration::flux2::{
    Flux2Control, Flux2ControlPaths, Flux2ControlRequest, Flux2Edit, Flux2EditPaths,
    Flux2EditRequest,
};
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use crate::inference_runtime::cuda::calibration::kolors::{
    IpAdapterKolors, IpAdapterKolorsPaths, IpAdapterKolorsRequest, KolorsControl,
    KolorsControlPaths, KolorsControlRequest,
};
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use crate::inference_runtime::cuda::calibration::pulid::{
    PulidFlux, PulidFluxPaths, PulidFluxRequest,
};
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use crate::inference_runtime::cuda::calibration::sdxl::{
    IpAdapterSdxl, IpAdapterSdxlPaths, IpAdapterSdxlRequest, SdxlEdit, SdxlEditPaths,
    SdxlEditRequest,
};
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use crate::inference_runtime::cuda::calibration::z_image::{
    ZImageControl, ZImageControlPaths, ZImageControlRequest,
};

/// The stub adapter id recorded on generated assets (matches the contract fixture
/// `tests/fixtures/rust_migration_contracts/sidecars/asset-image.sceneworks.json`).
const STUB_ADAPTER: &str = "procedural_preview";
/// The adapter id recorded on assets produced by the candle (Windows/CUDA) SDXL lane (sc-3678).
/// Used by the generic candle per-asset stream and its route-derived generation-set label.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
const CANDLE_ADAPTER: &str = "candle_sdxl";
// Shared by the MLX path and every adapter-capable candle image lane: all cap a job's total LoRAs at
// MAX_JOB_LORAS (`resolve_adapters`), so the const is available on the Windows candle build too.
// The web pickers enforce a lower user-selectable cap (presetUtils.MAX_USER_JOB_LORAS) that leaves
// headroom for an auto-applied builtin within this total (sc-8936).
#[cfg(native_lane)]
const MAX_JOB_LORAS: usize = sceneworks_core::lora_family::MAX_JOB_LORAS;

// The engine dispatch table + its `ModelRow`/`mlx_model` join moved to the all-targets
// `engines` module (sc-3723); the two descriptor-duplicating flags it used to carry
// (`supports_guidance`/`supports_negative_prompt`) are now read from the linked gen_core
// descriptor via `ResolvedModel`. Shared by the macOS MLX path and the Windows candle lane
// (sc-5096) — the join is backend-neutral, so `generate_candle_stream` resolves repo/steps/guidance
// through the same `mlx_model` lookup the MLX path uses.
#[cfg(native_lane)]
use crate::engines::{mlx_model, ResolvedModel};

/// Parse the request-selected terminal decoder. Missing, null, empty, and `native` all preserve the
/// provider's built-in decoder byte-for-byte; every other value must be a bounded string id.
fn requested_decoder_id(request: &ImageRequest) -> Option<&str> {
    request
        .advanced_text("decoder")
        .filter(|value| !value.trim().is_empty() && *value != "native")
}

/// Dispatch handler for `JobType::ImageGenerate`: generate, save, and stream image
/// assets through the Rust GPU worker.
///
/// Takes no `reqwest::Client`: its only use was forwarding one to the inline-upscale post-pass, and
/// both upscalers became cache-only resolvers (sc-17633 / sc-17632). The likeness/tier staging this
/// handler still triggers builds its own context inside `image_jobs/base.rs`.
#[cfg(test)]
use sceneworks_core::request_validation::prompt_enhancement::FACT_KEY as PROMPT_ENHANCEMENT_FACT_KEY;
const PROMPT_ENHANCE_MAX_TEMPERATURE: f64 = 2.0;

#[cfg(test)]
fn parse_prompt_enhancement_fields(
    model_id: &str,
    advanced: &JsonObject,
) -> WorkerResult<(bool, Option<f32>, Option<u32>)> {
    if advanced.contains_key(PROMPT_ENHANCEMENT_FACT_KEY) {
        return Err(WorkerError::InvalidPayload(format!(
            "advanced.{PROMPT_ENHANCEMENT_FACT_KEY} is worker-owned"
        )));
    }
    let enabled = match advanced.get("enhancePrompt") {
        None => false,
        Some(Value::Bool(enabled)) => *enabled,
        Some(_) => {
            return Err(WorkerError::InvalidPayload(
                "advanced.enhancePrompt must be a boolean".to_owned(),
            ));
        }
    };
    let temperature = advanced
        .get("enhanceTemperature")
        .map(|value| {
            let value = value
                .as_f64()
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    WorkerError::InvalidPayload(
                        "advanced.enhanceTemperature must be a finite number".to_owned(),
                    )
                })?;
            if !(0.0..=PROMPT_ENHANCE_MAX_TEMPERATURE).contains(&value) {
                return Err(WorkerError::InvalidPayload(format!(
                    "advanced.enhanceTemperature must be between 0 and {PROMPT_ENHANCE_MAX_TEMPERATURE}"
                )));
            }
            Ok(value as f32)
        })
        .transpose()?;
    let max_token_limit = crate::prompt_enhancement_max_tokens(model_id);
    let max_tokens = advanced
        .get("enhanceMaxTokens")
        .map(|value| {
            let value = value.as_u64().ok_or_else(|| {
                WorkerError::InvalidPayload(
                    "advanced.enhanceMaxTokens must be an integer".to_owned(),
                )
            })?;
            if !(1..=max_token_limit).contains(&value) {
                return Err(WorkerError::InvalidPayload(format!(
                    "advanced.enhanceMaxTokens must be between 1 and {max_token_limit}"
                )));
            }
            Ok(value as u32)
        })
        .transpose()?;
    if !enabled && (temperature.is_some() || max_tokens.is_some()) {
        return Err(WorkerError::InvalidPayload(
            "prompt-enhancement tuning requires advanced.enhancePrompt=true".to_owned(),
        ));
    }
    Ok((enabled, temperature, max_tokens))
}

pub(super) fn resolved_prompt_enhancement_fields(
    request: &ImageRequest,
) -> WorkerResult<(bool, Option<f32>, Option<u32>)> {
    let options = request
        .resolved_advanced
        .as_ref()
        .ok_or_else(|| WorkerError::InvalidPayload("image options were not resolved".to_owned()))?;
    let enabled = options
        .enhance_prompt
        .as_ref()
        .is_some_and(|value| value.value);
    let temperature = options
        .enhance_temperature
        .as_ref()
        .map(|value| value.value)
        .map(|value| {
            if !(0.0..=PROMPT_ENHANCE_MAX_TEMPERATURE).contains(&value) {
                return Err(WorkerError::InvalidPayload(format!(
                    "advanced.enhanceTemperature must be between 0 and {PROMPT_ENHANCE_MAX_TEMPERATURE}"
                )));
            }
            Ok(value as f32)
        })
        .transpose()?;
    let max_token_limit = crate::prompt_enhancement_max_tokens(request.enhancer_model());
    let max_tokens = options
        .enhance_max_tokens
        .as_ref()
        .map(|value| value.value)
        .map(|value| {
            if !(1..=max_token_limit as i64).contains(&value) {
                return Err(WorkerError::InvalidPayload(format!(
                    "advanced.enhanceMaxTokens must be between 1 and {max_token_limit}"
                )));
            }
            Ok(value as u32)
        })
        .transpose()?;
    if !enabled && (temperature.is_some() || max_tokens.is_some()) {
        return Err(WorkerError::InvalidPayload(
            "prompt-enhancement tuning requires advanced.enhancePrompt=true".to_owned(),
        ));
    }
    Ok((enabled, temperature, max_tokens))
}

#[cfg(native_lane)]
fn prompt_enhancement_has_edit_input(request: &ImageRequest) -> bool {
    request
        .source_asset_id
        .as_deref()
        .is_some_and(|id| !id.trim().is_empty())
        || request
            .reference_asset_id
            .as_deref()
            .is_some_and(|id| !id.trim().is_empty())
        || !request.reference_asset_ids.is_empty()
}

#[cfg(native_lane)]
fn prompt_enhancement_has_reference_input(request: &ImageRequest) -> bool {
    request
        .reference_asset_id
        .as_deref()
        .is_some_and(|id| !id.trim().is_empty())
        || !request.reference_asset_ids.is_empty()
}

/// How many CONDITION IMAGES this request carries, for the declared admission envelope (sc-24112).
///
/// The Qwen-Image 2.1 family (`qwen_image_2_1`, `qwen_image_2_1_turbo`) — the routes that declare an
/// envelope — is priced off the EXACT ordered list its lane renders
/// ([`qwen_image_2_1_reference_ids`]): the working image, the mask (an ORDINARY reference to this
/// engine — it has no mask tensor), the plural list and the singular reference, deduped by asset id. Every entry is one reference block of the joint attention
/// sequence, so counting anything else prices a different request than the one that runs: a
/// `max` over the carriers priced source + mask + 8 references as 8.
///
/// Every other model falls through to the carrier `max` (whichever of the plural list, the
/// singular `referenceAssetId` or `sourceAssetId` is largest); a model with no declared envelope
/// never consults this, so it costs nothing on those routes.
fn reference_image_count(request: &ImageRequest) -> u32 {
    #[cfg(native_lane)]
    if sceneworks_core::jobs_store::is_qwen_image_2_1_model(&request.model) {
        return u32::try_from(qwen_image_2_1_reference_ids(request).len()).unwrap_or(u32::MAX);
    }
    let plural = request
        .reference_asset_ids
        .iter()
        .filter(|id| !id.trim().is_empty())
        .count();
    let non_blank = |id: &Option<String>| {
        u32::from(id.as_deref().is_some_and(|value| !value.trim().is_empty()))
    };
    u32::try_from(plural)
        .unwrap_or(u32::MAX)
        .max(non_blank(&request.reference_asset_id))
        .max(non_blank(&request.source_asset_id))
}

fn validate_prompt_enhancement_route(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<()> {
    let mode = request.mode.as_str();
    let flux3 = sceneworks_core::image_request::flux3::is_model(&request.model);

    #[cfg(target_os = "macos")]
    {
        let _ = settings;
        if !flux3
            && !matches!(
                mode,
                "text_to_image" | "edit_image" | "character_image" | "style_variations"
            )
        {
            return Err(WorkerError::InvalidPayload(format!(
                "prompt enhancement on MLX does not support image mode {mode}"
            )));
        }
    }

    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        if !settings.backend_candle_enabled {
            return Err(WorkerError::InvalidPayload(
                "prompt enhancement requires the enabled native Candle backend on this worker"
                    .to_owned(),
            ));
        }
        if !flux3 && !matches!(mode, "text_to_image" | "edit_image") {
            return Err(WorkerError::InvalidPayload(format!(
                "prompt enhancement on Candle supports only text_to_image and edit_image; mode {mode} is unsupported"
            )));
        }
    }

    #[cfg(not(native_lane))]
    {
        let _ = (mode, settings, flux3);
        Err(WorkerError::InvalidPayload(
            "prompt enhancement requires a native MLX or Candle image backend".to_owned(),
        ))
    }

    #[cfg(native_lane)]
    {
        if flux3 {
            // The renderer receives the same immutable original references as PUP. Validate the
            // live slot identity and source size intent here without decoding or loading weights.
            let _ = flux3_references::validated_request(request)?;
            return Ok(());
        }
        if request.model == sceneworks_core::image_request::ideogram46::ID {
            return Ok(());
        }
        if mode == "text_to_image" && prompt_enhancement_has_edit_input(request) {
            return Err(WorkerError::InvalidPayload(
                "prompt enhancement text_to_image cannot include source or reference image assets"
                    .to_owned(),
            ));
        }
        if mode == "edit_image" && !prompt_enhancement_has_edit_input(request) {
            return Err(WorkerError::InvalidPayload(
                "prompt enhancement edit_image requires a source or reference image asset"
                    .to_owned(),
            ));
        }
        if matches!(mode, "character_image" | "style_variations")
            && !prompt_enhancement_has_reference_input(request)
        {
            return Err(WorkerError::InvalidPayload(format!(
                "prompt enhancement {mode} requires a reference image asset"
            )));
        }
        Ok(())
    }
}

/// Re-check the backend and route at the worker trust boundary. Raw queue writes and legacy stored
/// jobs need the same fail-closed behavior as typed API creates, including a build with no native
/// image backend. The route shape is checked before any weight or project asset load.
fn validate_prompt_enhancement_request(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<()> {
    let (enabled, _, _) = if request.resolved_advanced.is_some() {
        resolved_prompt_enhancement_fields(request)?
    } else {
        // Legacy fixtures still exercise the old pre-resolution refusal contract.
        // Production must bind the shared resolver's effective request first.
        #[cfg(test)]
        {
            parse_prompt_enhancement_fields(request.enhancer_model(), &request.advanced)?
        }
        #[cfg(not(test))]
        {
            return Err(WorkerError::InvalidPayload(
                "image options were not resolved".to_owned(),
            ));
        }
    };
    if !enabled {
        return Ok(());
    }
    let model = request.enhancer_model();
    if !matches!(
        model,
        "flux2_dev"
            | "flux3_klein"
            | "flux3_klein_base"
            | "ideogram_4_6_dev"
            | "moss_image_base"
            | "moss_image_sft"
    ) {
        return Err(WorkerError::InvalidPayload(
            "prompt enhancement is supported only by FLUX.2-dev, FLUX 3 Image Klein, Ideogram 4.6 Dev and MOSS-Image; FLUX.2-Klein and other models reject it"
                .to_owned(),
        ));
    }
    if sceneworks_core::moss_image::is_moss(model) {
        // The in-job enhancer ships on Candle; the MLX MOSS route refuses enhance_prompt.
        if cfg!(target_os = "macos") {
            return Err(WorkerError::InvalidPayload(
                "MOSS-Image prompt enhancement runs on the Candle backend; it is not available on MLX yet"
                    .to_owned(),
            ));
        }
        if request.mode != "text_to_image" {
            return Err(WorkerError::InvalidPayload(
                "MOSS-Image prompt enhancement runs on text_to_image only".to_owned(),
            ));
        }
    }
    let strict_control = if let Some(options) = request.resolved_advanced.as_ref() {
        options
            .poses
            .as_ref()
            .is_some_and(|poses| !poses.value.is_empty())
            || options.control_weights.is_some()
            || options.control_image.is_some()
            || options.control_mode.is_some()
    } else {
        #[cfg(test)]
        {
            request
                .advanced
                .get("poses")
                .and_then(Value::as_array)
                .is_some_and(|poses| !poses.is_empty())
                || request.advanced.contains_key("controlWeights")
                || request.advanced.contains_key("controlImage")
                || request.advanced.contains_key("controlMode")
        }
        #[cfg(not(test))]
        unreachable!("unresolved request refused above")
    };
    if strict_control {
        return Err(WorkerError::InvalidPayload(
            "prompt enhancement cannot be combined with strict control".to_owned(),
        ));
    }
    validate_prompt_enhancement_route(request, settings)
}

fn require_legacy_fallback_allowed(model: &str) -> WorkerResult<()> {
    if model == sceneworks_core::image_request::ideogram46::ID {
        return Err(WorkerError::InvalidPayload(format!(
            "{model} requires a native image provider"
        )));
    }
    if matches!(model, "flux3_klein" | "flux3_klein_base") {
        return Err(WorkerError::InvalidPayload(format!("unsupported: {model} requires its native MLX/Candle handler and verified pinned components. No native handler completed this request; update/enable the native worker and check the selected operation. Procedural or text-to-image fallback is disabled")));
    }
    Ok(())
}

/// The production dispatch/fallback decision, with the real stub invocation supplied by the
/// caller. Kept backend-neutral so a missing/unlinked/disabled backend is testable without GPU.
pub(super) async fn dispatch_legacy_fallback<F, Fut>(
    model: &str,
    handled: bool,
    stub: F,
) -> WorkerResult<()>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = WorkerResult<()>>,
{
    if handled {
        return Ok(());
    }
    require_legacy_fallback_allowed(model)?;
    stub().await
}

// Backend-neutral filesystem part of the actual canonical package resolution. Never infer
// revision from cache HEAD or a directory name; use the worker-owned immutable receipt.
#[cfg(any(test, native_lane))]
fn resolve_pinned_native_package(
    data_dir: &std::path::Path,
    repo: &str,
    revision: &str,
    model: &str,
    explicit: Option<&std::path::Path>,
) -> WorkerResult<PathBuf> {
    let pinned = crate::flux3_receipted_snapshot(data_dir, repo, revision, model)
        .ok_or_else(|| WorkerError::InvalidPayload(format!("{model} has no verified exact-revision install receipt for {repo}@{revision}; install or re-install that gated catalog package with its authorized credential. Unpinned cache snapshots are not a fallback")))?;
    crate::flux3_runtime_bundle_check(&pinned, model).map_err(|error| {
        WorkerError::InvalidPayload(format!(
            "{model} pinned package is incomplete or invalid: {error}"
        ))
    })?;
    if let Some(explicit) = explicit {
        if !explicit
            .canonicalize()
            .ok()
            .zip(pinned.canonicalize().ok())
            .is_some_and(|(explicit, pinned)| explicit == pinned)
        {
            return Err(WorkerError::InvalidPayload(format!("{model} modelPath does not match verified {repo}@{revision}; remove the override or install the pinned package")));
        }
    }
    Ok(pinned)
}

/// Reject raw queued layout controls before dispatch, including routes that do not use the
/// generic native render surface. Unsupported models must never silently ignore a box request.
fn validate_flux3_layout_request(request: &ImageRequest) -> WorkerResult<()> {
    let has_controls = if let Some(options) = request.resolved_advanced.as_ref() {
        options.flux3_layout.is_some() || options.flux3_reference_ids.is_some()
    } else {
        #[cfg(test)]
        {
            ["flux3_layout", "flux3_reference_ids"].iter().any(|key| {
                request
                    .advanced
                    .get(*key)
                    .is_some_and(|value| !value.is_null())
            })
        }
        #[cfg(not(test))]
        {
            return Err(WorkerError::InvalidPayload(
                "image options were not resolved".to_owned(),
            ));
        }
    };
    if !sceneworks_core::image_request::flux3::is_model(&request.model) {
        if has_controls {
            return Err(WorkerError::InvalidPayload(format!(
                "{}: FLUX.3 layout controls are unsupported; remove them or select FLUX.3",
                request.model
            )));
        }
        return Ok(());
    }
    if let Some(Err(error)) = &request.flux3_reference_request {
        return Err(WorkerError::InvalidPayload(error.clone()));
    }
    Ok(())
}

/// Run one image generate/edit job. A failure on a convert-at-install model with an engine pin
/// contract is explained (and a damaged converted bundle recorded for the catalog) by
/// [`crate::converted_install::explain_job_result`] — sc-24216: same-size corruption of the bundle
/// or of a shared co-requisite only surfaces as the engine's own load error.
pub(crate) async fn run_image_generate_job(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    portable_aux: &sceneworks_core::portable_aux_bindings::PortableAuxBindings,
) -> WorkerResult<()> {
    let result = run_image_generate_job_unexplained(api, settings, job, portable_aux).await;
    let result = result.map_err(|error| explain_image_reference_error(&job.payload, error));
    crate::converted_install::explain_job_result(settings, &job.payload, result).await
}

// A queued reference can disappear after Studio preflight. Preserve its purpose
// and the captured name in the error the queue and worker log actually display.
fn explain_image_reference_error(payload: &JsonObject, error: WorkerError) -> WorkerError {
    let WorkerError::InvalidPayload(detail) = &error else {
        return error;
    };
    if payload.get("mode").and_then(Value::as_str) != Some("text_to_image") {
        return error;
    }
    let Some(id) = payload.get("referenceAssetId").and_then(Value::as_str) else {
        return error;
    };
    if id.is_empty()
        || !(detail.starts_with(&format!("reference asset {id}:"))
            || detail == &format!("reference asset {id} has no media path"))
    {
        return error;
    }
    let captured = payload
        .get("advanced")
        .and_then(|advanced| advanced.get("imageReference"))
        .filter(|reference| reference.get("assetId").and_then(Value::as_str) == Some(id));
    let name = captured
        .and_then(|reference| reference.get("name"))
        .and_then(Value::as_str)
        .filter(|name| !name.trim().is_empty())
        .unwrap_or("previously selected image");
    let path = captured
        .and_then(|reference| reference.get("filePath"))
        .and_then(Value::as_str)
        .filter(|path| !path.is_empty())
        .map(|path| format!(" ({path})"))
        .unwrap_or_default();
    WorkerError::InvalidPayload(format!(
        "Image reference is on, but \"{name}\"{path} could not be loaded for image-to-image generation. \
         Remove it or select another image in Image reference before running again. Details: {detail}"
    ))
}

/// The RefMod rules that need no artifact, for every image model (SW-7367): only MiniMax-H3-Image
/// takes RefMods, so any other model refuses them here rather than rendering without them, whether
/// the job came through the API, a replay or a raw queue write.
pub(crate) fn ref_mod_preflight(request: &ImageRequest) -> WorkerResult<()> {
    match sceneworks_core::refmod::RefModRequest::from(request).error() {
        Some(message) => Err(WorkerError::InvalidPayload(message)),
        None => Ok(()),
    }
}

async fn run_image_generate_job_unexplained(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    portable_aux: &sceneworks_core::portable_aux_bindings::PortableAuxBindings,
) -> WorkerResult<()> {
    sceneworks_core::moss_image::native_request(
        &job.payload,
        &job.payload
            .get("modelManifestEntry")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default(),
    )
    .map_err(WorkerError::InvalidPayload)?;
    // sc-24215: Supra2-IMG's published interface, re-applied before load (the API refuses the same
    // request before the job exists), so a replayed or hand-built payload never reaches the engine
    // with an input the generic lane would silently drop.
    sceneworks_core::supra2::validate_request(
        &job.payload,
        &job.payload
            .get("modelManifestEntry")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default(),
    )
    .map_err(WorkerError::InvalidPayload)?;
    sceneworks_core::image_request::validate_image_request_payload(
        &job.payload,
        &job.payload
            .get("modelManifestEntry")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default(),
    )
    .map_err(WorkerError::InvalidPayload)?;
    let facts = sceneworks_core::request_validation::facts_for_job(&job.job_type, &job.payload);
    let resolved =
        sceneworks_core::request_validation::resolve_request("image", &job.payload, &facts)
            .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
    let mut request = ImageRequest::from_resolved(&job.payload, resolved.as_payload())
        .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
    // Use the same trusted route projection for admission, including imported provider geometry.
    request.model_manifest_entry = facts;
    // The dispatcher supplies this only after RuntimeSourceGuard has verified and stamped the
    // private source paths. Client-authored advanced fields never populate this slot.
    request.portable_aux = portable_aux.clone();
    if request.project_id.trim().is_empty() {
        return Err(WorkerError::InvalidPayload(
            "Missing payload.projectId".to_owned(),
        ));
    }
    validate_flux3_layout_request(&request)?;
    validate_hires_fix_request(&request)?;
    ref_mod_preflight(&request)?;
    validate_prompt_enhancement_request(&request, settings)?;
    // sc-26241: a named precision tier is honored only on the model and lane that can load it;
    // raw queue writes and stored jobs never passed the API validator.
    flux3_precision::validate_image_quant_tier_request_resolved(
        &request,
        flux3_precision::ImageLane::current(),
    )?;
    // sc-24112: the declared request-geometry envelope, checked ONCE here rather than per lane.
    // The joint attention sequence a route like `qwen_image_2_1` runs over grows with the reference
    // count as well as the target area, and no resolution menu can express that — so a request can
    // satisfy every individual limit and still be outside what the engine can do. This refuses it
    // with the number; it never resizes the image, drops a reference or lowers the batch. Inert for
    // every model that declares no envelope, which is all of them but one.
    if let crate::admission::AdmissionDecision::Refuse(refusal) =
        crate::admission::image::admit_image_geometry_envelope(
            &request.model,
            &request.model_manifest_entry,
            request.width,
            request.height,
            reference_image_count(&request),
            request.count,
        )
    {
        return Err(crate::admission::refusal_to_worker_error(refusal));
    }
    if let Some(decoder_id) = requested_decoder_id(&request) {
        #[cfg(native_lane)]
        {
            let backend = if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            };
            let provider_id = sceneworks_core::decoder_support::provider_id_for_backend(
                &request.model_manifest_entry,
                backend,
            )
            .or_else(|| mlx_model(&request.model).map(|model| model.engine_id().to_owned()))
            .unwrap_or_else(|| request.model.clone());
            validate_selected_decoder_request(&provider_id, decoder_id, &request)?;
        }
        #[cfg(not(native_lane))]
        {
            return Err(WorkerError::InvalidPayload(format!(
                "decoder '{decoder_id}' is unavailable because this worker has no compatible image backend"
            )));
        }
    }
    // Lower nested pose and phase controls once before a provider chooses its route.
    #[cfg(native_lane)]
    let execution = conditioning::ResolvedImageExecution::new(&request)?;
    let project =
        ProjectStore::new(settings.data_dir.clone(), "worker").get_project(&request.project_id)?;
    let project_path = PathBuf::from(project.path);
    tokio::fs::create_dir_all(project_path.join("assets").join("images")).await?;
    // Describe, caption and refine LLMs share this worker's GPU with image generation. Stage their
    // resident model out before ANY image route probes memory or loads (including imported models).
    // The cache owner serializes eviction after any active generation and releases backend buffers
    // before acknowledging it; the idle timeout must not keep a finished LLM job's VRAM occupied.
    #[cfg(native_lane)]
    if crate::refine_model_cache::evict_resident_refiner().await? {
        // Admission must not reuse a heartbeat sampled while the LLM was still resident.
        crate::gpu::invalidate_gpu_utilization(&settings.gpu_id).await;
        tracing::info!(
            event = "image_generation_evicted_resident_refiner",
            job_id = %job.id,
            model = %request.model,
        );
    }

    // sc-8091: when the Image Studio "Upscale" toggle is on, each generated image also yields a
    // second "(Nx upscaled)" asset, so the generation set expects twice as many images. The inline
    // upscale post-pass only runs where the upscaler engines compile (macOS / candle); the
    // stub-only build keeps the base count.
    #[cfg(native_lane)]
    let upscale_mult: u32 = if request.upscale.enabled { 2 } else { 1 };
    #[cfg(not(native_lane))]
    let upscale_mult: u32 = 1;

    // Resolve the MLX dispatch branch once, then bake that branch's real total into
    // the plan so the generation set + streamed `expectedCount` match what lands in
    // the gallery.
    #[cfg(target_os = "macos")]
    let route = {
        let execution = execution.clone();
        let route_settings = settings.clone();
        prepare_image_route_with_progress(api, settings, &job.id, move || {
            prepare_image_route(&execution, &route_settings)
        })
        .await?
    };
    // Whether — and from what — every image this job writes embeds its sanitized workflow
    // (sc-15948). Resolved once here so the base write and the inline-upscale write share one
    // answer, and read live off the config dir so flipping the Settings toggle takes effect on the
    // next job rather than the next launch.
    let workflow_source = workflow_source(settings, &job.payload);

    #[cfg(target_os = "macos")]
    let plan = ImagePlan::with_count_and_adapter(
        &request,
        route.as_ref().map_or(request.count, |route| {
            route.kind().image_count_resolved(&execution, settings)
        }) * upscale_mult,
        route
            .as_ref()
            .map_or(STUB_ADAPTER, |route| route.kind().adapter_label(&request)),
        workflow_source,
    );
    // Windows/CUDA candle lane: resolve the candle dispatch branch once and bake THAT branch's real
    // total into the plan, exactly as the macOS arm does with `resolve_image_route`. An InstantID
    // angle/pose set produces N images (the active angle collection's length, or the pose count) and
    // every strict-pose control lane produces one image per pose (`pose_entries().len()`), not
    // `request.count` — so the generation set + streamed `expectedCount` match what lands in the gallery
    // (sc-5491 InstantID; sc-11171 F-009 strict-pose). `resolve_candle_image_route` returns `None` when
    // candle is disabled, so any other job (or a disabled backend) keeps `request.count`.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let route = {
        let execution = execution.clone();
        let route_settings = settings.clone();
        prepare_image_route_with_progress(api, settings, &job.id, move || {
            prepare_candle_image_route(&execution, &route_settings)
        })
        .await?
    };
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let plan = ImagePlan::with_count_and_adapter(
        &request,
        route.as_ref().map_or(request.count, |route| {
            route.kind().image_count_resolved(&execution, settings)
        }) * upscale_mult,
        route
            .as_ref()
            .map_or(STUB_ADAPTER, |route| route.kind().adapter_label(&request)),
        workflow_source,
    );
    #[cfg(not(native_lane))]
    let plan = ImagePlan::with_count(&request, request.count * upscale_mult, workflow_source);

    let mut plan = plan;
    #[cfg(native_lane)]
    {
        plan.prepared_base_weights = execution.prepared_base_weights().cloned();
    }
    if plan.workflow_source.is_some() {
        plan.model_hash =
            trusted_imported_model_hash(api, settings, job, plan.adapter, &request).await;
    }

    // Pre-flight LoRA family-compat guardrail (sc-3027): reject an incompatible LoRA
    // (e.g. a Flux LoRA on an SDXL model, or a Wan 5B LoRA on the 14B base) before any
    // heavy load, with the same message the Python worker raised — instead of failing
    // deep in the engine's strict adapter loader. Network-type handling (peft LoKr AND third-party
    // LyCORIS both apply on MLX now, epic 3641) is done by routing + `classify_adapter` + the engine.
    sceneworks_core::lora_family::validate_lora_compatibility_with_manifest(
        &request.loras,
        Some(plan.family.as_str()),
        plan.adapter,
        Some(request.model.as_str()),
        (!request.model_manifest_entry.is_empty()).then_some(&request.model_manifest_entry),
    )
    .map_err(WorkerError::InvalidPayload)?;

    #[cfg(native_lane)]
    {
        let route_applies_loras = {
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            {
                route
                    .as_ref()
                    .is_some_and(|route| route.kind().applies_request_loras(&request))
            }
            #[cfg(target_os = "macos")]
            {
                route
                    .as_ref()
                    .is_some_and(|route| route.kind().applies_request_loras())
            }
        };
        // sc-18477: a request-owned adapter stack is part of the generation contract, not an
        // optional hint. Bespoke routes historically bypassed the generic LoadSpec and several of
        // them therefore rendered successfully while silently omitting request.loras. Fail before
        // any model/conditioning load unless the selected executable route explicitly consumes the
        // stack. Each route moves onto the allow-list only in the same change that wires its actual
        // provider load, which makes this guard fail closed for direct worker callers as well as API
        // submissions.
        if !request.loras.is_empty() && !route_applies_loras {
            // Label with the route KIND, not the prepared route itself: the prepared value carries
            // pinned load payloads and is deliberately not `Debug`, and the kind is what names the
            // lane in the refusal anyway.
            let route_label = route
                .as_ref()
                .map(|selected| format!("{:?}", selected.kind()))
                .unwrap_or_else(|| "unavailable".to_owned());
            return Err(WorkerError::InvalidPayload(format!(
                "{} cannot apply the selected LoRA/LoKr stack through the resolved {} image route; \
                 choose a model/request shape whose active backend supports adapters",
                request.model, route_label,
            )));
        }
        if plan.workflow_source.is_some() && route_applies_loras {
            plan.loras = trusted_loras_for_share(api, settings, job, &request).await;
        }
    }

    // macOS: the generic MLX stream plus the bespoke edit lanes (Qwen edit, FLUX.2 edit, SenseNova
    // edit, SDXL img2img/inpaint), and the imported single-file SDXL lane
    // resolve `advanced.nag` against the declared capability themselves, forward it to the provider
    // and record its receipt, like their Candle twins.
    #[cfg(target_os = "macos")]
    let nag_lane = matches!(
        route.as_ref().map(|r| r.kind()),
        Some(
            routing::ImageRoute::Mlx
                | routing::ImageRoute::QwenEdit
                | routing::ImageRoute::Flux2Edit
                | routing::ImageRoute::SensenovaEdit
                | routing::ImageRoute::SdxlAdvanced
                | routing::ImageRoute::CheckpointPlan
                | routing::ImageRoute::KreaImported
                | routing::ImageRoute::KreaEdit
                | routing::ImageRoute::KreaMultiPhase
                | routing::ImageRoute::KreaTurboOnRaw
                | routing::ImageRoute::SdxlImported
        )
    );
    // SW-7523: the lane decides whether it forwards NAG; the provider's declared capability then
    // decides whether NAG runs (see `CandleImageRoute::forwards_nag`).
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let nag_lane = route.as_ref().is_some_and(|r| r.kind().forwards_nag());
    #[cfg(not(native_lane))]
    let nag_lane = false;
    if !nag_lane {
        request
            .reject_active_nag("the selected image route")
            .map_err(WorkerError::InvalidPayload)?;
    }

    let backend = backend_label(&settings.gpu_id);

    // SW-7058 (LANE-2 / APP-5): plan every image job through the shared GenerationLane using the
    // data-driven `DataDrivenImageRouteResolver` backed by `ProviderRegistry`,
    // `CheckpointAdapterRegistration`, and manifest policy (`ModelSpec`).
    let route_input = {
        #[cfg(native_lane)]
        {
            if let Some(selected) = route.as_ref() {
                selected
                    .kind()
                    .to_route_resolution_input(&request, plan.image_count, backend)
            } else {
                let mut stub =
                    crate::generation_lane::route_resolver::ImageRouteResolutionInput::for_class(
                        request.model.clone(),
                        backend,
                        crate::generation_lane::route_resolver::ImageRouteClass::TextToImage,
                        plan.image_count,
                    );
                stub.route_name_override = Some("Stub".to_owned());
                stub.adapter_label_override = Some(plan.adapter.to_owned());
                stub.uses_shared_generator_cache_override = Some(false);
                stub
            }
        }
        #[cfg(not(native_lane))]
        {
            let mut stub =
                crate::generation_lane::route_resolver::ImageRouteResolutionInput::for_class(
                    request.model.clone(),
                    backend,
                    crate::generation_lane::route_resolver::ImageRouteClass::TextToImage,
                    plan.image_count,
                );
            stub.route_name_override = Some("Stub".to_owned());
            stub.adapter_label_override = Some(plan.adapter.to_owned());
            stub.uses_shared_generator_cache_override = Some(false);
            stub
        }
    };
    let lane_plan = crate::generation_lane::GenerationLane::plan(
        &job.id,
        job.job_type.clone(),
        &request.model,
        &route_input,
        &crate::generation_lane::route_resolver::DataDrivenImageRouteResolver::for_runtime(),
        crate::generation_lane::WatchdogPolicy::for_settings(settings),
    )?;

    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    update_job(
        api,
        &job.id,
        image_progress(
            JobStatus::Preparing,
            ProgressStage::Preparing,
            0.05,
            &format!("Preparing {} image(s).", plan.image_count),
            None,
            backend,
        ),
    )
    .await?;

    // Everything from here to the terminal post is covered by a region heartbeat.
    //
    // The routes below each run a pre-load admission pass — provider footprint queries, the tier
    // ladder's residency probes, decode-quality binding — before they open a generation stream, and
    // only the stream has a heartbeat of its own (its `select!` interval arm, sc-4276). The pass
    // between the two posted nothing: on a 33 GB Krea bundle it measured 95 s, and the 90 s stale
    // sweep marked the job `interrupted` under a healthy worker, which then died on its next
    // progress POST with `409 ... is already interrupted`.
    //
    // Scoped at the dispatch seam rather than inside one route on purpose. Every arm below has the
    // same pass and would otherwise each have to remember its own pump; overlapping the stream's
    // interval arm costs nothing, because a heartbeat is an idempotent `last_seen_at` stamp.
    let preload_heartbeat = crate::progress::HeartbeatPump::start(api, settings, &job.id);

    // SW-7059 (APP-5 / §4.4): own private provisional staging under
    // `<project>/.staging/attempts/<job_id>/<attempt_id>/` for this claiming attempt.
    // All image outputs (native, stub, inline upscale) write into this private tree;
    // nothing reaches public `assets/` or `project.db` until terminal commit succeeds.
    let attempt_stager = crate::generation_lane::staging::shared_stager(
        crate::generation_lane::staging::AttemptOutputStager::for_active_attempt(
            project_path.clone(),
            &job.id,
            &settings.worker_id,
        ),
    );

    let execution_result: WorkerResult<()> = crate::progress::with_active_attempt_stager(
        Some(attempt_stager.clone()),
        async {
            let mut asset_writes: Vec<Value> = Vec::with_capacity(plan.image_count as usize);

            // SW-6132: the lossy attention kernels (INT8 / Sol-Attn) exist only in the candle runtime. A
            // build without it (the MLX worker) refuses the opt-in with a typed error rather than
            // rendering the exact path in its place. The API refuses it earlier on an MLX host.
            #[cfg(not(all(not(target_os = "macos"), feature = "backend-candle")))]
            if request.lossy_attention().is_some_and(|wire| wire.any()) {
                return Err(WorkerError::InvalidPayload(
                    sceneworks_core::options::lossy_attention::mlx_refusal(&request.model).detail,
                ));
            }

            // Real in-process MLX inference on macOS for engine-backed models; otherwise the
            // procedural stub (keeps non-macOS + not-yet-ported models working).
            #[cfg(target_os = "macos")]
            let handled = matches!(
                dispatch::execute_mlx_image_route(
                    route,
                    api,
                    settings,
                    job,
                    &execution,
                    &plan,
                    &project_path,
                    backend,
                    &mut asset_writes
                )
                .await?,
                dispatch::ImageRouteOutcome::Handled
            );
            // Windows/CUDA candle execution path (sc-3675, epic 3672). The macOS dispatch above is MLX-bound;
            // this branch executes the single route selected by `resolve_candle_image_route`, covering the
            // generic registered-generator stream plus the bespoke edit, reference, identity, control,
            // imported, and ComfyUI lanes. Every route uses the same neutral assetWrites/progress/cancellation
            // harness. Gated on `backend_candle_enabled` (default off), so disabling Candle preserves the stub
            // behavior.
            // SW-7276: the shared candle FlashAttention-2 toggle, set once per job from `advanced.flashAttn`
            // (default on) for EVERY candle image lane and model family, before the route loads.
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            crate::attention_path::apply_image_request(&execution);
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            let handled = matches!(
                dispatch::execute_candle_image_route(
                    route,
                    api,
                    settings,
                    job,
                    &execution,
                    &plan,
                    &project_path,
                    backend,
                    &mut asset_writes
                )
                .await?,
                dispatch::ImageRouteOutcome::Handled
            );
            #[cfg(not(native_lane))]
            let handled = false;

            // An MLX-routed model id whose weights/snapshot didn't resolve must fail
            // loudly with a precise re-download error instead of completing the job
            // with procedural stub output (sc-4176, epic 3482 "unsupported jobs error
            // loudly"). `mlx_available` is the last dispatch arm, so reaching here
            // with a known engine model means exactly that its weights are unusable.
            // Model ids outside the engine families still stub (test models,
            // not-yet-ported families, non-macOS lanes).
            #[cfg(target_os = "macos")]
            if !handled {
                if let Some(gap) = stream::mlx_weights_gap_for_execution(&execution, settings) {
                    return Err(WorkerError::InvalidPayload(gap));
                }
            }

            // The candle twin of the gate above (sc-20529). An `edit_image` job on an UNCONVERTED
            // convert-at-install model is claimed by no candle route at all — every `…_available` edit gate
            // collapses the resolver's typed `Err` to `false`, and each terminal ladder arm excludes
            // `mode == "edit_image"` — so it arrived here and completed with procedural stub output instead
            // of the actionable "convert it first" refusal the t2i lanes already raise. Fail loudly with the
            // SAME preflight message (sc-5099 no-silent-fallback). `None` for every other job, so ordinary
            // stub models still stub.
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            if !handled {
                if let Some(gap) = candle_weights_gap(&request) {
                    return Err(WorkerError::InvalidPayload(gap));
                }
            }

            dispatch_legacy_fallback(&request.model, handled, || async {
                if request.hires_fix.enabled {
                    return Err(WorkerError::InvalidPayload(
                        "Hires.fix requires a native image engine with img2img support; this job resolved only to the procedural stub."
                            .to_owned(),
                    ));
                }
                generate_stub_stream(
                    api,
                    settings,
                    job,
                    &plan,
                    &project_path,
                    backend,
                    &mut asset_writes,
                )
                .await
            })
            .await?;

            // sc-8091: Image Studio "Upscale" toggle. The native worker never ported the Python inline-upscale
            // path, so the UI's `upscale` request was silently dropped (images came out at the base size). Mirror
            // Python: after the base images land, upscale each with the selected engine and append a second
            // "(Nx upscaled)" asset. Gated to where the upscaler engines compile (macOS / candle).
            #[cfg(native_lane)]
            if request.upscale.enabled {
                apply_inline_upscale(
                    api,
                    settings,
                    job,
                    &plan,
                    &project_path,
                    backend,
                    &mut asset_writes,
                )
                .await?;
            }

            // SW-6132: a job that opted in to a lossy attention kernel records, on each asset's recipe,
            // what the engine actually ran (INT8 / Sol-Attn calls, refusals, adaptations) beside the
            // request (`rawAdapterSettings.attentionExecution`).
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            crate::attention_path::record_attention_execution_on_assets(&mut asset_writes);

            // Explicitly, and BEFORE the terminal post. A pump tick that lands after the job completes is
            // a no-op on the job row (the heartbeat's job update is scoped to the owning worker), but it
            // would still write `busy` + this job id back onto the WORKER row — racing the loop's own Idle
            // heartbeat and briefly advertising a worker that is free as occupied.
            drop(preload_heartbeat);

            // A render's non-fatal engine warnings (sc-25681, e.g. Iris's `caption_truncated`) are on each
            // asset's provenance; the completion message names them too, so the user sees them on the job
            // without opening an asset.
            #[cfg(native_lane)]
            let warnings = lane_controls::job_warning_messages(&asset_writes);
            #[cfg(not(native_lane))]
            let warnings: Vec<String> = Vec::new();
            let mut publisher =
                crate::generation_lane::image_adapter::AttemptImageAttemptPublisher::new(
                    api,
                    settings,
                    job,
                    &plan,
                    backend,
                    upscale_mult,
                    attempt_stager.clone(),
                );
            crate::generation_lane::image_adapter::commit_image_generation_outcome(
                lane_plan,
                asset_writes,
                warnings,
                &mut publisher,
            )
            .await?;
            Ok(())
        },
    )
    .await;
    if let Err(err) = execution_result {
        crate::generation_lane::staging::handle_terminal_commit_error(&attempt_stager, &err);
        return Err(err);
    }
    Ok(())
}

/// `rawAdapterSettings` key of the completed Chained Denoise Passes execution receipt (SW-7048).
pub(crate) const CHAINED_DENOISE_PASSES_RECEIPT_KEY: &str = "workerChainedDenoisePassesReceipt";

/// Extract [`gen_core::WholeJobWorkLimits`] from a model manifest entry, failing closed on any
/// malformed or unsupported-version `whole_job_limits` block instead of silently falling back to
/// `WholeJobWorkLimits::v1()`.
pub(crate) fn whole_job_work_limits_for_manifest(
    model: &str,
    entry: &JsonObject,
) -> WorkerResult<gen_core::WholeJobWorkLimits> {
    let raw = entry
        .get("feature_details")
        .and_then(|d| d.pointer("/chained_denoise_passes/parameter_schema/passes/whole_job_limits"))
        .or_else(|| entry.get("whole_job_work_limits"));
    match raw {
        None | Some(Value::Null) => Ok(gen_core::WholeJobWorkLimits::v1()),
        Some(value) => {
            let limits: gen_core::WholeJobWorkLimits = serde_json::from_value(value.clone())
                .map_err(|err| {
                    WorkerError::InvalidPayload(format!(
                        "{model}: invalid whole_job_limits in model manifest: {err}"
                    ))
                })?;
            limits
                .validate_version()
                .map_err(|err| WorkerError::InvalidPayload(format!("{model}: {err}")))?;
            Ok(limits)
        }
    }
}

/// Forward validated `advanced.cfgZeroStar = true` into `gen_core::FeatureParams` so shared
/// MLX/Candle image and audio pass runners actually dispatch `GuidanceOperator::CfgZeroStar`
/// (in both single-pass and user-authored chained-pass requests) while preserving the
/// `features.extra["cfg_zero_star"] = true` feature marker (`SW-7050`, `PAT-1`).
pub(crate) fn apply_cfg_zero_star_to_features(
    features: &mut gen_core::FeatureParams,
    cfg_zero_star: bool,
) {
    if !cfg_zero_star {
        return;
    }
    features.extra.insert(
        gen_core::CfgZeroStarFeature::ID.to_owned(),
        Value::Bool(true),
    );
    match features.chained_denoise_passes.as_mut() {
        Some(spec) => {
            for pass in &mut spec.passes {
                if pass.guidance_operator.is_none() {
                    pass.guidance_operator =
                        Some(gen_core::guidance::GuidanceOperator::CfgZeroStar);
                }
            }
        }
        None => {
            features.chained_denoise_passes = Some(gen_core::ChainedDenoisePassesSpec::new(vec![
                gen_core::ChainedDenoisePassEntry {
                    guidance_operator: Some(gen_core::guidance::GuidanceOperator::CfgZeroStar),
                    ..Default::default()
                },
            ]));
        }
    }
}

/// Extract a [`sceneworks_core::execution_receipt::ChainedDenoisePassesReceipt`] from a
/// completed image fact (`serde_json::Value`) or job result map (`SW-7048`).
pub(crate) fn extract_chained_denoise_passes_receipt_value(
    fact: &serde_json::Value,
) -> Option<serde_json::Value> {
    fact.get(CHAINED_DENOISE_PASSES_RECEIPT_KEY)
        .or_else(|| fact.pointer("/rawAdapterSettings/workerChainedDenoisePassesReceipt"))
        .cloned()
}

/// Extract or convert a [`sceneworks_core::execution_receipt::LowResStartReceipt`] from a
/// completed image fact (`serde_json::Value`) or job result map.
pub(crate) fn extract_low_res_start_receipt_value(
    fact: &serde_json::Value,
) -> Option<serde_json::Value> {
    if let Some(direct) = fact
        .get("workerLowResStartReceipt")
        .or_else(|| fact.pointer("/rawAdapterSettings/lowResStartReceipt"))
    {
        return Some(direct.clone());
    }
    let report = fact
        .get(sceneworks_core::options::low_res_start::LOW_RES_START_REPORT_KEY)
        .or_else(|| fact.pointer("/rawAdapterSettings/lowResStartExecutionReport"))?;
    let obj = report.as_object()?;
    let version = obj
        .get("version")?
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())?;
    let k = obj.get("k")?.as_u64().and_then(|v| u32::try_from(v).ok())?;
    let executed_steps = obj
        .get("executed_steps")?
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())?;
    let scale = sceneworks_core::execution_receipt::normalize_low_res_start_scale(
        obj.get("scale")?.as_f64()?,
    );
    let low_w = obj
        .get("low_width")?
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())?;
    let low_h = obj
        .get("low_height")?
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())?;
    let full_w = obj
        .get("full_width")?
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())?;
    let full_h = obj
        .get("full_height")?
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())?;
    let target_pass = report
        .pointer("/estimate_provenance/pass_index")
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);
    let estimator = obj.get("estimator")?.as_str()?.to_owned();
    let transition_arithmetic = obj
        .get("transition_arithmetic_id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or(sceneworks_core::execution_receipt::LOW_RES_START_TRANSITION_ARITHMETIC_V1)
        .to_owned();
    let transition_seed_scheme = obj
        .get("transition_seed_derivation_id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or(sceneworks_core::execution_receipt::LOW_RES_START_TRANSITION_SEED_SCHEME_V1)
        .to_owned();
    let receipt = sceneworks_core::execution_receipt::LowResStartReceipt {
        version,
        k,
        executed_steps,
        scale,
        low_w,
        low_h,
        full_w,
        full_h,
        target_pass,
        estimator,
        schedule_policy: sceneworks_core::execution_receipt::LOW_RES_START_SCHEDULE_POLICY_V1
            .to_owned(),
        transition_arithmetic,
        transition_seed_scheme,
        selected_rung: None,
    };
    serde_json::to_value(receipt).ok()
}

/// Build the output map from files already written by this worker, after all
/// inline variants are appended and before the terminal POST. A provider report
/// belongs to the asset's producing render; request settings and sidecars never
/// stand in for engine observations.
pub(crate) fn image_execution_receipt(
    asset_writes: &[Value],
    image_count: usize,
    hash_artifact: impl Fn(&str, &str) -> WorkerResult<String>,
) -> WorkerResult<sceneworks_core::execution_receipt::WorkerExecutionReceipt> {
    use sceneworks_core::execution_receipt::{OutputExecutionBinding, WorkerExecutionReceipt};

    let mut outputs = (0..image_count)
        .map(|output_index| OutputExecutionBinding {
            output_index,
            execution: None,
            artifact_ids: Vec::new(),
            artifact_sha256: Vec::new(),
            stages: Vec::new(),
        })
        .collect::<Vec<_>>();
    let mut child_reports = vec![None; image_count];
    for fact in asset_writes {
        let output_index = fact
            .get("index")
            .and_then(Value::as_u64)
            .and_then(|index| usize::try_from(index).ok())
            .filter(|index| *index < image_count)
            .ok_or_else(|| {
                WorkerError::InvalidPayload("completed image output index is invalid".into())
            })?;
        let id = fact
            .get("assetId")
            .and_then(Value::as_str)
            .ok_or_else(|| WorkerError::InvalidPayload("completed image asset has no ID".into()))?;
        let relative = fact
            .get(sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY)
            .or_else(|| fact.get("mediaPath"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                WorkerError::InvalidPayload("completed image asset has no media path".into())
            })?;
        outputs[output_index].artifact_ids.push(id.to_owned());
        outputs[output_index]
            .artifact_sha256
            .push(hash_artifact(id, relative)?);
        if let Some(report) = fact.get("workerExecutionReport") {
            let slot = &mut outputs[output_index].execution;
            if slot.as_ref().is_some_and(|previous| previous != report) {
                return Err(WorkerError::InvalidPayload(
                    "completed image output has conflicting provider reports".into(),
                ));
            }
            *slot = Some(report.clone());
        }
        if let Some(stages) = fact.get("workerExecutionStages") {
            let parsed: Vec<sceneworks_core::execution_receipt::ExecutionStageBinding> =
                serde_json::from_value(stages.clone()).map_err(WorkerError::Json)?;
            if parsed.is_empty() || !outputs[output_index].stages.is_empty() {
                return Err(WorkerError::InvalidPayload(
                    "completed image output has duplicate or empty provider stages".into(),
                ));
            }
            outputs[output_index].stages = parsed;
        }
        if let Some(report) = fact.get("workerChildExecutionReport") {
            if child_reports[output_index]
                .replace(report.clone())
                .is_some()
            {
                return Err(WorkerError::InvalidPayload(
                    "completed image output has more than one child provider report".into(),
                ));
            }
        }
    }
    if outputs.iter().any(|output| output.artifact_ids.is_empty()) {
        return Err(WorkerError::InvalidPayload(
            "completed image output has no artifact".into(),
        ));
    }
    for (output, child) in outputs.iter_mut().zip(child_reports) {
        if let Some(child) = child {
            if !output.stages.is_empty() {
                output
                    .stages
                    .push(sceneworks_core::execution_receipt::ExecutionStageBinding {
                        stage: "child_transform".into(),
                        execution: child,
                    });
                continue;
            }
            let base = output.execution.take().unwrap_or_else(|| {
                serde_json::to_value(gen_core::generator::ExecutionIdentity::provider_default())
                    .expect("provider default serializes")
            });
            output.stages = vec![
                sceneworks_core::execution_receipt::ExecutionStageBinding {
                    stage: "base_render".into(),
                    execution: base,
                },
                sceneworks_core::execution_receipt::ExecutionStageBinding {
                    stage: "child_transform".into(),
                    execution: child,
                },
            ];
        }
    }
    let shared = outputs
        .first()
        .and_then(|output| output.execution.as_ref())
        .cloned();
    let shared = shared.filter(|report| {
        report
            .pointer("/identity/output_units")
            .and_then(Value::as_u64)
            == Some(image_count as u64)
            && outputs
                .iter()
                .all(|output| output.execution.as_ref() == Some(report))
    });
    if shared.is_some() {
        for output in &mut outputs {
            output.execution = None;
        }
    }
    Ok(WorkerExecutionReceipt {
        version: sceneworks_core::execution_receipt::EXECUTION_RECEIPT_VERSION,
        execution: shared.unwrap_or_else(|| {
            serde_json::json!({
                "state":"unavailable",
                "reason":{
                    "code":"provider_report_unavailable",
                    "detail":"completed image route has not supplied a provider execution report",
                    "missing_facts":["provider_resolved_execution"]
                }
            })
        }),
        outputs,
        stages: Vec::new(),
        low_res_start: asset_writes
            .first()
            .and_then(extract_low_res_start_receipt_value)
            .map(serde_json::from_value)
            .transpose()
            .map_err(WorkerError::Json)?,
        chained_denoise_passes: asset_writes
            .first()
            .and_then(extract_chained_denoise_passes_receipt_value)
            .map(serde_json::from_value)
            .transpose()
            .map_err(WorkerError::Json)?,
    })
}

#[cfg(test)]
fn fixture_image_execution_receipt(
    project_path: &Path,
    facts: &[Value],
    count: usize,
) -> WorkerResult<sceneworks_core::execution_receipt::WorkerExecutionReceipt> {
    image_execution_receipt(facts, count, |_, relative| {
        let path = sceneworks_core::safe_path::resolve_local_file(project_path, relative)?;
        Ok(sceneworks_core::hashing::sha256_file(&path)?)
    })
}

#[cfg(test)]
#[test]
fn checkpoint_prompt_batch_total_preserves_recipe_count_and_completes_receipt() {
    let project = tempfile::tempdir().unwrap();
    let mut entry = serde_json::json!({
        "id":"serenity-batch", "family":"moss-image", "baseModel":"moss_image_base",
        "catalogScope":"user"
    })
    .as_object()
    .unwrap()
    .clone();
    sceneworks_core::checkpoint_loader::apply_bound_base_defaults(&mut entry).unwrap();
    let payload = serde_json::json!({
        "projectId":"p", "model":"serenity-batch", "prompt":"first",
        "prompts":["first","second"], "count":2, "width":16, "height":16,
        "seed":42, "modelManifestEntry":entry
    })
    .as_object()
    .unwrap()
    .clone();
    let request = ImageRequest::from_resolved(&payload, &payload).unwrap();
    let settings = crate::test_env::offline_settings();
    #[cfg(target_os = "macos")]
    let total = routing::ImageRoute::CheckpointPlan.image_count(&request, &settings);
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let total = routing::CandleImageRoute::CheckpointPlan.image_count(&request, &settings);
    #[cfg(not(native_lane))]
    let total = {
        let _ = settings;
        request.image_count()
    };
    assert_eq!(total, 4);
    let plan = ImagePlan::with_count(&request, total, Some(Arc::new(payload)));
    assert_eq!(plan.generation_set["count"], 4);
    let mut facts = Vec::new();
    for index in 0..total as usize {
        let fact = write_image_asset(
            &plan,
            index,
            42 + index as i64,
            16,
            16,
            vec![0; 16 * 16 * 3],
            plan.adapter,
            JsonObject::new(),
            project.path(),
        )
        .unwrap();
        assert_eq!(fact["count"], 2);
        assert_eq!(fact["model"], "serenity-batch");
        assert_eq!(
            fact["prompt"],
            ["first", "first", "second", "second"][index]
        );
        let share = sceneworks_core::workflow_png::read_workflow_chunk_file(
            &project.path().join(fact["mediaPath"].as_str().unwrap()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(share.count, Some(2));
        facts.push(Value::Object(fact));
    }
    let receipt = fixture_image_execution_receipt(project.path(), &facts, total as usize).unwrap();
    assert_eq!(receipt.outputs.len(), 4);
    assert_eq!(receipt.outputs[3].output_index, 3);
    let result = serde_json::json!({"expectedCount":total,"assetWrites":facts});
    sceneworks_core::execution_receipt::validate_worker_receipt(
        &receipt,
        result.as_object().unwrap(),
    )
    .unwrap();
}

#[cfg(test)]
#[test]
fn completed_image_receipt_includes_variation_discarded_during_batch() {
    let temp = tempfile::tempdir().unwrap();
    let store = ProjectStore::new(temp.path().join("data"), "test");
    let project = store.create_project("Discard during generation").unwrap();
    let root = Path::new(&project.path);
    std::fs::create_dir_all(root.join("assets/images/set")).unwrap();
    let mut facts = Vec::new();
    for index in 0..4 {
        let id = format!("variation-{index}");
        let relative = format!("assets/images/set/{id}.png");
        std::fs::write(root.join(&relative), format!("rendered variation {index}")).unwrap();
        let fact = serde_json::json!({
            "assetId":id, "index":index, "mediaPath":relative, "mimeType":"image/png",
            "displayName":id, "model":"test", "prompt":"test",
            "createdAt":"2026-11-28T00:00:00Z"
        });
        facts.push(fact);
        // Each subsequent progress report repeats all previously published variations.
        for reported in &facts {
            store
                .persist_generated_asset(&project.id, "job", "set", reported)
                .unwrap();
        }
        if index == 0 {
            store.delete_asset(&project.id, &id).unwrap();
        }
    }
    let receipt = image_execution_receipt(&facts, 4, |id, relative| {
        Ok(store.generated_asset_sha256(&project.id, id, relative)?)
    })
    .unwrap();
    assert_eq!(receipt.outputs.len(), 4);
    for (index, output) in receipt.outputs.iter().enumerate() {
        assert_eq!(output.artifact_ids, [format!("variation-{index}")]);
        assert_eq!(
            output.artifact_sha256,
            [sceneworks_core::hashing::sha256_bytes(
                format!("rendered variation {index}").as_bytes()
            )]
        );
    }
    sceneworks_core::execution_receipt::validate_worker_receipt(
        &receipt,
        serde_json::json!({"expectedCount":4,"assetWrites":facts})
            .as_object()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        store.get_asset(&project.id, "variation-0").unwrap()["status"]["trashed"],
        true
    );
    assert!(!root
        .join("assets/images/set/variation-0.sceneworks.json")
        .exists());
}

#[cfg(test)]
#[test]
fn completed_image_receipt_hashes_written_bytes_and_rejects_escape() {
    let project = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(project.path().join("assets/images")).unwrap();
    std::fs::write(
        project.path().join("assets/images/render.png"),
        b"rendered bytes",
    )
    .unwrap();
    std::fs::write(outside.path().join("outside.png"), b"other bytes").unwrap();
    let facts = vec![serde_json::json!({
        "assetId":"asset-one", "index":0, "mediaPath":"assets/images/render.png"
    })];
    let receipt = fixture_image_execution_receipt(project.path(), &facts, 1).unwrap();
    assert_eq!(receipt.outputs[0].artifact_ids, ["asset-one"]);
    assert_eq!(
        receipt.outputs[0].artifact_sha256[0],
        sceneworks_core::hashing::hex(&Sha256::digest(b"rendered bytes"))
    );
    assert_eq!(receipt.execution["state"], "unavailable");
    let escaped = vec![serde_json::json!({
        "assetId":"asset-one", "index":0, "mediaPath":outside.path().join("outside.png")
    })];
    assert!(fixture_image_execution_receipt(project.path(), &escaped, 1).is_err());

    // End-to-end receipt test using actual lane-produced lowResStartExecutionReport facts:
    let mut lane_facts = crate::JsonObject::new();
    lane_facts.insert("assetId".into(), serde_json::json!("asset-one"));
    lane_facts.insert("index".into(), serde_json::json!(0));
    lane_facts.insert(
        "mediaPath".into(),
        serde_json::json!("assets/images/render.png"),
    );
    #[cfg(native_lane)]
    {
        let resolved_plan = gen_core::LowResStartSpec::new(8, Some(0.3333333_f32))
            .with_estimate_source(gen_core::EstimateSource::EndpointEvaluation)
            .resolve_geometry("flux1_dev", 1024, 1024, 28, 8, 2, 16, 256)
            .unwrap();
        let sigmas: Vec<f32> = (0..=28).map(|i| 1.0 - (i as f32 / 28.0)).collect();
        let report = resolved_plan
            .execution_report(
                0,
                &sigmas,
                gen_core::sampling::Solver::Euler,
                "embedded_guidance",
                3.5,
                "base_dit",
                "bf16",
                2,
                1,
                16,
                42,
            )
            .unwrap();
        lane_controls::record_low_res_start_execution_report(&mut lane_facts, Some(&report));
    }
    #[cfg(not(native_lane))]
    {
        lane_facts.insert(
            "lowResStartExecutionReport".into(),
            serde_json::json!({
                "recipe_id": "low_res_start",
                "version": 1,
                "k": 8,
                "executed_steps": 28,
                "scale": 0.3333333_f32,
                "low_width": 336,
                "low_height": 336,
                "full_width": 1024,
                "full_height": 1024,
                "estimator": "endpoint_evaluation_v1",
                "estimate_provenance": { "pass_index": 0 },
                "transition_arithmetic_id": "unpack_f32_bilinear_half_pixel_clamp_renoise_repack_v1",
                "transition_seed_derivation_id": "low_res_start_transition_v1"
            }),
        );
    }
    let low_res_receipt = fixture_image_execution_receipt(
        project.path(),
        &[serde_json::Value::Object(lane_facts)],
        1,
    )
    .unwrap();
    let recorded_low_res = low_res_receipt
        .low_res_start
        .clone()
        .expect("lane-produced low_res_start report must populate receipt.low_res_start");
    assert_eq!(recorded_low_res.version, 1);
    assert_eq!(recorded_low_res.k, 8);
    assert_eq!(recorded_low_res.executed_steps, 28);
    assert!(
        sceneworks_core::execution_receipt::low_res_start_scales_match(
            recorded_low_res.scale,
            0.3333333
        )
    );
    assert_eq!(recorded_low_res.low_w, 336);
    assert_eq!(recorded_low_res.low_h, 336);
    assert_eq!(recorded_low_res.full_w, 1024);
    assert_eq!(recorded_low_res.full_h, 1024);
    assert_eq!(recorded_low_res.estimator, "endpoint_evaluation_v1");

    // Verify completed-receipt-to-replay binding succeeds for a scale with >6 decimal places:
    let trusted_receipt = sceneworks_core::execution_receipt::TrustedExecutionReceipt {
        version: low_res_receipt.version,
        job_id: "job-1".to_owned(),
        job_type: "image_generate".to_owned(),
        worker_id: "worker-1".to_owned(),
        attempt_id: "attempt-1".to_owned(),
        accepted_backend: "mlx".to_owned(),
        accepted_device: "metal".to_owned(),
        accepted_source_route: None,
        inference_revision: "fd91147c4069d8ad8fedace3847e01415efaedc8".to_owned(),
        accepted_binding_sha256: "binding-sha".to_owned(),
        accepted_result_sha256: "result-sha".to_owned(),
        execution: low_res_receipt.execution.clone(),
        outputs: low_res_receipt.outputs.clone(),
        stages: low_res_receipt.stages.clone(),
        low_res_start: low_res_receipt.low_res_start.clone(),
        chained_denoise_passes: low_res_receipt.chained_denoise_passes.clone(),
    };
    let replay_payload = serde_json::json!({
        "model": "flux_dev",
        "mode": "text_to_image",
        "width": 1024,
        "height": 1024,
        "advanced": {
            "steps": 28,
            "lowResStart": { "version": 1, "k": 8, "scale": 0.3333333 }
        }
    });
    sceneworks_core::execution_receipt::require_low_res_start_replay_binding(
        &trusted_receipt,
        replay_payload.as_object().unwrap(),
    )
    .expect("completed receipt with >6 decimal scale must pass replay binding");
}

#[cfg(all(test, native_lane))]
#[test]
fn inline_upscale_receipt_orders_base_and_child_reports_with_both_png_hashes() {
    let project = tempfile::tempdir().unwrap();
    std::fs::write(project.path().join("base.png"), b"base bytes").unwrap();
    std::fs::write(project.path().join("child.png"), b"final child bytes").unwrap();
    let base =
        serde_json::to_value(gen_core::generator::ExecutionIdentity::provider_default()).unwrap();
    let child =
        serde_json::to_value(crate::upscale_jobs::real_esrgan_execution_unavailable()).unwrap();
    let facts = vec![
        serde_json::json!({"assetId":"base","index":0,"mediaPath":"base.png","workerExecutionReport":base.clone()}),
        serde_json::json!({"assetId":"child","index":0,"mediaPath":"child.png","sourceAssetId":"base",
            "workerExecutionReport":base,"workerChildExecutionReport":child}),
    ];
    let receipt = fixture_image_execution_receipt(project.path(), &facts, 1).unwrap();
    assert_eq!(receipt.outputs[0].artifact_ids, ["base", "child"]);
    assert_eq!(receipt.outputs[0].stages[0].stage, "base_render");
    assert_eq!(receipt.outputs[0].stages[1].stage, "child_transform");
    assert_eq!(receipt.outputs[0].stages[1].execution, child);
    assert_eq!(
        receipt.outputs[0].artifact_sha256[1],
        sceneworks_core::hashing::hex(&Sha256::digest(b"final child bytes"))
    );
    let result = serde_json::json!({"expectedCount":2,"assetWrites":facts});
    sceneworks_core::execution_receipt::validate_worker_receipt(
        &receipt,
        result.as_object().unwrap(),
    )
    .unwrap();
    let mut reversed = receipt.clone();
    reversed.outputs[0].stages.swap(0, 1);
    assert_eq!(
        sceneworks_core::execution_receipt::validate_worker_receipt(
            &reversed,
            result.as_object().unwrap(),
        )
        .unwrap_err()
        .reason,
        "invalid_output_stages"
    );
    let mut omitted = result;
    omitted["assetWrites"][1]
        .as_object_mut()
        .unwrap()
        .remove("workerChildExecutionReport");
    assert_eq!(
        sceneworks_core::execution_receipt::validate_worker_receipt(
            &receipt,
            omitted.as_object().unwrap(),
        )
        .unwrap_err()
        .reason,
        "output_stages_changed"
    );
}

#[cfg(test)]
#[test]
fn image_receipt_binds_restored_and_hires_stages_to_final_outputs() {
    let project = tempfile::tempdir().unwrap();
    let report =
        serde_json::to_value(gen_core::generator::ExecutionIdentity::provider_default()).unwrap();
    for (name, bytes) in [
        ("direct.png", &b"direct"[..]),
        ("restored.png", &b"restored"[..]),
        ("hires.png", &b"hires"[..]),
    ] {
        std::fs::write(project.path().join(name), bytes).unwrap();
    }
    let restored_stages = serde_json::json!([
        {"stage":"angle","execution":report},
        {"stage":"restore_face","execution":report},
    ]);
    let hires_stages = serde_json::json!([
        {"stage":"base","execution":report},
        {"stage":"refine","execution":report},
    ]);
    let facts = vec![
        serde_json::json!({"assetId":"direct","index":0,"mediaPath":"direct.png","workerExecutionReport":report}),
        serde_json::json!({"assetId":"restored","index":1,"mediaPath":"restored.png","workerExecutionReport":report,"workerExecutionStages":restored_stages}),
        serde_json::json!({"assetId":"hires","index":2,"mediaPath":"hires.png","workerExecutionReport":report,"workerExecutionStages":hires_stages}),
    ];
    let receipt = fixture_image_execution_receipt(project.path(), &facts, 3).unwrap();
    assert!(receipt.outputs[0].stages.is_empty());
    assert_eq!(receipt.outputs[1].stages[0].stage, "angle");
    assert_eq!(receipt.outputs[1].stages[1].stage, "restore_face");
    assert_eq!(receipt.outputs[2].stages[0].stage, "base");
    assert_eq!(receipt.outputs[2].stages[1].stage, "refine");
    assert_eq!(
        receipt.outputs[1].artifact_sha256[0],
        sceneworks_core::hashing::hex(&Sha256::digest(b"restored"))
    );
    let result = serde_json::json!({"expectedCount":3,"assetWrites":facts});
    sceneworks_core::execution_receipt::validate_worker_receipt(
        &receipt,
        result.as_object().unwrap(),
    )
    .unwrap();
    let mut swapped = receipt.clone();
    swapped.outputs[1].stages.swap(0, 1);
    assert_eq!(
        sceneworks_core::execution_receipt::validate_worker_receipt(
            &swapped,
            result.as_object().unwrap(),
        )
        .unwrap_err()
        .reason,
        "invalid_output_stages"
    );
    let mut missing = result;
    missing["assetWrites"][1]
        .as_object_mut()
        .unwrap()
        .remove("workerExecutionStages");
    assert_eq!(
        sceneworks_core::execution_receipt::validate_worker_receipt(
            &receipt,
            missing.as_object().unwrap(),
        )
        .unwrap_err()
        .reason,
        "output_stages_changed"
    );
}

#[cfg(test)]
#[test]
fn image_receipt_appends_child_after_inline_base_stages() {
    let project = tempfile::tempdir().unwrap();
    std::fs::write(project.path().join("base.png"), b"base").unwrap();
    std::fs::write(project.path().join("child.png"), b"child").unwrap();
    let base =
        serde_json::to_value(gen_core::generator::ExecutionIdentity::provider_default()).unwrap();
    let child = serde_json::json!({"state":"unavailable","reason":{
        "code":"provider_report_unavailable","detail":"fixture",
        "missing_facts":["provider_resolved_execution"]
    }});
    for stages in [
        serde_json::json!([
            {"stage":"identity","execution":base},
            {"stage":"restore_face","execution":base}
        ]),
        serde_json::json!([
            {"stage":"base","execution":base},
            {"stage":"refine","execution":base}
        ]),
    ] {
        let facts = vec![
            serde_json::json!({"assetId":"base","index":0,"mediaPath":"base.png",
                "workerExecutionReport":base,"workerExecutionStages":stages}),
            serde_json::json!({"assetId":"child","index":0,"mediaPath":"child.png",
                "sourceAssetId":"base","workerExecutionReport":base,
                "workerChildExecutionReport":child}),
        ];
        let receipt = fixture_image_execution_receipt(project.path(), &facts, 1).unwrap();
        assert_eq!(receipt.outputs[0].stages.len(), 3);
        assert_eq!(receipt.outputs[0].stages[2].stage, "child_transform");
        let result = serde_json::json!({"expectedCount":2,"assetWrites":facts});
        sceneworks_core::execution_receipt::validate_worker_receipt(
            &receipt,
            result.as_object().unwrap(),
        )
        .unwrap();
        let mut copied = result.clone();
        copied["assetWrites"][1]["workerExecutionStages"] = stages.clone();
        assert_eq!(
            sceneworks_core::execution_receipt::validate_worker_receipt(
                &receipt,
                copied.as_object().unwrap(),
            )
            .unwrap_err()
            .reason,
            "output_stages_changed"
        );
    }
}

#[cfg(test)]
#[test]
fn completed_image_receipt_keeps_reports_with_their_outputs() {
    let project = tempfile::tempdir().unwrap();
    std::fs::write(project.path().join("first.png"), b"first").unwrap();
    std::fs::write(project.path().join("second.png"), b"second").unwrap();
    let reports = [
        serde_json::json!({"state":"unavailable","reason":{"code":"one"}}),
        serde_json::json!({"state":"unavailable","reason":{"code":"two"}}),
    ];
    let facts = vec![
        serde_json::json!({"assetId":"second", "index":1, "mediaPath":"second.png", "workerExecutionReport":reports[1]}),
        serde_json::json!({"assetId":"first", "index":0, "mediaPath":"first.png", "workerExecutionReport":reports[0]}),
    ];
    let receipt = fixture_image_execution_receipt(project.path(), &facts, 2).unwrap();
    assert_eq!(receipt.outputs[0].artifact_ids, ["first"]);
    assert_eq!(receipt.outputs[1].artifact_ids, ["second"]);
    assert_eq!(receipt.outputs[0].execution, Some(reports[0].clone()));
    assert_eq!(receipt.outputs[1].execution, Some(reports[1].clone()));

    let batch_report = serde_json::json!({"state":"resolved","identity":{"output_units":2}});
    let batch_facts = vec![
        serde_json::json!({"assetId":"second", "index":1, "mediaPath":"second.png", "workerExecutionReport":batch_report}),
        serde_json::json!({"assetId":"first", "index":0, "mediaPath":"first.png", "workerExecutionReport":batch_report}),
    ];
    let batch = fixture_image_execution_receipt(project.path(), &batch_facts, 2).unwrap();
    assert_eq!(batch.execution, batch_report);
    assert!(batch
        .outputs
        .iter()
        .all(|output| output.execution.is_none()));
}

/// A native batch split to fit in memory: each provider call's report stays with the outputs that
/// call rendered, and the API accepts the completed job.
#[cfg(test)]
#[test]
fn a_memory_split_batch_completes_with_each_calls_report() {
    let project = tempfile::tempdir().unwrap();
    let report = |units: usize, seed: usize| {
        let fact = |value: Value| serde_json::json!({"state":"resolved","value":value});
        let draws = (0..units)
            .map(|index| {
                serde_json::json!({"output_index":index,"purpose":"initial_noise",
                    "seed":seed + index,"noise_sha256":null})
            })
            .collect::<Vec<_>>();
        serde_json::json!({"state":"resolved","identity":{
            "version":1,"provider_id":"moss_image_sft","backend":"candle","runtime_id":"fixture",
            "output_units":units,
            "sampling":fact(serde_json::json!({"sampler":"euler"})),
            "schedule":fact(serde_json::json!({"steps":4})),
            "estimator":{"state":"not_applicable","reason":"none"},
            "randomness":{"kind":"draws","scheme":"cpu_std_rng","draws":draws},
            "deterministic_replay":{"kind":"deterministic","scope":"same-device"},
            "geometry":fact(serde_json::json!({"width":64,"height":64})),
            "quality_policy":fact(serde_json::json!({"rung":"resident"})),
            "output_policy":fact(serde_json::json!({"mime":"image/png"})),
            "provider_choices":{}
        }})
    };
    let reports = [report(2, 41), report(2, 43), report(1, 45)];
    let facts = (0..5)
        .map(|index| {
            let name = format!("{index}.png");
            std::fs::write(project.path().join(&name), name.as_bytes()).unwrap();
            serde_json::json!({"assetId":format!("image-{index}"),"index":index,"mediaPath":name,
                "workerExecutionReport":reports[index / 2]})
        })
        .collect::<Vec<_>>();
    let receipt = fixture_image_execution_receipt(project.path(), &facts, 5).unwrap();
    for (index, output) in receipt.outputs.iter().enumerate() {
        assert_eq!(output.execution.as_ref(), Some(&reports[index / 2]));
    }
    let result = serde_json::json!({"expectedCount":5,"assetWrites":facts});
    sceneworks_core::execution_receipt::validate_worker_receipt(
        &receipt,
        result.as_object().unwrap(),
    )
    .unwrap();
}

/// Procedural stub generation (sc-3020): a deterministic per-seed gradient per image.
async fn generate_stub_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    backend: &str,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let request = &plan.request;
    for index in 0..request.count as usize {
        check_cancel(api, &job.id, "Image generation canceled by user.").await?;
        let seed = resolve_seed(request, index);
        let pixels = stub_rgb8(request.width, request.height, seed);
        // Encode + write the asset PNG off the async runtime thread (sc-8909 / F-107).
        let plan_for_task = plan.clone();
        let raw_settings = stub_raw_settings(request);
        let (width, height) = (request.width, request.height);
        let project_path_for_task = project_path.to_owned();
        let stager_for_task = crate::progress::current_attempt_stager();
        let fact = crate::load_progress::spawn_blocking(move || {
            write_image_asset_staged(
                &plan_for_task,
                index,
                seed,
                width,
                height,
                pixels,
                STUB_ADAPTER,
                raw_settings,
                &project_path_for_task,
                stager_for_task.as_ref(),
            )
        })
        .await
        .map_err(|error| crate::task_join_error("stub image asset write task", error))??;
        asset_writes.push(Value::Object(fact));
        let progress = 0.1 + 0.85 * ((index + 1) as f64 / request.count as f64);
        update_job(
            api,
            &job.id,
            image_progress(
                JobStatus::Running,
                ProgressStage::Generating,
                progress,
                &format!("Generated image {}/{}.", index + 1, request.count),
                // SW-7059 (§4.4): never stream staged `assetWrites` during `Running`;
                // outputs become public only at authoritative terminal `Completed` commit.
                Some(slim_step_result(plan)),
                backend,
            ),
        )
        .await?;
        heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    }
    Ok(())
}

/// Per-job invariants shared across every image in the generation set.
///
/// `Clone` so the per-image asset writers can move an owned copy into a `spawn_blocking` PNG-encode
/// task (sc-8909 / F-107) — the plan is a few strings + one small generation-set `Value`, negligible
/// next to the encode it hands off the async runtime thread.
#[derive(Clone)]
pub(crate) struct ImagePlan {
    pub(crate) request: ImageRequest,
    pub(crate) genset_id: String,
    pub(crate) created_at: String,
    pub(crate) family: String,
    pub(crate) slug: String,
    pub(crate) generation_set: Value,
    /// Backend adapter label selected by the resolved dispatch route. Keeping it in the plan makes
    /// generation-set telemetry use the same one-time route decision as per-asset generation.
    pub(crate) adapter: &'static str,
    /// Number of images this job produces. Usually `request.count`, but a FLUX.2 angle
    /// set is 11 and a pose set is the pose count (sc-3030) — the generation set's
    /// `count`/`expectedCount` reflect this so the gallery streams against the real
    /// total, not the requested `count`.
    pub(crate) image_count: u32,
    /// The job's raw `payload_json`, or `None` when nothing should be embedded (epic 15945,
    /// sc-15948). One field for both halves of the decision, resolved ONCE per job by
    /// [`workflow_source`], so the two write seams that read it cannot disagree about whether the
    /// user opted out — and a `None` here means both take the byte-identical `save_with_format`
    /// path.
    ///
    /// The RAW payload rather than a re-serialization of [`ImageRequest`]: the envelope's
    /// allow-list is defined against the payload's own keys (`sceneworks_core::workflow_share`),
    /// and the epic's decision is to source from `jobs.payload_json` because the recipe is lossy.
    /// `Arc` because every per-image asset writer clones the plan into a `spawn_blocking` encode
    /// task and a payload carries the resolved model manifest.
    pub(crate) workflow_source: Option<Arc<JsonObject>>,
    /// Worker-proven SHA-256 of the exact imported checkpoint selected by the resolved route.
    /// Never populated from the request payload.
    pub(crate) model_hash: Option<String>,
    /// The source selected by native route preparation; absent for routes with distinct source
    /// contracts and direct render tests. Never derived from a caller-supplied cached path.
    #[cfg(native_lane)]
    prepared_base_weights: Option<PathBuf>,
    /// Worker-resolved LoRAs in inference order. Names come from exact filenames, weights use the
    /// same parser as the engine adapter specs, and hashes come from those exact files.
    pub(crate) loras: Vec<WorkflowLora>,
}

/// Resolve the exact single-file checkpoint for an imported Krea/SDXL route. The adapter label is
/// the worker's route decision, so a client cannot opt an arbitrary manifest path into attribution.
fn imported_checkpoint_file_for_share(
    adapter: &str,
    request: &ImageRequest,
    settings: &Settings,
) -> Option<PathBuf> {
    if !matches!(
        adapter,
        "mlx_krea_imported" | "candle_krea_imported" | "mlx_sdxl_imported" | "candle_sdxl_imported"
    ) {
        return None;
    }
    let raw_path = request
        .advanced_text("modelPath")
        .or_else(|| {
            request
                .model_manifest_entry
                .get("modelPath")
                .and_then(Value::as_str)
        })
        .or_else(|| {
            request
                .model_manifest_entry
                .get("paths")
                .and_then(|paths| paths.get("model"))
                .and_then(Value::as_str)
        })?;
    let path = crate::paths::normalize_app_managed_model_path(
        settings,
        raw_path,
        "Imported checkpoint attribution",
    )
    .ok()?;
    if path.is_file() {
        return path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("safetensors"))
            .then_some(path);
    }
    let mut found = None;
    for entry in std::fs::read_dir(path).ok()?.filter_map(Result::ok) {
        let candidate = entry.path();
        if candidate.is_file()
            && candidate
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("safetensors"))
        {
            if found.is_some() {
                return None;
            }
            found = Some(candidate);
        }
    }
    found
}

fn cached_model_hash_for_file(file: &Path, marker: &JsonObject) -> Option<String> {
    let identity = model_file_identity(file)?;
    (marker.get("modelFileName").and_then(Value::as_str) == Some(identity.name.as_str())
        && marker.get("modelFileBytes").and_then(Value::as_u64) == Some(identity.bytes)
        && marker.get("modelFileModifiedNanos").and_then(Value::as_str)
            == Some(identity.modified_nanos.as_str()))
    .then(|| {
        marker
            .get("modelFileSha256")
            .and_then(Value::as_str)
            .and_then(normalize_sha256)
    })
    .flatten()
}

/// First non-empty of installedPath/sourcePath/path/source.path on a LoRA spec.
#[cfg(any(native_lane, test))]
pub(crate) fn lora_path(lora: &Value) -> Option<PathBuf> {
    sceneworks_core::lora_family::adapter_record_path(lora)
}

/// The exact adapter filename a manifest declares when its LoRA path is a directory.
#[cfg(any(native_lane, test))]
pub(crate) fn declared_adapter_file(lora: &Value) -> Option<&str> {
    sceneworks_core::lora_family::declared_adapter_file(lora)
}

/// Opt-in test access to the exact prepared resolver used by MOSS. Keep both
/// specs and source pins alive; this does not relax official model validation.
#[cfg(all(feature = "test-support", native_lane))]
pub(crate) fn prepared_adapter_selection_for_test(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<(Vec<gen_core::AdapterSpec>, Vec<gen_core::PinnedWeightsFile>)> {
    let prepared = resolve_prepared_adapters(request, settings)?;
    Ok((prepared.specs, prepared.pins))
}

#[cfg(any(test, native_lane))]
fn existing_lora_install_marker(lora: &Value, settings: &Settings, file: &Path) -> Option<PathBuf> {
    // Explicit HF catalog downloads execute from the shared hub cache, while their durable receipt
    // lives under data/loras/<catalog-id>. Prefer that trusted app-owned receipt when it names the
    // same repo; it is also the marker the API reads when resolving imported hashes.
    let source = lora.get("source").and_then(Value::as_object);
    let provider = source
        .and_then(|source| source.get("provider"))
        .or_else(|| lora.get("provider"))
        .and_then(Value::as_str);
    let repo = source
        .and_then(|source| source.get("repo"))
        .or_else(|| lora.get("repo"))
        .and_then(crate::payload::trimmed_value_str);
    if provider == Some("huggingface") {
        if let (Some(id), Some(repo)) = (crate::payload::trimmed_string(lora.get("id")), repo) {
            let candidate = settings
                .data_dir
                .join("loras")
                .join(crate::paths::safe_download_dir(id))
                .join(INSTALL_MARKER);
            let matches_repo = std::fs::read(&candidate)
                .ok()
                .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
                .and_then(|marker| {
                    marker
                        .get("repo")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .as_deref()
                == Some(repo);
            if matches_repo {
                return Some(candidate);
            }
        }
    }
    file.ancestors()
        .take(8)
        .map(|directory| directory.join(INSTALL_MARKER))
        .find(|candidate| candidate.is_file())
}

#[cfg(any(native_lane, test))]
fn cached_lora_hash_for_file(file: &Path, marker: &JsonObject) -> Option<String> {
    let identity = model_file_identity(file)?;
    (marker.get("loraFileName").and_then(Value::as_str) == Some(identity.name.as_str())
        && marker.get("loraFileBytes").and_then(Value::as_u64) == Some(identity.bytes)
        && marker.get("loraFileModifiedNanos").and_then(Value::as_str)
            == Some(identity.modified_nanos.as_str()))
    .then(|| {
        marker
            .get("loraFileSha256")
            .and_then(Value::as_str)
            .and_then(normalize_sha256)
    })
    .flatten()
}

#[cfg(any(native_lane, test))]
fn civitai_lora_key(file: &Path, used: &mut std::collections::HashSet<String>) -> String {
    let stem = file
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("lora");
    let mut base = String::with_capacity(stem.len().min(120));
    let mut last_was_separator = false;
    for character in stem.chars().take(120) {
        if character.is_ascii_alphanumeric() || matches!(character, '_' | '.' | '-') {
            base.push(character);
            last_was_separator = false;
        } else if !last_was_separator {
            base.push('_');
            last_was_separator = true;
        }
    }
    let base = base.trim_matches('_');
    let base = if base.is_empty() { "lora" } else { base };
    let mut candidate = base.to_owned();
    let mut suffix = 2_u32;
    while !used.insert(candidate.clone()) {
        candidate = format!("{base}_{suffix}");
        suffix += 1;
    }
    candidate
}

/// Hash the exact resolved adapter bytes, using an existing install marker as a cheap cache when
/// available. A missing/malformed marker or a hashing failure loses attribution only; it never
/// turns a successful generation into an error.
///
/// The digest is never written back into the marker. The marker is part of the adapter's frozen
/// byte closure when the route serves the original directory in place, so a write-back would change
/// admitted bytes under every job queued behind this one; the seal memo (`attribution_sha256`)
/// already keeps repeat jobs from re-reading the file.
#[cfg(any(native_lane, test))]
async fn trusted_lora_hash(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    lora: &Value,
    file: &Path,
) -> Option<String> {
    let marker_path = existing_lora_install_marker(lora, settings, file);
    let marker = match marker_path.as_ref() {
        Some(path) => tokio::fs::read(path)
            .await
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok()),
        None => None,
    };
    if let Some(hash) = marker
        .as_ref()
        .and_then(Value::as_object)
        .and_then(|object| cached_lora_hash_for_file(file, object))
    {
        return Some(hash);
    }

    let identity_before = model_file_identity(file)?;
    let hash = match attribution_sha256(api, settings, &job.id, file).await {
        Ok(hash) => hash,
        Err(error) => {
            tracing::warn!(path = %file.display(), %error, "LoRA attribution hash failed");
            return None;
        }
    };
    if model_file_identity(file)? != identity_before {
        tracing::warn!(path = %file.display(), "LoRA changed while attribution hash was being computed");
        return None;
    }
    Some(hash)
}

#[cfg(any(native_lane, test))]
#[cfg_attr(test, allow(dead_code))]
async fn trusted_loras_for_share(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &ImageRequest,
) -> Vec<WorkflowLora> {
    let mut used_names = std::collections::HashSet::new();
    let mut loras = Vec::with_capacity(request.loras.len());
    for raw in &request.loras {
        let file = match resolve_adapter_file(raw, settings, &request.model) {
            Ok(file) => file,
            Err(error) => {
                tracing::warn!(%error, "LoRA attribution could not resolve the inference file");
                continue;
            }
        };
        let name = civitai_lora_key(&file, &mut used_names);
        let weight = lora_weight(raw);
        let hash = trusted_lora_hash(api, settings, job, raw, &file).await;
        if let Some(lora) = trusted_lora_for_share(raw, name, weight, hash) {
            loras.push(lora);
        }
    }
    loras
}

/// Full-content SHA-256 of an attribution source, acquired through [`gen_core::ArtifactSeal`] so it
/// shares the weight loader's proven-digest memo (in process, and persisted across restarts in
/// `cache/seal-digests`, see `worker_loop.rs`) instead of re-reading the whole file.
///
/// The install marker is only a best-effort cache: a sealed or read-only bundle cannot store the
/// digest back, and a raw hash here then re-read a multi-GB checkpoint on EVERY job (measured
/// ~18 s per Krea job on a 23.9 GB checkpoint). The seal memo is keyed on the file's whole seal
/// identity (path chain, entry and target fingerprints), so it never reuses a digest for a file
/// the seal could see change. Runs on the blocking pool with the worker heartbeat kept alive,
/// because a cold miss still reads every byte.
async fn attribution_sha256(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    file: &Path,
) -> WorkerResult<String> {
    let file = file.to_path_buf();
    let handle = crate::load_progress::spawn_blocking(move || -> WorkerResult<String> {
        gen_core::ArtifactSeal::pin(&file)
            .and_then(|seal| seal.require_content_sha256_hex())
            .map_err(|error| WorkerError::Io(std::io::Error::other(error.to_string())))
    });
    heartbeat_while_blocking(api, settings, job_id, "sha256 verify", handle).await
}

/// Read the digest retained by model import, or take the seal-memoized digest of the checkpoint.
/// Hashing failure is attribution failure, not generation failure: the image remains usable and
/// merely lacks a card.
///
/// The digest is never written back into the install marker: the marker is a frozen file of the
/// checkpoint's route closure when the original is served in place, and rewriting it would change
/// admitted bytes under every queued job. The seal memo keeps repeat jobs from re-reading.
async fn trusted_imported_model_hash(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    adapter: &str,
    request: &ImageRequest,
) -> Option<String> {
    let file = imported_checkpoint_file_for_share(adapter, request, settings)?;
    let marker_path = file.parent()?.join(INSTALL_MARKER);
    let bytes = tokio::fs::read(&marker_path).await.ok()?;
    let marker = serde_json::from_slice::<Value>(&bytes).ok()?;
    if let Some(hash) = cached_model_hash_for_file(&file, marker.as_object()?) {
        return Some(hash);
    }

    let identity_before = model_file_identity(&file)?;
    let hash = match attribution_sha256(api, settings, &job.id, &file).await {
        Ok(hash) => hash,
        Err(error) => {
            tracing::warn!(path = %file.display(), %error, "checkpoint attribution hash failed");
            return None;
        }
    };
    if model_file_identity(&file)? != identity_before {
        tracing::warn!(path = %file.display(), "checkpoint changed while attribution hash was being computed");
        return None;
    }
    Some(hash)
}

/// The workflow-envelope source for one job, or `None` for "write the file exactly as today"
/// (sc-15948).
///
/// Two independent reasons to embed nothing, deliberately collapsed into one `Option` at the top
/// of the job rather than re-decided at each write:
///
/// * the user turned `embedWorkflowInImages` off (read live off the config dir — see
///   `sceneworks_core::app_paths::embed_workflow_in_images`);
/// * there is no payload to describe. A stub or dry-run write with an empty payload has nothing to
///   say about how the image was made, and an envelope of bare fallbacks is worse than no chunk —
///   so absence is an absence, never an error.
///
/// Each branch logs its reason at `debug`. Collapsing the two into one `Option` is right for the
/// callers — both mean "write the file exactly as today" — but it leaves "there is no chunk in this
/// PNG" with two indistinguishable causes, and a user asking why an image has no recipe needs to
/// know whether they turned it off or the payload was empty. One line each is the whole diagnostic.
pub(crate) fn workflow_source(
    settings: &Settings,
    job_payload: &JsonObject,
) -> Option<Arc<JsonObject>> {
    if job_payload.is_empty() {
        tracing::debug!(
            reason = "empty_job_payload",
            "not embedding a workflow: the job carries no payload to describe"
        );
        return None;
    }
    if !sceneworks_core::app_paths::embed_workflow_in_images(&settings.config_dir) {
        tracing::debug!(
            reason = "preference_off",
            config_dir = %settings.config_dir.display(),
            "not embedding a workflow: `embedWorkflowInImages` did not resolve to true"
        );
        return None;
    }
    tracing::debug!(
        keys = job_payload.len(),
        "embedding the sanitized workflow in every image this job writes"
    );
    Some(Arc::new(job_payload.clone()))
}

fn attach_render_reports_to_share(
    share: &mut sceneworks_core::workflow_share::WorkflowShare,
    raw_settings: Option<&JsonObject>,
) {
    // Receipts are output-specific. A replay or a prior image cannot seed a fresh receipt.
    share
        .advanced
        .remove(sceneworks_core::options::nag::NAG_REPORT_KEY);
    share
        .advanced
        .remove(sceneworks_core::options::nag::NAG_REPORT_SNAKE_KEY);
    share
        .advanced
        .remove(sceneworks_core::options::step_cache::STEP_CACHE_REPORT_KEY);
    share
        .advanced
        .remove(sceneworks_core::options::step_cache::STEP_CACHE_REPORT_SNAKE_KEY);
    if let Some(report) = raw_settings
        .and_then(|raw| raw.get(sceneworks_core::options::nag::NAG_REPORT_KEY))
        .and_then(sceneworks_core::options::nag::sanitize_share_nag_report)
    {
        share
            .advanced
            .insert(sceneworks_core::options::nag::NAG_REPORT_KEY.into(), report);
    }
    if let Some(report) = raw_settings
        .and_then(|raw| raw.get(sceneworks_core::options::pag::PAG_REPORT_KEY))
        .and_then(sceneworks_core::options::pag::sanitize_share_pag_report)
    {
        share.advanced.insert(
            sceneworks_core::options::pag::PAG_REPORT_KEY.to_owned(),
            report,
        );
    }
    if let Some(report) = raw_settings
        .and_then(|raw| raw.get(sceneworks_core::options::step_cache::STEP_CACHE_REPORT_KEY))
        .and_then(sceneworks_core::options::step_cache::sanitize_share_step_cache_report)
    {
        share.advanced.insert(
            sceneworks_core::options::step_cache::STEP_CACHE_REPORT_KEY.to_owned(),
            report,
        );
    }
    if let Some(low_res) = raw_settings
        .and_then(|raw| {
            raw.get(sceneworks_core::options::image_sampling_controls::LOW_RES_START_KEY)
        })
        .and_then(sceneworks_core::workflow_share::sanitize_share_low_res_start)
    {
        share.advanced.insert(
            sceneworks_core::options::image_sampling_controls::LOW_RES_START_KEY.to_owned(),
            low_res,
        );
        share.schema_version = sceneworks_core::workflow_share::WORKFLOW_SHARE_SCHEMA_VERSION;
    }
}

/// The workflow envelope for an inline-upscaled variant (sc-15948): the generation's own payload
/// with the APPLIED pass overlaid.
///
/// The inline upscale is a sub-step of the generate job, not a job of its own, so there is no second
/// payload to build from — but the base generation's envelope alone would describe an image that was
/// never written. The overlay is what makes the difference honest, and it is the *applied* record
/// rather than the requested one: `write_upscaled_asset`'s caller normalizes the engine id (a
/// retired engine is refused; anything else unknown becomes `real-esrgan`) and validates the factor as 2 or 4,
/// and it is that pass the file came out of. It is the same `Value` the fact's
/// `rawAdapterSettings.upscale` records, so a shared image and its sidecar cannot disagree.
///
/// Geometry deliberately stays the GENERATION geometry rather than the upscaled file's. The envelope
/// is a recipe: "render 1024² then upscale 2x" replays to this image, where "render 2048² then
/// upscale 2x" would replay to something twice the size.
///
/// Compiled under `test` on every platform (unlike `write_upscaled_asset`, which needs an upscaler
/// backend) so the lineage contract is tested on every build, not only where candle or MLX compiles.
#[cfg(any(native_lane, test))]
pub(crate) fn upscaled_workflow_share(
    request: &ImageRequest,
    base_fact: &JsonObject,
    job_payload: &JsonObject,
    upscale_record: &Value,
) -> Option<sceneworks_core::workflow_share::WorkflowShare> {
    let base_u32 = |key: &str| {
        base_fact
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
    };
    let mut overlay = job_payload.clone();
    overlay.insert("upscale".to_owned(), upscale_record.clone());
    // `upscale` is the ONLY key overlaid. Everything else — the payload's own `width`/`height`
    // included — is left exactly as the base image's own envelope reads it, so two envelopes
    // describing one generation cannot disagree about the render that produced it. The base fact
    // supplies the geometry fallback for a payload that omitted it, which is the actual written
    // size of the image this variant was upscaled FROM.
    let mut share = embeddable_workflow_share(
        &WorkflowAssetFacts {
            mode: request.mode.clone(),
            model: request.model.clone(),
            prompt: request.prompt.clone(),
            negative_prompt: request.negative_prompt.clone(),
            seed: base_fact.get("seed").and_then(Value::as_i64).unwrap_or(0),
            width: base_u32("width"),
            height: base_u32("height"),
        },
        &overlay,
    )?;
    attach_render_reports_to_share(
        &mut share,
        base_fact
            .get("rawAdapterSettings")
            .and_then(Value::as_object),
    );
    Some(share)
}

/// The workflow envelope for the standalone detail pass (sc-15948).
///
/// Unlike the inline upscale, `image_detail` IS its own job with its own payload, so nothing here is
/// inherited from the generation that produced the source image — there is no base-generation
/// envelope in play at all. What the payload cannot supply, the resolved pass does: the mode, the
/// SDXL backbone that actually ran, the detail prompt/negative (which live under `advanced` and are
/// what the model saw, not the payload's absent top-level prompt), the seed and the output geometry.
/// `advanced.strength` and `advanced.cnScale` — the two knobs the Detail UI exposes — travel through
/// the sc-15946 allow-list, and the source image rides as an input SHAPE rather than as the local
/// asset id `sourceAssetId` names.
///
/// Compiled under `test` everywhere for the same reason as [`upscaled_workflow_share`]:
/// `image_jobs/detail.rs` compiles on macOS only, and the lineage contract should not go untested on
/// every other platform.
#[cfg(any(native_lane, test))]
pub(crate) fn detail_workflow_share(
    job_payload: &JsonObject,
    model: &str,
    prompt: &str,
    negative_prompt: &str,
    seed: i64,
    width: u32,
    height: u32,
) -> Option<sceneworks_core::workflow_share::WorkflowShare> {
    embeddable_workflow_share(
        &WorkflowAssetFacts {
            mode: "image_detail".to_owned(),
            model: model.to_owned(),
            prompt: prompt.to_owned(),
            negative_prompt: negative_prompt.to_owned(),
            seed,
            width: Some(width),
            height: Some(height),
        },
        job_payload,
    )
}

/// The workflow envelope for the STANDALONE `image_upscale` job (sc-15948).
///
/// The fourth write seam, and the one carrying the asset class users share most: `single_child_asset.rs`
/// wrote this PNG with a bare `save_with_format` and no chunk at all, so an upscaled image — the
/// version people actually post — was the one image in the app with no recipe inside it. The story's
/// rule for a derived pass is "where the pass is a distinct job, use that job's payload", and this is
/// exactly that: its own `JobType::ImageUpscale` row with its own payload.
///
/// So, like [`detail_workflow_share`] and unlike [`upscaled_workflow_share`], nothing is inherited
/// from whatever generated the source image. There is no prompt and no model in an upscale — the
/// "model" IS the engine that ran — and `sourceAssetId` rides as an input SHAPE rather than as a
/// local id.
///
/// The pass is the APPLIED one: `engine_id` has already been canonicalized and validated by the
/// caller (`real-esrgan` / `seedvr2`; a retired engine is rejected outright) and `factor` has
/// already been through `resolve_image_upscale_factor`, so what lands here cannot name an engine that
/// does not exist or a factor nobody offers. `softness` is SeedVR2's knob and is `None` for
/// Real-ESRGAN, which ignores it — recording `softness: 0.0` on an engine that has no such control
/// would be inventing a fact.
///
/// Geometry is the SOURCE image's, matching [`upscaled_workflow_share`]: the envelope is a recipe, so
/// "this 1024² image, upscaled 2x" is what reproduces the file, where the written 2048² would read as
/// an instruction to upscale something already upscaled.
///
/// Compiled under `test` on every platform (unlike `upscale_jobs.rs`, which needs an upscaler
/// backend) so the contract is tested on every build rather than only where candle or MLX compiles.
#[cfg(any(native_lane, test))]
pub(crate) fn standalone_upscale_workflow_share(
    job_payload: &JsonObject,
    engine_id: &str,
    factor: u8,
    softness: Option<f32>,
    seed: i64,
    source_width: u32,
    source_height: u32,
) -> Option<sceneworks_core::workflow_share::WorkflowShare> {
    let mut upscale = json!({ "enabled": true, "engine": engine_id, "factor": factor });
    if let Some(softness) = softness {
        upscale["softness"] = json!(softness);
    }
    // `upscale` is the only key overlaid: the job payload's own `factor` / `engine` are the
    // REQUESTED values and are not envelope fields, so the record built here is the only thing that
    // describes the pass.
    let mut overlay = job_payload.clone();
    overlay.insert("upscale".to_owned(), upscale);
    embeddable_workflow_share(
        &WorkflowAssetFacts {
            mode: "image_upscale".to_owned(),
            // The engine IS the model for this pass. The payload carries no `model` key (see
            // `buildUpscaleJobBody`), so this is what travels.
            model: engine_id.to_owned(),
            prompt: String::new(),
            negative_prompt: String::new(),
            seed,
            width: Some(source_width),
            height: Some(source_height),
        },
        &overlay,
    )
}

/// The workflow envelope for a standalone Iris restoration (`image_upscale` with `engine: "iris"`,
/// sc-25683). The same rule as [`standalone_upscale_workflow_share`] — the pass is a distinct job, so
/// nothing is inherited from whatever generated the source — with the Iris controls in place of the
/// factor: the APPLIED scale, input sizing and colour fix the engine ran (`plan`), never the requested
/// ones. Geometry is the SOURCE image's, so the recipe reads "this image, restored at N×".
#[cfg(native_lane)]
pub(crate) fn standalone_restore_workflow_share(
    job_payload: &JsonObject,
    plan: &gen_core_iris::restoration::RestorationPlan,
    trained_model: Option<&str>,
) -> Option<sceneworks_core::workflow_share::WorkflowShare> {
    let mut overlay = job_payload.clone();
    overlay.insert(
        "upscale".to_owned(),
        iris_upscale_overlay(plan, trained_model),
    );
    embeddable_workflow_share(
        &WorkflowAssetFacts {
            mode: "image_upscale".to_owned(),
            model: trained_model
                .unwrap_or(crate::iris_restore::IRIS_RESTORE_MODEL_ID)
                .to_owned(),
            prompt: String::new(),
            negative_prompt: String::new(),
            seed: 0,
            width: Some(plan.source.width),
            height: Some(plan.source.height),
        },
        &overlay,
    )
}

/// The envelope's `upscale` record for an applied Iris restoration: exactly the reopenable controls
/// (incl. `irisModel` when a trained restoration model ran).
#[cfg(native_lane)]
pub(crate) fn iris_upscale_overlay(
    plan: &gen_core_iris::restoration::RestorationPlan,
    trained_model: Option<&str>,
) -> Value {
    let mut overlay = json!({
        "enabled": true,
        "engine": sceneworks_core::image_restoration::IRIS_RESTORE_ENGINE,
        "scale": plan.scale,
        "inputSizing": match plan.input_sizing {
            gen_core::InputSizing::Budgeted => "budgeted",
            gen_core::InputSizing::Original => "original",
        },
        "colorFix": plan.color_fix,
    });
    if let Some(model) = trained_model {
        overlay[sceneworks_core::image_restoration::IRIS_MODEL_KEY] = json!(model);
    }
    overlay
}

/// The workflow envelope for a standalone Kandinsky ImageSR 2.0 upscale (`image_upscale` with
/// `engine: "kandinsky-imagesr"`, `SW-7281`). Geometry is the SOURCE image's so the recipe replays
/// cleanly.
#[cfg(any(native_lane, test))]
pub(crate) fn standalone_kandinsky_workflow_share(
    job_payload: &JsonObject,
    plan: &gen_core_kandinsky_imagesr::ImageSrPlan,
    params: &sceneworks_core::kandinsky_imagesr::KandinskyImageSrParams,
) -> Option<sceneworks_core::workflow_share::WorkflowShare> {
    let mut overlay = job_payload.clone();
    overlay.insert(
        "upscale".to_owned(),
        crate::kandinsky_imagesr::kandinsky_upscale_overlay(plan, params),
    );
    embeddable_workflow_share(
        &WorkflowAssetFacts {
            mode: "image_upscale".to_owned(),
            model: crate::kandinsky_imagesr::KANDINSKY_IMAGESR_MODEL_ID.to_owned(),
            prompt: String::new(),
            negative_prompt: String::new(),
            seed: 0,
            width: Some(plan.source.width),
            height: Some(plan.source.height),
        },
        &overlay,
    )
}

impl ImagePlan {
    /// Reuse the base directory already selected by the route. Direct render invocations still
    /// resolve their own source, and a caller that changes installed weights must resolve afresh.
    #[cfg(native_lane)]
    fn base_weights_dir(
        &self,
        request: &ImageRequest,
        settings: &Settings,
    ) -> WorkerResult<Option<PathBuf>> {
        self.base_weights_dir_with(request, settings, artifact_resolution::resolve_weights_dir)
    }

    #[cfg(native_lane)]
    fn base_weights_dir_with(
        &self,
        request: &ImageRequest,
        settings: &Settings,
        resolve: impl FnOnce(&ImageRequest, &Settings) -> WorkerResult<Option<PathBuf>>,
    ) -> WorkerResult<Option<PathBuf>> {
        match &self.prepared_base_weights {
            Some(dir) => Ok(Some(dir.clone())),
            None => resolve(request, settings),
        }
    }

    /// Test-only convenience: a plan whose image count is the request count, embedding nothing.
    /// Production always goes through [`ImagePlan::with_count`] (the FLUX.2 angle/pose sets need an
    /// effective count that differs from `request.count`).
    #[cfg(test)]
    fn new(request: &ImageRequest) -> Self {
        Self::with_count_and_adapter(request, request.count, adapter_id(request), None)
    }

    /// Build a plan whose generation set reports `image_count` images (see the field).
    pub(crate) fn with_count(
        request: &ImageRequest,
        image_count: u32,
        workflow_source: Option<Arc<JsonObject>>,
    ) -> Self {
        Self::with_count_and_adapter(request, image_count, adapter_id(request), workflow_source)
    }

    /// Build a plan with the count and adapter label selected by the already-resolved route.
    fn with_count_and_adapter(
        request: &ImageRequest,
        image_count: u32,
        adapter: &'static str,
        workflow_source: Option<Arc<JsonObject>>,
    ) -> Self {
        let genset_id = format!("genset_{}", Uuid::new_v4().simple());
        let created_at = now_rfc3339();
        let family = resolve_family(request);
        let slug = slugify(&request.prompt, "image", Some(42));
        let generation_set = json!({
            "id": genset_id,
            "mode": request.mode,
            "model": request.model,
            "prompt": request.prompt,
            "negativePrompt": request.negative_prompt,
            "count": image_count,
            "createdAt": created_at,
        });
        Self {
            request: request.clone(),
            genset_id,
            created_at,
            family,
            slug,
            generation_set,
            adapter,
            image_count,
            workflow_source,
            model_hash: None,
            #[cfg(native_lane)]
            prepared_base_weights: None,
            loras: Vec::new(),
        }
    }
}

/// Add the worker-resolved denoise count to the sanitized share envelope when the request did not
/// already carry one.
///
/// Several generation lanes choose a real default after request parsing and record it as
/// `raw_settings.numInferenceSteps`. The original workflow source is the user request, so without
/// this narrow overlay a generated PNG can omit the step count even though the worker knows exactly
/// what ran. Civitai then rejects the entire A1111 `parameters` block.
///
/// Only the single trusted field is copied, and only when `numInferenceSteps` was absent from the raw
/// request. That provenance check prevents an API caller from forging an internal telemetry value.
/// Multi-phase schedules remain untouched: one numeric A1111 `Steps` value cannot represent them.
fn resolved_steps_for_share(
    workflow_source: &JsonObject,
    raw_settings: &JsonObject,
    has_multi_phase: bool,
) -> Option<u32> {
    let source_supplied_runtime_steps = workflow_source
        .get("advanced")
        .and_then(Value::as_object)
        .is_some_and(|advanced| advanced.contains_key("numInferenceSteps"));
    if has_multi_phase || source_supplied_runtime_steps {
        return None;
    }
    raw_settings
        .get("numInferenceSteps")
        .and_then(Value::as_u64)
        .filter(|steps| *steps >= 1)
        .and_then(|steps| u32::try_from(steps).ok())
}

/// Return a sampler name that the worker recorded after resolving the actual execution path.
///
/// `resolvedSampler` is deliberately separate from the request's `advanced.sampler`: some lanes
/// ignore that request setting and choose their sampler inside the runtime. Promotion is bound to
/// the worker-selected imported-Krea adapter, not to any field in the client payload; the Krea
/// execution seam overwrites this raw fact before writing the asset. Keep both the route and value
/// vocabularies narrow until another execution lane records a proven value of its own.
fn resolved_sampler_for_share<'a>(adapter: &str, raw_settings: &'a JsonObject) -> Option<&'a str> {
    if !matches!(adapter, "mlx_krea_imported" | "candle_krea_imported") {
        return None;
    }
    raw_settings
        .get("resolvedSampler")
        .and_then(Value::as_str)
        .filter(|sampler| matches!(*sampler, "euler"))
}

/// The engine's flat pixel buffer, typed by the channel count it actually carries (sc-24111).
///
/// `write_image_asset` used to call `image::RgbImage::from_raw(width, height, pixels)` directly,
/// and since it is the one funnel EVERY generated image asset is written through, that single
/// constructor decided that no image job in the app could ever emit an RGBA PNG. Widening
/// `workflow_png::write_workflow_chunk` to accept alpha was necessary and not sufficient: the
/// buffer never got that far with four channels.
///
/// The mapping is keyed on the buffer's channel count, derived from its own length, and on nothing
/// else. Not on the model id: the inference half of this story makes `qwen_image_2_1` emit a
/// 4-channel `Image` when transparency is requested, and the next model to do so must work here
/// without a second edit. A buffer whose length is not an exact 3- or 4-channel multiple of the
/// declared geometry is a typed refusal rather than a silent reinterpretation — the old code's
/// `from_raw` returning `None` was the same decision for 3 channels only, and a 4-channel buffer
/// used to fail it as "size mismatch" when it was in fact perfectly well formed.
pub(crate) enum GeneratedPixels {
    /// 8-bit RGB. Every lane before sc-24111, byte-identical.
    Rgb(image::RgbImage),
    /// 8-bit RGBA. Native transparency, written straight through to the PNG.
    Rgba(image::RgbaImage),
}

impl GeneratedPixels {
    /// Type an engine buffer by its channel count, or refuse it by name.
    pub(crate) fn from_engine_buffer(
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    ) -> WorkerResult<Self> {
        let geometry = (width as usize)
            .checked_mul(height as usize)
            .filter(|count| *count > 0)
            .ok_or_else(|| {
                WorkerError::InvalidPayload(format!(
                    "image buffer geometry is degenerate: {width}x{height}"
                ))
            })?;
        let channels = if pixels.len().is_multiple_of(geometry) {
            pixels.len() / geometry
        } else {
            0
        };
        match channels {
            3 => image::RgbImage::from_raw(width, height, pixels)
                .map(Self::Rgb)
                .ok_or_else(|| {
                    WorkerError::InvalidPayload("image buffer size mismatch".to_owned())
                }),
            4 => image::RgbaImage::from_raw(width, height, pixels)
                .map(Self::Rgba)
                .ok_or_else(|| {
                    WorkerError::InvalidPayload("image buffer size mismatch".to_owned())
                }),
            _ => Err(WorkerError::InvalidPayload(format!(
                "image buffer of {} bytes is neither 3- nor 4-channel at {width}x{height}",
                pixels.len()
            ))),
        }
    }

    pub(crate) fn as_workflow_image(&self) -> sceneworks_core::workflow_png::WorkflowImage<'_> {
        match self {
            Self::Rgb(image) => image.into(),
            Self::Rgba(image) => image.into(),
        }
    }
}

/// Split a decoded source into the 3-channel buffer the post-pass engines accept and the alpha
/// plane they cannot see (sc-24111).
///
/// Real-ESRGAN's ONNX export is `(1, 3, H, W)` and SeedVR2 returns a 3-channel `GenerationOutput`;
/// the SDXL tile refiner takes the same flat 3-channel `gen_core::Image`. None of them can be
/// handed an alpha channel, and widening them is not this repo's call. So the plane travels
/// AROUND the model: split here, resampled and re-attached by [`reattach_alpha`] after the pass.
///
/// `None` for a source that has no alpha, which keeps every pre-sc-24111 render on exactly the
/// path it was on — the `Rgb` arm of [`GeneratedPixels`], byte-identical output.
// Every caller (upscale, detail refine, the reference alpha reader) is a backend lane, so a
// no-backend build compiles this only for its tests.
#[cfg(any(test, native_lane))]
pub(crate) fn split_alpha(
    decoded: &image::DynamicImage,
) -> (image::RgbImage, Option<image::GrayImage>) {
    let rgb = decoded.to_rgb8();
    if !decoded.color().has_alpha() {
        return (rgb, None);
    }
    let rgba = decoded.to_rgba8();
    let (width, height) = (rgba.width(), rgba.height());
    let alpha = image::GrayImage::from_fn(width, height, |x, y| {
        image::Luma([rgba.get_pixel(x, y).0[3]])
    });
    (rgb, Some(alpha))
}

/// Re-attach a split alpha plane to a post-pass result, resampling it to the result's geometry.
///
/// Two regimes, and the distinction matters:
///
/// * **Same geometry** (the detail refiner, which refines in place) — the plane is attached
///   verbatim, so the source's alpha survives exactly, soft edges included. No resampler touches
///   it, so there is nothing to round.
/// * **Scaled geometry** (upscale) — bilinear (`Triangle`). Nearest would stair-step every soft
///   edge at 2x/4x, which is precisely the edge quality an upscale exists to improve; bilinear on
///   the plane matches what the model is doing to the colour beside it. A fully transparent or
///   fully opaque REGION stays fully transparent or opaque because bilinear is interpolating
///   between equal values there; only the ramp is resampled.
#[cfg(any(test, native_lane))]
pub(crate) fn reattach_alpha(
    rgb: image::RgbImage,
    alpha: Option<&image::GrayImage>,
) -> GeneratedPixels {
    let Some(alpha) = alpha else {
        return GeneratedPixels::Rgb(rgb);
    };
    let (width, height) = (rgb.width(), rgb.height());
    let scaled;
    let alpha = if alpha.dimensions() == (width, height) {
        alpha
    } else {
        scaled =
            image::imageops::resize(alpha, width, height, image::imageops::FilterType::Triangle);
        &scaled
    };
    GeneratedPixels::Rgba(image::RgbaImage::from_fn(width, height, |x, y| {
        let source = rgb.get_pixel(x, y).0;
        image::Rgba([source[0], source[1], source[2], alpha.get_pixel(x, y).0[0]])
    }))
}

/// `rawAdapterSettings` key of a native prompt batch's full prompt list (sc-25681), recorded on
/// every image of the batch so reopening any one restores the batch.
pub(crate) const PROMPT_BATCH_KEY: &str = "promptBatch";

fn moss_input_parents(request: &ImageRequest) -> WorkerResult<Vec<String>> {
    let carriers = json!({
        "referenceAssetIds": request.reference_asset_ids,
        "sourceAssetId": request.source_asset_id,
        "referenceAssetId": request.reference_asset_id,
    });
    let mut parents = sceneworks_core::moss_image::edit_reference_slots(
        carriers.as_object().expect("typed carrier object"),
    )
    .map_err(WorkerError::InvalidPayload)?;
    if let Some(options) = request
        .resolved_advanced
        .as_ref()
        .expect("image options must be resolved")
        .moss_image_advanced
        .as_ref()
    {
        for reference in sceneworks_core::moss_image_advanced::references(&options.value) {
            if !parents.contains(&reference.asset_id) {
                parents.push(reference.asset_id.clone());
            }
        }
    }
    Ok(parents)
}

/// Save image `index` (its engine `pixels`, 3- or 4-channel) under `assets/images/` and return the
/// flat fact the API turns into an indexed asset (every key here is consumed by
/// `build_image_sidecar_parts`). Direct callers without an attempt stager write straight to
/// `mediaPath`; generation-lane attempts call [`write_image_asset_staged`] so outputs stay
/// confined inside `<project>/.staging/attempts/<job_id>/<attempt_id>/` until terminal commit.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_image_asset(
    plan: &ImagePlan,
    index: usize,
    seed: impl Into<Option<i64>>,
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    adapter: &str,
    raw_settings: JsonObject,
    project_path: &Path,
) -> WorkerResult<JsonObject> {
    write_image_asset_staged(
        plan,
        index,
        seed,
        width,
        height,
        pixels,
        adapter,
        raw_settings,
        project_path,
        None,
    )
}

/// Like [`write_image_asset`], but when `stager` is `Some`, writes the PNG into the attempt's
/// private staging tree (`.staging/attempts/<job_id>/<attempt_id>/<media_rel>`) and stamps
/// `stagedMediaPath` on the returned fact while leaving public `assets/images/...` untouched until
/// authoritative terminal commit (`SW-7059` / APP-5 / §4.4).
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_image_asset_staged(
    plan: &ImagePlan,
    index: usize,
    seed: impl Into<Option<i64>>,
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    adapter: &str,
    mut raw_settings: JsonObject,
    project_path: &Path,
    stager: Option<&crate::generation_lane::staging::SharedAttemptStager>,
) -> WorkerResult<JsonObject> {
    let seed = seed.into();
    let request = &plan.request;
    // The lanes build `raw_settings` from the resolved provider options, which carry no Studio-only
    // key. Add the authored context here, at the one funnel every lane passes through, so a replay
    // restores the style, the pre-style prompt and the inactive MOSS controls.
    sceneworks_core::options::record_authored_context(&request.advanced, &mut raw_settings);
    // Fit is a top-level request field, not a provider option. Record it at the shared write seam
    // so reopening an edited/reference-conditioned image cannot silently change Pad back to Crop.
    if request.source_asset_id.is_some()
        || request.reference_asset_id.is_some()
        || !request.reference_asset_ids.is_empty()
    {
        raw_settings.insert("fitMode".into(), json!(request.fit_mode));
    }
    // The three checkpoint facts (sc-21484, epic 11037), stamped here because EVERY generated image
    // asset funnels through this one function — so the source codec a checkpoint stores, the host's
    // native-execution capability, and what the load actually materialized reach the receipt from
    // every lane rather than only the two that happen to build them themselves.
    //
    // A lane that already assembled its own set keeps it: `krea_imported` resolves the DiT path and
    // can therefore tie the facts to a source BINDING, which is strictly more than this site can
    // state. Never overwrite a richer fact set with a poorer one.
    //
    // Nothing is inserted at all when the model carries no verified source classification. That
    // absence is the honest answer for a builtin turnkey tier and a diffusers-tree import, and it
    // is the one a consumer must handle anyway — filling it from `advanced.quantTier` would put the
    // requested TIER into a field that means the stored CODEC.
    if !raw_settings.contains_key(crate::checkpoint_weight_facts_host::FACTS_RAW_SETTINGS_KEY) {
        crate::checkpoint_weight_facts_host::insert_facts_into_raw_settings(
            &mut raw_settings,
            crate::checkpoint_weight_facts_host::imported_checkpoint_facts(
                &request.model_manifest_entry,
                None,
                crate::checkpoint_weight_facts_host::materialization_from_runtime(None),
            )
            .as_ref(),
        );
    }
    // sc-24113 — the transparency request, resolved and recorded at the one funnel every generated
    // image passes through.
    //
    // Two things happen here and they are deliberately separate:
    //
    //  1. RESOLVE + REFUSE. `resolve_output_channels` turns the user's toggle into a channel count,
    //     and refuses by name when the model cannot emit alpha at all. Doing it at the funnel means
    //     no lane can add a transparency path that skips the check.
    //  2. ROUND-TRIP. The resolved count is stamped into `raw_settings`, so the workflow PNG and the
    //     recipe carry what was ASKED FOR — which is what makes a re-run reproduce a cut-out rather
    //     than quietly re-rendering it opaque.
    //
    // The ENGINE side of the request is assigned in the generic lane (`LaneRgbaSurface`), which
    // puts `OutputChannels::Rgba` on the request and receives `GenerationOutput::ImagesRgba`; the
    // egress below is channel-driven — `from_engine_buffer` types whatever arrives — so those four
    // channels become an RGBA PNG with no second decision here. The count is deliberately not
    // compared against the buffer: the stub render (no weights installed) is always three-channel.
    let requested_channels = crate::qwen_alpha::resolve_output_channels_typed(
        &request.model,
        request
            .advanced_bool("transparentBackground")
            .unwrap_or(false),
    )?;
    crate::qwen_alpha::record_requested_channels(&mut raw_settings, requested_channels);
    // A native prompt batch (sc-25681): THIS image's prompt is `prompts[index % len]`, and the
    // whole list is recorded (worker-owned — a replayed `advanced` can never forge it) so the
    // studio reopens the batch, not just this one prompt.
    let prompt = request.image_prompt(index).to_owned();
    raw_settings.remove(PROMPT_BATCH_KEY);
    if !request.prompts.is_empty() {
        raw_settings.insert(PROMPT_BATCH_KEY.to_owned(), json!(request.prompts));
    }
    let ideogram_refs = if request.model == sceneworks_core::image_request::ideogram46::ID {
        let carriers = json!({
            "sourceAssetId": request.source_asset_id,
            "referenceAssetIds": request.reference_asset_ids,
            "referenceAssetId": request.reference_asset_id,
        });
        let ids = sceneworks_core::image_request::ideogram46::reference_ids(
            carriers.as_object().expect("carriers object"),
        )
        .map_err(WorkerError::InvalidPayload)?;
        raw_settings.insert("referenceAssetIds".into(), json!(ids));
        raw_settings.insert(
            "ideogram46RequestedSize".into(),
            json!([request.width, request.height]),
        );
        Some(ids)
    } else {
        None
    };
    if sceneworks_core::moss_image::is_moss(request.policy_model()) && request.mode == "edit_image"
    {
        // Lineage anchors the first source only. History needs every semantic slot, including
        // repeated identities; never trust a stale reference vector supplied inside `advanced`.
        let carriers = json!({"referenceAssetIds":request.reference_asset_ids,"sourceAssetId":request.source_asset_id,"referenceAssetId":request.reference_asset_id});
        let ids = sceneworks_core::moss_image::edit_reference_slots(
            carriers.as_object().expect("carriers object"),
        )
        .map_err(WorkerError::InvalidPayload)?;
        if ids.is_empty() || ids.len() > 4 {
            return Err(WorkerError::InvalidPayload(
                "MOSS history requires 1–4 ordered reference slots".to_owned(),
            ));
        }
        raw_settings.insert("referenceAssetIds".to_owned(), json!(ids));
    }

    // Typed by the engine's channel count, not assumed to be three (sc-24111). See
    // `GeneratedPixels` for why this is the load-bearing line rather than the writer below.
    let generated = GeneratedPixels::from_engine_buffer(width, height, pixels)?;

    // Sanitize the payload-supplied model id before it becomes a path component: it
    // arrives verbatim from the untrusted job payload, and a `../` / `\` / absolute id
    // would otherwise traverse out of the project dir here (F-003 / sc-11159). rust-api
    // now rejects such ids at enqueue, but the worker is the trust boundary and must
    // re-confine — slugify neutralizes any separator/`..` to a single readable component.
    let model_slug = slugify(&request.model, "model", None);
    let filename = format!(
        "{}_{}_{}_{:04}.png",
        &plan.created_at[..10],
        model_slug,
        plan.slug,
        index + 1
    );
    let media_rel = format!("assets/images/{}/{filename}", plan.genset_id);
    let (staged_media_rel, media_path) = if let Some(stager) = stager {
        let (staged_rel, staged_abs) = stager
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .prepare_staged_target(&media_rel)?;
        (Some(staged_rel), staged_abs)
    } else {
        let public_path = project_path.join(&media_rel);
        if let Some(parent) = public_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        (None, public_path)
    };
    let temp_path = media_path.with_extension("tmp.png");
    // The one funnel every generated image goes through, and therefore the one place the sanitized
    // workflow needs embedding (epic 15945, sc-15948). `None` — embedding off, or no payload to
    // describe — routes through the same `save_with_format` call this used to make, byte for byte.
    let share = plan.workflow_source.as_deref().and_then(|payload| {
        let mut share = embeddable_workflow_share(
            &WorkflowAssetFacts {
                mode: request.mode.clone(),
                model: request.model.clone(),
                prompt: prompt.clone(),
                negative_prompt: request.negative_prompt.clone(),
                // THIS image's seed, not the batch base the payload carries.
                seed: seed.unwrap_or_default(),
                width: Some(width),
                height: Some(height),
            },
            payload,
        )?;
        let has_multi_phase = share.advanced.contains_key("phases")
            || share.omitted.iter().any(|field| field == OMITTED_PHASES);
        if let Some(steps) = resolved_steps_for_share(payload, &raw_settings, has_multi_phase) {
            share.advanced.insert("steps".to_owned(), json!(steps));
        }
        if let Some(sampler) = resolved_sampler_for_share(adapter, &raw_settings) {
            share.advanced.insert("sampler".to_owned(), json!(sampler));
        }
        if sceneworks_core::moss_image::is_moss(request.policy_model()) {
            if let Some(index) = raw_settings
                .get("mossImageSampleIndex")
                .and_then(Value::as_u64)
                .filter(|index| *index < 8)
            {
                share
                    .advanced
                    .insert("mossImageSampleIndex".into(), json!(index));
            }
            if let Some(report) = raw_settings
                .get(sceneworks_core::moss_image::REPORT_KEY)
                .and_then(sceneworks_core::workflow_share::sanitize_moss_execution_report)
            {
                // Preserve requested steps separately from the provider's deduplicated actual grid.
                if let Some(steps) = report.pointer("/resolved/steps") {
                    share.advanced.insert("steps".to_owned(), steps.clone());
                }
                share
                    .advanced
                    .insert(sceneworks_core::moss_image::REPORT_KEY.to_owned(), report);
            }
        }
        if sceneworks_core::moss_image::is_moss(request.policy_model()) {
            if let Some(report) = raw_settings
                .get(sceneworks_core::moss_image::EDIT_REPORT_KEY)
                .and_then(sceneworks_core::workflow_share::sanitize_moss_edit_execution_report)
            {
                if let Some(steps) = report.pointer("/base/resolved/steps") {
                    share.advanced.insert("steps".into(), steps.clone());
                }
                if raw_settings.contains_key(sceneworks_core::moss_image_advanced::KEY) {
                    share.seed = seed;
                }
                share
                    .advanced
                    .insert(sceneworks_core::moss_image::EDIT_REPORT_KEY.into(), report);
            }
        }
        attach_render_reports_to_share(&mut share, Some(&raw_settings));
        share.model_hash = plan.model_hash.clone();
        // Replace request-derived hints with the exact adapter stack the worker resolved. This is
        // the only seam that can attach hashes, so client-supplied attribution fields never win.
        share.loras = plan.loras.clone();
        // This function only ever writes a BASE render. The inline-upscale post-pass writes its
        // output through `write_upscaled_asset` and keeps the base as its own retained asset, so a
        // `upscale.enabled: true` from the request would describe, on this file, a pass this file
        // never received — and describe it in the REQUESTED terms, which `apply_inline_upscale`
        // then validates (factor 2/4) and normalizes (a dropped engine to `real-esrgan`). Naming a
        // dropped engine at an unoffered factor is worse than saying nothing: sc-15952 prefills the
        // studio from this. The variant's own envelope carries the pass that actually ran, which is
        // the same reasoning `upscaled_workflow_share` applies from the other side.
        share.upscale = None;
        Some(share)
    });
    write_workflow_chunk(generated.as_workflow_image(), &temp_path, share.as_ref())
        .map_err(|error| WorkerError::Io(std::io::Error::other(error)))?;
    std::fs::rename(&temp_path, &media_path).inspect_err(|_| {
        let _ = std::fs::remove_file(&temp_path);
    })?;

    let title: String = prompt.chars().take(56).collect();
    let title = title.trim();
    let display_name = format!(
        "{} #{}",
        if title.is_empty() {
            "Generated image"
        } else {
            title
        },
        index + 1
    );

    // The source image an edit was derived from, so the Image Viewer can offer an
    // Original↔Edited side-by-side compare (the edit stays its own asset — this is
    // lineage, not a fold). Single-source edits carry it as `sourceAssetId`; the
    // multi-image reference pickers (FLUX.2-dev multi-select, Krea two-reference)
    // send `referenceAssetIds` with no scalar source, so anchor to the first
    // reference. Non-edit jobs keep their own `sourceAssetId` (usually none).
    let source_asset_id = ideogram_refs
        .as_ref()
        .and_then(|refs| refs.first().cloned())
        .or_else(|| request.source_asset_id.clone())
        .or_else(|| {
            if request.mode == "edit_image" {
                request.reference_asset_ids.first().cloned()
            } else {
                None
            }
        });
    // Record the delivered dimensions while retaining the authored sizing intent separately.
    let reference_sized = ideogram_refs.is_some()
        || request
            .flux3_reference_request
            .as_ref()
            .is_some_and(|intent| {
                intent
                    .as_ref()
                    .is_ok_and(|intent| !intent.asset_ids.is_empty())
            });
    let (normalized_width, normalized_height) = if reference_sized {
        (width, height)
    } else {
        (request.width, request.height)
    };

    let fact = json!({
        "assetId": fresh_asset_id(),
        "type": "image",
        "mediaPath": media_rel,
        "mimeType": "image/png",
        "width": width,
        "height": height,
        "normalizedWidth": normalized_width,
        "normalizedHeight": normalized_height,
        // MOSS records the whole native prompt batch in the recipe. Its replay count is
        // images per prompt; the generation set and expectedCount retain the total.
        "count": if sceneworks_core::moss_image::is_moss(request.policy_model()) { request.count } else { plan.image_count },
        "family": plan.family,
        "seed": seed,
        "index": index,
        "displayName": display_name,
        "createdAt": now_rfc3339(),
        "mode": request.mode,
        "model": request.model,
        "adapter": adapter,
        "prompt": prompt,
        "negativePrompt": request.negative_prompt,
        "loras": request.loras,
        "stylePreset": request.style_preset,
        "characterId": request.character_id,
        "characterLookId": request.character_look_id,
        "sourceAssetId": source_asset_id,
        "rawAdapterSettings": raw_settings,
    });
    let mut fact = fact.as_object().cloned().expect("json! object literal");
    if let Some(ids) = ideogram_refs {
        fact.insert("referenceAssetIds".into(), json!(ids));
    }
    if sceneworks_core::moss_image::is_moss(request.policy_model()) && request.mode == "edit_image"
    {
        fact.insert("parents".into(), json!(moss_input_parents(request)?));
        fact.insert("batchIndex".into(), json!(index));
    }
    // SW-7367: the RefMods this image was made with (id, strength, options, pinned artifact) and
    // their composition, in the video fact's shape. Absent when the request carried none.
    if !request.ref_mod_ids.is_empty() {
        fact.insert("refModIds".into(), json!(request.ref_mod_ids));
    }
    if let Some(composition) = &request.ref_mod_composition {
        fact.insert("refModComposition".into(), json!(composition));
    }
    if let Some(staged_rel) = staged_media_rel {
        fact.insert(
            sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY.to_owned(),
            Value::String(staged_rel),
        );
    }
    Ok(fact)
}

/// Normalise the UI's upscale engine id to the canonical worker id. SeedVR2 and Kandinsky ImageSR
/// stay themselves (never silently falling back to Real-ESRGAN); a retired engine (AuraSR, SW-7541)
/// gets the shared retired-model refusal and is never substituted; everything else (`real-esrgan` /
/// `realesrgan` / unknown) maps to Real-ESRGAN. The static job gate
/// (`utility_dispatch::validate_static_job_options`) refuses a retired inline engine before the
/// base images render, so the refusal here is defense in depth.
#[cfg(any(native_lane, test))]
fn normalize_upscale_engine(engine: &str) -> WorkerResult<&'static str> {
    if sceneworks_core::kandinsky_imagesr::is_kandinsky_imagesr_engine(engine) {
        return Ok(sceneworks_core::kandinsky_imagesr::KANDINSKY_IMAGESR_ENGINE);
    }
    let engine = engine.trim().to_ascii_lowercase();
    sceneworks_core::request_validation::reject_retired_model_identity("upscale.engine", &engine)
        .map_err(WorkerError::Validation)?;
    Ok(match engine.as_str() {
        "seedvr2" => "seedvr2",
        _ => "real-esrgan",
    })
}

/// SW-7541: the inline upscale normalizer refuses a retired engine rather than swapping it for
/// Real-ESRGAN, and still canonicalizes the retained ones.
#[cfg(test)]
#[test]
fn normalize_upscale_engine_refuses_retired_engines_without_substitution() {
    for engine in ["aura-sr", " AURA-SR ", "aura_sr_v2"] {
        match normalize_upscale_engine(engine) {
            Err(WorkerError::Validation(refusal)) => assert_eq!(refusal.code, "retired_model"),
            other => panic!("{engine:?} must be refused as retired, got {other:?}"),
        }
    }
    assert_eq!(normalize_upscale_engine("seedvr2").unwrap(), "seedvr2");
    assert_eq!(
        normalize_upscale_engine("real-esrgan").unwrap(),
        "real-esrgan"
    );
}

/// Inline upscale post-pass (sc-8091): upscale every base image the generation produced and append a
/// second "(Nx upscaled)" asset, mirroring the Python worker. Reuses the same in-memory upscalers as the
/// standalone `image_upscale` job — Real-ESRGAN via `ort`, SeedVR2 via the registry generator — both of
/// which now RESOLVE already-installed weights instead of provisioning them on first use (sc-17633 /
/// sc-17632), which is why this pass needs no HTTP client. Runs after the base images have already been
/// streamed (so they persist even if a late upscale step errors and fails the job).
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
async fn apply_inline_upscale(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    backend: &str,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let request = &plan.request;
    // Iris restoration (sc-25683) is sized by `scale`, not `factor`, and runs as a transform.
    if request.upscale.is_iris() {
        return apply_inline_iris_restore(
            api,
            settings,
            job,
            plan,
            project_path,
            backend,
            asset_writes,
            crate::iris_restore::registry_transform_loader,
        )
        .await;
    }
    if request.upscale.is_kandinsky_imagesr() {
        return apply_inline_kandinsky_upscale(
            api,
            settings,
            job,
            plan,
            project_path,
            backend,
            asset_writes,
            crate::iris_restore::registry_transform_loader,
        )
        .await;
    }
    request
        .upscale
        .validate()
        .map_err(WorkerError::InvalidPayload)?;
    let factor = request.upscale.factor;
    let engine_id = normalize_upscale_engine(&request.upscale.engine)?;
    let softness = request.upscale.softness();
    // The generate payload carries the *generation* model's manifest, not an upscaler one; pass Null
    // so the weight resolvers fall back to the default HF repos (download-on-first-use).
    let manifest = Value::Null;
    let cancel = CancelFlag::new();

    // Snapshot the base image assets (we append the upscaled variants as we go).
    let base_facts: Vec<JsonObject> = asset_writes
        .iter()
        .filter_map(Value::as_object)
        .filter(|fact| fact.get("type").and_then(Value::as_str) == Some("image"))
        .cloned()
        .collect();
    let total = base_facts.len();

    for (i, base_fact) in base_facts.iter().enumerate() {
        check_cancel(api, &job.id, "Image upscale canceled by user.").await?;

        let media_rel = base_fact
            .get(sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY)
            .or_else(|| base_fact.get("mediaPath"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                WorkerError::InvalidPayload("upscale source asset missing mediaPath".to_owned())
            })?;
        // Decode the base image off the async runtime thread (sc-8909 / F-107).
        let source_path = project_path.join(media_rel);
        // The base render may carry native transparency (sc-24111). The engine only takes three
        // channels, so the alpha plane is split off here and re-attached at the write below.
        let (source, source_alpha) = crate::load_progress::spawn_blocking(move || {
            crate::image_decode::decode_image_any(source_path)
                .map_err(|error| {
                    WorkerError::InvalidPayload(format!(
                        "Upscale source could not be loaded: {error}"
                    ))
                })
                .map(|decoded| split_alpha(&decoded))
        })
        .await
        .map_err(|error| crate::task_join_error("upscale source decode task", error))??;
        let seed = base_fact.get("seed").and_then(Value::as_i64).unwrap_or(0);

        update_job(
            api,
            &job.id,
            image_progress(
                JobStatus::Running,
                ProgressStage::Running,
                0.9,
                &format!(
                    "Upscaling image {}/{total} {factor}x with {engine_id}.",
                    i + 1
                ),
                Some(slim_step_result(plan)),
                backend,
            ),
        )
        .await?;

        let (upscaled, upscale_execution) = crate::upscale_jobs::upscale_image_in_memory(
            api,
            settings,
            job,
            &manifest,
            engine_id,
            factor,
            softness,
            seed.max(0) as u64,
            source,
            &cancel,
        )
        .await?;

        // Build the upscaled asset (including the blocking PNG encode) off the async runtime thread
        // (sc-8909 / F-107).
        let plan_for_task = plan.clone();
        let base_fact_for_task = base_fact.clone();
        let engine_for_task = engine_id.to_owned();
        let project_path_for_task = project_path.to_owned();
        let stager_for_task = crate::progress::current_attempt_stager();
        let mut fact = crate::load_progress::spawn_blocking(move || {
            write_upscaled_asset_staged(
                &plan_for_task,
                &base_fact_for_task,
                &upscaled,
                source_alpha.as_ref(),
                &engine_for_task,
                factor,
                softness,
                None,
                None,
                &project_path_for_task,
                stager_for_task.as_ref(),
            )
        })
        .await
        .map_err(|error| crate::task_join_error("upscaled asset write task", error))??;
        fact.insert(
            "workerChildExecutionReport".into(),
            serde_json::to_value(upscale_execution).map_err(WorkerError::Json)?,
        );
        asset_writes.push(Value::Object(fact));
        heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    }
    Ok(())
}

/// The Image Studio inline post-processing pass with the Iris restoration engine (sc-25683): restore
/// every base image the generation produced into a second, lineage-linked asset. Same placement and
/// lifetime as the other engines' inline pass (the base images are already streamed, so they persist
/// if a late restore refuses or is canceled; a canceled restore writes nothing for its image).
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn apply_inline_iris_restore(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    backend: &str,
    asset_writes: &mut Vec<Value>,
    loader: crate::iris_restore::TransformLoader,
) -> WorkerResult<()> {
    let params = plan
        .request
        .upscale
        .iris_params()
        .map_err(|error| WorkerError::InvalidPayload(format!("upscale: {error}")))?;
    let trained_model = sceneworks_core::image_restoration::parse_iris_restore_model(
        &plan.request.upscale.iris_controls(),
    )
    .map_err(|error| WorkerError::InvalidPayload(format!("upscale: {error}")))?;
    let base_facts: Vec<JsonObject> = asset_writes
        .iter()
        .filter_map(Value::as_object)
        .filter(|fact| fact.get("type").and_then(Value::as_str) == Some("image"))
        .cloned()
        .collect();
    let total_images = base_facts.len();

    for (i, base_fact) in base_facts.iter().enumerate() {
        check_cancel(api, &job.id, "Iris restoration canceled by user.").await?;
        let media_rel = base_fact
            .get(sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY)
            .or_else(|| base_fact.get("mediaPath"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                WorkerError::InvalidPayload("restoration source asset missing mediaPath".to_owned())
            })?;
        let source_path = project_path.join(media_rel);
        let (source, source_alpha) = crate::load_progress::spawn_blocking(move || {
            crate::iris_restore::decode_oriented(&source_path)
                .map_err(|error| {
                    WorkerError::InvalidPayload(format!(
                        "Restoration source could not be loaded: {error}"
                    ))
                })
                .map(|decoded| split_alpha(&decoded))
        })
        .await
        .map_err(|error| crate::task_join_error("restoration source decode task", error))??;

        let streaming = slim_step_result(plan);
        let backend_label = backend.to_owned();
        let index = i + 1;
        update_job(
            api,
            &job.id,
            image_progress(
                JobStatus::Running,
                ProgressStage::Running,
                0.9,
                &format!("Restoring image {index}/{total_images} with Iris."),
                Some(streaming.clone()),
                backend,
            ),
        )
        .await?;
        let outcome = crate::upscale_jobs::restore_with_progress(
            api,
            settings,
            &job.id,
            loader,
            source,
            params,
            trained_model.clone(),
            move |current, total| {
                image_progress(
                    JobStatus::Running,
                    ProgressStage::Running,
                    0.9,
                    &format!(
                        "Restoring image {index}/{total_images} with Iris: tile {current}/{total}."
                    ),
                    Some(streaming.clone()),
                    &backend_label,
                )
            },
        )
        .await?;
        let execution_report = outcome.execution;
        // A cancel requested after the last per-tile reply trips no flag; re-check the job before
        // writing the restored variant so a canceled pass publishes nothing new.
        check_cancel(api, &job.id, "Iris restoration canceled by user.").await?;

        let plan_for_task = plan.clone();
        let base_fact_for_task = base_fact.clone();
        let project_path_for_task = project_path.to_owned();
        let trained_model_for_task = trained_model.clone();
        let stager_for_task = crate::progress::current_attempt_stager();
        let mut fact = crate::load_progress::spawn_blocking(move || {
            write_upscaled_asset_staged(
                &plan_for_task,
                &base_fact_for_task,
                &outcome.image,
                source_alpha.as_ref(),
                sceneworks_core::image_restoration::IRIS_RESTORE_ENGINE,
                0,
                0.0,
                Some((&outcome.plan, trained_model_for_task.as_deref())),
                None,
                &project_path_for_task,
                stager_for_task.as_ref(),
            )
        })
        .await
        .map_err(|error| crate::task_join_error("restored asset write task", error))??;
        fact.insert(
            "workerChildExecutionReport".into(),
            serde_json::to_value(execution_report).map_err(WorkerError::Json)?,
        );
        asset_writes.push(Value::Object(fact));
        heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    }
    Ok(())
}

/// The Image Studio inline post-processing pass with Kandinsky ImageSR 2.0 (`SW-7281`): upscale
/// every base image the generation produced into a second, lineage-linked variant asset while
/// preserving base-output indices, per-tile progress, cooperative cancellation, alpha channels,
/// workflow metadata, and provider execution reports.
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn apply_inline_kandinsky_upscale(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    backend: &str,
    asset_writes: &mut Vec<Value>,
    loader: crate::iris_restore::TransformLoader,
) -> WorkerResult<()> {
    plan.request
        .upscale
        .validate()
        .map_err(WorkerError::InvalidPayload)?;
    let factor = plan.request.upscale.factor;
    let params = plan
        .request
        .upscale
        .kandinsky_params()
        .map_err(|error| WorkerError::InvalidPayload(format!("upscale: {error}")))?;
    let base_facts: Vec<JsonObject> = asset_writes
        .iter()
        .filter_map(Value::as_object)
        .filter(|fact| fact.get("type").and_then(Value::as_str) == Some("image"))
        .cloned()
        .collect();
    let total_images = base_facts.len();

    for (i, base_fact) in base_facts.iter().enumerate() {
        check_cancel(
            api,
            &job.id,
            "Kandinsky ImageSR 2.0 upscale canceled by user.",
        )
        .await?;
        let media_rel = base_fact
            .get(sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY)
            .or_else(|| base_fact.get("mediaPath"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                WorkerError::InvalidPayload("upscale source asset missing mediaPath".to_owned())
            })?;
        let source_path = project_path.join(media_rel);
        let (source, source_alpha) = crate::load_progress::spawn_blocking(move || {
            crate::image_decode::decode_image_any(source_path)
                .map_err(|error| {
                    WorkerError::InvalidPayload(format!(
                        "Upscale source could not be loaded: {error}"
                    ))
                })
                .map(|decoded| split_alpha(&decoded))
        })
        .await
        .map_err(|error| crate::task_join_error("kandinsky upscale source decode task", error))??;

        let streaming = slim_step_result(plan);
        let backend_label = backend.to_owned();
        let index = i + 1;
        update_job(
            api,
            &job.id,
            image_progress(
                JobStatus::Running,
                ProgressStage::Running,
                0.9,
                &format!(
                    "Upscaling image {index}/{total_images} {factor}x with Kandinsky ImageSR 2.0."
                ),
                Some(streaming.clone()),
                backend,
            ),
        )
        .await?;
        let outcome = crate::upscale_jobs::kandinsky_upscale_with_progress(
            api,
            settings,
            &job.id,
            loader,
            source,
            factor,
            params,
            move |current, total| {
                image_progress(
                    JobStatus::Running,
                    ProgressStage::Running,
                    0.9,
                    &format!(
                        "Upscaling image {index}/{total_images} {factor}x with Kandinsky ImageSR 2.0: tile {current}/{total}."
                    ),
                    Some(streaming.clone()),
                    &backend_label,
                )
            },
        )
        .await?;
        let execution_report = outcome.execution;
        check_cancel(
            api,
            &job.id,
            "Kandinsky ImageSR 2.0 upscale canceled by user.",
        )
        .await?;

        let plan_for_task = plan.clone();
        let base_fact_for_task = base_fact.clone();
        let project_path_for_task = project_path.to_owned();
        let stager_for_task = crate::progress::current_attempt_stager();
        let mut fact = crate::load_progress::spawn_blocking(move || {
            write_upscaled_asset_staged(
                &plan_for_task,
                &base_fact_for_task,
                &outcome.image,
                source_alpha.as_ref(),
                sceneworks_core::kandinsky_imagesr::KANDINSKY_IMAGESR_ENGINE,
                factor,
                0.0,
                None,
                Some((&outcome.plan, &params)),
                &project_path_for_task,
                stager_for_task.as_ref(),
            )
        })
        .await
        .map_err(|error| crate::task_join_error("kandinsky upscaled asset write task", error))??;
        fact.insert(
            "workerChildExecutionReport".into(),
            serde_json::to_value(execution_report).map_err(WorkerError::Json)?,
        );
        asset_writes.push(Value::Object(fact));
        heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    }
    Ok(())
}

/// Write the upscaled variant of a base image as its own asset (sc-8091): same metadata as the base
/// fact, but a fresh `assetId`, the `_up{factor}x` file, the upscaled dimensions, a "(Nx upscaled)"
/// display-name suffix, and a `rawAdapterSettings.upscale` record (so preset-restore reads it back).
#[cfg(native_lane)]
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn write_upscaled_asset(
    plan: &ImagePlan,
    base_fact: &JsonObject,
    upscaled: &image::RgbImage,
    source_alpha: Option<&image::GrayImage>,
    engine_id: &str,
    factor: u8,
    softness: f32,
    iris: Option<(&gen_core_iris::restoration::RestorationPlan, Option<&str>)>,
    project_path: &Path,
) -> WorkerResult<JsonObject> {
    write_upscaled_asset_staged(
        plan,
        base_fact,
        upscaled,
        source_alpha,
        engine_id,
        factor,
        softness,
        iris,
        None,
        project_path,
        None,
    )
}

#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
fn write_upscaled_asset_staged(
    plan: &ImagePlan,
    base_fact: &JsonObject,
    upscaled: &image::RgbImage,
    // The base render's alpha plane, split off before the engine (sc-24111). `None` for an
    // opaque source, which keeps the write byte-identical to what it always was.
    source_alpha: Option<&image::GrayImage>,
    engine_id: &str,
    factor: u8,
    softness: f32,
    // The applied Iris restoration plan (sc-25683) when the pass was the `iris` engine — it sizes by
    // `scale`, so `factor`/`softness` are unused and the record/name/lineage carry the plan instead —
    // with the trained restoration model it ran, if any (sc-25688).
    iris: Option<(&gen_core_iris::restoration::RestorationPlan, Option<&str>)>,
    // The applied Kandinsky ImageSR 2.0 plan + controls (`SW-7281`) when the pass was
    // `kandinsky-imagesr`.
    kandinsky: Option<(
        &gen_core_kandinsky_imagesr::ImageSrPlan,
        &sceneworks_core::kandinsky_imagesr::KandinskyImageSrParams,
    )>,
    project_path: &Path,
    stager: Option<&crate::generation_lane::staging::SharedAttemptStager>,
) -> WorkerResult<JsonObject> {
    let request = &plan.request;
    let index = base_fact.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
    let (width, height) = (upscaled.width(), upscaled.height());
    let (iris, iris_model) = match iris {
        Some((iris, model)) => (Some(iris), model),
        None => (None, None),
    };
    let size_tag = match iris {
        Some(iris) => crate::iris_restore::file_tag(iris),
        None => format!("up{factor}x"),
    };

    // Sanitize the untrusted model id before it becomes a path component (F-003 / sc-11159),
    // mirroring `write_image_asset` so the upscaled variant is confined identically.
    let model_slug = slugify(&request.model, "model", None);
    let filename = format!(
        "{}_{}_{}_{:04}_{size_tag}.png",
        &plan.created_at[..10],
        model_slug,
        plan.slug,
        index + 1
    );
    let media_rel = format!("assets/images/{}/{filename}", plan.genset_id);
    let (staged_media_rel, media_path) = if let Some(stager) = stager {
        let (staged_rel, staged_abs) = stager
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .prepare_staged_target(&media_rel)?;
        (Some(staged_rel), staged_abs)
    } else {
        let public_path = project_path.join(&media_rel);
        if let Some(parent) = public_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        (None, public_path)
    };
    // The APPLIED pass, not the requested one. Hoisted above the write because two things now read
    // it: the embedded workflow (sc-15948) and the `rawAdapterSettings.upscale` record below, and a
    // shared image must not describe a different pass from the one the sidecar records.
    let upscale_record = if let Some(iris) = iris {
        crate::iris_restore::applied_settings_record(iris, iris_model)
    } else if let Some((kandinsky_plan, kandinsky_params)) = kandinsky {
        crate::kandinsky_imagesr::applied_settings_record(kandinsky_plan, kandinsky_params)
    } else if engine_id == "seedvr2" {
        json!({ "enabled": true, "engine": engine_id, "factor": factor, "softness": softness })
    } else {
        json!({ "enabled": true, "engine": engine_id, "factor": factor })
    };
    // The envelope carries the reopenable controls only (the record's plan/dimension facts are
    // sidecar observability, not a recipe).
    let envelope_record = if let Some(iris) = iris {
        iris_upscale_overlay(iris, iris_model)
    } else if let Some((kandinsky_plan, kandinsky_params)) = kandinsky {
        crate::kandinsky_imagesr::kandinsky_upscale_overlay(kandinsky_plan, kandinsky_params)
    } else {
        upscale_record.clone()
    };

    let temp_path = media_path.with_extension("tmp.png");
    // The upscaled variant is the asset users share most, so it carries the workflow that produced
    // IT rather than a stale base-generation envelope (sc-15948) — see `upscaled_workflow_share`.
    let mut share = plan
        .workflow_source
        .as_deref()
        .and_then(|payload| upscaled_workflow_share(request, base_fact, payload, &envelope_record));
    if let Some(share) = share.as_mut() {
        share.model_hash = plan.model_hash.clone();
        share.loras = plan.loras.clone();
    }
    // Re-attach the plane the engine could not carry, resampled to the upscaled geometry.
    let written = reattach_alpha(upscaled.clone(), source_alpha);
    write_workflow_chunk(written.as_workflow_image(), &temp_path, share.as_ref())
        .map_err(|error| WorkerError::Io(std::io::Error::other(error)))?;
    std::fs::rename(&temp_path, &media_path).inspect_err(|_| {
        let _ = std::fs::remove_file(&temp_path);
    })?;

    let base_display = base_fact
        .get("displayName")
        .and_then(Value::as_str)
        .unwrap_or("Generated image");
    let display_name = match iris {
        Some(iris) => format!(
            "{base_display} ({})",
            crate::iris_restore::display_suffix(iris)
        ),
        None => format!("{base_display} ({factor}x upscaled)"),
    };

    // rawAdapterSettings: the base settings + an `upscale` record (mirrors the Python worker so the
    // gallery / preset restore can read back the engine/factor/softness).
    let mut raw_settings = base_fact
        .get("rawAdapterSettings")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    raw_settings.insert("upscale".to_owned(), upscale_record);

    let mut fact = base_fact.clone();
    // The base asset owns its provider stages and its own stagedMediaPath; clear both before
    // stamping the child upscaled pass.
    fact.remove("workerExecutionStages");
    fact.remove(sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY);
    fact.insert("assetId".to_owned(), json!(fresh_asset_id()));
    fact.insert("mediaPath".to_owned(), json!(media_rel));
    if let Some(staged_rel) = staged_media_rel {
        fact.insert(
            sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY.to_owned(),
            Value::String(staged_rel),
        );
    }
    fact.insert("width".to_owned(), json!(width));
    fact.insert("height".to_owned(), json!(height));
    fact.insert("displayName".to_owned(), json!(display_name));
    fact.insert("createdAt".to_owned(), json!(now_rfc3339()));
    fact.insert("rawAdapterSettings".to_owned(), Value::Object(raw_settings));
    // Link the upscaled variant back to its base image using the SAME lineage keys the standalone
    // `image_upscale` job writes (upscale_jobs.rs), so the Library / Recent-Batches fold and the
    // Original↔Upscaled A/B toggle collapse the pair (sc-10117). This previously wrote a bare
    // `upscaledFrom` field that nothing read (not the web `assetVariants.js`, not `project_store`) and
    // that was dropped at sidecar-build time, so inline upscales never folded with their originals.
    let source_asset_id = base_fact.get("assetId").cloned().unwrap_or(Value::Null);
    fact.insert("sourceAssetId".to_owned(), source_asset_id.clone());
    fact.insert("parents".to_owned(), json!([source_asset_id.clone()]));
    // Preserve any base `extra` (e.g. character metadata) and layer the upscale markers on top.
    let mut extra = base_fact
        .get("extra")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    extra.insert("isUpscaled".to_owned(), json!(true));
    extra.insert("upscaledFromAssetId".to_owned(), source_asset_id);
    match iris {
        Some(iris) => {
            extra.insert("scale".to_owned(), json!(iris.scale));
            extra.insert(
                "restoration".to_owned(),
                json!(crate::iris_restore::RestorePlanView::from_plan(iris)),
            );
        }
        None => {
            extra.insert("factor".to_owned(), json!(factor));
            if let Some((kandinsky_plan, _)) = kandinsky {
                if let Some(creativity) = kandinsky_plan.creativity {
                    extra.insert("creativity".to_owned(), json!(creativity));
                }
            }
        }
    }
    extra.insert("engine".to_owned(), json!(engine_id));
    fact.insert("extra".to_owned(), Value::Object(extra));
    Ok(fact)
}

/// The job-result shape the API streams from: `assetWrites` + the `generationSet`
/// fact drive `persist_reported_assets` (idempotent per progress update).
///
/// RESOLVED TRADEOFF (sc-8953 / F-151, 2026-10-27): the original comment accepted an
/// O(images² · steps) deep-clone of the whole `asset_writes` vec on every `GenEvent::Step`
/// because image counts were small. Real batches grew (260-image angle sets), and the
/// accumulated fact set — each finished image's full normalized sidecar, several KB — rode
/// every per-step POST to the API, which re-published the full snapshot to every SSE
/// subscriber on every tick (~5,200 ticks ≈ multi-GB cumulative `JSON.parse` churn in the
/// WebView2 renderer). V8 old-space hit its ~4 GB ceiling and Chromium killed the renderer
/// (managed OOM exception 0xE0000008; daily Crashpad dumps since 2026-10-24), leaving the
/// desktop app a dead white window mid-batch. The step ticks now post
/// [`slim_step_result`] instead: the fact set streams ONLY where it actually changes
/// (`Image` / `Decoding` / `Loading` events and every terminal post), and the store
/// (`jobs_store::merge_progress_result_accumulations`) restores an omitted accumulation
/// from the previous stored result so a slim tick never regresses the durable row.
pub(crate) fn streaming_result(plan: &ImagePlan, asset_writes: &[Value]) -> JsonObject {
    let mut result = json!({
        "generationSetId": plan.genset_id,
        "expectedCount": plan.image_count,
        "adapter": plan.adapter,
        "model": plan.request.model,
        "generationSet": plan.generation_set,
        "assetWrites": asset_writes,
    })
    .as_object()
    .cloned()
    .expect("json! object literal");
    let prefix_kv_cache = job_prefix_kv_cache_records(asset_writes);
    if !prefix_kv_cache.is_empty() {
        result.insert(
            PREFIX_KV_CACHE_RESULT_KEY.to_owned(),
            Value::Array(prefix_kv_cache),
        );
    }
    let step_cache = job_step_cache_records(asset_writes);
    if !step_cache.is_empty() {
        result.insert(
            sceneworks_core::options::step_cache::STEP_CACHE_REPORT_KEY.to_owned(),
            Value::Array(step_cache),
        );
    }
    result
}

fn job_step_cache_records(asset_writes: &[Value]) -> Vec<Value> {
    asset_writes
        .iter()
        .filter_map(|write| {
            write
                .get("rawAdapterSettings")
                .and_then(|settings| {
                    settings.get(sceneworks_core::options::step_cache::STEP_CACHE_REPORT_KEY)
                })
                .filter(|record| record.is_object())
                .cloned()
        })
        .collect()
}

/// The job result's prefix-KV-cache summary (epic 25899): each written image's
/// `rawAdapterSettings.prefixKvCache` record — what the admission selected and priced, the path
/// the render REPORTS it ran, its cache bytes and any shed-over-priced-bound overflow — in asset
/// order, so a finished job says which path ran without opening an asset. Absent (not empty) for a
/// job whose provider prices no cache.
pub(crate) const PREFIX_KV_CACHE_RESULT_KEY: &str = "prefixKvCache";

fn job_prefix_kv_cache_records(asset_writes: &[Value]) -> Vec<Value> {
    asset_writes
        .iter()
        .filter_map(|write| {
            write
                .get("rawAdapterSettings")
                .and_then(|settings| settings.get(PREFIX_KV_CACHE_RESULT_KEY))
                .filter(|record| record.is_object())
                .cloned()
        })
        .collect()
}

/// The STEP-tick job-result shape (sc-8953 follow-through, 2026-10-27): the small identity keys
/// plus the live preview frame, WITHOUT the accumulated `assetWrites` / `generationSet` /
/// `prefixKvCache` fact sets. See [`streaming_result`] for why the per-step cadence must stay
/// O(1) in the finished-image count. Everything a RUNNING job's UI consumes stays present —
/// `previewFrame` (live denoise), `generationSetId` / `expectedCount` (skeleton cells, refresh
/// triggering), `adapter` / `model` (the architecture pill) — and the durable row keeps its
/// accumulated facts via the store-side merge, so nothing a later Image-event post or a terminal
/// post needs is lost.
///
/// Gated with its native image-job callers on macOS and the Candle lane so the default lane
/// never dead-code warns.
pub(crate) fn slim_step_result(plan: &ImagePlan) -> JsonObject {
    json!({
        "generationSetId": plan.genset_id,
        "expectedCount": plan.image_count,
        "adapter": plan.adapter,
        "model": plan.request.model,
    })
    .as_object()
    .cloned()
    .expect("json! object literal")
}

/// Request-only fallback used by test plans and the backend-less stub plan. Production MLX/candle
/// plans bind their adapter from the resolved route so bespoke IDs cannot fall through to the stub.
fn adapter_id(request: &ImageRequest) -> &'static str {
    #[cfg(target_os = "macos")]
    if let Some(model) = mlx_model(&request.model) {
        return model.adapter_label();
    }
    // Windows/CUDA candle lane (sc-3678, per-engine in sc-5096): report the candle adapter for the
    // wired family so the generation-set fact matches the per-asset `adapter` the candle path writes,
    // instead of falling through to the procedural-stub label. Routing (`worker_supports_job`) only
    // lets candle-eligible txt2img jobs reach this worker, so `is_candle_engine` here implies the
    // candle path ran.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    if is_candle_engine(&request.model) {
        return candle_adapter_label(&request.model);
    }
    let _ = request;
    STUB_ADAPTER
}

fn stub_raw_settings(request: &ImageRequest) -> JsonObject {
    let mut raw = request.effective_advanced_wire();
    // Worker-owned (epic 25899): the stub renders no prefix cache, so a replayed record must not
    // reach the asset or the job result's `prefixKvCache` summary.
    raw.remove(PREFIX_KV_CACHE_RESULT_KEY);
    raw.remove(sceneworks_core::options::step_cache::STEP_CACHE_REPORT_KEY);
    raw.remove(sceneworks_core::options::step_cache::STEP_CACHE_REPORT_SNAKE_KEY);
    raw.insert("realModelInference".to_owned(), Value::Bool(false));
    raw
}

/// The asset `family`: the resolved model manifest entry wins (the UI sends it), else
/// the linked mlx-gen descriptor's family on macOS, else empty.
fn resolve_family(request: &ImageRequest) -> String {
    if let Some(family) = crate::payload::trimmed_string(request.model_manifest_entry.get("family"))
    {
        return family.to_owned();
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(family) = crate::inference_runtime::generators()
            .find(|registration| (registration.descriptor)().id == request.model)
            .map(|registration| (registration.descriptor)().family)
        {
            return family.to_owned();
        }
    }
    String::new()
}

/// Reject unsupported Hires.fix request shapes before any model load. The checks live in
/// sceneworks-core (`image_request::hires_fix_request_error`, sc-26644) so the API's enqueue gate
/// and this pre-model-load refusal are the SAME list; only the family resolution is worker-local
/// (the generators-registry fallback below).
fn validate_hires_fix_request(request: &ImageRequest) -> WorkerResult<()> {
    sceneworks_core::image_request::hires_fix_request_error(request, &resolve_family(request))
        .map_or(Ok(()), |message| Err(WorkerError::InvalidPayload(message)))
}

/// Resolve the seed for image `index`, matching the Python worker's `resolve_seed`:
/// a base `seed` (offset by index) wins, else an explicit per-image seed, else a
/// deterministic `sha256("{prompt}:{index}")` so a re-run reproduces.
pub(crate) fn resolve_seed(request: &ImageRequest, index: usize) -> i64 {
    if let Some(base) = request.seed {
        return base.wrapping_add(index as i64);
    }
    if let Some(seed) = request.seeds.get(index) {
        return *seed;
    }
    let digest = Sha256::digest(format!("{}:{}", request.prompt, index).as_bytes());
    u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]) as i64
}

/// Progress payload with the worker's real backend label (the shared
/// `progress_payload` hardcodes `cpu`; the MLX worker reports `mlx`).
pub(crate) fn image_progress(
    status: JobStatus,
    stage: ProgressStage,
    progress: f64,
    message: &str,
    result: Option<JsonObject>,
    backend: &str,
) -> ProgressRequest {
    progress_payload_for_backend(status, stage, progress, message, result, backend)
}

pub(crate) fn backend_label(gpu_id: &str) -> &str {
    if gpu_id.trim().is_empty() {
        "cpu"
    } else {
        gpu_id
    }
}

/// First-detection handling for the in-loop image cancel poller (sc-5515): trip the
/// engine `CancelFlag` and post a NON-terminal "Cancelling…" update (indeterminate
/// progress; any completed thumbnails stay via the streamed result). The terminal
/// `Canceled` is posted only after the blocking generation actually stops (see
/// `consume_gen_events`), so the worker row — and therefore the next queued job — is
/// not freed until the GPU is genuinely idle, and the UI honestly shows "Cancelling…"
/// until completion. Best-effort: a failed status update here is non-fatal because the
/// post-run terminal write is what ultimately frees the worker.
//
// Gated with `consume_gen_events` in `image_jobs/events.rs` and the `CancelFlag` import so it
// isn't compiled on non-macOS / non-Candle builds.
#[cfg(native_lane)]
pub(crate) async fn begin_image_cancel(
    api: &ApiClient,
    job_id: &str,
    cancel: &CancelFlag,
    plan: &ImagePlan,
    _asset_writes: &[Value],
    backend: &str,
) {
    cancel.cancel();
    let _ = crate::progress::update_job_cancelling(
        api,
        job_id,
        image_progress(
            JobStatus::Running,
            ProgressStage::Generating,
            0.0,
            "Cancelling — finishing the current image…",
            Some(slim_step_result(plan)),
            backend,
        ),
    )
    .await;
}

/// Deterministic placeholder pixels: a vertical gradient from a per-seed base colour
/// to white, exactly `width * height * 3` RGB8 bytes.
fn stub_rgb8(width: u32, height: u32, seed: i64) -> Vec<u8> {
    crate::util::gradient_rgb8(width, height, seed)
}

// ---------------------------------------------------------------------------
// Real in-process MLX inference (macOS, via mlx-gen): Z-Image (sc-3022) +
// FLUX.1 schnell/dev (sc-3023), driven by the engines::MODEL_TABLE dispatch table.
// ---------------------------------------------------------------------------

// Neutral generation harness + MLX routing. The streaming helpers (`start_cached_gen_stream` /
// `consume_gen_events` / `generate_one`) and a few resolvers are backend-neutral and shared by the
// Windows candle lane (sc-3675); the MLX-coupled fns inside (`generate_stream`, the `ResolvedModel`
// resolvers) carry their own `#[cfg(target_os = "macos")]`. So these two includes compile on macOS
// AND on the Windows candle build.
#[cfg(native_lane)]
mod stream;

// Iris-3B generation-task wiring (sc-25679 MLX / sc-25680 Candle / sc-25681 controls): its tests
// drive the MLX `generate_stream` arm and the Candle `generate_candle_stream` arm end to end.
#[cfg(native_lane)]
mod iris;

// Supra2-IMG (sc-24213 MLX / sc-24214 Candle): pins the generic image lane's wiring for
// `supra2_img` (bundle + co-requisite staging) on whichever backend the build links, and carries the
// real-weight worker renders (the MLX arm on macOS, the production Candle job on CUDA).
#[cfg(native_lane)]
mod supra2;

#[cfg(native_lane)]
pub(super) mod ideogram46;
// MiniMax-H3-Image (SW-7100): tier resolution and component staging for `minimax_h3_image` (the
// tier's DiT plus MiniMax-H3's own text encoder) on both native lanes. Compiled on every build:
// the API's training install gate resolves the same tier (SW-7103) without linking a backend.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) mod minimax_h3_image;

// The generic image lane's request controls beyond the positional knobs (CFG interval,
// caption-overflow policy, CFG-bound negative prompt) and the per-image provenance facts (engine
// warnings, adapter apply reports), resolved identically by both arms (sc-25681).
#[cfg(native_lane)]
pub(crate) mod lane_controls;
#[cfg(native_lane)]
mod tier_resolver;
/// The engine's standard-tier resolution, for portable-binding tests outside this module.
#[cfg(all(test, native_lane))]
pub(crate) fn standard_tier_subdir_for_test(root: &Path, request: &ImageRequest) -> PathBuf {
    standard_tier_subdir(root, request)
}

/// Exercise normal source/adapter preparation and the static floor. The live VRAM gate runs
/// only on the generator cache's cold-load callback, which this preflight never enters.
#[cfg(all(test, not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn imported_checkpoint_route_preflight_for_test(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<(&'static str, &'static str, PathBuf, usize, u64)> {
    let execution = conditioning::ResolvedImageExecution::new(request)?;
    let route = routing::prepare_candle_image_route(&execution, settings)?
        .ok_or_else(|| WorkerError::InvalidPayload("No native checkpoint route".into()))?;
    let label = route.kind().adapter_label(request);
    match route {
        routing::PreparedCandleImageRoute::CheckpointPlan(sources) => {
            let gen_core::WeightsSource::File(path) = &sources.primary else {
                return Err(WorkerError::InvalidPayload(
                    "Expected a single-file checkpoint".into(),
                ));
            };
            let (quant, _) = krea_imported::imported_model_quant(
                request,
                &sources.descriptor,
                "Checkpoint plan",
            )?;
            let spec = checkpoint_plan::checkpoint_plan_load_spec(&sources, quant)?;
            let floor = checkpoint_plan::prepare_checkpoint_plan_candle_floor(
                &request.model,
                settings,
                &sources,
                &spec,
            )?;
            Ok((
                label,
                sources.descriptor.id,
                path.clone(),
                spec.adapters.len(),
                floor.source_floor_bytes(),
            ))
        }
        routing::PreparedCandleImageRoute::KreaImported(sources) => {
            let descriptor = krea_imported::krea_imported_descriptor(request).ok_or_else(|| {
                WorkerError::InvalidPayload("No registered imported Krea provider".into())
            })?;
            let (quant, _) =
                krea_imported::imported_model_quant(request, &descriptor, "Imported Krea 2")?;
            let primary = sources.dit_pin.loader_path().to_path_buf();
            let adapter_count = sources.prepared_adapters.specs.len();
            let base = krea_imported::resolve_krea_imported_base_tier(settings)?;
            let spec = krea_imported::prepare_krea_imported_load_spec(
                request,
                settings,
                descriptor.id,
                &base,
                quant,
                *sources,
            )?;
            let floor =
                krea_imported::prepare_krea_imported_candle_floor(request, settings, &base, &spec)?;
            Ok((
                label,
                descriptor.id,
                primary,
                adapter_count,
                floor.source_floor_bytes(),
            ))
        }
        _ => Err(WorkerError::InvalidPayload(
            "Unexpected checkpoint validation route".into(),
        )),
    }
}
#[cfg(target_os = "macos")]
use tier_resolver::resolved_tier_is_complete;
#[cfg(all(test, native_lane))]
use tier_resolver::standard_tier_subdir_gated;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) use tier_resolver::INT8_CONVROT_TIER;
#[cfg(native_lane)]
pub(crate) use tier_resolver::NVFP4_TIER;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) use tier_resolver::W4A8_TIER;
#[cfg(native_lane)]
use tier_resolver::{
    is_dense_te_tier, min_quality_floor, nvfp4_host_eligible, nvfp4_requested, nvfp4_selected,
    pick_loadable_tier, preferred_tier, standard_tier_subdir, tier_components_present,
    tier_quality_rank, tier_static_name, uses_standard_tier_layout,
};

#[cfg(native_lane)]
mod adapters;
#[cfg(native_lane)]
pub(crate) mod artifact_resolution;
#[cfg(native_lane)]
mod candle;
#[cfg(native_lane)]
mod conditioning;
#[cfg(native_lane)]
mod events;
#[cfg(any(test, native_lane))]
mod geometry;
#[cfg(native_lane)]
mod load_policy;
#[cfg(native_lane)]
mod load_spec;
#[cfg(native_lane)]
pub(crate) mod memory;
#[cfg(native_lane)]
pub(crate) mod metrics;
#[cfg(native_lane)]
mod mlx;
#[cfg(native_lane)]
mod moss;
#[cfg(native_lane)]
mod quantization;
#[cfg(native_lane)]
pub(crate) mod render;
#[cfg(native_lane)]
mod routing;
#[cfg(all(test, not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) use routing::CandleImageRoute;
#[cfg(all(test, target_os = "macos"))]
pub(crate) use routing::ImageRoute;
#[cfg(native_lane)]
mod sampling;
// Per-generation PiD (pixel-diffusion) super-resolving decoder routing (epic 7840, sc-7849). The
// weight-resolution helper (`resolve_pid_weights`) is backend-neutral, so it compiles on BOTH face
// backends: the generic MLX lanes (base.rs/qwen.rs `generate*`, macOS-only) AND the candle InstantID
// Angles/Poses lane (instantid.rs, sc-8373), which now decodes through the `sdxl` PiD student off-Mac.
#[cfg(native_lane)]
mod pid;
// Shared strict-control driver (epic 8236, sc-8243): the `(engine_id, control_repo, supported_kinds)`
// single source of truth + the preprocess (pose/canny/depth/user-passthrough) → `Conditioning::Control`
// core the three MLX registry strict-control paths (zimage/flux2/qwen below) route through. Off-Mac the
// candle strict-control trio (`candle_strict_control.rs`, sc-8304) reuses the SAME table +
// `preprocess_control_entry` (pose/canny/depth), so this is gated to either platform (the candle build
// off-Mac, MLX on macOS) rather than macOS-only.
#[cfg(native_lane)]
mod strict_control;
// Generic SDXL OpenPose ControlNet. One backend-neutral route drives the registered `sdxl`
// provider on both MLX and Candle; platform bundles select the implementation behind the registry.
#[cfg(target_os = "macos")]
mod flux1_control;
#[cfg(target_os = "macos")]
mod flux2;
#[cfg(target_os = "macos")]
mod krea_edit;
#[cfg(target_os = "macos")]
mod qwen;
#[cfg(native_lane)]
mod sdxl_control;
#[cfg(target_os = "macos")]
mod zimage;
// Krea 2 single-phase turbo-on-Raw routing (epic 13879 S3, sc-13883): the accelerator LoRA on a
// `krea_2_raw` t2i job → the distilled Turbo sampling regime (fixed mu 1.15 / ~8 steps / CFG-off).
// Shared by the MLX path (macOS) AND the candle lane (Windows/Linux CUDA, sc-13887): the whole file
// is backend-neutral — it resolves + samples through the same registry harness (`mlx_model` +
// `start_cached_gen_stream`) both backends use, so no `_candle.rs` sibling is needed. The candle
// engine (inference PR #204) keys the turbo regime on the `krea_2_turbo` descriptor id exactly like
// MLX.
#[cfg(native_lane)]
mod krea_turbo_raw;
// Krea 2 multi-phase denoise routing (epic 13879 S4, sc-13884): a `krea_2_raw` t2i job carrying an
// explicit `advanced.phases` list → the multi-phase driver (one Raw trajectory / global schedule,
// per-phase guidance + per-phase toggling of the job's load-time LoRA stack by index). Shared by the
// MLX path AND the candle lane (sc-13887): the multi-phase primitive consumes the backend-agnostic
// `GenerationRequest::phases` contract, which the candle Krea engine also honors (inference PR #204),
// so the shape-detection + `advanced.phases` parse/validate + engine invocation are all backend-neutral.
#[cfg(native_lane)]
mod checkpoint_plan;
#[cfg(target_os = "macos")]
mod kolors;
#[cfg(target_os = "macos")]
mod krea_control;
#[cfg(native_lane)]
mod krea_imported;
#[cfg(native_lane)]
mod krea_multiphase;
#[cfg(target_os = "macos")]
mod sdxl;
#[cfg(native_lane)]
mod sdxl_imported;
#[cfg(target_os = "macos")]
mod sensenova;
// InstantID native routing — macOS (MLX) + the Windows/CUDA candle lane (sc-5491). The two engines'
// `InstantId` APIs differ only at the load boundary (with_face dir-vs-Weights, quantize, largest_face
// signature), cfg-split inside; the per-item generate/restore loop is backend-neutral over `gen_core`.
#[cfg(native_lane)]
mod instantid;
// SDXL IP-Adapter-Plus reference conditioning — the Windows/CUDA candle lane ONLY (sc-5488). macOS keeps
// the MLX SDXL IP path (sdxl.rs `SdxlSubMode::Ip`); there is no MLX `IpAdapterSdxl`, so this is
// candle-exclusive.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod sdxl_ipadapter;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use sdxl_ipadapter::sdxl_ipadapter_available;
// SDXL img2img / inpaint / outpaint edit — the Windows/CUDA candle lane ONLY (sc-5487). macOS keeps the
// MLX SDXL advanced path (sdxl.rs `SdxlSubMode::{Edit,Inpaint,Outpaint}`); the candle `SdxlEdit` is a
// bespoke provider, so this is candle-exclusive.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod sdxl_edit_candle;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use sdxl_edit_candle::sdxl_edit_candle_available;
// FLUX.2-klein reference / img2img edit — the Windows/CUDA candle lane ONLY (sc-5487). macOS keeps the
// MLX FLUX.2 edit path (flux2.rs `generate_flux2_edit_stream`); the candle `Flux2Edit` is a bespoke
// provider, so this is candle-exclusive.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod flux2_edit_candle;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use flux2_edit_candle::flux2_edit_candle_available;
// Qwen-Image-Edit reference / dual-latent edit — the Windows/CUDA candle lane ONLY (sc-5487). macOS keeps
// the MLX Qwen-Image-Edit path (qwen.rs); the candle `QwenEdit` is a bespoke provider, so this is
// candle-exclusive.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod qwen_edit_candle;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use qwen_edit_candle::qwen_edit_candle_available;
#[cfg(all(test, not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) use qwen_edit_candle::resolve_qwen_edit_candle_base;
// Krea 2 Kontext-style dual-conditioned image-edit — the Windows/CUDA candle lane ONLY (epic 10871).
// macOS keeps the MLX Krea edit path (krea_edit.rs, the `krea_2_edit` registry generator); the candle
// Krea edit is a bespoke pipeline, so this is candle-exclusive.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod krea_edit_candle;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use krea_edit_candle::krea_edit_candle_available;
// Kolors IP-Adapter-Plus reference conditioning — the Windows/CUDA candle lane ONLY (sc-5488). macOS
// keeps the MLX Kolors IP path (kolors.rs, the registry `Reference` route); the candle `IpAdapterKolors`
// is a bespoke provider, so this is candle-exclusive.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod kolors_ipadapter;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use kolors_ipadapter::kolors_ipadapter_available;
// FLUX XLabs IP-Adapter reference conditioning — the Windows/CUDA candle lane ONLY (sc-5872). macOS keeps
// the MLX FLUX XLabs IP path (epic 3621, the registry `Reference` route); the candle `IpAdapterFlux` is a
// bespoke provider, so this is candle-exclusive.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod flux_ipadapter;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use flux_ipadapter::flux_ipadapter_available;
// Shared candle conditioning-overlay admission seam (sc-16069, epic 15448): the ONE gate every candle
// route that overlays a second network on the base (ControlNet / IP-Adapter / identity encoder) calls
// before it allocates. Those routes are diverted by `resolve_candle_image_route` around BOTH the
// `generate_candle_stream` `vram_gate` and the `generator_cache` `apply_residency_policy`, so eleven of
// them had no pre-flight check at all — no rejection, no warning, reactive CUDA OOM only. Must precede
// `candle_strict_control` (whose trait references the footprint type) and the conditioning lanes.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod conditioning_gate;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use conditioning_gate::{admit_conditioning_overlay, admit_conditioning_paths};
// Shared admission seam for bespoke single-base Candle routes (sc-16093). Built-in tiers use catalog
// catalog peaks; imported/ComfyUI checkpoints use an explicitly weaker on-disk weights floor.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod base_admission;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use base_admission::{
    admit_candle_base, has_candle_tier_peak_row, prepare_cached_candle_base_floor,
    safetensors_tensor_bytes_with_prefixes, CandleBaseEvidence,
};
// Shared candle strict-control driver (sc-8304, epic 8236): the `CandleStrictControl` trait + the one
// `run_candle_strict_control` driver the candle trio (qwen/zimage/flux2 control below) route through —
// reusing the SAME `STRICT_CONTROL_ENGINES` table + `preprocess_control_entry` (pose/canny/depth) as the
// MLX `strict_control.rs`. Must precede the three lanes (they reference the trait + driver).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod candle_strict_control;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use candle_strict_control::{run_candle_strict_control, CandleStrictControl};
// Qwen-Image 2512-Fun-Controlnet-Union (strict control) — the Windows/CUDA candle lane ONLY (sc-5489
// origin / sc-8350 repoint). macOS keeps the MLX `qwen_image_control` registry generator; the candle
// `QwenFunControl` is a bespoke provider (the InstantX `QwenControl` is retired on the candle lane).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod qwen_control;
// Kolors ControlNet (strict pose) — the Windows/CUDA candle lane ONLY (sc-5489). macOS keeps the MLX
// Kolors ControlNet path; the candle `KolorsControl` is a bespoke provider.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod kolors_control;
// Z-Image Fun-ControlNet (strict pose) — the Windows/CUDA candle lane ONLY (sc-5489). macOS keeps the
// MLX `z_image_turbo_control` registry generator; the candle `ZImageControl` is a bespoke provider.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod zimage_control;
// FLUX.2-dev Fun-Controlnet-Union (strict pose) — the Windows/CUDA candle lane ONLY (sc-7736, epic 6564).
// macOS keeps the MLX `flux2_dev_control` registry generator (flux2.rs); the candle `Flux2Control` is a
// bespoke provider (the dev VACE control branch over the Q4 dev DiT).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod flux2_control_candle;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use flux2_control_candle::flux2_control_candle_available;
// FLUX.1-dev Shakker Union-Pro-2.0 (strict control) — the Windows/CUDA candle lane ONLY (sc-8412, epic
// 8236). macOS keeps the MLX `flux1_dev_control` registry generator (flux1_control.rs); the candle
// `Flux1DevControl` is a bespoke provider (the Shakker residual-emitter control branch over the dense
// bf16 dev DiT).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod flux1_control_candle;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use flux1_control_candle::flux1_control_candle_available;
// Krea 2 pose-ControlNet (strict pose) — the Windows/CUDA candle lane ONLY (sc-8464, epic 8459). There is
// no MLX Krea control twin yet (8459 S5 / sc-8465); the candle `Krea2Control` loads a trained
// control-branch overlay on the frozen dense bf16 Turbo base.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod krea_control_candle;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use krea_control_candle::krea_control_candle_available;
// Z-Image img2img / edit — the Windows/CUDA candle lane ONLY (sc-6595). macOS keeps the MLX
// `z_image_turbo` registry generator's `Conditioning::Reference` img2img path; the candle `ZImageEdit`
// is a bespoke provider.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod zimage_edit_candle;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use zimage_edit_candle::zimage_edit_candle_available;
// In-place ComfyUI Z-Image base txt2img — Windows/CUDA candle lane ONLY (sc-10668, epic 10451). Renders
// a user's ComfyUI Z-Image weights in place via `runtime_cuda::providers::z_image::load_from_comfyui_components`.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod zimage_comfyui_candle;

// Qwen-Image txt2img from an in-place ComfyUI DiT (plain fp8_e4m3fn → bf16) — the Windows/CUDA candle
// lane ONLY (sc-10670, epic 10451 Phase 2b). Sibling of the Z-Image comfyui lane; TE/VAE/tokenizer come
// from a resident `SceneWorks/qwen-image-mlx` snapshot tier.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod qwen_comfyui_candle;

// FLUX.2-dev txt2img from an in-place ComfyUI fp8-mixed DiT (inline-scale fp8 dequant → f32, then
// quantized onto the GPU) — the Windows/CUDA candle lane ONLY (sc-10680, epic 10451 Phase 2e). Sibling
// of the Qwen-Image comfyui lane; the Mistral-3 TE / VAE / tokenizer come from a resident FLUX.2-dev
// snapshot tier.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod flux2_comfyui_candle;

// Z-Image identity-init request gate for Image Studio "With Character" (sc-8409, epic 4406). Both
// backends now generate through their registered `z_image_turbo` provider; this candle-only helper
// preserves the off-Mac availability/base-resolution predicate while the generic stream owns Reference
// conditioning, adapters, provenance, and face-likeness scoring.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod zimage_identity_candle;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use zimage_identity_candle::{zimage_identity_candle_available, zimage_identity_candle_strength};
// PuLID-FLUX face identity — the Windows/CUDA candle lane ONLY (sc-5492). macOS keeps the
// inventory-registered `pulid_flux` MLX generator (image_jobs/pulid.rs); the candle `PulidFlux` is a
// bespoke provider, so this file is candle-gated and distinct from the macOS route.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
mod pulid_candle;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use pulid_candle::pulid_candle_available;
#[cfg(native_lane)]
mod detail;
#[cfg(target_os = "macos")]
mod pulid;

#[cfg(not(native_lane))]
pub(crate) async fn run_image_detail_job(
    _api: &ApiClient,
    _settings: &Settings,
    _job: &JobSnapshot,
    _portable_aux: &sceneworks_core::portable_aux_bindings::PortableAuxBindings,
) -> WorkerResult<()> {
    Err(WorkerError::InvalidPayload(
        "image_detail requires either the MLX or Candle inference backend".to_owned(),
    ))
}

#[cfg(test)]
mod tests;

#[cfg(all(test, native_lane))]
mod ref_mod_tests;

#[cfg(target_os = "macos")]
use tier_resolver::qwen_control_tier_subdir;

#[cfg(native_lane)]
use crate::adapter_resolution::resolve_prepared_adapter_file;
#[cfg(any(test, native_lane))]
use crate::adapter_resolution::{lora_weight, resolve_adapter_file};

// Preserve the named existing image interface and the current orchestration seams.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use adapters::candle_adapter_resident_bytes;
#[cfg(all(
    native_lane,
    any(native_lane, test),
    all(feature = "test-support", native_lane)
))]
use adapters::resolve_prepared_adapters;
#[cfg(native_lane)]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use adapters::{classify_adapter, classify_prepared_adapter};
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use artifact_resolution::candle_weights_gap;
#[cfg(native_lane)]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use artifact_resolution::{
    resolve_model_path_dir, resolve_weights_dir, tier_key_for_resolved_dir,
    ZIMAGE_MLX_TURNKEY_REPO, ZIMAGE_MLX_TURNKEY_REVISION,
};
#[cfg(target_os = "macos")]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use artifact_resolution::{
    resolved_mlx_artifact_provenance, resolved_mlx_artifact_tier,
    resolved_mlx_artifact_tier_for_model,
};

#[cfg(native_lane)]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use checkpoint_plan::{
    checkpoint_plan_bespoke_primary_pin, checkpoint_plan_checkpoint_id,
    request_is_checkpoint_plan_backed, CheckpointPlanSelection,
};
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use checkpoint_plan::{
    checkpoint_plan_bespoke_roles, checkpoint_plan_bespoke_tree, CheckpointPlanBespokeRoles,
    CheckpointPlanBespokeTree,
};
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use conditioning::candle_conditioned_edit_work;
#[cfg(native_lane)]
use conditioning::qwen_image_2_1_reference_ids;
#[cfg(native_lane)]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use conditioning::{
    load_reference_alpha, load_reference_image, load_reference_image_with,
    resolve_character_image_likeness_source, resolve_control_identity_source, FlattenPolicy,
    QwenImage21Reference,
};
#[cfg(native_lane)]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use detail::{begin_detail_cancel, run_image_detail_job};

#[cfg(target_os = "macos")]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use flux2::{flux2_edit_engine_id, flux2_edit_uses_provider_memory_safety};

#[cfg(native_lane)]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use geometry::fit_engine_image;

#[cfg(native_lane)]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use instantid::{
    ensure_face_stack_dir, ensure_scrfd_weights, INSTANTID_ARCFACE_FILE, INSTANTID_MLX_REVISION,
    INSTANTID_SCRFD_FILE,
};

#[cfg(target_os = "macos")]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use load_policy::{
    apply_measured_mlx_load_shape, declared_sequential_resident_alternative,
    prepare_mlx_load_policy, release_declared_sequential_for_request,
};
#[cfg(native_lane)]
use load_spec::validate_selected_decoder_request;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use load_spec::{
    apply_declared_candle_image_load_shape, candle_artifact_path_matches,
    candle_certified_hf_artifact_path, candle_certified_load_spec, candle_pinned_hf_artifact_path,
    candle_shared_memory_tier,
};
#[cfg(native_lane)]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use load_spec::{
    attach_manifest_text_encoder, has_authored_text_encoder,
    prepare_manifest_text_encoder_with_file_pins, ManifestTextEncoderAttachedSpec,
};

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use memory::{
    admit_sdxl_bespoke_memory, candle_resolved_tier_key, validate_candle_tier_memory_evidence,
};
#[cfg(target_os = "macos")]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use mlx::ensure_mlx_candidate_provenance;

#[cfg(all(native_lane, any(target_os = "macos", test)))]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use mlx::{choose_mlx_request_tier, MlxTierFit};
#[cfg(all(native_lane, feature = "test-support"))]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use moss::{
    moss_generation_preload_for_test, moss_generation_preload_for_test_with_check,
};
#[cfg(native_lane)]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use pid::{pid_effective_dims, pid_output_tier, PidOutputTier};

#[cfg(target_os = "macos")]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use pulid::is_pulid_flux_model;
#[cfg(native_lane)]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use quantization::resolve_quant;
#[cfg(target_os = "macos")]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use quantization::{fixed_mlx_artifact_quant, mlx_load_quant_for_resolved_artifact};

#[cfg(native_lane)]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use render::LaneRgbaSurface;
#[cfg(all(
    native_lane,
    any(all(not(target_os = "macos"), feature = "backend-candle"), test)
))]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use routing::imported_base_snapshot_companions;
#[cfg(target_os = "macos")]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use routing::mlx_flux_strict_control_engine_id;

#[cfg(target_os = "macos")]
use routing::prepare_image_route;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use routing::{candle_adapter_label, is_candle_engine, prepare_candle_image_route};
#[cfg(native_lane)]
#[allow(unused_imports)]
// Retain the existing crate-visible interface on every original cfg lane.
pub(crate) use sampling::{
    curated_image_menu, emit_load_event, emit_sampling_knob_unsupported, normalize_sampling_knob,
};

#[cfg(all(test, target_os = "macos"))]
pub(crate) use stream::mlx_weights_gap;
#[cfg(native_lane)]
use stream::prepare_image_route_with_progress;

#[cfg(all(test, target_os = "macos"))]
pub(crate) use artifact_resolution::resolved_artifact_provenance_tests;

#[cfg(native_lane)]
mod dispatch;

#[cfg(test)]
mod low_res_share_attachment_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn attach_render_reports_to_share_attaches_low_res_start_without_pag_and_round_trips_png_chunk()
    {
        let facts = WorkflowAssetFacts {
            mode: "text_to_image".to_owned(),
            model: "z_image_turbo".to_owned(),
            prompt: "fox in snow".to_owned(),
            negative_prompt: String::new(),
            seed: 42,
            width: Some(1024),
            height: Some(1024),
        };
        let scrubbed_payload = json!({
            "mode": "text_to_image",
            "model": "z_image_turbo",
            "prompt": "fox in snow",
            "width": 1024,
            "height": 1024,
            "advanced": { "steps": 9, "sampler": "euler" }
        })
        .as_object()
        .cloned()
        .unwrap();
        let mut share =
            embeddable_workflow_share(&facts, &scrubbed_payload).expect("embeddable share");
        assert_eq!(share.schema_version, 1);

        let raw_settings = json!({
            "steps": 9,
            "lowResStart": { "version": 1, "k": 3, "scale": 0.5 }
        })
        .as_object()
        .cloned()
        .unwrap();
        attach_render_reports_to_share(&mut share, Some(&raw_settings));
        assert_eq!(
            share.schema_version,
            sceneworks_core::workflow_share::WORKFLOW_SHARE_SCHEMA_VERSION
        );
        assert_eq!(
            share.advanced.get("lowResStart"),
            Some(&json!({ "version": 1, "k": 3, "scale": 0.5 }))
        );

        let dir = tempfile::tempdir().unwrap();
        let png_path = dir.path().join("attached_low_res.png");
        let image = image::RgbImage::from_pixel(16, 16, image::Rgb([10, 20, 30]));
        write_workflow_chunk(&image, &png_path, Some(&share)).unwrap();
        let read_back = sceneworks_core::workflow_png::read_workflow_chunk_file(&png_path)
            .unwrap()
            .unwrap();
        assert_eq!(
            read_back.schema_version,
            sceneworks_core::workflow_share::WORKFLOW_SHARE_SCHEMA_VERSION
        );
        assert_eq!(
            read_back.advanced.get("lowResStart"),
            Some(&json!({ "version": 1, "k": 3, "scale": 0.5 }))
        );
    }

    #[test]
    fn attach_render_reports_to_share_scrubs_forged_step_cache_report_and_attaches_worker_report() {
        let facts = WorkflowAssetFacts {
            mode: "text_to_image".to_owned(),
            model: "flux2_dev".to_owned(),
            prompt: "mountain lake".to_owned(),
            negative_prompt: String::new(),
            seed: 42,
            width: Some(1024),
            height: Some(1024),
        };
        let forged_payload = json!({
            "mode": "text_to_image",
            "model": "flux2_dev",
            "prompt": "mountain lake",
            "advanced": {
                "steps": 28,
                "stepCache": { "enabled": true, "strategy": "tea_cache", "threshold": 0.15 },
                "stepCacheExecutionReport": {
                    "strategy": "tea_cache",
                    "threshold": 0.15,
                    "skippedSteps": 99,
                    "evaluatedSteps": 1
                }
            }
        })
        .as_object()
        .cloned()
        .unwrap();
        let mut share =
            embeddable_workflow_share(&facts, &forged_payload).expect("embeddable share");
        // Simulate a forged/replayed snake_case entry as well.
        share.advanced.insert(
            sceneworks_core::options::step_cache::STEP_CACHE_REPORT_SNAKE_KEY.to_owned(),
            json!({ "strategy": "tea_cache", "threshold": 0.15, "skippedSteps": 99, "evaluatedSteps": 1 }),
        );

        // When step caching did not run (no fresh worker report in raw_settings), BOTH forged keys
        // must be scrubbed while keeping authored stepCache intact.
        let empty_raw = JsonObject::new();
        attach_render_reports_to_share(&mut share, Some(&empty_raw));
        assert!(share
            .advanced
            .get(sceneworks_core::options::step_cache::STEP_CACHE_REPORT_KEY)
            .is_none());
        assert!(share
            .advanced
            .get(sceneworks_core::options::step_cache::STEP_CACHE_REPORT_SNAKE_KEY)
            .is_none());
        assert!(share.advanced.get("stepCache").is_some());

        // When the worker actually ran step caching, the fresh worker report replaces any prior value.
        let worker_raw = json!({
            "stepCacheExecutionReport": {
                "strategy": "tea_cache",
                "threshold": 0.15,
                "skippedSteps": 7,
                "evaluatedSteps": 21
            }
        })
        .as_object()
        .cloned()
        .unwrap();
        attach_render_reports_to_share(&mut share, Some(&worker_raw));
        assert_eq!(
            share
                .advanced
                .get(sceneworks_core::options::step_cache::STEP_CACHE_REPORT_KEY),
            Some(&json!({
                "strategy": "tea_cache",
                "threshold": 0.15,
                "skippedSteps": 7,
                "evaluatedSteps": 21
            }))
        );
    }
}
