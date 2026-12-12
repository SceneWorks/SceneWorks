#[cfg(not(target_os = "macos"))]
use super::adapters::candle_adapter_resident_bytes;
#[cfg(not(target_os = "macos"))]
use super::adapters::krea_streamed_blocks_adapter_evidence;
#[cfg(not(target_os = "macos"))]
use super::adapters::resolve_adapters;
#[cfg(not(target_os = "macos"))]
use super::artifact_resolution::ensure_ideogram_tier_present;
#[cfg(not(target_os = "macos"))]
use super::artifact_resolution::ensure_krea_dense_base_present;
#[cfg(not(target_os = "macos"))]
use super::artifact_resolution::is_anima_model;
#[cfg(not(target_os = "macos"))]
use super::artifact_resolution::model_repo;
#[cfg(not(target_os = "macos"))]
use super::artifact_resolution::require_krea_w4a8;
#[cfg(not(target_os = "macos"))]
use super::artifact_resolution::resolve_candle_flux1_packed_weights_dir;
#[cfg(not(target_os = "macos"))]
use super::artifact_resolution::resolve_krea_convrot;
#[cfg(not(target_os = "macos"))]
use super::artifact_resolution::resolve_weights_dir;
#[cfg(not(target_os = "macos"))]
use super::attach_prompt_upsampler;
#[cfg(not(target_os = "macos"))]
use super::conditioning::candle_conditioned_edit_work;
#[cfg(not(target_os = "macos"))]
use super::conditioning::guard_qwen_image_2_1_lane_slots;
#[cfg(not(target_os = "macos"))]
use super::conditioning::is_minimax_h3_image_edit;
#[cfg(not(target_os = "macos"))]
use super::conditioning::is_qwen_image_2_1_edit;
#[cfg(not(target_os = "macos"))]
use super::conditioning::is_sensenova_candle_model;
#[cfg(not(target_os = "macos"))]
use super::conditioning::load_reference_image;
#[cfg(not(target_os = "macos"))]
use super::conditioning::resolve_candle_kolors_edit_init;
#[cfg(not(target_os = "macos"))]
use super::conditioning::resolve_character_image_likeness_source;
#[cfg(not(target_os = "macos"))]
use super::conditioning::resolve_ideogram_edit;
#[cfg(not(target_os = "macos"))]
use super::conditioning::resolve_img2img_init_generic;
#[cfg(not(target_os = "macos"))]
use super::conditioning::resolve_minimax_h3_image_edit;
#[cfg(not(target_os = "macos"))]
use super::conditioning::resolve_qwen_image_2_1_edit_images;
#[cfg(not(target_os = "macos"))]
use super::conditioning::resolve_sensenova_candle_edit;
#[cfg(not(target_os = "macos"))]
use super::conditioning::resolve_sensenova_candle_true_cfg;
#[cfg(not(target_os = "macos"))]
use super::conditioning::resolve_text_style_gain;
#[cfg(not(target_os = "macos"))]
use super::conditioning::resolve_zimage_edit_init;
#[cfg(not(target_os = "macos"))]
use super::conditioning::stage_likeness;
#[cfg(not(target_os = "macos"))]
use super::conditioning::uses_generic_img2img;
#[cfg(not(target_os = "macos"))]
use super::events::consume_gen_events_with_disclosure;
#[cfg(not(target_os = "macos"))]
use super::flux3_precision;
#[cfg(not(target_os = "macos"))]
use super::flux3_references;
#[cfg(not(target_os = "macos"))]
use super::geometry::fit_engine_image;
#[cfg(not(target_os = "macos"))]
use super::image_progress;
#[cfg(not(target_os = "macos"))]
use super::lane_controls;
#[cfg(not(target_os = "macos"))]
use super::load_policy::candle_prefix_kv_cache_surcharge;
#[cfg(not(target_os = "macos"))]
use super::load_spec::apply_declared_candle_image_load_shape;
#[cfg(not(target_os = "macos"))]
use super::load_spec::attach_manifest_text_encoder;
#[cfg(not(target_os = "macos"))]
use super::load_spec::attach_required_components;
#[cfg(not(target_os = "macos"))]
use super::load_spec::candle_certified_load_spec;
#[cfg(not(target_os = "macos"))]
use super::load_spec::candle_shared_memory_tier;
#[cfg(not(target_os = "macos"))]
use super::load_spec::krea_w4a8_load_spec;
#[cfg(not(target_os = "macos"))]
use super::load_spec::load_spec;
#[cfg(not(target_os = "macos"))]
use super::load_spec::seal_ideogram_load_spec;
#[cfg(not(target_os = "macos"))]
use super::load_spec::seal_recursive_receipt_load_spec;
#[cfg(not(target_os = "macos"))]
use super::load_spec::seal_sdxl_endpoint_load_spec;
#[cfg(not(target_os = "macos"))]
use super::memory::apply_request_scoped_candle_residency;
#[cfg(not(target_os = "macos"))]
use super::memory::auto_tier_fit_decision;
#[cfg(not(target_os = "macos"))]
use super::memory::auto_tier_streaming_disclosure;
#[cfg(not(target_os = "macos"))]
use super::memory::candle_base_memory_request_mode;
#[cfg(not(target_os = "macos"))]
use super::memory::candle_capability_reject_message;
#[cfg(not(target_os = "macos"))]
use super::memory::candle_quant_for_resolved_tier;
#[cfg(not(target_os = "macos"))]
use super::memory::candle_resolved_tier_key;
#[cfg(not(target_os = "macos"))]
use super::memory::candle_tier_fit;
#[cfg(not(target_os = "macos"))]
use super::memory::candle_tier_fit_after_shared_selection;
#[cfg(not(target_os = "macos"))]
use super::memory::capability_downtier_floor;
#[cfg(not(target_os = "macos"))]
use super::memory::choose_downtier_with_minimums;
#[cfg(not(target_os = "macos"))]
use super::memory::downtier_candidate_tiers;
#[cfg(not(target_os = "macos"))]
use super::memory::flux2_klein_reference_bearing_mode;
#[cfg(not(target_os = "macos"))]
use super::memory::installed_tier_keys;
#[cfg(not(target_os = "macos"))]
use super::memory::krea_evidence_revision;
#[cfg(not(target_os = "macos"))]
use super::memory::krea_runtime_evidence_context;
#[cfg(not(target_os = "macos"))]
use super::memory::krea_turbo_capability_reject_message;
#[cfg(not(target_os = "macos"))]
use super::memory::krea_turbo_memory_route;
#[cfg(not(target_os = "macos"))]
use super::memory::krea_unverified_resident_decision;
#[cfg(not(target_os = "macos"))]
use super::memory::log_krea_turbo_evidence_exclusion;
#[cfg(not(target_os = "macos"))]
use super::memory::optimized_shared_memory_context;
#[cfg(not(target_os = "macos"))]
use super::memory::rejects_unverified_shared_memory_fallback;
#[cfg(not(target_os = "macos"))]
use super::memory::shared_image_reference_count;
#[cfg(not(target_os = "macos"))]
use super::memory::validate_candle_tier_memory_evidence;
#[cfg(not(target_os = "macos"))]
use super::memory::verified_only_memory_family_label;
#[cfg(not(target_os = "macos"))]
use super::memory::vram_reject_tail;
#[cfg(not(target_os = "macos"))]
use super::memory::DowntierPick;
#[cfg(not(target_os = "macos"))]
use super::memory::ResolutionLever;
#[cfg(not(target_os = "macos"))]
use super::memory::TierFit;
#[cfg(not(target_os = "macos"))]
use super::memory::AUTO_TIER_STREAMING_DISCLOSURE_KEY;
#[cfg(not(target_os = "macos"))]
use super::min_quality_floor;
#[cfg(not(target_os = "macos"))]
use super::mlx_model;
#[cfg(all(
    native_lane,
    any(
        all(not(target_os = "macos"), feature = "backend-candle"),
        all(test, target_os = "macos")
    )
))]
use super::moss::generate_moss_stream_with_runtime;
#[cfg(any(
    all(not(target_os = "macos"), feature = "backend-candle"),
    all(test, target_os = "macos")
))]
use super::moss::MossStreamRuntime;
#[cfg(not(target_os = "macos"))]
use super::moss::NativeMossStreamRuntime;
#[cfg(not(target_os = "macos"))]
use super::pid::pid_effective_dims;
#[cfg(not(target_os = "macos"))]
use super::pid::pid_output_tier;
#[cfg(not(target_os = "macos"))]
use super::pid::resolve_pid_weights;
#[cfg(not(target_os = "macos"))]
use super::quantization::resolve_tier_dir;
#[cfg(not(target_os = "macos"))]
use super::render::generate_one_on_surface;
#[cfg(not(target_os = "macos"))]
use super::render::lane_reference_count;
#[cfg(not(target_os = "macos"))]
use super::render::render_hires_multi_pass_on_surface;
#[cfg(not(target_os = "macos"))]
use super::render::render_on_surface;
#[cfg(not(target_os = "macos"))]
use super::render::HiresRefinement;
#[cfg(not(target_os = "macos"))]
use super::render::LaneRgbaSurface;
#[cfg(not(target_os = "macos"))]
use super::render::PreparedRender;
#[cfg(not(target_os = "macos"))]
use super::resolve_seed;
#[cfg(not(target_os = "macos"))]
use super::routing::candle_adapter_label;
#[cfg(not(target_os = "macos"))]
use super::sampling::mlx_raw_settings_for_bundle;
#[cfg(not(target_os = "macos"))]
use super::sampling::normalize_sampling_knob;
#[cfg(not(target_os = "macos"))]
use super::sampling::read_resolved_image_guidance_method;
#[cfg(not(target_os = "macos"))]
use super::sampling::read_resolved_image_sampling_knobs;
#[cfg(not(target_os = "macos"))]
use super::sampling::recover_ideogram_placeholder;
#[cfg(not(target_os = "macos"))]
use super::sampling::resolve_guidance;
#[cfg(not(target_os = "macos"))]
use super::sampling::resolve_negative_prompt;
#[cfg(not(target_os = "macos"))]
use super::sampling::resolve_steps;
#[cfg(not(target_os = "macos"))]
use super::sampling::resolve_true_cfg;
#[cfg(not(target_os = "macos"))]
use super::stream::drive_gen_items_scored_reported;
#[cfg(not(target_os = "macos"))]
use super::stream::drive_native_prompt_batch;
#[cfg(not(target_os = "macos"))]
use super::stream::start_cached_gen_stream_with_request_state_using_prepared;
#[cfg(not(target_os = "macos"))]
use super::stream::PreparedRenderPlans;
#[cfg(not(target_os = "macos"))]
use super::tier_quality_rank;
#[cfg(not(target_os = "macos"))]
use super::zimage_identity_candle_strength;
#[cfg(any(
    all(not(target_os = "macos"), feature = "backend-candle"),
    any(
        all(not(target_os = "macos"), feature = "backend-candle"),
        all(test, target_os = "macos")
    )
))]
use super::Arc;
#[cfg(all(
    native_lane,
    any(
        any(
            all(not(target_os = "macos"), feature = "backend-candle"),
            all(test, target_os = "macos")
        ),
        all(not(target_os = "macos"), feature = "backend-candle")
    )
))]
use super::Generator;
#[cfg(not(target_os = "macos"))]
use super::Image;
#[cfg(any(
    all(not(target_os = "macos"), feature = "backend-candle"),
    any(
        all(not(target_os = "macos"), feature = "backend-candle"),
        all(test, target_os = "macos")
    )
))]
use super::ImagePlan;
#[cfg(not(target_os = "macos"))]
use super::ImageRequest;
#[cfg(all(
    native_lane,
    any(
        any(
            all(not(target_os = "macos"), feature = "backend-candle"),
            all(test, target_os = "macos")
        ),
        all(not(target_os = "macos"), feature = "backend-candle")
    )
))]
use super::LoadSpec;
#[cfg(not(target_os = "macos"))]
use super::Progress;
#[cfg(not(target_os = "macos"))]
use super::PromptEnhance;
#[cfg(not(target_os = "macos"))]
use super::WeightsSource;
#[cfg(not(target_os = "macos"))]
use crate::emit_event;
#[cfg(not(target_os = "macos"))]
use crate::update_job;
#[cfg(any(
    all(not(target_os = "macos"), feature = "backend-candle"),
    any(
        all(not(target_os = "macos"), feature = "backend-candle"),
        all(test, target_os = "macos")
    )
))]
use crate::ApiClient;
#[cfg(any(
    all(not(target_os = "macos"), feature = "backend-candle"),
    any(
        all(not(target_os = "macos"), feature = "backend-candle"),
        all(test, target_os = "macos")
    )
))]
use crate::JobSnapshot;
#[cfg(not(target_os = "macos"))]
use crate::JobStatus;
#[cfg(any(
    all(not(target_os = "macos"), feature = "backend-candle"),
    any(
        all(not(target_os = "macos"), feature = "backend-candle"),
        all(test, target_os = "macos")
    )
))]
use crate::Path;
#[cfg(not(target_os = "macos"))]
use crate::ProgressStage;
#[cfg(any(
    all(not(target_os = "macos"), feature = "backend-candle"),
    any(
        all(not(target_os = "macos"), feature = "backend-candle"),
        all(test, target_os = "macos")
    )
))]
use crate::Settings;
#[cfg(any(
    all(not(target_os = "macos"), feature = "backend-candle"),
    any(
        all(not(target_os = "macos"), feature = "backend-candle"),
        all(test, target_os = "macos")
    )
))]
use crate::Value;
#[cfg(any(
    all(not(target_os = "macos"), feature = "backend-candle"),
    any(
        all(not(target_os = "macos"), feature = "backend-candle"),
        all(test, target_os = "macos")
    )
))]
use crate::WorkerError;
#[cfg(any(
    all(not(target_os = "macos"), feature = "backend-candle"),
    any(
        all(not(target_os = "macos"), feature = "backend-candle"),
        all(test, target_os = "macos")
    )
))]
use crate::WorkerResult;
/// Everything the generic Candle lane conditions one render on, resolved once per job: the
/// single-reference (img2img-init) slot + its strength, the inpaint-mask slot, and the registry
/// editors' ordered `edit_refs` — the candle twin of `resolve_generic_lane_inputs`.
///
/// In-lane edit conditioning (sc-6598 Ideogram / sc-7524 Boogu): resolve the source `Reference`
/// (+ optional `Mask` for Ideogram) + strength once, seed-independent. Both families edit on the
/// SAME engine as their T2I (no separate bespoke stream), so the generic lane resolves the source
/// here. `resolve_ideogram_edit` / `resolve_boogu_edit` return `None` for a non-edit (T2I) job, and
/// each is gated to its family so a stray job reaching this generic lane is untouched. Boogu has no
/// mask (the `boogu_image_edit` descriptor accepts only `Reference`). Other candle edit families
/// (sdxl/flux2/qwen/z-image) have their own bespoke streams (checked before this dispatch).
///
/// Split out of [`generate_candle_stream`] (sc-24110) so the conditioning a job REALLY sends is
/// testable without weights — `generate_one` assembles `build_lane_conditioning` from exactly this
/// tuple.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[allow(clippy::type_complexity)]
pub(super) fn resolve_candle_lane_inputs(
    request: &ImageRequest,
    settings: &Settings,
    project_path: &Path,
    is_ideogram: bool,
) -> WorkerResult<(
    Option<(Image, f32)>,
    Option<Image>,
    Vec<Image>,
    Vec<Option<image::GrayImage>>,
)> {
    let (edit_reference, edit_mask) = if zimage_identity_candle_strength(request).is_some() {
        let reference_id = request
            .reference_asset_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .ok_or_else(|| {
                WorkerError::InvalidPayload(
                    "Z-Image identity requires a referenceAssetId".to_owned(),
                )
            })?;
        let reference = load_reference_image(
            &settings.data_dir,
            &request.project_id,
            reference_id,
            project_path,
        )?;
        let reference =
            fit_engine_image(reference, request.width, request.height, &request.fit_mode)?;
        (
            Some((
                reference,
                zimage_identity_candle_strength(request).expect("checked above"),
            )),
            None,
        )
    } else if is_ideogram {
        match resolve_ideogram_edit(request, settings, project_path)? {
            Some((source, strength, mask)) => (Some((source, strength)), mask),
            None => (None, None),
        }
    } else if matches!(request.model.as_str(), "z_image_turbo" | "z_image_edit") {
        // `z_image_edit` is a catalog alias for the registered Turbo provider. Resolve its source
        // into the generic request so memory admission, lifecycle cleanup, and telemetry stay shared.
        (
            resolve_zimage_edit_init(request, settings, project_path)?,
            None,
        )
    } else if request.model == "kolors" && request.mode == "edit_image" {
        (
            resolve_candle_kolors_edit_init(request, settings, project_path)?,
            None,
        )
    } else {
        (None, None)
    };
    // Ordered edit references and their per-image alpha planes.
    let mut edit_ref_alpha: Vec<Option<image::GrayImage>> = Vec::new();
    let edit_refs: Vec<Image> = if is_qwen_image_2_1_edit(request) {
        // Qwen-Image 2.1 reference / local editing (sc-24110) — the SAME resolver as the MLX lane,
        // because the Candle port registers the same engine id and declares the same
        // `Reference` + `ReferenceRgba` + `MultiReference` conditioning. One request contract, two
        // backends.
        let (images, alpha) = resolve_qwen_image_2_1_edit_images(request, settings, project_path)?;
        edit_ref_alpha = alpha;
        images
    } else if is_minimax_h3_image_edit(request) {
        // MiniMax-H3-Image edit (SW-7101) — the SAME resolver as the MLX lane: one engine id, the
        // same `Reference` + `MultiReference` conditioning on both backends.
        resolve_minimax_h3_image_edit(request, settings, project_path)?
    } else if is_sensenova_candle_model(&request.model)
        && matches!(request.mode.as_str(), "edit_image" | "character_image")
    {
        resolve_sensenova_candle_edit(request, settings, project_path)?
    } else {
        Vec::new()
    };
    // The never-a-Mask / never-a-strength guarantee, on the path that actually runs — the candle
    // twin of the MLX call. `edit_reference` is this lane's single-reference (img2img-init) slot
    // and `edit_mask` its mask slot; both must stay empty for 2.1.
    guard_qwen_image_2_1_lane_slots(request, edit_reference.as_ref(), edit_mask.as_ref())?;
    Ok((edit_reference, edit_mask, edit_refs, edit_ref_alpha))
}

/// Windows/CUDA registry-generator path (sc-3675 SDXL, generalized in sc-5096). This is the Candle
/// sibling of [`generate_stream`], driving the same neutral streaming harness
/// (`start_cached_gen_stream` → `generate_one` → `consume_gen_events`) for base generation and the
/// descriptor-backed reference/edit/identity shapes selected by [`resolve_candle_image_route`].
///
/// Backend-neutral resolution (sc-5096): the per-engine repo / steps / guidance / negative prompt all
/// come from the shared [`mlx_model`] join (`MODEL_TABLE` row + the linked candle descriptor), exactly
/// like the MLX path — so adding a family needs no new dispatch logic, just its provider crate linked.
/// Quant + LoRA/LoKr are **descriptor-gated** (sc-5126): resolved through the same `resolve_quant` /
/// `resolve_adapters` seams as MLX only when the linked Candle descriptor advertises them. Bespoke
/// control/IP/ComfyUI providers divert before this function; unsupported request shapes are refused
/// upstream and remain queued (`image_request_candle_eligible`). Reached only when
/// `backend_candle_enabled` (default off → production routing unchanged until parity).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) async fn generate_candle_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    device_backend: &str,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    generate_candle_stream_using(
        api,
        settings,
        job,
        plan,
        project_path,
        device_backend,
        asset_writes,
        crate::inference_runtime::load,
        Arc::new(NativeMossStreamRuntime),
    )
    .await
}

/// [`generate_candle_stream`] with the generator loader supplied by the caller — the Candle twin of
/// [`generate_stream_using`] (sc-25680): every pre-load decision, the cached load, the per-item drive
/// and `consume_gen_events` are the production code. Private MOSS source, admission and cache
/// dependencies permit CPU lifecycle tests through this dispatcher without a CUDA device.
#[allow(clippy::too_many_arguments)]
#[cfg(any(
    all(not(target_os = "macos"), feature = "backend-candle"),
    all(test, target_os = "macos")
))]
pub(super) async fn generate_candle_stream_using(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    _device_backend: &str,
    asset_writes: &mut Vec<Value>,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    runtime: Arc<dyn MossStreamRuntime>,
) -> WorkerResult<()> {
    if sceneworks_core::moss_image::is_moss(&plan.request.model) {
        return generate_moss_stream_with_runtime(
            api,
            settings,
            job,
            plan,
            project_path,
            asset_writes,
            load_generator,
            runtime,
            "candle",
        )
        .await;
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        generate_candle_registry_stream_using(
            api,
            settings,
            job,
            plan,
            project_path,
            _device_backend,
            asset_writes,
            load_generator,
        )
        .await
    }
    #[cfg(target_os = "macos")]
    {
        Err(WorkerError::Engine(
            "generic Candle registry stream is unavailable on macOS".into(),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
async fn generate_candle_registry_stream_using(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    _device_backend: &str,
    asset_writes: &mut Vec<Value>,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
) -> WorkerResult<()> {
    let flux3_references = flux3_references::resolve_owned_references(
        &plan.request,
        &settings.data_dir,
        project_path,
    )?;
    let flux3_reference_count = flux3_references
        .as_ref()
        .map_or(0, |references| references.conditioning.len());
    let mut resolved_request = plan.request.clone();
    let mut dev_inputs =
        super::conditioning::ideogram46_inputs(settings, job, &resolved_request, project_path)
            .await?;
    if let Some(inputs) = &dev_inputs {
        (resolved_request.width, resolved_request.height) = inputs.geometry.canvas;
    }
    if let Some(references) = &flux3_references {
        (resolved_request.width, resolved_request.height) = references.plan.output.canvas;
        // Only numeric admission geometry is normalized. Preserve the authored UI mode and the
        // original optional-size intent; the memory route alone is derived from the references.
    }
    let flux3_layout =
        flux3_references::resolve_owned_layout(&resolved_request, flux3_references.as_ref())?;
    let request = &resolved_request;

    let adapter_label = candle_adapter_label(&request.model);
    // Join the MODEL_TABLE row with the linked candle descriptor (same resolver the MLX path uses).
    // `None` means the candle provider crate for this id wasn't linked/registered — fail loud rather
    // than silently stubbing.
    let model = mlx_model(&request.model).ok_or_else(|| {
        WorkerError::Engine(format!(
            "candle backend not linked for model {} (no registered generator)",
            request.model
        ))
    })?;
    let engine_id = model.engine_id();
    // Every Klein reference-bearing request belongs to the bespoke Flux2Edit route, which resolves
    // and counts the actual reference set. Reaching the generic registered generator means routing
    // could not prove a usable reference/base; fail closed instead of dropping the reference and
    // silently authorizing the request as text-to-image.
    if engine_id == "flux2_klein_9b" && flux2_klein_reference_bearing_mode(&request.mode) {
        return Err(WorkerError::InvalidPayload(format!(
            "{} {} requires the FLUX.2 reference route and at least one resolvable reference image",
            request.model, request.mode
        )));
    }
    // Report the descriptor's tensor backend ("candle"), not the gpu-id device label
    // (`_device_backend`), on the streamed progress + inference events (sc-3678) — parity with the
    // macOS path's `model.backend()` override, so the worker log + the UI architecture pill clearly
    // attribute the run to Candle.
    let backend = if model.backend().is_empty() {
        "candle"
    } else {
        model.backend()
    };
    let is_ideogram = crate::ideogram_caption::is_ideogram_model(&request.model);
    let is_sana = matches!(engine_id, "sana_1600m" | "sana_sprint_1600m");
    let is_sd35 = crate::candle_memory_strategy::is_sd35(engine_id);
    // Chroma, Ideogram and Kolors are priced from the same exact provider receipts SANA and SD3.5
    // are, so their executed load policy is bound by the same authority (sc-20799). Before this
    // they fell through to `resolve_offload(fit_decision(..))`, a manifest estimate, and an
    // admitted STAGED peak could be executed as a RESIDENT load that the receipt never bounded.
    let receipt_priced_route = crate::candle_memory_strategy::is_receipt_priced(engine_id);
    // Use the same tier resolution as MLX. Fetch the selected Ideogram tier first.
    ensure_ideogram_tier_present(api, settings, job, request).await?;
    // Krea 2 INT8-ConvRot tier (sc-9300, epic 9083): fetch the canonical bf16 base surface on demand
    // (the ConvRot catalog download pulls only the DiT single-file), then resolve the two LoadSpec
    // inputs. `None` = not a ConvRot job (or an artifact still absent) → the normal dense/packed path
    // below. When it resolves, the LoadSpec `weights` becomes the bf16 base DIR and `text_encoder` the
    // ConvRot DiT `File` — the exact shape the candle-gen krea engine's `convrot_selector` expects.
    ensure_krea_dense_base_present(api, settings, job, request).await?;
    let convrot = resolve_krea_convrot(request, settings);
    // Krea 2 W4A8 tier (SW-6135): the same transformer-only shape over the same dense bf16 base, but
    // loaded through the inference native-file route — the W4A8 `.safetensors` is the primary
    // `weights` FILE and the base rides the `base_snapshot` component (see the spec substitution
    // below). Unlike ConvRot, a W4A8 pick that cannot resolve is refused, never rendered at another
    // tier: the tier is a deliberate numeric choice.
    let w4a8 = require_krea_w4a8(request, settings)?;
    // `mut` for the sc-10733 capability downtier below: a DEFAULT job whose resolved tier won't fit the
    // live VRAM budget is re-pointed at the highest installed tier that does, before the spec is built.
    let mut weights_dir = if let Some((base_dir, _)) = convrot.as_ref().or(w4a8.as_ref()) {
        base_dir.clone()
    } else if matches!(request.model.as_str(), "flux_schnell" | "flux_dev") {
        resolve_candle_flux1_packed_weights_dir(request, settings)?.ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "Candle packed FLUX.1 weights snapshot not found for {}",
                request.model
            ))
        })?
    } else {
        resolve_weights_dir(request, settings)?.ok_or_else(|| {
            let repo = model_repo(request, &model);
            WorkerError::InvalidPayload(format!("candle weights snapshot not found for {repo}"))
        })?
    };
    // sc-26241: distilled FLUX 3 selects its package by the request alone — dense bf16 at the
    // snapshot root, a locally converted GGML q4/q8, or the publisher FP8R/NVFP4 at
    // `variants/<tier>` — with the root's bundled encoder/autoencoder as explicit components for
    // every non-dense package. `None` for every other model.
    let flux3_plan = flux3_precision::candle_flux3_plan(
        request,
        settings,
        &weights_dir,
        model.descriptor.capabilities.supported_quants,
    )?;
    if let Some(plan) = flux3_plan.as_ref() {
        weights_dir = plan.weights_dir.clone();
    }

    // Descriptor-derived denoise/guidance surface (distilled families → no guidance/negative; guided
    // families → the scale + negative prompt). Identical to the MLX path; quant + LoRA are omitted.
    let steps = resolve_steps(request, &model);
    let guidance = resolve_guidance(request, &model);
    let mut true_cfg = resolve_true_cfg(request, &model);
    let hires_fix = HiresRefinement::from_request(request, steps, guidance, true_cfg);
    // The same request controls the MLX arm resolves (sc-25681): CFG interval, caption-overflow
    // policy and the CFG-bound negative prompt, each refused before load when the linked engine
    // does not honour it or CFG-off would make it inert. Inert for every model that sends none.
    // Per-generation PiD decode (epic 7840): resolved before `resolve_lane_request_controls_with_pid`
    // so `lowResStart` dimension validation shares the effective PiD activation decision (`SW-7221`).
    let pid_weights = if convrot.is_some() || w4a8.is_some() {
        None
    } else {
        resolve_pid_weights(request, &settings.data_dir, &request.model)?
    };
    let use_pid = pid_weights.is_some();
    let negative_prompt = resolve_negative_prompt(request, &model);
    let mut lane_controls = lane_controls::resolve_lane_request_controls_with_pid(
        request,
        &model.descriptor.capabilities,
        guidance,
        negative_prompt.as_deref(),
        use_pid,
    )?;
    if dev_inputs.is_some() {
        lane_controls.ideogram46_size = Some((plan.request.width, plan.request.height));
    }

    // Flash attention (sc-3674, SW-7276): the UI Advanced toggle sends `advanced.flashAttn` (default
    // on). The shared candle FlashAttention-2 toggle is process-wide and is set ONCE per job, for
    // every candle image/video lane and model family, by `attention_path::apply_image_request` /
    // `apply_video_request` before the route runs (candle-gen routes every model's SDPA through it,
    // so there is no per-family runtime knob and no model that "bakes it in"). Only the value is
    // read here, to decide the SDXL endpoint-measurement path below.
    let flash_attn = request.advanced_bool("flashAttn").unwrap_or(true);

    // Adapters do not participate in tier identity. Quant is resolved only after every possible
    // weights-directory rewrite below, so the final LoadSpec and memory receipt share one tier.
    let adapters = if model.supports_adapters() {
        // Pinned inference applies Krea adapters as additive residuals over ConvRot projections too.
        resolve_adapters(request, settings)?
    } else {
        Vec::new()
    };
    let adapter_count = adapters.len();
    // Each adapter's identity for the image provenance, joined after the render with the engine's
    // own apply report (sc-25681) — the MLX arm's twin.
    let adapter_identities =
        lane_controls::adapter_identities(api, settings, job, request, &adapters).await;

    // Ideogram 4 (epic 4725, sc-6501) is JSON-caption-only: a raw plain-text prompt is out-of-
    // distribution and stochastically renders the "Image blocked by safety filter" placeholder. Wrap a
    // non-caption prompt into a minimal valid caption — the same worker-side guarantee the macOS path
    // applies via `ideogram_caption::ensure_caption_prompt`. No-op (a clone) for every other family.
    // (`is_ideogram` was resolved above with the weights repo.)
    let prompt = if is_ideogram {
        crate::ideogram_caption::ensure_caption_prompt(&request.prompt)
    } else {
        request.prompt.clone()
    };
    let work: Vec<(i64, String)> = if is_sensenova_candle_model(&request.model)
        && matches!(request.mode.as_str(), "edit_image" | "character_image")
    {
        candle_conditioned_edit_work(request)
    } else {
        (0..request.count as usize)
            .map(|index| (resolve_seed(request, index), prompt.clone()))
            .collect()
    };
    let total = work.len();
    // The single-reference + mask slots and the registry editors' ordered `edit_refs`, resolved once
    // — see `resolve_candle_lane_inputs`, which is also what the sc-24110 live-path test drives.
    let (edit_reference, edit_mask, mut edit_refs, edit_ref_alpha) = match &mut dev_inputs {
        Some(inputs) => (None, None, std::mem::take(&mut inputs.images), Vec::new()),
        None => resolve_candle_lane_inputs(request, settings, project_path, is_ideogram)?,
    };
    // The RefMods and composition a MiniMax-H3-Image request conditions on (SW-7367, SW-7368), read
    // and checked against the reference slots the native references leave before anything loads.
    let (ref_mods, ref_mod_workspace_bytes) = crate::ref_mod_conditioning::load_image_ref_mods(
        &settings.data_dir,
        project_path,
        request,
        &edit_refs,
    )?;
    // The S4 four-channel surface (sc-24113): the transparency toggle resolved against the engine's
    // own `supports_alpha_output` (refused by name when it cannot serve it) and assigned onto the
    // request, plus each ordered reference's alpha plane (`edit_ref_alpha`). Default — RGB, no
    // alpha — for every model but Qwen-Image 2.1.
    let rgba_output_channels = crate::qwen_alpha::request_output_channels(
        crate::qwen_alpha::resolve_output_channels_typed(
            &request.model,
            request
                .advanced_bool("transparentBackground")
                .unwrap_or(false),
        )?,
    );
    if is_sensenova_candle_model(&request.model) && !edit_refs.is_empty() {
        true_cfg = Some(resolve_sensenova_candle_true_cfg(request));
    }
    let has_reference = request
        .reference_asset_id
        .as_deref()
        .is_some_and(|id| !id.trim().is_empty());
    // Generic img2img (reference-guided latent-init, sc-10134, epic 8588): a `ui.img2img` model in a
    // NON-edit mode carrying a `referenceAssetId` resolves to the img2img init `(image, advanced.strength)`,
    // threaded to `generate_one` as the single `Conditioning::Reference` the candle engine routes to its
    // img2img entrypoint (VAE-encode the reference → blend at `sigmas[init_time_step]` → denoise; CFG-free
    // for distilled families, two-forward CFG for the base ones like Krea Raw `render_base_img2img`,
    // sc-10226). Model-agnostic here — the candle router gates which ids reach this lane with a reference
    // (`krea_2_turbo`/`krea_2_raw`, SD3.5, SANA base/Sprint, Z-Image, Boogu, Ideogram all wired).
    // Disjoint from the Ideogram `edit_reference` (edit_image vs text_to_image) and the registry
    // editors' `edit_refs` (guarded here so a future overlap never double-drives the single slot).
    let img2img_reference = if edit_reference.is_none()
        && edit_refs.is_empty()
        && uses_generic_img2img(request, has_reference)
    {
        resolve_img2img_init_generic(request, settings, project_path)?
    } else {
        None
    };
    let source_image = if edit_reference.is_none()
        && img2img_reference.is_none()
        && edit_refs.is_empty()
        && !has_reference
    {
        super::conditioning::resolve_ordinary_img2img_source(request, settings, project_path)?
    } else {
        None
    };
    let (img2img_reference, flux_source_image) =
        if super::conditioning::ordinary_img2img_uses_reference_slot(&request.model) {
            (img2img_reference.or(source_image), None)
        } else {
            (img2img_reference, source_image)
        };
    let (width, height) = (request.width, request.height);
    // Per-payload sampler / scheduler / schedule-shift, mirroring the MLX `generate_stream` lane (the
    // 1753 front-half advanced carrier — epic 7114 P5, sc-7127). RealVisXL Lightning (sc-7176) forces the
    // few-step `lightning` id regardless of the payload: candle-gen-sdxl advertises `["ddim", "lightning"]`,
    // so it survives the N3 guard below. Every value is then run through `normalize_sampling_knob` against
    // this family's advertised surface — a name candle doesn't honor (candle adopts the unified framework in
    // P4, so most families advertise only their family default today) is dropped back to the engine default
    // + a `sampling_knob_unsupported` event, never a hard-fail. The curated knobs light up per-family with
    // zero worker change as the candle engines are adopted.
    let (sampler, scheduler, scheduler_shift) = read_resolved_image_sampling_knobs(request);
    let sampler = if request.model == "realvisxl_lightning" {
        Some("lightning".to_owned())
    } else {
        sampler
    };
    let caps = &model.descriptor.capabilities;
    let sampler = normalize_sampling_knob(
        sampler,
        &caps.samplers,
        "sampler",
        &request.model,
        &job.id,
        backend,
    );
    let scheduler = normalize_sampling_knob(
        scheduler,
        &caps.schedulers,
        "scheduler",
        &request.model,
        &job.id,
        backend,
    );
    // Guidance method (epic 7434 P5, sc-7448), N3-guarded against the candle descriptor's advertised set.
    let guidance_method = normalize_sampling_knob(
        read_resolved_image_guidance_method(request),
        &caps.supported_guidance_methods,
        "guidanceMethod",
        &request.model,
        &job.id,
        backend,
    );
    // sc-18474: FLUX.2-dev prompt enhancement is native on Candle too. The request-local report
    // sink below is the proof seam: an enabled request cannot silently run the raw prompt without a
    // typed, honestly persisted fallback. The stale passthrough-only behavior is no longer allowed.
    let enhance = PromptEnhance::from_resolved(request)?;
    // Record the effective CFG knob (guidance for guided families, else true_cfg) + quant bits in the
    // recipe, so a Lens asset's sidecar reflects the Q4/Q8 it ran at (parity with the MLX path). The
    // recorded repo is the resolved model repo (the MLX turnkey the candle lane now packed-loads from,
    // sc-9092) — the same `model_repo` the MLX path records.
    let repo = model_repo(request, &model);
    // A native prompt batch (sc-25681): ONE engine call over `prompts × count` images, refused
    // before load when the linked engine cannot render it or a per-image lane feature is in use.
    let native_batch = lane_controls::resolve_native_prompt_batch(
        request,
        &model.descriptor.capabilities,
        &[
            ("hires fix", hires_fix.is_some()),
            (
                "a reference image",
                edit_reference.is_some()
                    || img2img_reference.is_some()
                    || !edit_refs.is_empty()
                    || edit_mask.is_some(),
            ),
            ("prompt enhancement", enhance.enabled),
        ],
    )?;
    // The batch renders every image in one call: the stream reports all of them.
    let total = native_batch
        .as_ref()
        .map_or(total, |batch| batch.images() as usize);
    // PiD output tier (sc-10054): 2K caps the effective base so PiD's fixed 4× lands on ~2048 (default
    // 4K/native leaves the requested dims untouched). Rebind before `generate_one`.
    let (width, height) = pid_effective_dims(width, height, use_pid, pid_output_tier(request));
    // Admission describes the heaviest pass. Hires fix renders the first pass at `width`/`height`
    // and the refinement at the refinement target dimensions, so every memory fit and request scope
    // must use the latter. `render_hires_multi_pass_on_surface` derives a base-pass scope from this
    // final-pass identity.
    let (memory_width, memory_height) =
        hires_fix.map_or((width, height), |hires| (hires.width(), hires.height()));
    // Krea "text style" tap-reweight gain — see `resolve_text_style_gain` (sc-11878, gate fixed sc-12008).
    let text_style_gain = resolve_text_style_gain(request);
    // VRAM fit-gate (epic 10765, sc-10766 Phase 0 + sc-10821 Phase 1b + sc-10856): when the selected
    // tier's predicted resident peak won't fit the card, either RUN SEQUENTIALLY (a provider that
    // supports sequential component residency — the candle FLUX lane, sc-10769 — drops the text encoders
    // before the DiT so peak = DiT+VAE, not TE+DiT+VAE) or, for a family that has not wired it, reject-
    // before-OOM with an actionable message. sc-10856 adds a second stage on the sequential path: when
    // the tier's MEASURED sequential peak (`candle.sequentialPeakGb`) is known and STILL won't fit, reject
    // instead of running into a reactive OOM. Honors `SCENEWORKS_CUDA_VRAM_CAP_GB` to emulate a small
    // card. Unmeasured models (no `candle` block) and non-NVIDIA hosts yield `Unknown` → never block.
    //
    // sc-25684: a resident restoration transform (the Iris `upscaler/` task, sc-25683) is evicted by
    // the generator cache's load anyway — evict it BEFORE probing, so its VRAM is not counted as
    // occupied and a generation that fits once it is gone is not refused or demoted to staging
    // (the reclaimable credit below covers only a resident GENERATOR). A no-op when none is loaded.
    if crate::transform_cache::evict_resident_transform().await? {
        tracing::info!(
            event = "candle_generation_evicted_resident_transform",
            job_id = %job.id,
            model = %request.model,
        );
    }
    // Read the resident provider's retained warm set BEFORE the device: the cache query may wait
    // behind a render, and a later free reading can only show more of that set released.
    let retained_gb = match crate::generator_cache::cached_generator_retained_bytes().await {
        Ok(bytes) => bytes.map_or(0.0, |bytes| bytes as f64 / crate::fit_gate::BYTES_PER_GIB),
        Err(error) => {
            tracing::warn!(%error, "could not read the resident generator's warm set; crediting none");
            0.0
        }
    };
    let raw_budget = crate::admission::budget::probe_candle_vram_budget(&settings.gpu_id)
        .await
        .ok();
    // sc-11023: the single-slot generator cache evicts its current occupant BEFORE the incoming load.
    // This gate reads `free` while that occupant is still resident (so raw `free` still counts the model
    // it is about to replace); crediting the reclaimable pool predicts the `free` the imminent evict will
    // PRODUCE. That prediction is right whether evicting returns the VRAM to the driver (GPU-measured
    // sc-13960: a full generator drop frees most of it back, `nvidia-smi` free RISES) or a within-device
    // component free keeps it pooled in-process. So budget against `free + reclaimable` (capped to total),
    // else a warm/swap re-gate falsely rejects a load that will actually fit (the "even with sequential
    // residency" 2nd-run reject a resident bf16 tier hits on the next generation).
    //
    // A resident provider's warm set (MiniMax-H3 image or video on CUDA,
    // `Generator::retained_weight_bytes`) is credited the same way: a different-key load evicts it,
    // and a warm hit's provider keeps it only after checking that its own warm estimate fits. Credit
    // the larger of the two, since both describe the resident occupant.
    let reclaimable_gb = crate::vram_gate::reclaimable_pool_gb(&settings.gpu_id).max(
        crate::vram_gate::retained_credit_gb(raw_budget, retained_gb),
    );
    let budget =
        raw_budget.map(|budget| crate::vram_gate::with_reclaimable(budget, reclaimable_gb));
    // sc-22664: the shared ladder's operational reserve is derived from the RAW probe, never from
    // the reclaimable-credited `budget` above — the credit predicts the free the imminent evict
    // will produce, so on a warm run `total − free` of the credited budget reads the card as
    // nearly idle and the reserve would collapse to the bare margin (`vram_gate::ladder_reserve_gb`).
    let shared_reserve_gb = raw_budget.map_or(0.0, crate::vram_gate::ladder_reserve_gb);
    // sc-12090: budget + name the tier the disk-probing resolver ACTUALLY landed on (`weights_dir`),
    // not a manifest re-derivation that ignores what's installed. `requested_tier_key` re-derived from
    // `mlx.quantize` with no disk check, so a q4-only install was budgeted (and rejected) against a q8
    // the user never downloaded. Read the resolved on-disk tier instead — one value, both named and
    // budgeted. ConvRot loads an int8 DiT over the bf16 base surface (its footprint is neither the bf16
    // nor the q8 tier), and a `modelPath`/flat root has no recognizable tier basename — fall back to the
    // manifest key there, preserving today's behavior.
    //
    // sc-11042: the NVFP4 tier composes with the sc-12090 disk probe rather than bypassing it.
    // `tier_key_from_resolved_dir` only recognizes the bits-based basenames (bf16/q8/q4), so a resolved
    // `nvfp4/` dir yields `None` and falls through to `requested_tier_key`, whose `nvfp4` short-circuit
    // names the tier by IDENTITY (never by bits — `Quant::Nvfp4.bits()` is 4, which would alias q4).
    // `nvfp4_selected` reads that same resolved `weights_dir`, so a `quantTier: "nvfp4"` label that fell
    // back to another tier's dir is sized/named as the tier that will actually load, not as nvfp4.
    // sc-12425: a resolved ConvRot load is named by its tier IDENTITY (see [`gate_tier_key`]) — it used
    // to be handed to the bits-derived `requested_tier_key`, which aliased it to q8 and under-gated it.
    // The comment above already knew "its footprint is neither the bf16 nor the q8 tier"; now the gate
    // acts on it. Extracted so that mapping has a unit test; this fn cannot be exercised from one.
    // SW-6135: a W4A8 request is named by its tier identity too (`gate_tier_key_resolved`).
    let mut tier = candle_resolved_tier_key(request, &weights_dir, convrot.is_some());
    if matches!(engine_id, "sana_1600m" | "sana_sprint_1600m") {
        tier = "bf16";
    }
    // FLUX 3's tier is the request-named package identity: neither the snapshot basename nor the
    // bits-ladder `q8` default the generic key derives for an unrecognized directory.
    if let Some(plan) = flux3_plan.as_ref() {
        tier = plan.tier.key();
    }
    if request.model == sceneworks_core::image_request::ideogram46::ID {
        tier = super::ideogram46::tier(request)?;
    }
    validate_candle_tier_memory_evidence(&request.model, &request.model_manifest_entry, tier)?;
    let requested_tier = tier;
    // sc-12130: derive Candle residency support from the provider's weights-free descriptor instead of
    // maintaining a second engine-id allowlist in the worker. The capability bit is the provider's
    // contract that every request shape accepted by this id honors Sequential. Bespoke edit/control,
    // ComfyUI, and strict-control routes are diverted by `resolve_candle_image_route` before this gate;
    // generic txt2img/img2img reaches this point and uses the same registry-derived signal for both the
    // capability downtier and the resident/sequential decision.
    let sequential_capable = crate::mlx_fit_gate::engine_supports_sequential(engine_id);
    // SC-15117: the deeper, request-scoped Krea Turbo ladder is intentionally limited to the stock
    // ordinary single-pass txt2img route implemented by candle-gen-krea. Reference/edit/hires/PiD/
    // ConvRot surfaces keep their established paths. Hires is deliberately excluded: its refinement
    // is img2img, which the Krea request scope does not implement. Adapter jobs have no calibrated
    // evidence cells and therefore fail closed to resident-or-reject; evidence from ordinary
    // text-to-image never transfers to them.
    let krea_turbo_ladder = krea_turbo_memory_route(
        engine_id,
        convrot.is_some() || w4a8.is_some(),
        edit_reference.is_some(),
        img2img_reference.is_some(),
        !edit_refs.is_empty(),
        edit_mask.is_some(),
        hires_fix.is_some(),
        use_pid,
    );
    let (krea_allow_streamed_blocks, krea_adapter_bytes) =
        krea_streamed_blocks_adapter_evidence(&adapters);
    let candle_allow_streamed_blocks =
        w4a8.is_none() && (!engine_id.starts_with("krea_2_") || krea_allow_streamed_blocks);
    let candle_allowed_strategies =
        crate::admission::image::AllowedMemoryStrategies::for_candle_image(
            sequential_capable,
            candle_allow_streamed_blocks,
        );
    if adapter_count > 0 && krea_adapter_bytes.is_none() {
        return Err(WorkerError::InvalidPayload(format!(
            "{} includes {adapter_count} adapter(s), but their resident bytes are unavailable; \
             refusing an unbounded Candle request",
            request.model
        )));
    }
    let adapter_source_bytes = krea_adapter_bytes.unwrap_or(0);
    let pag_workspace_bytes = crate::execution_planner::hires_pag_workspace_bytes(
        width,
        height,
        steps,
        hires_fix.map(|hires| (hires.width(), hires.height(), hires.steps)),
        native_batch
            .as_ref()
            .map_or(1, lane_controls::NativePromptBatch::images),
        model.descriptor.capabilities.pag.as_ref(),
        lane_controls.pag.as_ref(),
    )
    .saturating_add(crate::execution_planner::request_hires_nag_workspace_bytes(
        request,
        width,
        height,
        hires_fix.map(|h| (h.width(), h.height())),
        native_batch
            .as_ref()
            .map_or(1, lane_controls::NativePromptBatch::images),
    ))
    .saturating_add(ref_mod_workspace_bytes)
    .saturating_add({
        let native_batch_images = native_batch
            .as_ref()
            .map_or(1, lane_controls::NativePromptBatch::images);
        let low_res_workspace_bytes =
            crate::execution_planner::low_res_start_workspace_bytes_with_source(
                engine_id,
                flux_source_image
                    .as_ref()
                    .or(img2img_reference.as_ref())
                    .map(|(img, _)| (img.width, img.height)),
                width,
                height,
                native_batch_images,
                steps,
                lane_controls.low_res_start.as_ref(),
            )?;
        if let Some(hires) =
            hires_fix.filter(|_| super::render::is_eng2_preload_planned_engine(engine_id))
        {
            let mut pass0_reference_canvases = Vec::new();
            if let Some((img, _)) = flux_source_image
                .as_ref()
                .or(edit_reference.as_ref())
                .or(img2img_reference.as_ref())
            {
                pass0_reference_canvases.push((img.width, img.height));
            }
            pass0_reference_canvases.extend(edit_refs.iter().map(|img| (img.width, img.height)));
            if let Some(references) = flux3_references.as_ref() {
                pass0_reference_canvases.extend(references.conditioning.iter().filter_map(|c| {
                    match c {
                        gen_core::Conditioning::Reference { image, .. } => {
                            Some((image.width, image.height))
                        }
                        gen_core::Conditioning::ReferenceRgba { image, .. } => {
                            Some((image.width, image.height))
                        }
                        _ => None,
                    }
                }));
            }
            let enhance_workspace_bytes = if enhance.enabled {
                128 * 1024 * 1024
            } else {
                0
            };
            crate::execution_planner::price_eng2_hires_fix_request_live_set_plan(
                engine_id,
                gen_core::MemoryBudgetDomain::DeviceVram,
                width,
                height,
                steps,
                hires.width(),
                hires.height(),
                hires.steps,
                native_batch_images,
                &pass0_reference_canvases,
                lane_controls.low_res_start.as_ref(),
                enhance.enabled,
                use_pid,
                0,
                0,
                0,
                0,
                enhance_workspace_bytes,
                0,
                0,
                0,
                0,
            )?
            .incremental_workspace_bytes_over_pass1_baseline(
                enhance_workspace_bytes,
                low_res_workspace_bytes,
            )
        } else {
            low_res_workspace_bytes
        }
    });
    // Ordinary SDXL reaches a request-scoped provider contract whose staging support is narrower
    // than the descriptor shared with its bespoke surfaces. Price each installed candidate with
    // that contract before the resident-only capability clamp can reject it. Other SDXL surfaces
    // retain their existing gates; no descriptor capability is broadened here.
    let sdxl_request_tier_admission = engine_id == "sdxl"
        && request.model == "sdxl"
        && matches!(request.mode.as_str(), "image_generation" | "text_to_image")
        && edit_reference.is_none()
        && img2img_reference.is_none()
        && edit_refs.is_empty()
        && edit_mask.is_none()
        && hires_fix.is_none()
        && !use_pid
        && native_batch.is_none();
    let sdxl_endpoints = if sdxl_request_tier_admission
        && request.count == 1
        && adapter_count == 0
        && flash_attn
        && lane_controls.cfg_interval.is_none()
        && guidance_method.is_none()
        && scheduler.is_none()
        && scheduler_shift.is_none()
    {
        sceneworks_core::memory_anchor::sdxl_cuda_memory_endpoints::packaged_sdxl_cuda_memory_endpoints()
            .filter(|endpoints| {
                endpoints.settings.get("steps").and_then(Value::as_u64) == Some(u64::from(steps))
                    && endpoints.settings.get("guidance").and_then(Value::as_f64)
                        == guidance.map(f64::from)
                    && endpoints.settings.get("flashAttn").and_then(Value::as_bool) == Some(true)
                    && sampler.as_deref().is_none_or(|sampler| {
                        endpoints.resolved_defaults.get("sampler").and_then(Value::as_str)
                            == Some(sampler)
                    })
            })
    } else {
        None
    };
    // sc-10733 capability downtier: for a DEFAULT job (no explicit per-(screen,model) pick, and not the
    // bespoke ConvRot tier), if the resolved tier won't fit the live budget, step DOWN to the highest
    // installed tier that does — floored at the per-model quality floor — rejecting only when nothing
    // >= floor fits. An explicit pick (`mlxQuantizeExplicit`) is HONORED: it skips the downtier and runs
    // the plain gate below (fits → run; too big → reject-before-OOM), never silently downtiered (#7).
    //
    // sc-11042 (epic 11037 SC#5): a selected NVFP4 tier is never downtiered either, and does not rely on
    // `mlxQuantizeExplicit` to escape — the web omits that flag for nvfp4 (it rides inside the
    // `tierQuantize(quantTier) !== null` bits branch, and nvfp4 has no honest `mlxQuantize` integer).
    // Instead NVFP4 is unrankable ON PURPOSE: `tier_quality_rank("nvfp4")` is 0 because nvfp4 is a
    // distinct numeric regime, not a rung on the bf16/q8/q4 fidelity ladder, so
    // `downtier_candidate_tiers` yields NO candidates in `[floor, nvfp4]` and `choose_downtier` returns
    // `Keep`. Downtiering NVFP4 to q4/q8 would silently swap the numerics of an explicitly-picked tier —
    // exactly the creative-choice violation SC#5 forbids. Pinned by
    // `nvfp4_tier_is_never_downtiered_by_the_capability_clamp`.
    let explicit_pick = request.model == sceneworks_core::image_request::ideogram46::ID
        || candle_resolved_tier_pick_is_exact(request);
    // FLUX 3's package is request-named and is gated as named: rejected before load if it does
    // not fit, never downtiered to a package the request did not choose.
    if convrot.is_none() && w4a8.is_none() && !explicit_pick && flux3_plan.is_none() {
        let floor = capability_downtier_floor(krea_turbo_ladder, tier, min_quality_floor(request));
        let candidates: Vec<(&'static str, TierFit)> =
            downtier_candidate_tiers(request, settings, tier, floor)
                .into_iter()
                .map(|candidate| -> WorkerResult<_> {
                    let candidate_adapter_bytes =
                        candle_adapter_resident_bytes(engine_id, candidate, adapter_source_bytes);
                    let fit = if sdxl_request_tier_admission {
                        let legacy = candle_tier_fit(
                            &request.model_manifest_entry,
                            candidate,
                            budget,
                            sequential_capable,
                            candidate_adapter_bytes,
                        );
                        let selected = if let Some(dir) =
                            resolve_tier_dir(request, settings, candidate)
                        {
                            let (candidate_quant, _) = candle_quant_for_resolved_tier(
                                request,
                                candidate,
                                &dir,
                                model.supports_quant(),
                                false,
                            );
                            let spec = load_spec(dir, candidate_quant, adapters.clone(), None)
                                .with_resolved_route(request.model.clone());
                            let spec = attach_required_components(
                                spec,
                                engine_id,
                                &request.model_manifest_entry,
                                settings,
                            )?;
                            let spec =
                                attach_manifest_text_encoder(spec, engine_id, request, settings)?
                                    .into_load_spec();
                            let mut spec = apply_declared_candle_image_load_shape(
                                engine_id,
                                Some(candidate),
                                &request.mode,
                                &request.model_manifest_entry,
                                spec,
                                false,
                            );
                            let certified = candle_certified_load_spec(
                                engine_id,
                                settings,
                                &spec,
                                &request.model_manifest_entry,
                                candidate,
                            );
                            let candidate_endpoints = match sdxl_endpoints {
                                Some(endpoints) if certified && candidate == "q4" => {
                                    seal_sdxl_endpoint_load_spec(
                                        &mut spec,
                                        &endpoints.artifact.files,
                                    )?
                                    .then_some(endpoints)
                                }
                                _ => None,
                            };
                            let overlay_bytes = candidate_adapter_bytes.saturating_add(
                                lane_controls::declared_activation_overlay_bytes(
                                    request,
                                    None,
                                    memory_width,
                                    memory_height,
                                )?,
                            );
                            crate::candle_memory_strategy::evaluate_shared_image_priced_and_pag(
                                engine_id,
                                &request.model,
                                &spec,
                                certified,
                                &request.model_manifest_entry,
                                candidate,
                                &request.mode,
                                (adapter_count > 0).then_some("lora"),
                                gen_core::MemoryGeometry {
                                    width: memory_width,
                                    height: memory_height,
                                    batch: 1,
                                    frames: 1,
                                    reference_count: 0,
                                },
                                false,
                                false,
                                false,
                                false,
                                budget,
                                shared_reserve_gb,
                                crate::vram_gate::predicted_peak_gb_with_adapter_bytes(
                                    &request.model_manifest_entry,
                                    candidate,
                                    overlay_bytes.saturating_add(pag_workspace_bytes),
                                ),
                                overlay_bytes,
                                if reclaimable_gb > 0.0 {
                                    gen_core::MemoryCacheState::Warm
                                } else {
                                    gen_core::MemoryCacheState::Cold
                                },
                                None,
                                pag_workspace_bytes,
                                candidate_endpoints,
                            )?
                        } else {
                            None
                        };
                        candle_tier_fit_after_shared_selection(legacy, selected.as_ref())
                    } else if krea_turbo_ladder && adapter_count == 0 {
                        let candidate_runtime = resolve_tier_dir(request, settings, candidate)
                            .and_then(|dir| {
                                krea_runtime_evidence_context(request, settings, candidate, &dir)
                            });
                        match crate::vram_gate::krea_turbo_fit_with_runtime_and_pag(
                            &request.model_manifest_entry,
                            candidate,
                            memory_width,
                            memory_height,
                            budget,
                            shared_reserve_gb,
                            krea_allow_streamed_blocks,
                            candidate_runtime.as_ref(),
                            pag_workspace_bytes,
                        ) {
                            Some(
                                crate::vram_gate::KreaTurboFit::Resident { .. }
                                | crate::vram_gate::KreaTurboFit::Fits { .. },
                            ) => TierFit::Fits,
                            Some(crate::vram_gate::KreaTurboFit::Reject { needed_gb, .. }) => {
                                TierFit::TooBig {
                                    needed_gb,
                                    available_gb: budget.map_or(0.0, |budget| budget.free_gb),
                                }
                            }
                            Some(crate::vram_gate::KreaTurboFit::Unverified { reason }) => {
                                log_krea_turbo_evidence_exclusion(
                                    &request.model,
                                    candidate,
                                    width,
                                    height,
                                    "capability_downtier",
                                    Some(reason),
                                );
                                candle_tier_fit(
                                    &request.model_manifest_entry,
                                    candidate,
                                    budget,
                                    false,
                                    candidate_adapter_bytes.saturating_add(pag_workspace_bytes),
                                )
                            }
                            None => {
                                log_krea_turbo_evidence_exclusion(
                                    &request.model,
                                    candidate,
                                    width,
                                    height,
                                    "capability_downtier",
                                    None,
                                );
                                candle_tier_fit(
                                    &request.model_manifest_entry,
                                    candidate,
                                    budget,
                                    false,
                                    candidate_adapter_bytes.saturating_add(pag_workspace_bytes),
                                )
                            }
                        }
                    } else {
                        candle_tier_fit(
                            &request.model_manifest_entry,
                            candidate,
                            budget,
                            sequential_capable,
                            candidate_adapter_bytes.saturating_add(pag_workspace_bytes),
                        )
                    };
                    Ok((candidate, fit))
                })
                .collect::<WorkerResult<_>>()?;
        let downtier_reference_count = shared_image_reference_count(
            edit_refs.len(),
            edit_reference.is_some() || img2img_reference.is_some(),
            edit_mask.is_some(),
            hires_fix.is_some(),
        );
        let downtier_batch = native_batch
            .as_ref()
            .map_or(1, lane_controls::NativePromptBatch::images);
        let downtier_mode = candle_base_memory_request_mode(engine_id, &request.mode);
        let downtier_exact_replay = request.exact_replay_memory_pin().is_some();
        let tier_minimums: Vec<(&'static str, Option<u64>)> = candidates
            .iter()
            .map(|(candidate, _)| {
                let candidate_overlay_bytes =
                    candle_adapter_resident_bytes(engine_id, candidate, adapter_source_bytes)
                        .saturating_add(pag_workspace_bytes);
                let min_bytes = crate::admission::image::image_cell_minimum_for_manifest(
                    &request.model,
                    &request.model_manifest_entry,
                    "candle",
                    candidate,
                    memory_width,
                    memory_height,
                    downtier_batch,
                    downtier_reference_count,
                    candidate_overlay_bytes,
                    downtier_mode,
                    downtier_exact_replay,
                )
                .filter(|m| candle_allowed_strategies.allows_minimum(m))
                .map(|m| m.minimum_bytes);
                (*candidate, min_bytes)
            })
            .collect();
        let downtier_live_budget_bytes = budget.map(|b| {
            let free_b = crate::admission::budget::gib_to_bytes_rounded(b.free_gb);
            let reserve_b = crate::admission::budget::gib_to_bytes_rounded(shared_reserve_gb);
            free_b.saturating_sub(reserve_b)
        });
        match choose_downtier_with_minimums(
            tier,
            &candidates,
            &tier_minimums,
            downtier_live_budget_bytes,
        ) {
            DowntierPick::Keep => {}
            DowntierPick::Downtier(chosen) => {
                // The chosen tier came from `downtier_candidate_tiers`, so re-resolving its dir yields
                // Some; fall through defensively rather than unwrap-panic if it somehow doesn't.
                if let Some(dir) = resolve_tier_dir(request, settings, chosen) {
                    tracing::warn!(
                        model = %request.model,
                        from = %tier,
                        to = %chosen,
                        "candle VRAM fit-gate: default tier won't fit — downtiering to the highest \
                         installed tier that does (capability clamp, sc-10733)"
                    );
                    weights_dir = dir;
                    tier = chosen;
                }
            }
            DowntierPick::Reject {
                tier: smallest,
                needed_gb,
                available_gb,
            } => {
                if krea_turbo_ladder && adapter_count == 0 {
                    let smallest_runtime =
                        resolve_tier_dir(request, settings, smallest).and_then(|dir| {
                            krea_runtime_evidence_context(request, settings, smallest, &dir)
                        });
                    let lower_resolution = crate::vram_gate::krea_turbo_smaller_fit_with_runtime(
                        &request.model_manifest_entry,
                        smallest,
                        memory_width,
                        memory_height,
                        budget,
                        shared_reserve_gb,
                        krea_allow_streamed_blocks,
                        smallest_runtime.as_ref(),
                    );
                    let installed_smaller: Vec<&'static str> =
                        installed_tier_keys(request, settings)
                            .into_iter()
                            .filter(|candidate| {
                                let candidate_runtime = resolve_tier_dir(
                                    request, settings, candidate,
                                )
                                .and_then(|dir| {
                                    krea_runtime_evidence_context(
                                        request, settings, candidate, &dir,
                                    )
                                });
                                tier_quality_rank(candidate) < tier_quality_rank(smallest)
                                    && matches!(
                                        crate::vram_gate::krea_turbo_fit_with_runtime_and_pag(
                                            &request.model_manifest_entry,
                                            candidate,
                                            memory_width,
                                            memory_height,
                                            budget,
                                            shared_reserve_gb,
                                            krea_allow_streamed_blocks,
                                            candidate_runtime.as_ref(),
                                            pag_workspace_bytes,
                                        ),
                                        Some(
                                            crate::vram_gate::KreaTurboFit::Resident { .. }
                                                | crate::vram_gate::KreaTurboFit::Fits { .. }
                                        )
                                    )
                            })
                            .collect();
                    return Err(crate::admission::memory_refusal_gb(
                        crate::admission::BudgetDomain::DeviceVram,
                        "capability",
                        needed_gb,
                        available_gb,
                        krea_turbo_capability_reject_message(
                            &request.model,
                            smallest,
                            needed_gb,
                            available_gb,
                            &settings.gpu_id,
                            lower_resolution,
                            &installed_smaller,
                        ),
                    ));
                }
                return Err(crate::admission::memory_refusal_gb(
                    crate::admission::BudgetDomain::DeviceVram,
                    "capability",
                    needed_gb,
                    available_gb,
                    candle_capability_reject_message(
                        &request.model,
                        smallest,
                        needed_gb,
                        available_gb,
                        &settings.gpu_id,
                        // The SDXL admission path scores each candidate through the shared
                        // selector, which prices the request geometry: a smaller output can
                        // bring it inside what the measured endpoints cover.
                        ResolutionLever::for_selector(sdxl_request_tier_admission),
                    ),
                ));
            }
        }
    }
    // Reconcile only after the capability clamp has made its final directory/tier decision. The
    // resolved artifact drives recipe bits, MemoryNumericTier, active component floors, and the
    // provider begin-request check. `LoadSpec.quantize` remains descriptor-governed: in particular,
    // FLUX.1 packed-detects q4/q8 and therefore receives `None` while its receipt keeps the tier bits.
    let (quant, quant_bits) = match flux3_plan.as_ref() {
        // FP8R/NVFP4 are tier identities with no honest bit count on the q4/q8 ladder, so the
        // recipe's `mlxQuantize` bits stay empty and the load quant alone carries the format.
        Some(plan) => plan.quant_and_bits(),
        None if request.model == sceneworks_core::image_request::ideogram46::ID
            && matches!(tier, "fp8" | "nf4" | "int8-convrot") =>
        {
            (None, None)
        }
        None => candle_quant_for_resolved_tier(
            request,
            tier,
            &weights_dir,
            model.supports_quant(),
            convrot.is_some() || w4a8.is_some() || is_anima_model(&request.model),
        ),
    };
    let mut raw_settings = mlx_raw_settings_for_bundle(
        request,
        Some(&weights_dir),
        &repo,
        steps,
        quant_bits,
        guidance.or(true_cfg),
    );
    lane_controls::record_effective_h3_image_sampler(&mut raw_settings, &lane_controls);
    // The declared pixel-space activations beyond the one 1024² image the floors carry — a native
    // prompt batch's extra images (sc-25681) and an output above 1024² (sc-25684) — ride every
    // resident/sequential prediction below exactly like resident adapter bytes do:
    // `candle.imageActivationGbPerMegapixel × (images × max(1, MP) − 1)`. Zero otherwise.
    let batch_overlay_bytes = lane_controls::declared_activation_overlay_bytes(
        request,
        native_batch.as_ref(),
        memory_width,
        memory_height,
    )?;
    let source_activation_bytes = crate::vram_gate::flux3_source_activation_allowance_bytes(
        engine_id,
        memory_width,
        memory_height,
    );
    let adapter_resident_bytes =
        candle_adapter_resident_bytes(engine_id, tier, adapter_source_bytes)
            .saturating_add(batch_overlay_bytes)
            .saturating_add(source_activation_bytes);
    let selector_resident_needed = crate::vram_gate::predicted_peak_gb_with_adapter_bytes(
        &request.model_manifest_entry,
        tier,
        adapter_resident_bytes,
    );
    let legacy_gate_overlay_bytes = adapter_resident_bytes.saturating_add(pag_workspace_bytes);
    let needed = crate::vram_gate::predicted_peak_gb_with_adapter_bytes(
        &request.model_manifest_entry,
        tier,
        legacy_gate_overlay_bytes,
    );
    // Chroma's selector prices the exact provider receipt after the load spec is sealed. Passing
    // generic source-file adapter bytes here would double-charge adapters, omit PiD's materialized
    // student/Gemma footprint, and let the public `lora` cell stand in for load identity. Other
    // providers retain their established source-byte accounting.
    let provider_receipt_priced = matches!(
        engine_id,
        "flux3_klein"
            | "flux3_klein_base"
            | "chroma1_hd"
            | "chroma1_base"
            | "chroma1_flash"
            | "ideogram_4"
            | "ideogram_4_turbo"
            | "sana_1600m"
            | "sana_sprint_1600m"
            | "sd3_5_large"
            | "sd3_5_large_turbo"
            | "sd3_5_medium"
    );
    let shared_predicted_peak_gb = if provider_receipt_priced {
        let base = crate::vram_gate::predicted_peak_gb(&request.model_manifest_entry, tier);
        if matches!(engine_id, "flux3_klein" | "flux3_klein_base") {
            // Provider receipts replace only adapter/PUP weights. Keep source-derived activation
            // work exactly once in the base peak; never re-label it as adapter residency.
            base.map(|peak| {
                peak + batch_overlay_bytes.saturating_add(source_activation_bytes) as f64
                    / 1_073_741_824.0
            })
        } else {
            base
        }
    } else {
        selector_resident_needed
    };
    let shared_runtime_overlay_bytes = if provider_receipt_priced {
        0
    } else {
        adapter_resident_bytes
    };
    let krea_runtime_context = krea_turbo_ladder
        .then(|| krea_runtime_evidence_context(request, settings, tier, &weights_dir))
        .flatten();
    // sc-12090 AC#4/#5: the reject suggestions name only tiers actually INSTALLED and lower-fidelity than
    // the one being rejected — never the rejected tier, never the picker (hidden when ≤1 tier installed).
    // Reached only on the explicit-pick / ConvRot reject below (the downtier path already rejected above
    // when nothing smaller fits), where suggesting a smaller installed tier the user could pick is apt.
    let mut generation_memory: Option<gen_core::GenerationMemory> = None;
    let mut hires_first_pass_generation_memory: Option<gen_core::GenerationMemory> = None;
    let mut memory_strategy_selection: Option<gen_core::MemorySelection> = None;
    let mut selected_memory_strategy_context: Option<gen_core::MemoryRunContext> = None;
    let mut hires_first_pass_memory_context: Option<gen_core::MemoryRunContext> = None;
    let mut ideogram_warm_staged: Option<
        crate::candle_memory_strategy::CandleWarmStagedEvaluation,
    > = None;
    let mut ideogram_hires_first_warm_staged: Option<
        crate::candle_memory_strategy::CandleWarmStagedEvaluation,
    > = None;
    let mut adapted_peak_gb: Option<f64> = None;
    // Every adopting provider uses the same worker-owned selector. Static
    // Implemented/unverified declarations do not authorize optimized execution: this bridge always
    // submits the conservative resident estimate and adds deeper candidates only when an exact
    // authoritative record exists in the packaged evidence bundle.
    let mut shared_contract_spec = load_spec(weights_dir.clone(), quant, adapters.clone(), None)
        .with_resolved_route(request.model.clone());
    if let Some(pid) = pid_weights.as_ref() {
        shared_contract_spec =
            shared_contract_spec.with_pid(pid.checkpoint.clone(), pid.gemma.clone());
    }
    // The selector and the eventual provider load must inspect the SAME artifact set. Mage's tier
    // directory contains only the DiT; its shared text encoder and VAE are caller-staged named
    // components. Evaluating the bare tier dir undercounts the provider contract and can admit a
    // strategy against assets different from those the generator loads.
    shared_contract_spec = attach_required_components(
        shared_contract_spec,
        engine_id,
        &request.model_manifest_entry,
        settings,
    )?;
    shared_contract_spec =
        attach_prompt_upsampler(shared_contract_spec, engine_id, request, settings)?;
    shared_contract_spec = super::ideogram46::attach_tier(shared_contract_spec, request, settings)?;
    if let Some(plan) = flux3_plan.as_ref() {
        shared_contract_spec = plan.attach_components(shared_contract_spec);
    }
    if let Some((_, convrot_dit)) = convrot.as_ref() {
        shared_contract_spec = shared_contract_spec.with_component(
            gen_core::KREA_CONVROT_DIT_COMPONENT,
            WeightsSource::File(convrot_dit.clone()),
        );
    }
    if let Some((base_dir, w4a8_dit)) = w4a8.as_ref() {
        shared_contract_spec = krea_w4a8_load_spec(shared_contract_spec, base_dir, w4a8_dit);
    }
    // Export the selected encoder receipt only after the entire load shape is complete; this exact
    // prepared spec is reused by the selector and eventual provider/cache load.
    let unattached_shared_contract_spec = shared_contract_spec;
    let attached_shared_contract_spec = attach_manifest_text_encoder(
        unattached_shared_contract_spec,
        engine_id,
        request,
        settings,
    )?;
    let mut shared_contract_spec = attached_shared_contract_spec.into_load_spec();
    let shared_request_mode = candle_base_memory_request_mode(
        engine_id,
        if flux3_references.is_some()
            || dev_inputs
                .as_ref()
                .is_some_and(|v| !v.geometry.references.is_empty())
        {
            "edit_image"
        } else {
            &request.mode
        },
    );
    // The numeric tier the shared selector binds this request to — the tier the provider LOADS,
    // which for a single-artifact dense route is not the gate's bits-derived key (see
    // `candle_shared_memory_tier`).
    let shared_tier = candle_shared_memory_tier(engine_id, tier);
    // A supported Hires refinement is a fresh one-reference image-to-image request even when the
    // caller's first pass was Edit or Inpaint. Admit that final-pass identity independently; the
    // original mode/reference/geometry is admitted below for the first pass.
    let shared_admission_mode = if hires_fix.is_some()
        && matches!(
            engine_id,
            "ideogram_4" | "ideogram_4_turbo" | "sana_1600m" | "sana_sprint_1600m" | "sdxl"
        ) {
        "image_to_image"
    } else {
        shared_request_mode
    };
    shared_contract_spec = apply_declared_candle_image_load_shape(
        engine_id,
        Some(shared_tier),
        shared_admission_mode,
        &request.model_manifest_entry,
        shared_contract_spec,
        false,
    );
    let first_pass_reference_count = lane_reference_count(
        edit_reference.is_some() || img2img_reference.is_some(),
        edit_refs.len().max(flux3_reference_count),
        edit_mask.is_some(),
    );
    let reference_count = shared_image_reference_count(
        edit_refs.len().max(flux3_reference_count),
        edit_reference.is_some() || img2img_reference.is_some(),
        edit_mask.is_some(),
        hires_fix.is_some(),
    )
    .saturating_add(
        u32::try_from(
            usize::from(shared_contract_spec.control.is_some())
                + shared_contract_spec.extra_controls.len(),
        )
        .unwrap_or(u32::MAX),
    );
    let artifact_is_certified = candle_certified_load_spec(
        engine_id,
        settings,
        &shared_contract_spec,
        &request.model_manifest_entry,
        shared_tier,
    );
    seal_recursive_receipt_load_spec(engine_id, artifact_is_certified, &mut shared_contract_spec)?;
    seal_ideogram_load_spec(engine_id, artifact_is_certified, &mut shared_contract_spec)?;
    let sdxl_endpoints = match sdxl_endpoints {
        Some(endpoints) if artifact_is_certified && shared_tier == "q4" => {
            seal_sdxl_endpoint_load_spec(&mut shared_contract_spec, &endpoints.artifact.files)?
                .then_some(endpoints)
        }
        _ => None,
    };
    // Epic 25899: the provider's prefix KV cache, priced from the linked provider for THIS request
    // (`None` for every provider without one — its admission is unchanged). The Candle surcharge
    // follows the build's production device width, not the tier.
    let prefix_kv_cache_surcharge = candle_prefix_kv_cache_surcharge(
        engine_id,
        memory_width,
        memory_height,
        reference_count,
        crate::execution_planner::evaluates_negative_branch(
            negative_prompt.as_deref().unwrap_or_default(),
            true_cfg,
            guidance,
        ),
        // A hires refinement is a second, differently shaped pass, and a native prompt batch holds
        // one prefix per prompt: the cache is priced for neither (the MLX lane's same rule,
        // `MlxRequestInputs::prefix_kv_cache_eligible`).
        hires_fix.is_none() && native_batch.is_none(),
    );
    let exact_replay_pin = request.exact_replay_memory_pin();
    let cell_minimum = if dev_inputs.is_none() {
        crate::admission::image::image_cell_minimum_for_manifest(
            &request.model,
            &request.model_manifest_entry,
            "candle",
            tier,
            memory_width,
            memory_height,
            native_batch
                .as_ref()
                .map_or(1, lane_controls::NativePromptBatch::images),
            reference_count,
            legacy_gate_overlay_bytes,
            shared_admission_mode,
            exact_replay_pin.is_some(),
        )
    } else {
        None
    };
    let request_cell_minimum = cell_minimum
        .as_ref()
        .filter(|min| candle_allowed_strategies.allows_minimum(min));
    let candle_live_budget_bytes = budget.map(|b| {
        let free_b = crate::admission::budget::gib_to_bytes_rounded(b.free_gb);
        let default_reserve = crate::admission::budget::gib_to_bytes_rounded(shared_reserve_gb);
        let effective_reserve = request_cell_minimum.map_or(default_reserve, |m| {
            m.reserve_rule.resolve_reserve_bytes(default_reserve)
        });
        free_b.saturating_sub(effective_reserve)
    });
    let candle_minimum_override_target = crate::admission::image::select_candle_minimum_override(
        cell_minimum.as_ref(),
        candle_live_budget_bytes,
        exact_replay_pin.is_some(),
        candle_allowed_strategies,
    );
    let dev_reference_resources = dev_inputs
        .as_ref()
        .and_then(|inputs| inputs.reference_resources());
    let reference_resources = flux3_references
        .as_ref()
        .map(|r| &r.resources)
        .or(dev_reference_resources.as_ref());
    let ideogram_demand = if let Some(inputs) = &dev_inputs {
        use crate::memory_strategy::ideogram46::{magic_edit_peak, Demand};
        let magic_edit = enhance.enabled
            && !edit_refs.is_empty()
            && !sceneworks_core::image_request::ideogram46_authored_caption(&prompt);
        let mut demand = Demand::new(
            &inputs.geometry,
            super::ideogram46::tier(request)?,
            &prompt,
            enhance.enabled && !magic_edit,
            native_batch
                .as_ref()
                .map_or(1, lane_controls::NativePromptBatch::images),
        );
        if let Some(estimate) = demand.as_mut().filter(|_| magic_edit) {
            let mut caption_request = gen_core::GenerationRequest {
                prompt: prompt.clone(),
                width: inputs.geometry.canvas.0,
                height: inputs.geometry.canvas.1,
                conditioning: vec![gen_core::Conditioning::MultiReference {
                    images: std::mem::take(&mut edit_refs),
                }],
                ..Default::default()
            };
            enhance.apply(
                &mut caption_request,
                gen_core::PromptEnhancementSink::default(),
            );
            let peak = magic_edit_peak(&weights_dir, &caption_request);
            let Some(gen_core::Conditioning::MultiReference { images }) =
                caption_request.conditioning.pop()
            else {
                unreachable!("the caption request owns the edit references");
            };
            edit_refs = images;
            estimate.set_magic_peak(peak.map_err(|error| {
                crate::generation_error("Ideogram 4.6 Magic Prompt admission failed", error)
            })?);
        }
        demand
    } else {
        None
    };
    let shared_memory = if reference_resources.is_some() || ideogram_demand.is_some() {
        crate::candle_memory_strategy::evaluate_shared_image_priced_with_resources_and_pag(
            engine_id,
            &request.model,
            &shared_contract_spec,
            artifact_is_certified,
            &request.model_manifest_entry,
            shared_tier,
            shared_admission_mode,
            (adapter_count > 0).then_some("lora"),
            gen_core::MemoryGeometry {
                width: memory_width,
                height: memory_height,
                // A native prompt batch (sc-25681) is ONE provider call over `prompts × count`
                // images, so that is the batch the request is admitted at — the provider's request
                // scope bounds the images it will render by exactly this figure (`candle-gen-iris`
                // refuses `prompts × count > MemoryGeometry::batch`). The batch's memory is charged
                // once, by the declared activation overlay above; the selector does not scale the
                // same activations by this batch again (`candle_memory_strategy::law_geometry`).
                batch: native_batch
                    .as_ref()
                    .map_or(1, lane_controls::NativePromptBatch::images),
                frames: 1,
                reference_count,
            },
            reference_count > 0,
            use_pid && hires_fix.is_none(),
            hires_fix.is_some(),
            hires_fix.is_some(),
            budget,
            shared_reserve_gb,
            shared_predicted_peak_gb,
            shared_runtime_overlay_bytes,
            if reclaimable_gb > 0.0 {
                gen_core::MemoryCacheState::Warm
            } else {
                gen_core::MemoryCacheState::Cold
            },
            prefix_kv_cache_surcharge,
            reference_resources,
            pag_workspace_bytes,
            ideogram_demand.as_ref(),
            sdxl_endpoints,
            request_cell_minimum,
        )
    } else {
        crate::candle_memory_strategy::evaluate_shared_image_priced_with_resources_and_pag_and_minimum(
            engine_id,
            &request.model,
            &shared_contract_spec,
            artifact_is_certified,
            &request.model_manifest_entry,
            shared_tier,
            shared_admission_mode,
            (adapter_count > 0).then_some("lora"),
            gen_core::MemoryGeometry {
                width: memory_width,
                height: memory_height,
                // A native prompt batch (sc-25681) is ONE provider call over `prompts × count`
                // images, so that is the batch the request is admitted at — the provider's request
                // scope bounds the images it will render by exactly this figure (`candle-gen-iris`
                // refuses `prompts × count > MemoryGeometry::batch`). The batch's memory is charged
                // once, by the declared activation overlay above; the selector does not scale the
                // same activations by this batch again (`candle_memory_strategy::law_geometry`).
                batch: native_batch
                    .as_ref()
                    .map_or(1, lane_controls::NativePromptBatch::images),
                frames: 1,
                reference_count,
            },
            reference_count > 0,
            use_pid && hires_fix.is_none(),
            hires_fix.is_some(),
            hires_fix.is_some(),
            budget,
            shared_reserve_gb,
            shared_predicted_peak_gb,
            shared_runtime_overlay_bytes,
            if reclaimable_gb > 0.0 {
                gen_core::MemoryCacheState::Warm
            } else {
                gen_core::MemoryCacheState::Cold
            },
            prefix_kv_cache_surcharge,
            None,
            pag_workspace_bytes,
            sdxl_endpoints,
            request_cell_minimum,
        )
    }?;
    if reference_resources.is_some() && shared_memory.is_none() {
        return Err(WorkerError::InvalidPayload(format!(
            "{} references require a matching provider memory contract and an available device budget",
            request.model
        )));
    }
    let first_pass_shared_memory = if hires_fix.is_some()
        && matches!(
            engine_id,
            "ideogram_4" | "ideogram_4_turbo" | "sana_1600m" | "sana_sprint_1600m" | "sdxl"
        ) {
        crate::candle_memory_strategy::evaluate_shared_image_priced_with_resources_and_pag_and_minimum(
            engine_id,
            &request.model,
            &shared_contract_spec,
            artifact_is_certified,
            &request.model_manifest_entry,
            shared_tier,
            shared_request_mode,
            (adapter_count > 0).then_some("lora"),
            gen_core::MemoryGeometry {
                width,
                height,
                batch: 1,
                frames: 1,
                reference_count: first_pass_reference_count,
            },
            first_pass_reference_count > 0,
            use_pid,
            false,
            false,
            budget,
            shared_reserve_gb,
            shared_predicted_peak_gb,
            shared_runtime_overlay_bytes,
            if reclaimable_gb > 0.0 {
                gen_core::MemoryCacheState::Warm
            } else {
                gen_core::MemoryCacheState::Cold
            },
            None,
            None,
            0,
            None,
            request_cell_minimum,
        )?
    } else {
        None
    };
    // The receipt-priced selection, kept even when it is Resident. `optimized_shared_memory_context`
    // below deliberately drops a Resident context for families outside its allowlist, so it cannot
    // answer "did the receipt price this request?" — and that is exactly the question the executed
    // load policy has to agree with.
    let mut receipt_priced_selection: Option<gen_core::MemoryStrategy> = None;
    let mut ideogram46_receipt = None;
    // What the admission decided about the prefix KV cache, recorded with each image (epic 25899).
    let mut prefix_kv_cache_plan: Option<crate::execution_planner::PrefixKvCachePlan> = None;
    // Whether the peak carried into the shared admission pipeline already embeds the structural
    // pad (`HEADROOM_GB`) under `ReserveCharge::ExceptPadCarrying` (manifest-padded Resident rows
    // and `EstimateFloor`). Device-delta candidates (measured endpoints, anchor-derived, Krea
    // curves) charge `shared_reserve_gb` against the budget instead.
    let mut candle_peak_includes_reserve = true;
    let mut candle_admitted_peak_bytes: Option<u64> = None;
    let mut candle_equivalent_candidates: Vec<crate::admission::image::CandleEquivalentCandidate> =
        Vec::new();
    let mut has_independent_hires_first_pass = false;
    let mut hires_first_pass_use_sequential = false;
    let mut hires_first_pass_predicted_peak_gb: Option<f64> = None;
    let mut hires_first_pass_admitted_peak_bytes: Option<u64> = None;
    let mut hires_first_pass_peak_includes_reserve = true;
    let mut hires_first_pass_equivalent_candidates: Vec<
        crate::admission::image::CandleEquivalentCandidate,
    > = Vec::new();
    if let Some(evaluation) = shared_memory {
        ideogram46_receipt.clone_from(&evaluation.ideogram46_receipt);
        if receipt_priced_route || ideogram46_receipt.is_some() {
            receipt_priced_selection = Some(evaluation.context.selection.strategy);
        } else {
            // sc-22664 (epic 22657 E7): the shared ladder's selection, with the rung the selector
            // chose and the three phase peaks the law derived for it, so an OOM under this
            // selection is attributable to the exact estimate that admitted it. The receipt-priced
            // families emit their own exact-receipt event after the load (below) and are not
            // duplicated here.
            let telemetry = evaluation.selection_telemetry(engine_id, shared_tier);
            tracing::info!(
                event = "image_memory_strategy_selected",
                job_id = %job.id,
                model = %request.model,
                route = engine_id,
                actual_tier = shared_tier,
                strategy = crate::candle_memory_strategy::strategy_label(
                    evaluation.context.selection.strategy
                ),
                basis = evaluation.basis.as_key(),
                predicted_peak_bytes = evaluation.context.predicted_peak_bytes,
                conditioning_peak_bytes = evaluation.phase_peaks.map(|phases| phases.conditioning),
                denoise_peak_bytes = evaluation.phase_peaks.map(|phases| phases.denoise),
                decode_peak_bytes = evaluation.phase_peaks.map(|phases| phases.decode),
                admitted_peak_gb = evaluation.admitted.needed_gb,
                available_gb = evaluation.admitted.available_gb,
                reserve_gb = evaluation.admitted.reserve_gb,
                "shared memory-strategy ladder selected a candle strategy"
            );
            emit_event("image_memory_strategy_selected", telemetry);
        }
        candle_peak_includes_reserve = evaluation.peak_includes_reserve;
        candle_admitted_peak_bytes = Some(evaluation.admitted_peak_bytes);
        prefix_kv_cache_plan = evaluation.prefix_kv_cache;
        candle_equivalent_candidates = evaluation
            .equivalent_candidates
            .into_iter()
            .map(|mut candidate| {
                if sdxl_request_tier_admission
                    && candidate.strategy == gen_core::MemoryStrategy::Resident
                {
                    candidate.generation_memory = Some(gen_core::GenerationMemory::default());
                } else if let Some(ctx) = candidate.context.take() {
                    candidate.context = optimized_shared_memory_context(engine_id, ctx);
                }
                candidate
            })
            .collect();
        memory_strategy_selection = Some(evaluation.context.selection);
        generation_memory = evaluation.memory;
        if sdxl_request_tier_admission
            && evaluation.context.selection.strategy == gen_core::MemoryStrategy::Resident
        {
            // The measured resident endpoint is literal: disable the provider's legacy automatic
            // decode fallback by carrying an explicit all-false request memory block.
            generation_memory = Some(gen_core::GenerationMemory::default());
        }
        adapted_peak_gb = Some(evaluation.predicted_peak_gb);
        ideogram_warm_staged = evaluation.warm_staged;
        // Resident is the selector's conservative sentinel, not authority to reconfigure a request.
        // In particular, a later legacy low-VRAM decision may choose sequential residency; carrying a
        // Resident scope would then overwrite that request memory back to resident in configure_request.
        selected_memory_strategy_context =
            if sdxl_request_tier_admission || ideogram46_receipt.is_some() {
                Some(evaluation.context)
            } else {
                optimized_shared_memory_context(engine_id, evaluation.context)
            };
    }
    if let Some(evaluation) = first_pass_shared_memory {
        has_independent_hires_first_pass = true;
        hires_first_pass_generation_memory = evaluation.memory;
        hires_first_pass_use_sequential = evaluation
            .memory
            .is_some_and(|memory| memory.stage_residency);
        hires_first_pass_predicted_peak_gb = Some(evaluation.predicted_peak_gb);
        hires_first_pass_admitted_peak_bytes = Some(evaluation.admitted_peak_bytes);
        hires_first_pass_peak_includes_reserve = evaluation.peak_includes_reserve;
        hires_first_pass_equivalent_candidates = evaluation
            .equivalent_candidates
            .into_iter()
            .map(|mut candidate| {
                if let Some(ctx) = candidate.context.take() {
                    candidate.context = optimized_shared_memory_context(engine_id, ctx);
                }
                candidate
            })
            .collect();
        ideogram_hires_first_warm_staged = evaluation.warm_staged;
        hires_first_pass_memory_context =
            optimized_shared_memory_context(engine_id, evaluation.context);
    }
    if (is_sana || is_sd35)
        && (selected_memory_strategy_context.is_none()
            || (hires_fix.is_some() && hires_first_pass_memory_context.is_none()))
    {
        return Err(WorkerError::InvalidPayload(format!(
            "{} requires an exact receipt-priced pre-load memory selection for every render pass",
            request.model
        )));
    }
    // Krea's shared selector runs before any legacy resident/staged gate and owns the final fit
    // decision whenever its revision-bound evidence is available. A `None` result is the explicit
    // unverified path; only then may the established gate remain as provider-safe fallback.
    let shared_krea_fit = (krea_turbo_ladder && adapter_count == 0)
        .then(|| {
            crate::vram_gate::krea_turbo_fit_with_runtime_and_pag(
                &request.model_manifest_entry,
                tier,
                memory_width,
                memory_height,
                budget,
                shared_reserve_gb,
                krea_allow_streamed_blocks,
                krea_runtime_context.as_ref(),
                pag_workspace_bytes,
            )
        })
        .flatten();
    let auto_tier_streaming = auto_tier_streaming_disclosure(
        explicit_pick,
        tier,
        auto_tier_fit_decision(shared_krea_fit.as_ref()),
    );
    if krea_turbo_ladder {
        match shared_krea_fit {
            Some(crate::vram_gate::KreaTurboFit::Unverified { reason }) => {
                log_krea_turbo_evidence_exclusion(
                    &request.model,
                    tier,
                    width,
                    height,
                    "final_admission",
                    Some(reason),
                );
            }
            None => log_krea_turbo_evidence_exclusion(
                &request.model,
                tier,
                width,
                height,
                "final_admission",
                None,
            ),
            _ => {}
        }
    }
    // Every receipt-priced family, not just SANA/SD3.5 (sc-20799). `receipt_priced_selection` is
    // Some exactly when the receipt produced a graded selection for this request, including a
    // Resident one — which is a real decision the load must honor, not an absence of one.
    let receipt_selector_authoritative = receipt_priced_selection.is_some();
    // The generic SDXL selector validates the exact artifact, request and composition, including
    // resident scratch-bounding rungs. The descriptor's deliberately broad staging flag and the
    // old geometry-free resident row must not veto that same decision after it passed the tier
    // chooser. Missing or refused selection still reaches the unchanged legacy resident gate.
    let request_selector_authoritative = receipt_selector_authoritative
        || (sdxl_request_tier_admission && memory_strategy_selection.is_some());
    // The plain gate's legacy rows are geometry-blind, but a request the shared selector priced
    // (or that SDXL admission scored against the measured endpoints) can pass at a smaller output;
    // only a request that never reached the selector is truly resolution-blind (issue #3197).
    let plain_gate_lever = ResolutionLever::for_selector(
        sdxl_request_tier_admission || memory_strategy_selection.is_some(),
    );
    let mut use_sequential = if request_selector_authoritative {
        generation_memory.is_some_and(|memory| memory.stage_residency)
    } else if let Some(
        fit @ crate::vram_gate::KreaTurboFit::Resident {
            peak_gb,
            needed_gb,
            selection,
            admitted,
            ..
        },
    ) = shared_krea_fit
    {
        candle_peak_includes_reserve = false;
        candle_admitted_peak_bytes = Some(crate::admission::budget::gib_to_bytes_rounded(
            admitted.needed_gb,
        ));
        memory_strategy_selection = Some(selection);
        adapted_peak_gb = Some(peak_gb);
        tracing::info!(
            model = %request.model,
            tier,
            width,
            height,
            needed_gb,
            available_gb = budget.map_or(0.0, |budget| budget.free_gb),
            "shared memory-strategy selector retained Krea Turbo resident execution"
        );
        // sc-22667 (E7): the Krea lane's selection event, in the shared ladder's spelling.
        if let Some(telemetry) = fit.selection_telemetry(tier, memory_width, memory_height) {
            emit_event("image_memory_strategy_selected", telemetry);
        }
        false
    } else {
        // A verified non-resident Krea result bypasses the legacy chooser. Missing or
        // unverified Krea evidence fails closed to resident-or-reject: it must never select a
        // legacy optimized rung.
        let gate_decision = if matches!(
            shared_krea_fit,
            Some(crate::vram_gate::KreaTurboFit::Fits { .. })
                | Some(crate::vram_gate::KreaTurboFit::Reject { .. })
        ) {
            match (needed, budget) {
                (Some(needed_gb), Some(budget)) => crate::vram_gate::FitDecision::Offload {
                    needed_gb,
                    available_gb: budget.free_gb,
                },
                _ => crate::vram_gate::FitDecision::Unknown,
            }
        } else if krea_turbo_ladder {
            krea_unverified_resident_decision(needed, budget)
        } else if sequential_capable
            && memory_strategy_selection.is_some_and(|selection| selection.strategy.is_optimized())
            && generation_memory.is_some_and(|memory| memory.stage_residency)
        {
            // sc-22664: the shared ladder SELECTED an optimized rung that ENGAGES staged
            // residency for this request, priced per rung from the law against the
            // reserve-charged budget, on a provider that supports sequential offload. That
            // decision stands: the legacy resident-vs-free comparison (the padded
            // `vramGbByTier` row) must not re-refuse it, and the Offload arm below already
            // defers its sequential-overflow gate to a shared selection. The figures name the
            // resident peak the ladder moved off, as the Krea Fits arm above does.
            //
            // A staging-FREE optimized selection (a bounded rung whose composition excludes
            // `StagedResidency`) runs whole-model resident, so the resident-vs-free gate
            // below still applies to it; and a provider without `supportsSequentialOffload`
            // cannot run the staged shape the ladder chose, so it keeps its `TooBig` refusal
            // rather than being sent down an Offload path it does not implement.
            match (needed, budget) {
                (Some(needed_gb), Some(budget)) => crate::vram_gate::FitDecision::Offload {
                    needed_gb,
                    available_gb: budget.free_gb,
                },
                _ => crate::vram_gate::FitDecision::Unknown,
            }
        } else {
            crate::vram_gate::resolve_offload(
                crate::vram_gate::fit_decision(needed, budget),
                sequential_capable,
            )
        };
        match gate_decision {
            crate::vram_gate::FitDecision::Offload {
                needed_gb,
                available_gb,
            } => {
                // The resident peak does not fit. Krea Turbo first evaluates its measured three-stage
                // ladder, even when the older two-stage sequential estimate would fit, so a 24 GB card
                // physically drops the DiT before VAE decode. Other models retain the established
                // sequential-overflow gate below; unverified Krea evidence reaches the explicit
                // resident-or-reject path instead of this arm.
                let sequential_needed =
                    crate::vram_gate::predicted_sequential_peak_gb_with_adapter_bytes(
                        &request.model_manifest_entry,
                        tier,
                        legacy_gate_overlay_bytes,
                    );
                let mut minimum_override_use_sequential: Option<bool> = None;
                let krea_selected = if krea_turbo_ladder {
                    match shared_krea_fit {
                        Some(crate::vram_gate::KreaTurboFit::Resident { .. }) => false,
                        Some(
                            fit @ crate::vram_gate::KreaTurboFit::Fits {
                                phases,
                                needed_gb,
                                selection,
                                memory,
                                admitted,
                                // `estimate_scoped` is deliberately not read here (sc-18097):
                                // the selected rung and its knobs are what this lane acts on,
                                // and both are already graded. The flag exists for refusal
                                // ADVICE (`krea_turbo_smaller_fit_*`), which must not name an
                                // estimate-backed geometry.
                                ..
                            },
                        ) => {
                            candle_peak_includes_reserve = false;
                            candle_admitted_peak_bytes = Some(
                                crate::admission::budget::gib_to_bytes_rounded(admitted.needed_gb),
                            );
                            memory_strategy_selection = Some(selection);
                            generation_memory = Some(memory);
                            // Reclaim accounting records allocations, not the admission threshold.
                            // `needed_gb` includes the ladder's operational reserve
                            // (`vram_gate::ladder_reserve_gb`, sc-22667), which is deliberately
                            // never allocated and therefore cannot be credited back during a
                            // model swap.
                            adapted_peak_gb = Some(phases.peak_gb());
                            tracing::info!(
                                event = "image_memory_strategy_selected",
                                job_id = %job.id,
                                model = %request.model,
                                tier,
                                width,
                                height,
                                strategy = ?selection.strategy,
                                text_peak_gb = phases.text_gb,
                                denoise_peak_gb = phases.denoise_gb,
                                decode_peak_gb = phases.decode_gb,
                                needed_gb,
                                available_gb,
                                "Krea Turbo VRAM fit ladder selected the least-cost sufficient rung"
                            );
                            // sc-22667 (epic 22657 E7): the Krea lane's selection event — the
                            // rung, its basis and the three phase peaks the selector graded, in
                            // the shared ladder's spelling — so an OOM under this selection is
                            // attributable to the exact estimate that admitted it.
                            if let Some(telemetry) =
                                fit.selection_telemetry(tier, memory_width, memory_height)
                            {
                                emit_event("image_memory_strategy_selected", telemetry);
                            }
                            true
                        }
                        Some(crate::vram_gate::KreaTurboFit::Reject { phases, needed_gb }) => {
                            if let Some(use_seq) = candle_minimum_override_target.and_then(|min| {
                                crate::admission::image::apply_candle_minimum_override(
                                    min,
                                    candle_allowed_strategies,
                                    &mut generation_memory,
                                    &mut adapted_peak_gb,
                                    &mut candle_admitted_peak_bytes,
                                    &mut candle_peak_includes_reserve,
                                )
                            }) {
                                minimum_override_use_sequential = Some(use_seq);
                                true
                            } else {
                                let installed_smaller: Vec<&'static str> =
                                    installed_tier_keys(request, settings)
                                        .into_iter()
                                        .filter(|candidate| {
                                            let candidate_runtime =
                                                resolve_tier_dir(request, settings, candidate)
                                                    .and_then(|dir| {
                                                        krea_runtime_evidence_context(
                                                            request, settings, candidate, &dir,
                                                        )
                                                    });
                                            tier_quality_rank(candidate) < tier_quality_rank(tier)
                                                && matches!(
                                        crate::vram_gate::krea_turbo_fit_with_runtime_and_pag(
                                            &request.model_manifest_entry,
                                            candidate,
                                            memory_width,
                                            memory_height,
                                            budget,
                                            shared_reserve_gb,
                                            krea_allow_streamed_blocks,
                                            candidate_runtime.as_ref(),
                                            pag_workspace_bytes,
                                        ),
                                        Some(
                                            crate::vram_gate::KreaTurboFit::Resident { .. }
                                                | crate::vram_gate::KreaTurboFit::Fits { .. }
                                        )
                                    )
                                        })
                                        .collect();
                                let lower_resolution =
                                    crate::vram_gate::krea_turbo_smaller_fit_with_runtime(
                                        &request.model_manifest_entry,
                                        tier,
                                        memory_width,
                                        memory_height,
                                        budget,
                                        shared_reserve_gb,
                                        krea_allow_streamed_blocks,
                                        krea_runtime_context.as_ref(),
                                    );
                                let mut options = Vec::new();
                                if let Some((smaller_w, smaller_h)) = lower_resolution {
                                    options.push(format!(
                                        "lower the output resolution to {smaller_w}x{smaller_h} or below"
                                    ));
                                }
                                if !installed_smaller.is_empty() {
                                    options.push(format!(
                                        "select a smaller installed tier ({})",
                                        installed_smaller
                                            .iter()
                                            .map(|candidate| candidate.to_uppercase())
                                            .collect::<Vec<_>>()
                                            .join(" / ")
                                    ));
                                }
                                options.push("run on a GPU with more VRAM".to_owned());
                                return Err(crate::admission::memory_refusal_gb(
                                    crate::admission::BudgetDomain::DeviceVram,
                                    "staged_peak",
                                    needed_gb,
                                    available_gb,
                                    format!(
                                    "{model} at {width}x{height} on the {tier} tier needs ~{needed} GB \
                                     of VRAM even with three-stage loading, tiled VAE decode, attention \
                                     chunking, and {streaming}, but GPU {gpu} has ~{available} GB \
                                     available. Measured phase predictions: text {text:.1} GB, denoise \
                                     {denoise:.1} GB, decode {decode:.1} GB. {options}.",
                                    model = request.model,
                                    needed = needed_gb.round() as i64,
                                    available = available_gb.round() as i64,
                                    gpu = settings.gpu_id,
                                    streaming = if krea_allow_streamed_blocks {
                                        "transformer block streaming"
                                    } else {
                                        "the deepest adapter-compatible rung"
                                    },
                                    text = phases.text_gb,
                                    denoise = phases.denoise_gb,
                                    decode = phases.decode_gb,
                                    options = options.join(", or "),
                                )));
                            }
                        }
                        Some(crate::vram_gate::KreaTurboFit::Unverified { reason }) => {
                            log_krea_turbo_evidence_exclusion(
                                &request.model,
                                tier,
                                width,
                                height,
                                "optimized_rung",
                                Some(reason),
                            );
                            false
                        }
                        None => {
                            log_krea_turbo_evidence_exclusion(
                                &request.model,
                                tier,
                                width,
                                height,
                                "optimized_rung",
                                None,
                            );
                            false
                        }
                    }
                } else {
                    false
                };
                let shared_memory_selected = memory_strategy_selection
                    .is_some_and(|selection| selection.strategy.is_optimized());
                if minimum_override_use_sequential.is_none()
                    && rejects_unverified_shared_memory_fallback(engine_id, shared_memory_selected)
                {
                    if let Some(use_seq) = candle_minimum_override_target.and_then(|min| {
                        crate::admission::image::apply_candle_minimum_override(
                            min,
                            candle_allowed_strategies,
                            &mut generation_memory,
                            &mut adapted_peak_gb,
                            &mut candle_admitted_peak_bytes,
                            &mut candle_peak_includes_reserve,
                        )
                    }) {
                        minimum_override_use_sequential = Some(use_seq);
                    } else {
                        let family = verified_only_memory_family_label(engine_id)
                            .expect("verified-only rejection is restricted to a named family");
                        return Err(crate::admission::memory_refusal_gb(
                            crate::admission::BudgetDomain::DeviceVram,
                            "resident_peak",
                            needed_gb,
                            available_gb,
                            format!(
                                "{model} at the {tier} tier needs ~{needed} GB of resident VRAM, but GPU \
                                 {gpu} has ~{available} GB available and no exact verified {family} memory \
                                 strategy fits this request. Install or verify matching calibration evidence, \
                                 select a smaller tier or resolution, or use a GPU with more VRAM.",
                                model = request.model,
                                needed = needed_gb.round() as i64,
                                available = available_gb.round() as i64,
                                gpu = settings.gpu_id,
                                family = family,
                            ),
                        ));
                    }
                }
                if !krea_selected
                    && !shared_memory_selected
                    && minimum_override_use_sequential.is_none()
                {
                    if let Some(seq_gb) =
                        crate::vram_gate::sequential_overflow_gb(sequential_needed, budget)
                    {
                        if let Some(use_seq) = candle_minimum_override_target.and_then(|min| {
                            crate::admission::image::apply_candle_minimum_override(
                                min,
                                candle_allowed_strategies,
                                &mut generation_memory,
                                &mut adapted_peak_gb,
                                &mut candle_admitted_peak_bytes,
                                &mut candle_peak_includes_reserve,
                            )
                        }) {
                            minimum_override_use_sequential = Some(use_seq);
                        } else {
                            let installed_smaller: Vec<&'static str> =
                                installed_tier_keys(request, settings)
                                    .into_iter()
                                    .filter(|candidate| {
                                        tier_quality_rank(candidate) < tier_quality_rank(tier)
                                    })
                                    .collect();
                            return Err(crate::admission::memory_refusal_gb(
                                crate::admission::BudgetDomain::DeviceVram,
                                "sequential_peak",
                                seq_gb,
                                available_gb,
                                format!(
                                    "{model} at the {tier} tier needs ~{seq} GB of VRAM even with sequential \
                                     component residency (loading one component at a time), but GPU {gpu} has \
                                     ~{available} GB available. {tail}",
                                    model = request.model,
                                    seq = seq_gb.round() as i64,
                                    available = available_gb.round() as i64,
                                    gpu = settings.gpu_id,
                                    tail = vram_reject_tail(&installed_smaller, plain_gate_lever),
                                ),
                            ));
                        }
                    }
                }
                tracing::info!(
                    model = %request.model,
                    needed_gb = needed_gb.round() as i64,
                    available_gb = available_gb.round() as i64,
                    "candle VRAM fit-gate: resident peak exceeds free VRAM — loading with sequential \
                     component residency (text encoders dropped before the DiT)"
                );
                minimum_override_use_sequential.unwrap_or(true)
            }
            crate::vram_gate::FitDecision::TooBig {
                needed_gb,
                available_gb,
            } => {
                if let Some(use_seq) = candle_minimum_override_target.and_then(|min| {
                    crate::admission::image::apply_candle_minimum_override(
                        min,
                        candle_allowed_strategies,
                        &mut generation_memory,
                        &mut adapted_peak_gb,
                        &mut candle_admitted_peak_bytes,
                        &mut candle_peak_includes_reserve,
                    )
                }) {
                    use_seq
                } else {
                    let installed_smaller: Vec<&'static str> =
                        installed_tier_keys(request, settings)
                            .into_iter()
                            .filter(|candidate| {
                                let candidate_runtime = resolve_tier_dir(
                                    request, settings, candidate,
                                )
                                .and_then(|dir| {
                                    krea_runtime_evidence_context(
                                        request, settings, candidate, &dir,
                                    )
                                });
                                tier_quality_rank(candidate) < tier_quality_rank(tier)
                                    && (!krea_turbo_ladder
                                        || matches!(
                                            crate::vram_gate::krea_turbo_fit_with_runtime_and_pag(
                                                &request.model_manifest_entry,
                                                candidate,
                                                memory_width,
                                                memory_height,
                                                budget,
                                                shared_reserve_gb,
                                                krea_allow_streamed_blocks,
                                                candidate_runtime.as_ref(),
                                                pag_workspace_bytes,
                                            ),
                                            Some(
                                                crate::vram_gate::KreaTurboFit::Resident { .. }
                                                    | crate::vram_gate::KreaTurboFit::Fits { .. }
                                            )
                                        ))
                            })
                            .collect();
                    return Err(crate::admission::memory_refusal_gb(
                        crate::admission::BudgetDomain::DeviceVram,
                        "resident_peak",
                        needed_gb,
                        available_gb,
                        format!(
                            "{model} at the {tier} tier needs ~{needed} GB of VRAM (with headroom) but GPU \
                             {gpu} has ~{available} GB available. {tail}",
                            model = request.model,
                            needed = needed_gb.round() as i64,
                            available = available_gb.round() as i64,
                            gpu = settings.gpu_id,
                            tail = vram_reject_tail(&installed_smaller, plain_gate_lever),
                        ),
                    ));
                }
            }
            _ => false,
        }
    };
    let mut incurred_peak = if sdxl_request_tier_admission && memory_strategy_selection.is_some() {
        // An endpoint-priced resident/scratch-bound run must not credit the old padded resident
        // manifest row during the next eviction. Only the admitted raw working set is reclaimable.
        adapted_peak_gb
    } else if use_sequential {
        adapted_peak_gb.or_else(|| {
            crate::vram_gate::predicted_sequential_peak_gb_with_adapter_bytes(
                &request.model_manifest_entry,
                tier,
                adapter_resident_bytes,
            )
        })
    } else {
        needed
    };
    let mut memory_strategy_context = selected_memory_strategy_context.or_else(|| {
        memory_strategy_selection.and_then(|selection| {
            let budget = budget?;
            let predicted_peak_gb = adapted_peak_gb?;
            let turbo_fit = request
                .model_manifest_entry
                .get("candle")?
                .get("turboFit")?;
            let calibration_abi = u32::try_from(turbo_fit.get("calibrationAbi")?.as_u64()?).ok()?;
            // sc-22735: the provider's safety check compares this against the identity of the tier
            // it LOADED, so it must be the per-tier entry the fit was graded against — the q4
            // scalar here rejected every bf16/q8 resident render with a handshake mismatch.
            let calibration_fingerprint =
                crate::vram_gate::krea_turbo_calibration_fingerprint(turbo_fit, tier)?.to_owned();
            let gb_to_bytes = |gb: f64| {
                (gb * 1024.0 * 1024.0 * 1024.0)
                    .round()
                    .clamp(0.0, u64::MAX as f64) as u64
            };
            tracing::info!(
                backend = "candle",
                evidence_revision = krea_evidence_revision(),
                reclaimable_gb,
                raw_available_gb = raw_budget.map_or(0.0, |raw| raw.free_gb),
                effective_available_gb = budget.free_gb,
                requested_tier,
                effective_tier = tier,
                strategy = ?selection.strategy,
                "shared memory-strategy selection admitted"
            );
            // sc-17097: the shape now comes from the manifest, which states what the curves were MEASURED
            // under. Reading it back off the provider - as this did - made the safety check compare the
            // provider against itself, so calibration ABI 2's load-shape axis could never fail here.
            let load_shape = crate::vram_gate::krea_turbo_load_shape(turbo_fit)?;
            Some(gen_core::MemoryRunContext {
                selection,
                optimization_authority: gen_core::MemoryOptimizationAuthority::Calibrated,
                calibration_abi,
                calibration_fingerprint,
                load_shape,
                mode: gen_core::MemoryMode::TextToImage,
                has_reference: reference_count > 0,
                use_pid: false,
                has_phases: false,
                geometry: gen_core::MemoryGeometry {
                    width: memory_width,
                    height: memory_height,
                    batch: 1,
                    frames: 1,
                    reference_count,
                },
                reference_resources: None,
                overlay: None,
                budget: gen_core::MemoryBudget {
                    total_bytes: gb_to_bytes(budget.total_gb),
                    committed_bytes: gb_to_bytes((budget.total_gb - budget.free_gb).max(0.0)),
                    reclaimable_bytes: 0,
                    reserved_headroom_bytes: gb_to_bytes(2.0),
                },
                predicted_peak_bytes: gb_to_bytes(predicted_peak_gb),
                cache_state: if reclaimable_gb > 0.0 {
                    gen_core::MemoryCacheState::Warm
                } else {
                    gen_core::MemoryCacheState::Cold
                },
                evidence_revision: krea_evidence_revision(),
                low_res_start: None,
            })
        })
    });
    if !receipt_selector_authoritative {
        apply_request_scoped_candle_residency(use_sequential, &mut generation_memory);
    }
    if sequential_capable && !receipt_selector_authoritative && !krea_turbo_ladder {
        let missing_staged = !candle_equivalent_candidates
            .iter()
            .any(|cand| cand.strategy == gen_core::MemoryStrategy::StagedResidency);
        if let Some(seq_gb) = missing_staged
            .then(|| {
                crate::vram_gate::predicted_sequential_peak_gb_with_adapter_bytes(
                    &request.model_manifest_entry,
                    tier,
                    legacy_gate_overlay_bytes,
                )
            })
            .flatten()
        {
            candle_equivalent_candidates.push(crate::admission::image::CandleEquivalentCandidate {
                strategy: gen_core::MemoryStrategy::StagedResidency,
                parameters: gen_core::MemoryStrategyParameters::default(),
                generation_memory: Some(gen_core::GenerationMemory {
                    stage_residency: true,
                    ..Default::default()
                }),
                context: None,
                predicted_peak_gb: seq_gb,
                admitted_peak_bytes: crate::admission::budget::gib_to_bytes_rounded(seq_gb),
                evidence_basis: sceneworks_core::admission::EvidenceBasis::Floor,
                peak_includes_reserve: true,
                use_sequential: true,
            });
        }
        let missing_resident = use_sequential
            && !candle_equivalent_candidates
                .iter()
                .any(|cand| cand.strategy == gen_core::MemoryStrategy::Resident);
        if let Some(res_gb) = missing_resident.then_some(needed).flatten() {
            candle_equivalent_candidates.push(crate::admission::image::CandleEquivalentCandidate {
                strategy: gen_core::MemoryStrategy::Resident,
                parameters: gen_core::MemoryStrategyParameters::default(),
                generation_memory: None,
                context: None,
                predicted_peak_gb: res_gb,
                admitted_peak_bytes: crate::admission::budget::gib_to_bytes_rounded(res_gb),
                evidence_basis: sceneworks_core::admission::EvidenceBasis::Floor,
                peak_includes_reserve: true,
                use_sequential: false,
            });
        }
    }
    if !candle_allow_streamed_blocks {
        candle_equivalent_candidates.retain(|cand| {
            !cand
                .generation_memory
                .is_some_and(|memory| memory.stream_transformer_blocks)
                && cand.strategy != gen_core::MemoryStrategy::BoundedTransformerResidency
        });
    }
    // SW-7052 / SW-7419: price and admit the resolved Candle image plan through the shared
    // `AdmissionPipeline` (`Plan` phase) with minimum-memory policy before loading weights, then
    // recheck against live worker-local cache/budget state (`Run` phase) inside the cache closure
    // immediately before execution.
    let plan_cache_state = if reclaimable_gb > 0.0 {
        gen_core::MemoryCacheState::Warm
    } else {
        gen_core::MemoryCacheState::Cold
    };
    let refinement_plan_params = crate::admission::image::CandleImageAdmissionParams {
        engine_id,
        tier,
        use_sequential,
        generation_memory,
        context: memory_strategy_context.as_ref(),
        predicted_peak_gb: adapted_peak_gb.or(incurred_peak),
        admitted_peak_bytes: candle_admitted_peak_bytes,
        peak_includes_reserve: candle_peak_includes_reserve,
        raw_budget,
        credited_budget: budget,
        reclaimable_gb,
        reserve_gb: shared_reserve_gb,
        cache_state: plan_cache_state,
        exact_replay: exact_replay_pin.as_ref(),
        equivalent_candidates: &candle_equivalent_candidates,
    };
    let hires_first_pass_plan_params = has_independent_hires_first_pass.then(|| {
        crate::admission::image::CandleImageAdmissionParams {
            engine_id,
            tier,
            use_sequential: hires_first_pass_use_sequential,
            generation_memory: hires_first_pass_generation_memory,
            context: hires_first_pass_memory_context.as_ref(),
            predicted_peak_gb: hires_first_pass_predicted_peak_gb,
            admitted_peak_bytes: hires_first_pass_admitted_peak_bytes,
            peak_includes_reserve: hires_first_pass_peak_includes_reserve,
            raw_budget,
            credited_budget: budget,
            reclaimable_gb,
            reserve_gb: shared_reserve_gb,
            cache_state: plan_cache_state,
            exact_replay: exact_replay_pin.as_ref(),
            equivalent_candidates: &hires_first_pass_equivalent_candidates,
        }
    });
    let candle_plan_passes = crate::admission::image::admit_candle_image_plan_passes_with_minimum(
        &refinement_plan_params,
        hires_first_pass_plan_params.as_ref(),
        cell_minimum.as_ref(),
        cell_minimum.as_ref(),
        candle_allowed_strategies,
    )?;
    if let Some(warning) = candle_plan_passes.refinement.warning.as_ref().or_else(|| {
        candle_plan_passes
            .first_pass
            .as_ref()
            .and_then(|fp| fp.warning.as_ref())
    }) {
        crate::progress::report_memory_warning(api, settings, &job.id, warning).await;
    }
    let candle_plan_execution = candle_plan_passes.refinement;
    let candle_plan_admitted = candle_plan_execution.admitted_plan;
    generation_memory = candle_plan_execution.generation_memory;
    memory_strategy_context = candle_plan_execution.context;
    use_sequential = candle_plan_execution.use_sequential;
    adapted_peak_gb = candle_plan_execution.predicted_peak_gb;
    candle_admitted_peak_bytes = candle_plan_execution.admitted_peak_bytes;
    candle_peak_includes_reserve = candle_plan_execution.peak_includes_reserve;
    let candle_hires_first_pass_plan_admitted =
        if let Some(first_plan_exec) = candle_plan_passes.first_pass {
            hires_first_pass_generation_memory = first_plan_exec.generation_memory;
            hires_first_pass_memory_context = first_plan_exec.context;
            hires_first_pass_use_sequential = first_plan_exec.use_sequential;
            hires_first_pass_predicted_peak_gb = first_plan_exec.predicted_peak_gb;
            hires_first_pass_admitted_peak_bytes = first_plan_exec.admitted_peak_bytes;
            hires_first_pass_peak_includes_reserve = first_plan_exec.peak_includes_reserve;
            Some(first_plan_exec.admitted_plan)
        } else {
            None
        };
    if let Some(peak_gb) = adapted_peak_gb {
        incurred_peak = Some(peak_gb);
    }
    if let Some(selected_strategy) = receipt_priced_selection.as_mut() {
        *selected_strategy = candle_plan_admitted.strategy;
    }
    if !receipt_selector_authoritative {
        apply_request_scoped_candle_residency(use_sequential, &mut generation_memory);
    }
    // Reuse the exact selector spec, including Mage's split text-encoder/VAE component paths. Only
    // the post-selection residency policy and optional ConvRot substitution may differ below.
    let mut spec = shared_contract_spec;
    if w4a8.is_some() {
        refuse_w4a8_block_streaming(generation_memory.as_ref())?;
    }
    spec = apply_declared_candle_image_load_shape(
        engine_id,
        Some(tier),
        shared_admission_mode,
        &request.model_manifest_entry,
        spec,
        use_sequential,
    );
    if use_sequential {
        // Ask the provider (candle FLUX) to load→use→drop each component in phase order (sc-10821).
        spec = spec.with_offload_policy(gen_core::OffloadPolicy::Sequential);
    }
    // Surface the decision before model execution, while the reason for a slow render is still clear,
    // then keep the same compact note on subsequent progress updates. The structured event is the
    // statistics trace; the tracing event remains useful in the worker log. Neither changes admission
    // or tier ordering, and neither creates a dialog/toast UI (Michael's sc-16104 constraint).
    if let Some(disclosure) = auto_tier_streaming.as_ref() {
        raw_settings.insert(
            AUTO_TIER_STREAMING_DISCLOSURE_KEY.to_owned(),
            disclosure.record(),
        );
        tracing::info!(
            job_id = %job.id,
            model = %request.model,
            tier = %disclosure.tier,
            strategy = "bounded_transformer_residency",
            cause = "streaming_transformer_blocks_to_hold_auto_selected_tier",
            measured_materialization_ms_per_block = ?disclosure.measured_materialization_ms_per_block,
            measured_materialization_ms_per_step = ?disclosure.measured_materialization_ms_per_step,
            measurement_source = "sc-16096-rtx-pro-6000-blackwell",
            "streaming transformer blocks to hold the auto-selected tier"
        );
        emit_event(
            "image_memory_strategy_selected",
            disclosure.telemetry(&job.id, &request.model),
        );
        update_job(
            api,
            &job.id,
            image_progress(
                JobStatus::LoadingModel,
                ProgressStage::LoadingModel,
                0.0,
                &disclosure.progress_message("Preparing render."),
                Some(super::slim_step_result(plan)),
                backend,
            ),
        )
        .await?;
    }

    // The registered Z-Image identity route retains the shared, non-fatal likeness post-pass from the
    // retired bespoke stream. This stages only the existing face stack, not an obsolete Z-Image path.
    let likeness_source = resolve_character_image_likeness_source(request, settings, project_path);
    let face_stack_dir = stage_likeness(
        api,
        settings,
        job,
        &request.portable_aux,
        likeness_source.is_some(),
        "registered Candle character_image face-stack staging failed; likeness scores omitted",
    )
    .await;
    let likeness_source = face_stack_dir.as_ref().and(likeness_source);

    // Compile the pre-load request plan in the same owner command as the cached load and run.
    // Count retains the exact existing `(seed, prompt)` relation and one plan per image.
    let eng2_planned = super::render::is_eng2_preload_planned_engine(engine_id);
    let prepare_render_plans: PreparedRenderPlans = if eng2_planned {
        if matches!(engine_id, "flux1_schnell" | "flux1_dev")
            && hires_fix.is_some()
            && spec.ip_adapter.is_none()
        {
            return Err(WorkerError::InvalidPayload(
                "FLUX.1 base rendering does not support Hires.fix refinement".to_owned(),
            ));
        }
        let planning_spec = spec.clone();
        let planning_work = work.clone();
        let planning_negative = negative_prompt.clone();
        let planning_sampler = sampler.clone();
        let planning_scheduler = scheduler.clone();
        let planning_guidance_method = guidance_method.clone();
        let planning_enhance = enhance.clone();
        let planning_batch = native_batch.clone();
        let planning_reference = edit_reference
            .as_ref()
            .or(img2img_reference.as_ref())
            .cloned();
        let planning_edit_refs = edit_refs.clone();
        let planning_edit_ref_alpha = edit_ref_alpha.clone();
        let planning_edit_mask = edit_mask.clone();
        let planning_flux3_references = flux3_references.clone();
        let planning_flux3_layout = flux3_layout.clone();
        let planning_flux_source_image = flux_source_image.clone();
        let planning_lane_controls = lane_controls.clone();
        Box::new(move |planning_cancel| {
            let planning_surface = LaneRgbaSurface {
                multi_reference_alpha: &planning_edit_ref_alpha,
                flux3_references: planning_flux3_references.as_ref(),
                flux3_layout: planning_flux3_layout.as_ref(),
                output_channels: if hires_fix.is_some() {
                    gen_core::OutputChannels::Rgb
                } else {
                    rgba_output_channels
                },
                controls: planning_lane_controls.clone(),
                source_image: planning_flux_source_image.as_ref(),
                prompt_batch: planning_batch.as_ref(),
                ..Default::default()
            };
            let first_pass_enhance = if hires_fix.is_some() {
                PromptEnhance::default()
            } else {
                planning_enhance.clone()
            };
            let planning_work = if planning_batch.is_some() {
                vec![(planning_work[0].0, "")]
            } else {
                planning_work
                    .iter()
                    .map(|(seed, prompt)| (*seed, prompt.as_str()))
                    .collect()
            };
            planning_work
                .into_iter()
                .map(|(seed, item_prompt)| {
                    let candidate = super::render::build_render_request(
                        item_prompt,
                        width,
                        height,
                        seed,
                        steps,
                        guidance,
                        planning_negative.clone(),
                        planning_reference.as_ref(),
                        &planning_edit_refs,
                        planning_edit_mask.as_ref(),
                        true_cfg,
                        planning_sampler.as_deref(),
                        planning_scheduler.as_deref(),
                        scheduler_shift,
                        planning_guidance_method.as_deref(),
                        use_pid,
                        text_style_gain,
                        None,
                        &first_pass_enhance,
                        gen_core::PromptEnhancementSink::default(),
                        gen_core::PreviewSink::default(),
                        &planning_surface,
                        planning_cancel,
                    )?;
                    let Some(hires) = hires_fix else {
                        return super::render::compile_prepared_render(
                            crate::inference_runtime::media(),
                            engine_id,
                            &planning_spec,
                            &candidate,
                            None,
                        );
                    };
                    let refine = hires.refinement_request(
                        &candidate,
                        rgba_output_channels,
                        None,
                        &planning_enhance,
                        gen_core::PromptEnhancementSink::default(),
                        None,
                    );
                    super::render::compile_prepared_render(
                        crate::inference_runtime::media(),
                        engine_id,
                        &planning_spec,
                        &candidate,
                        Some((&refine, &hires)),
                    )
                })
                .collect::<WorkerResult<Vec<_>>>()
        })
    } else {
        Box::new(|_| Ok(Vec::new()))
    };
    // SW-7060 / LANE-3: peak residency is recorded automatically by `generator_cache` into
    // `admission::budget` once the load succeeds, so failed plans never pollute the pool and
    // image lanes perform zero manual `note_loaded_peak` bookkeeping.
    let run_gpu_id = settings.gpu_id.clone();
    let run_warning_runtime = tokio::runtime::Handle::current();
    let run_warning_api = api.clone();
    let run_warning_settings = settings.clone();
    let run_warning_job_id = job.id.clone();
    let (cancel, rx, blocking) = start_cached_gen_stream_with_request_state_using_prepared(
        job.id.clone(),
        engine_id,
        adapter_count,
        spec,
        format!("candle {engine_id} load failed"),
        prepare_render_plans,
        load_generator,
        move |generator,
              cache_state,
              loaded_policy,
              warm_policy,
              external_committed_bytes,
              provider_resident_bytes,
              render_plans,
              tx,
              cancel| {
            if is_ideogram || is_sana || is_sd35 || receipt_selector_authoritative {
                // Receipt-priced providers require the exact pre-load selector result to reach the
                // cached generator. Ideogram may preserve a tighter pre-admitted staged sibling;
                // SANA's cache key must exactly retain the selector's own resident/staged policy.
                //
                // Ideogram/SANA/SD3.5 additionally REQUIRE a pre-load context: for them an absent
                // one is a bug, not a fallback. Chroma and Kolors reach here only when the receipt
                // actually priced the request (`receipt_selector_authoritative`); an uncertified
                // import legitimately produced no receipt and keeps the historical resident path
                // through the `else` arm below.
                if is_ideogram || ideogram46_receipt.is_some() {
                    let context = memory_strategy_context.as_mut().ok_or_else(|| {
                        WorkerError::InvalidPayload(format!(
                            "{engine_id} cache access is missing its exact pre-load memory context"
                        ))
                    })?;
                    crate::candle_memory_strategy::bind_ideogram_cache_execution(
                        context,
                        &mut generation_memory,
                        &mut ideogram_warm_staged,
                        cache_state,
                        loaded_policy.offload_policy,
                    )?;
                    if let Some(first_pass) = hires_first_pass_memory_context.as_mut() {
                        crate::candle_memory_strategy::bind_ideogram_cache_execution(
                            first_pass,
                            &mut hires_first_pass_generation_memory,
                            &mut ideogram_hires_first_warm_staged,
                            cache_state,
                            loaded_policy.offload_policy,
                        )?;
                    }
                } else if is_sana || is_sd35 {
                    let context = memory_strategy_context.as_mut().ok_or_else(|| {
                        WorkerError::InvalidPayload(format!(
                            "{engine_id} cache access is missing its exact pre-load memory context"
                        ))
                    })?;
                    context.cache_state = cache_state;
                    if let Some(first_pass) = hires_first_pass_memory_context.as_mut() {
                        first_pass.cache_state = cache_state;
                    }
                } else {
                    // Chroma/Kolors: `optimized_shared_memory_context` drops a Resident context,
                    // so `None` here means the receipt selected Resident, not that it was silent.
                    if let Some(context) = memory_strategy_context.as_mut() {
                        context.cache_state = cache_state;
                    }
                    if let Some(first_pass) = hires_first_pass_memory_context.as_mut() {
                        first_pass.cache_state = cache_state;
                    }
                }
                // sc-20799: the policy the receipt admitted must EQUAL the policy that loaded, for
                // every receipt-priced family — not only SANA and SD3.5. An admitted staged peak
                // does not bound a resident load, and a warm cache entry can present either shape.
                // Evaluated AFTER the Ideogram warm-staged rebinding above, so the comparison is
                // against the strategy this request will actually execute.
                if let Some(selected_strategy) = receipt_priced_selection {
                    let effective_strategy = memory_strategy_context
                        .as_ref()
                        .map(|context| context.selection.strategy)
                        .unwrap_or(selected_strategy);
                    let selected_staged = (ideogram46_receipt.is_some()
                        && generation_memory.is_some_and(|memory| memory.stage_residency))
                        || effective_strategy == gen_core::MemoryStrategy::StagedResidency
                        || generator
                            .memory_strategy_contract()
                            .is_some_and(|contract| {
                                contract.engages(
                                    effective_strategy,
                                    gen_core::MemoryStrategy::StagedResidency,
                                )
                            });
                    let loaded_staged =
                        loaded_policy.offload_policy == gen_core::OffloadPolicy::Sequential;
                    if selected_staged != loaded_staged {
                        return Err(WorkerError::InvalidPayload(format!(
                            "{engine_id} warm cache policy crossed its exact pre-load selection"
                        )));
                    }
                }
                let stages = generation_memory.is_some_and(|memory| memory.stage_residency);
                warm_policy.settle_with_selection(if stages {
                    crate::execution_planner::GrantOutcome::AlreadyStaged
                } else {
                    crate::execution_planner::GrantOutcome::NoStagedCandidate
                });
                let cache_state_label = match cache_state {
                    gen_core::MemoryCacheState::Cold => "cold",
                    gen_core::MemoryCacheState::Warm => "warm",
                };
                let contract = generator.memory_strategy_contract().ok_or_else(|| {
                    WorkerError::InvalidPayload(format!(
                        "{engine_id} loaded provider omitted its sealed memory contract"
                    ))
                })?;
                if let Some(expected) = &ideogram46_receipt {
                    let loaded = crate::candle_memory_strategy::ideogram_physical_receipt_identity(
                        contract,
                    )?;
                    if &loaded != expected {
                        return Err(WorkerError::InvalidPayload(
                            "Ideogram 4.6 cached weights differ from the admitted native receipt"
                                .into(),
                        ));
                    }
                }
                let facts = contract.asset_facts;
                // Only these three families expose a singular canonical physical receipt to name in
                // the disclosure. Chroma and Kolors seal their identity as an ordered overlay
                // receipt instead, already bound into the selection above; they take the policy
                // guard without minting a second, weaker receipt here.
                if is_ideogram || is_sana || is_sd35 || ideogram46_receipt.is_some() {
                    let physical_receipt = if is_sana {
                        crate::candle_memory_strategy::sana_physical_receipt_identity(
                            engine_id, contract,
                        )?
                    } else if is_sd35 {
                        crate::candle_memory_strategy::sd35_physical_receipt_identity(
                            engine_id, contract,
                        )?
                    } else {
                        crate::candle_memory_strategy::ideogram_physical_receipt_identity(contract)?
                    };
                    let context = memory_strategy_context.as_ref().ok_or_else(|| {
                        WorkerError::InvalidPayload(format!(
                            "{engine_id} cache access is missing its exact pre-load memory context"
                        ))
                    })?;
                    let passes = match hires_first_pass_memory_context.as_ref() {
                        Some(first) => vec![("hires_first", first), ("hires_final", context)],
                        None => vec![("single", context)],
                    };
                    for (pass_identity, pass_context) in passes {
                        let strategy_label = match pass_context.selection.strategy {
                            gen_core::MemoryStrategy::Resident => "resident",
                            gen_core::MemoryStrategy::StagedResidency => "staged_residency",
                            gen_core::MemoryStrategy::BoundedDecode => "bounded_decode",
                            gen_core::MemoryStrategy::BoundedAttention => "bounded_attention",
                            gen_core::MemoryStrategy::BoundedTransformerResidency => {
                                "bounded_transformer_residency"
                            }
                        };
                        let authority_label = match pass_context.optimization_authority {
                            gen_core::MemoryOptimizationAuthority::Resident => "resident",
                            gen_core::MemoryOptimizationAuthority::Estimated => "estimated",
                            gen_core::MemoryOptimizationAuthority::Calibrated => "calibrated",
                        };
                        let carrier =
                            match (&pass_context.mode, pass_context.geometry.reference_count) {
                                (_, 0) => "prompt_only",
                                (gen_core::MemoryMode::Edit, 2) => "reference_mask",
                                _ => "reference",
                            };
                        tracing::info!(
                            event = "image_memory_strategy_selected",
                            route = engine_id,
                            actual_tier = tier,
                            pass = pass_identity,
                            mode = pass_context.mode.as_key(),
                            carrier,
                            reference_count = pass_context.geometry.reference_count,
                            use_pid = pass_context.use_pid,
                            overlay = pass_context.overlay.as_deref().unwrap_or("none"),
                            physical_receipt = physical_receipt.as_str(),
                            strategy = strategy_label,
                            authority = authority_label,
                            cache_state = cache_state_label,
                            predicted_peak_bytes = pass_context.predicted_peak_bytes,
                            base_bytes = facts.base_bytes,
                            conditioning_bytes = facts.conditioning_bytes,
                            transformer_bytes = facts.transformer_bytes,
                            decoder_bytes = facts.decoder_bytes,
                            overlay_bytes = facts.overlay_bytes,
                            external_committed_bytes,
                            evidence_revision = %pass_context.evidence_revision,
                            "exact receipt-backed image memory strategy selected"
                        );
                        emit_event(
                            "image_memory_strategy_selected",
                            serde_json::json!({
                                "backend": "candle",
                                "route": engine_id,
                                "actualTier": tier,
                                "passIdentity": pass_identity,
                                "mode": pass_context.mode.as_key(),
                                "carrier": carrier,
                                "referenceCount": pass_context.geometry.reference_count,
                                "geometry": {
                                    "width": pass_context.geometry.width,
                                    "height": pass_context.geometry.height,
                                    "batch": pass_context.geometry.batch,
                                    "frames": pass_context.geometry.frames,
                                },
                                "usePid": pass_context.use_pid,
                                "overlay": pass_context.overlay.clone(),
                                "physicalReceipt": physical_receipt.clone(),
                                "strategy": strategy_label,
                                "authority": authority_label,
                                "cacheState": cache_state_label,
                                "predictedPeakBytes": pass_context.predicted_peak_bytes,
                                "physicalFloor": {
                                    "baseBytes": facts.base_bytes,
                                    "conditioningBytes": facts.conditioning_bytes,
                                    "transformerBytes": facts.transformer_bytes,
                                    "decoderBytes": facts.decoder_bytes,
                                    "overlayBytes": facts.overlay_bytes,
                                },
                                "evidenceRevision": pass_context.evidence_revision.clone(),
                            }),
                        );
                    }
                }
            } else {
                warm_policy.decline(
                    crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory,
                );
            }
            // SW-7052 (APP-4): re-probe live VRAM inside the cache closure (`Run` phase), recheck
            // the Plan-admitted plan against live worker-local cache/budget state, and synchronize
            // execution controls directly from the Run-admitted plan.
            if let Some(matched) = memory_strategy_context.as_ref().and_then(|ctx| {
                candle_equivalent_candidates.iter().find(|cand| {
                    cand.strategy == ctx.selection.strategy
                        && cand.parameters == ctx.selection.parameters
                })
            }) {
                candle_peak_includes_reserve = matched.peak_includes_reserve;
                candle_admitted_peak_bytes = Some(matched.admitted_peak_bytes);
            }
            if let Some(matched) = hires_first_pass_memory_context.as_ref().and_then(|ctx| {
                hires_first_pass_equivalent_candidates.iter().find(|cand| {
                    cand.strategy == ctx.selection.strategy
                        && cand.parameters == ctx.selection.parameters
                })
            }) {
                hires_first_pass_peak_includes_reserve = matched.peak_includes_reserve;
                hires_first_pass_admitted_peak_bytes = Some(matched.admitted_peak_bytes);
                hires_first_pass_predicted_peak_gb = Some(matched.predicted_peak_gb);
                hires_first_pass_use_sequential = matched.use_sequential;
            }
            let live_raw_budget =
                crate::admission::budget::probe_candle_vram_fresh_blocking(&run_gpu_id).ok();
            let run_reserve_fallback = if shared_reserve_gb > 0.0 {
                shared_reserve_gb
            } else {
                live_raw_budget.map_or(0.0, crate::vram_gate::ladder_reserve_gb)
            };
            let run_budget = crate::admission::image::resolve_candle_run_vram_budget(
                live_raw_budget,
                cache_state,
                provider_resident_bytes,
                generator.retained_weight_bytes(),
                reclaimable_gb,
                run_reserve_fallback,
            );
            let loaded_staged = loaded_policy.offload_policy == gen_core::OffloadPolicy::Sequential;
            let run_equivalent_candidates: Vec<_> = candle_equivalent_candidates
                .iter()
                .filter(|candidate| {
                    !receipt_selector_authoritative || candidate.use_sequential == loaded_staged
                })
                .cloned()
                .collect();
            let hires_first_pass_run_candidates: Vec<_> = hires_first_pass_equivalent_candidates
                .iter()
                .filter(|candidate| {
                    !receipt_selector_authoritative || candidate.use_sequential == loaded_staged
                })
                .cloned()
                .collect();
            let refinement_run_params = crate::admission::image::CandleImageAdmissionParams {
                engine_id,
                tier,
                use_sequential,
                generation_memory,
                context: memory_strategy_context.as_ref(),
                predicted_peak_gb: adapted_peak_gb.or(incurred_peak),
                admitted_peak_bytes: candle_admitted_peak_bytes,
                peak_includes_reserve: candle_peak_includes_reserve,
                raw_budget: run_budget.raw_budget,
                credited_budget: run_budget.credited_budget,
                reclaimable_gb: run_budget.reclaimable_gb,
                reserve_gb: run_budget.reserve_gb,
                cache_state,
                exact_replay: exact_replay_pin.as_ref(),
                equivalent_candidates: &run_equivalent_candidates,
            };
            let hires_first_pass_run_params =
                candle_hires_first_pass_plan_admitted
                    .as_ref()
                    .map(|first_plan| {
                        (
                            first_plan,
                            crate::admission::image::CandleImageAdmissionParams {
                                engine_id,
                                tier,
                                use_sequential: hires_first_pass_use_sequential,
                                generation_memory: hires_first_pass_generation_memory,
                                context: hires_first_pass_memory_context.as_ref(),
                                predicted_peak_gb: hires_first_pass_predicted_peak_gb,
                                admitted_peak_bytes: hires_first_pass_admitted_peak_bytes,
                                peak_includes_reserve: hires_first_pass_peak_includes_reserve,
                                raw_budget: run_budget.raw_budget,
                                credited_budget: run_budget.credited_budget,
                                reclaimable_gb: run_budget.reclaimable_gb,
                                reserve_gb: run_budget.reserve_gb,
                                cache_state,
                                exact_replay: exact_replay_pin.as_ref(),
                                equivalent_candidates: &hires_first_pass_run_candidates,
                            },
                        )
                    });
            let admitted_passes =
                crate::admission::image::admit_candle_image_run_passes_with_minimum(
                    &candle_plan_admitted,
                    &refinement_run_params,
                    hires_first_pass_run_params
                        .as_ref()
                        .map(|(plan, params)| (*plan, params)),
                    cell_minimum.as_ref(),
                    cell_minimum.as_ref(),
                    candle_allowed_strategies,
                )?;
            if let Some(warning) = admitted_passes
                .refinement
                .warning
                .as_ref()
                .or_else(|| {
                    admitted_passes
                        .first_pass
                        .as_ref()
                        .and_then(|fp| fp.warning.as_ref())
                })
                .cloned()
            {
                crate::progress::spawn_report_memory_warning(
                    &run_warning_runtime,
                    run_warning_api.clone(),
                    run_warning_settings.clone(),
                    run_warning_job_id.clone(),
                    warning,
                );
            }
            let admitted_run = admitted_passes.refinement;
            let run_admitted_plan = admitted_run.admitted_plan;
            generation_memory = admitted_run.generation_memory;
            memory_strategy_context = admitted_run.context;
            if let Some(first_pass_run) = admitted_passes.first_pass {
                hires_first_pass_generation_memory = first_pass_run.generation_memory;
                hires_first_pass_memory_context = first_pass_run.context;
            }
            let scorer = match (&face_stack_dir, &likeness_source) {
                (Some(dir), Some((source, _))) => {
                    crate::face_likeness::build_face_likeness_scorer(dir, source)?
                }
                _ => None,
            };
            let likeness_source_ref = likeness_source.as_ref().map(|(_, id)| id.clone());
            // A native prompt batch (sc-25681) is ONE engine call over every image of the job,
            // admitted against its `prompts × count` batch (`batch_overlay_bytes` above).
            if let Some(batch) = native_batch.as_ref() {
                let seed = work[0].0;
                return drive_native_prompt_batch(
                    tx,
                    seed,
                    batch.images() as usize,
                    |preview, on_progress| {
                        let warnings = std::cell::RefCell::new(Vec::new());
                        let adapter_apply_reports = std::cell::RefCell::new(Vec::new());
                        let prefix_kv_cache_report = std::cell::RefCell::new(None);
                        let execution_report = std::cell::RefCell::new(None);
                        let pag_report = std::cell::RefCell::new(None);
                        let nag_report = std::cell::RefCell::new(None);
                        let low_res_start_report = std::cell::RefCell::new(None);
                        let step_cache_report = std::cell::RefCell::new(None);
                        let images = render_on_surface(
                            generator,
                            "",
                            width,
                            height,
                            seed,
                            steps,
                            guidance,
                            negative_prompt.clone(),
                            None,
                            &[],
                            None,
                            true_cfg,
                            sampler.as_deref(),
                            scheduler.as_deref(),
                            scheduler_shift,
                            guidance_method.as_deref(),
                            use_pid,
                            text_style_gain,
                            generation_memory,
                            memory_strategy_context.as_ref(),
                            &enhance,
                            gen_core::PromptEnhancementSink::default(),
                            preview,
                            &LaneRgbaSurface {
                                multi_reference_alpha: &[],
                                flux3_references: None,
                                flux3_layout: None,
                                output_channels: rgba_output_channels,
                                controls: lane_controls.clone(),
                                warnings: Some(&warnings),
                                adapter_apply_reports: Some(&adapter_apply_reports),
                                prefix_kv_cache: Some(&prefix_kv_cache_report),
                                execution_report: Some(&execution_report),
                                pag_report: Some(&pag_report),
                                nag_report: Some(&nag_report),
                                low_res_start_report: Some(&low_res_start_report),
                                step_cache_report: Some(&step_cache_report),
                                source_image: None,
                                ref_mods: None,
                                prompt_batch: Some(batch),
                                render_plan: render_plans.first().and_then(PreparedRender::pass),
                            },
                            &cancel,
                            on_progress,
                        )?;
                        let mut facts = lane_controls::image_facts(
                            &warnings.take(),
                            &adapter_identities,
                            &adapter_apply_reports.take(),
                            crate::execution_planner::prefix_kv_cache_record(
                                prefix_kv_cache_plan,
                                prefix_kv_cache_report.take().as_ref(),
                            ),
                        )
                        .unwrap_or_default();
                        sceneworks_core::admission::stamp_memory_decision(
                            &mut facts,
                            &run_admitted_plan,
                        );
                        if let Some(report) = execution_report.take() {
                            report.insert_image_facts(&mut facts)?;
                        }
                        lane_controls::record_pag_execution_report(
                            &mut facts,
                            pag_report.take().as_ref(),
                        );
                        lane_controls::record_nag_execution_report(
                            &mut facts,
                            nag_report.take().as_ref(),
                        );
                        lane_controls::record_low_res_start_execution_report(
                            &mut facts,
                            low_res_start_report.take().as_ref(),
                        );
                        lane_controls::record_step_cache_execution_report(
                            &mut facts,
                            step_cache_report.take().as_ref(),
                        );
                        lane_controls::record_chained_denoise_passes_receipt(
                            &mut facts,
                            lane_controls.chained_denoise_passes.as_ref(),
                            seed as u64,
                            0,
                            steps,
                            sampler.as_deref().unwrap_or("default"),
                            scheduler.as_deref().unwrap_or("default"),
                            guidance,
                            "candle",
                            Some(generator.descriptor().id.to_owned()),
                            &adapter_identities,
                            None,
                        );
                        Ok((images, (!facts.is_empty()).then_some(facts)))
                    },
                );
            }
            drive_gen_items_scored_reported(
                tx,
                work,
                move |index, (seed, prompt), preview, prompt_enhancement, on_progress| {
                    // This image's non-fatal engine warnings (sc-25681), reported with its asset.
                    let warnings = std::cell::RefCell::new(Vec::new());
                    let adapter_apply_reports = std::cell::RefCell::new(Vec::new());
                    // ...and the prefix-KV-cache path its render reports (epic 25899).
                    let prefix_kv_cache_report = std::cell::RefCell::new(None);
                    let execution_report = std::cell::RefCell::new(None);
                    let pag_report = std::cell::RefCell::new(None);
                    let nag_report = std::cell::RefCell::new(None);
                    let low_res_start_report = std::cell::RefCell::new(None);
                    let step_cache_report = std::cell::RefCell::new(None);
                    let render = |seed: i64, on_progress: &mut dyn FnMut(Progress)| {
                        let surface = LaneRgbaSurface {
                            multi_reference_alpha: &edit_ref_alpha,
                            flux3_references: flux3_references.as_ref(),
                            flux3_layout: flux3_layout.as_ref(),
                            output_channels: rgba_output_channels,
                            controls: lane_controls.clone(),
                            warnings: Some(&warnings),
                            adapter_apply_reports: Some(&adapter_apply_reports),
                            prefix_kv_cache: Some(&prefix_kv_cache_report),
                            execution_report: Some(&execution_report),
                            pag_report: Some(&pag_report),
                            nag_report: Some(&nag_report),
                            low_res_start_report: Some(&low_res_start_report),
                            step_cache_report: Some(&step_cache_report),
                            source_image: flux_source_image.as_ref(),
                            ref_mods: ref_mods.as_ref(),
                            prompt_batch: None,
                            render_plan: render_plans.get(index).and_then(PreparedRender::pass),
                        };
                        if let Some(hires) = hires_fix {
                            let base_request = super::render::build_render_request(
                                &prompt,
                                width,
                                height,
                                seed,
                                steps,
                                guidance,
                                negative_prompt.clone(),
                                // Ideogram edit source (edit_image) OR the Krea 2 Turbo img2img init (sc-10134) —
                                // mutually exclusive by mode/family; whichever resolved seeds the single
                                // `Conditioning::Reference` slot.
                                edit_reference.as_ref().or(img2img_reference.as_ref()),
                                &edit_refs,
                                edit_mask.as_ref(),
                                true_cfg,
                                // Per-payload sampler / scheduler / schedule-shift (sc-7127), already N3-guarded
                                // against this family's advertised surface above. RealVisXL Lightning forces
                                // `lightning`; most candle families advertise only their default until P4, so an
                                // unsupported request was dropped to `None` (the engine default) before reaching here.
                                sampler.as_deref(),
                                scheduler.as_deref(),
                                scheduler_shift,
                                // Guidance method, N3-guarded against this family's advertised surface above
                                // (sc-7448). candle adopts cfg_pp/cfg_rescale/apg in P4; until then an unsupported
                                // method was already dropped to `None` (the engine default) before reaching here.
                                guidance_method.as_deref(),
                                // Per-generation PiD decode (epic 7840): route the final latent through the
                                // `spec.pid` super-resolving student when resolved (opt-in + snapshots cached),
                                // else the native VAE. Every candle image provider reads `spec.pid` (sc-7853), so
                                // the whole off-Mac catalog honors the toggle in lockstep with `spec.pid` above.
                                use_pid,
                                text_style_gain,
                                hires_first_pass_generation_memory.or(generation_memory),
                                &PromptEnhance::default(),
                                gen_core::PromptEnhancementSink::default(),
                                preview.clone(),
                                &surface,
                                &cancel,
                            )?;
                            render_hires_multi_pass_on_surface(
                                generator,
                                base_request,
                                &hires,
                                render_plans.get(index).and_then(PreparedRender::multi_pass),
                                generation_memory,
                                hires_first_pass_memory_context.as_ref(),
                                memory_strategy_context.as_ref(),
                                &enhance,
                                prompt_enhancement.for_prompt(&prompt),
                                &surface,
                                on_progress,
                            )
                        } else {
                            generate_one_on_surface(
                                generator,
                                &prompt,
                                width,
                                height,
                                seed,
                                steps,
                                guidance,
                                negative_prompt.clone(),
                                edit_reference.as_ref().or(img2img_reference.as_ref()),
                                &edit_refs,
                                edit_mask.as_ref(),
                                true_cfg,
                                sampler.as_deref(),
                                scheduler.as_deref(),
                                scheduler_shift,
                                guidance_method.as_deref(),
                                use_pid,
                                text_style_gain,
                                generation_memory,
                                memory_strategy_context.as_ref(),
                                &enhance,
                                prompt_enhancement.for_prompt(&prompt),
                                preview.clone(),
                                &surface,
                                &cancel,
                                on_progress,
                            )
                        }
                    };
                    // Ideogram 4 placeholder detect-and-reseed (sc-6858, parity with the macOS
                    // `generate_stream` net, sc-6501): the caption guard above makes it rare, but a residual
                    // "Image blocked by safety filter" placeholder can still occur even with a caption.
                    // Detect via the baked-text heuristic and reseed transparently, keeping the first clean
                    // render. Gated to Ideogram 4; a no-op for every other candle family, for turbo (CFG-free,
                    // cannot produce it), and for an edit (the output is anchored to a real source latent, so
                    // `looks_like_placeholder` returns false).
                    let initial = render(seed, on_progress)?;
                    let (final_seed, out_w, out_h, pixels) = recover_ideogram_placeholder(
                        is_ideogram,
                        seed,
                        &cancel,
                        initial,
                        |retry_seed| render(retry_seed, on_progress),
                    )?;
                    let face_likeness = scorer
                        .as_ref()
                        .map(|scorer| {
                            crate::face_likeness::score_generated_image(
                                Some(scorer),
                                &Image {
                                    width: out_w,
                                    height: out_h,
                                    pixels: pixels.clone(),
                                },
                                likeness_source_ref.as_deref(),
                            )
                        })
                        .transpose()?
                        .flatten();
                    // The image's provenance facts (sc-25681): engine warnings, and each adapter's
                    // identity joined with the engine's own applied/skipped report.
                    let mut facts = lane_controls::image_facts(
                        &warnings.take(),
                        &adapter_identities,
                        &adapter_apply_reports.take(),
                        crate::execution_planner::prefix_kv_cache_record(
                            prefix_kv_cache_plan,
                            prefix_kv_cache_report.take().as_ref(),
                        ),
                    )
                    .unwrap_or_default();
                    sceneworks_core::admission::stamp_memory_decision(
                        &mut facts,
                        &run_admitted_plan,
                    );
                    if let Some(report) = execution_report.take() {
                        report.insert_image_facts(&mut facts)?;
                    }
                    lane_controls::record_pag_execution_report(
                        &mut facts,
                        pag_report.take().as_ref(),
                    );
                    lane_controls::record_nag_execution_report(
                        &mut facts,
                        nag_report.take().as_ref(),
                    );
                    lane_controls::record_low_res_start_execution_report(
                        &mut facts,
                        low_res_start_report.take().as_ref(),
                    );
                    lane_controls::record_step_cache_execution_report(
                        &mut facts,
                        step_cache_report.take().as_ref(),
                    );
                    lane_controls::record_chained_denoise_passes_receipt(
                        &mut facts,
                        lane_controls.chained_denoise_passes.as_ref(),
                        seed as u64,
                        index as u32,
                        steps,
                        sampler.as_deref().unwrap_or("default"),
                        scheduler.as_deref().unwrap_or("default"),
                        guidance,
                        "candle",
                        Some(generator.descriptor().id.to_owned()),
                        &adapter_identities,
                        None,
                    );
                    if let Some(references) = flux3_references.as_ref() {
                        facts.insert(
                            flux3_references::FACT_KEY.to_owned(),
                            references.image_fact((out_w, out_h)),
                        );
                    }
                    if let Some(layout) = flux3_layout.as_ref() {
                        facts.insert("flux3Layout".to_owned(), layout.image_fact());
                    }
                    if !facts.is_empty() {
                        prompt_enhancement.send_image_facts(facts);
                    }
                    Ok(Some((final_seed, out_w, out_h, pixels, face_likeness)))
                },
            )
        },
    );

    consume_gen_events_with_disclosure(
        api,
        settings,
        job,
        plan,
        project_path,
        backend,
        adapter_label,
        &raw_settings,
        auto_tier_streaming.as_ref(),
        total,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

/// Whether the Candle capability downtier must keep the resolved tier: an explicit pick
/// (`mlxQuantizeExplicit`, or any `mlxQuantize` on the FLUX.1 packed turnkeys), or a portable job
/// whose verified binding froze a tier. The latter is served in place from the hub snapshot, so a
/// downtier would load a sibling tier the guard never verified; such a job is gated as bound
/// (fits, or is refused before load).
/// A W4A8 transformer loads resident — whole, or in the sequential heavy phase of a staged load.
/// Its packed projections have no transformer block-streaming form, so a memory selection that
/// would stream blocks is refused here, typed and before any load, instead of reaching the
/// loader's own refusal after conditioning has run (SW-6135).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn refuse_w4a8_block_streaming(
    memory: Option<&gen_core::GenerationMemory>,
) -> WorkerResult<()> {
    if memory.is_some_and(|memory| memory.stream_transformer_blocks) {
        return Err(WorkerError::InvalidPayload(format!(
            "krea_2_turbo: a W4A8 transformer loads resident (whole or staged); its packed \
             projections have no transformer block-streaming form \
             ({} is unsupported for this tier)",
            sceneworks_core::image_request::BLOCK_STREAMING_RUNG
        )));
    }
    Ok(())
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn candle_resolved_tier_pick_is_exact(request: &ImageRequest) -> bool {
    (matches!(request.model.as_str(), "flux_schnell" | "flux_dev")
        && request
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved")
            .mlx_quantize
            .is_some())
        || request
            .advanced_bool("mlxQuantizeExplicit")
            .unwrap_or(false)
        || request.portable_aux.bound_tier().is_some()
}

#[cfg(test)]
pub(crate) fn candle_tier_pick_is_exact(model: &str, advanced: &crate::JsonObject) -> bool {
    (matches!(model, "flux_schnell" | "flux_dev") && advanced.contains_key("mlxQuantize"))
        || advanced
            .get("mlxQuantizeExplicit")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
        || sceneworks_core::payload_util::portable_bound_tier_bits(advanced).is_some()
}
