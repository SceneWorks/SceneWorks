use super::conditioning::build_ordered_reference_conditioning;
use super::flux3_references;
use super::geometry::fit_engine_image;
use super::lane_controls;
use super::resolve_family;
use super::CancelFlag;
use super::Conditioning;
use super::GenerationOutput;
use super::GenerationRequest;
use super::Generator;
use super::Image;
use super::ImageRequest;
use super::Progress;
use super::PromptEnhance;
use crate::WorkerError;
use crate::WorkerResult;
use gen_core::generator::{ExecutionIdentity, ExecutionUnavailable};

/// The persisted execution report for one output. Ordinary renders preserve the provider's exact
/// existing JSON shape; hires-fix outputs carry both completed provider stages in render order.
#[derive(serde::Serialize)]
#[serde(untagged)]
pub(crate) enum WorkerExecutionReport {
    Provider(ExecutionIdentity),
    HiresFix(HiresExecutionReport),
}

impl WorkerExecutionReport {
    pub(crate) fn insert_image_facts(self, facts: &mut crate::JsonObject) -> WorkerResult<()> {
        if let Self::HiresFix(report) = &self {
            facts.insert(
                "workerExecutionStages".into(),
                serde_json::to_value(&report.stages).map_err(WorkerError::Json)?,
            );
        }
        facts.insert(
            "workerExecutionReport".into(),
            serde_json::to_value(self).map_err(WorkerError::Json)?,
        );
        Ok(())
    }
}

#[derive(serde::Serialize)]
pub(crate) struct HiresExecutionReport {
    state: &'static str,
    reason: ExecutionUnavailable,
    stages: [HiresExecutionStage; 2],
}

#[derive(serde::Serialize)]
pub(crate) struct HiresExecutionStage {
    stage: &'static str,
    execution: ExecutionIdentity,
}

/// A final PNG is produced by two independent provider calls with a worker resize between them.
/// The stage identities remain inspectable, while no single provider identity may claim that the
/// composite can be replayed exactly. The stage count and order are checked before publication.
pub(super) fn completed_hires_report(
    stages: Vec<(&'static str, WorkerExecutionReport)>,
) -> WorkerResult<WorkerExecutionReport> {
    let [base, refine]: [(&'static str, WorkerExecutionReport); 2] =
        stages.try_into().map_err(|_| {
            WorkerError::Engine("hires-fix needs exactly two completed stage reports".into())
        })?;
    let (
        WorkerExecutionReport::Provider(base_execution),
        WorkerExecutionReport::Provider(refine_execution),
    ) = (base.1, refine.1)
    else {
        return Err(WorkerError::Engine(
            "hires-fix stage reports must come from provider calls".into(),
        ));
    };
    if base.0 != "base" || refine.0 != "refine" {
        return Err(WorkerError::Engine(
            "hires-fix stage reports are out of order".into(),
        ));
    }
    Ok(WorkerExecutionReport::HiresFix(HiresExecutionReport {
        state: "unavailable",
        reason: ExecutionUnavailable {
            code: "hires_fix_composite_replay_unavailable".into(),
            detail: "the final image combines a base render, a worker image resize, and an independent refinement render; no exact composite replay contract is available".into(),
            missing_facts: vec!["cross-stage resize and reference handoff replay contract".into()],
        },
        stages: [
            HiresExecutionStage { stage: "base", execution: base_execution },
            HiresExecutionStage { stage: "refine", execution: refine_execution },
        ],
    }))
}
/// Generate one image (RGB8) at the given seed; `on_progress` streams denoise steps.
/// `guidance` is `None` for distilled variants (the engine rejects it on them).
///
/// `reference` is the optional identity img2img-init (sc-3619): `(image, strength)` adds a
/// `Reference` conditioning that seeds the denoise from the reference latents — the plain
/// (no-ControlNet) Z-Image reference-without-pose path, reusing the same engine img2img the
/// strict-pose tier already drives. `None` → plain txt2img. `enhance` carries the optional
/// caption-upsampling settings (sc-6135; only FLUX.2-dev acts on them).
///
/// Production renders go through [`generate_one_on_surface`]; this RGB-surface form is the one the
/// engine smokes drive.
#[cfg(all(test, target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn generate_one(
    generator: &dyn Generator,
    prompt: &str,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    guidance: Option<f32>,
    negative_prompt: Option<String>,
    reference: Option<&(Image, f32)>,
    multi_references: &[Image],
    edit_mask: Option<&Image>,
    true_cfg: Option<f32>,
    sampler: Option<&str>,
    scheduler: Option<&str>,
    scheduler_shift: Option<f32>,
    // The guidance method (epic 7434 P5, sc-7448): `None` is the engine default (N1 no-op); a value
    // is already N3-normalized against the descriptor's `supported_guidance_methods` by the caller.
    guidance_method: Option<&str>,
    // Per-generation PiD super-resolving decode (epic 7840, sc-7849). Must be `true` only when the
    // generator was loaded with `LoadSpec::with_pid` (the engine rejects a mismatch); the caller keeps
    // the two in lockstep. The candle path passes `false` (candle PiD is Phase 4, sc-7853).
    use_pid: bool,
    // Krea "text style" tap-reweight gain (sc-11878) — `None` for every non-Krea family (the engine
    // ignores the field regardless). The caller resolves it from the manifest `textStyleGain` slider +
    // `advanced` only when the model declares the control, so a non-Krea render passes `None`.
    text_style_gain: Option<f32>,
    // Quality-preserving, request-scoped memory adaptations selected by the candle Krea Turbo fit
    // ladder. `None` is the historical path for every other provider and unconstrained Krea jobs.
    memory: Option<gen_core::GenerationMemory>,
    memory_strategy_context: Option<&gen_core::MemoryRunContext>,
    enhance: &PromptEnhance,
    prompt_enhancement: gen_core::PromptEnhancementSink,
    // Live denoise preview (epic 16624, sc-16904): forwarded frames reach the job's progress
    // stream. Inert for engines that don't emit; the default sink costs one branch per step.
    preview: gen_core::PreviewSink,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<(u32, u32, Vec<u8>)> {
    generate_one_on_surface(
        generator,
        prompt,
        width,
        height,
        seed,
        steps,
        guidance,
        negative_prompt,
        reference,
        multi_references,
        edit_mask,
        true_cfg,
        sampler,
        scheduler,
        scheduler_shift,
        guidance_method,
        use_pid,
        text_style_gain,
        memory,
        memory_strategy_context,
        enhance,
        prompt_enhancement,
        preview,
        &LaneRgbaSurface::default(),
        cancel,
        on_progress,
    )
}

/// The four-channel surface of one generic-lane render (sc-24111 / sc-24113 S4 contract).
///
/// `Default` is the historical three-channel lane, byte-identical: no reference carries alpha and
/// the request asks for `OutputChannels::Rgb`. Only a model whose descriptor advertises
/// `supports_alpha_output` / `ReferenceRgba` (Qwen-Image 2.1) ever gets a non-default value.
#[derive(Default)]
pub(crate) struct LaneRgbaSurface<'a> {
    /// The alpha plane of each `multi_references` entry, positionally; `None` (or a missing entry)
    /// is an ordinary RGB reference. An entry that carries one is sent as
    /// `Conditioning::ReferenceRgba`, UN-flattened, because the VAE encodes all four channels.
    pub(crate) multi_reference_alpha: &'a [Option<image::GrayImage>],
    /// The one trusted FLUX.3 owned-asset resolution used for admission and rendering. Its
    /// original RGB/RGBA carriers and optional size intent must not pass through img2img slots.
    pub(crate) flux3_references: Option<&'a flux3_references::ResolvedReferences>,
    /// Caption-only box controls, validated against those same owned reference slots before load.
    pub(crate) flux3_layout: Option<&'a flux3_references::ResolvedLayout>,
    /// `GenerationRequest::output_channels`. `Rgba` makes the provider answer with
    /// `GenerationOutput::ImagesRgba`, whose four channels the egress types as an RGBA PNG.
    pub(crate) output_channels: gen_core::OutputChannels,
    /// The request controls beyond the positional knobs (sc-25681): CFG interval and
    /// caption-overflow policy, resolved and refused by [`lane_controls`]. `Default` = the
    /// engine's own for every model that declares none.
    pub(crate) controls: lane_controls::LaneRequestControls,
    /// Where the render's non-fatal engine warnings (`GenerationReport::warnings`, e.g. Iris's
    /// `caption_truncated`) are collected for the image's provenance. `None` discards them, as
    /// the lane always has for providers that report none.
    pub(crate) warnings: Option<&'a std::cell::RefCell<Vec<gen_core::GenerationWarning>>>,
    /// Where the render's `GenerationReport::adapter_apply_reports` are collected for the image's
    /// provenance (`SW-6981`). `None` discards them.
    pub(crate) adapter_apply_reports:
        Option<&'a std::cell::RefCell<Vec<gen_core::AdapterApplyReport>>>,
    /// Where the render's `GenerationReport::prefix_kv_cache` — the prefix-KV-cache path that
    /// actually RAN, its cache bytes and any shed-over-priced-bound overflow (epic 25899) — is
    /// collected for the image's provenance and the job record. `None` discards it; a provider
    /// with no cache reports none.
    pub(crate) prefix_kv_cache:
        Option<&'a std::cell::RefCell<Option<gen_core::PrefixKvCacheReport>>>,
    /// Where the render's `GenerationReport::pag` — the Perturbed-Attention Guidance receipt that
    /// actually RAN (`pagExecutionReport`, SW-7180) — is collected for the image's provenance.
    pub(crate) pag_report: Option<&'a std::cell::RefCell<Option<gen_core::PagExecutionReport>>>,
    pub(crate) nag_report: Option<&'a std::cell::RefCell<Option<gen_core::NagExecutionReport>>>,
    /// Where the render's `GenerationReport::low_res_start` — the two-phase Low-Resolution Start
    /// trajectory receipt (`lowResStartExecutionReport`, SW-6942) — is collected for provenance.
    pub(crate) low_res_start_report:
        Option<&'a std::cell::RefCell<Option<gen_core::LowResStartExecutionReport>>>,
    /// Where the render's `GenerationReport::step_cache` — observed diffusion step-cache skipped
    /// vs evaluated step telemetry (`stepCacheExecutionReport`, SW-7444) — is collected.
    pub(crate) step_cache_report:
        Option<&'a std::cell::RefCell<Option<gen_core::StepCacheTelemetry>>>,
    /// Ordinary img2img input for providers that consume `GenerationRequest::source_image`.
    pub(crate) source_image: Option<&'a (Image, f32)>,
    /// Request-local completed provider report; a caller forwards it with the
    /// output instead of reading mutable generator state after another render.
    pub(crate) execution_report: Option<&'a std::cell::RefCell<Option<WorkerExecutionReport>>>,
    /// The saved RefMods a MiniMax-H3-Image render conditions on (SW-7367), appended after every
    /// native reference, with the step curve that re-mixes both. `None` when neither applies.
    pub(crate) ref_mods: Option<&'a crate::ref_mod_conditioning::ImageRefMods>,
    /// A native prompt batch (sc-25681): the request carries `prompt_batch` + `count` instead of
    /// one prompt, and the engine returns every image of the batch. `None` everywhere else.
    pub(crate) prompt_batch: Option<&'a lane_controls::NativePromptBatch>,
    /// The exact owner-local plan compiled before the generator was loaded.
    pub(crate) render_plan: Option<&'a gen_core::RenderPlan>,
}

/// [`generate_one`] with an explicit [`LaneRgbaSurface`].
#[allow(clippy::too_many_arguments)]
pub(super) fn generate_one_on_surface(
    generator: &dyn Generator,
    prompt: &str,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    guidance: Option<f32>,
    negative_prompt: Option<String>,
    reference: Option<&(Image, f32)>,
    multi_references: &[Image],
    edit_mask: Option<&Image>,
    true_cfg: Option<f32>,
    sampler: Option<&str>,
    scheduler: Option<&str>,
    scheduler_shift: Option<f32>,
    guidance_method: Option<&str>,
    use_pid: bool,
    text_style_gain: Option<f32>,
    memory: Option<gen_core::GenerationMemory>,
    memory_strategy_context: Option<&gen_core::MemoryRunContext>,
    enhance: &PromptEnhance,
    prompt_enhancement: gen_core::PromptEnhancementSink,
    preview: gen_core::PreviewSink,
    surface: &LaneRgbaSurface<'_>,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<(u32, u32, Vec<u8>)> {
    let images = render_on_surface(
        generator,
        prompt,
        width,
        height,
        seed,
        steps,
        guidance,
        negative_prompt,
        reference,
        multi_references,
        edit_mask,
        true_cfg,
        sampler,
        scheduler,
        scheduler_shift,
        guidance_method,
        use_pid,
        text_style_gain,
        memory,
        memory_strategy_context,
        enhance,
        prompt_enhancement,
        preview,
        surface,
        cancel,
        on_progress,
    )?;
    exactly_one_image(images)
}

/// The one image of a single-image render; a missing or extra image is an engine error.
fn exactly_one_image(images: Vec<(u32, u32, Vec<u8>)>) -> WorkerResult<(u32, u32, Vec<u8>)> {
    match images.len() {
        1 => Ok(images.into_iter().next().expect("one image checked")),
        count => Err(WorkerError::Engine(format!(
            "single-image render returned {count} images"
        ))),
    }
}

/// The one generic-lane engine call: builds the request (one `prompt`, or the surface's native
/// `prompt_batch` + `count`) and returns EVERY image the engine produced, in engine order.
#[allow(clippy::too_many_arguments)]
pub(super) fn render_on_surface(
    generator: &dyn Generator,
    prompt: &str,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    guidance: Option<f32>,
    negative_prompt: Option<String>,
    reference: Option<&(Image, f32)>,
    multi_references: &[Image],
    edit_mask: Option<&Image>,
    true_cfg: Option<f32>,
    sampler: Option<&str>,
    scheduler: Option<&str>,
    scheduler_shift: Option<f32>,
    guidance_method: Option<&str>,
    use_pid: bool,
    text_style_gain: Option<f32>,
    memory: Option<gen_core::GenerationMemory>,
    memory_strategy_context: Option<&gen_core::MemoryRunContext>,
    enhance: &PromptEnhance,
    prompt_enhancement: gen_core::PromptEnhancementSink,
    preview: gen_core::PreviewSink,
    surface: &LaneRgbaSurface<'_>,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<Vec<(u32, u32, Vec<u8>)>> {
    let request = build_render_request(
        prompt,
        width,
        height,
        seed,
        steps,
        guidance,
        negative_prompt,
        reference,
        multi_references,
        edit_mask,
        true_cfg,
        sampler,
        scheduler,
        scheduler_shift,
        guidance_method,
        use_pid,
        text_style_gain,
        memory,
        enhance,
        prompt_enhancement,
        preview,
        surface,
        cancel,
    )?;
    render_request_on_surface(
        generator,
        request,
        memory_strategy_context,
        surface,
        on_progress,
    )
}

/// Run one already-built generic-lane request on `surface` and return every image it produced.
fn render_request_on_surface(
    generator: &dyn Generator,
    mut request: GenerationRequest,
    memory_strategy_context: Option<&gen_core::MemoryRunContext>,
    surface: &LaneRgbaSurface<'_>,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<Vec<(u32, u32, Vec<u8>)>> {
    if let Some(sink) = surface.nag_report {
        sink.borrow_mut().take();
    }
    // `generate_with_report` (sc-25681): the default implementation is exactly `generate`, so every
    // provider that reports nothing is unaffected; one that reports (Iris's `caption_truncated`)
    // has its warnings collected for the image's provenance.
    let report = if let Some(references) = surface.flux3_references {
        flux3_references::render_reference_request(
            generator,
            &mut request,
            references,
            memory_strategy_context,
            on_progress,
        )
    } else {
        match surface.render_plan {
            Some(plan) => crate::memory_strategy::generate_with_scope_execution_report_planned(
                generator,
                &mut request,
                plan,
                memory_strategy_context,
                on_progress,
            ),
            None => crate::memory_strategy::generate_with_scope_execution_report(
                generator,
                &mut request,
                memory_strategy_context,
                on_progress,
            ),
        }
    }
    .map_err(|error| generation_error("generation failed", error))?;
    if let Some(sink) = surface.execution_report {
        *sink.borrow_mut() = Some(WorkerExecutionReport::Provider(report.execution));
    }
    let report = report.generation;
    if let Some(sink) = surface.warnings {
        sink.borrow_mut().extend(report.warnings);
    }
    if let Some(sink) = surface.adapter_apply_reports {
        *sink.borrow_mut() = report.adapter_apply_reports;
    }
    if let Some(sink) = surface.prefix_kv_cache {
        *sink.borrow_mut() = report.prefix_kv_cache;
    }
    if let Some(sink) = surface.pag_report {
        *sink.borrow_mut() = report.pag;
    }
    if let Some(sink) = surface.low_res_start_report {
        *sink.borrow_mut() = report.low_res_start;
    }
    if let Some(sink) = surface.step_cache_report {
        *sink.borrow_mut() = report.step_cache;
    }
    let output = report
        .output
        .ok_or_else(|| WorkerError::Engine("generator produced no output".to_owned()))?;
    let images: Vec<_> = match output {
        GenerationOutput::Images(images) => Ok(images
            .into_iter()
            .map(|image| (image.width, image.height, image.pixels))
            .collect()),
        // Only ever produced for an `OutputChannels::Rgba` request (the shared request floor refuses
        // one against a provider without `supports_alpha_output`). The flat interleaved RGBA buffer
        // flows on unchanged: `GeneratedPixels::from_engine_buffer` types it by its channel count.
        GenerationOutput::ImagesRgba(images) => Ok(images
            .into_iter()
            .map(|image| (image.width, image.height, image.pixels))
            .collect()),
        _ => Err(WorkerError::Engine(
            "generator returned non-image output".to_owned(),
        )),
    }?;
    if !images.is_empty() {
        if let Some(sink) = surface.nag_report {
            *sink.borrow_mut() = report.nag;
        }
    }
    Ok(images)
}

/// Build the exact request sent by the generic image lane. The pre-load FLUX.1 compiler and the
/// post-load render both call this function, so a plan cannot accidentally describe different
/// prompt, geometry, count, schedule or conditioning inputs from execution.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_render_request(
    prompt: &str,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    guidance: Option<f32>,
    negative_prompt: Option<String>,
    reference: Option<&(Image, f32)>,
    multi_references: &[Image],
    edit_mask: Option<&Image>,
    true_cfg: Option<f32>,
    sampler: Option<&str>,
    scheduler: Option<&str>,
    scheduler_shift: Option<f32>,
    guidance_method: Option<&str>,
    use_pid: bool,
    text_style_gain: Option<f32>,
    memory: Option<gen_core::GenerationMemory>,
    enhance: &PromptEnhance,
    prompt_enhancement: gen_core::PromptEnhancementSink,
    preview: gen_core::PreviewSink,
    surface: &LaneRgbaSurface<'_>,
    cancel: &CancelFlag,
) -> WorkerResult<GenerationRequest> {
    let conditioning = if surface.flux3_references.is_some() {
        if reference.is_some() || !multi_references.is_empty() || edit_mask.is_some() {
            return Err(WorkerError::InvalidPayload(
                "FLUX.3 references must use the owned ordered conditioning list, not img2img or mask slots".to_owned(),
            ));
        }
        // The owned render seam below installs these carriers only after checking the admitted facts.
        Vec::new()
    } else {
        build_lane_conditioning_with_alpha(
            reference,
            multi_references,
            surface.multi_reference_alpha,
            edit_mask,
        )
    };
    // A native prompt batch is the prompt list ALONE (the engine refuses `prompt` beside it).
    let (prompt, prompt_batch, count) = match surface.prompt_batch {
        Some(batch) if batch.prompts.len() == 1 => {
            (batch.prompts[0].clone(), Vec::new(), batch.count)
        }
        Some(batch) => (String::new(), batch.prompts.clone(), batch.count),
        None => (prompt.to_owned(), Vec::new(), 1),
    };
    let mut request = GenerationRequest {
        prompt,
        prompt_batch,
        negative_prompt,
        width,
        height,
        count,
        seed: Some(seed as u64),
        steps: Some(steps),
        guidance,
        true_cfg,
        sampler: sampler.map(Into::into),
        scheduler: scheduler.map(Into::into),
        scheduler_shift,
        guidance_method: guidance_method.map(Into::into),
        memory,
        step_cache: surface.controls.step_cache,
        conditioning,
        output_channels: surface.output_channels,
        cfg_interval: surface.controls.cfg_interval,
        caption_overflow: surface.controls.caption_overflow,
        source_image: surface.source_image.map(|(img, _)| img.clone()),
        strength: surface.source_image.map(|(_, s)| *s),
        preview,
        cancel: cancel.clone(),
        ..Default::default()
    };
    if use_pid {
        request.features.pid = Some(gen_core::PidParams::enabled());
    }
    request.features.pag = surface.controls.pag.clone();
    request.features.nag = surface.controls.nag.clone();
    request.features.low_res_start = surface.controls.low_res_start;
    request.features.chained_denoise_passes = surface.controls.chained_denoise_passes.clone();
    super::apply_cfg_zero_star_to_features(&mut request.features, surface.controls.cfg_zero_star);
    if let Some(gain) = text_style_gain {
        request.extensions.krea_mut().text_style_gain = Some(gain);
    }
    request.extensions.ideogram_4_6 = surface.controls.ideogram46;
    if let Some(size) = surface.controls.ideogram46_size {
        (request.width, request.height) = size;
    }
    if let Some(h3_sampler) = surface.controls.h3_image_sampler {
        request.extensions.h3_mut().image_sampler = Some(h3_sampler);
    }
    let conditioned = crate::ref_mod_conditioning::condition_on_ref_mods(
        std::mem::take(&mut request.conditioning),
        surface.ref_mods,
    );
    request.conditioning = conditioned.conditioning;
    if let Some(composition) = conditioned.composition {
        request.extensions.h3_mut().refmods = Some(composition);
    }
    enhance.apply(&mut request, prompt_enhancement);
    if let Some(layout) = surface.flux3_layout {
        layout.apply(&mut request);
    }
    Ok(request)
}

/// Legacy always-planned `ENG-2` shared-driver image engine ids retained as a fallback when no
/// registry entry is linked (`SW-6933`, `SW-6936`, `SW-6945`, `SW-6946`, `SW-6947`, `SW-6948`).
fn is_legacy_unconditionally_preload_planned_engine(engine_id: &str) -> bool {
    matches!(
        engine_id,
        "flux1_schnell"
            | "flux1_dev"
            | "flux1_dev_control"
            | "pulid_flux"
            | "flux2_dev"
            | "flux2_klein_9b"
            | "flux2_dev_edit"
            | "flux2_klein_9b_edit"
            | "flux2_klein_9b_kv_edit"
            | "flux2_dev_control"
            | "anima"
            | "anima_base"
            | "anima_aesthetic"
            | "anima_turbo"
            | "sd3_5_large"
            | "sd3_5_large_turbo"
            | "sd3_5_medium"
            | "sana_1600m"
            | "qwen_image"
            | "qwen_image_edit"
            | "qwen_image_control"
            | "qwen_image_2_1"
            | "qwen_image_2_1_turbo"
            | "z_image"
            | "z_image_turbo"
            | "z_image_control"
            | "z_image_turbo_control"
    )
}

/// Non-`ENG-2` routes (`ENG-4` multi-phase Krea, `ENG-5` SANA-Sprint, `ENG-6` FLUX.3 flow-map,
/// `ENG-7` Ideogram) that own specialized planning/pricing contracts outside the `ENG-2`
/// shared single/two-pass Hires.fix cohort even when they register their own
/// [`gen_core::RenderPlanRegistration`].
fn is_non_eng2_specialized_engine(engine_id: &str) -> bool {
    matches!(
        engine_id,
        "sana_sprint_1600m"
            | "krea_2_raw"
            | "krea_2_turbo"
            | "krea_2_edit"
            | "krea_2_turbo_edit"
            | "krea_2_turbo_control"
            | "flux3_klein"
            | "flux3_klein_base"
            | "ideogram_4"
            | "ideogram_4_turbo"
            | "ideogram_4_6_dev"
    )
}

/// Whether `engine_id` unconditionally compiles a pre-load [`gen_core::RenderPlan`] (or two-pass
/// [`gen_core::MultiPassRenderPlan`] under Hires.fix) before load in `registry` (`SW-7066` /
/// `PAT-3`).
///
/// Derived directly from [`gen_core::ProviderRegistry::render_plan_registration`] for any
/// non-conditional, non-specialized registered route so a newly registered `FamilyModel` route in
/// an existing class automatically uses `CompileRenderPlan` without editing a hardcoded engine-id
/// list. Falls back to the legacy `ENG-2` cohort list when a route is not registered in `registry`.
pub(super) fn is_unconditionally_preload_planned_engine_in(
    registry: &gen_core::ProviderRegistry,
    engine_id: &str,
) -> bool {
    if is_conditionally_preload_planned_engine(engine_id)
        || is_non_eng2_specialized_engine(engine_id)
    {
        return false;
    }
    registry.render_plan_registration(engine_id).is_some()
        || is_legacy_unconditionally_preload_planned_engine(engine_id)
}

/// Conditionally-planned `ENG-2` engine ids (`"kolors"`, `"sdxl"`) that register a pre-load
/// render planner for curated shared-driver sampler/scheduler requests without ControlNet,
/// IP-Adapter, InstantID, mask, or `ENG-5` acceleration (`lcm`/`lightning`/`hyper`), and return
/// `Ok(None)` when the request takes an `ENG-5` non-curated path (`SW-6947`, `SW-6948`).
pub(super) fn is_conditionally_preload_planned_engine(engine_id: &str) -> bool {
    matches!(engine_id, "kolors" | "sdxl")
}

/// Whether `engine_id` participates in `ENG-2` pre-load [`gen_core::RenderPlan`] /
/// [`gen_core::MultiPassRenderPlan`] compilation in `registry` (`SW-6948`, `SW-7066`).
pub(crate) fn is_eng2_preload_planned_engine_in(
    registry: &gen_core::ProviderRegistry,
    engine_id: &str,
) -> bool {
    if is_non_eng2_specialized_engine(engine_id) {
        return false;
    }
    registry.render_plan_registration(engine_id).is_some()
        || is_unconditionally_preload_planned_engine_in(registry, engine_id)
        || is_conditionally_preload_planned_engine(engine_id)
}

/// Whether `engine_id` participates in `ENG-2` pre-load [`gen_core::RenderPlan`] /
/// [`gen_core::MultiPassRenderPlan`] compilation in the process-wide media registry (`SW-6948`,
/// `SW-7066`).
pub(crate) fn is_eng2_preload_planned_engine(engine_id: &str) -> bool {
    is_eng2_preload_planned_engine_in(crate::inference_runtime::media(), engine_id)
}

pub(super) use crate::generation_error;

/// Map a provider's pre-load plan refusal onto the worker's error classes: an invalid request is a
/// payload error the user can act on, cancellation stays cancellation, and a poisoned process keeps its
/// typed recovery class.
pub(super) fn preload_plan_error(route: &str, error: gen_core::Error) -> WorkerError {
    match error {
        gen_core::Error::ProcessPoisoned(_) => {
            crate::classify_engine_error("render-plan compilation failed", error)
        }
        gen_core::Error::Canceled => WorkerError::Canceled(format!(
            "{route}: generation canceled while compiling its render plan"
        )),
        other => crate::provider_error(other, |other| {
            WorkerError::InvalidPayload(format!(
                "{route}: cannot compile render plan before load: {other}"
            ))
        }),
    }
}

fn route_allows_optional_preload_plan(engine_id: &str, request: &GenerationRequest) -> bool {
    is_conditionally_preload_planned_engine(engine_id)
        || (matches!(engine_id, "qwen_image_2_1" | "qwen_image_2_1_turbo")
            && request
                .conditioning
                .iter()
                .any(|c| matches!(c, Conditioning::ReferenceRgba { .. })))
}

/// Resolve a provider's owner-local plan before `start_cached_gen_stream` can load weights.
/// The registry returns `None` for routes that have not migrated yet; an invalid request is a
/// pre-load error rather than a fallback to the legacy call.
pub(super) fn compile_render_plan(
    registry: &gen_core::ProviderRegistry,
    engine_id: &str,
    spec: &gen_core::LoadSpec,
    request: &GenerationRequest,
) -> WorkerResult<Option<gen_core::RenderPlan>> {
    let plan = registry
        .compile_render_plan(engine_id, spec, request)
        .map_err(|error| preload_plan_error(engine_id, error))?;
    if plan.is_none()
        && is_unconditionally_preload_planned_engine_in(registry, engine_id)
        && !route_allows_optional_preload_plan(engine_id, request)
    {
        return Err(WorkerError::Engine(format!(
            "{engine_id}: route has no registered pre-load render planner"
        )));
    }
    Ok(plan)
}

/// [`compile_render_plan`] for a request whose route requires a pre-load plan.
pub(super) fn compile_required_render_plan(
    registry: &gen_core::ProviderRegistry,
    engine_id: &str,
    spec: &gen_core::LoadSpec,
    request: &GenerationRequest,
) -> WorkerResult<gen_core::RenderPlan> {
    compile_render_plan(registry, engine_id, spec, request)?.ok_or_else(|| {
        WorkerError::Engine(format!(
            "{engine_id}: route has no registered pre-load render planner"
        ))
    })
}

/// The pre-load plan(s) one generic-lane image renders from: a single-pass [`gen_core::RenderPlan`],
/// a two-pass Hires.fix [`gen_core::MultiPassRenderPlan`], or `Unplanned` for routes without a
/// registered pre-load planner.
#[cfg(native_lane)]
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) enum PreparedRender {
    #[default]
    Unplanned,
    Single(Box<gen_core::RenderPlan>),
    MultiPass(gen_core::MultiPassRenderPlan),
}

#[cfg(native_lane)]
impl PreparedRender {
    pub(super) fn pass(&self) -> Option<&gen_core::RenderPlan> {
        match self {
            Self::Unplanned => None,
            Self::Single(plan) => Some(plan.as_ref()),
            Self::MultiPass(plan) => plan.passes().first(),
        }
    }

    pub(super) fn multi_pass(&self) -> Option<&gen_core::MultiPassRenderPlan> {
        match self {
            Self::MultiPass(plan) => Some(plan),
            Self::Unplanned | Self::Single(_) => None,
        }
    }
}

/// Compile two Hires.fix passes — the base pass, then a refinement pass whose reference is the
/// base pass's output stretched to the target size at the refinement strength — as one
/// [`gen_core::MultiPassRenderPlan`] before load. `refine` carries no reference of its own; the
/// plan binds `produced_reference` by geometry and strength because its pixels exist only after
/// pass 0 runs.
#[cfg(native_lane)]
pub(super) fn compile_hires_multi_pass_plan(
    registry: &gen_core::ProviderRegistry,
    engine_id: &str,
    spec: &gen_core::LoadSpec,
    first: &GenerationRequest,
    refine: &GenerationRequest,
    produced_reference: gen_core::ProducedReference,
) -> WorkerResult<Option<gen_core::MultiPassRenderPlan>> {
    let passes = [
        gen_core::PlannedPassRequest {
            request: first,
            produced_reference: None,
        },
        gen_core::PlannedPassRequest {
            request: refine,
            produced_reference: Some(produced_reference),
        },
    ];
    let Some(plan) = registry
        .compile_multi_pass_render_plan(engine_id, spec, &passes)
        .map_err(|error| preload_plan_error(engine_id, error))?
    else {
        return Ok(None);
    };
    if plan.passes().len() != 2 {
        return Err(WorkerError::Engine(format!(
            "{engine_id}: Hires.fix plan compiled {} passes, expected 2",
            plan.passes().len()
        )));
    }
    Ok(Some(plan))
}

/// Compile the single-pass or two-pass [`PreparedRender`] for an `ENG-2` route before loading
/// weights (`SW-6948`).
#[cfg(native_lane)]
pub(super) fn compile_prepared_render(
    registry: &gen_core::ProviderRegistry,
    engine_id: &str,
    spec: &gen_core::LoadSpec,
    candidate: &GenerationRequest,
    refine: Option<(&GenerationRequest, &HiresRefinement)>,
) -> WorkerResult<PreparedRender> {
    let Some((refine_req, hires)) = refine else {
        return Ok(
            match compile_render_plan(registry, engine_id, spec, candidate)? {
                Some(plan) => PreparedRender::Single(Box::new(plan)),
                None => PreparedRender::Unplanned,
            },
        );
    };
    let plan = compile_hires_multi_pass_plan(
        registry,
        engine_id,
        spec,
        candidate,
        refine_req,
        hires.produced_reference,
    )?;
    match plan {
        Some(plan) => Ok(PreparedRender::MultiPass(plan)),
        None if route_allows_optional_preload_plan(engine_id, candidate) => {
            Ok(PreparedRender::Unplanned)
        }
        None => Err(WorkerError::Engine(format!(
            "{engine_id}: Hires.fix route has no registered pre-load render planner"
        ))),
    }
}

/// Execute one single-image request on a cached `dyn Generator`, routing through
/// `generate_planned_with_execution` when a pre-load [`gen_core::RenderPlan`] was compiled
/// (`Some(plan)`) and falling back to `generate_with_execution_report` when `None`.
///
/// Fails closed if the caller passes an admitted [`gen_core::MemoryRunContext`] (`Some(context)`)
/// to a generator that omits `memory_strategy_contract()`: silently dropping an admitted memory
/// context would disable `StagedResidency`, bounded decode tiling, and attention caps while still
/// stamping bounded `memoryStrategyRung` / `memoryReceipt` metadata onto outputs.
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_planned_or_direct_single_image(
    generator: &dyn Generator,
    request: &mut GenerationRequest,
    plan: Option<&gen_core::RenderPlan>,
    context: Option<&gen_core::MemoryRunContext>,
    lane: &str,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<(
    Image,
    ExecutionIdentity,
    Option<gen_core::PagExecutionReport>,
)> {
    execute_planned_or_direct_single_image_with_nag(
        generator,
        request,
        plan,
        context,
        lane,
        on_progress,
    )
    .map(|(image, execution, pag, _)| (image, execution, pag))
}

/// [`execute_planned_or_direct_single_image`] that also returns the provider's completed
/// [`gen_core::NagExecutionReport`] (SW-7523), for bespoke lanes that forward `advanced.nag`.
#[cfg(native_lane)]
pub(super) fn execute_planned_or_direct_single_image_with_nag(
    generator: &dyn Generator,
    request: &mut GenerationRequest,
    plan: Option<&gen_core::RenderPlan>,
    context: Option<&gen_core::MemoryRunContext>,
    lane: &str,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<(
    Image,
    ExecutionIdentity,
    Option<gen_core::PagExecutionReport>,
    Option<gen_core::NagExecutionReport>,
)> {
    if context.is_some() && generator.memory_strategy_contract().is_none() {
        return Err(WorkerError::Engine(format!(
            "{lane}: generator `{}` does not declare a memory_strategy_contract(); refusing to \
             drop the admitted MemoryRunContext",
            generator.descriptor().id
        )));
    }
    let completed = match plan {
        Some(plan) => crate::memory_strategy::generate_with_scope_execution_report_planned(
            generator,
            request,
            plan,
            context,
            on_progress,
        ),
        None => crate::memory_strategy::generate_with_scope_execution_report(
            generator,
            request,
            context,
            on_progress,
        ),
    }
    .map_err(|error| generation_error(&format!("{lane} generation failed"), error))?;
    let pag = completed.generation.pag;
    let nag = completed.generation.nag;
    let image = single_rgb_image(completed.generation.output, lane)?;
    Ok((image, completed.execution, pag, nag))
}

/// Validate a bespoke one-image request's completed RGB output before attaching the provider's
/// execution report to an asset. Never silently select an image from an unexpectedly large batch.
#[cfg(native_lane)]
pub(super) fn single_rgb_image(
    output: Option<GenerationOutput>,
    lane: &str,
) -> WorkerResult<Image> {
    match output {
        Some(GenerationOutput::Images(mut images)) if images.len() == 1 => Ok(images.remove(0)),
        Some(GenerationOutput::Images(images)) => Err(WorkerError::Engine(format!(
            "{lane} did not complete exactly one RGB image (returned {})",
            images.len()
        ))),
        _ => Err(WorkerError::Engine(format!(
            "{lane} did not complete exactly one RGB image (non-RGB or missing output)"
        ))),
    }
}

/// Render one image of a bespoke MLX FLUX.1 lane (ControlNet, PuLID) from its pre-load plan inside
/// the admitted request scope, returning that image with the provider's same-attempt execution
/// identity. A missing or extra image is an engine error, so an identity never attaches to the
/// wrong output.
#[cfg(target_os = "macos")]
#[cfg(test)]
pub(super) fn generate_planned_single_image(
    generator: &dyn Generator,
    request: &mut GenerationRequest,
    plan: &gen_core::RenderPlan,
    context: Option<&gen_core::MemoryRunContext>,
    lane: &str,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<(Image, ExecutionIdentity)> {
    let (image, execution, _) = generate_planned_single_image_with_pag(
        generator,
        request,
        plan,
        context,
        lane,
        on_progress,
    )?;
    Ok((image, execution))
}

#[cfg(target_os = "macos")]
pub(super) fn generate_planned_single_image_with_pag(
    generator: &dyn Generator,
    request: &mut GenerationRequest,
    plan: &gen_core::RenderPlan,
    context: Option<&gen_core::MemoryRunContext>,
    lane: &str,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<(
    Image,
    ExecutionIdentity,
    Option<gen_core::PagExecutionReport>,
)> {
    execute_planned_or_direct_single_image(
        generator,
        request,
        Some(plan),
        context,
        lane,
        on_progress,
    )
}

/// Publish one output's completed execution report as its `workerExecutionReport` image fact, the
/// receipt slot `consume_gen_events` merges into that image. `false` means the consumer is gone.
#[cfg(native_lane)]
#[allow(dead_code)]
pub(super) fn send_execution_report(
    tx: &tokio::sync::mpsc::Sender<super::stream::GenEvent>,
    index: usize,
    execution: ExecutionIdentity,
) -> WorkerResult<bool> {
    send_execution_and_pag_report(tx, index, execution, None)
}

#[cfg(native_lane)]
pub(super) fn send_execution_and_pag_report(
    tx: &tokio::sync::mpsc::Sender<super::stream::GenEvent>,
    index: usize,
    execution: ExecutionIdentity,
    pag: Option<&gen_core::PagExecutionReport>,
) -> WorkerResult<bool> {
    send_execution_pag_and_nag_report(tx, index, execution, pag, None)
}

/// [`send_execution_and_pag_report`] that also records the provider's NAG execution report
/// (`nagExecutionReport`, SW-7523); nothing NAG-shaped is written when NAG did not run.
#[cfg(native_lane)]
pub(super) fn send_execution_pag_and_nag_report(
    tx: &tokio::sync::mpsc::Sender<super::stream::GenEvent>,
    index: usize,
    execution: ExecutionIdentity,
    pag: Option<&gen_core::PagExecutionReport>,
    nag: Option<&gen_core::NagExecutionReport>,
) -> WorkerResult<bool> {
    let mut facts = crate::JsonObject::new();
    lane_controls::record_pag_execution_report(&mut facts, pag);
    lane_controls::record_nag_execution_report(&mut facts, nag);
    WorkerExecutionReport::Provider(execution).insert_image_facts(&mut facts)?;
    Ok(tx
        .blocking_send(super::stream::GenEvent::ImageFacts { index, facts })
        .is_ok())
}

/// The refinement pass's reference must be exactly the image its plan declared it consumes.
pub(super) fn check_produced_reference(
    plan: &gen_core::RenderPlan,
    reference: &Image,
) -> WorkerResult<()> {
    match plan.produced_reference() {
        Some(produced)
            if (produced.width, produced.height) == (reference.width, reference.height) =>
        {
            Ok(())
        }
        Some(produced) => Err(WorkerError::InvalidPayload(format!(
            "Hires.fix refinement plan expects a {}x{} first-pass image, got {}x{}",
            produced.width, produced.height, reference.width, reference.height
        ))),
        None => Err(WorkerError::InvalidPayload(
            "Hires.fix refinement plan does not consume the first pass's output".to_owned(),
        )),
    }
}

/// Engine-facing Hires.fix pass-1 refinement contract derived from [`ImageRequest::hires_fix`].
///
/// Carries the [`gen_core::ProducedReference`] that pass 1 consumes from pass 0 (stretched RGB
/// round-trip) together with the refinement pass's step budget and CFG overrides.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct HiresRefinement {
    pub(super) produced_reference: gen_core::ProducedReference,
    pub(super) steps: u32,
    pub(super) guidance: Option<f32>,
    pub(super) true_cfg: Option<f32>,
}

impl HiresRefinement {
    /// Pass 1 always consumes one [`gen_core::ProducedReference`] (`Conditioning::Reference`, no
    /// multi-reference or mask).
    pub(super) const REFERENCE_COUNT: u32 = 1;

    pub(super) fn from_request(
        request: &ImageRequest,
        first_pass_steps: u32,
        first_pass_guidance: Option<f32>,
        first_pass_true_cfg: Option<f32>,
    ) -> Option<Self> {
        if request.hires_fix.is_disabled() {
            return None;
        }
        let upscale_by = request.hires_fix.effective_upscale_by();
        let denoising_strength = request.hires_fix.effective_denoising_strength();
        let family = resolve_family(request);
        // SDXL and Ideogram expose conventional denoising strength (higher means more
        // regeneration). The other current img2img providers expose reference fidelity (higher
        // means preserve more), so translate the user-facing A1111 denoising value at this
        // boundary.
        let strength = if matches!(family.as_str(), "sdxl" | "ideogram") {
            denoising_strength
        } else {
            (1.0 - denoising_strength).clamp(0.0, 1.0)
        };
        let cfg = request
            .hires_fix
            .effective_cfg_scale(first_pass_guidance.or(first_pass_true_cfg));
        Some(Self {
            produced_reference: gen_core::ProducedReference {
                from_pass: 0,
                width: sceneworks_core::image_request::hires_fix_target_dimension(
                    request.width,
                    upscale_by,
                ),
                height: sceneworks_core::image_request::hires_fix_target_dimension(
                    request.height,
                    upscale_by,
                ),
                strength: Some(strength),
            },
            steps: request.hires_fix.effective_steps(first_pass_steps),
            guidance: first_pass_guidance.map(|_| cfg.unwrap_or_default()),
            true_cfg: first_pass_true_cfg.map(|_| cfg.unwrap_or_default()),
        })
    }

    pub(super) fn width(&self) -> u32 {
        self.produced_reference.width
    }

    pub(super) fn height(&self) -> u32 {
        self.produced_reference.height
    }

    pub(super) fn strength(&self) -> Option<f32> {
        self.produced_reference.strength
    }

    /// Build pass 1's [`GenerationRequest`] from pass 0's base request without copying pass-0
    /// image buffers. Enforces all `PLAN §6.6` pass-1 invariants: target geometry, refinement
    /// steps/CFG, native VAE decode (no PiD), pass-0-only features stripped (`low_res_start`,
    /// `source_image`, `flux3` layout, pass-0 conditioning), final-only prompt enhancement, and
    /// either empty conditioning (pre-load planning, where `MultiPassRenderPlan` binds
    /// `produced_reference`) or the single stretched RGB `Conditioning::Reference` at runtime.
    pub(super) fn refinement_request(
        &self,
        base: &GenerationRequest,
        output_channels: gen_core::OutputChannels,
        memory: Option<gen_core::GenerationMemory>,
        enhance: &PromptEnhance,
        prompt_enhancement: gen_core::PromptEnhancementSink,
        reference_image: Option<Image>,
    ) -> GenerationRequest {
        let mut features = base.features.clone();
        features.pid = None;
        features.low_res_start = None;
        features.chained_denoise_passes = None;
        let mut extensions = base.extensions.clone();
        extensions.flux3 = None;
        let mut req = GenerationRequest {
            prompt: base.prompt.clone(),
            negative_prompt: base.negative_prompt.clone(),
            width: self.produced_reference.width,
            height: self.produced_reference.height,
            count: 1,
            seed: base.seed,
            steps: Some(self.steps),
            guidance: self.guidance,
            true_cfg: self.true_cfg,
            sampler: base.sampler.clone(),
            scheduler: base.scheduler.clone(),
            scheduler_shift: base.scheduler_shift,
            guidance_method: base.guidance_method.clone(),
            guidance_eta: base.guidance_eta,
            guidance_momentum: base.guidance_momentum,
            guidance_norm_threshold: base.guidance_norm_threshold,
            cfg_interval: base.cfg_interval,
            prompt_batch: Vec::new(),
            caption_overflow: base.caption_overflow,
            conditioning: match reference_image {
                Some(image) => vec![Conditioning::Reference {
                    image,
                    strength: self.produced_reference.strength,
                }],
                None => Vec::new(),
            },
            source_image: None,
            strength: None,
            control_scale: None,
            image_guidance: None,
            frames: None,
            fps: None,
            duration: None,
            video_mode: None,
            enhance_prompt: false,
            enhance_max_tokens: None,
            enhance_temperature: None,
            prompt_enhancement: gen_core::PromptEnhancementSink::default(),
            memory,
            approximation: base.approximation.clone(),
            step_cache: base.step_cache,
            audio: None,
            features,
            extensions,
            cancel: base.cancel.clone(),
            preview: base.preview.clone(),
            hdr: base.hdr.clone(),
            output_channels,
        };
        enhance.apply(&mut req, prompt_enhancement);
        req
    }
}

/// The conditioning one generic-lane render carries. Split out of [`generate_one`] so
/// [`lane_reference_count`] — the count the backend request scope grades the request against — can be
/// tested against the conditioning this lane REALLY sends rather than against a restatement of it.
#[cfg(test)]
pub(super) fn build_lane_conditioning(
    reference: Option<&(Image, f32)>,
    multi_references: &[Image],
    edit_mask: Option<&Image>,
) -> Vec<Conditioning> {
    build_lane_conditioning_with_alpha(reference, multi_references, &[], edit_mask)
}

/// [`build_lane_conditioning`] where the ordered `multi_references` may carry alpha planes
/// (Qwen-Image 2.1, sc-24110/sc-24113). With no alpha anywhere it is exactly
/// [`build_lane_conditioning`]; otherwise the ordered list is built per entry by
/// [`build_ordered_reference_conditioning`].
pub(super) fn build_lane_conditioning_with_alpha(
    reference: Option<&(Image, f32)>,
    multi_references: &[Image],
    multi_reference_alpha: &[Option<image::GrayImage>],
    edit_mask: Option<&Image>,
) -> Vec<Conditioning> {
    // `multi_references` (Boogu instruction edit, sc-7645) takes precedence when present: one image →
    // `Reference` (byte-identical to the single-reference path); 2–5 → `MultiReference`. Every other
    // family passes `&[]` and keeps the single `reference` (img2img init / IP-Adapter) path unchanged.
    let mut conditioning = if !multi_references.is_empty() {
        build_ordered_reference_conditioning(multi_references, multi_reference_alpha)
    } else {
        match reference {
            Some((image, strength)) => vec![Conditioning::Reference {
                image: image.clone(),
                strength: Some(*strength),
            }],
            None => Vec::new(),
        }
    };
    // Inpaint / outpaint mask (Ideogram 4 edit, sc-6303): a `Conditioning::Mask` (white = repaint)
    // alongside the source `Reference`. Only the Ideogram edit path supplies one today; every other
    // base-path family passes `None`.
    if let Some(mask) = edit_mask {
        conditioning.push(Conditioning::Mask {
            image: mask.clone(),
        });
    }
    conditioning
}

/// The image-conditioning count gen-core derives from the request [`generate_one`] builds for these
/// lane inputs — the SAME rule as `GenerationRequest::image_reference_count`: multi-reference
/// carriers contribute their image count, a single reference contributes one, and an edit mask
/// contributes one MORE (it is a `Conditioning::Mask` alongside the source `Reference`, not a
/// replacement for it).
///
/// This is not bookkeeping. The admitted geometry is re-derived from the live request by the
/// backend request scopes (`mlx-gen`'s `MlxRequestScopeCore::configure_request` and its candle twin),
/// which refuse any request whose geometry differs from the one admitted, and gen-core's shared
/// safety check rejects a `has_reference` that disagrees with `reference_count > 0`. Declaring a
/// count the request does not carry fails the render outright. The old formula
/// (`edit_refs.len().max(reference || mask)`) undercounted every reference+mask edit by one.
pub(super) fn lane_reference_count(
    has_identity_init: bool,
    multi_reference_count: usize,
    has_edit_mask: bool,
) -> u32 {
    let references = if multi_reference_count > 0 {
        multi_reference_count
    } else {
        usize::from(has_identity_init)
    };
    u32::try_from(references.saturating_add(usize::from(has_edit_mask))).unwrap_or(u32::MAX)
}

/// Derive pass 0's request-scope [`gen_core::MemoryRunContext`] from the admitted pass-1 context
/// and pass 0's actual geometry `(width, height)` and `reference_count`.
///
/// Admission describes the heaviest pass — the upscaled refinement — because that sets the memory
/// ceiling. Pass 0 renders at the base size with the caller's own conditioning, so only the
/// geometry identity moves while the conservative memory selection is reused verbatim.
pub(super) fn derive_base_pass_memory_context(
    admitted: &gen_core::MemoryRunContext,
    size: (u32, u32),
    reference_count: u32,
) -> gen_core::MemoryRunContext {
    let mut context = admitted.clone();
    context.geometry.width = size.0;
    context.geometry.height = size.1;
    context.geometry.reference_count = reference_count;
    context.has_reference = reference_count > 0;
    context.mode = if reference_count == 0 {
        gen_core::MemoryMode::TextToImage
    } else {
        gen_core::MemoryMode::ImageToImage
    };
    context.has_phases = false;
    context
}

/// Execute a two-pass Hires.fix render on `surface` through the shared [`drive_hires_passes`]
/// driver and optional pre-load [`gen_core::MultiPassRenderPlan`].
///
/// Enforces all `PLAN §6.6` invariants:
/// 1. Pass 0 runs with an unenhanced base prompt and decodes RGB.
/// 2. Prompt enhancement runs and reports only on the final persisted pass 1.
/// 3. Pass 0's output is stretched to `hires` target size, verified against pass 1's
///    [`gen_core::ProducedReference`] when planned, and bound as pass 1's single
///    `Conditioning::Reference`.
/// 4. Combined outer-step progress stays monotone across pass 0 + pass 1 and suppresses pass 0's
///    intermediate `Progress::Decoding`.
/// 5. Neither intermediate artifact nor partial execution report leaks if either pass fails.
#[allow(clippy::too_many_arguments)]
pub(super) fn render_hires_multi_pass_on_surface(
    generator: &dyn Generator,
    mut base_request: GenerationRequest,
    hires: &HiresRefinement,
    multi_pass_plan: Option<&gen_core::MultiPassRenderPlan>,
    refine_memory: Option<gen_core::GenerationMemory>,
    base_memory_context: Option<&gen_core::MemoryRunContext>,
    refine_memory_context: Option<&gen_core::MemoryRunContext>,
    enhance: &PromptEnhance,
    prompt_enhancement: gen_core::PromptEnhancementSink,
    surface: &LaneRgbaSurface<'_>,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<(u32, u32, Vec<u8>)> {
    let (first_plan, refine_plan) = match multi_pass_plan {
        Some(plan) => match plan.passes() {
            [first, refine] => (Some(first), Some(refine)),
            passes => {
                return Err(WorkerError::Engine(format!(
                    "Hires.fix multi-pass plan has {} passes, expected 2",
                    passes.len()
                )));
            }
        },
        None => (None, None),
    };

    // A retry may reuse the caller's sink. Publish only after both passes and their handoff succeed.
    if let Some(sink) = surface.execution_report {
        sink.borrow_mut().take();
    }
    if let Some(sink) = surface.pag_report {
        sink.borrow_mut().take();
    }
    if let Some(sink) = surface.nag_report {
        sink.borrow_mut().take();
    }
    if let Some(sink) = surface.low_res_start_report {
        sink.borrow_mut().take();
    }
    if let Some(sink) = surface.step_cache_report {
        sink.borrow_mut().take();
    }

    // Defensive PLAN §6.6 invariants: pass 0 always decodes RGB and runs unenhanced.
    base_request.output_channels = gen_core::OutputChannels::Rgb;
    base_request.enhance_prompt = false;
    base_request.enhance_temperature = None;
    base_request.enhance_max_tokens = None;
    base_request.prompt_enhancement = gen_core::PromptEnhancementSink::default();

    let first_pass_context = base_memory_context.cloned().or_else(|| {
        refine_memory_context.map(|context| {
            let base_reference_count = first_plan
                .map(gen_core::RenderPlan::reference_count)
                .unwrap_or_else(|| {
                    surface.flux3_references.map_or_else(
                        || base_request.image_reference_count(),
                        |refs| u32::try_from(refs.conditioning.len()).unwrap_or(u32::MAX),
                    )
                });
            derive_base_pass_memory_context(
                context,
                (base_request.width, base_request.height),
                base_reference_count,
            )
        })
    });

    let mut refine_request = hires.refinement_request(
        &base_request,
        surface.output_channels,
        refine_memory,
        enhance,
        prompt_enhancement,
        None,
    );
    let base_steps = base_request.steps.unwrap_or(0);
    let cancel = base_request.cancel.clone();

    let base_execution_report = std::cell::RefCell::new(None);
    let base_nag_report = std::cell::RefCell::new(None);
    let refine_nag_report = std::cell::RefCell::new(None);
    let base_low_res_report = std::cell::RefCell::new(None);
    let base_step_cache_report = std::cell::RefCell::new(None);
    let refine_step_cache_report = std::cell::RefCell::new(None);
    let base_surface = LaneRgbaSurface {
        multi_reference_alpha: surface.multi_reference_alpha,
        flux3_references: surface.flux3_references,
        flux3_layout: surface.flux3_layout,
        output_channels: gen_core::OutputChannels::Rgb,
        controls: surface.controls.clone(),
        warnings: surface.warnings,
        adapter_apply_reports: surface.adapter_apply_reports,
        prefix_kv_cache: surface.prefix_kv_cache,
        pag_report: None,
        nag_report: Some(&base_nag_report),
        low_res_start_report: Some(&base_low_res_report),
        step_cache_report: Some(&base_step_cache_report),
        source_image: surface.source_image,
        execution_report: Some(&base_execution_report),
        ref_mods: surface.ref_mods,
        prompt_batch: None,
        render_plan: first_plan,
    };
    let mut refine_controls = surface.controls.clone();
    refine_controls.low_res_start = None;
    let refine_execution_report = std::cell::RefCell::new(None);
    let refine_surface = LaneRgbaSurface {
        multi_reference_alpha: &[],
        flux3_references: None,
        flux3_layout: None,
        output_channels: surface.output_channels,
        controls: refine_controls,
        warnings: surface.warnings,
        adapter_apply_reports: surface.adapter_apply_reports,
        prefix_kv_cache: surface.prefix_kv_cache,
        pag_report: surface.pag_report,
        nag_report: Some(&refine_nag_report),
        low_res_start_report: None,
        step_cache_report: Some(&refine_step_cache_report),
        source_image: None,
        execution_report: Some(&refine_execution_report),
        ref_mods: surface.ref_mods,
        prompt_batch: None,
        render_plan: refine_plan,
    };

    let (base_execution, final_image) = drive_hires_passes(
        base_steps,
        hires.steps,
        (hires.width(), hires.height()),
        refine_plan,
        &cancel,
        on_progress,
        |progress| {
            let images = render_request_on_surface(
                generator,
                base_request,
                first_pass_context.as_ref(),
                &base_surface,
                progress,
            )?;
            let (width, height, pixels) = exactly_one_image(images)?;
            let base_execution = base_execution_report.take().ok_or_else(|| {
                WorkerError::Engine(
                    "hires-fix base pass returned no completed execution report".into(),
                )
            })?;
            Ok((
                Image {
                    width,
                    height,
                    pixels,
                },
                base_execution,
            ))
        },
        |high_res_reference, progress| {
            let strength = refine_plan
                .and_then(gen_core::RenderPlan::produced_reference)
                .and_then(|produced| produced.strength)
                .or(hires.strength());
            refine_request.conditioning = vec![Conditioning::Reference {
                image: high_res_reference,
                strength,
            }];
            let images = render_request_on_surface(
                generator,
                refine_request,
                refine_memory_context,
                &refine_surface,
                progress,
            )?;
            exactly_one_image(images)
        },
    )?;
    let refine_execution = refine_execution_report.take().ok_or_else(|| {
        WorkerError::Engine("hires-fix refine pass returned no completed execution report".into())
    })?;
    let completed =
        completed_hires_report(vec![("base", base_execution), ("refine", refine_execution)])?;
    if let Some(sink) = surface.execution_report {
        *sink.borrow_mut() = Some(completed);
    }
    if let Some(sink) = surface.low_res_start_report {
        *sink.borrow_mut() = base_low_res_report.take();
    }
    if let Some(sink) = surface.nag_report {
        *sink.borrow_mut() =
            combine_nag_pass_reports(base_nag_report.take(), refine_nag_report.take());
    }
    if let Some(sink) = surface.step_cache_report {
        *sink.borrow_mut() = combine_step_cache_pass_reports(
            base_step_cache_report.take(),
            refine_step_cache_report.take(),
        );
    }
    Ok(final_image)
}

pub(super) fn combine_step_cache_pass_reports(
    base: Option<gen_core::StepCacheTelemetry>,
    refine: Option<gen_core::StepCacheTelemetry>,
) -> Option<gen_core::StepCacheTelemetry> {
    match (base, refine) {
        (Some(mut base), Some(refine)) => {
            base.merge(refine);
            Some(base)
        }
        (Some(report), None) | (None, Some(report)) => Some(report),
        (None, None) => None,
    }
}

/// Attention-guidance facts returned by a completed provider image.
pub(super) struct GuidanceReports {
    pub(super) pag: Option<gen_core::PagExecutionReport>,
    pub(super) nag: Option<gen_core::NagExecutionReport>,
    pub(super) low_res_start: Option<gen_core::LowResStartExecutionReport>,
}
impl GuidanceReports {
    pub(super) fn record(&self, facts: &mut crate::JsonObject) {
        lane_controls::record_pag_execution_report(facts, self.pag.as_ref());
        lane_controls::record_nag_execution_report(facts, self.nag.as_ref());
        lane_controls::record_low_res_start_execution_report(facts, self.low_res_start.as_ref());
    }
}
pub(super) type GuidedPixels = (u32, u32, Vec<u8>, GuidanceReports);

/// Both Hires.fix passes inherit the same NAG configuration. Count only completed guided steps.
pub(super) fn combine_nag_pass_reports(
    base: Option<gen_core::NagExecutionReport>,
    refine: Option<gen_core::NagExecutionReport>,
) -> Option<gen_core::NagExecutionReport> {
    match (base, refine) {
        (Some(mut base), Some(refine)) => {
            base.active_steps = base.active_steps.saturating_add(refine.active_steps);
            Some(base)
        }
        (base, refine) => base.or(refine),
    }
}

/// Drive the common RGB handoff, keeping authored progress and exposing only the final decode.
#[allow(clippy::too_many_arguments)]
pub(super) fn drive_hires_passes<Base, Final>(
    base_steps: u32,
    refine_steps: u32,
    target_size: (u32, u32),
    refinement_plan: Option<&gen_core::RenderPlan>,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    first: impl FnOnce(&mut dyn FnMut(Progress)) -> WorkerResult<(Image, Base)>,
    refine: impl FnOnce(Image, &mut dyn FnMut(Progress)) -> WorkerResult<Final>,
) -> WorkerResult<(Base, Final)> {
    let total = base_steps.saturating_add(refine_steps);
    let (image, base) = first(&mut |event| match event {
        Progress::Step { current, .. } => on_progress(Progress::Step { current, total }),
        Progress::Decoding => {}
        other => on_progress(other),
    })?;
    if cancel.is_cancelled() {
        return Err(WorkerError::Engine("generation cancelled".to_owned()));
    }
    let reference = fit_engine_image(image, target_size.0, target_size.1, "stretch")?;
    if let Some(plan) = refinement_plan {
        check_produced_reference(plan, &reference)?;
    }
    let final_image = refine(reference, &mut |event| match event {
        Progress::Step { current, .. } => on_progress(Progress::Step {
            current: base_steps.saturating_add(current),
            total,
        }),
        other => on_progress(other),
    })?;
    Ok((base, final_image))
}

/// Within-image step fraction mapped into the 0.10..0.95 generation band.
#[cfg(test)]
mod process_fault_tests {
    use super::*;

    struct FaultGenerator {
        descriptor: gen_core::ModelDescriptor,
        poisoned: bool,
    }

    impl FaultGenerator {
        fn new(poisoned: bool) -> Self {
            Self {
                descriptor: gen_core::ModelDescriptor {
                    id: "render_fault_mock",
                    family: "test",
                    backend: "mlx",
                    modality: gen_core::Modality::Image,
                    capabilities: Default::default(),
                    encoder_contract: None,
                    denoiser_output_latent_space: None,
                    required_components: &[],
                    control_kinds: None,
                },
                poisoned,
            }
        }
    }

    impl Generator for FaultGenerator {
        fn descriptor(&self) -> &gen_core::ModelDescriptor {
            &self.descriptor
        }

        fn validate(&self, _request: &gen_core::GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _request: &gen_core::GenerationRequest,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<gen_core::GenerationOutput> {
            panic!("planned render must not fall back to legacy generation")
        }

        fn generate_planned_with_memory_execution(
            &self,
            _request: &gen_core::GenerationRequest,
            _plan: &gen_core::RenderPlan,
            _execution: Option<&gen_core::PreparedMemoryExecution>,
            _observer: Option<&mut dyn gen_core::PhaseObserver>,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<gen_core::GenerationReport> {
            if self.poisoned {
                Err(gen_core::Error::ProcessPoisoned(
                    "first provider device fault".into(),
                ))
            } else {
                Err(gen_core::Error::Unsupported("ordinary refusal".into()))
            }
        }
    }

    #[test]
    fn planned_render_preserves_typed_provider_poison_and_ordinary_error_class() {
        let request = gen_core::GenerationRequest {
            prompt: "a fox".into(),
            width: 64,
            height: 64,
            count: 1,
            seed: Some(7),
            steps: Some(1),
            ..Default::default()
        };
        let poison = FaultGenerator::new(true);
        let plan = gen_core::RenderPlan::base_image(
            poison.descriptor(),
            &request,
            gen_core::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 64,
                sampler: "euler",
                guidance: 3.5,
                sigmas: vec![1.0, 0.0],
                executed_steps: 1,
                capture_sigma: 0.0,
            },
        )
        .expect("weights-free plan");
        let surface = LaneRgbaSurface {
            render_plan: Some(&plan),
            ..Default::default()
        };
        let render = |generator: &dyn Generator| {
            render_on_surface(
                generator,
                "a fox",
                64,
                64,
                7,
                1,
                None,
                None,
                None,
                &[],
                None,
                None,
                None,
                None,
                None,
                None,
                false,
                None,
                None,
                None,
                &PromptEnhance::default(),
                gen_core::PromptEnhancementSink::default(),
                gen_core::PreviewSink::default(),
                &surface,
                &CancelFlag::new(),
                &mut |_| {},
            )
        };
        let fatal = render(&poison).expect_err("provider fault must fail render");
        assert!(
            matches!(fatal, WorkerError::ProcessPoisoned(ref detail) if detail == "first provider device fault")
        );
        let ordinary = render(&FaultGenerator::new(false)).expect_err("ordinary refusal");
        assert!(
            matches!(ordinary, WorkerError::Engine(ref detail) if detail == "generation failed: unsupported: ordinary refusal")
        );
    }

    /// A planned provider whose only render entry is the planned execution-report entry; it returns
    /// `.1` images.
    struct PlannedReporter(gen_core::ModelDescriptor, usize);

    impl Generator for PlannedReporter {
        fn descriptor(&self) -> &gen_core::ModelDescriptor {
            &self.0
        }

        fn validate(&self, _request: &gen_core::GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _request: &gen_core::GenerationRequest,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<gen_core::GenerationOutput> {
            panic!("planned render must not fall back to legacy generation")
        }

        fn generate_with_execution_report(
            &self,
            _request: &gen_core::GenerationRequest,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
            panic!("planned render must not take the unplanned report entry")
        }

        fn generate_planned_with_execution(
            &self,
            request: &gen_core::GenerationRequest,
            _plan: &gen_core::RenderPlan,
            _execution: Option<&gen_core::PreparedMemoryExecution>,
            _observer: Option<&mut dyn gen_core::PhaseObserver>,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
            gen_core::generator::CompletedGeneration::new(
                gen_core::GenerationReport::from_output(GenerationOutput::Images(
                    (0..self.1)
                        .map(|_| Image {
                            width: request.width,
                            height: request.height,
                            pixels: vec![0; (request.width * request.height * 3) as usize],
                        })
                        .collect(),
                )),
                ExecutionIdentity::Unavailable {
                    reason: ExecutionUnavailable {
                        code: "planned-attempt".into(),
                        detail: "fixture planned attempt".into(),
                        missing_facts: vec!["fixture replay".into()],
                    },
                },
                &self.0,
            )
        }
    }

    #[test]
    fn planned_render_publishes_the_planned_attempts_execution_report() {
        let generator = PlannedReporter(FaultGenerator::new(false).descriptor, 1);
        let request = gen_core::GenerationRequest {
            prompt: "a fox".into(),
            width: 64,
            height: 64,
            count: 1,
            seed: Some(7),
            steps: Some(1),
            ..Default::default()
        };
        let plan = gen_core::RenderPlan::base_image(
            generator.descriptor(),
            &request,
            gen_core::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 64,
                sampler: "euler",
                guidance: 3.5,
                sigmas: vec![1.0, 0.0],
                executed_steps: 1,
                capture_sigma: 0.0,
            },
        )
        .expect("weights-free plan");
        let sink = std::cell::RefCell::new(None);
        let surface = LaneRgbaSurface {
            render_plan: Some(&plan),
            execution_report: Some(&sink),
            ..Default::default()
        };
        let images = render_on_surface(
            &generator,
            "a fox",
            64,
            64,
            7,
            1,
            None,
            None,
            None,
            &[],
            None,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
            None,
            &PromptEnhance::default(),
            gen_core::PromptEnhancementSink::default(),
            gen_core::PreviewSink::default(),
            &surface,
            &CancelFlag::new(),
            &mut |_| {},
        )
        .expect("planned render");
        assert_eq!(images.len(), 1);
        let report = serde_json::to_value(sink.take().expect("planned execution report")).unwrap();
        assert_eq!(report["reason"]["code"], "planned-attempt");
    }

    #[cfg(target_os = "macos")]
    fn fixture_plan(
        generator: &dyn Generator,
        request: &GenerationRequest,
    ) -> gen_core::RenderPlan {
        gen_core::RenderPlan::base_image(
            generator.descriptor(),
            request,
            gen_core::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 64,
                sampler: "euler",
                guidance: 3.5,
                sigmas: vec![1.0, 0.0],
                executed_steps: 1,
                capture_sigma: 0.0,
            },
        )
        .expect("weights-free plan")
    }

    /// The MLX FLUX.1 ControlNet and PuLID lanes render through the planned report entry and
    /// publish its identity as that output's `workerExecutionReport` image fact.
    #[cfg(target_os = "macos")]
    #[test]
    fn mlx_conditional_lanes_publish_the_planned_attempts_report_as_an_image_fact() {
        let generator = PlannedReporter(FaultGenerator::new(false).descriptor, 1);
        let request = || gen_core::GenerationRequest {
            prompt: "a fox".into(),
            width: 64,
            height: 64,
            count: 1,
            seed: Some(7),
            steps: Some(1),
            ..Default::default()
        };
        let plan = fixture_plan(&generator, &request());

        // ControlNet: the lane's own render function.
        let (image, execution, _) = super::super::flux1_control::flux1_control_generate_one(
            &generator,
            request(),
            &plan,
            None,
            &mut |_| {},
        )
        .expect("planned control render");
        assert_eq!((image.width, image.height), (64, 64));
        let (tx, mut rx) = tokio::sync::mpsc::channel(2);
        assert!(send_execution_report(&tx, 3, execution).unwrap());

        // PuLID: the shared planned single-image render it calls.
        let (_, execution) = generate_planned_single_image(
            &generator,
            &mut request(),
            &plan,
            None,
            "PuLID-FLUX",
            &mut |_| {},
        )
        .expect("planned PuLID render");
        assert!(send_execution_report(&tx, 4, execution).unwrap());

        for expected in [3, 4] {
            match rx.try_recv().expect("image fact") {
                super::super::stream::GenEvent::ImageFacts { index, facts } => {
                    assert_eq!(index, expected);
                    assert_eq!(
                        facts["workerExecutionReport"]["reason"]["code"],
                        "planned-attempt"
                    );
                }
                _ => panic!("expected an ImageFacts event"),
            }
        }
        assert!(rx.try_recv().is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn mlx_conditional_lanes_refuse_a_missing_or_extra_image() {
        for count in [0, 2] {
            let generator = PlannedReporter(FaultGenerator::new(false).descriptor, count);
            let mut request = gen_core::GenerationRequest {
                prompt: "a fox".into(),
                width: 64,
                height: 64,
                count: 1,
                seed: Some(7),
                steps: Some(1),
                ..Default::default()
            };
            let plan = fixture_plan(&generator, &request);
            assert!(generate_planned_single_image(
                &generator,
                &mut request,
                &plan,
                None,
                "PuLID-FLUX",
                &mut |_| {},
            )
            .is_err());
        }
    }

    /// Codex P1 on PR #3434: the bespoke MLX FLUX.1 ControlNet / PuLID planned render must keep a
    /// provider's `ProcessPoisoned` class and mark owner cleanup unsafe, exactly as the generic
    /// planned path does, instead of erasing it into an engine error.
    #[cfg(target_os = "macos")]
    #[test]
    fn mlx_conditional_lanes_preserve_typed_provider_poison_and_mark_cleanup_unsafe() {
        std::thread::spawn(|| {
            let mut request = gen_core::GenerationRequest {
                prompt: "a fox".into(),
                width: 64,
                height: 64,
                count: 1,
                seed: Some(7),
                steps: Some(1),
                ..Default::default()
            };
            let poison = FaultGenerator::new(true);
            let plan = fixture_plan(&poison, &request);
            let ordinary = generate_planned_single_image(
                &FaultGenerator::new(false),
                &mut request,
                &plan,
                None,
                "PuLID-FLUX",
                &mut |_| {},
            )
            .expect_err("ordinary refusal");
            assert!(
                matches!(ordinary, WorkerError::Engine(ref detail) if detail == "PuLID-FLUX generation failed: unsupported: ordinary refusal"),
                "{ordinary:?}"
            );
            assert!(!crate::error::owner_process_poisoned());
            let fatal = generate_planned_single_image(
                &poison,
                &mut request,
                &plan,
                None,
                "PuLID-FLUX",
                &mut |_| {},
            )
            .expect_err("provider fault must fail render");
            assert!(
                matches!(fatal, WorkerError::ProcessPoisoned(ref detail) if detail == "first provider device fault"),
                "{fatal:?}"
            );
            assert!(crate::error::owner_process_poisoned());
        })
        .join()
        .expect("fault thread");
    }

    /// The shared mapping every Candle planned lane (strict control, IP-Adapter, PuLID) uses keeps
    /// the fatal class and marks owner cleanup unsafe; ordinary failures stay engine errors.
    #[test]
    fn generation_error_preserves_process_poison_for_every_planned_lane() {
        std::thread::spawn(|| {
            let ordinary = generation_error(
                "FLUX IP-Adapter generation failed",
                gen_core::Error::Unsupported("ordinary refusal".into()),
            );
            assert!(
                matches!(ordinary, WorkerError::Engine(ref detail) if detail == "FLUX IP-Adapter generation failed: unsupported: ordinary refusal"),
                "{ordinary:?}"
            );
            assert!(!crate::error::owner_process_poisoned());
            let fatal = generation_error(
                "FLUX IP-Adapter generation failed",
                gen_core::Error::ProcessPoisoned("device lost".into()),
            );
            assert!(matches!(fatal, WorkerError::ProcessPoisoned(ref detail) if detail == "device lost"));
            assert!(crate::error::owner_process_poisoned());
        })
        .join()
        .expect("fault thread");
    }
}

#[cfg(test)]
#[path = "tests/flux1_conditional_route_tests.rs"]
pub(super) mod flux1_conditional_route_tests;

#[cfg(test)]
mod hires_report_tests {
    use super::*;
    use gen_core::generator::CompletedGeneration;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Probe {
        descriptor: gen_core::ModelDescriptor,
        calls: AtomicUsize,
        fail_on: usize,
        cancel_on: usize,
        bad_output_on: usize,
        bad_output_count: usize,
    }

    impl Probe {
        fn new(fail_on: usize, cancel_on: usize) -> Self {
            Self {
                descriptor: gen_core::ModelDescriptor {
                    id: "hires-report-probe",
                    family: "test",
                    backend: "test",
                    modality: gen_core::Modality::Image,
                    capabilities: Default::default(),
                    denoiser_output_latent_space: None,
                    control_kinds: None,
                    encoder_contract: None,
                    required_components: &[],
                },
                calls: AtomicUsize::new(0),
                fail_on,
                cancel_on,
                bad_output_on: 0,
                bad_output_count: 1,
            }
        }

        fn with_output_count(call: usize, count: usize) -> Self {
            let mut probe = Self::new(0, 0);
            probe.bad_output_on = call;
            probe.bad_output_count = count;
            probe
        }

        fn render(
            &self,
            req: &GenerationRequest,
            on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<(GenerationOutput, ExecutionIdentity)> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            if call == self.fail_on {
                return Err(gen_core::Error::Msg("fixture pass failed".into()));
            }
            if call == self.cancel_on {
                req.cancel.cancel();
                return Err(gen_core::Error::Canceled);
            }
            on_progress(Progress::Step {
                current: 1,
                total: req.steps.unwrap_or(1),
            });
            let output_count = if call == self.bad_output_on {
                self.bad_output_count
            } else {
                1
            };
            Ok((
                GenerationOutput::Images(
                    (0..output_count)
                        .map(|_| Image {
                            width: req.width,
                            height: req.height,
                            pixels: vec![call as u8; (req.width * req.height * 3) as usize],
                        })
                        .collect(),
                ),
                ExecutionIdentity::Unavailable {
                    reason: ExecutionUnavailable {
                        code: format!("pass-{call}"),
                        detail: "fixture stage identity".into(),
                        missing_facts: vec!["fixture replay".into()],
                    },
                },
            ))
        }
    }

    impl Generator for Probe {
        fn descriptor(&self) -> &gen_core::ModelDescriptor {
            &self.descriptor
        }
        fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }
        fn generate(
            &self,
            req: &GenerationRequest,
            on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<GenerationOutput> {
            self.render(req, on_progress).map(|(output, _)| output)
        }
        fn generate_with_execution_report(
            &self,
            req: &GenerationRequest,
            on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<CompletedGeneration> {
            let (output, identity) = self.render(req, on_progress)?;
            let mut report = gen_core::GenerationReport::from_output(output);
            if let Some(config) = &req.features.nag {
                assert_eq!(config.negative_prompt, "spectacles");
                assert!(req.negative_prompt.is_none());
                report.nag = Some(gen_core::NagExecutionReport {
                    phi: config.phi,
                    tau: config.tau,
                    alpha: config.alpha,
                    active_steps: 1,
                });
            }
            CompletedGeneration::new(report, identity, &self.descriptor)
        }
    }

    fn run(
        probe: &Probe,
        sink: &std::cell::RefCell<Option<WorkerExecutionReport>>,
        cancel: &CancelFlag,
    ) -> WorkerResult<(u32, u32, Vec<u8>)> {
        run_with_nag(probe, sink, None, cancel)
    }

    fn run_with_nag(
        probe: &Probe,
        sink: &std::cell::RefCell<Option<WorkerExecutionReport>>,
        nag: Option<&std::cell::RefCell<Option<gen_core::NagExecutionReport>>>,
        cancel: &CancelFlag,
    ) -> WorkerResult<(u32, u32, Vec<u8>)> {
        let surface = LaneRgbaSurface {
            execution_report: Some(sink),
            nag_report: nag,
            controls: super::super::lane_controls::LaneRequestControls {
                nag: nag.map(|_| {
                    gen_core::NagConfig::from_authored("spectacles".to_owned(), 3.0, 1.5, 0.5)
                        .unwrap()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let base_request = build_render_request(
            "fixture",
            4,
            4,
            7,
            2,
            None,
            None,
            None,
            &[],
            None,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
            &PromptEnhance::default(),
            gen_core::PromptEnhancementSink::default(),
            gen_core::PreviewSink::default(),
            &surface,
            cancel,
        )?;
        let hires = HiresRefinement {
            produced_reference: gen_core::ProducedReference {
                from_pass: 0,
                width: 8,
                height: 8,
                strength: Some(0.5),
            },
            steps: 2,
            guidance: None,
            true_cfg: None,
        };
        render_hires_multi_pass_on_surface(
            probe,
            base_request,
            &hires,
            None,
            None,
            None,
            None,
            &PromptEnhance::default(),
            gen_core::PromptEnhancementSink::default(),
            &surface,
            &mut |_| {},
        )
    }

    #[test]
    fn nag_hires_receipt_counts_completed_passes_and_clears_failed_or_cancelled_retries() {
        let execution = std::cell::RefCell::new(None);
        let nag = std::cell::RefCell::new(None);
        for failing in [
            Probe::new(2, 0),
            Probe::new(0, 2),
            Probe::with_output_count(2, 0),
        ] {
            run_with_nag(
                &Probe::new(0, 0),
                &execution,
                Some(&nag),
                &CancelFlag::default(),
            )
            .unwrap();
            assert_eq!(
                nag.borrow().as_ref().unwrap(),
                &gen_core::NagExecutionReport {
                    phi: 3.0,
                    tau: 1.5,
                    alpha: 0.5,
                    active_steps: 2
                }
            );
            assert!(
                run_with_nag(&failing, &execution, Some(&nag), &CancelFlag::default()).is_err()
            );
            assert!(nag.borrow().is_none());
        }
    }

    #[test]
    fn hires_report_keeps_ordered_attempts_and_refuses_composite_exact_replay() {
        let probe = Probe::new(0, 0);
        let sink = std::cell::RefCell::new(None);
        let first = run(&probe, &sink, &CancelFlag::default()).unwrap();
        assert_eq!((first.0, first.1), (8, 8));
        let mut facts = crate::JsonObject::new();
        sink.take().unwrap().insert_image_facts(&mut facts).unwrap();
        let report = &facts["workerExecutionReport"];
        assert_eq!(report["state"], "unavailable");
        assert_eq!(
            report["reason"]["code"],
            "hires_fix_composite_replay_unavailable"
        );
        assert_eq!(report["stages"].as_array().unwrap().len(), 2);
        assert_eq!(report["stages"][0]["stage"], "base");
        assert_eq!(report["stages"][0]["execution"]["reason"]["code"], "pass-1");
        assert_eq!(report["stages"][1]["stage"], "refine");
        assert_eq!(report["stages"][1]["execution"]["reason"]["code"], "pass-2");
        assert_eq!(facts["workerExecutionStages"], report["stages"]);

        let mut ordinary_facts = crate::JsonObject::new();
        WorkerExecutionReport::Provider(ExecutionIdentity::provider_default())
            .insert_image_facts(&mut ordinary_facts)
            .unwrap();
        assert!(ordinary_facts.contains_key("workerExecutionReport"));
        assert!(!ordinary_facts.contains_key("workerExecutionStages"));

        run(&probe, &sink, &CancelFlag::default()).unwrap();
        let retry = serde_json::to_value(sink.take().unwrap()).unwrap();
        assert_eq!(retry["stages"][0]["execution"]["reason"]["code"], "pass-3");
        assert_eq!(retry["stages"][1]["execution"]["reason"]["code"], "pass-4");
    }

    #[test]
    fn hires_report_drops_failed_or_cancelled_attempts_and_rejects_wrong_stage_order() {
        for (fail_on, cancel_on) in [(2, 0), (0, 2)] {
            let probe = Probe::new(fail_on, cancel_on);
            let sink = std::cell::RefCell::new(Some(WorkerExecutionReport::Provider(
                ExecutionIdentity::provider_default(),
            )));
            assert!(run(&probe, &sink, &CancelFlag::default()).is_err());
            assert!(sink.borrow().is_none());
        }
        let identity = || WorkerExecutionReport::Provider(ExecutionIdentity::provider_default());
        assert!(completed_hires_report(vec![("base", identity())]).is_err());
        assert!(
            completed_hires_report(vec![("refine", identity()), ("base", identity())]).is_err()
        );
    }

    #[test]
    fn hires_report_refuses_zero_or_two_images_from_either_stage_and_clears_retry_sink() {
        for stage in [1, 2] {
            for count in [0, 2] {
                let probe = Probe::with_output_count(stage, count);
                let sink = std::cell::RefCell::new(Some(WorkerExecutionReport::Provider(
                    ExecutionIdentity::provider_default(),
                )));
                assert!(
                    run(&probe, &sink, &CancelFlag::default()).is_err(),
                    "stage {stage} with {count} images must fail"
                );
                assert!(sink.borrow().is_none());
                run(&probe, &sink, &CancelFlag::default()).unwrap();
                let retry = serde_json::to_value(sink.take().unwrap()).unwrap();
                let first_retry_call = if stage == 1 { 2 } else { 3 };
                assert_eq!(
                    retry["stages"][0]["execution"]["reason"]["code"],
                    format!("pass-{first_retry_call}")
                );
                assert_eq!(
                    retry["stages"][1]["execution"]["reason"]["code"],
                    format!("pass-{}", first_retry_call + 1)
                );
            }
        }
    }

    #[test]
    fn lane_surface_forwards_pag_preserves_progress_and_cancellation_and_captures_pag_receipt() {
        struct PagProbe {
            descriptor: gen_core::ModelDescriptor,
            seen_pag: std::sync::Mutex<Option<Option<gen_core::PagConfig>>>,
            cancel_at_step: Option<u32>,
        }
        impl PagProbe {
            fn run_probe(
                &self,
                req: &gen_core::GenerationRequest,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<gen_core::GenerationReport> {
                *self.seen_pag.lock().unwrap() = Some(req.features.pag.clone());
                let total = req.steps.unwrap_or(4);
                for current in 1..=total {
                    if self.cancel_at_step == Some(current) {
                        req.cancel.cancel();
                    }
                    if req.cancel.is_cancelled() {
                        return Err(gen_core::Error::Canceled);
                    }
                    on_progress(Progress::Step { current, total });
                }
                let mut report = gen_core::GenerationReport::from_output(
                    gen_core::GenerationOutput::Images(vec![gen_core::Image {
                        width: req.width,
                        height: req.height,
                        pixels: vec![9; (req.width * req.height * 3) as usize],
                    }]),
                );
                report.pag = req
                    .features
                    .pag
                    .as_ref()
                    .map(|pag| gen_core::PagExecutionReport {
                        scale: pag.scale,
                        adaptive_scale: pag.adaptive_scale.unwrap_or(0.0),
                        layers: pag.layers.clone().unwrap_or_else(|| vec![2, 5]),
                        start: pag.start.unwrap_or(0.05),
                        stop: pag.stop.unwrap_or(0.85),
                        active_steps: 3,
                        total_steps: total,
                    });
                Ok(report)
            }
        }
        impl gen_core::Generator for PagProbe {
            fn descriptor(&self) -> &gen_core::ModelDescriptor {
                &self.descriptor
            }
            fn validate(&self, _req: &gen_core::GenerationRequest) -> gen_core::Result<()> {
                Ok(())
            }
            fn generate(
                &self,
                req: &gen_core::GenerationRequest,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<gen_core::GenerationOutput> {
                Ok(self.run_probe(req, on_progress)?.output.unwrap())
            }
            fn generate_with_execution_report(
                &self,
                req: &gen_core::GenerationRequest,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<CompletedGeneration> {
                let report = self.run_probe(req, on_progress)?;
                CompletedGeneration::new(
                    report,
                    ExecutionIdentity::provider_default(),
                    &self.descriptor,
                )
            }
        }

        let probe = PagProbe {
            descriptor: gen_core::ModelDescriptor {
                id: "flux2_dev",
                family: "flux2",
                backend: "test",
                modality: gen_core::Modality::Image,
                capabilities: gen_core::Capabilities::default(),
                denoiser_output_latent_space: None,
                control_kinds: None,
                encoder_contract: None,
                required_components: &[],
            },
            seen_pag: std::sync::Mutex::new(None),
            cancel_at_step: None,
        };
        let pag_cfg = gen_core::PagConfig {
            scale: 1.5,
            layers: Some(vec![2, 5]),
            start: Some(0.05),
            stop: Some(0.85),
            adaptive_scale: Some(0.25),
        };
        let pag_sink = std::cell::RefCell::new(None);
        let exec_sink = std::cell::RefCell::new(None);
        let mut steps = Vec::new();
        let images = render_on_surface(
            &probe,
            "a lighthouse",
            64,
            64,
            42,
            4,
            Some(4.0),
            None,
            None,
            &[],
            None,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
            None,
            &PromptEnhance::default(),
            gen_core::PromptEnhancementSink::default(),
            gen_core::PreviewSink::default(),
            &LaneRgbaSurface {
                controls: super::super::lane_controls::LaneRequestControls {
                    pag: Some(pag_cfg.clone()),
                    ..Default::default()
                },
                execution_report: Some(&exec_sink),
                pag_report: Some(&pag_sink),
                ..Default::default()
            },
            &CancelFlag::default(),
            &mut |p| {
                if let Progress::Step { current, total } = p {
                    steps.push((current, total));
                }
            },
        )
        .expect("PAG render succeeds");
        assert_eq!(images.len(), 1);
        assert_eq!(steps, vec![(1, 4), (2, 4), (3, 4), (4, 4)]);
        assert_eq!(*probe.seen_pag.lock().unwrap(), Some(Some(pag_cfg)));
        let captured = pag_sink.take().expect("pag execution report captured");
        assert_eq!(captured.active_steps, 3);
        assert_eq!(captured.total_steps, 4);

        // Cancellation mid-run leaves pag_sink empty and returns Canceled
        let cancelling_probe = PagProbe {
            descriptor: probe.descriptor,
            seen_pag: std::sync::Mutex::new(None),
            cancel_at_step: Some(2),
        };
        let cancel = CancelFlag::default();
        let cancel_pag_sink = std::cell::RefCell::new(None);
        let mut cancel_steps = Vec::new();
        let err = render_on_surface(
            &cancelling_probe,
            "a lighthouse",
            64,
            64,
            42,
            4,
            Some(4.0),
            None,
            None,
            &[],
            None,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
            None,
            &PromptEnhance::default(),
            gen_core::PromptEnhancementSink::default(),
            gen_core::PreviewSink::default(),
            &LaneRgbaSurface {
                controls: super::super::lane_controls::LaneRequestControls {
                    pag: Some(gen_core::PagConfig {
                        scale: 1.5,
                        layers: Some(vec![2]),
                        start: None,
                        stop: None,
                        adaptive_scale: None,
                    }),
                    ..Default::default()
                },
                pag_report: Some(&cancel_pag_sink),
                ..Default::default()
            },
            &cancel,
            &mut |p| {
                if let Progress::Step { current, total } = p {
                    cancel_steps.push((current, total));
                }
            },
        )
        .expect_err("cancelled PAG render must error");
        assert!(cancel.is_cancelled());
        assert_eq!(cancel_steps, vec![(1, 4)]);
        assert!(
            err.to_string().to_ascii_lowercase().contains("cancel"),
            "{err:?}"
        );
        assert!(cancel_pag_sink.borrow().is_none());
    }

    #[test]
    fn sw_6942_lane_surface_forwards_low_res_start_once_to_base_pass0_only_and_captures_receipt() {
        type SeenPassRequest = (
            u32,
            u32,
            Option<gen_core::LowResStartSpec>,
            Option<f32>,
            bool,
        );

        struct LowResHiresProbe {
            descriptor: gen_core::ModelDescriptor,
            seen_requests: std::sync::Mutex<Vec<SeenPassRequest>>,
        }

        impl LowResHiresProbe {
            fn run_pass(
                &self,
                req: &gen_core::GenerationRequest,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<gen_core::GenerationReport> {
                self.seen_requests.lock().unwrap().push((
                    req.width,
                    req.height,
                    req.features.low_res_start,
                    req.strength,
                    req.source_image.is_some(),
                ));
                let total = req.steps.unwrap_or(4);
                for current in 1..=total {
                    on_progress(Progress::Step { current, total });
                }
                let mut report = gen_core::GenerationReport::from_output(
                    gen_core::GenerationOutput::Images(vec![gen_core::Image {
                        width: req.width,
                        height: req.height,
                        pixels: vec![7; (req.width * req.height * 3) as usize],
                    }]),
                );
                if let Some(spec) = req.features.low_res_start {
                    let total_usize = total as usize;
                    let resolved_plan = spec
                        .resolve_geometry(
                            "flux1_dev",
                            req.width,
                            req.height,
                            total_usize,
                            8,
                            2,
                            16,
                            16,
                        )
                        .unwrap();
                    let sigmas: Vec<f32> = (0..=total_usize)
                        .map(|i| 1.0 - (i as f32 / (total_usize as f32)))
                        .collect();
                    report.low_res_start = Some(
                        resolved_plan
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
                                64,
                            )
                            .unwrap(),
                    );
                }
                Ok(report)
            }
        }

        impl gen_core::Generator for LowResHiresProbe {
            fn descriptor(&self) -> &gen_core::ModelDescriptor {
                &self.descriptor
            }
            fn validate(&self, _req: &gen_core::GenerationRequest) -> gen_core::Result<()> {
                Ok(())
            }
            fn generate(
                &self,
                req: &gen_core::GenerationRequest,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<gen_core::GenerationOutput> {
                Ok(self.run_pass(req, on_progress)?.output.unwrap())
            }
            fn generate_with_execution_report(
                &self,
                req: &gen_core::GenerationRequest,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<CompletedGeneration> {
                let report = self.run_pass(req, on_progress)?;
                CompletedGeneration::new(
                    report,
                    ExecutionIdentity::provider_default(),
                    &self.descriptor,
                )
            }
        }

        let probe = LowResHiresProbe {
            descriptor: gen_core::ModelDescriptor {
                id: "flux1_dev",
                family: "flux1",
                backend: "test",
                modality: gen_core::Modality::Image,
                capabilities: gen_core::Capabilities::default(),
                denoiser_output_latent_space: Some(&gen_core::FLUX1_LATENT_SPACE),
                control_kinds: None,
                encoder_contract: None,
                required_components: &[],
            },
            seen_requests: std::sync::Mutex::new(Vec::new()),
        };

        let low_res_spec = gen_core::LowResStartSpec::new(2, Some(0.5));
        let source_img = (
            gen_core::Image {
                width: 64,
                height: 64,
                pixels: vec![1; 64 * 64 * 3],
            },
            0.75_f32,
        );
        let low_res_sink = std::cell::RefCell::new(None);
        let exec_sink = std::cell::RefCell::new(None);
        let cancel = CancelFlag::default();
        let surface = LaneRgbaSurface {
            controls: super::super::lane_controls::LaneRequestControls {
                low_res_start: Some(low_res_spec),
                ..Default::default()
            },
            source_image: Some(&source_img),
            execution_report: Some(&exec_sink),
            low_res_start_report: Some(&low_res_sink),
            ..Default::default()
        };
        let base_request = build_render_request(
            "a castle",
            64,
            64,
            99,
            4,
            Some(3.5),
            None,
            None,
            &[],
            None,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
            &PromptEnhance::default(),
            gen_core::PromptEnhancementSink::default(),
            gen_core::PreviewSink::default(),
            &surface,
            &cancel,
        )
        .expect("base request");
        let hires = HiresRefinement {
            produced_reference: gen_core::ProducedReference {
                from_pass: 0,
                width: 128,
                height: 128,
                strength: Some(0.4),
            },
            steps: 3,
            guidance: Some(3.5),
            true_cfg: None,
        };
        let out = render_hires_multi_pass_on_surface(
            &probe,
            base_request,
            &hires,
            None,
            None,
            None,
            None,
            &PromptEnhance::default(),
            gen_core::PromptEnhancementSink::default(),
            &surface,
            &mut |_| {},
        )
        .expect("low_res_start + hires-fix render succeeds");

        assert_eq!((out.0, out.1), (128, 128));
        let seen = probe.seen_requests.lock().unwrap().clone();
        assert_eq!(seen.len(), 2, "must execute base pass 0 and hires pass 1");
        // Base pass 0 receives low_res_start and ordinary img2img source_image + strength:
        assert_eq!(seen[0], (64, 64, Some(low_res_spec), Some(0.75), true));
        // Hires refinement pass 1 runs WITHOUT low_res_start and without pass-0 source_image:
        assert_eq!(seen[1], (128, 128, None, None, false));

        // Base pass 0's low_res_start receipt is preserved onto the final surface sink:
        let receipt = low_res_sink
            .take()
            .expect("base pass 0 low_res_start receipt preserved");
        assert_eq!(receipt.k, 2);
        assert_eq!((receipt.low_width, receipt.low_height), (32, 32));
        assert_eq!((receipt.full_width, receipt.full_height), (64, 64));
    }

    #[cfg(native_lane)]
    #[test]
    fn sw_6948_eng2_hires_fix_multi_pass_render_plan_and_low_res_start_compilation() {
        let root = tempfile::tempdir().expect("fixture root");
        let base_dir = root.path().join("base");
        let ip_dir = root.path().join("ip_adapter");
        std::fs::create_dir_all(&base_dir).expect("base dir");
        std::fs::create_dir_all(&ip_dir).expect("ip dir");
        let base_spec = gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(base_dir));
        let ip_spec = base_spec
            .clone()
            .with_ip_adapter(gen_core::WeightsSource::Dir(ip_dir));
        let _ = &ip_spec;
        let registry = crate::inference_runtime::media();

        // 1. Cohort membership predicate covers all ENG-2 routes and excludes ENG-5/ENG-4/ENG-6/ENG-7 routes.
        for eng2_route in [
            "flux1_schnell",
            "flux1_dev",
            "flux1_dev_control",
            "pulid_flux",
            "flux2_dev",
            "flux2_klein_9b",
            "flux2_dev_edit",
            "flux2_klein_9b_edit",
            "flux2_klein_9b_kv_edit",
            "flux2_dev_control",
            "anima",
            "anima_base",
            "anima_aesthetic",
            "anima_turbo",
            "sd3_5_large",
            "sd3_5_large_turbo",
            "sd3_5_medium",
            "sana_1600m",
            "qwen_image",
            "qwen_image_edit",
            "qwen_image_control",
            "qwen_image_2_1",
            "qwen_image_2_1_turbo",
            "z_image",
            "z_image_turbo",
            "z_image_control",
            "z_image_turbo_control",
            "kolors",
            "sdxl",
        ] {
            assert!(
                is_eng2_preload_planned_engine(eng2_route),
                "{eng2_route} must be in the ENG-2 pre-load planned cohort"
            );
        }
        for excluded_route in [
            "sana_sprint_1600m",
            "krea_2_raw",
            "krea_2_turbo",
            "flux3_klein",
            "ideogram_4",
        ] {
            assert!(
                !is_eng2_preload_planned_engine(excluded_route),
                "{excluded_route} must NOT be in the ENG-2 pre-load planned cohort"
            );
        }

        // SW-7066 / PAT-3: an unseen FamilyModel route registered with a RenderPlanRegistration
        // automatically participates in pre-load RenderPlan compilation with zero hardcoded edits.
        fn pat3_fixture_descriptor() -> gen_core::ModelDescriptor {
            gen_core::ModelDescriptor {
                id: "pat3_demo_z_image",
                family: "z-image",
                backend: "mlx",
                modality: gen_core::Modality::Image,
                capabilities: gen_core::Capabilities::default(),
                denoiser_output_latent_space: None,
                control_kinds: None,
                encoder_contract: None,
                required_components: &[],
            }
        }
        fn pat3_fixture_load(
            _spec: &gen_core::LoadSpec,
        ) -> gen_core::Result<Box<dyn gen_core::Generator>> {
            Err(gen_core::Error::Unsupported("fixture only".into()))
        }
        fn pat3_fixture_plan(
            _spec: &gen_core::LoadSpec,
            _req: &gen_core::GenerationRequest,
        ) -> gen_core::Result<Option<gen_core::RenderPlan>> {
            Ok(None)
        }
        let pat3_registry = gen_core::ProviderRegistryBuilder::new()
            .register_generator(gen_core::ModelRegistration {
                descriptor: pat3_fixture_descriptor,
                load: pat3_fixture_load,
                footprint: None,
            })
            .register_render_plan(gen_core::RenderPlanRegistration {
                provider_id: "pat3_demo_z_image",
                compile: pat3_fixture_plan,
            })
            .build()
            .expect("build pat3 fixture registry");
        assert!(
            !is_legacy_unconditionally_preload_planned_engine("pat3_demo_z_image"),
            "pat3_demo_z_image must not appear in legacy hardcoded list"
        );
        assert!(
            is_unconditionally_preload_planned_engine_in(&pat3_registry, "pat3_demo_z_image"),
            "registered RenderPlanRegistration must derive unconditional preload planning"
        );
        assert!(
            is_eng2_preload_planned_engine_in(&pat3_registry, "pat3_demo_z_image"),
            "registered RenderPlanRegistration must derive ENG-2 preload planning"
        );
        assert!(
            !is_eng2_preload_planned_engine_in(&pat3_registry, "pat3_unregistered_route"),
            "unregistered route without planner stays unplanned"
        );

        // 2. Single-pass ENG-2 compilation with low_res_start across all ENG-2 base families.
        type SinglePassRouteCase<'a> = (
            &'a str,
            Option<&'a str>,
            Option<&'a str>,
            Option<f32>,
            Option<f32>,
        );
        let low_res_spec = gen_core::LowResStartSpec::new(2, Some(0.5));
        let single_pass_routes: &[SinglePassRouteCase<'_>] = &[
            ("flux1_schnell", None, None, None, None),
            ("flux1_dev", None, None, Some(3.5), None),
            ("flux2_dev", None, None, Some(3.5), None),
            ("flux2_klein_9b", None, None, None, None),
            ("anima_base", None, None, Some(4.0), None),
            ("anima_aesthetic", None, None, Some(4.0), None),
            ("anima_turbo", None, None, None, None),
            ("sd3_5_large", None, None, Some(4.5), None),
            ("sd3_5_large_turbo", None, None, None, None),
            ("sd3_5_medium", None, None, Some(4.5), None),
            ("sana_1600m", None, None, Some(4.5), None),
            ("qwen_image", None, None, None, Some(4.0)),
            ("qwen_image_2_1", None, None, None, Some(4.0)),
            ("qwen_image_2_1_turbo", None, None, None, None),
            ("z_image", None, None, Some(4.0), None),
            ("z_image_turbo", None, None, None, None),
            ("kolors", Some("euler"), Some("karras"), Some(5.0), None),
            ("sdxl", Some("euler"), Some("karras"), Some(7.0), None),
        ];

        let spec_for_single_pass = |route: &str| -> gen_core::LoadSpec {
            if route == "qwen_image_2_1_turbo" {
                gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(
                    root.path().join("qwen_image_2_1_turbo_synthetic"),
                ))
            } else {
                base_spec.clone()
            }
        };
        for &(route, sampler, scheduler, guidance, true_cfg) in single_pass_routes {
            let route_spec = spec_for_single_pass(route);
            let mut req = gen_core::GenerationRequest {
                prompt: "a mountain lake at sunrise".to_owned(),
                width: 1024,
                height: 1024,
                count: 1,
                seed: Some(17),
                steps: Some(6),
                guidance,
                true_cfg,
                sampler: sampler.map(Into::into),
                scheduler: scheduler.map(Into::into),
                ..Default::default()
            };
            req.features.low_res_start = Some(low_res_spec);
            let prepared = compile_prepared_render(registry, route, &route_spec, &req, None)
                .unwrap_or_else(|error| {
                    panic!("{route}: single-pass low_res_start render plan failed: {error}")
                });
            let plan = prepared
                .pass()
                .unwrap_or_else(|| panic!("{route}: expected Some(RenderPlan)"));
            assert!(prepared.multi_pass().is_none(), "{route}");
            assert_eq!(plan.pass_index(), 0, "{route}");
            assert_eq!(plan.output_size(), (1024, 1024), "{route}");
            let resolved_low_res = plan
                .low_res_start()
                .unwrap_or_else(|| panic!("{route}: RenderPlan must bind low_res_start"));
            assert_eq!(resolved_low_res.k, 2, "{route}");
            assert_eq!(
                (resolved_low_res.low_width, resolved_low_res.low_height),
                (512, 512),
                "{route}"
            );
            assert_eq!(
                (resolved_low_res.full_width, resolved_low_res.full_height),
                (1024, 1024),
                "{route}"
            );
        }

        // 3. Two-pass Hires.fix MultiPassRenderPlan compilation and ProducedReference validation
        // across all reference-accepting ENG-2 routes (including low_res_start on pass 0 only!).
        let hires = HiresRefinement {
            produced_reference: gen_core::ProducedReference {
                from_pass: 0,
                width: 1280,
                height: 1280,
                strength: Some(0.45),
            },
            steps: 6,
            guidance: None,
            true_cfg: None,
        };
        type TwoPassRouteCase<'a> = (
            &'a str,
            &'a gen_core::LoadSpec,
            Option<&'a str>,
            Option<&'a str>,
            Option<f32>,
            Option<f32>,
        );
        #[cfg(target_os = "macos")]
        let two_pass_routes: &[TwoPassRouteCase<'_>] = &[
            ("flux1_dev", &ip_spec, None, None, Some(3.5), None),
            ("flux2_dev", &base_spec, None, None, Some(3.5), None),
            ("flux2_klein_9b", &base_spec, None, None, None, None),
            ("sd3_5_large", &base_spec, None, None, Some(4.5), None),
            ("sd3_5_large_turbo", &base_spec, None, None, None, None),
            ("sd3_5_medium", &base_spec, None, None, Some(4.5), None),
            ("sana_1600m", &base_spec, None, None, Some(4.5), None),
            ("qwen_image", &base_spec, None, None, None, Some(4.0)),
            ("z_image", &base_spec, None, None, Some(4.0), None),
            ("z_image_turbo", &base_spec, None, None, None, None),
            (
                "kolors",
                &base_spec,
                Some("euler"),
                Some("karras"),
                Some(5.0),
                None,
            ),
            (
                "sdxl",
                &base_spec,
                Some("euler"),
                Some("karras"),
                Some(7.0),
                None,
            ),
        ];
        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        let two_pass_routes: &[TwoPassRouteCase<'_>] = &[
            ("sd3_5_large", &base_spec, None, None, Some(4.5), None),
            ("sd3_5_large_turbo", &base_spec, None, None, None, None),
            ("sd3_5_medium", &base_spec, None, None, Some(4.5), None),
            ("sana_1600m", &base_spec, None, None, Some(4.5), None),
            ("z_image", &base_spec, None, None, Some(4.0), None),
            ("z_image_turbo", &base_spec, None, None, None, None),
            (
                "kolors",
                &base_spec,
                Some("euler"),
                Some("karras"),
                Some(5.0),
                None,
            ),
        ];

        let pass0_ref = gen_core::Conditioning::Reference {
            image: gen_core::Image {
                width: 512,
                height: 512,
                pixels: vec![96; 512 * 512 * 3],
            },
            strength: Some(0.65),
        };
        let wrong_768 = gen_core::Image {
            width: 768,
            height: 768,
            pixels: vec![42; 768 * 768 * 3],
        };

        for &(route, spec, sampler, scheduler, guidance, true_cfg) in two_pass_routes {
            let needs_pass0_ref = matches!(route, "flux1_dev" | "qwen_image_edit");
            let (base_dim, hires_dim) = if matches!(route, "kolors" | "sdxl") {
                (1024, 1280)
            } else {
                (512, 1024)
            };
            let mut route_hires = hires;
            route_hires.produced_reference.width = hires_dim;
            route_hires.produced_reference.height = hires_dim;
            route_hires.guidance = guidance;
            route_hires.true_cfg = true_cfg;
            let stretched_hires = gen_core::Image {
                width: hires_dim,
                height: hires_dim,
                pixels: vec![42; (hires_dim * hires_dim * 3) as usize],
            };

            let mut first = gen_core::GenerationRequest {
                prompt: "a coastal lighthouse".to_owned(),
                width: base_dim,
                height: base_dim,
                count: 1,
                seed: Some(29),
                steps: Some(6),
                guidance,
                true_cfg,
                sampler: sampler.map(Into::into),
                scheduler: scheduler.map(Into::into),
                conditioning: if needs_pass0_ref {
                    vec![pass0_ref.clone()]
                } else {
                    Vec::new()
                },
                ..Default::default()
            };
            first.features.low_res_start = if needs_pass0_ref {
                None
            } else {
                Some(low_res_spec)
            };
            let refine = gen_core::GenerationRequest {
                prompt: "a coastal lighthouse".to_owned(),
                width: hires_dim,
                height: hires_dim,
                count: 1,
                seed: Some(29),
                steps: Some(6),
                guidance,
                true_cfg,
                sampler: sampler.map(Into::into),
                scheduler: scheduler.map(Into::into),
                enhance_prompt: route == "flux2_dev",
                ..Default::default()
            };

            let prepared = compile_prepared_render(
                registry,
                route,
                spec,
                &first,
                Some((&refine, &route_hires)),
            )
            .unwrap_or_else(|error| {
                panic!(
                    "{route}: two-pass Hires.fix MultiPassRenderPlan compilation failed: {error}"
                )
            });
            let multi_pass = prepared
                .multi_pass()
                .unwrap_or_else(|| panic!("{route}: expected two-pass MultiPassRenderPlan"));
            let [first_plan, refine_plan] = multi_pass.passes() else {
                panic!("{route}: expected 2 passes");
            };

            assert_eq!(first_plan.pass_index(), 0, "{route}");
            assert_eq!(first_plan.output_size(), (base_dim, base_dim), "{route}");
            assert_eq!(
                first_plan.low_res_start().is_some(),
                !needs_pass0_ref,
                "{route}: pass 0 must retain low_res_start when noise-start"
            );

            assert_eq!(refine_plan.pass_index(), 1, "{route}");
            assert_eq!(refine_plan.output_size(), (hires_dim, hires_dim), "{route}");
            assert!(
                refine_plan.low_res_start().is_none(),
                "{route}: pass 1 must NEVER carry low_res_start (FEAT-1)"
            );
            assert_eq!(
                refine_plan.produced_reference(),
                Some(route_hires.produced_reference),
                "{route}"
            );
            check_produced_reference(refine_plan, &stretched_hires).unwrap_or_else(|e| {
                panic!("{route}: valid {hires_dim}x{hires_dim} produced reference failed: {e}")
            });
            assert!(
                matches!(
                    check_produced_reference(refine_plan, &wrong_768),
                    Err(WorkerError::InvalidPayload(_))
                ),
                "{route}: mismatched produced reference size must be rejected"
            );
        }

        // 4. T2I-only / non-img2img-noise-blend ENG-2 routes (lens, anima_base,
        // qwen_image_2_1, qwen_image_2_1_turbo, base flux1_dev without IP-Adapter)
        // refuse two-pass Hires.fix with fractional denoising_strength before load with InvalidPayload.
        for qwen_model in ["qwen_image_2_1", "qwen_image_2_1_turbo"] {
            let payload = serde_json::json!({
                "projectId": "p",
                "model": qwen_model,
                "prompt": "a portrait",
                "width": 512,
                "height": 512,
                "hiresFix": {
                    "enabled": true,
                    "upscaleBy": 2.0,
                    "denoisingStrength": 0.55
                }
            });
            let obj = payload.as_object().unwrap();
            let req = ImageRequest::from_resolved(obj, obj).unwrap();
            let qwen_hires =
                HiresRefinement::from_request(&req, 6, None, Some(4.0)).expect("hires refinement");
            assert!(
                (qwen_hires.strength().unwrap() - 0.45).abs() < 1e-6,
                "{qwen_model}: HiresRefinement::from_request must translate denoising_strength without silent 1.0 override"
            );
            let first = gen_core::GenerationRequest {
                prompt: "a portrait".to_owned(),
                width: 512,
                height: 512,
                count: 1,
                seed: Some(7),
                steps: Some(4),
                true_cfg: (qwen_model == "qwen_image_2_1").then_some(4.0),
                ..Default::default()
            };
            let refine = gen_core::GenerationRequest {
                prompt: "a portrait".to_owned(),
                width: 1024,
                height: 1024,
                count: 1,
                seed: Some(7),
                steps: Some(6),
                true_cfg: (qwen_model == "qwen_image_2_1").then_some(4.0),
                ..Default::default()
            };
            assert!(
                matches!(
                    compile_hires_multi_pass_plan(
                        registry,
                        qwen_model,
                        &base_spec,
                        &first,
                        &refine,
                        qwen_hires.produced_reference,
                    ),
                    Err(WorkerError::InvalidPayload(_))
                ),
                "{qwen_model}: compile_hires_multi_pass_plan must reject fractional denoising_strength pre-load"
            );
        }
        for t2i_only_route in ["flux1_dev", "anima_base"] {
            let first = gen_core::GenerationRequest {
                prompt: "a portrait".to_owned(),
                width: 512,
                height: 512,
                count: 1,
                seed: Some(7),
                steps: Some(4),
                ..Default::default()
            };
            let refine = gen_core::GenerationRequest {
                prompt: "a portrait".to_owned(),
                width: 1024,
                height: 1024,
                count: 1,
                seed: Some(7),
                steps: Some(6),
                ..Default::default()
            };
            assert!(
                matches!(
                    compile_prepared_render(
                        registry,
                        t2i_only_route,
                        &base_spec,
                        &first,
                        Some((&refine, &hires)),
                    ),
                    Err(WorkerError::InvalidPayload(_))
                ),
                "{t2i_only_route}: T2I-only route must refuse two-pass Hires.fix before load"
            );
        }

        // 5. After SW-6966 (`FamilyDriver` migration for native SDXL and Kolors), native
        // ancestral/discrete Kolors and MLX SDXL routes now compile two-pass MultiPassRenderPlan
        // directly; Candle SDXL still returns None for non-Candle `discrete` scheduler.
        for (eng5_route, eng5_sampler, eng5_scheduler, expects_plan) in [
            ("kolors", Some("euler_discrete"), None, true),
            ("kolors", Some("euler"), Some("discrete"), true),
            (
                "sdxl",
                Some("euler"),
                Some("discrete"),
                cfg!(target_os = "macos"),
            ),
        ] {
            let first = gen_core::GenerationRequest {
                prompt: "a street scene".to_owned(),
                width: 512,
                height: 512,
                count: 1,
                seed: Some(11),
                steps: Some(6),
                sampler: eng5_sampler.map(Into::into),
                scheduler: eng5_scheduler.map(Into::into),
                ..Default::default()
            };
            let refine = gen_core::GenerationRequest {
                prompt: "a street scene".to_owned(),
                width: 1024,
                height: 1024,
                count: 1,
                seed: Some(11),
                steps: Some(6),
                sampler: eng5_sampler.map(Into::into),
                scheduler: eng5_scheduler.map(Into::into),
                ..Default::default()
            };
            let prepared = compile_prepared_render(
                registry,
                eng5_route,
                &base_spec,
                &first,
                Some((&refine, &hires)),
            )
            .expect("ENG-5 native Kolors/SDXL must not fail pre-load planning");
            if expects_plan {
                assert!(
                    prepared.multi_pass().is_some(),
                    "{eng5_route} ({eng5_sampler:?}/{eng5_scheduler:?}) must compile two-pass MultiPassRenderPlan on SW-6966 FamilyDriver"
                );
            } else {
                assert_eq!(
                    prepared,
                    PreparedRender::Unplanned,
                    "{eng5_route} ({eng5_sampler:?}/{eng5_scheduler:?}) must defer when backend has no native planner"
                );
            }
        }
    }

    #[test]
    fn sw_6948_eng2_hires_fix_two_pass_execution_prompt_enhancement_progress_and_low_res_start_pass0_only(
    ) {
        struct PlannedHiresProbe {
            descriptor: gen_core::ModelDescriptor,
            seen_requests: std::sync::Mutex<Vec<gen_core::GenerationRequest>>,
            seen_plan_indices: std::sync::Mutex<Vec<Option<usize>>>,
        }

        impl PlannedHiresProbe {
            fn execute_pass(
                &self,
                req: &gen_core::GenerationRequest,
                plan: Option<&gen_core::RenderPlan>,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<CompletedGeneration> {
                if let Some(plan) = plan {
                    plan.check_request(&self.descriptor, req)?;
                }
                self.seen_requests.lock().unwrap().push(req.clone());
                self.seen_plan_indices
                    .lock()
                    .unwrap()
                    .push(plan.map(gen_core::RenderPlan::pass_index));
                if req.prompt_enhancement.is_active() {
                    req.prompt_enhancement
                        .emit(gen_core::PromptEnhancementReport::enhanced(
                            &req.prompt,
                            format!("{} [enhanced on pass 1]", req.prompt),
                        ));
                }
                let total = req.steps.unwrap_or(4);
                for current in 1..=total {
                    on_progress(Progress::Step { current, total });
                }
                on_progress(Progress::Decoding);
                let pixel_val = if plan.map(gen_core::RenderPlan::pass_index) == Some(0) {
                    11_u8
                } else {
                    22_u8
                };
                let mut report = gen_core::GenerationReport::from_output(
                    gen_core::GenerationOutput::Images(vec![gen_core::Image {
                        width: req.width,
                        height: req.height,
                        pixels: vec![pixel_val; (req.width * req.height * 3) as usize],
                    }]),
                );
                if let Some(spec) = req.features.low_res_start {
                    let resolved = spec
                        .resolve_geometry(
                            self.descriptor.id,
                            req.width,
                            req.height,
                            total as usize,
                            8,
                            2,
                            16,
                            256,
                        )
                        .unwrap();
                    let sigmas: Vec<f32> = (0..=total as usize)
                        .map(|i| 1.0 - (i as f32 / (total as f32)))
                        .collect();
                    report.low_res_start = Some(
                        resolved
                            .execution_report(
                                0,
                                &sigmas,
                                gen_core::sampling::Solver::Euler,
                                "cfg_guided",
                                4.5,
                                "base_dit",
                                "bf16",
                                2,
                                1,
                                16,
                                64,
                            )
                            .unwrap(),
                    );
                }
                CompletedGeneration::new(
                    report,
                    ExecutionIdentity::provider_default(),
                    &self.descriptor,
                )
            }
        }

        impl gen_core::Generator for PlannedHiresProbe {
            fn descriptor(&self) -> &gen_core::ModelDescriptor {
                &self.descriptor
            }
            fn validate(&self, _req: &gen_core::GenerationRequest) -> gen_core::Result<()> {
                Ok(())
            }
            fn generate(
                &self,
                req: &gen_core::GenerationRequest,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<gen_core::GenerationOutput> {
                Ok(self
                    .execute_pass(req, None, on_progress)?
                    .generation
                    .output
                    .unwrap())
            }
            fn generate_with_execution_report(
                &self,
                req: &gen_core::GenerationRequest,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<CompletedGeneration> {
                self.execute_pass(req, None, on_progress)
            }
            fn generate_planned_with_execution(
                &self,
                req: &gen_core::GenerationRequest,
                plan: &gen_core::RenderPlan,
                _execution: Option<&gen_core::PreparedMemoryExecution>,
                _observer: Option<&mut dyn gen_core::PhaseObserver>,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<CompletedGeneration> {
                self.execute_pass(req, Some(plan), on_progress)
            }
        }

        let descriptor = gen_core::ModelDescriptor {
            id: "qwen_image_2_1",
            family: "qwen_image_2_1",
            backend: "test",
            modality: gen_core::Modality::Image,
            capabilities: gen_core::Capabilities {
                min_size: 256,
                max_size: 2048,
                conditioning: vec![
                    gen_core::ConditioningKind::Reference,
                    gen_core::ConditioningKind::MultiReference,
                ],
                ..Default::default()
            },
            denoiser_output_latent_space: Some(&gen_core::QWEN_IMAGE_2_1_Z64_LATENT_SPACE),
            control_kinds: None,
            encoder_contract: None,
            required_components: &[],
        };
        let probe = PlannedHiresProbe {
            descriptor: descriptor.clone(),
            seen_requests: std::sync::Mutex::new(Vec::new()),
            seen_plan_indices: std::sync::Mutex::new(Vec::new()),
        };

        let ref_a = gen_core::Image {
            width: 512,
            height: 512,
            pixels: vec![1; 512 * 512 * 3],
        };
        let ref_b = gen_core::Image {
            width: 512,
            height: 512,
            pixels: vec![2; 512 * 512 * 3],
        };
        let multi_refs = vec![ref_a, ref_b];
        let low_res_spec = gen_core::LowResStartSpec::new(2, Some(0.5));
        let enhance = PromptEnhance {
            enabled: true,
            temperature: Some(0.25),
            max_tokens: Some(96),
        };
        let hires = HiresRefinement {
            produced_reference: gen_core::ProducedReference {
                from_pass: 0,
                width: 1024,
                height: 1024,
                strength: Some(0.4),
            },
            steps: 6,
            guidance: Some(4.5),
            true_cfg: None,
        };
        let controls = super::super::lane_controls::LaneRequestControls {
            low_res_start: Some(low_res_spec),
            ..Default::default()
        };
        let cancel = CancelFlag::new();

        // Build the exact pass-0 and pass-1 requests to compile the MultiPassRenderPlan
        // (Case A: noise-start pass 0 with low_res_start active; Case B: multi-reference pass 0
        // replaced by single stretched pass-1 reference).
        let planned_pass0 = build_render_request(
            "a library in the clouds",
            512,
            512,
            77,
            4,
            Some(4.5),
            None,
            None,
            &[],
            None,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
            &PromptEnhance::default(),
            gen_core::PromptEnhancementSink::default(),
            gen_core::PreviewSink::default(),
            &LaneRgbaSurface {
                output_channels: gen_core::OutputChannels::Rgb,
                controls: controls.clone(),
                ..Default::default()
            },
            &cancel,
        )
        .expect("pass-0 planning request");
        let planned_pass1 = hires.refinement_request(
            &planned_pass0,
            gen_core::OutputChannels::Rgba,
            None,
            &enhance,
            gen_core::PromptEnhancementSink::default(),
            None,
        );

        let multi_plan = gen_core::MultiPassRenderPlan::compile(
            &[
                gen_core::PlannedPassRequest {
                    request: &planned_pass0,
                    produced_reference: None,
                },
                gen_core::PlannedPassRequest {
                    request: &planned_pass1,
                    produced_reference: Some(hires.produced_reference),
                },
            ],
            |req| {
                let steps = req.steps.unwrap_or(4) as usize;
                let sigmas: Vec<f32> = (0..=steps)
                    .map(|i| 1.0 - (i as f32 / (steps as f32)))
                    .collect();
                gen_core::RenderPlan::packed_image_trajectory(
                    &descriptor,
                    req,
                    gen_core::render::PackedImagePass {
                        pixel_stride: 16,
                        token_width: 64,
                        sampler: "euler",
                        guidance: req.guidance.unwrap_or(4.5),
                        sigmas,
                        executed_steps: steps,
                        capture_sigma: 0.0,
                    },
                )
                .map(Some)
            },
        )
        .expect("MultiPassRenderPlan compiles")
        .expect("two-pass plan present");

        let enhancement_reports = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured_reports = enhancement_reports.clone();
        let enhancement_sink = gen_core::PromptEnhancementSink::new(move |report| {
            captured_reports.lock().unwrap().push(report);
        });
        let low_res_sink = std::cell::RefCell::new(None);
        let exec_sink = std::cell::RefCell::new(None);
        let mut progress_events = Vec::new();

        let surface = LaneRgbaSurface {
            output_channels: gen_core::OutputChannels::Rgba,
            controls,
            execution_report: Some(&exec_sink),
            low_res_start_report: Some(&low_res_sink),
            ..Default::default()
        };
        let (out_w, out_h, out_pixels) = render_hires_multi_pass_on_surface(
            &probe,
            planned_pass0,
            &hires,
            Some(&multi_plan),
            None,
            None,
            None,
            &enhance,
            enhancement_sink,
            &surface,
            &mut |event| progress_events.push(event),
        )
        .expect("planned two-pass Hires.fix render succeeds");

        assert_eq!((out_w, out_h), (1024, 1024));
        assert!(out_pixels.iter().all(|&b| b == 22));
        assert_eq!(
            *probe.seen_plan_indices.lock().unwrap(),
            vec![Some(0), Some(1)],
            "both passes must execute through generate_planned_with_execution"
        );

        let requests = probe.seen_requests.lock().unwrap().clone();
        assert_eq!(requests.len(), 2);
        // Pass 0: base geometry, unenhanced prompt, RGB intermediate output, low_res_start active.
        assert_eq!((requests[0].width, requests[0].height), (512, 512));
        assert!(!requests[0].enhance_prompt);
        assert!(!requests[0].prompt_enhancement.is_active());
        assert_eq!(requests[0].output_channels, gen_core::OutputChannels::Rgb);
        assert_eq!(requests[0].features.low_res_start, Some(low_res_spec));

        // Pass 1: target geometry, final-pass prompt enhancement active, single stretched replacement reference, low_res_start = None.
        assert_eq!((requests[1].width, requests[1].height), (1024, 1024));
        assert!(requests[1].enhance_prompt);
        assert!(requests[1].prompt_enhancement.is_active());
        assert_eq!(requests[1].output_channels, gen_core::OutputChannels::Rgba);
        assert!(requests[1].features.low_res_start.is_none());
        assert!(requests[1].source_image.is_none());
        assert!(!requests[1].use_pid());
        match requests[1].conditioning.as_slice() {
            [Conditioning::Reference { image, strength }] => {
                assert_eq!((image.width, image.height), (1024, 1024));
                assert!(image.pixels.iter().all(|&b| b == 11));
                assert_eq!(*strength, Some(0.4));
            }
            other => panic!("expected single replacement reference on pass 1, got {other:?}"),
        }

        // Case B: multi-reference pass 0 (2 references) replaced by single stretched pass-1 reference.
        probe.seen_requests.lock().unwrap().clear();
        probe.seen_plan_indices.lock().unwrap().clear();
        let multi_ref_pass0 = build_render_request(
            "a library in the clouds",
            512,
            512,
            77,
            4,
            Some(4.5),
            None,
            None,
            &multi_refs,
            None,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
            &PromptEnhance::default(),
            gen_core::PromptEnhancementSink::default(),
            gen_core::PreviewSink::default(),
            &LaneRgbaSurface {
                output_channels: gen_core::OutputChannels::Rgb,
                ..Default::default()
            },
            &cancel,
        )
        .expect("multi-ref pass-0 planning request");
        let multi_ref_plan = gen_core::MultiPassRenderPlan::compile(
            &[
                gen_core::PlannedPassRequest {
                    request: &multi_ref_pass0,
                    produced_reference: None,
                },
                gen_core::PlannedPassRequest {
                    request: &planned_pass1,
                    produced_reference: Some(hires.produced_reference),
                },
            ],
            |req| {
                let steps = req.steps.unwrap_or(4) as usize;
                let sigmas: Vec<f32> = (0..=steps)
                    .map(|i| 1.0 - (i as f32 / (steps as f32)))
                    .collect();
                gen_core::RenderPlan::packed_image_trajectory(
                    &descriptor,
                    req,
                    gen_core::render::PackedImagePass {
                        pixel_stride: 16,
                        token_width: 64,
                        sampler: "euler",
                        guidance: req.guidance.unwrap_or(4.5),
                        sigmas,
                        executed_steps: steps,
                        capture_sigma: 0.0,
                    },
                )
                .map(Some)
            },
        )
        .expect("multi-ref MultiPassRenderPlan compiles")
        .expect("two-pass plan present");
        let multi_exec_sink = std::cell::RefCell::new(None);
        let multi_surface = LaneRgbaSurface {
            output_channels: gen_core::OutputChannels::Rgba,
            execution_report: Some(&multi_exec_sink),
            ..Default::default()
        };
        render_hires_multi_pass_on_surface(
            &probe,
            multi_ref_pass0,
            &hires,
            Some(&multi_ref_plan),
            None,
            None,
            None,
            &enhance,
            gen_core::PromptEnhancementSink::default(),
            &multi_surface,
            &mut |_| {},
        )
        .expect("multi-ref planned two-pass Hires.fix render succeeds");
        let multi_seen = probe.seen_requests.lock().unwrap();
        assert_eq!(multi_seen[0].image_reference_count(), 2);
        assert_eq!(multi_seen[1].image_reference_count(), 1);

        // Only 1 prompt enhancement report published (final pass only).
        let reports = enhancement_reports.lock().unwrap();
        assert_eq!(reports.len(), 1);
        assert_eq!(
            reports[0].effective_prompt,
            "a library in the clouds [enhanced on pass 1]"
        );

        // Outer step progress is continuous 1..=(4 + 6 = 10) and intermediate Decoding is hidden.
        let step_events: Vec<(u32, u32)> = progress_events
            .iter()
            .filter_map(|e| match e {
                Progress::Step { current, total } => Some((*current, *total)),
                _ => None,
            })
            .collect();
        assert_eq!(
            step_events,
            (1..=10).map(|step| (step, 10)).collect::<Vec<_>>()
        );
        assert_eq!(
            progress_events
                .iter()
                .filter(|e| matches!(e, Progress::Decoding))
                .count(),
            1,
            "intermediate pass-0 Progress::Decoding must be hidden"
        );

        // Pass 0's low_res_start execution report is preserved on the surface sink.
        let low_res_receipt = low_res_sink
            .take()
            .expect("pass-0 low_res_start receipt preserved");
        assert_eq!(low_res_receipt.k, 2);
        assert_eq!(
            (low_res_receipt.low_width, low_res_receipt.low_height),
            (256, 256)
        );
        assert_eq!(
            (low_res_receipt.full_width, low_res_receipt.full_height),
            (512, 512)
        );
    }

    #[test]
    fn b5_all_hires_lanes_use_the_shared_planned_multipass_driver() {
        assert_eq!(HiresRefinement::REFERENCE_COUNT, 1);
        let payload = serde_json::json!({
            "projectId": "p",
            "model": "krea_2_raw",
            "prompt": "a cathedral",
            "width": 512,
            "height": 512,
            "hiresFix": {
                "enabled": true,
                "upscaleBy": 2.0,
                "steps": 6,
                "denoisingStrength": 0.35
            }
        });
        let obj = payload.as_object().unwrap();
        let req = ImageRequest::from_resolved(obj, obj).unwrap();
        let refinement = HiresRefinement::from_request(&req, 12, Some(3.5), None)
            .expect("HiresRefinement::from_request must translate HiresFixRequest");
        assert_eq!((refinement.width(), refinement.height()), (1024, 1024));
        assert_eq!(refinement.steps, 6);
        assert!((refinement.strength().unwrap() - 0.65).abs() < 1e-6);

        let mlx_src = include_str!("mlx.rs");
        let candle_src = include_str!("candle.rs");
        let krea_imported = include_str!("krea_imported.rs");
        let sdxl_imported = include_str!("sdxl_imported.rs");
        let memory_src = include_str!("memory.rs");

        // All 6 B5 baseline files execute Hires.fix through the shared engine MultiPassRenderPlan
        // contract (`HiresRefinement`, `compile_hires_multi_pass_plan`, `drive_hires_passes`,
        // `render_hires_multi_pass_on_surface`).
        assert!(mlx_src.contains("HiresRefinement::from_request("));
        assert!(mlx_src.contains("render_hires_multi_pass_on_surface("));
        assert!(candle_src.contains("HiresRefinement::from_request("));
        assert!(candle_src.contains("render_hires_multi_pass_on_surface("));
        assert!(krea_imported.contains("HiresRefinement::from_request("));
        assert!(krea_imported.contains("compile_hires_multi_pass_plan("));
        assert!(krea_imported.contains("drive_hires_passes("));
        assert!(krea_imported.contains("generate_with_scope_report_planned("));
        assert!(sdxl_imported.contains("HiresRefinement::from_request("));
        assert!(sdxl_imported.contains("compile_hires_multi_pass_plan("));
        assert!(sdxl_imported.contains("drive_hires_passes("));
        assert!(sdxl_imported.contains("generate_with_scope_execution_report_planned("));
        assert!(memory_src.contains("HiresRefinement::REFERENCE_COUNT"));
    }
}

#[cfg(all(test, native_lane))]
mod execute_single_image_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn single_rgb_output_validates_cardinality_and_type() {
        let image = || Image {
            width: 1,
            height: 1,
            pixels: vec![7, 8, 9],
        };
        let output = single_rgb_image(Some(GenerationOutput::Images(vec![image()])), "probe")
            .expect("single RGB image");
        assert_eq!(output.pixels, vec![7, 8, 9]);
        for (output, expected) in [
            (Some(GenerationOutput::Images(vec![])), "returned 0"),
            (
                Some(GenerationOutput::Images(vec![image(), image()])),
                "returned 2",
            ),
            (Some(GenerationOutput::ImagesRgba(vec![])), "non-RGB"),
            (None, "missing output"),
        ] {
            let error = single_rgb_image(output, "probe").unwrap_err().to_string();
            assert!(
                error.contains("probe") && error.contains(expected),
                "{error}"
            );
        }
    }

    struct ContractlessGenerator {
        descriptor: gen_core::ModelDescriptor,
        generate_calls: AtomicUsize,
    }

    impl Generator for ContractlessGenerator {
        fn descriptor(&self) -> &gen_core::ModelDescriptor {
            &self.descriptor
        }

        fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _req: &GenerationRequest,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<GenerationOutput> {
            self.generate_calls.fetch_add(1, Ordering::SeqCst);
            Ok(GenerationOutput::Images(vec![Image {
                width: 64,
                height: 64,
                pixels: vec![0; 64 * 64 * 3],
            }]))
        }
    }

    fn admitted_context() -> gen_core::MemoryRunContext {
        gen_core::MemoryRunContext {
            selection: gen_core::MemorySelection {
                strategy: gen_core::MemoryStrategy::StagedResidency,
                parameters: Default::default(),
                tier: gen_core::MemoryNumericTier {
                    precision: gen_core::Precision::Bf16,
                    quant: None,
                    component_precision_floors: &[],
                },
            },
            optimization_authority: gen_core::MemoryOptimizationAuthority::Calibrated,
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
            calibration_fingerprint: "test-fingerprint".into(),
            load_shape: gen_core::LoadShape::DeferredMaterialization,
            mode: gen_core::MemoryMode::Edit,
            has_reference: true,
            use_pid: false,
            has_phases: false,
            geometry: gen_core::MemoryGeometry {
                width: 512,
                height: 512,
                batch: 1,
                frames: 1,
                reference_count: 1,
            },
            reference_resources: None,
            overlay: None,
            budget: gen_core::MemoryBudget {
                total_bytes: 16 * 1024 * 1024 * 1024,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 8 * 1024 * 1024 * 1024,
            cache_state: gen_core::MemoryCacheState::Cold,
            evidence_revision: "test-rev".into(),
            low_res_start: None,
        }
    }

    #[test]
    fn execute_planned_or_direct_single_image_fails_closed_without_memory_contract() {
        let generator = ContractlessGenerator {
            descriptor: gen_core::ModelDescriptor {
                id: "sdxl_edit",
                family: "sdxl",
                backend: "candle",
                modality: gen_core::Modality::Image,
                capabilities: gen_core::Capabilities::default(),
                denoiser_output_latent_space: None,
                control_kinds: None,
                encoder_contract: None,
                required_components: &[],
            },
            generate_calls: AtomicUsize::new(0),
        };
        let mut request = GenerationRequest {
            prompt: "a lighthouse".into(),
            width: 512,
            height: 512,
            count: 1,
            ..Default::default()
        };
        let context = admitted_context();
        let mut noop = |_progress: Progress| {};

        // With an admitted MemoryRunContext, a generator lacking `memory_strategy_contract()`
        // MUST fail closed before running any generation rather than silently dropping the context.
        let err = execute_planned_or_direct_single_image(
            &generator,
            &mut request,
            None,
            Some(&context),
            "SDXL edit",
            &mut noop,
        )
        .expect_err("admitted context must fail closed on contractless generator");
        match err {
            WorkerError::Engine(message) => {
                assert!(
                    message.contains("memory_strategy_contract()"),
                    "unexpected error message: {message}"
                );
                assert!(
                    message.contains("sdxl_edit"),
                    "error should identify generator id: {message}"
                );
            }
            other => panic!("expected WorkerError::Engine, got {other:?}"),
        }
        assert_eq!(
            generator.generate_calls.load(Ordering::SeqCst),
            0,
            "fail-closed check must reject before invoking generate()"
        );

        // Without an admitted context (`None`), direct execution still succeeds.
        let (image, _exec, _pag) = execute_planned_or_direct_single_image(
            &generator,
            &mut request,
            None,
            None,
            "SDXL edit",
            &mut noop,
        )
        .expect("unscoped execution without MemoryRunContext should succeed");
        assert_eq!((image.width, image.height), (64, 64));
        assert_eq!(generator.generate_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn sw_7444_image_render_forwards_step_cache_only_on_opt_in_and_surfaces_report() {
        use std::sync::Mutex;

        struct StepCacheProbeGenerator {
            seen: Mutex<Vec<Option<gen_core::StepCacheConfig>>>,
            reply: Option<gen_core::StepCacheTelemetry>,
        }

        impl Generator for StepCacheProbeGenerator {
            fn descriptor(&self) -> &gen_core::ModelDescriptor {
                static DESC: std::sync::OnceLock<gen_core::ModelDescriptor> =
                    std::sync::OnceLock::new();
                DESC.get_or_init(|| gen_core::ModelDescriptor {
                    id: "flux2_dev",
                    family: "flux2",
                    backend: "mlx",
                    modality: gen_core::Modality::Image,
                    capabilities: gen_core::Capabilities {
                        min_size: 256,
                        max_size: 2048,
                        max_count: 1,
                        supports_guidance: true,
                        ..Default::default()
                    },
                    encoder_contract: None,
                    denoiser_output_latent_space: None,
                    required_components: &[],
                    control_kinds: None,
                })
            }

            fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
                Ok(())
            }

            fn generate(
                &self,
                req: &GenerationRequest,
                _on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<GenerationOutput> {
                self.seen.lock().unwrap().push(req.step_cache);
                Ok(GenerationOutput::Images(vec![Image {
                    width: req.width,
                    height: req.height,
                    pixels: vec![0u8; (req.width * req.height * 3) as usize],
                }]))
            }

            fn generate_with_report(
                &self,
                req: &GenerationRequest,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<gen_core::GenerationReport> {
                let output = self.generate(req, on_progress)?;
                let mut report = gen_core::GenerationReport::from_output(output);
                report.step_cache = self.reply;
                Ok(report)
            }
        }

        let cancel = CancelFlag::new();
        let mut noop = |_p: Progress| {};

        // 1. Default request + full optimized memory composition MUST leave step_cache == None.
        let optimized_memory = gen_core::GenerationMemory {
            stage_residency: true,
            tile_vae_decode: true,
            chunk_attention: true,
            stream_transformer_blocks: true,
            ..Default::default()
        };
        let default_req = build_render_request(
            "a mountain cabin",
            512,
            512,
            42,
            28,
            Some(4.0),
            None,
            None,
            &[],
            None,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            Some(optimized_memory),
            &PromptEnhance::default(),
            gen_core::PromptEnhancementSink::default(),
            gen_core::PreviewSink::default(),
            &LaneRgbaSurface::default(),
            &cancel,
        )
        .unwrap();
        assert_eq!(
            default_req.step_cache, None,
            "optimized memory composition must never auto-enable step_cache"
        );

        // 2. Explicit opt-in forwards Some(StepCacheConfig) and collects GenerationReport::step_cache.
        let cfg = gen_core::StepCacheConfig::tea_cache(0.15);
        let expected_telemetry = gen_core::StepCacheTelemetry {
            strategy: gen_core::StepCacheStrategy::TeaCache,
            threshold: 0.15,
            skipped_steps: 9,
            evaluated_steps: 19,
        };
        let probe = StepCacheProbeGenerator {
            seen: Mutex::new(Vec::new()),
            reply: Some(expected_telemetry),
        };
        let sink = std::cell::RefCell::new(None);
        let controls = lane_controls::LaneRequestControls {
            step_cache: Some(cfg),
            ..Default::default()
        };
        let surface = LaneRgbaSurface {
            controls,
            step_cache_report: Some(&sink),
            ..Default::default()
        };
        let images = render_on_surface(
            &probe,
            "a mountain cabin",
            512,
            512,
            42,
            28,
            Some(4.0),
            None,
            None,
            &[],
            None,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            Some(optimized_memory),
            None,
            &PromptEnhance::default(),
            gen_core::PromptEnhancementSink::default(),
            gen_core::PreviewSink::default(),
            &surface,
            &cancel,
            &mut noop,
        )
        .unwrap();
        assert_eq!(images.len(), 1);
        assert_eq!(*probe.seen.lock().unwrap(), vec![Some(cfg)]);
        assert_eq!(sink.take(), Some(expected_telemetry));
    }
}
