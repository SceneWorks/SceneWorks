#[cfg(not(target_os = "macos"))]
use super::adapters::resolve_adapters;
#[cfg(not(target_os = "macos"))]
use super::admit_candle_base;
use super::artifact_resolution::model_repo;
use super::artifact_resolution::resolve_weights_dir;
use super::conditioning::model_supports_img2img;
use super::conditioning::non_empty;
use super::conditioning::pose_entries;
use super::conditioning::resolve_text_style_gain;
use super::events::consume_gen_events;
#[cfg(not(target_os = "macos"))]
use super::load_spec::attach_manifest_text_encoder;
#[cfg(not(target_os = "macos"))]
use super::load_spec::attach_selected_decoder;
use super::load_spec::load_spec;
use super::mlx_model;
use super::quantization::resolve_quant;
use super::resolve_seed;
use super::sampling::resolve_authored_steps;
use super::stream::drive_gen_items;
use super::stream::start_cached_gen_stream_with_request_state;
use super::CancelFlag;
#[cfg(not(target_os = "macos"))]
use super::CandleBaseEvidence;
use super::GenerationOutput;
use super::GenerationRequest;
use super::Generator;
use super::ImagePlan;
use super::ImageRequest;
use super::Progress;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Path;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
use serde_json::json;
// ---------------------------------------------------------------------------
// Krea 2 single-phase "turbo-on-Raw" (epic 13879 S3, sc-13883): the Raw base
// DiT run through the DISTILLED TURBO SAMPLING REGIME when the accelerator-role turbo
// LoRA (sc-13882 `krea2_turbo_accel`) is selected on a `krea_2_raw` t2i job. Routed here
// from `ImageRoute::KreaTurboOnRaw` (MLX / macOS) or `CandleImageRoute::KreaTurboOnRaw`
// (candle / Windows-Linux CUDA, sc-13887).
//
// The Krea engine keys its sampling regime on the DESCRIPTOR id, not per-generation params:
// the Raw generator (`krea_2_raw`) always runs the resolution-DYNAMIC-mu, 52-step, true-CFG
// `base_schedule`, while the Turbo generator (`krea_2_turbo`) always runs the FIXED mu 1.15,
// 8-step, CFG-free `turbo_schedule` (single conditional forward — no negative branch). Both
// share one loader/pipeline (`load_variant`) and load their weights straight off the
// `LoadSpec`, so the descriptor id and the weights are independent. This lane exploits that:
// it resolves the RAW weights + tier (the job's model IS `krea_2_raw`), applies the accelerator
// LoRA (plus any user Raw-trained LoRA) ADDITIVELY, but hands the whole spec to the `krea_2_turbo`
// ENGINE so the sampler runs the turbo regime. Net effect = "Raw base + LoRA additive, sampled
// as Turbo" — exactly the community `raw+lora` recipe (fixed mu 1.15 / ~8 steps / CFG off).
//
// This is the t2i sibling of `krea_edit.rs::krea_edit_engine_id`, which likewise picks the
// engine id (`krea_2_turbo_edit` vs `krea_2_edit`) by job shape. No inference-monorepo change
// is required — the fixed-mu / CFG-off behavior is entirely the existing `krea_2_turbo`
// generator's, reached by routing rather than by a new per-generation flag; the candle
// `candle-gen-krea` generator keys the turbo regime on the same descriptor id (inference PR #204).
//
// The whole file is backend-neutral and `include!`d on BOTH the macOS (MLX) build AND the candle
// build (sc-13887): every helper it uses — `mlx_model` (the shared registry join), `resolve_*`,
// `load_spec`, `start_cached_gen_stream`, `consume_gen_events` — resolves against whichever backend
// is compiled, so there is no MLX-specific engine call to gate. The `include!` in `image_jobs.rs`
// carries the `any(macos, all(not-macos, backend-candle))` cfg; the "neither" build pulls in nothing.
// Nothing here needs a per-item cfg.
// ---------------------------------------------------------------------------

/// The SceneWorks model id whose LoRA-training/Raw base this accelerator lane runs on. The
/// accelerator LoRA is family `krea_2`, surfaced under Raw (`krea_2_raw.loraCompatibility.types`
/// gained `"acceleration"`, sc-13882).
pub(super) const KREA_RAW_MODEL_ID: &str = "krea_2_raw";

/// The registered engine id supplying the TURBO sampling regime (fixed mu 1.15 / 8 steps /
/// CFG-free). Routing a Raw job to this engine is what selects `render_turbo` over `render_base`
/// in the pinned Krea engine — the whole mechanism this lane relies on.
pub(super) const KREA_TURBO_ENGINE_ID: &str = "krea_2_turbo";

/// True when a selected LoRA declares the ACCELERATOR sampling-regime role (`role: accelerator`,
/// e.g. the builtin `krea2_turbo_accel`, sc-13882). The sampling-regime sibling of
/// [`lora_declares_image_edit_role`] (`conditioningRole: image_edit`): where that marks a LoRA
/// that changes how a job is CONDITIONED, this marks one that changes how the sampler RUNS (fewer
/// steps, CFG off). Selecting it auto-switches a Raw job to the turbo regime (this lane). Reads the
/// marker straight off the payload `loras` entry — it must round-trip via `serializeLora`
/// (web) / `serialize_job_lora` (rust-api), which forward `role` exactly like `conditioningRole`.
pub(super) fn lora_declares_accelerator_role(lora: &Value) -> bool {
    sceneworks_core::options::nag::lora_declares_accelerator_role(lora)
}

/// Whether the job carries an accelerator LoRA (any selected LoRA with `role: accelerator`).
fn request_has_accelerator_lora(request: &ImageRequest) -> bool {
    request.loras.iter().any(lora_declares_accelerator_role)
}

/// True when this Raw job carries an img2img reference — a `ui.img2img` model (`krea_2_raw` ships
/// `ui.img2img: true`) plus a non-empty `referenceAssetId`. This is exactly the shape the generic Mlx
/// img2img arm (`resolve_generic_lane_conditioning`, base.rs) claims: `model_supports_img2img(request)
/// && has_reference` (the turbo gate already excludes `edit_image`, so that clause of the generic arm is
/// implied here). A reference-bearing Raw job MUST fall through to that arm — which VAE-encodes the
/// reference into the Raw denoise AND still applies the accelerator LoRA additively — rather than be
/// hijacked by this turbo-t2i lane, which resolves no reference/conditioning and would silently drop it.
/// Turbo-on-Raw img2img is out of scope for this t2i story (sc-13883): the correct S3 behavior is for
/// img2img reference jobs to keep running normally (Raw regime, LoRA additive), only plain t2i +
/// accelerator taking the turbo regime.
pub(super) fn request_carries_img2img_reference(request: &ImageRequest) -> bool {
    model_supports_img2img(request) && non_empty(&request.reference_asset_id)
}

/// True when this is a plain Krea 2 **Raw** t2i job carrying the accelerator (turbo) LoRA — the
/// single-phase turbo-on-Raw lane (S3). Keyed on model `krea_2_raw`, a plain t2i shape (NOT
/// `edit_image`, no strict poses, and NO img2img reference — those divert to the Krea edit / reject /
/// generic img2img lanes: `edit_image` + strict poses to the arms ABOVE this one, an img2img reference
/// FALLS THROUGH to the generic `mlx_available` img2img arm BELOW), a selected accelerator-role LoRA,
/// and resolvable Raw weights. Excluding the img2img reference here (sc-13883 review fix) keeps a
/// `krea_2_raw` + reference + accelerator job on the generic img2img path (reference honored, LoRA
/// additive) instead of hijacking it into a plain turbo-t2i render that drops the reference. Mirrors
/// [`krea_edit_available`]'s job-shape gate; placed AFTER the edit/control lanes and BEFORE the generic
/// `mlx_available` arm so it wins over plain Raw t2i (which would run the 52-step true-CFG regime and
/// never accelerate).
pub(super) fn krea_turbo_on_raw_available(request: &ImageRequest, settings: &Settings) -> bool {
    krea_turbo_on_raw_available_with_pose_count(request, pose_entries(request).len(), || {
        matches!(resolve_weights_dir(request, settings), Ok(Some(_)))
    })
}

pub(super) fn krea_turbo_on_raw_available_resolved(
    execution: &super::conditioning::ResolvedImageExecution,
    settings: &Settings,
) -> bool {
    krea_turbo_on_raw_available_with_pose_count(execution, execution.pose_source_count(), || {
        execution.base_weights_available(settings)
    })
}

fn krea_turbo_on_raw_available_with_pose_count(
    request: &ImageRequest,
    pose_count: usize,
    weights_available: impl FnOnce() -> bool,
) -> bool {
    request.model == KREA_RAW_MODEL_ID
        && request.mode != "edit_image"
        && pose_count == 0
        && !request_carries_img2img_reference(request)
        && request_has_accelerator_lora(request)
        && weights_available()
}

/// Flat telemetry for a turbo-on-Raw generation (parity with [`mlx_raw_settings`] /
/// [`krea_edit_raw_settings`]). Records the Raw repo/tier that actually loaded, the turbo step count,
/// the applied guidance (null when CFG is off), and a `samplingRegime` marker naming the engine.
pub(super) fn krea_turbo_on_raw_raw_settings(
    request: &ImageRequest,
    repo: &str,
    steps: u32,
    guidance: Option<f32>,
    quant_bits: Option<i64>,
) -> JsonObject {
    let mut raw = request.effective_advanced_wire();
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("repo".to_owned(), Value::String(repo.to_owned()));
    raw.insert("steps".to_owned(), json!(steps));
    raw.insert("numInferenceSteps".to_owned(), json!(steps));
    raw.insert("guidanceScale".to_owned(), json!(guidance));
    raw.insert(
        "mlxQuantize".to_owned(),
        quant_bits.map(|bits| json!(bits)).unwrap_or(Value::Null),
    );
    // Name the sampler regime that ran (the Raw DiT sampled as Turbo) so the recipe/telemetry is
    // unambiguous about the accelerated path — distinct from a plain `krea_2_raw` render.
    raw.insert(
        "samplingRegime".to_owned(),
        Value::String(KREA_TURBO_ENGINE_ID.to_owned()),
    );
    raw
}

pub(super) fn krea_turbo_on_raw_guidance(request: &ImageRequest) -> Option<f32> {
    request
        .authored_advanced_f64("guidanceScale")
        .map(|value| value as f32)
}

/// Use the installed Raw artifact's tier for the receipt and admission. Krea loads its
/// packed weights directly, so this tier does not request a load-time quantization.
#[cfg(target_os = "macos")]
pub(super) fn mlx_turbo_on_raw_quant(
    request: &ImageRequest,
    weights_dir: &Path,
    job_id: &str,
    backend: &str,
) -> (Option<gen_core::Quant>, Option<i64>) {
    use super::quantization::{
        mlx_load_quant_for_resolved_artifact, reconcile_resolved_tier_quant,
    };

    let (quant, bits) = reconcile_resolved_tier_quant(
        resolve_quant(request, Some(weights_dir)),
        weights_dir,
        &request.model_manifest_entry,
        true,
        &request.model,
        job_id,
        backend,
    );
    (
        mlx_load_quant_for_resolved_artifact(KREA_TURBO_ENGINE_ID, quant),
        bits,
    )
}

/// Prepare the same confined accelerator and optional decoder/encoder sources for MLX
/// accounting and cache identity, independently of the per-generation guidance settings.
#[cfg(any(target_os = "macos", test))]
pub(super) fn prepare_mlx_turbo_on_raw_spec(
    weights_dir: std::path::PathBuf,
    quant: Option<gen_core::Quant>,
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<gen_core::LoadSpec> {
    use super::load_spec::{
        attach_selected_decoder_unprepared, prepare_manifest_text_encoder_with_file_pins,
        selected_decoder_component_pin,
    };

    let engine = KREA_TURBO_ENGINE_ID;
    let adapters = super::adapters::resolve_prepared_adapters(request, settings)?;
    let spec = load_spec(weights_dir, quant, adapters.specs, None);
    let spec = attach_selected_decoder_unprepared(spec, engine, request, settings)?;
    let decoder_pin = selected_decoder_component_pin(&spec, engine, request, settings)?;
    prepare_manifest_text_encoder_with_file_pins(
        spec,
        engine,
        request,
        settings,
        adapters.pins.into_iter().chain(decoder_pin),
        "Krea turbo-on-Raw source preparation failed",
    )
}

type BespokeGeneratedOne = (
    u32,
    u32,
    Vec<u8>,
    gen_core::generator::ExecutionIdentity,
    super::render::GuidanceReports,
);

/// Generate one turbo-on-Raw image (plain t2i, no reference/edit conditioning). By default
/// the Turbo generator runs a single conditional forward per step on the fixed-mu schedule;
/// authored guidance can request the existing experimental CFG path.
#[allow(clippy::too_many_arguments)]
fn krea_turbo_on_raw_generate_one(
    generator: &dyn Generator,
    prompt: &str,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    text_style_gain: Option<f32>,
    sampling: &GenerationRequest,
    memory: Option<gen_core::GenerationMemory>,
    context: Option<&gen_core::MemoryRunContext>,
    preview: gen_core::PreviewSink,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<BespokeGeneratedOne> {
    let mut request = GenerationRequest {
        prompt: prompt.to_owned(),
        // CFG off — no negative branch (the distilled regime baked guidance into the weights).
        negative_prompt: sampling.negative_prompt.clone(),
        width,
        height,
        count: 1,
        seed: Some(seed as u64),
        steps: Some(steps),
        // CFG off — the turbo generator is single-forward; a guidance scale would be rejected.
        guidance: sampling.guidance,
        sampler: sampling.sampler.clone(),
        scheduler: sampling.scheduler.clone(),
        scheduler_shift: sampling.scheduler_shift,
        memory,
        preview,
        cancel: cancel.clone(),
        ..Default::default()
    };
    request.features.pag = sampling.features.pag.clone();
    request.features.nag = sampling.features.nag.clone();
    if let Some(gain) = text_style_gain {
        request.extensions.krea_mut().text_style_gain = Some(gain);
    }
    let completed = crate::memory_strategy::generate_with_scope_execution_report(
        generator,
        &mut request,
        context,
        on_progress,
    )
    .map_err(|error| crate::generation_error("Krea turbo-on-Raw generation failed", error))?;
    let reports = super::render::GuidanceReports {
        pag: completed.generation.pag,
        nag: completed.generation.nag,
        low_res_start: completed.generation.low_res_start,
    };
    match completed.generation.output {
        Some(GenerationOutput::Images(mut images)) => {
            let image = images.pop().ok_or_else(|| {
                WorkerError::Engine("Krea turbo-on-Raw generator produced no image".to_owned())
            })?;
            Ok((
                image.width,
                image.height,
                image.pixels,
                completed.execution,
                reports,
            ))
        }
        _ => Err(WorkerError::Engine(
            "Krea turbo-on-Raw generator returned non-image output".to_owned(),
        )),
    }
}

/// Real single-phase turbo-on-Raw generation (epic 13879 S3, sc-13883): load the RAW weights + the
/// accelerator LoRA (additive) into the `krea_2_turbo` ENGINE so the sampler runs the distilled regime
/// (fixed mu 1.15 / ~8 steps / CFG-free), then one output per requested count. Mirrors
/// [`generate_krea_edit_stream`]'s blocking-thread + streamed-events shape and reuses
/// [`consume_gen_events`]; differs in the plain t2i shape (no source references) and the engine-id
/// swap that selects the turbo sampling regime while keeping the Raw base weights.
pub(super) async fn generate_krea_turbo_on_raw_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    backend: &str,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let request = &plan.request;
    request
        .reject_low_res_start("Krea Turbo-on-Raw")
        .map_err(WorkerError::InvalidPayload)?;
    let pag = super::sampling::resolve_bespoke_pag(request)?;
    // The job's model is `krea_2_raw`: resolve the RAW weights + tier + repo. The accelerator LoRA
    // stacks ADDITIVELY on this frozen Raw DiT (the core reads rank off the tensor shapes at load,
    // sc-13882), so the fidelity base is unchanged — only the sampler regime differs.
    let raw_model = mlx_model(&request.model)
        .ok_or_else(|| WorkerError::InvalidPayload("not an MLX-backed model".to_owned()))?;
    let weights_dir = plan
        .base_weights_dir(request, settings)?
        .ok_or_else(|| WorkerError::InvalidPayload("Krea 2 Raw weights not found".to_owned()))?;

    // The `krea_2_turbo` engine supplies the sampling REGIME. Same architecture / snapshot layout as
    // Raw, so it loads the Raw weights + adapters unchanged; its stored descriptor id is what makes
    // the pinned engine run `render_turbo` (fixed mu 1.15, 8-step, single conditional forward) instead
    // of `render_base` (dynamic-mu, 52-step, true CFG). Resolving the regime knobs against this Turbo
    // descriptor yields the Turbo defaults only when the caller omitted those controls. An
    // explicit step or guidance override still wins; Raw manifest defaults cannot cross regimes.
    let turbo = mlx_model(KREA_TURBO_ENGINE_ID).ok_or_else(|| {
        WorkerError::InvalidPayload("Krea 2 Turbo engine is not registered".to_owned())
    })?;
    let engine_id = turbo.engine_id();

    #[cfg(target_os = "macos")]
    let (quant, quant_bits) = mlx_turbo_on_raw_quant(request, &weights_dir, &job.id, backend);
    #[cfg(not(target_os = "macos"))]
    let (quant, quant_bits) = resolve_quant(request, Some(&weights_dir));
    let steps = resolve_authored_steps(request, &turbo);
    let guidance = krea_turbo_on_raw_guidance(request);
    let nag = request
        .resolved_nag_with_capability(turbo.descriptor.capabilities.nag.as_ref(), guidance)
        .map_err(WorkerError::InvalidPayload)?;
    #[cfg(not(target_os = "macos"))]
    let adapters = resolve_adapters(request, settings)?;
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let adapter_resident_bytes = adapters
        .iter()
        .fold(0_u64, |total, adapter| {
            total.saturating_add(gen_core::safetensors_path_bytes(&adapter.path))
        })
        .saturating_add(crate::execution_planner::pag_workspace_bytes(
            request.width,
            request.height,
            1,
            steps,
            turbo.descriptor.capabilities.pag.as_ref(),
            pag.as_ref(),
        ))
        .saturating_add(crate::execution_planner::request_nag_workspace_bytes(
            request,
            request.width,
            request.height,
            1,
        ));
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let (offload_policy, base_warning) = admit_candle_base(
        request,
        settings,
        &weights_dir,
        "Krea turbo-on-Raw",
        CandleBaseEvidence::Catalog,
        adapter_resident_bytes,
        crate::mlx_fit_gate::engine_supports_sequential(engine_id),
    )
    .await?;
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    if let Some(warning) = base_warning {
        crate::progress::report_memory_warning(api, settings, &job.id, &warning).await;
    }
    let repo = model_repo(request, &raw_model);
    // Raw and Turbo share the `mlx_krea` adapter label, so telemetry names the family either way.
    let adapter_label = raw_model.adapter_label();
    // Krea "text style" tap-reweight gain (sc-11878) — self-gates on `ui.textStyleGain`; a no-op at the
    // default. Forwarded for parity with the plain Krea t2i path (the Turbo generator honors it).
    let text_style_gain = resolve_text_style_gain(request);

    // Plain per-image work: `request.count` renders, each its own seed + the base prompt.
    let work: Vec<(i64, String)> = (0..request.count as usize)
        .map(|index| (resolve_seed(request, index), request.prompt.clone()))
        .collect();
    let total = work.len();
    let raw_settings = krea_turbo_on_raw_raw_settings(request, &repo, steps, guidance, quant_bits);

    let (width, height) = (request.width, request.height);
    #[cfg(target_os = "macos")]
    let resolved_tier =
        super::artifact_resolution::resolved_mlx_artifact_tier(&weights_dir, quant_bits);
    #[cfg(target_os = "macos")]
    let spec = prepare_mlx_turbo_on_raw_spec(weights_dir, quant, request, settings)?;
    #[cfg(not(target_os = "macos"))]
    let spec = {
        let unattached_spec = attach_selected_decoder(
            load_spec(weights_dir, quant, adapters, None),
            engine_id,
            request,
            settings,
        )?;
        let attached_spec =
            attach_manifest_text_encoder(unattached_spec, engine_id, request, settings)?;
        attached_spec
            .into_load_spec()
            .with_offload_policy(offload_policy)
    };
    let adapter_count = spec.adapters.len();

    let (sampler, scheduler, scheduler_shift) =
        super::sampling::read_resolved_image_sampling_knobs(request);
    let mut sampling = GenerationRequest {
        sampler: sampler.map(Into::into),
        scheduler: scheduler.map(Into::into),
        scheduler_shift,
        guidance,
        negative_prompt: (guidance.unwrap_or(0.0) != 0.0
            && !request.negative_prompt.trim().is_empty())
        .then(|| request.negative_prompt.clone()),
        ..Default::default()
    };
    sampling.features.pag = pag;
    sampling.features.nag = nag;
    #[cfg(target_os = "macos")]
    let guided_memory = if sampling.features.nag.is_some() {
        let plan = crate::mlx_fit_gate::MlxRequestPlan::try_for_spec_and_manifest(
            engine_id,
            &request.model,
            &spec,
            Some(&request.model_manifest_entry),
            None,
        )?
        .with_resolved_artifact_tier(resolved_tier)?;
        let mut inputs =
            super::checkpoint_plan::checkpoint_plan_memory_inputs(request, engine_id, &spec);
        inputs.overlay = (adapter_count > 0).then(|| format!("adapters:{adapter_count}"));
        Some((plan, inputs))
    } else {
        None
    };
    #[cfg(target_os = "macos")]
    let exact_replay_pin = request.exact_replay_memory_pin();
    #[cfg(target_os = "macos")]
    let overlay_bytes =
        crate::admission::image::request_overlay_bytes_for_minimum(&request.loras, Some(&spec));
    #[cfg(target_os = "macos")]
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        "mlx",
        resolved_tier.unwrap_or("bf16"),
        width,
        height,
        request.execution_batch(),
        0,
        overlay_bytes,
        &request.mode,
        exact_replay_pin.is_some(),
    );
    #[cfg(target_os = "macos")]
    let run_warning_runtime = tokio::runtime::Handle::current();
    #[cfg(target_os = "macos")]
    let run_warning_api = api.clone();
    #[cfg(target_os = "macos")]
    let run_warning_settings = settings.clone();
    #[cfg(target_os = "macos")]
    let run_warning_job_id = job.id.clone();
    #[cfg(target_os = "macos")]
    let request_load =
        crate::generator_cache::GeneratorRequestLoad::from(spec).with_minimum(cell_minimum.clone());
    #[cfg(not(target_os = "macos"))]
    let request_load = crate::generator_cache::GeneratorRequestLoad::from(spec);
    let (cancel, rx, blocking) = start_cached_gen_stream_with_request_state(
        job.id.clone(),
        engine_id,
        adapter_count,
        request_load,
        format!("{engine_id} load failed"),
        move |generator,
              cache_state,
              loaded_policy,
              warm_policy,
              external_committed_bytes,
              tx,
              cancel| {
            #[cfg(target_os = "macos")]
            let (mut cache_state, mut warm_policy) = (
                cache_state,
                crate::execution_planner::WarmPolicyOnce::new(warm_policy),
            );
            #[cfg(not(target_os = "macos"))]
            {
                let _ = (loaded_policy, cache_state, external_committed_bytes);
                warm_policy.decline(
                    crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory,
                );
            }
            drive_gen_items(
                tx.clone(),
                work,
                move |index, (seed, prompt), preview, on_progress| {
                    if cancel.is_cancelled() {
                        return Ok(None);
                    }
                    #[cfg(target_os = "macos")]
                    let evaluation = if let Some((plan, inputs)) = guided_memory.as_ref() {
                        let evaluation = crate::mlx_fit_gate::evaluate_request_with_minimum(
                            generator,
                            plan,
                            inputs,
                            cache_state,
                            loaded_policy.offload_policy,
                            warm_policy.take(),
                            external_committed_bytes,
                            cell_minimum.as_ref(),
                            exact_replay_pin.as_ref(),
                        )?;
                        if let Some(warning) =
                            crate::admission::image::below_minimum_warning_for_mlx_evaluation(
                                &evaluation,
                                cell_minimum.as_ref(),
                                exact_replay_pin.as_ref(),
                            )
                        {
                            crate::progress::spawn_report_memory_warning(
                                &run_warning_runtime,
                                run_warning_api.clone(),
                                run_warning_settings.clone(),
                                run_warning_job_id.clone(),
                                warning,
                            );
                        }
                        cache_state = gen_core::MemoryCacheState::Warm;
                        Some(evaluation)
                    } else {
                        warm_policy.take().decline(crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory);
                        None
                    };
                    #[cfg(target_os = "macos")]
                    let _request_memory_limit = evaluation
                        .as_ref()
                        .and_then(|e| e.process_limit_bytes)
                        .and_then(crate::generator_cache::apply_request_gpu_memory_limit);
                    #[cfg(target_os = "macos")]
                    let (memory, context) = (
                        evaluation.as_ref().map(|e| e.memory),
                        evaluation.as_ref().map(|e| &e.context),
                    );
                    #[cfg(not(target_os = "macos"))]
                    let (memory, context) = (None, None);
                    let (out_w, out_h, pixels, execution, reports) =
                        krea_turbo_on_raw_generate_one(
                            generator,
                            &prompt,
                            width,
                            height,
                            seed,
                            steps,
                            text_style_gain,
                            &sampling,
                            memory,
                            context,
                            preview,
                            &cancel,
                            on_progress,
                        )?;
                    let mut facts = crate::JsonObject::new();
                    facts.insert(
                        "workerExecutionReport".into(),
                        serde_json::to_value(execution).map_err(WorkerError::Json)?,
                    );
                    reports.record(&mut facts);
                    let _ = tx.blocking_send(super::stream::GenEvent::ImageFacts { index, facts });
                    Ok(Some((seed, out_w, out_h, pixels)))
                },
            )
        },
    );

    consume_gen_events(
        api,
        settings,
        job,
        plan,
        project_path,
        backend,
        adapter_label,
        &raw_settings,
        total,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}
