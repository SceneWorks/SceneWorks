use super::adapters::resolve_adapters;
use super::artifact_resolution::model_repo;
use super::artifact_resolution::resolve_weights_dir;
use super::artifact_resolution::resolved_mlx_artifact_tier;
use super::conditioning::edit_reference_ids;
use super::conditioning::load_reference_image;
use super::conditioning::resolve_text_style_gain;
use super::events::consume_gen_events;
use super::flux2::build_edit_conditioning;
use super::geometry::fit_edit_references;
use super::load_spec::attach_manifest_text_encoder;
use super::load_spec::attach_selected_decoder;
use super::load_spec::load_spec;
use super::mlx_model;
use super::pid::pid_effective_dims;
use super::pid::pid_output_tier;
use super::pid::resolve_pid_weights;
use super::quantization::mlx_load_quant_for_resolved_artifact;
use super::quantization::resolve_quant;
use super::resolve_seed;
use super::sampling::resolve_guidance;
use super::sampling::resolve_negative_prompt;
use super::sampling::resolve_steps;
use super::stream::drive_gen_items;
use super::stream::start_cached_gen_stream_with_request_state;
use super::CancelFlag;
use super::Conditioning;
use super::GenerationOutput;
use super::GenerationRequest;
use super::Generator;
use super::ImagePlan;
use super::ImageRequest;
use super::Progress;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::Path;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
// ---------------------------------------------------------------------------
// Krea 2 image-edit (macOS, epic 10871): the Kontext-style dual-conditioned edit
// surface. Routed here from `ImageRoute::KreaEdit` — an `edit_image` job on
// `krea_2_raw` carrying a source image. Loads the `krea_2_edit` registry generator
// (the Raw pipeline routed to `generate_edit_with_progress`: each source rides as
// in-context VAE tokens at a distinct RoPE frame AND grounds the Qwen3-VL vision
// tower). Conditions on one source (`Conditioning::Reference`) or two in FIXED order
// — image 1 (required) + image 2 (optional) (`Conditioning::MultiReference`, epic 10871
// P1.3); either image can be a person. One output per requested count, each an edit of
// the same source(s) under the instruction prompt. This file owns the MLX path; the native Candle
// mirror is implemented separately in `krea_edit_candle.rs` and registered at the sc-11085 seam.
// Mirrors
// `generate_flux2_edit_stream`'s blocking-thread + streamed-events shape and reuses
// `consume_gen_events`.
// ---------------------------------------------------------------------------

/// The engine registry id the edit lane loads, chosen by model: the undistilled Raw pipeline routed to
/// the Kontext edit entrypoint (`krea_2_edit`, full-CFG ~52 steps, epic 10871) for `krea_2_raw`, or the
/// distilled CFG-free few-step edit (`krea_2_turbo_edit`, guidance=0 ~8 steps, sc-11640) for
/// `krea_2_turbo`. Distinct from the plain `krea_2_*` t2i/img2img generators — the distinct id is what
/// tells the engine to treat the source `Reference` as an edit, not an img2img init.
fn krea_edit_engine_id(model: &str) -> &'static str {
    if model == "krea_2_turbo" {
        "krea_2_turbo_edit"
    } else {
        "krea_2_edit"
    }
}

/// The most source images a Krea edit conditions on (epic 10871 P1.3): image 1 (required) + image 2
/// (optional), a FIXED order (swapping degrades identity per the LoRA authors); either can be a
/// person. Mirrors the engine cap
/// (`mlx-gen-krea` / `candle-gen-krea` `MAX_EDIT_REFERENCES`); the worker rejects a longer list up
/// front so the error is clear rather than surfacing from the engine seam.
const KREA_MAX_EDIT_REFERENCES: usize = 2;

/// True when a selected LoRA declares the image-edit conditioning role (`conditioningRole: image_edit`,
/// e.g. the builtin `krea2_identity_edit`). The image-edit sibling of the LTX IC-LoRA detector
/// (`lora_looks_like_ic_lora`): this LoRA is what makes the in-context source actually steer the edit —
/// the base weights leave it inert (R5).
fn lora_declares_image_edit_role(lora: &Value) -> bool {
    lora.as_object()
        .and_then(|obj| obj.get("conditioningRole"))
        .and_then(Value::as_str)
        .map(|role| role.trim().to_lowercase().replace('-', "_") == "image_edit")
        .unwrap_or(false)
}

/// Whether the job carries an image-edit LoRA (any selected LoRA with `conditioningRole: image_edit`).
fn request_has_image_edit_lora(request: &ImageRequest) -> bool {
    request.loras.iter().any(lora_declares_image_edit_role)
}

/// True when this is a Krea edit job whose weights resolve — routed to the `krea_2_edit` /
/// `krea_2_turbo_edit` engine rather than the plain `krea_2_*` t2i/img2img path. Both Krea image
/// variants edit: **Raw** on the full-CFG `krea_2_edit` (epic 10871) and **Turbo** on the CFG-free
/// distilled `krea_2_turbo_edit` (sc-11640); both drive the same `krea2_identity_edit` LoRA. Keyed on
/// `edit_image` mode + a source asset. Mirrors the core router's `krea_mlx_eligible` edit branch.
pub(super) fn krea_edit_available(request: &ImageRequest, settings: &Settings) -> bool {
    matches!(request.model.as_str(), "krea_2_raw" | "krea_2_turbo")
        && request.mode == "edit_image"
        && !edit_reference_ids(request).is_empty()
        && matches!(resolve_weights_dir(request, settings), Ok(Some(_)))
}

/// Generate one Krea edit image conditioned on `conditioning` (the source `Reference`). Full-CFG: passes
/// the negative prompt + `guidance`. The `krea_2_edit` generator routes the `Reference` to the Kontext
/// edit entrypoint. Mirrors [`flux2_edit_generate_one`].
#[allow(clippy::too_many_arguments)]
pub(super) fn krea_edit_generate_one(
    generator: &dyn Generator,
    sampling_controls: &GenerationRequest,
    prompt: &str,
    negative_prompt: Option<String>,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    guidance: Option<f32>,
    use_pid: bool,
    conditioning: Vec<Conditioning>,
    text_style_gain: Option<f32>,
    memory_evaluation: &crate::mlx_fit_gate::MlxRequestEvaluation,
    preview: gen_core::PreviewSink,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<super::render::GuidedPixels> {
    let mut request = GenerationRequest {
        prompt: prompt.to_owned(),
        negative_prompt,
        width,
        height,
        count: 1,
        seed: Some(seed as u64),
        steps: Some(steps),
        guidance,
        conditioning,
        memory: Some(memory_evaluation.memory),
        preview,
        cancel: cancel.clone(),
        ..sampling_controls.clone()
    };
    if use_pid {
        request.features.pid = Some(gen_core::PidParams::enabled());
    }
    if let Some(gain) = text_style_gain {
        request.extensions.krea_mut().text_style_gain = Some(gain);
    }
    let report = crate::memory_strategy::generate_with_scope_report(
        generator,
        &mut request,
        Some(&memory_evaluation.context),
        on_progress,
    )
    .map_err(|error| crate::generation_error("Krea edit generation failed", error))?;
    let reports = super::render::GuidanceReports {
        pag: report.pag,
        nag: report.nag,
        low_res_start: report.low_res_start,
    };
    match report.output {
        Some(GenerationOutput::Images(mut images)) => {
            let image = images.pop().ok_or_else(|| {
                WorkerError::Engine("Krea edit generator produced no image".to_owned())
            })?;
            Ok((image.width, image.height, image.pixels, reports))
        }
        _ => Err(WorkerError::Engine(
            "Krea edit generator returned non-image output".to_owned(),
        )),
    }
}

/// Real Krea 2 edit generation: load the `krea_2_edit` generator once, then one output per requested
/// count, each an edit of the shared source(s) under the instruction prompt. Mirrors
/// [`generate_flux2_edit_stream`]'s blocking-thread + streamed-events shape and reuses
/// [`consume_gen_events`]; differs in the required edit LoRA (R5) and the two-reference edit
/// conditioning (one `Reference` or a two-source `MultiReference`, epic 10871 P1.3).
pub(super) async fn generate_krea_edit_stream(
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
        .reject_low_res_start("Krea edit")
        .map_err(WorkerError::InvalidPayload)?;
    let _ = super::sampling::resolve_bespoke_pag(request)?;
    let model = mlx_model(&request.model)
        .ok_or_else(|| WorkerError::InvalidPayload("not an MLX-backed model".to_owned()))?;
    let weights_dir = resolve_weights_dir(request, settings)?
        .ok_or_else(|| WorkerError::InvalidPayload("Krea 2 weights not found".to_owned()))?;

    // R5 (epic 10871): the base cannot edit without the edit LoRA — its in-context/grounded source
    // conditioning is inert without the trained weights (a VAE-only render is off-distribution, not
    // shippable). Require an `image_edit`-role LoRA (the builtin `krea2_identity_edit`), mirroring the
    // LTX IC-LoRA hard requirement. Checked before loading weights so the error is fast + clear.
    if !request_has_image_edit_lora(request) {
        return Err(WorkerError::InvalidPayload(
            "Krea 2 edit requires the Krea 2 Identity Edit LoRA (or another image-edit LoRA): without \
             it the source-image conditioning is inert. Select it in the LoRA picker."
                .to_owned(),
        ));
    }

    let (quant, quant_bits) = resolve_quant(request, Some(&weights_dir));
    let steps = resolve_steps(request, &model);
    let guidance = resolve_guidance(request, &model);
    let engine_id = krea_edit_engine_id(&request.model);
    let descriptor = crate::inference_runtime::media().generator_descriptor(engine_id);
    let mut sampling_controls = super::sampling::explicit_sampling_request(request);
    sampling_controls.features.nag = request
        .resolved_nag_with_capability(
            descriptor.and_then(|d| d.capabilities.nag.as_ref()),
            guidance,
        )
        .map_err(WorkerError::InvalidPayload)?;
    let negative_prompt = resolve_negative_prompt(request, &model);
    let adapters = resolve_adapters(request, settings)?;
    let pid_weights = resolve_pid_weights(request, &settings.data_dir, &request.model)?;
    let use_pid = pid_weights.is_some();
    let (width, height) = pid_effective_dims(
        request.width,
        request.height,
        use_pid,
        pid_output_tier(request),
    );
    let repo = model_repo(request, &model);
    let adapter_label = model.adapter_label();

    // Resolve the source image(s) on the async side (decode → Send Image moved into the worker thread).
    // Krea edit conditions on image 1 (required) + image 2 (optional) (fixed order, epic 10871 P1.3): the
    // multi-image picker sends the plural `referenceAssetIds`, and a single Image-Edit `sourceAssetId`
    // is the one-source case (both via `edit_reference_ids`). Capped at [`KREA_MAX_EDIT_REFERENCES`] —
    // `build_edit_conditioning` then emits a single `Reference` (1) or a `MultiReference` (2), which the
    // `krea_2_edit` generator VAE-encodes at successive RoPE frames.
    let reference_ids = edit_reference_ids(request);
    if reference_ids.is_empty() {
        return Err(WorkerError::InvalidPayload(
            "Krea 2 edit requires a source image (sourceAssetId).".to_owned(),
        ));
    }
    if reference_ids.len() > KREA_MAX_EDIT_REFERENCES {
        return Err(WorkerError::InvalidPayload(format!(
            "Krea 2 edit takes at most {KREA_MAX_EDIT_REFERENCES} images (image 1, then image 2)."
        )));
    }
    let mut sources = Vec::with_capacity(reference_ids.len());
    for id in &reference_ids {
        sources.push(load_reference_image(
            &settings.data_dir,
            &request.project_id,
            id,
            project_path,
        )?);
    }
    // Pre-fit each source to the target W×H (crop / pad / outpaint→pad) so an off-aspect source isn't
    // squished into the latent grid; `stretch` keeps the legacy resize. Fixed order preserved. Shared
    // with the other edit lanes.
    let sources = fit_edit_references(sources, request, width, height)?;
    let reference_count = sources.len();

    // Plain per-image work: `request.count` edits of the same source(s), each its own seed + the base
    // instruction prompt (Krea edit has no angle/pose grouping — that is the character_image path).
    let work: Vec<(i64, String)> = (0..request.count as usize)
        .map(|index| (resolve_seed(request, index), request.prompt.clone()))
        .collect();
    let total = work.len();
    let raw_settings = super::sampling::edit_raw_settings(
        request,
        &repo,
        steps,
        guidance,
        Some(quant_bits),
        engine_id,
        Some(reference_count),
    );

    let adapter_count = adapters.len();
    // Raw → `krea_2_edit` (full-CFG); Turbo → `krea_2_turbo_edit` (CFG-free distilled, sc-11640).
    #[cfg(target_os = "macos")]
    let load_quant = mlx_load_quant_for_resolved_artifact(engine_id, quant);
    #[cfg(not(target_os = "macos"))]
    let load_quant = quant;
    let mut spec = load_spec(weights_dir.clone(), load_quant, adapters, None)
        .with_resolved_route(request.model.clone());
    if let Some(pid) = pid_weights {
        spec = spec.with_pid(pid.checkpoint, pid.gemma);
    }
    let spec = attach_selected_decoder(spec, engine_id, request, settings)?;
    let unattached_spec = spec;
    let attached_spec =
        attach_manifest_text_encoder(unattached_spec, engine_id, request, settings)?;
    let resolved_tier = resolved_mlx_artifact_tier(&weights_dir, quant_bits);
    let route_mode = crate::memory_route_registry::MemoryRouteMode::EditImage;
    let spec = crate::memory_route_registry::evaluate_declared_mlx_load_shape_for_request(
        engine_id,
        resolved_tier,
        Some(route_mode),
        &request.model_manifest_entry,
        attached_spec.into_load_spec(),
        crate::memory_route_registry::MemoryRouteRequestContext {
            mode: route_mode,
            reference_count: u32::try_from(reference_count).unwrap_or(u32::MAX),
            use_pid,
            has_phases: false,
        },
    );
    if let Some(warning) = crate::memory_route_registry::mlx_load_shape_declaration_warning(&spec) {
        tracing::warn!(
            event = "mlx_load_shape_declaration_warning",
            provider = engine_id,
            ?warning,
            "provider refused deferred materialization; retaining the safe eager edit load path"
        );
    }
    let memory_plan = crate::mlx_fit_gate::MlxRequestPlan::for_spec_and_manifest(
        engine_id,
        &request.model,
        &spec,
        Some(&request.model_manifest_entry),
        None,
    )
    .with_resolved_artifact_tier(resolved_tier)?;
    let memory_inputs = crate::mlx_fit_gate::MlxRequestInputs {
        native_batch: 1,
        conditioning_windows: None,
        width,
        height,
        count: request.count,
        mode: request.mode.clone(),
        overlay: (adapter_count > 0).then(|| format!("adapters:{adapter_count}")),
        has_reference: true,
        reference_count: u32::try_from(reference_count).unwrap_or(u32::MAX),
        use_pid,
        has_phases: false,
        negative_branch: false,
        prefix_kv_cache_eligible: false,
        reference_resources: None,
        pag_workspace_bytes: crate::execution_planner::pag_workspace_bytes(
            width,
            height,
            1,
            steps,
            model.descriptor.capabilities.pag.as_ref(),
            sampling_controls.features.pag.as_ref(),
        )
        .saturating_add(crate::execution_planner::request_nag_workspace_bytes(
            request, width, height, 1,
        )),
    };
    // Krea "text style" tap-reweight gain (sc-12009) — self-gates on `ui.textStyleGain` (Krea only),
    // applied to the edit lane's POSITIVE grounded context by the engine (inference sc-12009).
    let text_style_gain = resolve_text_style_gain(request);
    let exact_replay_pin = request.exact_replay_memory_pin();
    let overlay_bytes =
        crate::admission::image::request_overlay_bytes_for_minimum(&request.loras, Some(&spec));
    let tier_label = memory_plan.tier_label();
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        "mlx",
        tier_label,
        width,
        height,
        1,
        sources.len() as u32,
        overlay_bytes,
        "edit_image",
        exact_replay_pin.is_some(),
    );
    let run_warning_runtime = tokio::runtime::Handle::current();
    let run_warning_api = api.clone();
    let run_warning_settings = settings.clone();
    let run_warning_job_id = job.id.clone();
    let (cancel, rx, blocking) = start_cached_gen_stream_with_request_state(
        job.id.clone(),
        engine_id,
        adapter_count,
        crate::generator_cache::GeneratorRequestLoad::from(spec).with_minimum(cell_minimum.clone()),
        format!("{engine_id} load failed"),
        move |generator,
              cache_state,
              loaded_policy,
              warm_policy,
              external_committed_bytes,
              tx,
              cancel| {
            let mut request_cache_state = cache_state;
            // sc-18317: ONE warm hit is ONE decision, but this lane evaluates the request once per
            // item. Hand the real proposal to the first evaluation and an inert one to the rest, so a
            // multi-image job settles exactly one decision and emits exactly one event.
            let mut warm_policy = crate::execution_planner::WarmPolicyOnce::new(warm_policy);
            let facts_tx = tx.clone();
            drive_gen_items(
                tx,
                work,
                move |index, (seed, prompt), preview, on_progress| {
                    if cancel.is_cancelled() {
                        return Ok(None);
                    }
                    let memory_evaluation = crate::mlx_fit_gate::evaluate_request_with_minimum(
                        generator,
                        &memory_plan,
                        &memory_inputs,
                        request_cache_state,
                        loaded_policy.offload_policy,
                        warm_policy.take(),
                        external_committed_bytes,
                        cell_minimum.as_ref(),
                        exact_replay_pin.as_ref(),
                    )?;
                    if let Some(warning) =
                        crate::admission::image::below_minimum_warning_for_mlx_evaluation(
                            &memory_evaluation,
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
                    request_cache_state = gen_core::MemoryCacheState::Warm;
                    let _request_memory_limit = memory_evaluation
                        .process_limit_bytes
                        .and_then(crate::generator_cache::apply_request_gpu_memory_limit);
                    let conditioning = build_edit_conditioning(&sources);
                    let (out_w, out_h, pixels, reports) = krea_edit_generate_one(
                        generator,
                        &sampling_controls,
                        &prompt,
                        negative_prompt.clone(),
                        width,
                        height,
                        seed,
                        steps,
                        guidance,
                        use_pid,
                        conditioning,
                        text_style_gain,
                        &memory_evaluation,
                        preview,
                        &cancel,
                        on_progress,
                    )?;
                    let mut facts = crate::JsonObject::new();
                    reports.record(&mut facts);
                    if !facts.is_empty() {
                        let _ = facts_tx
                            .blocking_send(super::stream::GenEvent::ImageFacts { index, facts });
                    }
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
