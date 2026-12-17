use super::artifact_resolution::is_sensenova_model;
use super::artifact_resolution::model_repo;
use super::artifact_resolution::resolve_weights_dir;
use super::conditioning::load_reference_image;
use super::conditioning::stage_likeness;
use super::conditioning::EditGrouping;
use super::events::consume_gen_events;
use super::flux2::build_edit_conditioning;
use super::flux2::plan_edit_batch;
use super::flux2::EditBatch;
use super::geometry::fit_edit_references;
use super::load_spec::load_spec;
use super::mlx_model;
use super::quantization::resolve_quant;
use super::qwen::qwen_edit_reference_ids;
use super::sampling::resolve_guidance;
use super::sampling::resolve_steps;
use super::stream::drive_gen_items_scored;
use super::stream::start_cached_gen_stream;
use super::CancelFlag;
use super::Conditioning;
use super::GenerationOutput;
use super::GenerationRequest;
use super::Generator;
use super::Image;
use super::ImageOutputTarget;
use super::ImagePlan;
use super::ImageRequest;
use super::Progress;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
use serde_json::json;
/// True when this is a SenseNova it2i job: a SenseNova model + ≥1 reference (the character
/// `referenceAssetId`, or the Image-Edit `sourceAssetId` in `edit_image` mode) whose weights
/// resolve. Plain T2I (no reference) is NOT routed here — it rides the base `mlx_available` path.
/// Reuses [`qwen_edit_reference_ids`] (the generic `ref = referenceAssetId or sourceAssetId-if-edit`
/// rule, not Qwen-specific).
pub(super) fn sensenova_edit_available(request: &ImageRequest, settings: &Settings) -> bool {
    is_sensenova_model(&request.model)
        && !qwen_edit_reference_ids(request).is_empty()
        && matches!(resolve_weights_dir(request, settings), Ok(Some(_)))
}

/// Snap a dimension to SenseNova's 32-pixel cell (the engine rejects off-cell sizes), clamped to
/// the descriptor's [256, 2048] range. SenseNova's trained buckets are already 32-aligned; this
/// guards a hand-set advanced width/height.
pub(super) fn sensenova_dim(value: u32) -> u32 {
    let snapped = value.div_ceil(32) * 32;
    snapped.clamp(256, 2048)
}

/// The SenseNova image-conditioning guidance (`true_cfg` → engine `img_cfg_scale`):
/// `advanced.imageGuidanceScale` else the per-mode default — 1.5 for Character Studio
/// (`character_image`, pulls harder toward the reference subject, sc-2015) / 1.0 for instruction
/// edit (the upstream it2i default). Floored at 1.0. Mirrors the Python `_image_guidance_scale`.
pub(super) fn resolve_sensenova_img_cfg(request: &ImageRequest) -> f32 {
    let default = if request.mode == "character_image" {
        1.5
    } else {
        1.0
    };
    request
        .authored_advanced_f64("trueCfgScale")
        .or_else(|| request.authored_advanced_f64("imageGuidanceScale"))
        .map(|value| value as f32)
        .unwrap_or(default)
        .max(1.0)
}

/// The SenseNova flow-match timestep shift (`scheduler_shift` → engine `timestep_shift`):
/// `advanced.schedulerShift` (or the legacy `timestepShift`) else 3.0; a non-positive value falls
/// back to 3.0. The only sampling knob SenseNova exposes (mirrors the Python adapter).
pub(super) fn resolve_sensenova_timestep_shift(request: &ImageRequest) -> f32 {
    let raw = request
        .advanced_f64("schedulerShift")
        .or_else(|| request.advanced_f64("timestepShift"))
        .map(|value| value as f32)
        .unwrap_or(3.0);
    if raw > 0.0 {
        raw
    } else {
        3.0
    }
}

/// Flat telemetry for a SenseNova it2i generation (parity with `qwen_edit_raw_settings`).
#[allow(clippy::too_many_arguments)]
fn sensenova_edit_raw_settings(
    request: &ImageRequest,
    repo: &str,
    steps: u32,
    quant_bits: Option<i64>,
    guidance: Option<f32>,
    img_cfg: f32,
    timestep_shift: f32,
    reference_count: usize,
) -> JsonObject {
    let mut raw = request.effective_advanced_wire();
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("repo".to_owned(), Value::String(repo.to_owned()));
    raw.insert("numInferenceSteps".to_owned(), json!(steps));
    if let Some(scale) = guidance {
        raw.insert("guidanceScale".to_owned(), json!(scale));
    }
    raw.insert("imageGuidanceScale".to_owned(), json!(img_cfg));
    raw.insert("schedulerShift".to_owned(), json!(timestep_shift));
    raw.insert(
        "mlxQuantize".to_owned(),
        quant_bits.map(|bits| json!(bits)).unwrap_or(Value::Null),
    );
    raw.insert(
        "editEngine".to_owned(),
        Value::String("sensenova_u1".to_owned()),
    );
    raw.insert("referenceCount".to_owned(), json!(reference_count));
    raw
}

/// Generate one SenseNova it2i image conditioned on `conditioning` (the reference set). Dual CFG:
/// `guidance` carries the text CFG, `true_cfg` the image guidance; `scheduler_shift` the
/// flow-match timestep shift. No negative prompt.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sensenova_edit_generate_one(
    generator: &dyn Generator,
    prompt: &str,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    guidance: Option<f32>,
    img_cfg: f32,
    timestep_shift: f32,
    conditioning: Vec<Conditioning>,
    preview: gen_core::PreviewSink,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<(u32, u32, Vec<u8>, gen_core::generator::ExecutionIdentity)> {
    sensenova_edit_generate_one_with_nag(
        generator,
        prompt,
        width,
        height,
        seed,
        steps,
        guidance,
        img_cfg,
        timestep_shift,
        conditioning,
        None,
        preview,
        cancel,
        on_progress,
    )
    .map(|(w, h, pixels, execution, _)| (w, h, pixels, execution))
}

/// One SenseNova it2i output plus the provider's NAG execution receipt (SW-7523), `None` when NAG
/// did not run.
type SensenovaGeneratedOne = (
    u32,
    u32,
    Vec<u8>,
    gen_core::generator::ExecutionIdentity,
    Option<gen_core::NagExecutionReport>,
);

/// [`sensenova_edit_generate_one`] carrying the NAG config the lane resolved against the model's
/// declared capability (SW-7523).
#[allow(clippy::too_many_arguments)]
pub(super) fn sensenova_edit_generate_one_with_nag(
    generator: &dyn Generator,
    prompt: &str,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    guidance: Option<f32>,
    img_cfg: f32,
    timestep_shift: f32,
    conditioning: Vec<Conditioning>,
    nag: Option<gen_core::NagConfig>,
    preview: gen_core::PreviewSink,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<SensenovaGeneratedOne> {
    let mut request = GenerationRequest {
        prompt: prompt.to_owned(),
        width,
        height,
        count: 1,
        seed: Some(seed as u64),
        steps: Some(steps),
        guidance,
        true_cfg: Some(img_cfg),
        scheduler_shift: Some(timestep_shift),
        conditioning,
        preview,
        cancel: cancel.clone(),
        ..Default::default()
    };
    request.features.nag = nag;
    let completed = generator
        .generate_with_execution_report(&request, on_progress)
        .map_err(|error| crate::generation_error("SenseNova edit generation failed", error))?;
    let nag = completed.generation.nag;
    match completed.generation.output {
        Some(GenerationOutput::Images(mut images)) => {
            let image = images.pop().ok_or_else(|| {
                WorkerError::Engine("SenseNova edit produced no image".to_owned())
            })?;
            Ok((
                image.width,
                image.height,
                image.pixels,
                completed.execution,
                nag,
            ))
        }
        _ => Err(WorkerError::Engine(
            "SenseNova edit returned non-image output".to_owned(),
        )),
    }
}

/// Real SenseNova-U1 it2i generation: load the unified model once (base or distilled `_fast`),
/// then one output per grouped iteration each conditioned on the shared reference set. Mirrors
/// [`generate_qwen_edit_stream`]'s blocking-thread + streamed-events shape; differs in the dual
/// CFG (`guidance` text + `true_cfg` image), no negative prompt, no pose tier (SenseNova has no
/// ControlNet), and no Lightning fetch (the `_fast` distill LoRA is merged inside the engine load).
pub(super) async fn generate_sensenova_edit_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    execution: &super::conditioning::ResolvedImageExecution,
    target: ImageOutputTarget<'_>,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let ImageOutputTarget {
        project_path,
        backend,
    } = target;
    let request = &plan.request;
    let model = mlx_model(&request.model)
        .ok_or_else(|| WorkerError::InvalidPayload("not an MLX-backed model".to_owned()))?;
    let engine_id = model.engine_id();
    let weights_dir = resolve_weights_dir(request, settings)?
        .ok_or_else(|| WorkerError::InvalidPayload("SenseNova-U1 weights not found".to_owned()))?;
    let (quant, quant_bits) = resolve_quant(request, Some(&weights_dir));
    let steps = resolve_steps(request, &model);
    // Dual CFG: the text CFG flows through `guidance` (Some — SenseNova `supports_guidance`); the
    // image-conditioning guidance through `true_cfg`.
    let guidance = resolve_guidance(request, &model);
    // SW-7523: `advanced.nag` resolved against the model's declared capability at the text CFG
    // this lane sends; the twin of the Candle SenseNova edit route. CFG left on, or a model
    // without NAG, is the shared policy's typed refusal before the weights load.
    let nag = super::lane_controls::resolve_declared_lane_nag(request, guidance)?;
    let img_cfg = resolve_sensenova_img_cfg(request);
    let timestep_shift = resolve_sensenova_timestep_shift(request);
    let repo = model_repo(request, &model);
    let adapter_label = model.adapter_label();
    let (out_w, out_h) = (sensenova_dim(request.width), sensenova_dim(request.height));

    // Resolve the reference image(s) on the async side (decode → Send Image moved in).
    let reference_ids = qwen_edit_reference_ids(request);
    let mut references = Vec::with_capacity(reference_ids.len());
    for id in &reference_ids {
        references.push(load_reference_image(
            &settings.data_dir,
            &request.project_id,
            id,
            project_path,
        )?);
    }
    if references.is_empty() {
        return Err(WorkerError::InvalidPayload(
            "SenseNova-U1 it2i requires a reference image".to_owned(),
        ));
    }
    // sc-3030 / sc-8253 fit_image: pre-fit every reference (the Image-Edit source AND the
    // Character-Studio character reference) to the output W×H (crop / pad / outpaint→pad) so an
    // off-aspect reference isn't squished into the square latent. `stretch` keeps the legacy resize.
    references = fit_edit_references(references, request, out_w, out_h)?;
    let conditioning = build_edit_conditioning(&references);

    // Per-iteration grouping: a Character-Studio angle set (11 shared-seed, per-angle prompt) or the
    // plain per-image reference path. SenseNova has no pose tier (excluded by `sensenova_mlx_eligible`),
    // so reject a Poses grouping before routing through the shared `plan_edit_batch` builder (F-024
    // sc-8826). The builder stamps angleSet (poseLibrary is unreachable here) and computes the
    // identity-likeness gate (incl. the sc-4411 plain-With-Character case). Scoring (epic 4406, sc-4409
    // angles / sc-4411 plain With-Character) is generator-agnostic — SenseNova-U1 produces the FINAL
    // image directly (no face-restore pass), so scoring the generated image scores what the user sees.
    let grouping = super::conditioning::edit_grouping_resolved(execution);
    if matches!(grouping, EditGrouping::Poses(_)) {
        // Unreachable: strict pose is excluded by `sensenova_mlx_eligible` (no ControlNet).
        return Err(WorkerError::InvalidPayload(
            "SenseNova-U1 has no strict-pose (ControlNet) path".to_owned(),
        ));
    }
    let EditBatch {
        seeds,
        prompts,
        pose_inputs: _,
        raw_settings,
        score_likeness,
    } = plan_edit_batch(
        request,
        execution,
        &grouping,
        sensenova_edit_raw_settings(
            request,
            &repo,
            steps,
            quant_bits,
            guidance,
            img_cfg,
            timestep_shift,
            references.len(),
        ),
    );
    let total = seeds.len();

    // Stage the antelopev2 face stack (shared bundle, no-op if cached) and capture the source
    // identity reference + asset id; the `!Send` scorer is built ONCE in the closure and reused
    // across all outputs. Staging is non-fatal (failure → no scorer → scores omitted, generation
    // still renders). The scored reference is `references[0]` — for a character_image job that IS the
    // `referenceAssetId` (first in `qwen_edit_reference_ids`).
    let face_stack_dir = stage_likeness(
        api,
        settings,
        job,
        &request.portable_aux,
        score_likeness,
        "character_image face-stack staging failed; likeness scores omitted",
    )
    .await;
    let likeness_source =
        (score_likeness && face_stack_dir.is_some()).then(|| references[0].clone());
    let likeness_source_ref = reference_ids.first().cloned();

    // No user adapters by design (sc-6038): SenseNova-U1 is an 8B MoT autoregressive model with no
    // diffusion-LoRA merge path. Its manifests therefore omit `loraCompatibility`, and the web
    // picker explicitly fails closed for this engine family. The empty adapter list is intentional,
    // not dropped wiring (contrast `instantid.rs`, which DOES apply user SDXL LoRAs).
    let spec = load_spec(weights_dir, quant, Vec::new(), None);
    let (cancel, rx, blocking) = start_cached_gen_stream(
        job.id.clone(),
        engine_id,
        0,
        spec,
        format!("{engine_id} load failed"),
        move |generator, tx, cancel| {
            // Per-job identity-likeness scorer built ONCE on the generator-worker thread (the `!Send`
            // face stack lives here); source embedded once, reused across every angle (sc-4409).
            let scorer = match (&face_stack_dir, &likeness_source) {
                (Some(dir), Some(source)) => {
                    crate::face_likeness::build_face_likeness_scorer(dir, source)?
                }
                _ => None,
            };
            drive_gen_items_scored(
                tx.clone(),
                seeds.into_iter().zip(prompts),
                move |index, (seed, prompt), preview, on_progress| {
                    let (w, h, pixels, execution, nag_report) =
                        sensenova_edit_generate_one_with_nag(
                            generator,
                            &prompt,
                            out_w,
                            out_h,
                            seed,
                            steps,
                            guidance,
                            img_cfg,
                            timestep_shift,
                            conditioning.clone(),
                            nag.clone(),
                            preview,
                            &cancel,
                            on_progress,
                        )?;
                    let mut facts = crate::JsonObject::new();
                    facts.insert(
                        "workerExecutionReport".into(),
                        serde_json::to_value(execution).map_err(WorkerError::Json)?,
                    );
                    super::lane_controls::record_nag_execution_report(
                        &mut facts,
                        nag_report.as_ref(),
                    );
                    let _ = tx.blocking_send(super::stream::GenEvent::ImageFacts { index, facts });
                    // Score this finished image against the cached source embedding (sc-4409 angles /
                    // sc-4411 plain With-Character). The Image build + pixel clone is paid ONLY when a
                    // scorer exists (a character_image generation) — a plain `edit_image` job has no
                    // scorer, so this is a no-op with no clone. Profile / up / down → honest
                    // detected:false N/A; `None` scorer ⇒ field omitted.
                    let face_likeness = scorer
                        .as_ref()
                        .map(|scorer| {
                            crate::face_likeness::score_generated_image(
                                Some(scorer),
                                &Image {
                                    width: w,
                                    height: h,
                                    pixels: pixels.clone(),
                                },
                                likeness_source_ref.as_deref(),
                            )
                        })
                        .transpose()?
                        .flatten();
                    Ok(Some((seed, w, h, pixels, face_likeness)))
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

// ---------------------------------------------------------------------------
// SDXL advanced conditioning (macOS, epic 3041 / sc-3060): reference (IP-Adapter),
// img2img edit, masked inpaint, and outpaint on the `sdxl` engine model. The plain
// txt2img + LoRA path stays on `generate_stream`; this branch handles every SDXL
// shape that used to fall through to the Python torch `SdxlDiffusersAdapter`. The
// engine selects the path from the loaded weights (`ip_adapter`) + conditioning combo
// (mlx-gen-sdxl PRs #137/#138); we just build the right `LoadSpec` + `Conditioning`.
// ---------------------------------------------------------------------------
