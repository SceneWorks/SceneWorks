use super::adapters::resolve_adapters;
use super::artifact_resolution::model_repo;
use super::artifact_resolution::resolve_weights_dir;
use super::conditioning::pose_entries;
use super::conditioning::resolve_control_identity_source;
use super::conditioning::resolve_identity_init;
use super::conditioning::stage_likeness;
use super::conditioning::strip_base_prompt;
use super::events::consume_gen_events;
use super::load_spec::attach_manifest_text_encoder;
#[cfg(test)]
use super::load_spec::load_control_engine;
use super::mlx_model;
use super::quantization::resolve_quant;
use super::resolve_seed;
use super::sampling::resolve_guidance;
use super::sampling::resolve_negative_prompt;
use super::sampling::resolve_steps;
use super::stream::drive_gen_items_scored;
use super::stream::start_cached_gen_stream;
use super::strict_control::build_control_conditioning;
use super::strict_control::ensure_depth_estimator_dir;
use super::strict_control::preprocess_control_entry;
use super::strict_control::requested_control_kind;
use super::strict_control::resolve_control_source;
use super::strict_control::resolve_user_control_map;
use super::strict_control::strict_control_default_repo;
use super::strict_control::trusted_control_weight_revision;
use super::strict_control::validate_control_kind;
use super::tier_resolver;
use super::AdapterSpec;
use super::CancelFlag;
use super::Conditioning;
use super::ControlKind;
use super::GenerationOutput;
use super::GenerationRequest;
use super::Generator;
use super::Image;
use super::ImageOutputTarget;
use super::ImagePlan;
use super::ImageRequest;
use super::LoadSpec;
use super::Progress;
use super::Quant;
use super::WeightsSource;
use crate::safe_weight_filename;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::PathBuf;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
use serde_json::json;
/// The engine registry id for the Z-Image Fun-Controlnet-Union variant. The default control repo is
/// the `STRICT_CONTROL_ENGINES` table row for this id (resolved via `strict_control_default_repo`),
/// so the resolver, error message, and download hint stay in lockstep on a table repoint (sc-2257
/// parity).
pub(super) const ZIMAGE_CONTROL_ENGINE_ID: &str = "z_image_turbo_control";
pub(super) const ZIMAGE_CONTROL_FILE: &str =
    "Z-Image-Turbo-Fun-Controlnet-Union-2.1-8steps.safetensors";

/// The engine registry id for the **base** (non-distilled, full-CFG) Z-Image Fun-Controlnet-Union
/// variant (sc-8251). Same VACE Fun-Union control branch as the Turbo variant, but assembled from a
/// base `Tongyi-MAI/Z-Image` snapshot + the base control checkpoint, and driven with REAL CFG. Default
/// control repo comes from the `STRICT_CONTROL_ENGINES` table (via `strict_control_default_repo`).
const ZIMAGE_BASE_CONTROL_ENGINE_ID: &str = "z_image_control";
pub(super) const ZIMAGE_BASE_CONTROL_FILE: &str = "Z-Image-Fun-Controlnet-Union-2.1.safetensors";

// `pose_entries` / `parse_poses` / `PoseInput` moved to `base.rs` (shared by the candle InstantID
// lane, sc-5491); still in scope here via the shared `image_jobs` module.

/// True when this is a Z-Image strict-pose job (z-image + ≥1 pose) whose base weights
/// resolve — routed to the Fun-Controlnet-Union control path rather than plain txt2img.
/// Control-weights presence is checked in the stream so a missing checkpoint errors
/// loudly instead of silently dropping the poses to the txt2img path.
pub(super) fn zimage_control_available(request: &ImageRequest, settings: &Settings) -> bool {
    zimage_control_available_with_pose_count(request, settings, pose_entries(request).len())
}

pub(super) fn zimage_control_available_resolved(
    execution: &super::conditioning::ResolvedImageExecution,
    settings: &Settings,
) -> bool {
    zimage_control_available_with_pose_count(execution, settings, execution.pose_source_count())
}

fn zimage_control_available_with_pose_count(
    request: &ImageRequest,
    settings: &Settings,
    pose_count: usize,
) -> bool {
    request.model == "z_image_turbo"
        && pose_count > 0
        && matches!(resolve_weights_dir(request, settings), Ok(Some(_)))
}

/// True when this is a **base** Z-Image strict-control job (`z_image` + ≥1 pose) whose base weights
/// resolve — routed to the base Fun-Controlnet-Union path (`z_image_control`) rather than plain
/// txt2img (sc-8251). The base mirror of [`zimage_control_available`]; keyed on the base model id so
/// the Turbo control path is untouched.
pub(super) fn zimage_base_control_available(request: &ImageRequest, settings: &Settings) -> bool {
    zimage_base_control_available_with_pose_count(request, settings, pose_entries(request).len())
}

pub(super) fn zimage_base_control_available_resolved(
    execution: &super::conditioning::ResolvedImageExecution,
    settings: &Settings,
) -> bool {
    zimage_base_control_available_with_pose_count(
        execution,
        settings,
        execution.pose_source_count(),
    )
}

fn zimage_base_control_available_with_pose_count(
    request: &ImageRequest,
    settings: &Settings,
    pose_count: usize,
) -> bool {
    request.model == "z_image"
        && pose_count > 0
        && matches!(resolve_weights_dir(request, settings), Ok(Some(_)))
}

/// Resolve the Fun-Controlnet-Union checkpoint (`advanced.controlWeights.{repo,filename}`
/// else defaults) to a single `.safetensors` in the HF cache. `Ok(None)` when absent (the
/// model-download flow fetches it ahead of generation, like base weights); `Err` when the
/// payload filename is not a plain component (sc-8821 / F-019 — a `../…` filename must not
/// escape the snapshot).
fn resolve_control_weights_for(
    request: &ImageRequest,
    settings: &Settings,
    engine_id: &'static str,
    default_repo: &'static str,
    default_file: &'static str,
) -> WorkerResult<Option<PathBuf>> {
    let control = super::strict_control::resolved_control_weights(request);
    let repo = control
        .and_then(|fields| fields.repo.valid_trimmed())
        .unwrap_or(default_repo)
        .to_owned();
    let filename = safe_weight_filename(
        control
            .and_then(|fields| fields.filename.valid_trimmed())
            .unwrap_or(default_file),
        "advanced.controlWeights.filename",
    )?;
    let revision = trusted_control_weight_revision(request, engine_id, &repo, &filename)?;
    let Some(snapshot) =
        crate::model_jobs::huggingface_pinned_snapshot_dir(&settings.data_dir, &repo, &revision)
    else {
        return Ok(None);
    };
    let path = snapshot.join(filename);
    Ok(path.exists().then_some(path))
}

/// Resolve the Z-Image Fun-Controlnet-Union checkpoint. The default repo comes from the shared
/// strict-control table (single source of truth — `STRICT_CONTROL_ENGINES`); the file default stays
/// engine-specific.
pub(super) fn resolve_control_weights(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<PathBuf>> {
    resolve_control_weights_for(
        request,
        settings,
        ZIMAGE_CONTROL_ENGINE_ID,
        strict_control_default_repo(ZIMAGE_CONTROL_ENGINE_ID),
        ZIMAGE_CONTROL_FILE,
    )
}

/// Resolve the **base** Z-Image Fun-Controlnet-Union checkpoint (sc-8251). The default repo comes from
/// the shared strict-control table (single source of truth — `STRICT_CONTROL_ENGINES`); the file
/// default stays engine-specific.
pub(super) fn resolve_base_control_weights(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<PathBuf>> {
    resolve_control_weights_for(
        request,
        settings,
        ZIMAGE_BASE_CONTROL_ENGINE_ID,
        strict_control_default_repo(ZIMAGE_BASE_CONTROL_ENGINE_ID),
        ZIMAGE_BASE_CONTROL_FILE,
    )
}

/// Pose ControlNet lock strength: `advanced.controlScale` (default 0.9, clamp [0,2]).
pub(super) fn resolve_control_scale(request: &ImageRequest) -> f32 {
    request
        .advanced_f64("controlScale")
        .map(|value| value as f32)
        .unwrap_or(0.9)
        .clamp(0.0, 2.0)
}

// `PoseInput` + `parse_poses` moved to `base.rs` (shared by the candle InstantID lane, sc-5491).

/// Load the Z-Image Fun-Controlnet-Union generator (base snapshot + control overlay).
fn zimage_control_spec(
    weights_dir: PathBuf,
    control_weights: PathBuf,
    quant: Option<Quant>,
    adapters: Vec<AdapterSpec>,
) -> LoadSpec {
    let mut spec = LoadSpec::new(WeightsSource::Dir(weights_dir))
        .with_control(WeightsSource::File(control_weights));
    if let Some(quant) = quant {
        spec = spec.with_quant(quant);
    }
    if !adapters.is_empty() {
        spec = spec.with_adapters(adapters);
    }
    spec
}

#[cfg(all(target_os = "macos", test))]
pub(super) fn zimage_control_load(
    weights_dir: PathBuf,
    control_weights: PathBuf,
    quant: Option<Quant>,
    adapters: Vec<AdapterSpec>,
) -> WorkerResult<Box<dyn Generator>> {
    let spec = zimage_control_spec(weights_dir, control_weights, quant, adapters);
    load_control_engine(ZIMAGE_CONTROL_ENGINE_ID, &spec)
}

#[cfg(all(target_os = "macos", test))]
pub(super) fn zimage_base_control_load(
    weights_dir: PathBuf,
    control_weights: PathBuf,
    quant: Option<Quant>,
    adapters: Vec<AdapterSpec>,
) -> WorkerResult<Box<dyn Generator>> {
    // Shares the Turbo control's `LoadSpec` shape (base dir + control overlay); only the engine id differs.
    let spec = zimage_control_spec(weights_dir, control_weights, quant, adapters);
    load_control_engine(ZIMAGE_BASE_CONTROL_ENGINE_ID, &spec)
}

type BespokeGeneratedOne = (
    u32,
    u32,
    Vec<u8>,
    gen_core::generator::ExecutionIdentity,
    Option<gen_core::PagExecutionReport>,
);

/// Generate one strict-pose image: the pre-built `conditioning` (the required `Control` plus an optional
/// identity `Reference`, assembled by the shared [`build_control_conditioning`] driver) drives the
/// Fun-Controlnet-Union branch. Z-Image-Turbo is guidance-distilled (no CFG / negative).
#[allow(clippy::too_many_arguments)]
pub(super) fn zimage_control_generate_one(
    generator: &dyn Generator,
    sampling_controls: &GenerationRequest,
    prompt: &str,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    conditioning: Vec<Conditioning>,
    preview: gen_core::PreviewSink,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<BespokeGeneratedOne> {
    let request = GenerationRequest {
        prompt: prompt.to_owned(),
        width,
        height,
        count: 1,
        seed: Some(seed as u64),
        steps: Some(steps),
        conditioning,
        preview,
        cancel: cancel.clone(),
        ..sampling_controls.clone()
    };
    let completed = generator
        .generate_with_execution_report(&request, on_progress)
        .map_err(|error| crate::generation_error("control generation failed", error))?;
    let pag = completed.generation.pag;
    match completed.generation.output {
        Some(GenerationOutput::Images(mut images)) => {
            let image = images.pop().ok_or_else(|| {
                WorkerError::Engine("control generator produced no image".to_owned())
            })?;
            Ok((
                image.width,
                image.height,
                image.pixels,
                completed.execution,
                pag,
            ))
        }
        _ => Err(WorkerError::Engine(
            "control generator returned non-image output".to_owned(),
        )),
    }
}

pub(super) fn zimage_control_raw_settings(
    request: &ImageRequest,
    repo: &str,
    steps: u32,
    quant_bits: Option<i64>,
    control_scale: f32,
    pose_count: usize,
) -> JsonObject {
    tier_resolver::control_raw_settings(
        request,
        repo,
        steps,
        control_scale,
        pose_count,
        tier_resolver::ControlBackend::Mlx(quant_bits),
        None,
        None,
    )
}

/// Real Z-Image strict-pose generation: one image per pose, each conditioned on a DWPose
/// skeleton rendered from the pose keypoints + locked by the Fun-Controlnet-Union branch.
/// Mirrors [`generate_stream`]'s blocking-thread + streamed-events shape (the MLX
/// generator is `!Send` + single-thread), reusing [`consume_gen_events`].
pub(super) async fn generate_zimage_control_stream(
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
    request
        .reject_active_nag("dedicated pose/control generation")
        .map_err(WorkerError::InvalidPayload)?;
    let _ = super::sampling::resolve_bespoke_pag(request)?;
    let sampling_controls = super::sampling::explicit_sampling_request(request);
    // Identity img2img-init (sc-2328 / sc-3146) — OPT-IN escape hatch, off by default. The
    // Fun-Controlnet-Union pose head denoises the pose FROM NOISE, so seeding from a reference
    // init fights the pose lock on few-step Turbo (validated marginal on 8-step Turbo; no single
    // strength holds BOTH identity and pose). It engages only when advanced.referenceStrength > 0
    // AND a referenceAssetId is present — parity with `MlxZImageAdapter._identity_init_requested`.
    // The reference is shared across the whole pose set (identity is constant; only the per-pose
    // skeleton changes). None → the pose-only tier (the validated sc-2257 default).
    let identity_init = resolve_identity_init(request, settings, project_path)?;

    let weights_dir = resolve_weights_dir(request, settings)?
        .ok_or_else(|| WorkerError::InvalidPayload("Z-Image weights not found".to_owned()))?;
    let control_weights = resolve_control_weights(request, settings)?.ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "Z-Image strict-pose control weights not found (download {}).",
            strict_control_default_repo(ZIMAGE_CONTROL_ENGINE_ID)
        ))
    })?;
    let (quant, quant_bits) = resolve_quant(request, Some(&weights_dir));
    let zimage = mlx_model("z_image_turbo")
        .ok_or_else(|| WorkerError::InvalidPayload("z-image model row missing".to_owned()))?;
    let steps = resolve_steps(request, &zimage);
    let control_scale = resolve_control_scale(request);
    let adapters = resolve_adapters(request, settings)?;
    let repo = model_repo(request, &zimage);
    // Shared strict-control driver: validate the requested ControlKind against the engine's
    // supported_kinds (z_image_turbo_control = {Pose, Canny, Depth}) and resolve an optional user-supplied
    // control-map passthrough. The current (pose-only) job sets no `controlMode`, so `kind == Pose` and the
    // skeleton preprocessor below runs exactly as before.
    let control_kind = requested_control_kind(request)?;
    validate_control_kind(ZIMAGE_CONTROL_ENGINE_ID, &control_kind)?;
    let user_control = resolve_user_control_map(request, settings, project_path)?;
    // sc-8249 source threading: for canny/depth WITHOUT a user-supplied control map, the control map is
    // auto-derived from the input image (canny edges / Depth-Anything-V2). The pose tier never needs a
    // source (the skeleton is synthetic).
    let control_source = resolve_control_source(request, settings, project_path)?;
    // Auto depth-estimator weights: provisioned only for a depth job WITHOUT a user-supplied depth map
    // (passthrough short-circuits estimation). Shared across the set; fetched once on first depth job
    // (sc-8242).
    let depth_weights_dir = if control_kind == ControlKind::Depth && user_control.is_none() {
        Some(ensure_depth_estimator_dir(api, settings, job, &request.portable_aux).await?)
    } else {
        None
    };
    let poses = execution.poses().to_vec();
    let count = poses.len();
    let raw_settings =
        zimage_control_raw_settings(request, &repo, steps, quant_bits, control_scale, count);
    // Strict pose shares one seed across the set so noise-derived attributes (hair,
    // wardrobe, lighting) stay constant while only the pose changes (Python parity).
    let seed = resolve_seed(request, 0);

    // Identity-likeness scoring (epic 4406, sc-4410): a strict-control pose set is a Character-Studio
    // pose-library job; when it carries a character identity `referenceAssetId`, score every finished
    // pose against that source identity face through the SHARED generator-agnostic seam. Resolve the
    // source identity image + asset id and stage the antelopev2 face stack (same bundle InstantID uses;
    // a no-op if cached). All non-fatal: a missing reference / staging failure → no scorer → scores
    // omitted, the set still renders. The `!Send` scorer is built ONCE inside the closure (source
    // embedded once, reused across all poses — the caching AC).
    let likeness_source = resolve_control_identity_source(request, settings, project_path);
    let face_stack_dir = stage_likeness(
        api,
        settings,
        job,
        &request.portable_aux,
        likeness_source.is_some(),
        "pose-set face-stack staging failed; likeness scores omitted",
    )
    .await;

    let prompt = request.prompt.clone();
    let (width, height) = (request.width, request.height);
    let stickwidth = crate::openpose_skeleton::body_stickwidth(width, height);
    let adapter_count = adapters.len();
    let attached_spec = attach_manifest_text_encoder(
        zimage_control_spec(weights_dir, control_weights, quant, adapters),
        ZIMAGE_CONTROL_ENGINE_ID,
        request,
        settings,
    )?;
    let spec = attached_spec.into_load_spec();
    let (cancel, rx, blocking) = start_cached_gen_stream(
        job.id.clone(),
        ZIMAGE_CONTROL_ENGINE_ID,
        adapter_count,
        spec,
        "Z-Image control load failed".to_owned(),
        move |generator, tx, cancel| {
            let identity_init = identity_init.as_ref();
            let user_control = user_control.as_ref();
            let control_source = control_source.as_ref();
            let depth_weights_dir = depth_weights_dir.as_deref();
            // Build the per-job identity-likeness scorer ONCE on the generator-worker thread (the
            // `!Send` face stack lives here); the source identity is embedded once and reused across
            // every pose (sc-4410). `None` ⇒ no identity reference / non-fatal construction failure.
            let scorer = match (&face_stack_dir, &likeness_source) {
                (Some(dir), Some((source, _))) => {
                    crate::face_likeness::build_face_likeness_scorer(dir, source)?
                }
                _ => None,
            };
            let likeness_source_ref = likeness_source.as_ref().map(|(_, id)| id.clone());
            drive_gen_items_scored(
                tx.clone(),
                poses,
                move |index, pose, preview, on_progress| {
                    let control = preprocess_control_entry(
                        &control_kind,
                        user_control,
                        Some(&pose),
                        control_source,
                        width,
                        height,
                        stickwidth,
                        depth_weights_dir,
                    )?;
                    let conditioning = build_control_conditioning(
                        control,
                        control_kind.clone(),
                        control_scale,
                        identity_init,
                    );
                    let (out_w, out_h, pixels, execution, pag) = zimage_control_generate_one(
                        generator,
                        &sampling_controls,
                        &prompt,
                        width,
                        height,
                        seed,
                        steps,
                        conditioning,
                        preview,
                        &cancel,
                        on_progress,
                    )?;
                    let mut facts = crate::JsonObject::new();
                    facts.insert(
                        "workerExecutionReport".into(),
                        serde_json::to_value(execution).map_err(WorkerError::Json)?,
                    );
                    super::lane_controls::record_pag_execution_report(&mut facts, pag.as_ref());
                    let _ = tx.blocking_send(super::stream::GenEvent::ImageFacts { index, facts });
                    // Score this finished pose against the cached source embedding (sc-4410). The strict-
                    // control lane produces the FINAL image directly (no face-restore pass), so this scores
                    // what the user sees. Image build + pixel clone paid ONLY when a scorer exists; a
                    // full-body / turned pose with no reliable frontal face → honest detected:false N/A.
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
                    Ok(Some((seed, out_w, out_h, pixels, face_likeness)))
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
        ZIMAGE_ADAPTER_LABEL,
        &raw_settings,
        count,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

/// Generate one **base** Z-Image strict-control image (sc-8251): like [`zimage_control_generate_one`]
/// but the base is the non-distilled full-CFG foundation model, so it forwards a real CFG `guidance`
/// scale + an optional negative prompt (the base `z_image_control` descriptor `supports_guidance` +
/// `supports_negative_prompt`).
#[allow(clippy::too_many_arguments)]
pub(super) fn zimage_base_control_generate_one(
    generator: &dyn Generator,
    sampling_controls: &GenerationRequest,
    prompt: &str,
    negative_prompt: Option<String>,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    guidance: f32,
    conditioning: Vec<Conditioning>,
    preview: gen_core::PreviewSink,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<BespokeGeneratedOne> {
    let request = GenerationRequest {
        prompt: prompt.to_owned(),
        negative_prompt,
        width,
        height,
        count: 1,
        seed: Some(seed as u64),
        steps: Some(steps),
        guidance: Some(guidance),
        conditioning,
        preview,
        cancel: cancel.clone(),
        ..sampling_controls.clone()
    };
    let completed = generator
        .generate_with_execution_report(&request, on_progress)
        .map_err(|error| {
            crate::generation_error("base Z-Image control generation failed", error)
        })?;
    let pag = completed.generation.pag;
    match completed.generation.output {
        Some(GenerationOutput::Images(mut images)) => {
            let image = images.pop().ok_or_else(|| {
                WorkerError::Engine("base Z-Image control generator produced no image".to_owned())
            })?;
            Ok((
                image.width,
                image.height,
                image.pixels,
                completed.execution,
                pag,
            ))
        }
        _ => Err(WorkerError::Engine(
            "base Z-Image control generator returned non-image output".to_owned(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn zimage_base_control_raw_settings(
    request: &ImageRequest,
    repo: &str,
    steps: u32,
    quant_bits: Option<i64>,
    guidance: f32,
    control_scale: f32,
    pose_count: usize,
) -> JsonObject {
    let mut raw = request.effective_advanced_wire();
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("repo".to_owned(), Value::String(repo.to_owned()));
    raw.insert("numInferenceSteps".to_owned(), json!(steps));
    // The base is the full-CFG foundation model — record the real guidance scale.
    raw.insert("guidanceScale".to_owned(), json!(guidance));
    raw.insert(
        "mlxQuantize".to_owned(),
        quant_bits.map(|bits| json!(bits)).unwrap_or(Value::Null),
    );
    raw.insert("controlScale".to_owned(), json!(control_scale));
    raw.insert("poseCount".to_owned(), json!(pose_count));
    raw.insert(
        "controlEngine".to_owned(),
        Value::String(ZIMAGE_BASE_CONTROL_ENGINE_ID.to_owned()),
    );
    raw
}

/// Real **base** Z-Image strict-control generation (sc-8251): one image per pose, each conditioned on
/// a DWPose skeleton (or — when `advanced.controlMode` is canny/depth — an auto-derived control map
/// over the threaded input image) + locked by the base Fun-Controlnet-Union branch. The base mirror of
/// [`generate_zimage_control_stream`], differing only in the engine id (`z_image_control`), the base
/// control checkpoint, and REAL CFG (`guidance` + negative prompt) — the base is undistilled. Pose
/// rendering + source threading reuse the SAME shared strict-control driver, so the pose tier is
/// byte-identical to the Turbo path.
pub(super) async fn generate_zimage_base_control_stream(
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
    request
        .reject_active_nag("dedicated pose/control generation")
        .map_err(WorkerError::InvalidPayload)?;
    let _ = super::sampling::resolve_bespoke_pag(request)?;
    let sampling_controls = super::sampling::explicit_sampling_request(request);
    // Identity img2img-init (opt-in escape hatch, off by default) — same gate as the Turbo path
    // (`advanced.referenceStrength > 0` AND a `referenceAssetId`). Shared across the whole pose set.
    let identity_init = resolve_identity_init(request, settings, project_path)?;

    let zimage = mlx_model("z_image")
        .ok_or_else(|| WorkerError::InvalidPayload("z-image base model row missing".to_owned()))?;
    let weights_dir = resolve_weights_dir(request, settings)?
        .ok_or_else(|| WorkerError::InvalidPayload("Z-Image base weights not found".to_owned()))?;
    let control_weights = resolve_base_control_weights(request, settings)?.ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "Z-Image base strict-control weights not found (download {}).",
            strict_control_default_repo(ZIMAGE_BASE_CONTROL_ENGINE_ID)
        ))
    })?;
    let (quant, quant_bits) = resolve_quant(request, Some(&weights_dir));
    let steps = resolve_steps(request, &zimage);
    let guidance = resolve_guidance(request, &zimage).unwrap_or(zimage.default_guidance());
    let negative_prompt = resolve_negative_prompt(request, &zimage);
    let control_scale = resolve_control_scale(request);
    let adapters = resolve_adapters(request, settings)?;
    let repo = model_repo(request, &zimage);
    // Shared strict-control driver: validate the requested ControlKind against the engine's
    // supported_kinds (z_image_control = {Pose, Canny, Depth}) + resolve an optional user-supplied
    // control-map passthrough. A pose job sets no `controlMode`, so `kind == Pose` (byte-identical render).
    let control_kind = requested_control_kind(request)?;
    validate_control_kind(ZIMAGE_BASE_CONTROL_ENGINE_ID, &control_kind)?;
    let user_control = resolve_user_control_map(request, settings, project_path)?;
    // sc-8251 source threading: for canny/depth WITHOUT a user-supplied control map, the control map is
    // auto-derived from the input image (canny edges / Depth-Anything-V2). The pose tier never needs a
    // source (the skeleton is synthetic).
    let control_source = resolve_control_source(request, settings, project_path)?;
    let depth_weights_dir = if control_kind == ControlKind::Depth && user_control.is_none() {
        Some(ensure_depth_estimator_dir(api, settings, job, &request.portable_aux).await?)
    } else {
        None
    };
    let poses = execution.poses().to_vec();
    let count = poses.len();
    let raw_settings = zimage_base_control_raw_settings(
        request,
        &repo,
        steps,
        quant_bits,
        guidance,
        control_scale,
        count,
    );
    // Strict control shares one seed across the set so noise-derived attributes stay constant
    // while only the per-pose skeleton changes (Python parity).
    let seed = resolve_seed(request, 0);

    // Identity-likeness scoring (epic 4406, sc-4410): the base strict-control lane is a Character-
    // Studio pose-library job just like Turbo; when it carries a character identity `referenceAssetId`,
    // score every finished pose against that source identity face through the SHARED generator-agnostic
    // seam. Resolve the source identity image + asset id and stage the antelopev2 face stack (same
    // bundle InstantID uses; a no-op if cached). All non-fatal: a missing reference / staging failure →
    // no scorer → scores omitted, the set still renders. The `!Send` scorer is built ONCE inside the
    // closure (source embedded once, reused across all poses — the caching AC). This is the base mirror
    // of the identical block in `generate_zimage_control_stream` (sc-8822 closed the copy-paste gap).
    let likeness_source = resolve_control_identity_source(request, settings, project_path);
    let face_stack_dir = stage_likeness(
        api,
        settings,
        job,
        &request.portable_aux,
        likeness_source.is_some(),
        "pose-set face-stack staging failed; likeness scores omitted",
    )
    .await;

    let prompt = request.prompt.clone();
    let (width, height) = (request.width, request.height);
    let stickwidth = crate::openpose_skeleton::body_stickwidth(width, height);
    let adapter_count = adapters.len();
    let attached_spec = attach_manifest_text_encoder(
        zimage_control_spec(weights_dir, control_weights, quant, adapters),
        ZIMAGE_BASE_CONTROL_ENGINE_ID,
        request,
        settings,
    )?;
    let spec = attached_spec.into_load_spec();
    let (cancel, rx, blocking) = start_cached_gen_stream(
        job.id.clone(),
        ZIMAGE_BASE_CONTROL_ENGINE_ID,
        adapter_count,
        spec,
        "Z-Image base control load failed".to_owned(),
        move |generator, tx, cancel| {
            let identity_init = identity_init.as_ref();
            let user_control = user_control.as_ref();
            let control_source = control_source.as_ref();
            let depth_weights_dir = depth_weights_dir.as_deref();
            let negative_prompt = negative_prompt.clone();
            // Build the per-job identity-likeness scorer ONCE on the generator-worker thread (the
            // `!Send` face stack lives here); the source identity is embedded once and reused across
            // every pose (sc-4410). `None` ⇒ no identity reference / non-fatal construction failure.
            let scorer = match (&face_stack_dir, &likeness_source) {
                (Some(dir), Some((source, _))) => {
                    crate::face_likeness::build_face_likeness_scorer(dir, source)?
                }
                _ => None,
            };
            let likeness_source_ref = likeness_source.as_ref().map(|(_, id)| id.clone());
            drive_gen_items_scored(
                tx.clone(),
                poses,
                move |index, pose, preview, on_progress| {
                    let control = preprocess_control_entry(
                        &control_kind,
                        user_control,
                        Some(&pose),
                        control_source,
                        width,
                        height,
                        stickwidth,
                        depth_weights_dir,
                    )?;
                    let conditioning = build_control_conditioning(
                        control,
                        control_kind.clone(),
                        control_scale,
                        identity_init,
                    );
                    let (out_w, out_h, pixels, execution, pag) = zimage_base_control_generate_one(
                        generator,
                        &sampling_controls,
                        &prompt,
                        negative_prompt.clone(),
                        width,
                        height,
                        seed,
                        steps,
                        guidance,
                        conditioning,
                        preview,
                        &cancel,
                        on_progress,
                    )?;
                    let mut facts = crate::JsonObject::new();
                    facts.insert(
                        "workerExecutionReport".into(),
                        serde_json::to_value(execution).map_err(WorkerError::Json)?,
                    );
                    super::lane_controls::record_pag_execution_report(&mut facts, pag.as_ref());
                    let _ = tx.blocking_send(super::stream::GenEvent::ImageFacts { index, facts });
                    // Score this finished pose against the cached source embedding (sc-4410). The strict-
                    // control lane produces the FINAL image directly (no face-restore pass), so this scores
                    // what the user sees. Image build + pixel clone paid ONLY when a scorer exists; a
                    // full-body / turned pose with no reliable frontal face → honest detected:false N/A.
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
                    Ok(Some((seed, out_w, out_h, pixels, face_likeness)))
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
        ZIMAGE_ADAPTER_LABEL,
        &raw_settings,
        count,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

// sc-8946 (F-144): the Z-Image identity gate (`zimage_identity_strength`) and its init resolver
// (`resolve_identity_init`) were line-for-line copies of the FLUX.2-dev pair. Both now share
// the single [`identity_strength`] / [`resolve_identity_init`] in base.rs — this lane calls those
// directly (see `resolve_identity_init(request, settings, project_path)` at the strict-pose streams).

/// The asset `adapter` id for Z-Image (strict-pose shares the base z-image label).
const ZIMAGE_ADAPTER_LABEL: &str = "mlx_z_image";

// ---------------------------------------------------------------------------
// Character-Studio angle set + best-effort pose tier + fit_image (macOS, sc-3030):
// the per-iteration batch orchestration on top of FLUX.2-klein edit. An angle set
// loops the 11 canonical head angles (shared seed, per-angle prompt augment); the
// best-effort pose tier pairs each pose's body skeleton with the reference as a
// `[skeleton, reference]` multi-image set; fit_image pre-fits an Image-Edit source
// to the output W×H (crop/pad/outpaint) so off-aspect edits don't stretch. Faithful
// ports of `character_studio_angles.py` + the `MlxFlux2Adapter` / `fit_image` paths.
// ---------------------------------------------------------------------------

/// The 11 canonical Character-Studio angles, in order. Re-exported from the canonical
/// [`sceneworks_core::angle_kps`] source of truth (the same table the Key Point Library serves
/// as its built-in presets — sc-4434) so the worker and the library can never drift.
pub(super) const CHARACTER_ANGLE_SET_ORDER: [&str; 11] =
    sceneworks_core::angle_kps::BUILTIN_ANGLE_SET_ORDER;

// `angle_prompt_augment` / `strip_base_prompt` / `augment_prompt_for_angle` moved to `base.rs`
// (shared by the candle InstantID angle-set lane, sc-5491); still in scope here (same module) for
// `augment_prompt_for_pose` below + the Z-Image angle routing.

/// The pose-skeleton instruction appended to the prompt for the best-effort pose tier
/// (parity with `character_studio_angles.POSE_SKELETON_PROMPT`).
pub(super) const POSE_SKELETON_PROMPT: &str =
    "matching the exact body pose shown in the OpenPose skeleton reference image";

/// Append the pose-skeleton cue to the user's base prompt (parity with
/// `augment_prompt_for_pose`).
pub(super) fn augment_prompt_for_pose(base: &str) -> String {
    let base = strip_base_prompt(base);
    if base.is_empty() {
        POSE_SKELETON_PROMPT.to_owned()
    } else {
        format!("{base}, {POSE_SKELETON_PROMPT}")
    }
}
