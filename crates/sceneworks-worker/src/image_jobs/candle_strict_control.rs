use super::admit_conditioning_overlay;
use super::conditioning::resolve_control_identity_source;
use super::conditioning::stage_likeness;
use super::conditioning::PoseInput;
use super::events::consume_gen_events;
use super::render::compile_render_plan;
use super::render::execute_planned_or_direct_single_image;
use super::render::send_execution_and_pag_report;
use super::resolve_seed;
use super::stream::drive_gen_items_scored;
use super::stream::start_cached_gen_stream_prepared;
use super::stream::start_gen_stream_with_cancel;
use super::stream::GenEvent;
use super::strict_control::ensure_depth_estimator_dir;
use super::strict_control::preprocess_control_entry;
use super::strict_control::requested_control_kind;
use super::strict_control::resolve_control_source;
use super::strict_control::resolve_user_control_map;
use super::strict_control::validate_control_kind;
use super::CancelFlag;
use super::ControlKind;
use super::GenerationRequest;
use super::Generator;
use super::Image;
use super::ImagePlan;
use super::Progress;
use crate::conditioning_fit::ConditioningAdmission;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Path;
use crate::PathBuf;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
use gen_core::generator::{CompletedGeneration, ExecutionIdentity};
use gen_core::{GenerationOutput, LoadSpec};

// Shared candle (Windows/CUDA) strict-control driver (sc-8304, epic 8236). The candle siblings of the
// MLX `strict_control.rs` driver: the six candle control providers (FLUX.1/2, Qwen, Z-Image, Krea,
// Kolors) share control-kind resolution + validation against the SAME [`STRICT_CONTROL_ENGINES`]
// table, pose/canny/depth/user-passthrough preprocessing via [`preprocess_control_entry`], source
// threading, conditioning-overlay VRAM admission, the per-pose loop, identity-likeness scoring, and
// the `consume_gen_events` sink.
//
// Two execution paths are supported behind [`CandleStrictControl`] (`SW-7058`):
// 1. [`CachedCandleStrictControl`] (`KreaStrictControl`, `QwenStrictControl`): executes through the
//    registered cached `dyn Generator` + `execute_planned_or_direct_single_image` (their Candle
//    wrappers either implement `memory_strategy_contract()` or take no `MemoryRunContext`).
// 2. [`AdmittedCandleStrictControl`] (`Flux1StrictControl`, `Flux2StrictControl`,
//    `KolorsStrictControl`, `ZImageStrictControl`): admitted `LaneHooks` compatibility bridge
//    pending `inference` adding `memory_strategy_contract()` / admitted `load_with_memory_context*`
//    to those `dyn Generator` wrappers, preserving `StagedResidency`, `decode_tiling`,
//    `enter_attention_memory`, and load-time `GenerationMemory`.
//
// **Candle-only.** macOS keeps the MLX registry strict-control paths (driven by `strict_control.rs`
// directly); this driver is the off-Mac candle lane (`#[cfg(all(not(target_os = "macos"), feature =
// "backend-candle"))]`), a child module of the `image_jobs` module so it shares the unqualified imports.
//
// **Pose is byte-preserved (REGRESSION-CRITICAL).** A pose job sets no `advanced.controlMode`, so
// `requested_control_kind` returns [`ControlKind::Pose`] and `preprocess_control_entry` renders the
// exact same `draw_wholebody` skeleton at the same stickwidth the per-lane code did before.

pub(super) type CompletedControlImage = (
    Image,
    ExecutionIdentity,
    Option<gen_core::PagExecutionReport>,
);

/// Shared preamble state prepared by [`run_candle_strict_control`] before starting either the
/// cached `dyn Generator` stream or the admitted `LaneHooks` compatibility bridge stream.
pub(super) struct StrictControlStreamContext {
    pub(super) job_id: String,
    pub(super) poses: Vec<PoseInput>,
    pub(super) control_kind: ControlKind,
    pub(super) user_control: Option<Image>,
    pub(super) control_source: Option<Image>,
    pub(super) depth_weights_dir: Option<PathBuf>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) stickwidth: u32,
    pub(super) seed: i64,
    pub(super) likeness_source: Option<(Image, String)>,
    pub(super) face_stack_dir: Option<PathBuf>,
}

/// Shared contract for every candle strict-control lane (`sc-8304`, `SW-7058`).
pub(super) trait CandleStrictControl: Send + 'static {
    /// The registered `ProviderRegistry` and [`STRICT_CONTROL_ENGINES`] catalog id
    /// (`z_image_turbo_control` / `z_image_control` / `flux1_dev_control` / `flux2_dev_control` /
    /// `qwen_image_control` / `krea_2_turbo_control` / `kolors_control`).
    fn engine_id(&self) -> &'static str;

    /// The engine label recorded on assets / `raw_settings` (`candle_zimage_control` /
    /// `candle_flux1_control` / `candle_flux2_control` / `candle_qwen_control` /
    /// `candle_krea_control` / `candle_kolors_control`) — byte-preserved per the regression
    /// contract.
    fn engine_label(&self) -> &'static str;

    /// The short `start_gen_stream` / telemetry tag (`zimage_control` / `flux1_control` /
    /// `flux2_control` / `qwen_control` / `krea_control` / `kolors_control`).
    fn stream_tag(&self) -> &'static str;

    /// The output base dimensions for this generation: the geometry the control map (pose skeleton /
    /// canny / depth) is rendered at, and the size the provider generates.
    fn out_width(&self) -> u32;
    fn out_height(&self) -> u32;

    /// How this lane is admitted before it allocates (sc-16069). Deliberately required with no
    /// default body so a new strict-control lane cannot compile ungated.
    fn conditioning_admission(&self) -> ConditioningAdmission;

    /// Start the stream producer for this strict-control lane using either
    /// [`start_cached_strict_control_stream`] or [`start_admitted_strict_control_stream`].
    fn start_stream(
        self,
        ctx: StrictControlStreamContext,
    ) -> (
        CancelFlag,
        tokio::sync::mpsc::Receiver<GenEvent>,
        tokio::task::JoinHandle<WorkerResult<()>>,
    );
}

/// Strict-control lane backed by a registered cached `dyn Generator` (`KreaStrictControl`,
/// `QwenStrictControl`).
pub(super) trait CachedCandleStrictControl: CandleStrictControl {
    /// Actionable context attached to generator load failures for this lane.
    fn load_error_context(&self) -> &'static str;

    /// The finalized [`LoadSpec`] handed to `generator_cache` and `compile_render_plan`.
    fn load_spec(&self) -> LoadSpec;

    /// Optional admitted memory-strategy run context forwarded to generators that declare a
    /// `memory_strategy_contract()`.
    fn memory_context(&self) -> Option<&gen_core::MemoryRunContext> {
        None
    }

    /// Build the [`GenerationRequest`] for one preprocessed `control` map.
    ///
    /// `preview` is the job's **live** per-image [`gen_core::PreviewSink`] (epic 16948, sc-16962);
    /// implementations must bind it onto `GenerationRequest.preview`, never default it.
    fn build_request(
        &self,
        control: &Image,
        control_kind: &ControlKind,
        seed: u64,
        cancel: &CancelFlag,
        preview: &gen_core::PreviewSink,
    ) -> GenerationRequest;
}

/// Admitted `LaneHooks` compatibility bridge for bespoke Candle strict-control providers whose
/// `dyn Generator` wrapper at pinned `inference c254600cc656` omits `memory_strategy_contract()` or
/// load-time `GenerationMemory` (`Flux1StrictControl`, `Flux2StrictControl`, `KolorsStrictControl`,
/// `ZImageStrictControl`).
pub(super) trait AdmittedCandleStrictControl: CandleStrictControl {
    /// The loaded `!Send` candle control provider.
    type Model;

    /// Whether the lane compiles a pre-load [`gen_core::RenderPlan`] for each pose before `load()`
    /// opens any weights (`true` for FLUX.1-dev control).
    fn requires_preload_plan(&self) -> bool {
        false
    }

    /// Compile the pre-load [`gen_core::RenderPlan`] for one control map before `load()`.
    fn compile_one_before_load(
        &self,
        _control: &Image,
        _seed: u64,
        _cancel: &CancelFlag,
    ) -> WorkerResult<gen_core::RenderPlan> {
        Err(WorkerError::Engine(format!(
            "{}: pre-load render planning requested on an unplanned strict-control lane",
            self.engine_label()
        )))
    }

    /// Load the admitted provider on the blocking worker thread.
    fn load(&self) -> WorkerResult<Self::Model>;

    /// Generate one image from the preprocessed `control` map using the admitted provider.
    #[allow(clippy::too_many_arguments)]
    fn generate_one(
        &self,
        model: &Self::Model,
        control: &Image,
        plan: Option<&gen_core::RenderPlan>,
        seed: u64,
        cancel: &CancelFlag,
        preview: &gen_core::PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> WorkerResult<CompletedControlImage>;
}

pub(super) fn completed_control_image(
    completed: CompletedGeneration,
) -> WorkerResult<CompletedControlImage> {
    let pag = completed.generation.pag;
    match completed.generation.output {
        Some(GenerationOutput::Images(mut images)) if images.len() == 1 => {
            Ok((images.remove(0), completed.execution, pag))
        }
        _ => Err(WorkerError::Engine(
            "strict-control generator did not complete exactly one image".into(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_cached_control_item<P: CachedCandleStrictControl>(
    provider: &P,
    generator: &dyn Generator,
    control: &Image,
    control_kind: &ControlKind,
    plan: Option<&gen_core::RenderPlan>,
    seed: u64,
    cancel: &CancelFlag,
    preview: &gen_core::PreviewSink,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<Option<CompletedControlImage>> {
    if cancel.is_cancelled() {
        return Ok(None);
    }
    let mut request = provider.build_request(control, control_kind, seed, cancel, preview);
    match execute_planned_or_direct_single_image(
        generator,
        &mut request,
        plan,
        provider.memory_context(),
        provider.engine_label(),
        on_progress,
    ) {
        Ok(_) if cancel.is_cancelled() => Ok(None),
        Ok(completed) => Ok(Some(completed)),
        // A poisoned process keeps its fatal class even when cancellation raced it.
        Err(error @ WorkerError::ProcessPoisoned(_)) => Err(error),
        Err(_) if cancel.is_cancelled() => Ok(None),
        Err(error) => Err(error),
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_admitted_control_item<P: AdmittedCandleStrictControl>(
    provider: &P,
    model: &P::Model,
    control: &Image,
    plan: Option<&gen_core::RenderPlan>,
    seed: u64,
    cancel: &CancelFlag,
    preview: &gen_core::PreviewSink,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<Option<CompletedControlImage>> {
    if cancel.is_cancelled() {
        return Ok(None);
    }
    match provider.generate_one(model, control, plan, seed, cancel, preview, on_progress) {
        Ok(_) if cancel.is_cancelled() => Ok(None),
        Ok(completed) => Ok(Some(completed)),
        // A poisoned process keeps its fatal class even when cancellation raced it.
        Err(error @ WorkerError::ProcessPoisoned(_)) => Err(error),
        Err(_) if cancel.is_cancelled() => Ok(None),
        Err(error) => Err(error),
    }
}

/// The shared async preamble + per-pose streaming driver for a candle strict-control lane (sc-8304).
#[allow(clippy::too_many_arguments)]
pub(super) async fn run_candle_strict_control<P: CandleStrictControl>(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    backend: &str,
    provider: P,
    raw_settings: JsonObject,
    execution: &super::conditioning::ResolvedImageExecution,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let request = &plan.request;

    // Conditioning-overlay VRAM admission (sc-16069, epic 15448) — the FIRST thing this driver does, so a
    // host that cannot hold the base + control branch is refused with an actionable message before any
    // allocation, rather than dying on a reactive CUDA OOM mid-render. This ONE call site covers all
    // strict-control lanes, and `conditioning_admission` is a REQUIRED trait method so a new lane
    // cannot be added ungated.
    match provider.conditioning_admission() {
        crate::conditioning_fit::ConditioningAdmission::Floor(footprint) => {
            let exact_replay_pin = request.exact_replay_memory_pin();
            let overlay_bytes =
                crate::admission::image::request_overlay_bytes_for_minimum(&request.loras, None);
            let tier_key = request
                .resolved_quant_bits()
                .map(|bits| crate::payload::tier_for_bits(Some(bits), "bf16"))
                .unwrap_or("bf16");
            let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
                &request.model,
                &request.model_manifest_entry,
                "candle",
                tier_key,
                request.width,
                request.height,
                request.execution_batch(),
                1,
                overlay_bytes,
                &request.mode,
                exact_replay_pin.is_some(),
            );
            if let Some(warning) = admit_conditioning_overlay(
                settings,
                &footprint,
                cell_minimum.as_ref(),
                exact_replay_pin.as_ref(),
            )
            .await?
            {
                crate::progress::report_memory_warning(api, settings, &job.id, &warning).await;
            }
        }
        crate::conditioning_fit::ConditioningAdmission::GatedInPreamble { gate } => {
            tracing::debug!(
                engine = provider.engine_label(),
                gate,
                "candle conditioning admission: already decided in this lane's preamble (it must run \
                 before its own note_loaded_peak), so the shared gate stands down (sc-16069)"
            );
        }
    }

    let control_kind = requested_control_kind(request)?;
    validate_control_kind(provider.engine_id(), &control_kind)?;
    let user_control = resolve_user_control_map(request, settings, project_path)?;
    let control_source = resolve_control_source(request, settings, project_path)?;
    let depth_weights_dir = if control_kind == ControlKind::Depth && user_control.is_none() {
        Some(ensure_depth_estimator_dir(api, settings, job, &request.portable_aux).await?)
    } else {
        None
    };

    let poses = execution.poses().to_vec();
    let pose_count = poses.len();

    let (width, height) = (provider.out_width(), provider.out_height());
    let stickwidth = crate::openpose_skeleton::body_stickwidth(width, height);
    let seed = resolve_seed(request, 0);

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
    let engine_label = provider.engine_label();

    let (cancel, rx, blocking) = provider.start_stream(StrictControlStreamContext {
        job_id: job.id.clone(),
        poses,
        control_kind,
        user_control,
        control_source,
        depth_weights_dir,
        width,
        height,
        stickwidth,
        seed,
        likeness_source,
        face_stack_dir,
    });

    consume_gen_events(
        api,
        settings,
        job,
        plan,
        project_path,
        backend,
        engine_label,
        &raw_settings,
        pose_count,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

/// Start a strict-control stream backed by the shared `generator_cache` (`dyn Generator`) and
/// `execute_planned_or_direct_single_image`.
pub(super) fn start_cached_strict_control_stream<P: CachedCandleStrictControl>(
    provider: P,
    ctx: StrictControlStreamContext,
) -> (
    CancelFlag,
    tokio::sync::mpsc::Receiver<GenEvent>,
    tokio::task::JoinHandle<WorkerResult<()>>,
) {
    let StrictControlStreamContext {
        job_id,
        poses,
        control_kind,
        user_control,
        control_source,
        depth_weights_dir,
        width,
        height,
        stickwidth,
        seed,
        likeness_source,
        face_stack_dir,
    } = ctx;
    let engine_id = provider.engine_id();
    let load_error_context = provider.load_error_context().to_owned();
    let load_spec = provider.load_spec();
    let adapter_count = load_spec.adapters.len();
    let plan_spec = load_spec.clone();

    start_cached_gen_stream_prepared(
        job_id,
        engine_id,
        adapter_count,
        load_spec,
        load_error_context,
        move |planning_cancel| {
            let registry = crate::inference_runtime::media();
            let planned = poses
                .iter()
                .map(|pose| {
                    if planning_cancel.is_cancelled() {
                        return Err(WorkerError::Canceled(
                            "strict-control generation canceled while planning".into(),
                        ));
                    }
                    let control = preprocess_control_entry(
                        &control_kind,
                        user_control.as_ref(),
                        Some(pose),
                        control_source.as_ref(),
                        width,
                        height,
                        stickwidth,
                        depth_weights_dir.as_deref(),
                    )?;
                    let req = provider.build_request(
                        &control,
                        &control_kind,
                        seed as u64,
                        planning_cancel,
                        &gen_core::PreviewSink::default(),
                    );
                    let plan = compile_render_plan(registry, engine_id, &plan_spec, &req)?;
                    Ok((control, plan))
                })
                .collect::<WorkerResult<Vec<_>>>()?;
            if planning_cancel.is_cancelled() {
                return Err(WorkerError::Canceled(
                    "strict-control generation canceled before load".into(),
                ));
            }
            Ok((provider, planned, control_kind))
        },
        move |generator, (provider, planned, control_kind), tx, cancel| {
            let scorer = match (&face_stack_dir, &likeness_source) {
                (Some(dir), Some((source, _))) => {
                    crate::face_likeness::build_face_likeness_scorer(dir, source)?
                }
                _ => None,
            };
            let report_tx = tx.clone();
            drive_gen_items_scored(
                tx,
                planned,
                move |index, (control, render_plan), preview, on_progress| {
                    if cancel.is_cancelled() {
                        return Ok(None);
                    }
                    let Some((out, execution, pag)) = generate_cached_control_item(
                        &provider,
                        generator,
                        &control,
                        &control_kind,
                        render_plan.as_ref(),
                        seed as u64,
                        &cancel,
                        &preview,
                        on_progress,
                    )?
                    else {
                        return Ok(None);
                    };
                    if !send_execution_and_pag_report(&report_tx, index, execution, pag.as_ref())? {
                        return Ok(None);
                    }
                    let face_likeness = scorer
                        .as_ref()
                        .map(|scorer| {
                            crate::face_likeness::score_generated_image(
                                Some(scorer),
                                &Image {
                                    width: out.width,
                                    height: out.height,
                                    pixels: out.pixels.clone(),
                                },
                                likeness_source.as_ref().map(|(_, id)| id.as_str()),
                            )
                        })
                        .transpose()?
                        .flatten();
                    Ok(Some((
                        seed,
                        out.width,
                        out.height,
                        out.pixels,
                        face_likeness,
                    )))
                },
            )
        },
    )
}

/// Start a strict-control stream backed by the admitted `LaneHooks` compatibility bridge
/// (`AdmittedCandleStrictControl::load` + `generate_one`), preserving `StagedResidency`,
/// `decode_tiling`, `enter_attention_memory`, and load-time `GenerationMemory`.
pub(super) fn start_admitted_strict_control_stream<P: AdmittedCandleStrictControl>(
    provider: P,
    ctx: StrictControlStreamContext,
) -> (
    CancelFlag,
    tokio::sync::mpsc::Receiver<GenEvent>,
    tokio::task::JoinHandle<WorkerResult<()>>,
) {
    let StrictControlStreamContext {
        job_id,
        poses,
        control_kind,
        user_control,
        control_source,
        depth_weights_dir,
        width,
        height,
        stickwidth,
        seed,
        likeness_source,
        face_stack_dir,
    } = ctx;
    let engine_label = provider.engine_label();
    let stream_tag = provider.stream_tag();
    let likeness_source_ref = likeness_source.as_ref().map(|(_, id)| id.clone());

    start_gen_stream_with_cancel(
        job_id,
        stream_tag,
        0,
        move |planning_cancel| {
            // A planned lane preprocesses every control map and compiles its source-bound plan before
            // `load` opens any weights, so a request the provider refuses fails here, pre-load.
            let planned = if provider.requires_preload_plan() {
                let planned = poses
                    .iter()
                    .map(|pose| {
                        if planning_cancel.is_cancelled() {
                            return Err(WorkerError::Canceled(
                                "strict-control generation canceled while planning".into(),
                            ));
                        }
                        let control = preprocess_control_entry(
                            &control_kind,
                            user_control.as_ref(),
                            Some(pose),
                            control_source.as_ref(),
                            width,
                            height,
                            stickwidth,
                            depth_weights_dir.as_deref(),
                        )?;
                        let plan = provider.compile_one_before_load(
                            &control,
                            seed as u64,
                            planning_cancel,
                        )?;
                        Ok((control, plan))
                    })
                    .collect::<WorkerResult<Vec<_>>>()?;
                if planning_cancel.is_cancelled() {
                    return Err(WorkerError::Canceled(
                        "strict-control generation canceled before load".into(),
                    ));
                }
                Some(planned)
            } else {
                None
            };
            let model = provider.load()?;
            // Guard the loaded model BEFORE anything below can exit with `?`: a classified fault
            // then forgets it instead of running its destructor.
            let model = crate::DeviceOwned::new(model);
            let scorer = match (&face_stack_dir, &likeness_source) {
                (Some(dir), Some((source, _))) => {
                    crate::face_likeness::build_face_likeness_scorer(dir, source)?
                }
                _ => None,
            };
            Ok((
                provider,
                model,
                poses,
                planned,
                scorer,
                user_control,
                control_source,
                depth_weights_dir,
                control_kind,
            ))
        },
        move |(
            provider,
            model,
            poses,
            planned,
            scorer,
            user_control,
            control_source,
            depth_weights_dir,
            control_kind,
        ),
              tx,
              cancel| {
            let user_control = user_control.as_ref();
            let control_source = control_source.as_ref();
            let depth_weights_dir = depth_weights_dir.as_deref();
            let report_tx = tx.clone();
            drive_gen_items_scored(tx, poses, move |index, pose, preview, on_progress| {
                if cancel.is_cancelled() {
                    return Ok(None);
                }
                let unplanned_control;
                let (control, render_plan) = match planned.as_ref() {
                    Some(planned) => {
                        let (control, plan) = planned.get(index).ok_or_else(|| {
                            WorkerError::Engine(format!(
                                "{engine_label}: no pre-load render plan for pose {index}"
                            ))
                        })?;
                        (control, Some(plan))
                    }
                    None => {
                        unplanned_control = preprocess_control_entry(
                            &control_kind,
                            user_control,
                            Some(&pose),
                            control_source,
                            width,
                            height,
                            stickwidth,
                            depth_weights_dir,
                        )?;
                        (&unplanned_control, None)
                    }
                };
                let Some((out, execution, pag)) = generate_admitted_control_item(
                    &provider,
                    &model,
                    control,
                    render_plan,
                    seed as u64,
                    &cancel,
                    &preview,
                    on_progress,
                )?
                else {
                    return Ok(None);
                };
                if !send_execution_and_pag_report(&report_tx, index, execution, pag.as_ref())? {
                    return Ok(None);
                }
                let face_likeness = scorer
                    .as_ref()
                    .map(|scorer| {
                        crate::face_likeness::score_generated_image(
                            Some(scorer),
                            &Image {
                                width: out.width,
                                height: out.height,
                                pixels: out.pixels.clone(),
                            },
                            likeness_source_ref.as_deref(),
                        )
                    })
                    .transpose()?
                    .flatten();
                Ok(Some((
                    seed,
                    out.width,
                    out.height,
                    out.pixels,
                    face_likeness,
                )))
            })
        },
    )
}

#[cfg(test)]
mod report_tests {
    use super::*;
    use gen_core::generator::ExecutionUnavailable;

    fn unavailable(code: &str) -> ExecutionIdentity {
        ExecutionIdentity::Unavailable {
            reason: ExecutionUnavailable {
                code: code.into(),
                detail: "fixture has no model observations".into(),
                missing_facts: vec!["fixture observations".into()],
            },
        }
    }

    struct CachedFixture;

    impl CandleStrictControl for CachedFixture {
        fn engine_id(&self) -> &'static str {
            "fixture"
        }
        fn engine_label(&self) -> &'static str {
            "fixture"
        }
        fn stream_tag(&self) -> &'static str {
            "fixture"
        }
        fn out_width(&self) -> u32 {
            1
        }
        fn out_height(&self) -> u32 {
            1
        }
        fn conditioning_admission(&self) -> ConditioningAdmission {
            ConditioningAdmission::GatedInPreamble { gate: "fixture" }
        }
        fn start_stream(
            self,
            ctx: StrictControlStreamContext,
        ) -> (
            CancelFlag,
            tokio::sync::mpsc::Receiver<GenEvent>,
            tokio::task::JoinHandle<WorkerResult<()>>,
        ) {
            start_cached_strict_control_stream(self, ctx)
        }
    }

    impl CachedCandleStrictControl for CachedFixture {
        fn load_error_context(&self) -> &'static str {
            "fixture load failed"
        }
        fn load_spec(&self) -> LoadSpec {
            LoadSpec::new(gen_core::WeightsSource::Dir(PathBuf::from("/nonexistent")))
        }
        fn build_request(
            &self,
            control: &Image,
            control_kind: &ControlKind,
            seed: u64,
            cancel: &CancelFlag,
            preview: &gen_core::PreviewSink,
        ) -> GenerationRequest {
            GenerationRequest {
                prompt: "fixture".into(),
                width: 1,
                height: 1,
                count: 1,
                seed: Some(seed),
                conditioning: vec![gen_core::Conditioning::Control {
                    image: control.clone(),
                    kind: control_kind.clone(),
                    scale: Some(1.0),
                }],
                preview: preview.clone(),
                cancel: cancel.clone(),
                ..Default::default()
            }
        }
    }

    struct FixtureGenerator {
        descriptor: gen_core::ModelDescriptor,
    }

    impl Generator for FixtureGenerator {
        fn descriptor(&self) -> &gen_core::ModelDescriptor {
            &self.descriptor
        }
        fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }
        fn generate(
            &self,
            req: &GenerationRequest,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<GenerationOutput> {
            let seed = req.seed.unwrap_or(0);
            if seed == 2 {
                return Err(gen_core::Error::Msg("fixture error".into()));
            }
            if seed == 3 {
                req.cancel.cancel();
            }
            if seed == 5 {
                req.cancel.cancel();
                return Err(gen_core::Error::ProcessPoisoned("device lost".into()));
            }
            if seed == 6 {
                req.cancel.cancel();
                return Err(gen_core::Error::Msg("canceled mid-denoise".into()));
            }
            Ok(GenerationOutput::Images(vec![Image {
                width: seed as u32,
                height: 1,
                pixels: vec![0; seed as usize * 3],
            }]))
        }
    }

    struct AdmittedFixture;

    impl CandleStrictControl for AdmittedFixture {
        fn engine_id(&self) -> &'static str {
            "admitted_fixture"
        }
        fn engine_label(&self) -> &'static str {
            "admitted_fixture"
        }
        fn stream_tag(&self) -> &'static str {
            "admitted_fixture"
        }
        fn out_width(&self) -> u32 {
            1
        }
        fn out_height(&self) -> u32 {
            1
        }
        fn conditioning_admission(&self) -> ConditioningAdmission {
            ConditioningAdmission::GatedInPreamble { gate: "fixture" }
        }
        fn start_stream(
            self,
            ctx: StrictControlStreamContext,
        ) -> (
            CancelFlag,
            tokio::sync::mpsc::Receiver<GenEvent>,
            tokio::task::JoinHandle<WorkerResult<()>>,
        ) {
            start_admitted_strict_control_stream(self, ctx)
        }
    }

    impl AdmittedCandleStrictControl for AdmittedFixture {
        type Model = ();

        fn load(&self) -> WorkerResult<Self::Model> {
            Ok(())
        }
        fn generate_one(
            &self,
            _model: &Self::Model,
            _control: &Image,
            _plan: Option<&gen_core::RenderPlan>,
            seed: u64,
            cancel: &CancelFlag,
            preview: &gen_core::PreviewSink,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> WorkerResult<CompletedControlImage> {
            let _ = preview;
            if seed == 2 {
                return Err(WorkerError::Engine("fixture error".into()));
            }
            if seed == 3 {
                cancel.cancel();
            }
            if seed == 5 {
                cancel.cancel();
                return Err(WorkerError::ProcessPoisoned("device lost".into()));
            }
            if seed == 6 {
                cancel.cancel();
                return Err(WorkerError::Engine("canceled mid-denoise".into()));
            }
            Ok((
                Image {
                    width: seed as u32,
                    height: 1,
                    pixels: vec![0; seed as usize * 3],
                },
                unavailable(&format!("attempt-{seed}")),
                None,
            ))
        }
    }

    /// Codex P1 on PR #3434: a `ProcessPoisoned` that races a cancel must still fail the item with
    /// its fatal class rather than read as a clean cancel. An ordinary error under cancel stays a
    /// cancel. Verified on both the cached `dyn Generator` path and the admitted `LaneHooks` bridge.
    #[test]
    fn strict_control_keeps_process_poison_when_cancel_raced_it() {
        let control = Image {
            width: 1,
            height: 1,
            pixels: vec![0; 3],
        };
        let preview = gen_core::PreviewSink::default();
        let generator = FixtureGenerator {
            descriptor: gen_core::ModelDescriptor {
                id: "fixture",
                family: "fixture",
                backend: "candle",
                modality: gen_core::Modality::Image,
                capabilities: gen_core::Capabilities::default(),
                denoiser_output_latent_space: None,
                control_kinds: None,
                encoder_contract: None,
                required_components: &[],
            },
        };

        let cached_poisoned = generate_cached_control_item(
            &CachedFixture,
            &generator,
            &control,
            &ControlKind::Pose,
            None,
            5,
            &CancelFlag::default(),
            &preview,
            &mut |_| {},
        );
        assert!(
            matches!(cached_poisoned, Err(WorkerError::ProcessPoisoned(ref detail)) if detail.contains("device lost")),
            "{cached_poisoned:?}"
        );
        let cached_canceled = generate_cached_control_item(
            &CachedFixture,
            &generator,
            &control,
            &ControlKind::Pose,
            None,
            6,
            &CancelFlag::default(),
            &preview,
            &mut |_| {},
        );
        assert!(matches!(cached_canceled, Ok(None)), "{cached_canceled:?}");

        let admitted_poisoned = generate_admitted_control_item(
            &AdmittedFixture,
            &(),
            &control,
            None,
            5,
            &CancelFlag::default(),
            &preview,
            &mut |_| {},
        );
        assert!(
            matches!(admitted_poisoned, Err(WorkerError::ProcessPoisoned(ref detail)) if detail == "device lost"),
            "{admitted_poisoned:?}"
        );
        let admitted_canceled = generate_admitted_control_item(
            &AdmittedFixture,
            &(),
            &control,
            None,
            6,
            &CancelFlag::default(),
            &preview,
            &mut |_| {},
        );
        assert!(
            matches!(admitted_canceled, Ok(None)),
            "{admitted_canceled:?}"
        );
    }

    #[test]
    fn strict_control_reports_follow_each_success_and_skip_error_cancel_retry() {
        let control = Image {
            width: 1,
            height: 1,
            pixels: vec![0; 3],
        };
        let preview = gen_core::PreviewSink::default();
        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let mut progress = |_| {};

        let first_cancel = CancelFlag::default();
        let first = generate_admitted_control_item(
            &AdmittedFixture,
            &(),
            &control,
            None,
            1,
            &first_cancel,
            &preview,
            &mut progress,
        )
        .unwrap()
        .unwrap();
        assert_eq!(first.0.width, 1);
        assert!(send_execution_and_pag_report(&tx, 0, first.1, first.2.as_ref()).unwrap());

        let failed_cancel = CancelFlag::default();
        assert!(generate_admitted_control_item(
            &AdmittedFixture,
            &(),
            &control,
            None,
            2,
            &failed_cancel,
            &preview,
            &mut progress
        )
        .is_err());

        let canceled_cancel = CancelFlag::default();
        assert!(generate_admitted_control_item(
            &AdmittedFixture,
            &(),
            &control,
            None,
            3,
            &canceled_cancel,
            &preview,
            &mut progress
        )
        .unwrap()
        .is_none());

        let retry_cancel = CancelFlag::default();
        let retry = generate_admitted_control_item(
            &AdmittedFixture,
            &(),
            &control,
            None,
            4,
            &retry_cancel,
            &preview,
            &mut progress,
        )
        .unwrap()
        .unwrap();
        assert_eq!(retry.0.width, 4);
        assert!(send_execution_and_pag_report(&tx, 1, retry.1, retry.2.as_ref()).unwrap());

        let mut received = Vec::new();
        while let Ok(GenEvent::ImageFacts { index, facts }) = rx.try_recv() {
            let code = facts["workerExecutionReport"]["reason"]["code"]
                .as_str()
                .unwrap()
                .to_owned();
            received.push((index, code));
        }
        assert_eq!(
            received,
            vec![(0, "attempt-1".to_owned()), (1, "attempt-4".to_owned()),]
        );
    }
}
