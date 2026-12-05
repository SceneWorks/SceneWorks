use super::admit_conditioning_overlay;
use super::conditioning::resolve_control_identity_source;
use super::conditioning::stage_likeness;
use super::events::consume_gen_events;
use super::render::compile_render_plan;
use super::render::execute_planned_or_direct_single_image;
use super::render::send_execution_and_pag_report;
use super::resolve_seed;
use super::stream::drive_gen_items_scored;
use super::stream::start_cached_gen_stream_prepared;
#[cfg(test)]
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
use super::LoadSpec;
use super::Progress;
use crate::conditioning_fit::ConditioningAdmission;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Path;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
use gen_core::generator::ExecutionIdentity;

// Shared candle (Windows/CUDA) strict-control driver (sc-8304, epic 8236). The candle siblings of the
// MLX `strict_control.rs` driver: the six bespoke non-registry candle control providers
// (FLUX.1/2, Qwen, Z-Image, Krea, Kolors) used to each carry a near-identical
// `start_gen_stream` lane that rendered a DWPose skeleton, fed it as a raw control `Image` to the
// provider, and scored the result. That scaffold — control-kind resolution + validation against the
// SAME [`STRICT_CONTROL_ENGINES`] table, pose/canny/depth/user-passthrough preprocessing via the
// cross-platform [`preprocess_control_entry`], source threading, the per-pose loop, identity-likeness
// scoring, and the `consume_gen_events` sink — is now ONE driver here. Each provider keeps only its
// genuinely-divergent bits (base/control weight resolution, its bespoke request struct + `generate`
// call, raw_settings keys, control-scale defaults, engine label) behind the [`CandleStrictControl`]
// trait.
//
// **Candle-only.** macOS keeps the MLX registry strict-control paths (driven by `strict_control.rs`
// directly); this driver is the off-Mac candle lane (`#[cfg(all(not(target_os = "macos"), feature =
// "backend-candle"))]`), a child module of the `image_jobs` module so it shares the unqualified imports.
//
// **Pose is byte-preserved (REGRESSION-CRITICAL).** A pose job sets no `advanced.controlMode`, so
// `requested_control_kind` returns [`ControlKind::Pose`] and `preprocess_control_entry` renders the
// exact same `draw_wholebody` skeleton at the same stickwidth the per-lane code did before — the
// control `Image` handed to each provider's `generate` is identical. canny / depth are purely additive
// (reached only when a future request sets `controlMode = canny | depth`), and the candle-gen control
// engines VAE-encode any RGB control image generically (no pose-only gate), so they flow without an
// engine change.

/// The genuinely per-provider half of a candle strict-control lane (`SW-7058` / `LANE-3`): produce
/// the finalized [`LoadSpec`] for the registered `ProviderRegistry` route and build each pose's
/// [`GenerationRequest`]. Everything else (control-kind resolution/validation, pose/canny/depth
/// preprocessing, pre-load `compile_render_plan`, cached `dyn Generator` acquisition, planned or
/// direct execution, identity-likeness scoring, and streaming) is handled by the shared
/// [`run_candle_strict_control`] driver.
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

    /// Actionable context attached to generator load failures for this lane.
    fn load_error_context(&self) -> &'static str;

    /// The output base dimensions for this generation: the geometry the control map (pose skeleton /
    /// canny / depth) is rendered at, and the size the provider generates.
    fn out_width(&self) -> u32;
    fn out_height(&self) -> u32;

    /// How this lane is admitted before it allocates (sc-16069).
    fn conditioning_admission(&self) -> ConditioningAdmission;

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

pub(super) type CompletedControlImage = (
    Image,
    ExecutionIdentity,
    Option<gen_core::PagExecutionReport>,
);

#[allow(clippy::too_many_arguments)]
fn generate_control_item<P: CandleStrictControl>(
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

/// The shared async preamble + per-pose streaming driver for a candle strict-control lane (sc-8304).
///
/// Mirrors the MLX `strict_control.rs` flow, adapted to the candle providers' raw-`Image` control input
/// (vs the MLX `Conditioning::Control`): resolve + validate the requested [`ControlKind`] against the
/// engine's `supported_kinds`, resolve the user-supplied control-map passthrough and the canny/depth
/// source image, provision the depth estimator only for a depth job without a passthrough, then run one
/// generation per pose — each preprocessing its control map via [`preprocess_control_entry`] (pose =
/// `draw_wholebody`; canny = `canny`; depth = the backend depth estimator) and scoring the result
/// against the optional identity reference. `raw_settings` / `pose_count` / the engine label are passed
/// through to [`consume_gen_events`] unchanged.
///
/// `provider` is the per-lane [`CandleStrictControl`] config (it holds the resolved weight paths +
/// request numerics); it is moved into the blocking thread, loaded once, and drives every pose.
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
    // allocation, rather than dying on a reactive CUDA OOM mid-render. This ONE call site covers all five
    // in-house strict-control lanes (qwen / kolors / z-image / flux2 / flux1), and `conditioning_admission`
    // is a REQUIRED trait method so a sixth cannot be added ungated.
    //
    // Placed before the depth-estimator provisioning below (a download, not an allocation) so the refusal
    // costs the user nothing. It is a weights FLOOR and never blocks a host that can hold the weights —
    // see `crate::conditioning_fit`.
    match provider.conditioning_admission() {
        crate::conditioning_fit::ConditioningAdmission::Floor(footprint) => {
            admit_conditioning_overlay(settings, &footprint).await?;
        }
        // The lane ALREADY gated itself, earlier, in its own preamble — today only Krea pose-control,
        // which runs the weights floor AND the measured `krea_control_fit` ladder there. It has to be
        // earlier: its preamble records the admitted peak with `vram_gate::note_loaded_peak`, and a
        // rejection arriving after that would leave a reclaimable high-water standing for a load that
        // never allocated. Gating again here would only re-probe the GPU and risk a second eviction.
        // See `ConditioningAdmission::GatedInPreamble`.
        crate::conditioning_fit::ConditioningAdmission::GatedInPreamble { gate } => {
            tracing::debug!(
                engine = provider.engine_label(),
                gate,
                "candle conditioning admission: already decided in this lane's preamble (it must run \
                 before its own note_loaded_peak), so the shared gate stands down (sc-16069)"
            );
        }
    }

    // Shared strict-control driver: validate the requested ControlKind against the engine's
    // supported_kinds + resolve an optional user-supplied control-map passthrough. A pose job sets no
    // `controlMode`, so `kind == Pose` and the skeleton preprocessor runs exactly as the per-lane code
    // did before (byte-identical pose path).
    let control_kind = requested_control_kind(request)?;
    validate_control_kind(provider.engine_id(), &control_kind)?;
    let user_control = resolve_user_control_map(request, settings, project_path)?;
    // Source threading: for canny/depth WITHOUT a user-supplied control map, the control map is
    // auto-derived from the input image (canny edges / Depth-Anything-V2). The pose tier never needs a
    // source (the skeleton is synthetic).
    let control_source = resolve_control_source(request, settings, project_path)?;
    // Auto depth-estimator weights: provisioned only when this is a depth job WITHOUT a user-supplied
    // depth map (the passthrough short-circuits estimation). Fetched once on the first depth job (the
    // off-Mac candle estimator, sc-8413).
    let depth_weights_dir = if control_kind == ControlKind::Depth && user_control.is_none() {
        Some(ensure_depth_estimator_dir(api, settings, job, &request.portable_aux).await?)
    } else {
        None
    };

    let poses = execution.poses().to_vec();
    let pose_count = poses.len();

    // Render the control map + generate at the provider's output dims (normally the request's W×H; a PiD
    // 2K output tier caps them — sc-10054). The provider's stored dims and these are the same value.
    let (width, height) = (provider.out_width(), provider.out_height());
    let stickwidth = crate::openpose_skeleton::body_stickwidth(width, height);
    // One shared seed across the pose set (the MLX `_generate_pose_set` convention) so noise-derived
    // attributes (hair, wardrobe, lighting) stay constant while only the pose changes. `resolve_seed`
    // returns `i64` (the asset-write tuple seed); the candle providers' request structs take `u64` (the
    // per-lane code cast the same at the `generate` call).
    let seed = resolve_seed(request, 0);

    // Identity-likeness scoring (epic 4406, sc-4410): when this candle strict-pose set carries a
    // character identity `referenceAssetId`, score every finished pose against that source identity face
    // through the SHARED generator-agnostic seam. Source decode + face-stack staging are non-fatal; the
    // `!Send` scorer is built ONCE in the load closure on the blocking thread (source embedded once,
    // reused across all poses).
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
    let likeness_source_ref = likeness_source.as_ref().map(|(_, id)| id.clone());

    let engine_id = provider.engine_id();
    let engine_label = provider.engine_label();
    let load_error_context = provider.load_error_context().to_owned();
    let load_spec = provider.load_spec();
    let adapter_count = load_spec.adapters.len();
    let plan_spec = load_spec.clone();

    let (cancel, rx, blocking) = start_cached_gen_stream_prepared(
        job.id.clone(),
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
            // Build the scorer once on the owner thread (the `!Send` face stack lives here).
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
                    let Some((out, execution, pag)) = generate_control_item(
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

#[cfg(test)]
mod report_tests {
    use super::*;
    use gen_core::generator::{CompletedGeneration, ExecutionUnavailable};
    use gen_core::{GenerationOutput, GenerationReport, ModelDescriptor, WeightsSource};

    fn unavailable(code: &str) -> ExecutionIdentity {
        ExecutionIdentity::Unavailable {
            reason: ExecutionUnavailable {
                code: code.into(),
                detail: "fixture has no model observations".into(),
                missing_facts: vec!["fixture observations".into()],
            },
        }
    }

    struct FixtureGenerator {
        descriptor: ModelDescriptor,
        output_count_override: Option<usize>,
    }

    impl FixtureGenerator {
        fn new(output_count_override: Option<usize>) -> Self {
            Self {
                descriptor: ModelDescriptor {
                    id: "fixture",
                    family: "fixture",
                    backend: "candle",
                    modality: gen_core::Modality::Image,
                    capabilities: gen_core::Capabilities::default(),
                    encoder_contract: None,
                    denoiser_output_latent_space: None,
                    required_components: &[],
                    control_kinds: None,
                },
                output_count_override,
            }
        }
    }

    impl Generator for FixtureGenerator {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }

        fn generate(
            &self,
            request: &GenerationRequest,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<GenerationOutput> {
            let seed = request.seed.unwrap_or(0);
            if let Some(count) = self.output_count_override {
                return Ok(GenerationOutput::Images(
                    (0..count)
                        .map(|_| Image {
                            width: 1,
                            height: 1,
                            pixels: vec![0; 3],
                        })
                        .collect(),
                ));
            }
            if seed == 2 {
                return Err(gen_core::Error::Msg("fixture error".into()));
            }
            if seed == 3 {
                request.cancel.cancel();
            }
            if seed == 5 {
                request.cancel.cancel();
                return Err(gen_core::Error::ProcessPoisoned("device lost".into()));
            }
            if seed == 6 {
                request.cancel.cancel();
                return Err(gen_core::Error::Msg("canceled mid-denoise".into()));
            }
            Ok(GenerationOutput::Images(vec![Image {
                width: seed as u32,
                height: 1,
                pixels: vec![0; seed as usize * 3],
            }]))
        }

        fn generate_with_execution_report(
            &self,
            request: &GenerationRequest,
            on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<CompletedGeneration> {
            let seed = request.seed.unwrap_or(0);
            let output = self.generate(request, on_progress)?;
            Ok(CompletedGeneration {
                generation: GenerationReport::from_output(output),
                execution: unavailable(&format!("attempt-{seed}")),
            })
        }
    }

    struct Fixture;

    impl CandleStrictControl for Fixture {
        fn engine_id(&self) -> &'static str {
            "fixture"
        }
        fn engine_label(&self) -> &'static str {
            "fixture"
        }
        fn load_error_context(&self) -> &'static str {
            "fixture load failed"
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
        fn load_spec(&self) -> LoadSpec {
            LoadSpec::new(WeightsSource::Dir(std::path::PathBuf::from("fixture")))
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
                prompt: "p".to_owned(),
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

    /// Codex P1 on PR #3434: a `ProcessPoisoned` that races a cancel must still fail the item
    /// with its fatal class rather than read as a clean cancel. An ordinary error under cancel
    /// stays a cancel.
    #[test]
    fn strict_control_keeps_process_poison_when_cancel_raced_it() {
        let generator = FixtureGenerator::new(None);
        let control = Image {
            width: 1,
            height: 1,
            pixels: vec![0; 3],
        };
        let preview = gen_core::PreviewSink::default();
        let poisoned = generate_control_item(
            &Fixture,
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
            matches!(poisoned, Err(WorkerError::ProcessPoisoned(ref detail)) if detail == "device lost"),
            "{poisoned:?}"
        );
        let canceled = generate_control_item(
            &Fixture,
            &generator,
            &control,
            &ControlKind::Pose,
            None,
            6,
            &CancelFlag::default(),
            &preview,
            &mut |_| {},
        );
        assert!(matches!(canceled, Ok(None)), "{canceled:?}");
    }

    #[test]
    fn strict_control_reports_follow_each_success_and_skip_error_cancel_retry() {
        let provider = Fixture;
        let generator = FixtureGenerator::new(None);
        let control = Image {
            width: 1,
            height: 1,
            pixels: vec![0; 3],
        };
        let preview = gen_core::PreviewSink::default();
        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let mut progress = |_| {};
        let first_cancel = CancelFlag::default();
        let first = generate_control_item(
            &provider,
            &generator,
            &control,
            &ControlKind::Pose,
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
        assert!(generate_control_item(
            &provider,
            &generator,
            &control,
            &ControlKind::Pose,
            None,
            2,
            &failed_cancel,
            &preview,
            &mut progress
        )
        .is_err());
        let canceled = CancelFlag::default();
        assert!(generate_control_item(
            &provider,
            &generator,
            &control,
            &ControlKind::Pose,
            None,
            3,
            &canceled,
            &preview,
            &mut progress
        )
        .unwrap()
        .is_none());

        let retry_cancel = CancelFlag::default();
        let retry = generate_control_item(
            &provider,
            &generator,
            &control,
            &ControlKind::Pose,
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

        let first_fact = rx.try_recv().unwrap();
        let retry_fact = rx.try_recv().unwrap();
        assert!(
            matches!(first_fact, GenEvent::ImageFacts { index: 0, facts } if facts["workerExecutionReport"]["reason"]["code"] == "attempt-1")
        );
        assert!(
            matches!(retry_fact, GenEvent::ImageFacts { index: 1, facts } if facts["workerExecutionReport"]["reason"]["code"] == "attempt-4")
        );
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn completed_control_image_refuses_missing_or_extra_outputs() {
        let control = Image {
            width: 1,
            height: 1,
            pixels: vec![0; 3],
        };
        let preview = gen_core::PreviewSink::default();
        for count in [0, 2] {
            let generator = FixtureGenerator::new(Some(count));
            assert!(generate_control_item(
                &Fixture,
                &generator,
                &control,
                &ControlKind::Pose,
                None,
                1,
                &CancelFlag::default(),
                &preview,
                &mut |_| {},
            )
            .is_err());
        }
    }
}
