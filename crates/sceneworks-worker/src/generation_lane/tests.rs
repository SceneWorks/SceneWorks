//! Non-inference unit tests for the shared [`GenerationLane`] and `StreamSupervisor`-backed
//! [`consumer::consume_stream_events`] (`SW-7057` / `LANE-1`, `LANE-3`, `LANE-4`, `PIPE-12`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use gen_core::{
    CancelFlag, Image, LoadPhase, MemoryCacheState, MemoryPhase, MemoryStrategy,
    MemoryStrategyParameters, PreviewFrame,
};
use sceneworks_core::admission::{
    AdmissionPhase, AdmissionPipeline, AdmissionRequest, AdmissionRouteFamily, AdmittedPlan,
    BudgetDomain, CandidateFeature, DomainBudget, EvidenceBasis, EvidenceCoverage, MarginPolicy,
    MemoryBudgetSnapshot, PricingPlan,
};
use sceneworks_core::contracts::{JobStatus, JobType, JsonObject, ProgressStage};
use sceneworks_core::execution_receipt::{OutputExecutionBinding, WorkerExecutionReceipt};
use sceneworks_core::job_classification::{CacheOwner, JobExecutionClass};
use serde_json::{json, Value};

use crate::admission::image::SnapshotBackendBudget;
use crate::mlx_worker_recovery::MlxWorkerRecovery;
use crate::stream_supervision::StreamControl;
use crate::{WorkerError, WorkerResult};

use super::consumer::{
    consume_stream_events, encode_output_preview_data_url, StreamConsumeOutcome,
    StreamConsumerConfig, StreamEvent,
};
use super::image_adapter::{ImageRouteContext, ImageRouteResolver};
use super::{
    AttemptAbortReason, AttemptPublisher, BoxFuture, CacheAcquisition, GenerationLane,
    GenerationOutcome, GenerationRouteTarget, GenerationStage, OutputSink, ProgressUpdate,
    RenderPlanMode, RouteResolver, SpawnedGenerationStream, StagedOutputArtifact,
    StagedOutputInput, TerminalReceipt, TypedGenerationOutput, WatchdogPolicy,
    WORKER_OWNED_PROVENANCE_KEYS,
};

struct FakeStreamControl {
    heartbeats: Arc<AtomicUsize>,
    cancel_requested: Arc<AtomicBool>,
    fail_heartbeat: bool,
}

#[test]
fn output_preview_is_bounded_display_only_rgb_or_rgba() {
    use base64::Engine as _;
    for channels in [3, 4] {
        let pixels = vec![127; 512 * 1024 * channels];
        let data_url = encode_output_preview_data_url(512, 1024, &pixels).unwrap();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data_url.strip_prefix("data:image/jpeg;base64,").unwrap())
            .unwrap();
        let preview = image::load_from_memory(&bytes).unwrap();
        assert_eq!((preview.width(), preview.height()), (128, 256));
        assert!(bytes.len() < 32 * 1024);
    }
    assert!(encode_output_preview_data_url(0, 0, &[]).is_none());
    assert!(encode_output_preview_data_url(512, 512, &[0; 16]).is_none());
    assert!(encode_output_preview_data_url(u32::MAX, u32::MAX, &[]).is_none());
}

#[tokio::test]
async fn consumer_emits_each_finished_thumbnail_without_engine_live_previews() {
    let (tx, rx) = tokio::sync::mpsc::channel(8);
    let producer = tokio::spawn(async move {
        for index in 0..4 {
            tx.send(StreamEvent::Image {
                index,
                seed: Some(index as i64),
                width: 4,
                height: 4,
                pixels: vec![index as u8 * 40; 4 * 4 * 3],
                face_likeness: None,
            })
            .await
            .unwrap();
        }
        Ok(())
    });
    let mut control = FakeStreamControl::new();
    let mut sink = FakeOutputSink::default();
    let outcome = consume_stream_events(
        StreamConsumerConfig::for_image(4, false, JsonObject::new(), None, fast_watchdog()),
        rx,
        CancelFlag::new(),
        producer,
        &mut control,
        &mut sink,
        &MlxWorkerRecovery::new(),
    )
    .await
    .unwrap();
    assert!(matches!(outcome, StreamConsumeOutcome::Completed(_)));
    let previews: Vec<_> = sink
        .progress_updates
        .iter()
        .filter_map(|update| update.preview.as_ref())
        .collect();
    assert_eq!(previews.len(), 4);
    for (index, preview) in previews.iter().enumerate() {
        assert_eq!(preview.item_index, index);
        assert_eq!((preview.current, preview.total), (1, 1));
        assert!(preview.data_url.starts_with("data:image/jpeg;base64,"));
    }
    assert_eq!(sink.asset_writes.len(), 4);
}

impl FakeStreamControl {
    fn new() -> Self {
        Self {
            heartbeats: Arc::new(AtomicUsize::new(0)),
            cancel_requested: Arc::new(AtomicBool::new(false)),
            fail_heartbeat: false,
        }
    }
}

impl StreamControl for FakeStreamControl {
    fn heartbeat(&mut self) -> BoxFuture<'_, WorkerResult<()>> {
        self.heartbeats.fetch_add(1, Ordering::SeqCst);
        let fail = self.fail_heartbeat;
        Box::pin(async move {
            if fail {
                Err(WorkerError::Engine(
                    "synthetic heartbeat failure".to_owned(),
                ))
            } else {
                Ok(())
            }
        })
    }

    fn cancel_requested(&mut self) -> BoxFuture<'_, bool> {
        let flag = self.cancel_requested.load(Ordering::SeqCst);
        Box::pin(async move { flag })
    }
}

#[derive(Default)]
struct FakeOutputSink {
    started_items: Vec<usize>,
    progress_updates: Vec<ProgressUpdate>,
    progress_ticks: usize,
    staged_inputs: Vec<StagedOutputInput>,
    asset_writes: Vec<Value>,
    cancel_detected_count: usize,
    canceled_messages: Vec<String>,
    stream_completed_steps: Option<Option<u32>>,
    fail_on_progress: bool,
    on_stage_notify: Option<Arc<tokio::sync::Notify>>,
}

impl OutputSink for FakeOutputSink {
    fn on_item_started(&mut self, index: usize) {
        self.started_items.push(index);
    }

    fn on_progress_tick(&mut self) -> BoxFuture<'_, WorkerResult<()>> {
        self.progress_ticks += 1;
        Box::pin(async { Ok(()) })
    }

    fn on_progress(&mut self, update: ProgressUpdate) -> BoxFuture<'_, WorkerResult<()>> {
        self.progress_updates.push(update);
        let fail = self.fail_on_progress;
        Box::pin(async move {
            if fail {
                Err(WorkerError::Engine("synthetic progress failure".to_owned()))
            } else {
                Ok(())
            }
        })
    }

    fn stage_output(
        &mut self,
        input: StagedOutputInput,
    ) -> BoxFuture<'_, WorkerResult<StagedOutputArtifact>> {
        let artifact = match &input {
            StagedOutputInput::ImagePixels {
                index,
                seed,
                width,
                height,
                pixels,
                raw_settings,
                execution_report,
                execution_stages,
            } => {
                let is_rgba = (*width as usize) * (*height as usize) * 4 == pixels.len();
                let mut fact = JsonObject::new();
                fact.insert("assetId".into(), json!(format!("asset-{index}")));
                fact.insert("seed".into(), json!(seed));
                fact.insert("width".into(), json!(width));
                fact.insert("height".into(), json!(height));
                fact.insert(
                    "rawAdapterSettings".into(),
                    Value::Object(raw_settings.clone()),
                );
                if let Some(report) = execution_report {
                    fact.insert("workerExecutionReport".into(), report.clone());
                }
                if let Some(stages) = execution_stages {
                    fact.insert("workerExecutionStages".into(), stages.clone());
                }
                let output = if is_rgba {
                    TypedGenerationOutput::ImagesRgba {
                        count: 1,
                        width: *width,
                        height: *height,
                    }
                } else {
                    TypedGenerationOutput::Images {
                        count: 1,
                        width: *width,
                        height: *height,
                    }
                };
                StagedOutputArtifact {
                    index: *index,
                    fact: Value::Object(fact),
                    output,
                }
            }
            StagedOutputInput::PrewrittenAsset {
                index,
                fact,
                output,
            } => StagedOutputArtifact {
                index: *index,
                fact: Value::Object(fact.clone()),
                output: output.clone(),
            },
        };
        self.staged_inputs.push(input);
        self.asset_writes.push(artifact.fact.clone());
        if let Some(notify) = &self.on_stage_notify {
            notify.notify_one();
        }
        Box::pin(async move { Ok(artifact) })
    }

    fn on_cancel_detected(&mut self) -> BoxFuture<'_, ()> {
        self.cancel_detected_count += 1;
        Box::pin(async {})
    }

    fn on_canceled(&mut self, message: &str) -> BoxFuture<'_, WorkerResult<()>> {
        self.canceled_messages.push(message.to_owned());
        Box::pin(async { Ok(()) })
    }

    fn on_stream_completed(
        &mut self,
        effective_steps: Option<u32>,
        _measured_checkpoint_facts: Option<
            &sceneworks_core::checkpoint_weight_facts::CheckpointWeightFactsV1,
        >,
        _phase_metrics: Option<(Option<u64>, Option<u64>, Option<u64>)>,
    ) -> BoxFuture<'_, ()> {
        self.stream_completed_steps = Some(effective_steps);
        Box::pin(async {})
    }

    fn asset_writes(&self) -> &[Value] {
        self.asset_writes.as_slice()
    }
}

#[derive(Default)]
struct FakeAttemptPublisher {
    attempt_id: Option<String>,
    committed: Vec<TerminalReceipt>,
    aborted: Vec<AttemptAbortReason>,
    fail_build_receipt: bool,
    fail_commit: bool,
}

impl AttemptPublisher for FakeAttemptPublisher {
    fn attempt_id(&self) -> Option<String> {
        self.attempt_id.clone()
    }

    fn build_execution_receipt<'a>(
        &'a self,
        asset_writes: &'a [Value],
    ) -> BoxFuture<'a, WorkerResult<Option<WorkerExecutionReceipt>>> {
        let count = asset_writes.len();
        let fail = self.fail_build_receipt;
        Box::pin(async move {
            if fail {
                return Err(WorkerError::Engine(
                    "synthetic receipt build failure".to_owned(),
                ));
            }
            let outputs = (0..count)
                .map(|output_index| OutputExecutionBinding {
                    output_index,
                    execution: None,
                    artifact_ids: vec![format!("asset-{output_index}")],
                    artifact_sha256: vec![format!("sha-{output_index}")],
                    stages: Vec::new(),
                })
                .collect();
            Ok(Some(WorkerExecutionReceipt {
                version: sceneworks_core::execution_receipt::EXECUTION_RECEIPT_VERSION,
                execution: json!({"state": "synthetic"}),
                outputs,
                stages: Vec::new(),
                low_res_start: None,
                chained_denoise_passes: None,
            }))
        })
    }

    fn commit_completed<'a>(
        &'a mut self,
        receipt: &'a TerminalReceipt,
    ) -> BoxFuture<'a, WorkerResult<()>> {
        if self.fail_commit {
            return Box::pin(async {
                Err(WorkerError::Engine("synthetic commit failure".to_owned()))
            });
        }
        self.committed.push(receipt.clone());
        Box::pin(async { Ok(()) })
    }

    fn on_abort<'a>(&'a mut self, reason: &'a AttemptAbortReason) -> BoxFuture<'a, ()> {
        self.aborted.push(reason.clone());
        Box::pin(async {})
    }
}

fn fast_watchdog() -> WatchdogPolicy {
    WatchdogPolicy {
        heartbeat_interval: Duration::from_millis(25),
        progress_tick_interval: None,
        cancel_poll_min_interval: Duration::from_millis(10),
        stall_timeout: None,
        load_stall_timeout: None,
        stall_grace: None,
    }
}

fn sample_preview_frame(current: u32, total: u32) -> PreviewFrame {
    PreviewFrame {
        current,
        total,
        image: Image {
            width: 4,
            height: 4,
            pixels: vec![128u8; 4 * 4 * 3],
        },
    }
}

fn sample_admitted_plan(phase: AdmissionPhase) -> AdmittedPlan {
    let gib = 1024 * 1024 * 1024u64;
    let plan = PricingPlan::single_stage(
        "image_request",
        MemoryPhase::Denoise,
        BudgetDomain::UnifiedMemory,
        4 * gib,
        EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
        EvidenceBasis::Measured,
    );
    let candidate = CandidateFeature::equivalent(
        None,
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        plan,
        "resident",
    );
    let request = AdmissionRequest::new(
        "flux1_schnell",
        "mlx",
        "q4",
        BudgetDomain::UnifiedMemory,
        vec![candidate],
    )
    .with_profile(&sceneworks_core::admission::route_admission_profile(
        AdmissionRouteFamily::MlxImageRequest,
    ));
    let budget = SnapshotBackendBudget::plan_then_run(
        "mlx",
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, 32 * gib, 0, 0, 2 * gib),
            MemoryCacheState::Cold,
        )),
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(
                BudgetDomain::UnifiedMemory,
                32 * gib,
                4 * gib,
                4 * gib,
                2 * gib,
            ),
            MemoryCacheState::Warm,
        )),
        4 * gib,
        MarginPolicy::ZERO,
    );
    let mut admitted = AdmissionPipeline::admit_plan(&request, &budget)
        .admitted()
        .cloned()
        .expect("fixture admits");
    admitted.phase = phase;
    admitted
}

#[test]
fn lane_plan_rejects_non_generation_job_types_and_snapshots_model_spec() {
    let ctx = ImageRouteContext {
        model_id: "flux_schnell".to_owned(),
        engine_id: String::new(),
        backend: "mlx".to_owned(),
        route_name: "Mlx".to_owned(),
        adapter_label: "flux_diffusers".to_owned(),
        expected_outputs: 1,
        render_plan_mode: RenderPlanMode::CompileRenderPlan,
        uses_shared_generator_cache: true,
    };
    let rejected = GenerationLane::plan(
        "job-train",
        JobType::LoraTrain,
        "flux_schnell",
        &ctx,
        &ImageRouteResolver,
        fast_watchdog(),
    )
    .expect_err("LaneHooks job must be refused by GenerationLane::plan");
    assert!(matches!(rejected, WorkerError::InvalidPayload(msg) if msg.contains("lane_hooks")));

    let planned = GenerationLane::plan(
        "job-img",
        JobType::ImageGenerate,
        "flux_schnell",
        &ctx,
        &ImageRouteResolver,
        fast_watchdog(),
    )
    .expect("ImageGenerate plans cleanly");
    assert_eq!(
        planned.classification.execution_class,
        JobExecutionClass::GenerationLane
    );
    assert_eq!(
        planned.classification.cache_owner,
        CacheOwner::SharedGeneratorCache
    );
    assert!(
        planned.model_spec.is_some(),
        "builtin flux_schnell resolves a static ModelSpec snapshot"
    );
    assert_eq!(planned.route.engine_id, "flux1_schnell");
    assert_eq!(
        planned.stages,
        vec![
            GenerationStage::PlanValidate,
            GenerationStage::ModelSpecSnapshot,
            GenerationStage::Route,
        ]
    );
}

#[test]
fn face_likeness_fact_key_matches_canonical_constant() {
    assert_eq!(crate::face_likeness::FACE_LIKENESS_FACT_KEY, "faceLikeness");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canonical_pipeline_runs_all_stages_with_render_plan_preview_and_receipt() {
    struct FixedResolver;
    impl RouteResolver<()> for FixedResolver {
        fn resolve(
            &self,
            _request: &(),
            _model_spec: Option<&'static sceneworks_core::registry::ModelSpec>,
        ) -> WorkerResult<GenerationRouteTarget> {
            Ok(GenerationRouteTarget {
                model_id: "flux_schnell".to_owned(),
                engine_id: "flux1_schnell".to_owned(),
                backend: "mlx".to_owned(),
                route_name: "Mlx".to_owned(),
                adapter_label: "flux_diffusers".to_owned(),
                expected_outputs: 1,
                render_plan_mode: RenderPlanMode::CompileRenderPlan,
                uses_shared_generator_cache: true,
            })
        }
    }

    let plan = GenerationLane::plan(
        "job-canonical",
        JobType::ImageGenerate,
        "flux_schnell",
        &(),
        &FixedResolver,
        fast_watchdog(),
    )
    .unwrap();
    let consumer_config =
        StreamConsumerConfig::for_image(1, false, JsonObject::new(), None, fast_watchdog());
    let mut control = FakeStreamControl::new();
    let mut sink = FakeOutputSink::default();
    let mut publisher = FakeAttemptPublisher {
        attempt_id: Some("attempt-42".to_owned()),
        ..Default::default()
    };
    let recovery = MlxWorkerRecovery::new();

    let outcome = GenerationLane::run_pipeline(
        plan,
        consumer_config,
        |_plan| {
            let descriptor = gen_core::ModelDescriptor {
                id: "flux1_schnell",
                family: "flux1",
                backend: "mlx",
                modality: gen_core::Modality::Image,
                capabilities: gen_core::Capabilities {
                    min_size: 256,
                    max_size: 2048,
                    ..Default::default()
                },
                denoiser_output_latent_space: Some(&gen_core::FLUX1_LATENT_SPACE),
                control_kinds: None,
                encoder_contract: None,
                required_components: &[],
            };
            let req = gen_core::GenerationRequest {
                prompt: "a fox".into(),
                width: 512,
                height: 512,
                count: 1,
                steps: Some(4),
                ..Default::default()
            };
            let rendered = gen_core::RenderPlan::base_image(
                &descriptor,
                &req,
                gen_core::render::PackedImagePass {
                    pixel_stride: 16,
                    token_width: 32,
                    sampler: "euler",
                    guidance: 0.0,
                    sigmas: vec![1.0, 0.75, 0.5, 0.25, 0.0],
                    executed_steps: 4,
                    capture_sigma: 0.0,
                },
            )
            .map_err(|err| WorkerError::Engine(err.to_string()))?;
            Ok(Some(rendered))
        },
        |_plan| Ok(Some(sample_admitted_plan(AdmissionPhase::Plan))),
        |_plan| {
            Box::pin(async {
                Ok(CacheAcquisition {
                    handle: "cached-gen-handle",
                    cache_state: MemoryCacheState::Warm,
                })
            })
        },
        |_plan, cache_state| {
            assert_eq!(cache_state, MemoryCacheState::Warm);
            Ok(Some(sample_admitted_plan(AdmissionPhase::Run)))
        },
        |_plan, handle| {
            assert_eq!(handle, "cached-gen-handle");
            let cancel = CancelFlag::new();
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            let producer = tokio::spawn(async move {
                tx.send(StreamEvent::Loading {
                    index: 0,
                    phase: LoadPhase::Renderer,
                })
                .await
                .unwrap();
                tx.send(StreamEvent::Step {
                    index: 0,
                    current: 1,
                    total: 4,
                })
                .await
                .unwrap();
                tx.send(StreamEvent::Preview {
                    index: 0,
                    frame: sample_preview_frame(2, 4),
                })
                .await
                .unwrap();
                tx.send(StreamEvent::Step {
                    index: 0,
                    current: 2,
                    total: 4,
                })
                .await
                .unwrap();
                tx.send(StreamEvent::Decoding { index: 0 }).await.unwrap();
                let mut facts = JsonObject::new();
                facts.insert(
                    "workerExecutionReport".into(),
                    json!({"route": "flux1_schnell", "steps": 4}),
                );
                tx.send(StreamEvent::ImageFacts { index: 0, facts })
                    .await
                    .unwrap();
                tx.send(StreamEvent::Warning {
                    message: "caption truncated".to_owned(),
                })
                .await
                .unwrap();
                tx.send(StreamEvent::Image {
                    index: 0,
                    seed: Some(12345),
                    width: 4,
                    height: 4,
                    pixels: vec![200u8; 4 * 4 * 3],
                    face_likeness: None,
                })
                .await
                .unwrap();
                Ok(())
            });
            Ok(SpawnedGenerationStream {
                cancel,
                rx,
                producer,
            })
        },
        &mut control,
        &mut sink,
        &mut publisher,
        &recovery,
    )
    .await
    .expect("canonical pipeline completes cleanly");

    let GenerationOutcome::Completed(receipt) = outcome else {
        panic!("expected Completed outcome");
    };
    assert_eq!(receipt.attempt_id.as_deref(), Some("attempt-42"));
    assert_eq!(
        receipt.stages,
        vec![
            GenerationStage::PlanValidate,
            GenerationStage::ModelSpecSnapshot,
            GenerationStage::Route,
            GenerationStage::CompileRenderPlan,
            GenerationStage::AdmitPlan,
            GenerationStage::AcquireCache,
            GenerationStage::AdmitRun,
            GenerationStage::ConsumeStream,
            GenerationStage::BuildReceipt,
            GenerationStage::CommitTerminal,
        ]
    );
    assert_eq!(receipt.report.effective_steps, Some(4));
    assert_eq!(
        receipt.report.outputs,
        vec![TypedGenerationOutput::Images {
            count: 1,
            width: 4,
            height: 4,
        }]
    );
    assert_eq!(receipt.warnings, vec!["caption truncated".to_owned()]);
    assert!(receipt.message.contains("Generated 1 output(s)."));
    assert!(receipt.message.contains("Warning: caption truncated"));
    assert_eq!(receipt.asset_writes.len(), 1);
    assert_eq!(
        receipt.asset_writes[0]["workerExecutionReport"]["route"],
        "flux1_schnell"
    );
    assert!(receipt.execution_receipt.is_some());
    assert_eq!(publisher.committed.len(), 1);

    // The denoise frame is replaced by a finished-image thumbnail after staging.
    let step_updates: Vec<&ProgressUpdate> = sink
        .progress_updates
        .iter()
        .filter(|u| u.slim_step)
        .collect();
    assert_eq!(step_updates.len(), 2);
    assert!(step_updates[0].preview.is_none());
    let preview = step_updates[1]
        .preview
        .as_ref()
        .expect("step 2 carries encoded live preview");
    assert_eq!(preview.item_index, 0);
    assert_eq!(preview.current, 2);
    assert_eq!(preview.total, 4);
    assert!(preview.data_url.starts_with("data:image/jpeg;base64,"));
    let finished = sink
        .progress_updates
        .last()
        .unwrap()
        .preview
        .as_ref()
        .unwrap();
    assert_eq!(finished.item_index, 0);
    assert_eq!((finished.current, finished.total), (1, 1));
    assert_ne!(finished.data_url, preview.data_url);
    assert_eq!(sink.stream_completed_steps, Some(Some(4)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn consumer_delivers_progress_heartbeat_ticks_and_handles_direct_mode() {
    struct DirectResolver;
    impl RouteResolver<()> for DirectResolver {
        fn resolve(
            &self,
            _request: &(),
            _model_spec: Option<&'static sceneworks_core::registry::ModelSpec>,
        ) -> WorkerResult<GenerationRouteTarget> {
            Ok(GenerationRouteTarget {
                model_id: "sdxl".to_owned(),
                engine_id: "sdxl".to_owned(),
                backend: "mlx".to_owned(),
                route_name: "SdxlAdvanced".to_owned(),
                adapter_label: "sdxl_diffusers".to_owned(),
                expected_outputs: 1,
                render_plan_mode: RenderPlanMode::Direct,
                uses_shared_generator_cache: true,
            })
        }
    }

    let watchdog = fast_watchdog().with_progress_tick(Duration::from_millis(15));
    let plan = GenerationLane::plan(
        "job-direct",
        JobType::ImageEdit,
        "sdxl",
        &(),
        &DirectResolver,
        watchdog,
    )
    .unwrap();
    let config = StreamConsumerConfig::for_image(1, false, JsonObject::new(), None, watchdog);
    let mut control = FakeStreamControl::new();
    let heartbeats = control.heartbeats.clone();
    let mut sink = FakeOutputSink::default();
    let mut publisher = FakeAttemptPublisher::default();
    let recovery = MlxWorkerRecovery::new();

    let outcome = GenerationLane::run_pipeline(
        plan,
        config,
        |_plan| panic!("compile_render_plan must not run on RenderPlanMode::Direct"),
        |_plan| Ok(None),
        |_plan| {
            Box::pin(async {
                Ok(CacheAcquisition {
                    handle: (),
                    cache_state: MemoryCacheState::Cold,
                })
            })
        },
        |_plan, _state| Ok(None),
        |_plan, ()| {
            let cancel = CancelFlag::new();
            let (tx, rx) = tokio::sync::mpsc::channel(8);
            let producer = tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(75)).await;
                tx.send(StreamEvent::Image {
                    index: 0,
                    seed: Some(7),
                    width: 2,
                    height: 2,
                    pixels: vec![255u8; 2 * 2 * 4],
                    face_likeness: None,
                })
                .await
                .unwrap();
                Ok(())
            });
            Ok(SpawnedGenerationStream {
                cancel,
                rx,
                producer,
            })
        },
        &mut control,
        &mut sink,
        &mut publisher,
        &recovery,
    )
    .await
    .unwrap();

    let GenerationOutcome::Completed(receipt) = outcome else {
        panic!("expected Completed");
    };
    assert!(receipt.stages.contains(&GenerationStage::DirectExecution));
    assert!(!receipt.stages.contains(&GenerationStage::CompileRenderPlan));
    assert!(
        heartbeats.load(Ordering::SeqCst) >= 2,
        "StreamSupervisor must pump heartbeats during silent load/denoise"
    );
    assert!(
        sink.progress_ticks >= 1 && receipt.report.progress_ticks == sink.progress_ticks,
        "progress ticks must flow through StreamSupervisor into OutputSink"
    );
    assert_eq!(
        receipt.report.outputs,
        vec![TypedGenerationOutput::ImagesRgba {
            count: 1,
            width: 2,
            height: 2,
        }]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn consumer_handles_mid_stream_cancellation_and_preserves_partial_assets() {
    let config =
        StreamConsumerConfig::for_image(2, false, JsonObject::new(), None, fast_watchdog());
    let mut control = FakeStreamControl::new();
    let cancel_trigger = control.cancel_requested.clone();
    let image0_staged = Arc::new(tokio::sync::Notify::new());
    let mut sink = FakeOutputSink {
        on_stage_notify: Some(image0_staged.clone()),
        ..Default::default()
    };
    let recovery = MlxWorkerRecovery::new();

    let cancel = CancelFlag::new();
    let producer_cancel = cancel.clone();
    let (tx, rx) = tokio::sync::mpsc::channel(8);
    let producer = tokio::spawn(async move {
        // First image completes normally.
        tx.send(StreamEvent::Image {
            index: 0,
            seed: Some(1),
            width: 2,
            height: 2,
            pixels: vec![10u8; 2 * 2 * 3],
            face_likeness: None,
        })
        .await
        .unwrap();
        // Wait until image 0 is deterministically staged before requesting user cancel.
        image0_staged.notified().await;
        cancel_trigger.store(true, Ordering::SeqCst);
        while !producer_cancel.is_cancelled() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // Any late event emitted during unwind must be drained without publishing.
        let _ = tx
            .send(StreamEvent::Image {
                index: 1,
                seed: Some(2),
                width: 2,
                height: 2,
                pixels: vec![20u8; 2 * 2 * 3],
                face_likeness: None,
            })
            .await;
        Ok(())
    });

    let outcome = consume_stream_events(
        config,
        rx,
        cancel.clone(),
        producer,
        &mut control,
        &mut sink,
        &recovery,
    )
    .await
    .expect("mid-stream cancel resolves cleanly to Canceled outcome");

    assert!(cancel.is_cancelled());
    assert_eq!(sink.cancel_detected_count, 1);
    assert_eq!(
        sink.canceled_messages,
        vec!["Image generation canceled by user.".to_owned()]
    );
    match outcome {
        StreamConsumeOutcome::Canceled {
            message,
            partial_asset_writes,
        } => {
            assert_eq!(message, "Image generation canceled by user.");
            assert_eq!(partial_asset_writes.len(), 1);
            assert_eq!(partial_asset_writes[0]["assetId"], "asset-0");
        }
        StreamConsumeOutcome::Completed(_) => panic!("expected Canceled outcome"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn consumer_enforces_stall_watchdog_timeout_and_joins_producer() {
    let watchdog = fast_watchdog().with_stall_timeout(Duration::from_millis(60));
    let config = StreamConsumerConfig::for_image(1, false, JsonObject::new(), None, watchdog);
    let mut control = FakeStreamControl::new();
    let mut sink = FakeOutputSink::default();
    let recovery = MlxWorkerRecovery::new();

    let cancel = CancelFlag::new();
    let producer_cancel = cancel.clone();
    let joined_flag = Arc::new(AtomicBool::new(false));
    let producer_joined = joined_flag.clone();
    let (_tx_holder, rx) = tokio::sync::mpsc::channel(4);
    let producer = tokio::spawn(async move {
        let _keep_open = _tx_holder;
        while !producer_cancel.is_cancelled() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        producer_joined.store(true, Ordering::SeqCst);
        Ok(())
    });

    let err = consume_stream_events(
        config,
        rx,
        cancel.clone(),
        producer,
        &mut control,
        &mut sink,
        &recovery,
    )
    .await
    .expect_err("stall watchdog must fail stalled producer");

    assert!(
        cancel.is_cancelled(),
        "stall watchdog must trip cancel flag"
    );
    assert!(
        joined_flag.load(Ordering::SeqCst),
        "StreamSupervisor must join producer before returning stall error"
    );
    assert!(
        matches!(err, WorkerError::Engine(ref msg) if msg.contains("stalled")),
        "expected stall error, got {err:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn continuous_window_activity_extends_watchdog_until_real_stall() {
    let gap = Duration::from_millis(40);
    let stall_limit = Duration::from_millis(60);
    let cached_sweep = Duration::from_millis(120);
    for stall in [false, true] {
        let start = tokio::time::Instant::now();
        let config = StreamConsumerConfig::for_video(
            fast_watchdog().with_stall_timeout(stall_limit),
            "Continuous video canceled.",
            None,
        );
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        let cancel = CancelFlag::new();
        let producer_cancel = cancel.clone();
        let producer = tokio::spawn(async move {
            for window in 0..5 {
                tokio::time::sleep(gap).await;
                tx.send(StreamEvent::Activity).await.unwrap();
                if window == 2 {
                    tx.send(StreamEvent::CheckpointActivity {
                        cache_read_budget: cached_sweep + gap,
                    })
                    .await
                    .unwrap();
                    tokio::time::sleep(cached_sweep).await;
                    tx.send(StreamEvent::Activity).await.unwrap();
                }
            }
            if stall {
                while !producer_cancel.is_cancelled() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            }
            Ok(())
        });
        let mut control = FakeStreamControl::new();
        let mut sink = FakeOutputSink::default();
        let result = consume_stream_events(
            config,
            rx,
            cancel.clone(),
            producer,
            &mut control,
            &mut sink,
            &MlxWorkerRecovery::new(),
        )
        .await;
        assert!(sink.progress_updates.is_empty());
        assert!(start.elapsed() >= gap * 5 + cached_sweep);
        if stall {
            assert!(start.elapsed() >= gap * 5 + cached_sweep + stall_limit);
            assert!(
                matches!(result, Err(WorkerError::Engine(ref message)) if message.contains("stalled"))
            );
            assert!(cancel.is_cancelled());
        } else {
            assert!(matches!(
                result.unwrap(),
                StreamConsumeOutcome::Completed(_)
            ));
            assert!(!cancel.is_cancelled());
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn consumer_propagates_producer_error_and_prefers_process_poisoned_on_teardown() {
    let config =
        StreamConsumerConfig::for_image(1, false, JsonObject::new(), None, fast_watchdog());
    let mut control = FakeStreamControl::new();
    let mut sink = FakeOutputSink::default();
    let recovery = MlxWorkerRecovery::new();

    // Case 1: ordinary producer error propagates verbatim.
    let cancel = CancelFlag::new();
    let (tx, rx) = tokio::sync::mpsc::channel(4);
    let producer = tokio::spawn(async move {
        tx.send(StreamEvent::Step {
            index: 0,
            current: 1,
            total: 2,
        })
        .await
        .unwrap();
        Err(WorkerError::Engine("synthetic backend failure".to_owned()))
    });
    let err = consume_stream_events(
        config.clone(),
        rx,
        cancel,
        producer,
        &mut control,
        &mut sink,
        &recovery,
    )
    .await
    .expect_err("producer error must propagate");
    assert!(matches!(err, WorkerError::Engine(ref msg) if msg == "synthetic backend failure"));

    // Case 2: progress failure racing a fatal ProcessPoisoned producer returns ProcessPoisoned.
    let mut failing_sink = FakeOutputSink {
        fail_on_progress: true,
        ..Default::default()
    };
    let cancel = CancelFlag::new();
    let producer_cancel = cancel.clone();
    let (tx, rx) = tokio::sync::mpsc::channel(1);
    let producer = tokio::spawn(async move {
        tx.send(StreamEvent::Step {
            index: 0,
            current: 1,
            total: 2,
        })
        .await
        .unwrap();
        while !producer_cancel.is_cancelled() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        Err(WorkerError::ProcessPoisoned("metal watchdog".to_owned()))
    });
    let err = consume_stream_events(
        config,
        rx,
        cancel.clone(),
        producer,
        &mut control,
        &mut failing_sink,
        &recovery,
    )
    .await
    .expect_err("fatal process fault must win over secondary progress error");
    assert!(cancel.is_cancelled());
    assert!(
        matches!(err, WorkerError::ProcessPoisoned(ref detail) if detail == "metal watchdog"),
        "expected ProcessPoisoned, got {err:?}"
    );
    assert!(failing_sink
        .progress_updates
        .iter()
        .any(|u| u.status == JobStatus::Running && u.stage == ProgressStage::Generating));
}

#[cfg(native_lane)]
#[test]
fn worker_owned_provenance_keys_match_lane_controls_and_flux3_constants() {
    for canonical in [
        crate::image_jobs::lane_controls::GENERATION_WARNINGS_KEY,
        crate::image_jobs::lane_controls::ADAPTER_APPLY_KEY,
        crate::image_jobs::lane_controls::PREFIX_KV_CACHE_KEY,
        crate::image_jobs::lane_controls::PAG_EXECUTION_REPORT_KEY,
        sceneworks_core::options::pag::PAG_REPORT_SNAKE_KEY,
        sceneworks_core::options::nag::NAG_REPORT_KEY,
        sceneworks_core::options::nag::NAG_REPORT_SNAKE_KEY,
        crate::image_jobs::flux3_references::FACT_KEY,
        "flux3Layout",
    ] {
        assert!(
            WORKER_OWNED_PROVENANCE_KEYS.contains(&canonical),
            "WORKER_OWNED_PROVENANCE_KEYS must include canonical provenance key {canonical:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn forged_client_provenance_keys_are_stripped_through_minimal_output_sink() {
    let mut forged_raw = JsonObject::new();
    for &key in WORKER_OWNED_PROVENANCE_KEYS {
        forged_raw.insert(key.to_owned(), json!({"forged": true}));
    }
    forged_raw.insert("steps".to_owned(), json!(20));

    let config = StreamConsumerConfig::for_image(2, false, forged_raw, None, fast_watchdog());
    let mut control = FakeStreamControl::new();
    // FakeOutputSink uses the default OutputSink::prepare_item_raw_settings impl.
    let mut sink = FakeOutputSink::default();
    let recovery = MlxWorkerRecovery::new();

    let cancel = CancelFlag::new();
    let (tx, rx) = tokio::sync::mpsc::channel(16);
    let producer = tokio::spawn(async move {
        // Image 0 emits no worker facts: every forged provenance key must vanish.
        tx.send(StreamEvent::Image {
            index: 0,
            seed: Some(11),
            width: 2,
            height: 2,
            pixels: vec![50u8; 2 * 2 * 3],
            face_likeness: None,
        })
        .await
        .unwrap();

        // Image 1 emits two separate trusted ImageFacts batches with warnings + prefixKvCache.
        let mut facts_a = JsonObject::new();
        facts_a.insert("generationWarnings".into(), json!(["w1"]));
        facts_a.insert(
            crate::image_jobs::PREFIX_KV_CACHE_RESULT_KEY.into(),
            json!({"selected": true, "path": "warm"}),
        );
        tx.send(StreamEvent::ImageFacts {
            index: 1,
            facts: facts_a,
        })
        .await
        .unwrap();

        let mut facts_b = JsonObject::new();
        facts_b.insert("generationWarnings".into(), json!(["w2"]));
        tx.send(StreamEvent::ImageFacts {
            index: 1,
            facts: facts_b,
        })
        .await
        .unwrap();

        tx.send(StreamEvent::Image {
            index: 1,
            seed: Some(22),
            width: 2,
            height: 2,
            pixels: vec![60u8; 2 * 2 * 3],
            face_likeness: None,
        })
        .await
        .unwrap();
        Ok(())
    });

    let outcome = consume_stream_events(
        config,
        rx,
        cancel,
        producer,
        &mut control,
        &mut sink,
        &recovery,
    )
    .await
    .expect("stream with forged provenance keys completes cleanly");
    assert!(matches!(outcome, StreamConsumeOutcome::Completed(_)));
    assert_eq!(sink.staged_inputs.len(), 2);

    let StagedOutputInput::ImagePixels {
        raw_settings: img0_raw,
        ..
    } = &sink.staged_inputs[0]
    else {
        panic!("expected ImagePixels for image 0");
    };
    assert_eq!(img0_raw.get("steps"), Some(&json!(20)));
    for &key in WORKER_OWNED_PROVENANCE_KEYS {
        assert!(
            !img0_raw.contains_key(key),
            "forged provenance key {key:?} survived into image 0 raw_settings: {img0_raw:?}"
        );
    }

    let StagedOutputInput::ImagePixels {
        raw_settings: img1_raw,
        ..
    } = &sink.staged_inputs[1]
    else {
        panic!("expected ImagePixels for image 1");
    };
    assert_eq!(img1_raw.get("steps"), Some(&json!(20)));
    assert_eq!(
        img1_raw.get("generationWarnings"),
        Some(&json!(["w1", "w2"]))
    );
    assert_eq!(
        img1_raw.get(crate::image_jobs::PREFIX_KV_CACHE_RESULT_KEY),
        Some(&json!({"selected": true, "path": "warm"}))
    );
    for &key in WORKER_OWNED_PROVENANCE_KEYS {
        if key != "generationWarnings" && key != crate::image_jobs::PREFIX_KV_CACHE_RESULT_KEY {
            assert!(
                !img1_raw.contains_key(key),
                "forged provenance key {key:?} survived into image 1 raw_settings: {img1_raw:?}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_pipeline_supports_borrowed_acquire_cache_and_invokes_on_abort_on_cancel_and_errors() {
    struct LocalBorrowContext {
        handle_tag: String,
    }
    struct DirectResolver;
    impl RouteResolver<()> for DirectResolver {
        fn resolve(
            &self,
            _request: &(),
            _model_spec: Option<&'static sceneworks_core::registry::ModelSpec>,
        ) -> WorkerResult<GenerationRouteTarget> {
            Ok(GenerationRouteTarget {
                model_id: "flux_schnell".to_owned(),
                engine_id: "flux1_schnell".to_owned(),
                backend: "mlx".to_owned(),
                route_name: "Mlx".to_owned(),
                adapter_label: "flux_diffusers".to_owned(),
                expected_outputs: 1,
                render_plan_mode: RenderPlanMode::Direct,
                uses_shared_generator_cache: true,
            })
        }
    }

    let make_plan = |job_id: &str| {
        GenerationLane::plan(
            job_id,
            JobType::ImageGenerate,
            "flux_schnell",
            &(),
            &DirectResolver,
            fast_watchdog(),
        )
        .unwrap()
    };
    let make_ok_stream = || {
        let cancel = CancelFlag::new();
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        let producer = tokio::spawn(async move {
            tx.send(StreamEvent::Image {
                index: 0,
                seed: Some(1),
                width: 2,
                height: 2,
                pixels: vec![1u8; 2 * 2 * 3],
                face_likeness: None,
            })
            .await
            .unwrap();
            Ok(())
        });
        Ok(SpawnedGenerationStream {
            cancel,
            rx,
            producer,
        })
    };

    let local_ctx = LocalBorrowContext {
        handle_tag: "borrowed-local-handle".to_owned(),
    };
    let local_ref: &LocalBorrowContext = &local_ctx;
    let recovery = MlxWorkerRecovery::new();

    // 1. Clean run with non-'static borrowed reference in acquire_cache must NOT invoke on_abort.
    {
        let mut control = FakeStreamControl::new();
        let mut sink = FakeOutputSink::default();
        let mut publisher = FakeAttemptPublisher::default();
        let config =
            StreamConsumerConfig::for_image(1, false, JsonObject::new(), None, fast_watchdog());
        let outcome = GenerationLane::run_pipeline(
            make_plan("job-borrowed-ok"),
            config,
            |_plan| Ok(None),
            |_plan| Ok(None),
            move |_plan| {
                Box::pin(async move {
                    tokio::task::yield_now().await;
                    Ok(CacheAcquisition {
                        handle: local_ref.handle_tag.as_str(),
                        cache_state: MemoryCacheState::Warm,
                    })
                })
            },
            |_plan, _| Ok(None),
            |_plan, handle| {
                assert_eq!(handle, "borrowed-local-handle");
                make_ok_stream()
            },
            &mut control,
            &mut sink,
            &mut publisher,
            &recovery,
        )
        .await
        .expect("borrowed acquire_cache completes cleanly");
        assert!(matches!(outcome, GenerationOutcome::Completed(_)));
        assert!(
            publisher.aborted.is_empty(),
            "completed run must not trigger on_abort"
        );
    }

    // 2. Canceled run must invoke on_abort(AttemptAbortReason::Canceled).
    {
        let mut control = FakeStreamControl::new();
        control.cancel_requested.store(true, Ordering::SeqCst);
        let mut sink = FakeOutputSink::default();
        let mut publisher = FakeAttemptPublisher::default();
        let config =
            StreamConsumerConfig::for_image(1, false, JsonObject::new(), None, fast_watchdog());
        let outcome = GenerationLane::run_pipeline(
            make_plan("job-cancel"),
            config,
            |_plan| Ok(None),
            |_plan| Ok(None),
            move |_plan| {
                Box::pin(async move {
                    Ok(CacheAcquisition {
                        handle: local_ref.handle_tag.as_str(),
                        cache_state: MemoryCacheState::Warm,
                    })
                })
            },
            |_plan, _| Ok(None),
            |_plan, _| {
                let cancel = CancelFlag::new();
                let producer_cancel = cancel.clone();
                let (_tx, rx) = tokio::sync::mpsc::channel(4);
                let producer = tokio::spawn(async move {
                    let _keep = _tx;
                    while !producer_cancel.is_cancelled() {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    Ok(())
                });
                Ok(SpawnedGenerationStream {
                    cancel,
                    rx,
                    producer,
                })
            },
            &mut control,
            &mut sink,
            &mut publisher,
            &recovery,
        )
        .await
        .expect("canceled run returns Canceled outcome");
        assert!(matches!(outcome, GenerationOutcome::Canceled { .. }));
        assert_eq!(
            publisher.aborted,
            vec![AttemptAbortReason::Canceled {
                message: "Image generation canceled by user.".to_owned()
            }]
        );
    }

    // 3. Error in admit_run invokes on_abort(Failed).
    {
        let mut control = FakeStreamControl::new();
        let mut sink = FakeOutputSink::default();
        let mut publisher = FakeAttemptPublisher::default();
        let config =
            StreamConsumerConfig::for_image(1, false, JsonObject::new(), None, fast_watchdog());
        let err = GenerationLane::run_pipeline(
            make_plan("job-err-admit-run"),
            config,
            |_plan| Ok(None),
            |_plan| Ok(None),
            |_plan| {
                Box::pin(async {
                    Ok(CacheAcquisition {
                        handle: (),
                        cache_state: MemoryCacheState::Warm,
                    })
                })
            },
            |_plan, _| Err(WorkerError::Engine("admit_run refused".to_owned())),
            |_plan, _| unreachable!(),
            &mut control,
            &mut sink,
            &mut publisher,
            &recovery,
        )
        .await
        .expect_err("admit_run error propagates");
        assert!(err.to_string().contains("admit_run refused"));
        assert_eq!(publisher.aborted.len(), 1);
        assert!(matches!(
            &publisher.aborted[0],
            AttemptAbortReason::Failed { error } if error.contains("admit_run refused")
        ));
    }

    // 4. Error in spawn_stream invokes on_abort(Failed).
    {
        let mut control = FakeStreamControl::new();
        let mut sink = FakeOutputSink::default();
        let mut publisher = FakeAttemptPublisher::default();
        let config =
            StreamConsumerConfig::for_image(1, false, JsonObject::new(), None, fast_watchdog());
        let err = GenerationLane::run_pipeline(
            make_plan("job-err-spawn"),
            config,
            |_plan| Ok(None),
            |_plan| Ok(None),
            |_plan| {
                Box::pin(async {
                    Ok(CacheAcquisition {
                        handle: (),
                        cache_state: MemoryCacheState::Warm,
                    })
                })
            },
            |_plan, _| Ok(None),
            |_plan, _| Err(WorkerError::Engine("spawn_stream boom".to_owned())),
            &mut control,
            &mut sink,
            &mut publisher,
            &recovery,
        )
        .await
        .expect_err("spawn_stream error propagates");
        assert!(err.to_string().contains("spawn_stream boom"));
        assert_eq!(publisher.aborted.len(), 1);
        assert!(matches!(
            &publisher.aborted[0],
            AttemptAbortReason::Failed { error } if error.contains("spawn_stream boom")
        ));
    }

    // 5. Error in consume_stream_events invokes on_abort(Failed).
    {
        let mut control = FakeStreamControl::new();
        let mut sink = FakeOutputSink::default();
        let mut publisher = FakeAttemptPublisher::default();
        let config =
            StreamConsumerConfig::for_image(1, false, JsonObject::new(), None, fast_watchdog());
        let err = GenerationLane::run_pipeline(
            make_plan("job-err-consume"),
            config,
            |_plan| Ok(None),
            |_plan| Ok(None),
            |_plan| {
                Box::pin(async {
                    Ok(CacheAcquisition {
                        handle: (),
                        cache_state: MemoryCacheState::Warm,
                    })
                })
            },
            |_plan, _| Ok(None),
            |_plan, _| {
                let cancel = CancelFlag::new();
                let (_tx, rx) = tokio::sync::mpsc::channel(4);
                let producer = tokio::spawn(async move {
                    Err(WorkerError::Engine("producer exploded".to_owned()))
                });
                Ok(SpawnedGenerationStream {
                    cancel,
                    rx,
                    producer,
                })
            },
            &mut control,
            &mut sink,
            &mut publisher,
            &recovery,
        )
        .await
        .expect_err("consumer error propagates");
        assert!(err.to_string().contains("producer exploded"));
        assert_eq!(publisher.aborted.len(), 1);
        assert!(matches!(
            &publisher.aborted[0],
            AttemptAbortReason::Failed { error } if error.contains("producer exploded")
        ));
    }

    // 6. Error in build_execution_receipt invokes on_abort(Failed).
    {
        let mut control = FakeStreamControl::new();
        let mut sink = FakeOutputSink::default();
        let mut publisher = FakeAttemptPublisher {
            fail_build_receipt: true,
            ..Default::default()
        };
        let config =
            StreamConsumerConfig::for_image(1, false, JsonObject::new(), None, fast_watchdog());
        let err = GenerationLane::run_pipeline(
            make_plan("job-err-receipt"),
            config,
            |_plan| Ok(None),
            |_plan| Ok(None),
            |_plan| {
                Box::pin(async {
                    Ok(CacheAcquisition {
                        handle: (),
                        cache_state: MemoryCacheState::Warm,
                    })
                })
            },
            |_plan, _| Ok(None),
            |_plan, _| make_ok_stream(),
            &mut control,
            &mut sink,
            &mut publisher,
            &recovery,
        )
        .await
        .expect_err("receipt error propagates");
        assert!(err.to_string().contains("synthetic receipt build failure"));
        assert_eq!(publisher.aborted.len(), 1);
        assert!(matches!(
            &publisher.aborted[0],
            AttemptAbortReason::Failed { error } if error.contains("synthetic receipt build failure")
        ));
    }

    // 7. Error in commit_completed invokes on_abort(Failed).
    {
        let mut control = FakeStreamControl::new();
        let mut sink = FakeOutputSink::default();
        let mut publisher = FakeAttemptPublisher {
            fail_commit: true,
            ..Default::default()
        };
        let config =
            StreamConsumerConfig::for_image(1, false, JsonObject::new(), None, fast_watchdog());
        let err = GenerationLane::run_pipeline(
            make_plan("job-err-commit"),
            config,
            |_plan| Ok(None),
            |_plan| Ok(None),
            |_plan| {
                Box::pin(async {
                    Ok(CacheAcquisition {
                        handle: (),
                        cache_state: MemoryCacheState::Warm,
                    })
                })
            },
            |_plan, _| Ok(None),
            |_plan, _| make_ok_stream(),
            &mut control,
            &mut sink,
            &mut publisher,
            &recovery,
        )
        .await
        .expect_err("commit error propagates");
        assert!(err.to_string().contains("synthetic commit failure"));
        assert_eq!(publisher.aborted.len(), 1);
        assert!(matches!(
            &publisher.aborted[0],
            AttemptAbortReason::Failed { error } if error.contains("synthetic commit failure")
        ));
    }
}

// ===========================================================================
// SW-7062 (APP-6): LANE-2 data-driven resolvers, B2 conditional stages,
// PIPE-16 chunked output, and M11 / LANE-4 multi-artifact & video fault injection
// ===========================================================================

#[test]
fn sw7062_lane2_video_route_resolver_resolves_new_registered_provider_without_switch_edits() {
    use super::modality_resolvers::{
        DataDrivenVideoRouteResolver, VideoRouteClass, VideoRouteResolutionInput,
    };
    use gen_core::{
        Capabilities, Generator, LoadSpec, Modality, ModelDescriptor, ModelRegistration,
        ProviderRegistryBuilder,
    };

    fn dummy_load(_spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
        Err(gen_core::Error::Unsupported("tier 0 mock".into()))
    }
    fn synthetic_video_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "synthetic_future_video_v2",
            family: "future-video",
            backend: "mlx",
            modality: Modality::Video,
            capabilities: Capabilities::default(),
            encoder_contract: None,
            denoiser_output_latent_space: None,
            required_components: &[],
            control_kinds: None,
        }
    }
    fn synthetic_image_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "synthetic_image_only",
            family: "image-only",
            backend: "mlx",
            modality: Modality::Image,
            capabilities: Capabilities::default(),
            encoder_contract: None,
            denoiser_output_latent_space: None,
            required_components: &[],
            control_kinds: None,
        }
    }

    let registry = ProviderRegistryBuilder::new()
        .register_generator(ModelRegistration {
            descriptor: synthetic_video_descriptor,
            load: dummy_load,
            footprint: None,
        })
        .register_generator(ModelRegistration {
            descriptor: synthetic_image_descriptor,
            load: dummy_load,
            footprint: None,
        })
        .build()
        .expect("build synthetic registry");

    let resolver = DataDrivenVideoRouteResolver::with_registry(&registry);

    // 1. A newly registered video provider resolves purely from ProviderRegistry data with zero
    //    worker switch-case additions.
    let input = VideoRouteResolutionInput::for_class(
        "synthetic_future_video_v2",
        "mlx",
        "text_to_video",
        VideoRouteClass::Standard,
    );
    let plan = GenerationLane::plan(
        "job-sw7062-vid-new",
        JobType::VideoGenerate,
        "synthetic_future_video_v2",
        &input,
        &resolver,
        fast_watchdog(),
    )
    .expect("new registered video provider resolves data-driven");
    assert_eq!(plan.route.engine_id, "synthetic_future_video_v2");
    assert_eq!(plan.route.adapter_label, "mlx_future_video");
    assert_eq!(
        plan.route.route_name,
        "RegistryVideo(synthetic_future_video_v2)"
    );
    assert!(plan.route.uses_shared_generator_cache);
    assert_eq!(
        plan.classification.execution_class,
        JobExecutionClass::GenerationLane
    );

    // 2. Modality guard refuses non-video provider registered under a video request.
    let wrong_modality = VideoRouteResolutionInput::for_class(
        "synthetic_image_only",
        "mlx",
        "text_to_video",
        VideoRouteClass::Standard,
    );
    let err = GenerationLane::plan(
        "job-sw7062-vid-wrong-modality",
        JobType::VideoGenerate,
        "synthetic_image_only",
        &wrong_modality,
        &resolver,
        fast_watchdog(),
    )
    .expect_err("non-video provider must be refused by video resolver");
    assert!(
        err.to_string().contains("expected Video"),
        "unexpected error: {err}"
    );

    // 3. VideoUpscale, ExtendOrBridge, ReplacePerson, and Refusal resolve cleanly.
    let upscale_input = VideoRouteResolutionInput::for_class(
        "seedvr2_3b",
        "mlx",
        "video_upscale",
        VideoRouteClass::VideoUpscale,
    );
    let upscale_plan = GenerationLane::plan(
        "job-sw7062-vid-upscale",
        JobType::VideoUpscale,
        "seedvr2_3b",
        &upscale_input,
        &resolver,
        fast_watchdog(),
    )
    .expect("video upscale resolves");
    assert_eq!(upscale_plan.route.engine_id, "seedvr2_3b");
    assert_eq!(upscale_plan.route.route_name, "VideoUpscale(seedvr2_3b)");

    let mut refused = VideoRouteResolutionInput::for_class(
        "minimax_h3",
        "candle",
        "text_to_video",
        VideoRouteClass::Refusal,
    );
    refused.refusal_reason = Some("macOS-only model".into());
    let refusal_err = GenerationLane::plan(
        "job-sw7062-vid-refused",
        JobType::VideoGenerate,
        "minimax_h3",
        &refused,
        &resolver,
        fast_watchdog(),
    )
    .expect_err("explicit refusal must error");
    assert!(refusal_err.to_string().contains("macOS-only model"));
}

#[test]
fn sw7062_lane2_sensenova_and_upscale_resolvers_plan_through_generation_lane() {
    use super::modality_resolvers::{
        DataDrivenSenseNovaRouteResolver, DataDrivenUpscaleRouteResolver, SenseNovaRouteKind,
        SenseNovaRouteResolutionInput, UpscaleEngineClass, UpscaleRouteResolutionInput,
    };
    use gen_core::ProviderRegistryBuilder;

    let registry = ProviderRegistryBuilder::new().build().unwrap();
    let sn_resolver = DataDrivenSenseNovaRouteResolver::with_registry(&registry);

    let vqa_plan = GenerationLane::plan(
        "job-sw7062-vqa",
        JobType::ImageVqa,
        "sensenova_u1_8b_infographic_v3",
        &SenseNovaRouteResolutionInput {
            model_id: "sensenova_u1_8b_infographic_v3".into(),
            backend: "mlx".into(),
            kind: SenseNovaRouteKind::Vqa,
            max_images: 0,
            adapter_label: "mlx_sensenova_vqa".into(),
        },
        &sn_resolver,
        fast_watchdog(),
    )
    .expect("VQA plans through GenerationLane");
    assert_eq!(vqa_plan.route.expected_outputs, 1);
    assert!(!vqa_plan.route.uses_shared_generator_cache);
    assert_eq!(vqa_plan.classification.cache_owner, CacheOwner::LaneManaged);

    let interleave_plan = GenerationLane::plan(
        "job-sw7062-interleave",
        JobType::ImageInterleave,
        "sensenova_u1_8b_infographic_v3",
        &SenseNovaRouteResolutionInput {
            model_id: "sensenova_u1_8b_infographic_v3".into(),
            backend: "mlx".into(),
            kind: SenseNovaRouteKind::Interleave,
            max_images: 4,
            adapter_label: "mlx_sensenova_interleave".into(),
        },
        &sn_resolver,
        fast_watchdog(),
    )
    .expect("Interleave plans through GenerationLane");
    assert_eq!(interleave_plan.route.expected_outputs, 5);
    assert!(!interleave_plan.route.uses_shared_generator_cache);
    assert_eq!(
        interleave_plan.classification.cache_owner,
        CacheOwner::LaneManaged
    );

    let up_resolver = DataDrivenUpscaleRouteResolver::with_registry(&registry);
    for (engine_class, expected_engine) in [
        (UpscaleEngineClass::RealEsrgan, "real-esrgan"),
        (UpscaleEngineClass::SeedVr2Image, "seedvr2"),
        (UpscaleEngineClass::IrisRestore, "iris_face_restore"),
        (UpscaleEngineClass::KandinskyImageSr, "kandinsky_imagesr_2"),
    ] {
        let up_plan = GenerationLane::plan(
            "job-sw7062-upscale",
            JobType::ImageUpscale,
            expected_engine,
            &UpscaleRouteResolutionInput {
                model_id: expected_engine.into(),
                backend: "mlx".into(),
                engine_class,
            },
            &up_resolver,
            fast_watchdog(),
        )
        .expect("upscale/restore plans through GenerationLane");
        assert_eq!(
            up_plan.classification.execution_class,
            JobExecutionClass::GenerationLane
        );
        assert_eq!(up_plan.route.expected_outputs, 1);
    }
}

/// Tier-0 weights-free mock [`gen_core::render::conditional::ConditionalExecutor`] exercising the
/// real `gen_core::render::conditional::run_conditional` state machine for B2 (`PLAN §6.10`).
struct MockConditionalInterleaveExecutor {
    shape: gen_core::render::conditional::PrefillModelShape,
    prefill_tokens: [u32; 3],
    rollouts: std::collections::VecDeque<gen_core::render::conditional::TextRollout>,
    feedback_log: Arc<std::sync::Mutex<Vec<u32>>>,
    cancel_on_image_step: Option<(u32, u32, CancelFlag)>,
    caches_dropped: Arc<AtomicUsize>,
}

struct TrackedCache(Arc<AtomicUsize>);
impl Drop for TrackedCache {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

impl gen_core::render::conditional::ConditionalExecutor for MockConditionalInterleaveExecutor {
    type Cache = TrackedCache;
    type Context = ();
    type Image = u32;

    fn source_images(
        &self,
    ) -> gen_core::Result<Vec<gen_core::render::conditional::SourceImageGeometry>> {
        Ok(Vec::new())
    }

    fn prefill_model_shape(
        &self,
    ) -> gen_core::Result<gen_core::render::conditional::PrefillModelShape> {
        Ok(self.shape)
    }

    fn prefill_token_counts(&self) -> gen_core::Result<[u32; 3]> {
        Ok(self.prefill_tokens)
    }

    fn prefill(
        &mut self,
        _plan: &gen_core::render::conditional::ConditionalPlan,
    ) -> gen_core::Result<(Self::Context, [Self::Cache; 3])> {
        Ok((
            (),
            [
                TrackedCache(self.caches_dropped.clone()),
                TrackedCache(self.caches_dropped.clone()),
                TrackedCache(self.caches_dropped.clone()),
            ],
        ))
    }

    fn rollout(
        &mut self,
        _context: &mut Self::Context,
        _caches: &mut [Self::Cache; 3],
        _granted_draws: u32,
    ) -> gen_core::Result<gen_core::render::conditional::TextRollout> {
        Ok(self
            .rollouts
            .pop_front()
            .unwrap_or(gen_core::render::conditional::TextRollout {
                text: String::new(),
                emitted: 0,
                stop: gen_core::render::conditional::RolloutStop::End,
            }))
    }

    fn denoise_step(
        &mut self,
        _context: &mut Self::Context,
        _caches: &mut [Self::Cache; 3],
        image: u32,
        step: u32,
    ) -> gen_core::Result<()> {
        if let Some((target_img, target_step, ref flag)) = self.cancel_on_image_step {
            if image == target_img && step == target_step {
                flag.cancel();
            }
        }
        Ok(())
    }

    fn finish_image(&mut self, _context: &mut Self::Context, image: u32) -> gen_core::Result<u32> {
        Ok(image)
    }

    fn feedback(
        &mut self,
        _context: &mut Self::Context,
        _caches: &mut [Self::Cache; 3],
        image: u32,
        output: &Self::Image,
    ) -> gen_core::Result<()> {
        assert_eq!(image, *output);
        self.feedback_log.lock().unwrap().push(image);
        Ok(())
    }

    fn image_placeholder(&self) -> &'static str {
        "<image>"
    }
}

fn compile_b2_test_plan(
    max_images: usize,
    steps_per_image: usize,
) -> (
    gen_core::render::conditional::PrefillModelShape,
    [u32; 3],
    gen_core::render::conditional::ConditionalInput,
    gen_core::render::conditional::ConditionalPlan,
) {
    let shape = gen_core::render::conditional::PrefillModelShape {
        hidden_width: 64,
        intermediate_width: 128,
        vision_hidden_width: 64,
        source_patch_size: 16,
        source_merge_size: 2,
        attention_heads: 4,
        kv_heads: 2,
        head_dim: 16,
        layers: 2,
        vocab_size: 1024,
    };
    let prefill_tokens = [16, 8, 8];
    let (input, plan) =
        gen_core::render::conditional::ConditionalPlan::compile_sensenova_interleave(
            "sensenova_u1_8b",
            "Tier 0 conditional test prompt",
            42,
            64,
            64,
            Vec::new(),
            prefill_tokens,
            shape,
            64,
            max_images,
            steps_per_image,
            1024,
            shape.cache_token_bytes_bound(),
            None,
        )
        .expect("compile conditional plan");
    (shape, prefill_tokens, input, plan)
}

#[tokio::test]
async fn sw7062_b2_conditional_zero_image_text_completion_preserves_zero_diffusion_and_staging() {
    use gen_core::render::conditional::{
        run_conditional, RealizedStage, RolloutStop, TerminalReason, TextRollout,
    };

    let (shape, prefill_tokens, input, plan) = compile_b2_test_plan(3, 4);
    let feedback_log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let caches_dropped = Arc::new(AtomicUsize::new(0));
    let mut executor = MockConditionalInterleaveExecutor {
        shape,
        prefill_tokens,
        rollouts: std::collections::VecDeque::from([TextRollout {
            text: "Pure text document with no illustrations.".into(),
            emitted: 6,
            stop: RolloutStop::End,
        }]),
        feedback_log: feedback_log.clone(),
        cancel_on_image_step: None,
        caches_dropped: caches_dropped.clone(),
    };

    let cancel = CancelFlag::new();
    let cancel_task = cancel.clone();
    let (tx, rx) = tokio::sync::mpsc::channel(32);
    let output_slot = Arc::new(std::sync::Mutex::new(None));
    let slot_task = output_slot.clone();

    let producer = tokio::spawn(async move {
        let out = run_conditional(
            &plan,
            &input,
            &cancel_task,
            &mut executor,
            &mut |progress| match progress {
                gen_core::Progress::Step { current, total } => {
                    let _ = tx.try_send(StreamEvent::Step {
                        index: 0,
                        current,
                        total,
                    });
                }
                gen_core::Progress::Decoding => {
                    let _ = tx.try_send(StreamEvent::Decoding { index: 0 });
                }
                _ => {}
            },
        )
        .map_err(|e| WorkerError::Engine(e.to_string()))?;
        *slot_task.lock().unwrap() = Some(out);
        Ok(())
    });

    let mut control = FakeStreamControl::new();
    let mut sink = FakeOutputSink::default();
    let recovery = MlxWorkerRecovery::new();
    let outcome = consume_stream_events(
        StreamConsumerConfig::for_interleave(fast_watchdog(), "Interleaved canceled."),
        rx,
        cancel,
        producer,
        &mut control,
        &mut sink,
        &recovery,
    )
    .await
    .expect("zero-image interleave succeeds");

    let StreamConsumeOutcome::Completed(report) = outcome else {
        panic!("expected Completed outcome");
    };
    let cond = output_slot
        .lock()
        .unwrap()
        .take()
        .expect("conditional output");
    assert_eq!(cond.images.len(), 0);
    assert_eq!(cond.receipt.images, 0);
    assert_eq!(cond.receipt.actual_outer_steps, 0);
    assert_eq!(cond.receipt.reported_final_steps, None);
    assert_eq!(cond.receipt.terminal, TerminalReason::EndToken);
    assert!(feedback_log.lock().unwrap().is_empty());
    assert_eq!(
        caches_dropped.load(Ordering::SeqCst),
        3,
        "all 3 caches drop at terminal"
    );
    assert!(
        !cond.receipt.stages.iter().any(|s| matches!(
            s,
            RealizedStage::ImageDenoise { .. } | RealizedStage::GeneratedImageFeedback { .. }
        )),
        "zero-image path must realize zero diffusion/feedback stages"
    );
    assert_eq!(report.actual_outer_steps, 0);
    assert_eq!(report.reported_final_steps, None);
    assert!(
        sink.progress_updates.is_empty(),
        "zero-image text completion emits zero step/decode progress events"
    );

    // Stage the resulting text-only document through AttemptOutputStager and verify manifest.
    let temp = tempfile::tempdir().unwrap();
    let mut stager = super::staging::AttemptOutputStager::new(
        temp.path().to_path_buf(),
        "job-b2-zero",
        "attempt-b2-zero",
        "worker-b2",
        "fin-b2-zero",
    );
    let doc_bytes = serde_json::to_vec(&json!({
        "segments": [{ "type": "text", "text": cond.text }],
        "receipt": cond.receipt,
    }))
    .unwrap();
    let staged = stager
        .stage_bytes(0, "doc-zero", "assets/documents/gs1/doc.json", &doc_bytes)
        .expect("stage text-only doc");
    let manifest_writes = vec![json!({
        "assetId": "doc-zero",
        "mediaPath": "assets/documents/gs1/doc.json",
        sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY: staged.staged_rel,
    })];
    let verified = stager
        .verify_and_hash_manifest(&manifest_writes)
        .expect("manifest verifies");
    assert_eq!(verified.len(), 1);
    assert_eq!(verified[0].0, "doc-zero");
}

#[tokio::test]
async fn sw7062_b2_conditional_bounded_feedback_early_stop_outer_bar_fill_and_realized_receipt() {
    use gen_core::render::conditional::{
        run_conditional, RealizedStage, RolloutStop, TerminalReason, TextRollout,
    };

    // max_images = 3, steps_per_image = 4 -> max_outer_steps = 12.
    // Model emits 2 images then stops early -> actual_outer_steps = 8, terminal fill = 12/12!
    let (shape, prefill_tokens, input, plan) = compile_b2_test_plan(3, 4);
    assert_eq!(plan.budget().max_outer_steps, 12);

    let feedback_log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let caches_dropped = Arc::new(AtomicUsize::new(0));
    let mut executor = MockConditionalInterleaveExecutor {
        shape,
        prefill_tokens,
        rollouts: std::collections::VecDeque::from([
            TextRollout {
                text: "Section 1: ".into(),
                emitted: 3,
                stop: RolloutStop::Image,
            },
            TextRollout {
                text: "\nSection 2: ".into(),
                emitted: 3,
                stop: RolloutStop::Image,
            },
            TextRollout {
                text: "\nConclusion.".into(),
                emitted: 2,
                stop: RolloutStop::End,
            },
        ]),
        feedback_log: feedback_log.clone(),
        cancel_on_image_step: None,
        caches_dropped: caches_dropped.clone(),
    };

    let cancel = CancelFlag::new();
    let cancel_task = cancel.clone();
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    let output_slot = Arc::new(std::sync::Mutex::new(None));
    let slot_task = output_slot.clone();

    let producer = tokio::spawn(async move {
        let out = run_conditional(
            &plan,
            &input,
            &cancel_task,
            &mut executor,
            &mut |progress| match progress {
                gen_core::Progress::Step { current, total } => {
                    let _ = tx.try_send(StreamEvent::Step {
                        index: 0,
                        current,
                        total,
                    });
                }
                gen_core::Progress::Decoding => {
                    let _ = tx.try_send(StreamEvent::Decoding { index: 0 });
                }
                _ => {}
            },
        )
        .map_err(|e| WorkerError::Engine(e.to_string()))?;
        *slot_task.lock().unwrap() = Some(out);
        Ok(())
    });

    let mut control = FakeStreamControl::new();
    let mut sink = FakeOutputSink::default();
    let recovery = MlxWorkerRecovery::new();
    let outcome = consume_stream_events(
        StreamConsumerConfig::for_interleave(fast_watchdog(), "Interleaved canceled."),
        rx,
        cancel,
        producer,
        &mut control,
        &mut sink,
        &recovery,
    )
    .await
    .expect("early-stop multi-image interleave succeeds");

    let StreamConsumeOutcome::Completed(report) = outcome else {
        panic!("expected Completed outcome");
    };
    let cond = output_slot
        .lock()
        .unwrap()
        .take()
        .expect("conditional output");

    // 1. Bounded feedback cache received both images in exact order.
    assert_eq!(*feedback_log.lock().unwrap(), vec![0, 1]);
    assert_eq!(cond.images, vec![0, 1]);
    assert_eq!(
        cond.text,
        "Section 1: <image>\nSection 2: <image>\nConclusion."
    );

    // 2. Realized-stage receipt records exact outer steps (8) vs terminal bar fill (12).
    assert_eq!(cond.receipt.images, 2);
    assert_eq!(cond.receipt.feedback_calls, 2);
    assert_eq!(cond.receipt.actual_outer_steps, 8);
    assert_eq!(cond.receipt.reported_final_steps, Some(12));
    assert_eq!(cond.receipt.terminal, TerminalReason::EndToken);
    assert_eq!(
        cond.receipt
            .stages
            .iter()
            .filter(|s| matches!(s, RealizedStage::ImageDenoise { .. }))
            .count(),
        8
    );
    assert_eq!(
        cond.receipt
            .stages
            .iter()
            .filter(|s| matches!(s, RealizedStage::GeneratedImageFeedback { .. }))
            .count(),
        2
    );

    // 3. Shared StreamConsumer tracked actual_outer_steps=8 and terminal fill=Some(12), emitting
    //    steps 1..=8 of 12, then terminal fill 12/12, then Decoding.
    assert_eq!(report.actual_outer_steps, 8);
    assert_eq!(report.reported_final_steps, Some(12));
    let step_messages: Vec<&str> = sink
        .progress_updates
        .iter()
        .map(|u| u.message.as_str())
        .collect();
    assert_eq!(
        step_messages,
        vec![
            "Composing interleaved document — step 1/12.",
            "Composing interleaved document — step 2/12.",
            "Composing interleaved document — step 3/12.",
            "Composing interleaved document — step 4/12.",
            "Composing interleaved document — step 5/12.",
            "Composing interleaved document — step 6/12.",
            "Composing interleaved document — step 7/12.",
            "Composing interleaved document — step 8/12.",
            "Composing interleaved document — step 12/12.",
            "Decoding interleaved images.",
        ]
    );
    assert_eq!(caches_dropped.load(Ordering::SeqCst), 3);

    // 4. Multi-artifact document staging preserves ordered references [img_0, img_1, doc.json].
    let temp = tempfile::tempdir().unwrap();
    let mut stager = super::staging::AttemptOutputStager::new(
        temp.path().to_path_buf(),
        "job-b2-multi",
        "attempt-b2-multi",
        "worker-b2",
        "fin-b2-multi",
    );
    let img0 = stager
        .stage_bytes(0, "img-0", "assets/images/gs1/img_0.png", b"png-0")
        .unwrap();
    let img1 = stager
        .stage_bytes(1, "img-1", "assets/images/gs1/img_1.png", b"png-1")
        .unwrap();
    let doc_json = serde_json::to_vec(&json!({
        "segments": [
            { "type": "text", "text": "Section 1: " },
            { "type": "image", "assetId": "img-0" },
            { "type": "text", "text": "\nSection 2: " },
            { "type": "image", "assetId": "img-1" },
            { "type": "text", "text": "\nConclusion." }
        ]
    }))
    .unwrap();
    let doc = stager
        .stage_bytes(2, "doc-0", "assets/documents/gs1/doc.json", &doc_json)
        .unwrap();
    let writes = vec![
        json!({ "assetId": "img-0", "mediaPath": img0.target_rel, sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY: img0.staged_rel }),
        json!({ "assetId": "img-1", "mediaPath": img1.target_rel, sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY: img1.staged_rel }),
        json!({ "assetId": "doc-0", "mediaPath": doc.target_rel, sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY: doc.staged_rel }),
    ];
    let verified = stager.verify_and_hash_manifest(&writes).unwrap();
    let ordered_ids: Vec<&str> = verified.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ordered_ids, vec!["img-0", "img-1", "doc-0"]);
}

#[tokio::test]
async fn sw7062_b2_conditional_cancel_second_image_suppresses_subsequent_feedback_and_cleans_staging(
) {
    use gen_core::render::conditional::{run_conditional, RolloutStop, TextRollout};

    let (shape, prefill_tokens, input, plan) = compile_b2_test_plan(3, 4);
    let cancel = CancelFlag::new();
    let feedback_log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let caches_dropped = Arc::new(AtomicUsize::new(0));
    let mut executor = MockConditionalInterleaveExecutor {
        shape,
        prefill_tokens,
        rollouts: std::collections::VecDeque::from([
            TextRollout {
                text: "First: ".into(),
                emitted: 2,
                stop: RolloutStop::Image,
            },
            TextRollout {
                text: "Second: ".into(),
                emitted: 2,
                stop: RolloutStop::Image,
            },
            TextRollout {
                text: "Third (must never run): ".into(),
                emitted: 2,
                stop: RolloutStop::Image,
            },
        ]),
        feedback_log: feedback_log.clone(),
        // Trip cancel midway through the 2nd image's denoise pass (image=1, step=1).
        cancel_on_image_step: Some((1, 1, cancel.clone())),
        caches_dropped: caches_dropped.clone(),
    };

    let temp = tempfile::tempdir().unwrap();
    let stager = super::staging::shared_stager(super::staging::AttemptOutputStager::new(
        temp.path().to_path_buf(),
        "job-b2-cancel",
        "attempt-b2-cancel",
        "worker-b2",
        "fin-b2-cancel",
    ));
    // Simulate a pre-staged image 0 artifact before image 1 cancels.
    stager
        .lock()
        .unwrap()
        .stage_bytes(0, "img-0", "assets/images/gs1/img_0.png", b"png-0")
        .unwrap();

    let cancel_task = cancel.clone();
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    let producer = tokio::spawn(async move {
        let res = run_conditional(
            &plan,
            &input,
            &cancel_task,
            &mut executor,
            &mut |progress| {
                if let gen_core::Progress::Step { current, total } = progress {
                    let _ = tx.try_send(StreamEvent::Step {
                        index: 0,
                        current,
                        total,
                    });
                }
            },
        );
        match res {
            Err(gen_core::Error::Canceled) => {
                Err(WorkerError::Canceled("Interleaved canceled.".into()))
            }
            Err(other) => Err(WorkerError::Engine(other.to_string())),
            Ok(_) => Ok(()),
        }
    });

    let mut control = FakeStreamControl::new();
    let mut sink = FakeOutputSink::default();
    let recovery = MlxWorkerRecovery::new();
    let outcome = consume_stream_events(
        StreamConsumerConfig::for_interleave(fast_watchdog(), "Interleaved canceled."),
        rx,
        cancel,
        producer,
        &mut control,
        &mut sink,
        &recovery,
    )
    .await
    .expect("canceled interleave maps cleanly");

    assert!(matches!(outcome, StreamConsumeOutcome::Canceled { .. }));
    // Image 0 completed feedback, but canceling during image 1 suppressed image 1's feedback
    // and prevented image 2 from ever running.
    assert_eq!(*feedback_log.lock().unwrap(), vec![0]);
    assert_eq!(
        caches_dropped.load(Ordering::SeqCst),
        3,
        "all 3 KV caches must drop on cancel"
    );
    // Cleanup staging on cancel -> zero public files, zero leftover staged files.
    stager.lock().unwrap().cleanup().unwrap();
    assert!(!temp.path().join("assets").exists());
    let cancel_dir = temp.path().join(
        sceneworks_core::attempt_staging::attempt_staging_dir_rel(
            "job-b2-cancel",
            "attempt-b2-cancel",
        )
        .unwrap(),
    );
    assert!(!cancel_dir.exists());
}

#[tokio::test]
async fn sw7062_pipe16_whole_clip_terminal_chunk_handoff_and_krea_policy() {
    use super::video_adapter::deliver_terminal_chunk;

    // 1. Standard batch video -> single terminal chunk (sequence=0, is_final=true, Stateless).
    let fact = json!({ "assetId": "vid-1", "mediaPath": "assets/videos/gs1/clip.mp4" });
    let chunk = deliver_terminal_chunk(
        fact.clone(),
        &CancelFlag::new(),
        Some(gen_core::CausalCodecStatePolicy::Stateless),
    )
    .expect("whole-clip terminal chunk succeeds");
    assert_eq!(chunk.sequence, 0);
    assert!(chunk.is_final);
    assert_eq!(
        chunk.residency_policy,
        Some(gen_core::ChunkResidencyPolicy::TerminalWholeClip)
    );
    assert_eq!(
        chunk.causal_codec_policy,
        Some(gen_core::CausalCodecStatePolicy::Stateless)
    );
    assert_eq!(chunk.payload, fact);

    // 2. Krea Realtime 14B -> single terminal chunk declaring FullSequenceKv residency.
    let krea_chunk = deliver_terminal_chunk(
        "krea-clip",
        &CancelFlag::new(),
        Some(gen_core::CausalCodecStatePolicy::FullSequenceKv),
    )
    .expect("krea whole-clip terminal chunk succeeds");
    assert_eq!(krea_chunk.sequence, 0);
    assert!(krea_chunk.is_final);
    assert_eq!(
        krea_chunk.causal_codec_policy,
        Some(gen_core::CausalCodecStatePolicy::FullSequenceKv)
    );

    // 3. Emit single terminal OutputChunk through consume_stream_events -> unchanged public output.
    let cancel = CancelFlag::new();
    let (tx, rx) = tokio::sync::mpsc::channel(8);
    let producer = tokio::spawn(async move {
        let mut fact_obj = JsonObject::new();
        fact_obj.insert("assetId".into(), json!("vid-batch-0"));
        fact_obj.insert("mediaPath".into(), json!("assets/videos/gs1/batch.mp4"));
        let staged_chunk = gen_core::OutputChunk::terminal(StagedOutputInput::PrewrittenAsset {
            index: 0,
            fact: fact_obj,
            output: TypedGenerationOutput::Video {
                frames: 49,
                fps: 16.0,
                has_audio: false,
            },
        })
        .with_causal_codec_policy(gen_core::CausalCodecStatePolicy::FullSequenceKv);
        tx.send(StreamEvent::OutputChunk {
            index: 0,
            chunk: staged_chunk,
        })
        .await
        .unwrap();
        Ok(())
    });

    let mut control = FakeStreamControl::new();
    let mut sink = FakeOutputSink::default();
    let recovery = MlxWorkerRecovery::new();
    let StreamConsumeOutcome::Completed(report) = consume_stream_events(
        StreamConsumerConfig::for_video(fast_watchdog(), "Video canceled.", None),
        rx,
        cancel,
        producer,
        &mut control,
        &mut sink,
        &recovery,
    )
    .await
    .expect("single terminal OutputChunk completes") else {
        panic!("expected Completed");
    };
    assert_eq!(report.chunks_delivered, 1);
    assert!(report.terminal_chunk_delivered);
    assert_eq!(sink.asset_writes.len(), 1);
    assert_eq!(sink.asset_writes[0]["assetId"], "vid-batch-0");
}

#[tokio::test]
async fn sw7062_pipe16_mocked_multi_chunk_producer_ordering_backpressure_and_cancellation() {
    use gen_core::{
        BackpressureError, BoundedChunkSink, CausalCodecStatePolicy, ChunkResidencyPolicy,
        ChunkSink, OutputChunk,
    };

    // 1. Bounded retention & explicit BackpressureError when consumer lags behind capacity=2.
    let cancel = CancelFlag::new();
    let mut bounded = BoundedChunkSink::<u32>::new(2, cancel.clone()).expect("create bounded sink");
    let residency = ChunkResidencyPolicy::BoundedStream {
        max_buffered_chunks: 2,
    };
    bounded
        .emit(
            OutputChunk::new(0, false, 100)
                .with_residency_policy(residency)
                .with_causal_codec_policy(CausalCodecStatePolicy::RollingKvWindow {
                    max_attention_tokens: 4096,
                    sink_tokens: 128,
                }),
        )
        .expect("chunk 0 fits");
    bounded
        .emit(OutputChunk::new(1, false, 200).with_residency_policy(residency))
        .expect("chunk 1 fills capacity");
    let bp_err = bounded
        .emit(OutputChunk::new(2, true, 300).with_residency_policy(residency))
        .expect_err("chunk 2 must hit backpressure while 2 chunks are buffered");
    let bp = BackpressureError::from_error(&bp_err).expect("typed BackpressureError");
    assert_eq!(bp.sequence, 2);
    assert_eq!(bp.buffered, 2);
    assert_eq!(bp.max_buffered_chunks, 2);
    assert_eq!(
        bounded.next_sequence(),
        2,
        "rejected emit keeps sequence unchanged"
    );

    // Drain 1 chunk -> retry chunk 2 succeeds and seals the stream.
    let first = bounded.pop().expect("drain chunk 0");
    assert_eq!(
        (first.sequence, first.is_final, first.payload),
        (0, false, 100)
    );
    bounded
        .emit(OutputChunk::new(2, true, 300).with_residency_policy(residency))
        .expect("chunk 2 succeeds after consumer drains capacity");
    // Post-final emit is rejected.
    assert!(
        bounded
            .emit(OutputChunk::new(3, false, 400).with_residency_policy(residency))
            .is_err(),
        "no chunk may follow a terminal chunk"
    );

    // 2. Ordered multi-chunk delivery (0, 1, 2 final) through consume_stream_events.
    let make_chunk_event = move |seq: u64, is_final: bool| {
        let mut fact = JsonObject::new();
        fact.insert("assetId".into(), json!(format!("chunk-{seq}")));
        StreamEvent::OutputChunk {
            index: seq as usize,
            chunk: OutputChunk::new(
                seq,
                is_final,
                StagedOutputInput::PrewrittenAsset {
                    index: seq as usize,
                    fact,
                    output: TypedGenerationOutput::Video {
                        frames: 16,
                        fps: 24.0,
                        has_audio: false,
                    },
                },
            )
            .with_residency_policy(residency),
        }
    };
    {
        let cancel = CancelFlag::new();
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        let producer = tokio::spawn(async move {
            tx.send(make_chunk_event(0, false)).await.unwrap();
            tx.send(make_chunk_event(1, false)).await.unwrap();
            tx.send(make_chunk_event(2, true)).await.unwrap();
            Ok(())
        });
        let mut control = FakeStreamControl::new();
        let mut sink = FakeOutputSink::default();
        let recovery = MlxWorkerRecovery::new();
        let StreamConsumeOutcome::Completed(report) = consume_stream_events(
            StreamConsumerConfig::for_video(fast_watchdog(), "Video canceled.", None),
            rx,
            cancel,
            producer,
            &mut control,
            &mut sink,
            &recovery,
        )
        .await
        .expect("ordered multi-chunk completes") else {
            panic!("expected Completed");
        };
        assert_eq!(report.chunks_delivered, 3);
        assert!(report.terminal_chunk_delivered);
        let ids: Vec<&str> = sink
            .asset_writes
            .iter()
            .map(|v| v["assetId"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["chunk-0", "chunk-1", "chunk-2"]);
    }

    // 3. Out-of-order chunk sequence fails closed.
    {
        let cancel = CancelFlag::new();
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        let producer = tokio::spawn(async move {
            tx.send(make_chunk_event(0, false)).await.unwrap();
            tx.send(make_chunk_event(2, true)).await.unwrap();
            Ok(())
        });
        let mut control = FakeStreamControl::new();
        let mut sink = FakeOutputSink::default();
        let recovery = MlxWorkerRecovery::new();
        let err = consume_stream_events(
            StreamConsumerConfig::for_video(fast_watchdog(), "Video canceled.", None),
            rx,
            cancel,
            producer,
            &mut control,
            &mut sink,
            &recovery,
        )
        .await
        .expect_err("out-of-order chunk must fail closed");
        assert!(
            err.to_string().contains("chunk stream sequence mismatch"),
            "unexpected error: {err}"
        );
    }

    // 4. Cooperative cancellation mid-stream suppresses subsequent chunks.
    {
        let cancel = CancelFlag::new();
        let cancel_prod = cancel.clone();
        let mut control = FakeStreamControl::new();
        let cancel_req = control.cancel_requested.clone();
        let staged_notify = Arc::new(tokio::sync::Notify::new());
        let notify_prod = staged_notify.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        let producer = tokio::spawn(async move {
            tx.send(make_chunk_event(0, false)).await.unwrap();
            // Wait until consumer staged chunk 0, then trigger cancel before chunk 1.
            notify_prod.notified().await;
            cancel_req.store(true, Ordering::SeqCst);
            let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
            while !cancel_prod.is_cancelled() && tokio::time::Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            if cancel_prod.is_cancelled() {
                return Err(WorkerError::Canceled("Video canceled.".into()));
            }
            tx.send(make_chunk_event(1, true)).await.unwrap();
            Ok(())
        });
        let mut sink = FakeOutputSink {
            on_stage_notify: Some(staged_notify),
            ..Default::default()
        };
        let recovery = MlxWorkerRecovery::new();
        let outcome = consume_stream_events(
            StreamConsumerConfig::for_video(fast_watchdog(), "Video canceled.", None),
            rx,
            cancel,
            producer,
            &mut control,
            &mut sink,
            &recovery,
        )
        .await
        .expect("mid-stream cancellation resolves cleanly");
        assert!(matches!(outcome, StreamConsumeOutcome::Canceled { .. }));
        assert_eq!(
            sink.asset_writes.len(),
            1,
            "chunk 1 must be suppressed after cancel"
        );
    }

    // 5. Truncated chunk stream (non-terminal chunks only, exiting Ok(())) fails closed.
    {
        let cancel = CancelFlag::new();
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        let producer = tokio::spawn(async move {
            tx.send(make_chunk_event(0, false)).await.unwrap();
            tx.send(make_chunk_event(1, false)).await.unwrap();
            Ok(())
        });
        let mut control = FakeStreamControl::new();
        let mut sink = FakeOutputSink::default();
        let recovery = MlxWorkerRecovery::new();
        let err = consume_stream_events(
            StreamConsumerConfig::for_video(fast_watchdog(), "Video canceled.", None),
            rx,
            cancel,
            producer,
            &mut control,
            &mut sink,
            &recovery,
        )
        .await
        .expect_err("truncated chunk stream without terminal chunk must fail closed");
        assert!(
            err.to_string()
                .contains("chunk stream ended without a terminal chunk (is_final = true)"),
            "unexpected error: {err}"
        );
    }
}

#[tokio::test]
async fn sw7062_m11_worker_staged_video_companion_and_interleaved_fault_injection() {
    use super::modality_resolvers::{
        DataDrivenVideoRouteResolver, VideoRouteClass, VideoRouteResolutionInput,
    };
    use super::staging::{handle_terminal_commit_error, shared_stager, AttemptOutputStager};
    use super::video_adapter::{attach_staged_video_paths, commit_staged_generation_outcome};
    use sceneworks_core::attempt_staging::{
        attempt_staging_dir_rel, reclaim_orphaned_attempt_staging_in_project,
        STAGED_COMPANIONS_KEY, STAGED_MEDIA_PATH_KEY,
    };

    let temp = tempfile::tempdir().unwrap();
    let project_path = temp.path().to_path_buf();

    // 1. Video clip + sibling `.poster.jpg` companion staging & manifest verification.
    let video_stager = shared_stager(AttemptOutputStager::new(
        project_path.clone(),
        "job-m11-vid",
        "attempt-1",
        "worker-a",
        "fin-m11-vid",
    ));
    let (staged_rel, staged_abs) = video_stager
        .lock()
        .unwrap()
        .prepare_staged_target("assets/videos/gs1/clip.mp4")
        .unwrap();
    std::fs::write(&staged_abs, b"fake-mp4-bytes").unwrap();
    let staged_poster_abs = staged_abs.with_extension("poster.jpg");
    std::fs::write(&staged_poster_abs, b"fake-jpeg-poster").unwrap();

    let mut video_fact = json!({
        "assetId": "vid-asset-1",
        "mediaPath": "assets/videos/gs1/clip.mp4",
    });
    attach_staged_video_paths(
        &mut video_fact,
        "assets/videos/gs1/clip.mp4",
        staged_rel,
        &staged_abs,
    )
    .expect("attach staged video + poster companion");
    assert!(video_fact.get(STAGED_MEDIA_PATH_KEY).is_some());
    let companions = video_fact[STAGED_COMPANIONS_KEY]
        .as_array()
        .expect("poster companion attached");
    assert_eq!(companions.len(), 1);
    assert_eq!(
        companions[0]["targetPath"],
        "assets/videos/gs1/clip.poster.jpg"
    );

    // Manifest verifies cleanly when both `.mp4` and `.poster.jpg` exist.
    let verified = video_stager
        .lock()
        .unwrap()
        .verify_and_hash_manifest(std::slice::from_ref(&video_fact))
        .expect("video + poster manifest verifies");
    assert_eq!(verified.len(), 1);

    // 2. Pre-commit failure when companion `.poster.jpg` is missing -> fails closed, 0 commits,
    //    and commit_staged_generation_outcome triggers abort cleanup.
    std::fs::remove_file(&staged_poster_abs).unwrap();
    let err = video_stager
        .lock()
        .unwrap()
        .verify_and_hash_manifest(std::slice::from_ref(&video_fact))
        .expect_err("missing staged poster companion must fail manifest verification");
    assert!(err.to_string().contains("staged companion missing"));

    let empty_registry = gen_core::ProviderRegistryBuilder::new().build().unwrap();
    let resolver = DataDrivenVideoRouteResolver::with_registry(&empty_registry);
    let mut route_in = VideoRouteResolutionInput::for_class(
        "wan_2_2_ti2v_5b",
        "mlx",
        "text_to_video",
        VideoRouteClass::Standard,
    );
    route_in.route_name_override = Some("Stub".into());
    route_in.uses_shared_generator_cache_override = Some(false);
    let lane_plan = GenerationLane::plan(
        "job-m11-vid",
        JobType::VideoGenerate,
        "wan_2_2_ti2v_5b",
        &route_in,
        &resolver,
        fast_watchdog(),
    )
    .unwrap();

    let mut failing_publisher = FakeAttemptPublisher {
        attempt_id: Some("attempt-1".into()),
        fail_build_receipt: true,
        ..Default::default()
    };
    let commit_err = commit_staged_generation_outcome(
        lane_plan,
        "Generated video.".into(),
        vec![video_fact],
        vec![TypedGenerationOutput::Video {
            frames: 24,
            fps: 24.0,
            has_audio: false,
        }],
        &mut failing_publisher,
    )
    .await
    .expect_err("pre-commit error aborts publication");
    assert!(commit_err
        .to_string()
        .contains("synthetic receipt build failure"));
    assert_eq!(failing_publisher.aborted.len(), 1);
    drop(video_stager);
    assert!(
        !project_path
            .join(attempt_staging_dir_rel("job-m11-vid", "attempt-1").unwrap())
            .exists(),
        "uncommitted video staging dir must be removed on Drop"
    );
    assert!(!project_path.join("assets").exists());

    // 3. Ambiguous 5xx preserves staging for server recovery; 409 superseded cleans losing attempt.
    let ambiguous_stager = shared_stager(AttemptOutputStager::new(
        project_path.clone(),
        "job-m11-ambig",
        "attempt-ambig",
        "worker-a",
        "fin-m11-ambig",
    ));
    ambiguous_stager
        .lock()
        .unwrap()
        .stage_bytes(0, "doc-1", "assets/documents/gs1/doc.json", b"{}")
        .unwrap();
    handle_terminal_commit_error(
        &ambiguous_stager,
        &WorkerError::Api {
            status: reqwest::StatusCode::SERVICE_UNAVAILABLE,
            detail: "service unavailable".into(),
            code: None,
        },
    );
    drop(ambiguous_stager);
    assert!(
        project_path
            .join(attempt_staging_dir_rel("job-m11-ambig", "attempt-ambig").unwrap())
            .exists(),
        "ambiguous 5xx must preserve staging for server recovery"
    );

    let superseded_stager = shared_stager(AttemptOutputStager::new(
        project_path.clone(),
        "job-m11-sup",
        "attempt-loser",
        "worker-a",
        "fin-m11-sup",
    ));
    superseded_stager
        .lock()
        .unwrap()
        .stage_bytes(0, "img-0", "assets/images/gs1/img_0.png", b"png")
        .unwrap();
    handle_terminal_commit_error(
        &superseded_stager,
        &WorkerError::Api {
            status: reqwest::StatusCode::CONFLICT,
            detail: "attempt superseded".into(),
            code: Some("attempt_superseded".into()),
        },
    );
    assert!(
        !project_path
            .join(attempt_staging_dir_rel("job-m11-sup", "attempt-loser").unwrap())
            .exists(),
        "409 attempt_superseded must clean losing attempt staging"
    );

    // 4. Orphan staging reclamation cleans orphaned dirs owned by this worker while preserving
    //    other workers' active staging dirs.
    let mut foreign = AttemptOutputStager::new(
        project_path.clone(),
        "job-m11-other",
        "attempt-other",
        "worker-b",
        "fin-m11-other",
    );
    foreign
        .stage_bytes(0, "vid-other", "assets/videos/gs1/other.mp4", b"mp4")
        .unwrap();
    foreign.preserve_for_recovery();
    drop(foreign);

    let reclaimed = reclaim_orphaned_attempt_staging_in_project(
        &project_path,
        |job_id, _attempt_id, marker| {
            // Preserve foreign worker's active staging dir; reclaim terminal orphan for worker-a.
            let owned_by_other = marker.is_some_and(|m| m.worker_id != "worker-a");
            owned_by_other || job_id != "job-m11-ambig"
        },
    )
    .expect("orphan staging reclamation succeeds");
    assert_eq!(reclaimed, 1, "owned terminal orphan must be reclaimed");
    assert!(!project_path
        .join(attempt_staging_dir_rel("job-m11-ambig", "attempt-ambig").unwrap())
        .exists());
    assert!(
        project_path
            .join(attempt_staging_dir_rel("job-m11-other", "attempt-other").unwrap())
            .exists(),
        "another worker's staging dir must be untouched"
    );
}

// ===========================================================================
// SW-7063 (`APP-6`): Audio (`ENG-14`, `XL-1`), LaneHooks & Utility lifecycles,
// `LANE-2` audio resolver, `LANE-3` cache ownership, and `M11` staged publication
// ===========================================================================

#[test]
fn sw7063_lane2_audio_route_resolver_classifies_diffusion_and_autoregressive_routes() {
    use super::modality_resolvers::{
        AudioRouteClass, AudioRouteResolutionInput, AudioSynthesisRouteKind,
        DataDrivenAudioRouteResolver,
    };

    const DIFFUSION_OR_FLOW_ROUTES: &[&str] = &[
        "moss_sfx_v2",
        "acestep_v15_turbo",
        "stable_audio_3_medium",
        "stable_audio_3_medium_base",
        "stable_audio_3_small_music",
        "stable_audio_3_small_music_base",
        "stable_audio_3_small_sfx",
        "stable_audio_3_small_sfx_base",
        "mmaudio_small_16k",
        "mmaudio_large_44k",
    ];
    const AUTOREGRESSIVE_TOKEN_ROUTES: &[&str] = &[
        "yue2",
        "yue_en_cot",
        "moss_tts_realtime",
        "moss_ttsd_v05",
        "kokoro_82m",
        "chatterbox_tts",
        "qwen3_tts",
        "heartmula",
        "openvoice_v2",
    ];

    // 1. Live runtime audio registry (when linked on native builds) classifies all 10 XL-1
    //    diffusion/flow routes with `CompileRenderPlan` and all autoregressive token drivers
    //    with `Direct`.
    let runtime_resolver = DataDrivenAudioRouteResolver::for_runtime();
    if crate::inference_runtime::audio().is_some() {
        for &model_id in DIFFUSION_OR_FLOW_ROUTES {
            let spec = GenerationLane::model_spec_snapshot(model_id);
            assert_eq!(
                runtime_resolver.classify_route(model_id, spec),
                AudioRouteClass::DiffusionOrFlow,
                "XL-1: {model_id} must classify as DiffusionOrFlow"
            );
            let plan = GenerationLane::plan(
                format!("job-sw7063-{model_id}"),
                JobType::AudioGenerate,
                model_id,
                &AudioRouteResolutionInput::single(model_id, "candle"),
                &runtime_resolver,
                fast_watchdog(),
            )
            .unwrap_or_else(|err| panic!("plan {model_id}: {err}"));
            assert_eq!(plan.route.engine_id, model_id);
            assert_eq!(
                plan.route.render_plan_mode,
                RenderPlanMode::CompileRenderPlan
            );
            assert_eq!(
                plan.route.route_name,
                format!("AudioDiffusionFlow({model_id})")
            );
            assert!(!plan.route.uses_shared_generator_cache);
            assert_eq!(plan.classification.cache_owner, CacheOwner::LaneManaged);
        }
    }

    for &model_id in AUTOREGRESSIVE_TOKEN_ROUTES {
        let spec = GenerationLane::model_spec_snapshot(model_id);
        assert_eq!(
            runtime_resolver.classify_route(model_id, spec),
            AudioRouteClass::AutoregressiveTokenDriver,
            "XL-1: {model_id} must classify as AutoregressiveTokenDriver"
        );
        let plan = GenerationLane::plan(
            format!("job-sw7063-{model_id}"),
            JobType::AudioGenerate,
            model_id,
            &AudioRouteResolutionInput::single(model_id, "candle"),
            &runtime_resolver,
            fast_watchdog(),
        )
        .unwrap_or_else(|err| panic!("plan {model_id}: {err}"));
        assert_eq!(plan.route.render_plan_mode, RenderPlanMode::Direct);
        assert_eq!(
            plan.route.route_name,
            format!("AudioTokenDriver({model_id})")
        );
        assert!(!plan.route.uses_shared_generator_cache);
    }

    // 2. Non-native CI parity (`without_registry()`): manifest `ModelSpec::features` still
    //    separates diffusion/flow routes from autoregressive token drivers cleanly.
    let offline_resolver = DataDrivenAudioRouteResolver::without_registry();
    for &model_id in [
        "moss_sfx_v2",
        "acestep_v15_turbo",
        "mmaudio_small_16k",
        "mmaudio_large_44k",
    ]
    .iter()
    {
        let spec = GenerationLane::model_spec_snapshot(model_id);
        assert_eq!(
            offline_resolver.classify_route(model_id, spec),
            AudioRouteClass::DiffusionOrFlow,
            "offline ModelSpec parity for {model_id}"
        );
    }
    for &model_id in [
        "yue2",
        "kokoro_82m",
        "moss_tts_realtime",
        "qwen3_tts",
        "heartmula",
    ]
    .iter()
    {
        let spec = GenerationLane::model_spec_snapshot(model_id);
        assert_eq!(
            offline_resolver.classify_route(model_id, spec),
            AudioRouteClass::AutoregressiveTokenDriver,
            "offline ModelSpec parity for {model_id}"
        );
    }

    // 3. ENG-14 synthesis kinds (YuE2, VoiceCloneTransform, NativeVoiceClone) preserve distinct
    //    route names and direct token-driver semantics.
    let yue2_plan = GenerationLane::plan(
        "job-sw7063-yue2",
        JobType::AudioGenerate,
        "yue2",
        &AudioRouteResolutionInput {
            model_id: "yue2".into(),
            backend: "candle".into(),
            synthesis_kind: AudioSynthesisRouteKind::Yue2 {
                kind: "create".into(),
            },
            expected_outputs: 1,
            adapter_label_override: Some("yue2".into()),
        },
        &runtime_resolver,
        fast_watchdog(),
    )
    .expect("YuE2 plans through GenerationLane");
    assert_eq!(yue2_plan.route.route_name, "AudioYue2(yue2:create)");
    assert_eq!(yue2_plan.route.render_plan_mode, RenderPlanMode::Direct);

    let clone_plan = GenerationLane::plan(
        "job-sw7063-clone",
        JobType::AudioGenerate,
        "openvoice_v2",
        &AudioRouteResolutionInput {
            model_id: "openvoice_v2".into(),
            backend: "candle".into(),
            synthesis_kind: AudioSynthesisRouteKind::VoiceCloneTransform {
                base_model_id: "kokoro_82m".into(),
            },
            expected_outputs: 1,
            adapter_label_override: None,
        },
        &runtime_resolver,
        fast_watchdog(),
    )
    .expect("OpenVoice voice-clone chain plans through GenerationLane");
    assert_eq!(
        clone_plan.route.route_name,
        "AudioVoiceCloneTransform(kokoro_82m->openvoice_v2)"
    );
    assert_eq!(clone_plan.route.render_plan_mode, RenderPlanMode::Direct);
}

#[test]
fn sw7063_lane2_new_audio_routes_resolve_with_zero_worker_edits() {
    use super::modality_resolvers::{
        AudioRouteClass, AudioRouteResolutionInput, DataDrivenAudioRouteResolver,
    };
    use gen_core::{
        Capabilities, GenerationRequest, Generator, LoadSpec, Modality, ModelDescriptor,
        ModelRegistration, ProviderRegistryBuilder, RenderPlan, RenderPlanRegistration,
    };

    fn dummy_load(_spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
        Err(gen_core::Error::Unsupported("tier 0 mock".into()))
    }
    fn dummy_compile(
        _spec: &LoadSpec,
        _req: &GenerationRequest,
    ) -> gen_core::Result<Option<RenderPlan>> {
        Ok(None)
    }
    fn synthetic_flow_audio_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "hypothetical_flow_audio_v1",
            family: "hypothetical-flow-audio",
            backend: "candle",
            modality: Modality::Audio,
            capabilities: Capabilities::default(),
            encoder_contract: None,
            denoiser_output_latent_space: None,
            required_components: &[],
            control_kinds: None,
        }
    }
    fn synthetic_token_tts_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "hypothetical_token_tts_v1",
            family: "hypothetical-token-tts",
            backend: "candle",
            modality: Modality::Audio,
            capabilities: Capabilities::default(),
            encoder_contract: None,
            denoiser_output_latent_space: None,
            required_components: &[],
            control_kinds: None,
        }
    }
    fn wrong_modality_image_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "wrong_modality_image_for_audio",
            family: "wrong-image",
            backend: "candle",
            modality: Modality::Image,
            capabilities: Capabilities::default(),
            encoder_contract: None,
            denoiser_output_latent_space: None,
            required_components: &[],
            control_kinds: None,
        }
    }

    let registry = ProviderRegistryBuilder::new()
        .register_generator(ModelRegistration {
            descriptor: synthetic_flow_audio_descriptor,
            load: dummy_load,
            footprint: None,
        })
        .register_render_plan(RenderPlanRegistration {
            provider_id: "hypothetical_flow_audio_v1",
            compile: dummy_compile,
        })
        .register_generator(ModelRegistration {
            descriptor: synthetic_token_tts_descriptor,
            load: dummy_load,
            footprint: None,
        })
        .register_generator(ModelRegistration {
            descriptor: wrong_modality_image_descriptor,
            load: dummy_load,
            footprint: None,
        })
        .build()
        .expect("build synthetic audio registry");

    let resolver = DataDrivenAudioRouteResolver::with_registry(&registry);

    // 1. Brand-new diffusion/flow audio route resolves with zero worker edits.
    assert_eq!(
        resolver.classify_route("hypothetical_flow_audio_v1", None),
        AudioRouteClass::DiffusionOrFlow
    );
    let flow_plan = GenerationLane::plan(
        "job-sw7063-new-flow",
        JobType::AudioGenerate,
        "hypothetical_flow_audio_v1",
        &AudioRouteResolutionInput::single("hypothetical_flow_audio_v1", "candle"),
        &resolver,
        fast_watchdog(),
    )
    .expect("new flow audio route resolves");
    assert_eq!(flow_plan.route.engine_id, "hypothetical_flow_audio_v1");
    assert_eq!(
        flow_plan.route.route_name,
        "AudioDiffusionFlow(hypothetical_flow_audio_v1)"
    );
    assert_eq!(flow_plan.route.adapter_label, "hypothetical_flow_audio");
    assert_eq!(
        flow_plan.route.render_plan_mode,
        RenderPlanMode::CompileRenderPlan
    );

    // 2. Brand-new autoregressive token-driver audio route resolves with zero worker edits.
    assert_eq!(
        resolver.classify_route("hypothetical_token_tts_v1", None),
        AudioRouteClass::AutoregressiveTokenDriver
    );
    let token_plan = GenerationLane::plan(
        "job-sw7063-new-token",
        JobType::AudioGenerate,
        "hypothetical_token_tts_v1",
        &AudioRouteResolutionInput::single("hypothetical_token_tts_v1", "candle"),
        &resolver,
        fast_watchdog(),
    )
    .expect("new token audio route resolves");
    assert_eq!(token_plan.route.engine_id, "hypothetical_token_tts_v1");
    assert_eq!(
        token_plan.route.route_name,
        "AudioTokenDriver(hypothetical_token_tts_v1)"
    );
    assert_eq!(token_plan.route.adapter_label, "hypothetical_token_tts");
    assert_eq!(token_plan.route.render_plan_mode, RenderPlanMode::Direct);

    // 3. Modality guard refuses non-Audio providers registered under an audio job.
    let err = GenerationLane::plan(
        "job-sw7063-wrong-modality",
        JobType::AudioGenerate,
        "wrong_modality_image_for_audio",
        &AudioRouteResolutionInput::single("wrong_modality_image_for_audio", "candle"),
        &resolver,
        fast_watchdog(),
    )
    .expect_err("non-Audio provider must fail modality check");
    assert!(err.to_string().contains("expected Audio"), "{err}");
}

#[tokio::test]
async fn sw7063_audio_stream_supervisor_progress_cancel_late_cancel_and_watchdog() {
    use super::consumer::{consume_stream_events, StreamConsumeOutcome, StreamConsumerConfig};

    // 1. Progress + tick flush + clean completion.
    let cancel = CancelFlag::new();
    let (tx, rx) = tokio::sync::mpsc::channel(8);
    let producer = tokio::spawn(async move {
        tx.send(StreamEvent::StageProgress {
            index: 0,
            status: JobStatus::Running,
            stage: ProgressStage::Generating,
            progress: 0.45,
            message: "Generating audio (1/2).".into(),
        })
        .await
        .unwrap();
        tokio::time::sleep(Duration::from_millis(25)).await;
        tx.send(StreamEvent::StageProgress {
            index: 0,
            status: JobStatus::Running,
            stage: ProgressStage::Generating,
            progress: 0.85,
            message: "Decoding audio.".into(),
        })
        .await
        .unwrap();
        Ok(())
    });
    let mut control = FakeStreamControl::new();
    let mut sink = FakeOutputSink::default();
    let recovery = MlxWorkerRecovery::new();
    let outcome = consume_stream_events(
        StreamConsumerConfig::for_lane(
            1,
            fast_watchdog().with_progress_tick(Duration::from_millis(10)),
            "Audio generation canceled by user.",
        ),
        rx,
        cancel,
        producer,
        &mut control,
        &mut sink,
        &recovery,
    )
    .await
    .expect("audio stream completes");
    match outcome {
        StreamConsumeOutcome::Completed(report) => {
            assert!(report.progress_ticks >= 1);
            assert_eq!(sink.progress_updates.len(), 2);
            assert_eq!(sink.progress_updates[0].message, "Generating audio (1/2).");
            assert_eq!(sink.progress_updates[1].message, "Decoding audio.");
        }
        StreamConsumeOutcome::Canceled { .. } => panic!("expected Completed"),
    }

    // 2. Late cancel with `keep_ok_on_late_cancel = true` (YuE2 published-run semantics):
    //    if cancel flips while producer finishes `Ok(())`, completed result is KEPT.
    let cancel = CancelFlag::new();
    let task_cancel = cancel.clone();
    let (tx, rx) = tokio::sync::mpsc::channel(4);
    let producer = tokio::spawn(async move {
        let _keep = tx;
        while !task_cancel.is_cancelled() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // Engine already published the run before noticing cancel -> returns Ok(()).
        Ok(())
    });
    let mut control = FakeStreamControl::new();
    control.cancel_requested.store(true, Ordering::SeqCst);
    let mut sink = FakeOutputSink::default();
    let outcome = consume_stream_events(
        StreamConsumerConfig::for_lane(
            1,
            fast_watchdog().with_cancel_poll_min_interval(Duration::ZERO),
            "YuE2 job canceled by user.",
        )
        .with_keep_ok_on_late_cancel(true),
        rx,
        cancel,
        producer,
        &mut control,
        &mut sink,
        &recovery,
    )
    .await
    .expect("keep_ok_on_late_cancel preserves completed published run");
    assert!(
        matches!(outcome, StreamConsumeOutcome::Completed(_)),
        "expected Completed when keep_ok_on_late_cancel=true and producer returned Ok(())"
    );
    assert!(
        sink.canceled_messages.is_empty(),
        "must not post terminal Canceled when keeping Ok published run"
    );

    // 3. Mid-synthesis cancel when producer honors cancel -> posts terminal Canceled.
    let cancel = CancelFlag::new();
    let task_cancel = cancel.clone();
    let (tx, rx) = tokio::sync::mpsc::channel(4);
    let producer = tokio::spawn(async move {
        let _keep = tx;
        while !task_cancel.is_cancelled() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        Err(WorkerError::Canceled(
            "Audio generation canceled by user.".into(),
        ))
    });
    let mut control = FakeStreamControl::new();
    control.cancel_requested.store(true, Ordering::SeqCst);
    let mut sink = FakeOutputSink::default();
    let outcome = consume_stream_events(
        StreamConsumerConfig::for_lane(
            1,
            fast_watchdog().with_cancel_poll_min_interval(Duration::ZERO),
            "Audio generation canceled by user.",
        ),
        rx,
        cancel.clone(),
        producer,
        &mut control,
        &mut sink,
        &recovery,
    )
    .await
    .expect("canceled audio stream joins cleanly");
    assert!(cancel.is_cancelled());
    assert!(matches!(outcome, StreamConsumeOutcome::Canceled { .. }));
    assert_eq!(
        sink.canceled_messages,
        vec!["Audio generation canceled by user."]
    );

    // 4. Stall watchdog trips cancel and returns typed stall error.
    let cancel = CancelFlag::new();
    let task_cancel = cancel.clone();
    let (tx, rx) = tokio::sync::mpsc::channel(4);
    let producer = tokio::spawn(async move {
        let _keep = tx;
        while !task_cancel.is_cancelled() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        Ok(())
    });
    let mut control = FakeStreamControl::new();
    let mut sink = FakeOutputSink::default();
    let err = consume_stream_events(
        StreamConsumerConfig::for_lane(
            1,
            fast_watchdog()
                .with_stall_timeout(Duration::from_millis(40))
                .with_stall_grace(Duration::from_millis(200)),
            "Audio generation canceled by user.",
        ),
        rx,
        cancel.clone(),
        producer,
        &mut control,
        &mut sink,
        &recovery,
    )
    .await
    .expect_err("silent audio stream past stall timeout must error");
    assert!(cancel.is_cancelled());
    assert!(err.to_string().contains("stalled"), "{err}");
}

#[tokio::test]
async fn sw7063_audio_m11_staged_publication_stems_yue2_and_fault_recovery() {
    use super::modality_resolvers::{AudioRouteResolutionInput, DataDrivenAudioRouteResolver};
    use super::staging::{handle_terminal_commit_error, shared_stager, AttemptOutputStager};
    use super::video_adapter::{
        commit_staged_generation_outcome, commit_staged_lane_hooks_result,
        StagedAssetAttemptPublisher,
    };
    use sceneworks_core::attempt_staging::{
        attempt_staging_dir_rel, promote_asset_write_staged_files, StagedCompanionFile,
        STAGED_COMPANIONS_KEY, STAGED_MEDIA_PATH_KEY,
    };

    let dir = tempfile::tempdir().unwrap();
    let project_path = dir.path().to_path_buf();

    // 1. Multi-file audio mix + stems staged under `.staging/attempts/job-audio-stems/att-1/`.
    let stager = shared_stager(AttemptOutputStager::new(
        project_path.clone(),
        "job-audio-stems",
        "att-1",
        "worker-audio",
        "fin-audio-1",
    ));
    let mut writes = Vec::new();
    for (idx, (id, rel, payload)) in [
        (
            "asset_mix",
            "assets/audios/gs1/mix.wav",
            b"RIFFmix".as_slice(),
        ),
        (
            "asset_vocals",
            "assets/audios/gs1/mix_vocals.wav",
            b"RIFFvox".as_slice(),
        ),
        (
            "asset_inst",
            "assets/audios/gs1/mix_instrumental.wav",
            b"RIFFinst".as_slice(),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let rec = stager
            .lock()
            .unwrap()
            .stage_bytes(idx, id, rel, payload)
            .expect("stage audio wav");
        writes.push(json!({
            "assetId": id,
            "type": "audio",
            "mediaPath": rel,
            STAGED_MEDIA_PATH_KEY: rec.staged_rel,
        }));
    }
    assert!(
        !project_path.join("assets").exists(),
        "zero public audio files before promotion"
    );
    let verified = stager
        .lock()
        .unwrap()
        .verify_and_hash_manifest(&writes)
        .expect("all 3 staged audio WAVs verify in order");
    assert_eq!(verified.len(), 3);
    stager.lock().unwrap().mark_committed();

    for fact in &mut writes {
        promote_asset_write_staged_files(&project_path, "job-audio-stems", Some("att-1"), fact)
            .expect("promote audio wav");
    }
    assert_eq!(
        std::fs::read(project_path.join("assets/audios/gs1/mix.wav")).unwrap(),
        b"RIFFmix"
    );
    assert_eq!(
        std::fs::read(project_path.join("assets/audios/gs1/mix_vocals.wav")).unwrap(),
        b"RIFFvox"
    );
    assert_eq!(
        std::fs::read(project_path.join("assets/audios/gs1/mix_instrumental.wav")).unwrap(),
        b"RIFFinst"
    );

    // 2. Missing companion/stem file fails closed BEFORE any network POST and cleans owned staging.
    let missing_stager = shared_stager(AttemptOutputStager::new(
        project_path.clone(),
        "job-audio-missing",
        "att-missing",
        "worker-audio",
        "fin-audio-missing",
    ));
    let wav_rec = missing_stager
        .lock()
        .unwrap()
        .stage_bytes(0, "asset_yue2", "assets/audios/gs2/yue2.wav", b"RIFFyue2")
        .unwrap();
    let bad_fact = json!({
        "assetId": "asset_yue2",
        "type": "audio",
        "mediaPath": "assets/audios/gs2/yue2.wav",
        STAGED_MEDIA_PATH_KEY: wav_rec.staged_rel,
        STAGED_COMPANIONS_KEY: [StagedCompanionFile {
            staged_path: format!(
                "{}/assets/audios/gs2/missing.sidecar.json",
                attempt_staging_dir_rel("job-audio-missing", "att-missing").unwrap()
            ),
            target_path: "assets/audios/gs2/missing.sidecar.json".into(),
        }],
    });
    let settings = crate::tests::test_settings("http://127.0.0.1:1".into(), None);
    let api = crate::ApiClient::new(&settings);
    let resolver = DataDrivenAudioRouteResolver::without_registry();
    let lane_plan = GenerationLane::plan(
        "job-audio-missing",
        JobType::AudioGenerate,
        "yue2",
        &AudioRouteResolutionInput::single("yue2", "candle"),
        &resolver,
        fast_watchdog(),
    )
    .unwrap();
    let mut publisher = StagedAssetAttemptPublisher::new(
        &api,
        "job-audio-missing",
        Some("candle"),
        "YuE2 job canceled by user.",
        Some(JsonObject::new()),
        Some(missing_stager.clone()),
    );
    let err = commit_staged_generation_outcome(
        lane_plan,
        "Generated a YuE2 song.".into(),
        vec![bad_fact],
        vec![],
        &mut publisher,
    )
    .await
    .expect_err("missing companion must fail closed before network commit");
    assert!(
        err.to_string().contains("staged companion missing"),
        "{err}"
    );
    assert!(
        !project_path
            .join(attempt_staging_dir_rel("job-audio-missing", "att-missing").unwrap())
            .exists(),
        "failed pre-commit verification must clean owned staging"
    );

    // 3. Ambiguous 5xx preserves audio staging for recovery; 409 cleans ONLY losing attempt.
    let ambig_stager = shared_stager(AttemptOutputStager::new(
        project_path.clone(),
        "job-yue2-5xx",
        "att-5xx",
        "worker-audio",
        "fin-yue2-5xx",
    ));
    ambig_stager
        .lock()
        .unwrap()
        .stage_bytes(0, "asset_5xx", "assets/audios/gs3/song.wav", b"RIFF5xx")
        .unwrap();
    handle_terminal_commit_error(
        &ambig_stager,
        &WorkerError::Api {
            status: reqwest::StatusCode::BAD_GATEWAY,
            detail: "bad gateway".into(),
            code: None,
        },
    );
    drop(ambig_stager);
    assert!(
        project_path
            .join(attempt_staging_dir_rel("job-yue2-5xx", "att-5xx").unwrap())
            .exists(),
        "5xx ambiguous commit failure must preserve audio staging for recovery"
    );

    // 4. LaneHooks helper (`commit_staged_lane_hooks_result`) fails closed on missing depth
    //    preview companion before network POST and cleans owned staging.
    let depth_stager = shared_stager(AttemptOutputStager::new(
        project_path.clone(),
        "job-depth-missing-preview",
        "att-depth",
        "worker-depth",
        "fin-depth",
    ));
    let npy_rec = depth_stager
        .lock()
        .unwrap()
        .stage_bytes(0, "asset_depth", "assets/depth/gs1/map.npy", b"NUMPY")
        .unwrap();
    let mut depth_result = JsonObject::new();
    depth_result.insert(
        "assetWrites".into(),
        json!([{
            "assetId": "asset_depth",
            "type": "depth",
            "mediaPath": "assets/depth/gs1/map.npy",
            STAGED_MEDIA_PATH_KEY: npy_rec.staged_rel,
            STAGED_COMPANIONS_KEY: [StagedCompanionFile {
                staged_path: format!(
                    "{}/assets/depth/gs1/map.preview.png",
                    attempt_staging_dir_rel("job-depth-missing-preview", "att-depth").unwrap()
                ),
                target_path: "assets/depth/gs1/map.preview.png".into(),
            }],
        }]),
    );
    let err = commit_staged_lane_hooks_result(
        &api,
        "job-depth-missing-preview",
        None,
        "Depth estimation canceled.",
        "Depth map ready.".into(),
        depth_result,
        depth_stager,
    )
    .await
    .expect_err("missing depth preview companion must fail closed");
    assert!(
        err.to_string().contains("staged companion missing"),
        "{err}"
    );
    assert!(!project_path
        .join(attempt_staging_dir_rel("job-depth-missing-preview", "att-depth").unwrap())
        .exists());
}

#[test]
fn sw7063_utility_dispatch_and_cache_ownership_parity_for_all_job_types() {
    use sceneworks_core::job_classification::{
        classify_job_type, CacheOwner, JOB_CLASSIFICATION_TABLE,
    };

    let known = JobType::known_values();
    assert_eq!(known.len(), 44);
    assert_eq!(JOB_CLASSIFICATION_TABLE.len(), 44);

    for (&wire, &(table_wire, table_class)) in known.iter().zip(JOB_CLASSIFICATION_TABLE.iter()) {
        assert_eq!(wire, table_wire);
        let job_type: JobType =
            serde_json::from_value(Value::String(wire.to_owned())).expect("parse known JobType");
        let core_class = classify_job_type(&job_type);
        let dispatch = crate::utility_dispatch::dispatch_binding(&job_type);
        assert_eq!(dispatch.classification(), table_class, "wire={wire}");
        assert_eq!(dispatch.classification(), core_class, "wire={wire}");
        assert!(
            !dispatch.handler.trim().is_empty(),
            "empty handler for {wire}"
        );
        let worker_admission = crate::admission::classify_job_type_admission(&job_type);
        assert_eq!(
            dispatch
                .admission_owner
                .route_family_for_backend(cfg!(target_os = "macos")),
            worker_admission.family(),
            "admission parity mismatch for {wire}"
        );
    }

    let unknown = JobType::Unknown("future_unregistered_job".into());
    let unknown_dispatch = crate::utility_dispatch::dispatch_binding(&unknown);
    assert_eq!(
        unknown_dispatch.classification(),
        classify_job_type(&unknown)
    );
    assert_eq!(unknown_dispatch.handler, "fail_job");

    // Cache ownership registry covers all shared caches + lane-managed static OnceLock caches.
    let caches = crate::cache_thread::WORKER_RESIDENT_CACHES;
    assert_eq!(caches.len(), 9);
    let mut ids = std::collections::BTreeSet::new();
    for entry in caches {
        assert!(ids.insert(entry.id), "duplicate cache id {}", entry.id);
        assert!(!entry.symbol_path.trim().is_empty());
        assert!(!entry.evict_hook.trim().is_empty());
        assert!(!entry.policy.trim().is_empty());
    }
    for required_owner in [
        CacheOwner::SharedGeneratorCache,
        CacheOwner::SharedTransformCache,
        CacheOwner::SharedRefineModelCache,
        CacheOwner::LaneManaged,
    ] {
        assert!(
            caches.iter().any(|entry| entry.owner == required_owner),
            "WORKER_RESIDENT_CACHES missing owner {required_owner:?}"
        );
    }
    // Cold lane-managed eviction hook is safe and returns 0 when nothing is resident.
    assert_eq!(crate::cache_thread::evict_lane_managed_caches(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sw7066_pat3_new_model_in_existing_class_plans_resolves_and_executes_without_worker_edits()
{
    use super::modality_resolvers::{
        AudioRouteClass, AudioRouteResolutionInput, DataDrivenAudioRouteResolver,
        DataDrivenVideoRouteResolver, VideoRouteClass, VideoRouteResolutionInput,
    };
    use super::route_resolver::{
        DataDrivenImageRouteResolver, ImageRouteClass, ImageRouteResolutionInput,
    };
    use super::staging::{shared_stager, AttemptOutputStager, SharedAttemptStager};
    use super::video_adapter::{commit_staged_generation_outcome, StagedAssetAttemptPublisher};
    use gen_core::{
        Capabilities, CheckpointBackend, ConditioningKind, GenerationRequest, Generator, LoadSpec,
        Modality, ModelDescriptor, ModelRegistration, ProviderRegistryBuilder, RenderPlan,
        RenderPlanRegistration, SizeFloor,
    };
    use sceneworks_core::attempt_staging::{
        attempt_staging_dir_rel, promote_asset_write_staged_files, STAGED_MEDIA_PATH_KEY,
    };

    fn fixture_load(_spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
        Err(gen_core::Error::Unsupported("tier 0 mock".into()))
    }

    fn pat3_image_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "pat3_demo_z_image",
            family: "z-image",
            backend: "mlx",
            modality: Modality::Image,
            capabilities: Capabilities {
                min_size: 256,
                max_size: 2048,
                size_floor: SizeFloor::RangeCheckedOnGrid { multiple: 16 },
                conditioning: vec![ConditioningKind::Reference],
                supports_guidance: true,
                supports_negative_prompt: true,
                supports_lora: true,
                supports_lokr: true,
                supports_preview: true,
                ..Capabilities::default()
            },
            denoiser_output_latent_space: Some(&gen_core::FLUX1_LATENT_SPACE),
            control_kinds: None,
            encoder_contract: None,
            required_components: &[],
        }
    }

    fn pat3_video_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "pat3_demo_wan_video",
            family: "wan",
            backend: "mlx",
            modality: Modality::Video,
            capabilities: Capabilities {
                supports_guidance: true,
                supports_negative_prompt: true,
                supports_lora: true,
                ..Capabilities::default()
            },
            denoiser_output_latent_space: None,
            control_kinds: None,
            encoder_contract: None,
            required_components: &[],
        }
    }

    fn pat3_audio_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "pat3_demo_flow_audio",
            family: "stable-audio",
            backend: "candle",
            modality: Modality::Audio,
            capabilities: Capabilities::default(),
            denoiser_output_latent_space: None,
            control_kinds: None,
            encoder_contract: None,
            required_components: &[],
        }
    }

    fn pat3_compile_image_plan(
        _spec: &LoadSpec,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<RenderPlan>> {
        let descriptor = pat3_image_descriptor();
        let steps = req.steps.unwrap_or(4);
        let plan = RenderPlan::base_image(
            &descriptor,
            req,
            gen_core::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 16,
                sampler: "euler",
                guidance: req.guidance.unwrap_or(4.0),
                sigmas: vec![1.0, 0.75, 0.5, 0.25, 0.0],
                executed_steps: steps as usize,
                capture_sigma: 0.0,
            },
        )?;
        Ok(Some(plan))
    }

    fn pat3_compile_noop_plan(
        _spec: &LoadSpec,
        _req: &GenerationRequest,
    ) -> gen_core::Result<Option<RenderPlan>> {
        Ok(None)
    }

    let registry = ProviderRegistryBuilder::new()
        .register_generator(ModelRegistration {
            descriptor: pat3_image_descriptor,
            load: fixture_load,
            footprint: None,
        })
        .register_render_plan(RenderPlanRegistration {
            provider_id: "pat3_demo_z_image",
            compile: pat3_compile_image_plan,
        })
        .register_generator(ModelRegistration {
            descriptor: pat3_video_descriptor,
            load: fixture_load,
            footprint: None,
        })
        .register_render_plan(RenderPlanRegistration {
            provider_id: "pat3_demo_wan_video",
            compile: pat3_compile_noop_plan,
        })
        .register_generator(ModelRegistration {
            descriptor: pat3_audio_descriptor,
            load: fixture_load,
            footprint: None,
        })
        .register_render_plan(RenderPlanRegistration {
            provider_id: "pat3_demo_flow_audio",
            compile: pat3_compile_noop_plan,
        })
        .build()
        .expect("build PAT-3 fixture registry");

    // 1. Data-driven resolution works with ZERO worker switch-case edits across image, video,
    //    and diffusion/flow audio classes.
    let image_resolver =
        DataDrivenImageRouteResolver::with_registry(&registry, Some(CheckpointBackend::Mlx));
    let image_plan = GenerationLane::plan(
        "job-pat3-image",
        JobType::ImageGenerate,
        "pat3_demo_z_image",
        &ImageRouteResolutionInput::for_class(
            "pat3_demo_z_image",
            "mlx",
            ImageRouteClass::TextToImage,
            1,
        ),
        &image_resolver,
        fast_watchdog(),
    )
    .expect("unseen image model in existing z-image class plans cleanly");
    assert_eq!(image_plan.route.engine_id, "pat3_demo_z_image");
    assert_eq!(
        image_plan.route.route_name,
        "RegistryTextToImage(pat3_demo_z_image)"
    );
    assert_eq!(image_plan.route.adapter_label, "mlx_z_image");
    assert_eq!(
        image_plan.route.render_plan_mode,
        RenderPlanMode::CompileRenderPlan
    );
    assert!(image_plan.route.uses_shared_generator_cache);
    assert_eq!(
        image_plan.classification.cache_owner,
        CacheOwner::SharedGeneratorCache
    );

    let video_resolver = DataDrivenVideoRouteResolver::with_registry(&registry);
    let video_plan = GenerationLane::plan(
        "job-pat3-video",
        JobType::VideoGenerate,
        "pat3_demo_wan_video",
        &VideoRouteResolutionInput::for_class(
            "pat3_demo_wan_video",
            "mlx",
            "text_to_video",
            VideoRouteClass::Standard,
        ),
        &video_resolver,
        fast_watchdog(),
    )
    .expect("unseen video model in existing wan class plans cleanly");
    assert_eq!(video_plan.route.engine_id, "pat3_demo_wan_video");
    assert_eq!(video_plan.route.adapter_label, "mlx_wan");
    assert_eq!(
        video_plan.route.render_plan_mode,
        RenderPlanMode::CompileRenderPlan
    );
    assert!(video_plan.route.uses_shared_generator_cache);

    let audio_resolver = DataDrivenAudioRouteResolver::with_registry(&registry);
    assert_eq!(
        audio_resolver.classify_route("pat3_demo_flow_audio", None),
        AudioRouteClass::DiffusionOrFlow
    );
    let audio_plan = GenerationLane::plan(
        "job-pat3-audio",
        JobType::AudioGenerate,
        "pat3_demo_flow_audio",
        &AudioRouteResolutionInput::single("pat3_demo_flow_audio", "candle"),
        &audio_resolver,
        fast_watchdog(),
    )
    .expect("unseen audio model in existing flow class plans cleanly");
    assert_eq!(audio_plan.route.engine_id, "pat3_demo_flow_audio");
    assert_eq!(audio_plan.route.adapter_label, "stable_audio");
    assert_eq!(
        audio_plan.route.render_plan_mode,
        RenderPlanMode::CompileRenderPlan
    );
    assert!(!audio_plan.route.uses_shared_generator_cache);

    // 2. End-to-end execution of `pat3_demo_z_image` through `GenerationLane::run_pipeline`
    //    (CompileRenderPlan -> AdmitPlan -> AcquireCache -> AdmitRun -> consume_stream_events ->
    //    AttemptOutputStager -> BuildReceipt -> CommitTerminal) with attempt-owned staging.
    struct StagingOutputSink {
        stager: SharedAttemptStager,
        asset_writes: Vec<Value>,
        progress_updates: Vec<ProgressUpdate>,
        stream_completed_steps: Option<Option<u32>>,
    }

    impl OutputSink for StagingOutputSink {
        fn on_item_started(&mut self, _index: usize) {}

        fn on_progress_tick(&mut self) -> BoxFuture<'_, WorkerResult<()>> {
            Box::pin(async { Ok(()) })
        }

        fn on_progress(&mut self, update: ProgressUpdate) -> BoxFuture<'_, WorkerResult<()>> {
            self.progress_updates.push(update);
            Box::pin(async { Ok(()) })
        }

        fn stage_output(
            &mut self,
            input: StagedOutputInput,
        ) -> BoxFuture<'_, WorkerResult<StagedOutputArtifact>> {
            let StagedOutputInput::ImagePixels {
                index,
                seed,
                width,
                height,
                pixels,
                raw_settings,
                execution_report,
                ..
            } = input
            else {
                panic!("expected ImagePixels output for PAT-3 image lane");
            };
            let asset_id = format!("pat3_asset_{index}");
            let target_rel = format!("assets/images/pat3/{asset_id}.rgb");
            let staged = self
                .stager
                .lock()
                .unwrap()
                .stage_bytes(index, &asset_id, &target_rel, &pixels)
                .expect("stage PAT-3 image output");
            let mut fact = JsonObject::new();
            fact.insert("assetId".into(), json!(asset_id));
            fact.insert("type".into(), json!("image"));
            fact.insert("mediaPath".into(), json!(target_rel));
            fact.insert(STAGED_MEDIA_PATH_KEY.into(), json!(staged.staged_rel));
            fact.insert("seed".into(), json!(seed));
            fact.insert("width".into(), json!(width));
            fact.insert("height".into(), json!(height));
            fact.insert("rawAdapterSettings".into(), Value::Object(raw_settings));
            if let Some(report) = execution_report {
                fact.insert("workerExecutionReport".into(), report);
            }
            let fact_val = Value::Object(fact);
            self.asset_writes.push(fact_val.clone());
            Box::pin(async move {
                Ok(StagedOutputArtifact {
                    index,
                    fact: fact_val,
                    output: TypedGenerationOutput::Images {
                        count: 1,
                        width,
                        height,
                    },
                })
            })
        }

        fn on_cancel_detected(&mut self) -> BoxFuture<'_, ()> {
            Box::pin(async {})
        }

        fn on_canceled(&mut self, _message: &str) -> BoxFuture<'_, WorkerResult<()>> {
            Box::pin(async { Ok(()) })
        }

        fn on_stream_completed(
            &mut self,
            effective_steps: Option<u32>,
            _measured_checkpoint_facts: Option<
                &sceneworks_core::checkpoint_weight_facts::CheckpointWeightFactsV1,
            >,
            _phase_metrics: Option<(Option<u64>, Option<u64>, Option<u64>)>,
        ) -> BoxFuture<'_, ()> {
            self.stream_completed_steps = Some(effective_steps);
            Box::pin(async {})
        }

        fn asset_writes(&self) -> &[Value] {
            self.asset_writes.as_slice()
        }
    }

    let tmp = tempfile::tempdir().expect("pat3 staging tempdir");
    let project_path = tmp.path().to_path_buf();
    let stager = shared_stager(AttemptOutputStager::new(
        project_path.clone(),
        "job-pat3-image",
        "att-pat3-1",
        "worker-pat3",
        "fin-pat3-1",
    ));
    let mut control = FakeStreamControl::new();
    let mut sink = StagingOutputSink {
        stager: stager.clone(),
        asset_writes: Vec::new(),
        progress_updates: Vec::new(),
        stream_completed_steps: None,
    };
    let mut publisher = FakeAttemptPublisher {
        attempt_id: Some("att-pat3-1".to_owned()),
        ..Default::default()
    };
    let recovery = MlxWorkerRecovery::new();
    let recorded_compiled_plan = Arc::new(AtomicBool::new(false));
    let recorded_compiled_plan_clone = recorded_compiled_plan.clone();
    let consumer_config =
        StreamConsumerConfig::for_image(1, false, JsonObject::new(), None, fast_watchdog());

    let outcome = GenerationLane::run_pipeline(
        image_plan.clone(),
        consumer_config,
        |plan| {
            let load_spec = LoadSpec::new(gen_core::WeightsSource::Dir(project_path.clone()));
            let gen_req = GenerationRequest {
                prompt: "alpine observatory at twilight".into(),
                width: 768,
                height: 768,
                count: 1,
                steps: Some(4),
                guidance: Some(4.0),
                ..Default::default()
            };
            let compiled = registry
                .compile_render_plan(&plan.route.engine_id, &load_spec, &gen_req)
                .map_err(|err| WorkerError::Engine(err.to_string()))?;
            assert!(
                compiled.is_some(),
                "registered pat3_demo_z_image must compile a real RenderPlan before load"
            );
            recorded_compiled_plan_clone.store(true, Ordering::SeqCst);
            Ok(compiled)
        },
        |_plan| Ok(Some(sample_admitted_plan(AdmissionPhase::Plan))),
        |plan| {
            assert!(plan.route.uses_shared_generator_cache);
            Box::pin(async {
                Ok(CacheAcquisition {
                    handle: "shared-cache:pat3_demo_z_image",
                    cache_state: MemoryCacheState::Warm,
                })
            })
        },
        |_plan, cache_state| {
            assert_eq!(cache_state, MemoryCacheState::Warm);
            Ok(Some(sample_admitted_plan(AdmissionPhase::Run)))
        },
        |_plan, handle| {
            assert_eq!(handle, "shared-cache:pat3_demo_z_image");
            let cancel = CancelFlag::new();
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            let producer = tokio::spawn(async move {
                tx.send(StreamEvent::Loading {
                    index: 0,
                    phase: LoadPhase::Renderer,
                })
                .await
                .unwrap();
                tx.send(StreamEvent::Step {
                    index: 0,
                    current: 1,
                    total: 4,
                })
                .await
                .unwrap();
                tx.send(StreamEvent::Preview {
                    index: 0,
                    frame: sample_preview_frame(2, 4),
                })
                .await
                .unwrap();
                tx.send(StreamEvent::Decoding { index: 0 }).await.unwrap();
                let mut facts = JsonObject::new();
                facts.insert(
                    "workerExecutionReport".into(),
                    json!({"route": "pat3_demo_z_image", "adapter": "mlx_z_image", "steps": 4}),
                );
                tx.send(StreamEvent::ImageFacts { index: 0, facts })
                    .await
                    .unwrap();
                tx.send(StreamEvent::Image {
                    index: 0,
                    seed: Some(7066),
                    width: 4,
                    height: 4,
                    pixels: vec![42u8; 4 * 4 * 3],
                    face_likeness: None,
                })
                .await
                .unwrap();
                Ok(())
            });
            Ok(SpawnedGenerationStream {
                cancel,
                rx,
                producer,
            })
        },
        &mut control,
        &mut sink,
        &mut publisher,
        &recovery,
    )
    .await
    .expect("PAT-3 unseen model completes canonical GenerationLane pipeline");

    assert!(recorded_compiled_plan.load(Ordering::SeqCst));
    assert_eq!(sink.stream_completed_steps, Some(Some(4)));
    assert!(
        !sink.progress_updates.is_empty(),
        "expected progress updates from Loading/Step/Preview/Decoding stream events"
    );
    let GenerationOutcome::Completed(mut receipt) = outcome else {
        panic!("expected Completed outcome for pat3_demo_z_image");
    };
    assert_eq!(
        receipt.stages,
        vec![
            GenerationStage::PlanValidate,
            GenerationStage::ModelSpecSnapshot,
            GenerationStage::Route,
            GenerationStage::CompileRenderPlan,
            GenerationStage::AdmitPlan,
            GenerationStage::AcquireCache,
            GenerationStage::AdmitRun,
            GenerationStage::ConsumeStream,
            GenerationStage::BuildReceipt,
            GenerationStage::CommitTerminal,
        ]
    );
    assert_eq!(receipt.asset_writes.len(), 1);
    assert_eq!(
        receipt.asset_writes[0]["workerExecutionReport"]["route"],
        "pat3_demo_z_image"
    );

    // Zero public files before explicit staged promotion; manifest verifies SHA-256 and promotes.
    assert!(!project_path.join("assets").exists());
    let verified = stager
        .lock()
        .unwrap()
        .verify_and_hash_manifest(&receipt.asset_writes)
        .expect("staged PAT-3 artifact hashes and verifies");
    assert_eq!(verified.len(), 1);
    stager.lock().unwrap().mark_committed();
    for fact in &mut receipt.asset_writes {
        promote_asset_write_staged_files(&project_path, "job-pat3-image", Some("att-pat3-1"), fact)
            .expect("promote PAT-3 staged output");
    }
    assert_eq!(
        std::fs::read(project_path.join("assets/images/pat3/pat3_asset_0.rgb")).unwrap(),
        vec![42u8; 4 * 4 * 3]
    );

    // 3. StagedAssetAttemptPublisher enforces fail-closed pre-commit verification for unseen
    //    PAT-3 outputs before any network POST and cleans owned attempt staging.
    let bad_stager = shared_stager(AttemptOutputStager::new(
        project_path.clone(),
        "job-pat3-missing",
        "att-pat3-missing",
        "worker-pat3",
        "fin-pat3-missing",
    ));
    let missing_rel = format!(
        "{}/assets/images/pat3/missing.rgb",
        attempt_staging_dir_rel("job-pat3-missing", "att-pat3-missing").unwrap()
    );
    let settings = crate::tests::test_settings("http://127.0.0.1:1".into(), None);
    let api = crate::ApiClient::new(&settings);
    let mut staged_publisher = StagedAssetAttemptPublisher::new(
        &api,
        "job-pat3-missing",
        Some("mlx"),
        "PAT-3 image generation canceled.",
        Some(JsonObject::new()),
        Some(bad_stager),
    );
    let bad_err = commit_staged_generation_outcome(
        image_plan,
        "Generated 1 PAT-3 image.".into(),
        vec![json!({
            "assetId": "pat3_missing",
            "type": "image",
            "mediaPath": "assets/images/pat3/missing.rgb",
            STAGED_MEDIA_PATH_KEY: missing_rel,
        })],
        vec![],
        &mut staged_publisher,
    )
    .await
    .expect_err("missing staged artifact must fail closed before commit POST");
    assert!(
        bad_err.to_string().contains("staged file missing"),
        "{bad_err}"
    );
}

#[tokio::test]
async fn single_shot_supervision_adapter_covers_success_error_cancel_panic_and_poison() {
    use super::consumer::{supervise_single_shot_task_with_hooks, SingleShotSupervisionConfig};

    let fast_policy = WatchdogPolicy {
        heartbeat_interval: Duration::from_millis(10),
        progress_tick_interval: None,
        cancel_poll_min_interval: Duration::ZERO,
        stall_timeout: None,
        load_stall_timeout: None,
        stall_grace: None,
    };

    // 1. Success path returns the typed value without firing cancel hooks.
    {
        let mut control = FakeStreamControl::new();
        let recovery = MlxWorkerRecovery::new();
        let detected = Arc::new(AtomicUsize::new(0));
        let canceled = Arc::new(AtomicUsize::new(0));
        let d = detected.clone();
        let c = canceled.clone();
        let task =
            tokio::spawn(async move { Ok::<_, WorkerError>(("mask-bytes".to_owned(), 64u32)) });
        let config = SingleShotSupervisionConfig::new(
            "test single-shot",
            "Test task canceled.",
            "test task produced no value",
            fast_policy,
        );
        let value = supervise_single_shot_task_with_hooks(
            config,
            task,
            &mut control,
            &recovery,
            move || {
                let d = d.clone();
                async move {
                    d.fetch_add(1, Ordering::SeqCst);
                }
            },
            move |_msg| {
                let c = c.clone();
                async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }
            },
        )
        .await
        .expect("single-shot success");
        assert_eq!(value, ("mask-bytes".to_owned(), 64));
        assert_eq!(detected.load(Ordering::SeqCst), 0);
        assert_eq!(canceled.load(Ordering::SeqCst), 0);
    }

    // 2. Task error propagates directly.
    {
        let mut control = FakeStreamControl::new();
        let recovery = MlxWorkerRecovery::new();
        let task = tokio::spawn(async move {
            Err::<u32, WorkerError>(WorkerError::Engine("synthetic single-shot boom".into()))
        });
        let config = SingleShotSupervisionConfig::new(
            "test single-shot",
            "Test task canceled.",
            "test task produced no value",
            fast_policy,
        );
        let err = supervise_single_shot_task_with_hooks(
            config,
            task,
            &mut control,
            &recovery,
            || async {},
            |_msg| async { Ok(()) },
        )
        .await
        .expect_err("task error must propagate");
        assert!(
            matches!(err, WorkerError::Engine(ref msg) if msg == "synthetic single-shot boom"),
            "unexpected error: {err:?}"
        );
    }

    // 3. Cooperative cancel trips the caller's CancelFlag, invokes on_cancel_detected and
    //    on_canceled, and returns WorkerError::Canceled with the configured cancel_message.
    {
        let mut control = FakeStreamControl::new();
        let cancel_req = control.cancel_requested.clone();
        let recovery = MlxWorkerRecovery::new();
        let cancel = CancelFlag::new();
        let task_cancel = cancel.clone();
        let detected = Arc::new(AtomicUsize::new(0));
        let canceled_msgs = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let d = detected.clone();
        let cm = canceled_msgs.clone();
        let task = tokio::spawn(async move {
            cancel_req.store(true, Ordering::SeqCst);
            while !task_cancel.is_cancelled() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            Ok::<_, WorkerError>(99u32)
        });
        let config = SingleShotSupervisionConfig::new(
            "test cooperative task",
            "Cooperative single-shot canceled.",
            "no output",
            fast_policy,
        )
        .with_cancel(cancel.clone());
        let err = supervise_single_shot_task_with_hooks(
            config,
            task,
            &mut control,
            &recovery,
            move || {
                let d = d.clone();
                async move {
                    d.fetch_add(1, Ordering::SeqCst);
                }
            },
            move |msg| {
                let cm = cm.clone();
                async move {
                    cm.lock().unwrap().push(msg);
                    Ok(())
                }
            },
        )
        .await
        .expect_err("cooperative cancel must return Canceled");
        assert!(cancel.is_cancelled());
        assert_eq!(detected.load(Ordering::SeqCst), 1);
        assert_eq!(
            canceled_msgs.lock().unwrap().as_slice(),
            &["Cooperative single-shot canceled."]
        );
        assert!(
            matches!(err, WorkerError::Canceled(ref msg) if msg == "Cooperative single-shot canceled."),
            "unexpected error: {err:?}"
        );
    }

    // 4. Non-cooperative cancel (cancel: None) discards the late task result and calls on_canceled.
    {
        let mut control = FakeStreamControl::new();
        control.cancel_requested.store(true, Ordering::SeqCst);
        let recovery = MlxWorkerRecovery::new();
        let canceled = Arc::new(AtomicUsize::new(0));
        let c = canceled.clone();
        let task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(35)).await;
            Ok::<_, WorkerError>(123u32)
        });
        let config = SingleShotSupervisionConfig::new(
            "non-cooperative task",
            "Non-cooperative task canceled.",
            "no output",
            fast_policy,
        );
        let err = supervise_single_shot_task_with_hooks(
            config,
            task,
            &mut control,
            &recovery,
            || async {},
            move |_msg| {
                let c = c.clone();
                async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }
            },
        )
        .await
        .expect_err("non-cooperative cancel must discard result and return Canceled");
        assert_eq!(canceled.load(Ordering::SeqCst), 1);
        assert!(
            matches!(err, WorkerError::Canceled(ref msg) if msg == "Non-cooperative task canceled."),
            "unexpected error: {err:?}"
        );
    }

    // 5. Task panic maps through task_join_error with the configured task_label.
    {
        let mut control = FakeStreamControl::new();
        let recovery = MlxWorkerRecovery::new();
        let task: tokio::task::JoinHandle<WorkerResult<u32>> =
            tokio::spawn(async move { panic!("single-shot panic fixture") });
        let config = SingleShotSupervisionConfig::new(
            "labelled panic task",
            "Canceled.",
            "no output",
            fast_policy,
        );
        let err = supervise_single_shot_task_with_hooks(
            config,
            task,
            &mut control,
            &recovery,
            || async {},
            |_msg| async { Ok(()) },
        )
        .await
        .expect_err("panic must surface as task join error");
        assert!(
            err.to_string().contains("labelled panic task"),
            "error should include task_label: {err}"
        );
    }

    // 6. Fatal ProcessPoisoned racing with cancel takes precedence over terminal Canceled.
    {
        let mut control = FakeStreamControl::new();
        control.cancel_requested.store(true, Ordering::SeqCst);
        let recovery = MlxWorkerRecovery::new();
        let cancel = CancelFlag::new();
        let task_cancel = cancel.clone();
        let canceled = Arc::new(AtomicUsize::new(0));
        let c = canceled.clone();
        let task = tokio::spawn(async move {
            while !task_cancel.is_cancelled() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            Err::<u32, WorkerError>(WorkerError::ProcessPoisoned("metal device lost".into()))
        });
        let config = SingleShotSupervisionConfig::new(
            "poisoned task",
            "Canceled.",
            "no output",
            fast_policy,
        )
        .with_cancel(cancel);
        let err = supervise_single_shot_task_with_hooks(
            config,
            task,
            &mut control,
            &recovery,
            || async {},
            move |_msg| {
                let c = c.clone();
                async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }
            },
        )
        .await
        .expect_err("ProcessPoisoned must not be masked by cancel");
        assert_eq!(
            canceled.load(Ordering::SeqCst),
            0,
            "ProcessPoisoned must not emit terminal Canceled"
        );
        assert!(
            matches!(err, WorkerError::ProcessPoisoned(ref detail) if detail == "metal device lost"),
            "unexpected error: {err:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stalled_async_wrapper_around_wedged_cache_thread_triggers_abandon_exit() {
    use crate::generation_lane::consumer::{
        consume_stream_events_with_abandon_handler, StallWatchdogMeta, StreamConsumerConfig,
    };

    // 1. Positive control: an async producer wrapper awaiting non-cooperative cache-thread work
    //    (the exact shape of `video_jobs/wan.rs::generate_video_using`) is aborted after
    //    `stall_grace`, yielding `Some(Err(JoinError::Cancelled))`. The abandon exit handler MUST
    //    still fire with exit code 70 so the supervisor restarts the worker rather than leaving
    //    the underlying cache thread permanently wedged.
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<WorkerResult<()>>();
    let bg_thread = std::thread::spawn(move || {
        let _ = release_rx.recv_timeout(Duration::from_secs(5));
        let _ = done_tx.send(Ok(()));
    });
    let cancel = CancelFlag::new();
    let (_tx, rx) = tokio::sync::mpsc::channel::<StreamEvent>(4);
    let producer = tokio::spawn(async move {
        done_rx
            .await
            .map_err(|_| WorkerError::Engine("cache thread dropped".into()))?
    });
    let watchdog = WatchdogPolicy {
        heartbeat_interval: Duration::from_secs(60),
        cancel_poll_min_interval: Duration::from_secs(60),
        progress_tick_interval: None,
        load_stall_timeout: Some(Duration::from_millis(30)),
        stall_timeout: Some(Duration::from_millis(30)),
        stall_grace: Some(Duration::from_millis(30)),
    };
    let config = StreamConsumerConfig::for_video(
        watchdog,
        "Video canceled.",
        Some(StallWatchdogMeta {
            job_id: "job-stalled-wrapper".to_owned(),
            engine_id: "wan".to_owned(),
            exit_on_abandon: Some(70),
        }),
    );
    let mut control = FakeStreamControl::new();
    let mut sink = FakeOutputSink::default();
    let recovery = MlxWorkerRecovery::new();
    let mut abandon_code: Option<i32> = None;

    let err = consume_stream_events_with_abandon_handler(
        config,
        rx,
        cancel.clone(),
        producer,
        &mut control,
        &mut sink,
        &recovery,
        |code| abandon_code = Some(code),
    )
    .await
    .expect_err("stalled video producer must return an Engine stall error");

    let _ = release_tx.send(());
    let _ = bg_thread.join();

    assert!(cancel.is_cancelled());
    assert!(
        matches!(err, WorkerError::Engine(ref msg) if msg.contains("stalled")),
        "expected stall error, got {err:?}"
    );
    assert_eq!(
        abandon_code,
        Some(70),
        "exceeding stall_grace on a wedged async producer wrapper must invoke exit_on_abandon(70)"
    );

    // 2. Negative control: when the async producer wrapper responds to cancellation within
    //    `stall_grace`, `exit_on_abandon` must NOT fire.
    let cancel = CancelFlag::new();
    let task_cancel = cancel.clone();
    let (_tx, rx) = tokio::sync::mpsc::channel::<StreamEvent>(4);
    let producer = tokio::spawn(async move {
        while !task_cancel.is_cancelled() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        Err(WorkerError::Canceled("stopped cleanly".into()))
    });
    let watchdog = WatchdogPolicy {
        heartbeat_interval: Duration::from_secs(60),
        cancel_poll_min_interval: Duration::from_secs(60),
        progress_tick_interval: None,
        load_stall_timeout: Some(Duration::from_millis(30)),
        stall_timeout: Some(Duration::from_millis(30)),
        stall_grace: Some(Duration::from_millis(250)),
    };
    let config = StreamConsumerConfig::for_video(
        watchdog,
        "Video canceled.",
        Some(StallWatchdogMeta {
            job_id: "job-cooperative-wrapper".to_owned(),
            engine_id: "wan".to_owned(),
            exit_on_abandon: Some(70),
        }),
    );
    let mut control = FakeStreamControl::new();
    let mut sink = FakeOutputSink::default();
    let mut abandon_code: Option<i32> = None;

    let _ = consume_stream_events_with_abandon_handler(
        config,
        rx,
        cancel,
        producer,
        &mut control,
        &mut sink,
        &recovery,
        |code| abandon_code = Some(code),
    )
    .await
    .expect_err("stalled video producer returns error even when it exits within grace");
    assert_eq!(
        abandon_code, None,
        "producer exiting within stall_grace must not trigger abandon exit"
    );
}

#[test]
fn coalesced_monotonic_progress_prevents_regression_when_tick_overtakes_queued_event() {
    use crate::generation_lane::consumer::CoalescedMonotonicProgress;

    let mut gate = CoalescedMonotonicProgress::new(Duration::from_secs(60));

    // Tick fires first and observes the newer `latest_progress` slot (0.20028) before an older
    // buffered `StageProgress` event (0.20017) is drained from the channel.
    let tick = gate
        .select_tick(Some((0.20028, "Planning (step 20028)".to_owned())))
        .expect("initial tick must post");
    assert_eq!(tick.0, 0.20028);
    gate.mark_sent(tick);

    // An immediate duplicate tick within the interval is coalesced away.
    assert!(
        gate.select_tick(Some((0.25, "Planning (step 25000)".to_owned())))
            .is_none(),
        "ticks within interval must be coalesced"
    );

    // Older queued event arrives while latest_progress is still 0.20028 -> rejected (no regression).
    assert!(
        gate.select_event(
            (0.20017, "Planning (step 20017)".to_owned()),
            Some((0.20028, "Planning (step 20028)".to_owned())),
        )
        .is_none(),
        "stale queued event after tick overtake must not regress progress or duplicate"
    );

    // Older queued event with no latest slot at all is still rejected by monotonic guard.
    assert!(
        gate.select_event((0.20017, "Planning (step 20017)".to_owned()), None)
            .is_none(),
        "decreasing fraction must be rejected even without a latest slot"
    );

    // Older queued event arrives after latest_progress moved forward to 0.25 -> prefers fresher 0.25.
    let forwarded = gate
        .select_event(
            (0.21, "Planning (step 21000)".to_owned()),
            Some((0.25, "Planning (step 25000)".to_owned())),
        )
        .expect("fresher latest slot should advance progress");
    assert_eq!(forwarded, (0.25, "Planning (step 25000)".to_owned()));
    gate.mark_sent(forwarded);

    // Final flush bypasses the tick interval throttle and sends the final state once.
    let final_update = gate
        .select_final(Some((0.30, "Planning (done)".to_owned())))
        .expect("final flush must bypass tick throttle");
    assert_eq!(final_update, (0.30, "Planning (done)".to_owned()));
    gate.mark_sent(final_update);
    assert!(
        gate.select_final(Some((0.30, "Planning (done)".to_owned())))
            .is_none(),
        "duplicate final flush must be suppressed"
    );
}
