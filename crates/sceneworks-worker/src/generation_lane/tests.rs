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
    consume_stream_events, StreamConsumeOutcome, StreamConsumerConfig, StreamEvent,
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

    // Live preview arrived on step 2 and was cleared before final image completion.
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
    assert!(
        sink.progress_updates.last().unwrap().preview.is_none(),
        "final image progress must not carry a stale interim preview"
    );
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
