//! Shared generation lane (`SW-7057` / `LANE-1`, `LANE-3`, `LANE-4`, `PIPE-12`).
//!
//! Executes generation jobs through one canonical pipeline:
//! `plan/upgrade/validate -> ModelSpec snapshot -> route -> compile RenderPlan (or direct)
//! -> admit(Plan) -> generator_cache acquire -> admit(Run)
//! -> shared StreamSupervisor-backed event consumer -> OutputSink -> terminal receipt & commit`.
//!
//! # Frozen seams for parallel work
//! - **SW-7058 (data-driven routing / `LANE-2`)**: [`GenerationRouteTarget`], [`RenderPlanMode`],
//!   and [`RouteResolver`] define the route-resolution boundary consumed by [`GenerationLane`].
//! - **SW-7059 (attempt-owned staging & atomic commit / `LANE-4`)**: [`OutputSink`],
//!   [`AttemptPublisher`], [`StagedOutputInput`], [`StagedOutputArtifact`], [`TerminalReceipt`],
//!   and [`GenerationOutcome`] freeze the output/publication boundary so attempt-scoped staging
//!   and atomic commit drop in without altering the shared consumer or lane driver.

pub(crate) mod consumer;
pub(crate) mod image_adapter;
pub(crate) mod modality_resolvers;
pub(crate) mod route_resolver;
pub(crate) mod staging;
pub(crate) mod video_adapter;

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use gen_core::CancelFlag;
use sceneworks_core::admission::AdmittedPlan;
use sceneworks_core::checkpoint_weight_facts::CheckpointWeightFactsV1;
use sceneworks_core::contracts::{JobStatus, JobType, JsonObject, ProgressStage};
use sceneworks_core::execution_receipt::WorkerExecutionReceipt;
use sceneworks_core::job_classification::{
    classify_job_type, JobClassification, JobExecutionClass,
};
use sceneworks_core::registry::{builtin_model_spec, ModelSpec};
use serde_json::Value;

use crate::stream_supervision::StreamControl;
use crate::{progress_report_interval, Settings, WorkerError, WorkerResult};

use self::consumer::{
    consume_stream_events, StreamConsumeOutcome, StreamConsumerConfig, StreamEvent,
};

/// Object-safe boxed future used by frozen async trait boundaries (`SW-7057` / `SW-7059`).
pub(crate) type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Canonical stage vocabulary recorded by [`GenerationLane`] execution traces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)] // Frozen SW-7058 / SW-7059 stage vocabulary; some variants are only produced by run_pipeline.
pub(crate) enum GenerationStage {
    PlanValidate,
    ModelSpecSnapshot,
    Route,
    CompileRenderPlan,
    DirectExecution,
    AdmitPlan,
    AcquireCache,
    AdmitRun,
    ConsumeStream,
    BuildReceipt,
    CommitTerminal,
}

/// Whether the selected route compiles a pre-load `gen_core::RenderPlan` or executes directly
/// against its backend provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)] // CompileRenderPlan is only constructed on native_lane builds and tests.
pub(crate) enum RenderPlanMode {
    CompileRenderPlan,
    Direct,
}

/// Route resolution result handed into [`GenerationLane`] (`LANE-2` seam for SW-7058).
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(dead_code)] // Frozen SW-7058 route-target seam fields.
pub(crate) struct GenerationRouteTarget {
    pub(crate) model_id: String,
    pub(crate) engine_id: String,
    pub(crate) backend: String,
    pub(crate) route_name: String,
    pub(crate) adapter_label: String,
    pub(crate) expected_outputs: u32,
    pub(crate) render_plan_mode: RenderPlanMode,
    pub(crate) uses_shared_generator_cache: bool,
}

/// Pure route-resolution boundary designed for SW-7058's data-driven routing table (`LANE-2`).
pub(crate) trait RouteResolver<Req>: Send + Sync {
    fn resolve(
        &self,
        request: &Req,
        model_spec: Option<&'static ModelSpec>,
    ) -> WorkerResult<GenerationRouteTarget>;
}

/// Watchdog and cadence policy parameterizing the shared `StreamSupervisor`-backed consumer
/// (`LANE-4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)] // Fields are consumed by consumer.rs (native_lane / tests / SW-7058 / SW-7062).
pub(crate) struct WatchdogPolicy {
    /// Heartbeat interval pumped by [`crate::stream_supervision::StreamSupervisor`].
    pub(crate) heartbeat_interval: Duration,
    /// Optional periodic progress tick interval forwarded by `StreamSupervisor`.
    pub(crate) progress_tick_interval: Option<Duration>,
    /// Minimum interval between step-driven cancel peeks (heartbeat ticks still check cancel).
    pub(crate) cancel_poll_min_interval: Duration,
    /// Optional stall timeout when no stream event arrives while the producer is active.
    /// `None` preserves silent cold-load behavior where multi-GB model loads run between heartbeats.
    pub(crate) stall_timeout: Option<Duration>,
    /// Optional separate stall timeout before the first denoise step arrives (covers cold loads
    /// and preparation phases whose budgets differ from step-to-step timeouts, e.g. video).
    /// When `None`, `stall_timeout` applies to both pre-step and post-step phases.
    pub(crate) load_stall_timeout: Option<Duration>,
    /// Optional cooperative grace window to wait for producer wind-down after a stall trips
    /// cancellation before abandoning a wedged native task.
    pub(crate) stall_grace: Option<Duration>,
}

impl WatchdogPolicy {
    pub(crate) fn for_settings(settings: &Settings) -> Self {
        Self {
            heartbeat_interval: progress_report_interval(settings),
            progress_tick_interval: None,
            cancel_poll_min_interval: Duration::from_secs(2),
            stall_timeout: None,
            load_stall_timeout: None,
            stall_grace: None,
        }
    }

    #[allow(dead_code)] // Used by video/sensenova/tests across platforms.
    pub(crate) fn with_stall_timeout(mut self, timeout: Duration) -> Self {
        self.stall_timeout = Some(timeout);
        self
    }

    #[allow(dead_code)] // Used by video_jobs/wan.rs (`native_lane`) and tests.
    pub(crate) fn with_load_and_step_stall_timeout(
        mut self,
        load_timeout: Duration,
        step_timeout: Duration,
    ) -> Self {
        self.load_stall_timeout = Some(load_timeout);
        self.stall_timeout = Some(step_timeout);
        self
    }

    #[allow(dead_code)] // Used by video_jobs/wan.rs (`native_lane`) and tests.
    pub(crate) fn with_stall_grace(mut self, grace: Duration) -> Self {
        self.stall_grace = Some(grace);
        self
    }

    pub(crate) fn with_progress_tick(mut self, interval: Duration) -> Self {
        self.progress_tick_interval = Some(interval);
        self
    }

    pub(crate) fn with_cancel_poll_min_interval(mut self, interval: Duration) -> Self {
        self.cancel_poll_min_interval = interval;
        self
    }
}

/// Typed outputs produced by a generation run (`PIPE-12`).
#[derive(Clone, Debug, PartialEq)]
#[allow(dead_code)] // Video/Audio/Interleaved/Vector/Latents are part of the frozen PIPE-12 seam.
pub(crate) enum TypedGenerationOutput {
    Images {
        count: usize,
        width: u32,
        height: u32,
    },
    ImagesRgba {
        count: usize,
        width: u32,
        height: u32,
    },
    Video {
        frames: u32,
        fps: f32,
        has_audio: bool,
    },
    Audio {
        sample_rate: u32,
        channels: u16,
        duration_ms: u64,
    },
    Interleaved {
        text_segments: usize,
        image_count: usize,
    },
    Vector {
        svg_bytes: usize,
        has_preview: bool,
    },
    Latents {
        tensor_count: usize,
    },
}

/// Typed execution report returned directly from a generation run rather than read via `&self`
/// getters (`PIPE-12`).
#[derive(Clone, Debug, Default)]
#[allow(dead_code)] // Frozen PIPE-12 / SW-7059 / SW-7062 seam fields.
pub(crate) struct GenerationExecutionReport {
    pub(crate) effective_steps: Option<u32>,
    pub(crate) actual_outer_steps: u32,
    pub(crate) reported_final_steps: Option<u32>,
    pub(crate) chunks_delivered: u64,
    pub(crate) terminal_chunk_delivered: bool,
    pub(crate) outputs: Vec<TypedGenerationOutput>,
    pub(crate) asset_writes: Vec<Value>,
    pub(crate) warnings: Vec<String>,
    pub(crate) phase_load_ms: Option<u64>,
    pub(crate) phase_sample_ms: Option<u64>,
    pub(crate) phase_decode_ms: Option<u64>,
    pub(crate) execution_reports: BTreeMap<usize, Value>,
    pub(crate) execution_stages: BTreeMap<usize, Value>,
    pub(crate) progress_ticks: usize,
}

/// Structured live preview frame passed to an [`OutputSink`] (`LANE-4`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(dead_code)] // Frozen SW-7059 OutputSink seam; unused in non-native Linux lib builds.
pub(crate) struct LivePreviewFrame {
    pub(crate) item_index: usize,
    pub(crate) current: u32,
    pub(crate) total: u32,
    pub(crate) data_url: String,
}

/// Non-terminal progress update emitted by the shared consumer to an [`OutputSink`].
#[derive(Clone, Debug)]
#[allow(dead_code)] // Frozen SW-7059 OutputSink seam; unused in non-native Linux lib builds.
pub(crate) struct ProgressUpdate {
    pub(crate) status: JobStatus,
    pub(crate) stage: ProgressStage,
    pub(crate) progress: f64,
    pub(crate) message: String,
    /// `true` on per-step ticks so sinks can emit an O(1) slim step payload with live preview
    /// instead of re-sending accumulated `assetWrites`.
    pub(crate) slim_step: bool,
    pub(crate) preview: Option<LivePreviewFrame>,
}

/// Item payload handed to [`OutputSink::stage_output`] before publication.
#[derive(Clone, Debug)]
#[allow(dead_code)] // Frozen SW-7059 OutputSink seam; unused in non-native Linux lib builds.
pub(crate) enum StagedOutputInput {
    ImagePixels {
        index: usize,
        seed: Option<i64>,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
        raw_settings: JsonObject,
        execution_report: Option<Value>,
        execution_stages: Option<Value>,
    },
    PrewrittenAsset {
        index: usize,
        fact: JsonObject,
        output: TypedGenerationOutput,
    },
}

/// Artifact staged by [`OutputSink::stage_output`].
#[derive(Clone, Debug)]
#[allow(dead_code)] // Frozen SW-7059 OutputSink seam fields.
pub(crate) struct StagedOutputArtifact {
    pub(crate) index: usize,
    pub(crate) fact: Value,
    pub(crate) output: TypedGenerationOutput,
}

/// Terminal receipt committed at job completion (`LANE-4`, `PIPE-12`).
#[derive(Clone, Debug)]
#[allow(dead_code)] // Frozen SW-7059 AttemptPublisher seam fields.
pub(crate) struct TerminalReceipt {
    pub(crate) job_id: String,
    pub(crate) attempt_id: Option<String>,
    pub(crate) message: String,
    pub(crate) warnings: Vec<String>,
    pub(crate) asset_writes: Vec<Value>,
    pub(crate) execution_receipt: Option<WorkerExecutionReceipt>,
    pub(crate) report: GenerationExecutionReport,
    pub(crate) stages: Vec<GenerationStage>,
}

/// Outcome returned from [`GenerationLane`] execution.
#[derive(Clone, Debug)]
#[allow(dead_code)] // Frozen SW-7059 outcome seam fields.
pub(crate) enum GenerationOutcome {
    Completed(Box<TerminalReceipt>),
    Canceled {
        message: String,
        partial_asset_writes: Vec<Value>,
        stages: Vec<GenerationStage>,
    },
}

/// Plan artifact produced by [`GenerationLane::plan`] before loading weights.
#[derive(Clone, Debug)]
#[allow(dead_code)] // Frozen SW-7058 / SW-7059 plan seam fields.
pub(crate) struct GenerationLanePlan {
    pub(crate) job_id: String,
    pub(crate) job_type: JobType,
    pub(crate) classification: JobClassification,
    pub(crate) model_spec: Option<&'static ModelSpec>,
    pub(crate) route: GenerationRouteTarget,
    pub(crate) compiled_render_plan: Option<Box<gen_core::RenderPlan>>,
    pub(crate) plan_admission: Option<AdmittedPlan>,
    pub(crate) run_admission: Option<AdmittedPlan>,
    pub(crate) watchdog: WatchdogPolicy,
    pub(crate) stages: Vec<GenerationStage>,
}

/// Worker-owned provenance keys that must never survive from a client/replayed `advanced`
/// payload into persisted item `rawAdapterSettings` (`SW-7057`, sc-25681, epic 25899).
#[allow(dead_code)] // Consumed by consumer.rs and OutputSink::prepare_item_raw_settings.
pub(crate) const WORKER_OWNED_PROVENANCE_KEYS: &[&str] = &[
    "generationWarnings",
    "adapterApply",
    crate::image_jobs::PREFIX_KV_CACHE_RESULT_KEY,
    sceneworks_core::options::pag::PAG_REPORT_KEY,
    sceneworks_core::options::pag::PAG_REPORT_SNAKE_KEY,
    sceneworks_core::options::nag::NAG_REPORT_KEY,
    sceneworks_core::options::nag::NAG_REPORT_SNAKE_KEY,
    sceneworks_core::options::step_cache::STEP_CACHE_REPORT_KEY,
    sceneworks_core::options::step_cache::STEP_CACHE_REPORT_SNAKE_KEY,
    "flux3ReferenceEditing",
    "flux3Layout",
];

/// Strip all worker-owned provenance keys from `raw_settings`.
#[allow(dead_code)] // Consumed by consumer.rs and scrub_and_merge_item_raw_settings.
pub(crate) fn scrub_worker_owned_provenance_keys(raw_settings: &mut JsonObject) {
    for &key in WORKER_OWNED_PROVENANCE_KEYS {
        raw_settings.remove(key);
    }
}

/// Merge worker-authored per-item facts into `target`, appending `generationWarnings` arrays
/// instead of overwriting earlier warnings from the same item.
#[allow(dead_code)] // Consumed by consumer.rs and scrub_and_merge_item_raw_settings.
pub(crate) fn merge_trusted_item_facts(target: &mut JsonObject, facts: JsonObject) {
    for (key, value) in facts {
        if key == "generationWarnings" {
            if let (Some(Value::Array(existing)), Value::Array(incoming)) =
                (target.get_mut(&key), &value)
            {
                existing.extend(incoming.iter().cloned());
                continue;
            }
        }
        target.insert(key, value);
    }
}

/// Cross-platform provenance scrubber and fact merger shared by [`consumer::consume_stream_events`]
/// and [`OutputSink::prepare_item_raw_settings`] so no [`OutputSink`] implementation can admit
/// forged client provenance keys.
#[allow(dead_code)] // Consumed by OutputSink::prepare_item_raw_settings; dead on non-native Linux lib builds.
pub(crate) fn scrub_and_merge_item_raw_settings(
    raw_settings: &mut JsonObject,
    pending_facts: Option<JsonObject>,
    checkpoint_facts: Option<&CheckpointWeightFactsV1>,
) {
    scrub_worker_owned_provenance_keys(raw_settings);
    if let Some(facts) = pending_facts {
        merge_trusted_item_facts(raw_settings, facts);
    }
    crate::checkpoint_weight_facts_host::insert_facts_into_raw_settings(
        raw_settings,
        checkpoint_facts,
    );
}

/// Frozen output-sink boundary for the shared event consumer (`SW-7057` -> `SW-7059`).
///
/// SW-7057 ships [`image_adapter::LegacyImageOutputSink`] preserving existing image write,
/// preview, progress, and metrics behavior. SW-7059 swaps in attempt-owned staging without
/// changing the shared consumer or generation lane core.
#[allow(dead_code)] // Frozen SW-7059 OutputSink seam; unused in non-native Linux lib builds.
pub(crate) trait OutputSink: Send {
    /// Record an item-start lifecycle marker (e.g. `image_inference_start`).
    fn on_item_started(&mut self, _index: usize) {}

    /// Observe a periodic progress tick when [`WatchdogPolicy::progress_tick_interval`] is set.
    fn on_progress_tick(&mut self) -> BoxFuture<'_, WorkerResult<()>> {
        Box::pin(async { Ok(()) })
    }

    /// Publish a non-terminal progress update (step, decoding, loading, upsampling, asset).
    fn on_progress(&mut self, update: ProgressUpdate) -> BoxFuture<'_, WorkerResult<()>>;

    /// Convert a provider-authored prompt-enhancement report into the persisted sidecar fact.
    fn build_prompt_enhancement_fact(
        &self,
        expected_prompt: &str,
        report: gen_core::PromptEnhancementReport,
    ) -> WorkerResult<Value> {
        Ok(serde_json::json!({
            "expectedPrompt": expected_prompt,
            "originalPrompt": report.original_prompt,
            "effectivePrompt": report.effective_prompt,
        }))
    }

    /// Scrub worker-owned provenance keys, then merge trusted per-item facts and measured
    /// checkpoint facts into per-item raw settings.
    fn prepare_item_raw_settings(
        &self,
        raw_settings: &mut JsonObject,
        pending_facts: Option<JsonObject>,
        checkpoint_facts: Option<&CheckpointWeightFactsV1>,
    ) {
        scrub_and_merge_item_raw_settings(raw_settings, pending_facts, checkpoint_facts);
    }

    /// Stage and record one completed output item (image pixels or prewritten asset fact).
    fn stage_output(
        &mut self,
        input: StagedOutputInput,
    ) -> BoxFuture<'_, WorkerResult<StagedOutputArtifact>>;

    /// Post a non-terminal "Cancelling…" acknowledgment when cancellation is first detected.
    fn on_cancel_detected(&mut self) -> BoxFuture<'_, ()>;

    /// Post the terminal `Canceled` status after the producer has joined.
    fn on_canceled(&mut self, message: &str) -> BoxFuture<'_, WorkerResult<()>>;

    /// Best-effort completion metrics hook called after clean stream exit.
    fn on_stream_completed(
        &mut self,
        _effective_steps: Option<u32>,
        _measured_checkpoint_facts: Option<&CheckpointWeightFactsV1>,
        _phase_metrics: Option<(Option<u64>, Option<u64>, Option<u64>)>,
    ) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }

    /// Access accumulated staged/written asset facts.
    fn asset_writes(&self) -> &[Value];
}

/// Reason an in-flight generation attempt was aborted before terminal commit (`SW-7057` / `SW-7059`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(dead_code)] // Frozen SW-7059 AttemptPublisher abort hook vocabulary.
pub(crate) enum AttemptAbortReason {
    Canceled { message: String },
    Failed { error: String },
}

/// Frozen terminal publication boundary for [`GenerationLane`] (`SW-7057` / `SW-7059`).
///
/// Implemented by [`image_adapter::AttemptImageAttemptPublisher`], detail, and vector publishers
/// for attempt-owned atomic commit, pre-commit manifest verification, and idempotent redelivery.
pub(crate) trait AttemptPublisher: Send {
    /// Optional claiming attempt identifier bound to this publication.
    fn attempt_id(&self) -> Option<String> {
        None
    }

    /// Build the verified execution receipt over staged outputs before commit.
    fn build_execution_receipt<'a>(
        &'a self,
        asset_writes: &'a [Value],
    ) -> BoxFuture<'a, WorkerResult<Option<WorkerExecutionReceipt>>>;

    /// Commit ordered outputs and terminal receipt, emitting completion after commit.
    fn commit_completed<'a>(
        &'a mut self,
        receipt: &'a TerminalReceipt,
    ) -> BoxFuture<'a, WorkerResult<()>>;

    /// Clean up attempt-owned staged artifacts when a run is canceled or fails before terminal
    /// commit (`SW-7059`). Legacy implementations inherit this default no-op.
    fn on_abort<'a>(&'a mut self, _reason: &'a AttemptAbortReason) -> BoxFuture<'a, ()> {
        Box::pin(async {})
    }
}

/// Result of acquiring a resident generator/session through the lane's cache seam (`LANE-3`).
#[allow(dead_code)] // Frozen seam consumed by GenerationLane::run_pipeline (SW-7058/SW-7059).
pub(crate) struct CacheAcquisition<H> {
    pub(crate) handle: H,
    pub(crate) cache_state: gen_core::MemoryCacheState,
}

/// Producer stream spawned after `admit(Run)` succeeds.
#[allow(dead_code)] // Frozen seam consumed by GenerationLane::run_pipeline (SW-7058/SW-7059).
pub(crate) struct SpawnedGenerationStream {
    pub(crate) cancel: CancelFlag,
    pub(crate) rx: tokio::sync::mpsc::Receiver<StreamEvent>,
    pub(crate) producer: tokio::task::JoinHandle<WorkerResult<()>>,
}

/// Shared generation lane coordinator (`SW-7057`).
pub(crate) struct GenerationLane;

impl GenerationLane {
    /// Look up the static build-time [`ModelSpec`] snapshot for `model_id` (`APPREG-1`).
    pub(crate) fn model_spec_snapshot(model_id: &str) -> Option<&'static ModelSpec> {
        builtin_model_spec(model_id)
    }

    /// Construct a validated [`GenerationLanePlan`] for a [`JobExecutionClass::GenerationLane`]
    /// job (`plan/validate -> ModelSpec snapshot -> route`).
    pub(crate) fn plan<Req, R: RouteResolver<Req>>(
        job_id: impl Into<String>,
        job_type: JobType,
        model_id: &str,
        request: &Req,
        resolver: &R,
        watchdog: WatchdogPolicy,
    ) -> WorkerResult<GenerationLanePlan> {
        let classification = classify_job_type(&job_type);
        if classification.execution_class != JobExecutionClass::GenerationLane {
            return Err(WorkerError::InvalidPayload(format!(
                "job type '{}' is classified as '{}', not generation_lane",
                job_type.as_str(),
                classification.execution_class.as_key()
            )));
        }
        let model_spec = Self::model_spec_snapshot(model_id);
        let route = resolver.resolve(request, model_spec)?;
        Ok(GenerationLanePlan {
            job_id: job_id.into(),
            job_type,
            classification,
            model_spec,
            route,
            compiled_render_plan: None,
            plan_admission: None,
            run_admission: None,
            watchdog,
            stages: vec![
                GenerationStage::PlanValidate,
                GenerationStage::ModelSpecSnapshot,
                GenerationStage::Route,
            ],
        })
    }

    /// Execute the canonical generation lane pipeline from a [`GenerationLanePlan`]:
    /// `compile RenderPlan (when supported else direct) -> admit(Plan) -> acquire cache ->
    /// admit(Run) -> StreamSupervisor-backed event consumer -> OutputSink -> terminal receipt &
    /// AttemptPublisher commit`.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) async fn run_pipeline<'a, H, S, P, Ctrl>(
        mut plan: GenerationLanePlan,
        consumer_config: StreamConsumerConfig,
        compile_render_plan: impl FnOnce(
            &GenerationLanePlan,
        ) -> WorkerResult<Option<gen_core::RenderPlan>>,
        admit_plan: impl FnOnce(&GenerationLanePlan) -> WorkerResult<Option<AdmittedPlan>>,
        acquire_cache: impl FnOnce(
            &GenerationLanePlan,
        ) -> BoxFuture<'a, WorkerResult<CacheAcquisition<H>>>,
        admit_run: impl FnOnce(
            &GenerationLanePlan,
            gen_core::MemoryCacheState,
        ) -> WorkerResult<Option<AdmittedPlan>>,
        spawn_stream: impl FnOnce(&GenerationLanePlan, H) -> WorkerResult<SpawnedGenerationStream>,
        control: &mut Ctrl,
        sink: &mut S,
        publisher: &mut P,
        recovery: &crate::mlx_worker_recovery::MlxWorkerRecovery,
    ) -> WorkerResult<GenerationOutcome>
    where
        S: OutputSink + ?Sized,
        P: AttemptPublisher + ?Sized,
        Ctrl: StreamControl + ?Sized,
    {
        let stage_result: WorkerResult<StreamConsumeOutcome> = async {
            // Stage 4: compile RenderPlan when supported, else direct.
            match plan.route.render_plan_mode {
                RenderPlanMode::CompileRenderPlan => {
                    plan.compiled_render_plan = compile_render_plan(&plan)?.map(Box::new);
                    plan.stages.push(GenerationStage::CompileRenderPlan);
                }
                RenderPlanMode::Direct => {
                    plan.stages.push(GenerationStage::DirectExecution);
                }
            }

            // Stage 5: Plan-phase admission before any cache/weight load.
            plan.plan_admission = admit_plan(&plan)?;
            plan.stages.push(GenerationStage::AdmitPlan);

            // Stage 6: Cache acquisition (`generator_cache` / cache owner).
            let acquired = acquire_cache(&plan).await?;
            plan.stages.push(GenerationStage::AcquireCache);

            // Stage 7: Run-phase admission against live cache state.
            plan.run_admission = admit_run(&plan, acquired.cache_state)?;
            plan.stages.push(GenerationStage::AdmitRun);

            // Stage 8: Spawn producer and drive the shared StreamSupervisor-backed event consumer.
            let spawned = spawn_stream(&plan, acquired.handle)?;
            plan.stages.push(GenerationStage::ConsumeStream);
            consume_stream_events(
                consumer_config,
                spawned.rx,
                spawned.cancel,
                spawned.producer,
                control,
                sink,
                recovery,
            )
            .await
        }
        .await;

        let consumed = match stage_result {
            Ok(consumed) => consumed,
            Err(err) => {
                let reason = AttemptAbortReason::Failed {
                    error: err.to_string(),
                };
                publisher.on_abort(&reason).await;
                return Err(err);
            }
        };

        match consumed {
            StreamConsumeOutcome::Canceled {
                message,
                partial_asset_writes,
            } => {
                let reason = AttemptAbortReason::Canceled {
                    message: message.clone(),
                };
                publisher.on_abort(&reason).await;
                Ok(GenerationOutcome::Canceled {
                    message,
                    partial_asset_writes,
                    stages: plan.stages,
                })
            }
            StreamConsumeOutcome::Completed(report) => {
                // Stage 9: Build terminal execution receipt over staged outputs.
                let asset_writes = report.asset_writes.clone();
                let execution_receipt = match publisher.build_execution_receipt(&asset_writes).await
                {
                    Ok(receipt) => receipt,
                    Err(err) => {
                        let reason = AttemptAbortReason::Failed {
                            error: err.to_string(),
                        };
                        publisher.on_abort(&reason).await;
                        return Err(err);
                    }
                };
                plan.stages.push(GenerationStage::BuildReceipt);

                let mut message = format!("Generated {} output(s).", plan.route.expected_outputs);
                if !report.warnings.is_empty() {
                    message.push_str(&format!(" Warning: {}", report.warnings.join(" ")));
                }
                plan.stages.push(GenerationStage::CommitTerminal);
                let receipt = TerminalReceipt {
                    job_id: plan.job_id.clone(),
                    attempt_id: publisher.attempt_id(),
                    message,
                    warnings: report.warnings.clone(),
                    asset_writes,
                    execution_receipt,
                    report,
                    stages: plan.stages,
                };

                // Stage 10: Commit terminal result & receipt through AttemptPublisher.
                if let Err(err) = publisher.commit_completed(&receipt).await {
                    let reason = AttemptAbortReason::Failed {
                        error: err.to_string(),
                    };
                    publisher.on_abort(&reason).await;
                    return Err(err);
                }
                Ok(GenerationOutcome::Completed(Box::new(receipt)))
            }
        }
    }
}

#[cfg(test)]
mod tests;
