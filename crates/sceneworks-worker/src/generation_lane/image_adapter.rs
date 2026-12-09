//! Image-lane adapter connecting `JobType::ImageGenerate` / `JobType::ImageEdit` to the shared
//! [`GenerationLane`] and `StreamSupervisor`-backed event consumer (`SW-7057` / AC2 & AC3).
//!
//! Provides the default legacy implementations of the frozen [`OutputSink`] and
//! [`AttemptPublisher`] traits so existing image request/response/preview/memory-strategy/receipt/
//! cancel/watchdog behavior is preserved 100% across MLX, Candle, and stub lanes while SW-7059
//! can swap in attempt-owned staging and atomic commit cleanly.

#[cfg(native_lane)]
use std::path::Path;

#[cfg(native_lane)]
use sceneworks_core::contracts::JsonObject;
use sceneworks_core::contracts::{JobSnapshot, JobStatus, ProgressStage};
use sceneworks_core::execution_receipt::WorkerExecutionReceipt;
use sceneworks_core::project_store::ProjectStore;
use sceneworks_core::registry::ModelSpec;
use serde_json::Value;

#[cfg(native_lane)]
use gen_core::CancelFlag;
#[cfg(native_lane)]
use sceneworks_core::checkpoint_weight_facts::CheckpointWeightFactsV1;
#[cfg(native_lane)]
use serde_json::json;

use crate::image_jobs::{image_execution_receipt, image_progress, streaming_result, ImagePlan};
#[cfg(native_lane)]
use crate::update_job;
use crate::{ApiClient, Settings, WorkerError, WorkerResult};

#[cfg(native_lane)]
use crate::image_jobs::memory::AutoTierStreamingDisclosure;
#[cfg(native_lane)]
use crate::stream_supervision::ApiStreamControl;

#[cfg(native_lane)]
use super::consumer::{
    consume_stream_events, StreamConsumeOutcome, StreamConsumerConfig, StreamEvent,
};
use super::staging::{
    handle_terminal_commit_error, is_cancel_requested_conflict, SharedAttemptStager,
};
use super::{
    AttemptAbortReason, AttemptPublisher, BoxFuture, GenerationExecutionReport, GenerationLanePlan,
    GenerationOutcome, GenerationRouteTarget, GenerationStage, RenderPlanMode, RouteResolver,
    TerminalReceipt,
};
#[cfg(native_lane)]
use super::{
    LivePreviewFrame, OutputSink, ProgressUpdate, StagedOutputArtifact, StagedOutputInput,
    TypedGenerationOutput, WatchdogPolicy,
};

/// Input handed to [`ImageRouteResolver`] to build a [`GenerationRouteTarget`].
#[derive(Clone, Debug)]
#[allow(dead_code)] // Retained for generation_lane unit tests and backward-compatible callers.
pub(crate) struct ImageRouteContext {
    pub(crate) model_id: String,
    pub(crate) engine_id: String,
    pub(crate) backend: String,
    pub(crate) route_name: String,
    pub(crate) adapter_label: String,
    pub(crate) expected_outputs: u32,
    pub(crate) render_plan_mode: RenderPlanMode,
    pub(crate) uses_shared_generator_cache: bool,
}

/// Default route resolver for image jobs, delegating to the data-driven
/// [`super::route_resolver::DataDrivenImageRouteResolver`] (`SW-7058` / `LANE-2`).
#[allow(dead_code)] // Retained for generation_lane unit tests and backward-compatible callers.
pub(crate) struct ImageRouteResolver;

impl RouteResolver<ImageRouteContext> for ImageRouteResolver {
    fn resolve(
        &self,
        request: &ImageRouteContext,
        model_spec: Option<&'static ModelSpec>,
    ) -> WorkerResult<GenerationRouteTarget> {
        let mut input = super::route_resolver::ImageRouteResolutionInput::for_class(
            request.model_id.clone(),
            request.backend.clone(),
            super::route_resolver::ImageRouteClass::TextToImage,
            request.expected_outputs,
        );
        if !request.engine_id.is_empty() {
            input.engine_id_override = Some(request.engine_id.clone());
        }
        input.route_name_override = Some(request.route_name.clone());
        input.adapter_label_override = Some(request.adapter_label.clone());
        input.uses_shared_generator_cache_override = Some(request.uses_shared_generator_cache);
        let mut resolved = super::route_resolver::DataDrivenImageRouteResolver::for_runtime()
            .resolve(&input, model_spec)?;
        resolved.render_plan_mode = request.render_plan_mode;
        Ok(resolved)
    }
}

/// Attempt-aware image [`OutputSink`] (`SW-7059` / APP-5 / §4.4).
///
/// Stages image PNGs into the claiming attempt's private `.staging/attempts/<job_id>/<attempt_id>/`
/// tree when an active [`SharedAttemptStager`] is scoped, emits only slim non-terminal progress
/// (never streaming `assetWrites` during `Running` or `Canceled`), and cleans ONLY this attempt's
/// staging directory on cancellation.
#[cfg(native_lane)]
pub(crate) struct LegacyImageOutputSink<'a> {
    api: &'a ApiClient,
    settings: &'a Settings,
    job: &'a JobSnapshot,
    plan: &'a ImagePlan,
    project_path: &'a Path,
    backend: &'a str,
    adapter_label: &'a str,
    total: usize,
    cancel: CancelFlag,
    asset_writes: &'a mut Vec<Value>,
    stager: Option<SharedAttemptStager>,
}

#[cfg(native_lane)]
impl<'a> LegacyImageOutputSink<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        api: &'a ApiClient,
        settings: &'a Settings,
        job: &'a JobSnapshot,
        plan: &'a ImagePlan,
        project_path: &'a Path,
        backend: &'a str,
        adapter_label: &'a str,
        total: usize,
        cancel: CancelFlag,
        asset_writes: &'a mut Vec<Value>,
    ) -> Self {
        Self {
            api,
            settings,
            job,
            plan,
            project_path,
            backend,
            adapter_label,
            total,
            cancel,
            asset_writes,
            stager: crate::progress::current_attempt_stager(),
        }
    }
}

#[cfg(native_lane)]
fn slim_step_result_with_live_preview(
    plan: &ImagePlan,
    preview: Option<&LivePreviewFrame>,
) -> JsonObject {
    let mut result = crate::image_jobs::slim_step_result(plan);
    if let Some(slot) = preview {
        result.insert(
            "previewFrame".to_owned(),
            json!({
                "imageIndex": slot.item_index,
                "current": slot.current,
                "total": slot.total,
                "dataUrl": slot.data_url,
            }),
        );
    }
    result
}

#[cfg(native_lane)]
impl OutputSink for LegacyImageOutputSink<'_> {
    fn on_item_started(&mut self, index: usize) {
        crate::emit_event(
            "image_inference_start",
            json!({
                "jobId": self.job.id,
                "imageIndex": index,
                "imageCount": self.total,
                "backend": self.backend,
            }),
        );
    }

    fn on_progress(&mut self, update: ProgressUpdate) -> BoxFuture<'_, WorkerResult<()>> {
        Box::pin(async move {
            // SW-7059 (§4.4): non-terminal progress updates NEVER stream `assetWrites`; outputs
            // remain privately staged until the winning attempt commits terminal `Completed`.
            let preview = if self.plan.requires_content_screening() {
                None
            } else {
                update.preview.as_ref()
            };
            let result = slim_step_result_with_live_preview(self.plan, preview);
            update_job(
                self.api,
                &self.job.id,
                image_progress(
                    update.status,
                    update.stage,
                    update.progress,
                    &update.message,
                    Some(result),
                    self.backend,
                ),
            )
            .await?;
            Ok(())
        })
    }

    fn build_prompt_enhancement_fact(
        &self,
        expected_prompt: &str,
        report: gen_core::PromptEnhancementReport,
    ) -> WorkerResult<Value> {
        crate::image_jobs::prompt_upsampling::prompt_enhancement_fact_for_model(
            report,
            expected_prompt,
            &self.plan.request.model,
        )
    }

    fn stage_output(
        &mut self,
        input: StagedOutputInput,
    ) -> BoxFuture<'_, WorkerResult<StagedOutputArtifact>> {
        Box::pin(async move {
            match input {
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
                    let is_rgba = usize::try_from(width)
                        .ok()
                        .and_then(|w| usize::try_from(height).ok().map(|h| (w, h)))
                        .and_then(|(w, h)| w.checked_mul(h)?.checked_mul(4))
                        == Some(pixels.len());
                    let plan_for_task = self.plan.clone();
                    let adapter_for_task = self.adapter_label.to_owned();
                    let project_path_for_task = self.project_path.to_owned();
                    let stager_for_task = self.stager.clone();
                    let mut fact = crate::load_progress::spawn_blocking(move || {
                        crate::image_jobs::write_image_asset_staged(
                            &plan_for_task,
                            index,
                            seed,
                            width,
                            height,
                            pixels,
                            &adapter_for_task,
                            raw_settings,
                            &project_path_for_task,
                            stager_for_task.as_ref(),
                        )
                    })
                    .await
                    .map_err(|error| crate::task_join_error("image asset write task", error))??;
                    if let Some(report) = execution_report {
                        fact.insert("workerExecutionReport".into(), report);
                    }
                    if let Some(stages) = execution_stages {
                        fact.insert("workerExecutionStages".into(), stages);
                    }
                    let fact_val = Value::Object(fact);
                    self.asset_writes.push(fact_val.clone());
                    crate::emit_event(
                        "image_inference_complete",
                        json!({
                            "jobId": self.job.id,
                            "imageIndex": index,
                            "backend": self.backend,
                        }),
                    );
                    let output = if is_rgba {
                        TypedGenerationOutput::ImagesRgba {
                            count: 1,
                            width,
                            height,
                        }
                    } else {
                        TypedGenerationOutput::Images {
                            count: 1,
                            width,
                            height,
                        }
                    };
                    Ok(StagedOutputArtifact {
                        index,
                        fact: fact_val,
                        output,
                    })
                }
                StagedOutputInput::PrewrittenAsset {
                    index,
                    fact,
                    output,
                } => {
                    let fact_val = Value::Object(fact);
                    self.asset_writes.push(fact_val.clone());
                    Ok(StagedOutputArtifact {
                        index,
                        fact: fact_val,
                        output,
                    })
                }
            }
        })
    }

    fn on_cancel_detected(&mut self) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            crate::image_jobs::begin_image_cancel(
                self.api,
                &self.job.id,
                &self.cancel,
                self.plan,
                self.asset_writes,
                self.backend,
            )
            .await;
        })
    }

    fn on_canceled(&mut self, message: &str) -> BoxFuture<'_, WorkerResult<()>> {
        let message = message.to_owned();
        Box::pin(async move {
            // SW-7059 (§4.4): canceled attempt cleans ONLY its own private staging directory
            // and never publishes partial `assetWrites` into the canceled job snapshot.
            if let Some(stager) = &self.stager {
                let _ = stager
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .cleanup();
            }
            crate::progress::update_job_terminal_with_redelivery(
                self.api,
                &self.job.id,
                image_progress(
                    JobStatus::Canceled,
                    ProgressStage::Canceled,
                    1.0,
                    &message,
                    None,
                    self.backend,
                ),
            )
            .await?;
            Ok(())
        })
    }

    fn on_stream_completed(
        &mut self,
        effective_steps: Option<u32>,
        measured_checkpoint_facts: Option<&CheckpointWeightFactsV1>,
        phase_metrics: Option<(Option<u64>, Option<u64>, Option<u64>)>,
    ) -> BoxFuture<'_, ()> {
        let measured_owned = measured_checkpoint_facts.cloned();
        Box::pin(async move {
            let tier_dir =
                crate::image_jobs::artifact_resolution::resolve_completed_image_metrics_tier_dir(
                    &self.plan.request,
                    self.settings,
                );
            let mut metrics = crate::image_jobs::metrics::build_image_metrics(
                &self.plan.request,
                effective_steps,
                self.total as u32,
                tier_dir.as_deref(),
            );
            crate::checkpoint_weight_facts_host::record_checkpoint_metrics(
                &mut metrics,
                &self.plan.request.model_manifest_entry,
                measured_owned.as_slice(),
            );
            if let Some((load_ms, sample_ms, decode_ms)) = phase_metrics {
                metrics.load_ms = load_ms;
                metrics.sample_ms = sample_ms;
                metrics.decode_ms = decode_ms;
            }
            crate::job_metrics::post_generation_metrics(self.api, &self.job.id, &metrics).await;
        })
    }

    fn asset_writes(&self) -> &[Value] {
        self.asset_writes.as_slice()
    }
}

/// Drive a native image route's `StreamEvent` (`GenEvent`) channel through the shared
/// `StreamSupervisor`-backed consumer and [`LegacyImageOutputSink`].
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn consume_image_gen_events(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    backend: &str,
    adapter_label: &str,
    raw_settings: &JsonObject,
    auto_tier_streaming: Option<&AutoTierStreamingDisclosure>,
    total: usize,
    rx: tokio::sync::mpsc::Receiver<StreamEvent>,
    cancel: CancelFlag,
    blocking: tokio::task::JoinHandle<WorkerResult<()>>,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let one_pass = !plan.request.prompts.is_empty()
        || sceneworks_core::image_sampling_controls::native_count_batch(
            &plan.request.model_manifest_entry,
        );
    let disclosure =
        crate::image_jobs::memory::progress_with_auto_tier_streaming("", auto_tier_streaming);
    let disclosure_suffix = {
        let trimmed = disclosure.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    };
    let config = StreamConsumerConfig::for_image(
        total,
        one_pass,
        raw_settings.clone(),
        disclosure_suffix,
        WatchdogPolicy::for_settings(settings),
    );
    let mut control = ApiStreamControl::new(api, settings, &job.id);
    let mut sink = LegacyImageOutputSink::new(
        api,
        settings,
        job,
        plan,
        project_path,
        backend,
        adapter_label,
        total,
        cancel.clone(),
        asset_writes,
    );
    match consume_stream_events(
        config,
        rx,
        cancel,
        blocking,
        &mut control,
        &mut sink,
        crate::mlx_worker_recovery::global(),
    )
    .await?
    {
        StreamConsumeOutcome::Completed(_) => Ok(()),
        StreamConsumeOutcome::Canceled { message, .. } => Err(WorkerError::Canceled(message)),
    }
}

/// Attempt-bound [`AttemptPublisher`] (`SW-7059` / APP-5 / §4.4).
///
/// Verifies and hashes every staged artifact in output order before terminal commit, posts
/// terminal `Completed` through the idempotent [`crate::progress::update_job_terminal_with_redelivery`]
/// transport, transfers staging ownership to the API only on accepted commit, and cleans ONLY
/// this attempt's staging directory on cancel, pre-commit failure, or 409 supersession.
pub(crate) struct AttemptImageAttemptPublisher<'a> {
    api: &'a ApiClient,
    settings: &'a Settings,
    job: &'a JobSnapshot,
    plan: &'a ImagePlan,
    backend: &'a str,
    upscale_mult: u32,
    stager: SharedAttemptStager,
    screened_outputs: Option<Vec<(String, String)>>,
}

impl<'a> AttemptImageAttemptPublisher<'a> {
    pub(crate) fn new(
        api: &'a ApiClient,
        settings: &'a Settings,
        job: &'a JobSnapshot,
        plan: &'a ImagePlan,
        backend: &'a str,
        upscale_mult: u32,
        stager: SharedAttemptStager,
    ) -> Self {
        Self {
            api,
            settings,
            job,
            plan,
            backend,
            upscale_mult,
            stager,
            screened_outputs: None,
        }
    }

    pub(crate) fn with_screened_outputs(mut self, screened: Option<Vec<(String, String)>>) -> Self {
        self.screened_outputs = screened;
        self
    }
}

impl AttemptPublisher for AttemptImageAttemptPublisher<'_> {
    fn attempt_id(&self) -> Option<String> {
        Some(
            self.stager
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .attempt_id()
                .to_owned(),
        )
    }

    fn build_execution_receipt<'a>(
        &'a self,
        asset_writes: &'a [Value],
    ) -> BoxFuture<'a, WorkerResult<Option<WorkerExecutionReceipt>>> {
        Box::pin(async move {
            // Always verify and hash all staged artifacts in exact output order before commit,
            // even on unkeyed claims that cannot publish a trusted execution receipt.
            let stager_for_verify = self.stager.clone();
            let verify_writes = asset_writes.to_vec();
            let screening_required = self.plan.requires_content_screening();
            let screened_outputs = self.screened_outputs.clone();
            crate::load_progress::spawn_blocking(move || {
                let guard = stager_for_verify
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                if screening_required {
                    let expected = screened_outputs.as_ref().filter(|outputs| !outputs.is_empty());
                    if expected != Some(&guard.verify_and_hash_manifest(&verify_writes)?) {
                        return Err(WorkerError::InvalidPayload(
                            "Ideogram 4.6 staged images changed or did not pass screening. Retry the job.".to_owned(),
                        ));
                    }
                } else if verify_writes.iter().any(|fact| {
                    fact.get(sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY)
                        .is_some()
                }) {
                    guard.verify_and_hash_manifest(&verify_writes)?;
                }
                Ok::<_, WorkerError>(())
            })
            .await
            .map_err(|error| crate::task_join_error("verify staged image manifest", error))??;

            let has_claim = crate::progress::EXECUTION_CLAIM_CAPABILITY
                .try_with(|capability| capability.is_some())
                .unwrap_or(false);
            if !has_claim {
                return Ok(None);
            }
            let receipt_store = ProjectStore::new(self.settings.data_dir.clone(), "worker");
            let receipt_project_id = self.plan.request.project_id.clone();
            let receipt_writes = asset_writes.to_vec();
            let receipt_count = (self.plan.image_count / self.upscale_mult.max(1)) as usize;
            let stager_for_hash = self.stager.clone();
            let receipt = crate::load_progress::spawn_blocking(move || {
                image_execution_receipt(&receipt_writes, receipt_count, |id, relative| {
                    if relative.starts_with(&format!(
                        "{}/",
                        sceneworks_core::attempt_staging::ATTEMPT_STAGING_DIR_REL
                    )) {
                        stager_for_hash
                            .lock()
                            .unwrap_or_else(|poison| poison.into_inner())
                            .hash_staged_or_public(relative)
                    } else {
                        Ok(receipt_store.generated_asset_sha256(
                            &receipt_project_id,
                            id,
                            relative,
                        )?)
                    }
                })
            })
            .await
            .map_err(|error| crate::task_join_error("completed image receipt", error))??;
            Ok(Some(receipt))
        })
    }

    fn commit_completed<'a>(
        &'a mut self,
        receipt: &'a TerminalReceipt,
    ) -> BoxFuture<'a, WorkerResult<()>> {
        Box::pin(async move {
            let mut terminal = image_progress(
                JobStatus::Completed,
                ProgressStage::Completed,
                1.0,
                &receipt.message,
                Some(streaming_result(self.plan, &receipt.asset_writes)),
                self.backend,
            );
            if let Some(execution_receipt) = &receipt.execution_receipt {
                terminal.extra.insert(
                    "executionReceipt".to_owned(),
                    serde_json::to_value(execution_receipt).map_err(WorkerError::Json)?,
                );
            }
            match crate::progress::update_job_terminal_with_redelivery(
                self.api,
                &self.job.id,
                terminal,
            )
            .await
            {
                Ok(_) => {
                    self.stager
                        .lock()
                        .unwrap_or_else(|poison| poison.into_inner())
                        .mark_committed();
                    Ok(())
                }
                Err(err) if is_cancel_requested_conflict(&err) => {
                    super::staging::finalize_cancel_barrier_conflict(
                        self.api,
                        &self.job.id,
                        Some(&self.stager),
                        image_progress(
                            JobStatus::Canceled,
                            ProgressStage::Canceled,
                            1.0,
                            "Image generation canceled by user.",
                            None,
                            self.backend,
                        ),
                    )
                    .await;
                    Err(WorkerError::Canceled(
                        "Image generation canceled by user.".to_owned(),
                    ))
                }
                Err(err) => {
                    handle_terminal_commit_error(&self.stager, &err);
                    Err(err)
                }
            }
        })
    }

    fn on_abort<'a>(&'a mut self, _reason: &'a AttemptAbortReason) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let _ = self
                .stager
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .cleanup();
        })
    }
}

/// Complete an image job's terminal receipt & commit phase through the frozen [`AttemptPublisher`]
/// seam (`SW-7057` / `SW-7059`).
pub(crate) async fn commit_image_generation_outcome<P: AttemptPublisher + ?Sized>(
    mut lane_plan: GenerationLanePlan,
    asset_writes: Vec<Value>,
    warnings: Vec<String>,
    publisher: &mut P,
) -> WorkerResult<GenerationOutcome> {
    let execution_receipt = match publisher.build_execution_receipt(&asset_writes).await {
        Ok(receipt) => receipt,
        Err(err) => {
            let reason = AttemptAbortReason::Failed {
                error: err.to_string(),
            };
            publisher.on_abort(&reason).await;
            return Err(err);
        }
    };
    lane_plan.stages.push(GenerationStage::BuildReceipt);

    let mut message = format!("Generated {} output(s).", lane_plan.route.expected_outputs);
    if !warnings.is_empty() {
        message.push_str(&format!(" Warning: {}", warnings.join(" ")));
    }
    lane_plan.stages.push(GenerationStage::CommitTerminal);
    let report = GenerationExecutionReport {
        asset_writes: asset_writes.clone(),
        warnings: warnings.clone(),
        ..Default::default()
    };
    let receipt = TerminalReceipt {
        job_id: lane_plan.job_id.clone(),
        attempt_id: publisher.attempt_id(),
        message,
        warnings,
        asset_writes,
        execution_receipt,
        report,
        stages: lane_plan.stages,
    };
    if let Err(err) = publisher.commit_completed(&receipt).await {
        let reason = AttemptAbortReason::Failed {
            error: err.to_string(),
        };
        publisher.on_abort(&reason).await;
        return Err(err);
    }
    Ok(GenerationOutcome::Completed(Box::new(receipt)))
}
