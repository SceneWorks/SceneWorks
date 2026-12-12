//! Shared attempt-staged publication, terminal-chunk handoff (`PIPE-16`), and lightweight
//! stream sinks for video, video upscale, SenseNova (VQA/interleave), and image upscale/restore
//! lanes (`SW-7062` / `APP-6` / `LANE-4` / `M11`).

#![allow(dead_code)] // Cross-platform helpers; some functions are only invoked on native_lane or tests.

use std::path::Path;

use sceneworks_core::attempt_staging::{
    StagedCompanionFile, STAGED_COMPANIONS_KEY, STAGED_MEDIA_PATH_KEY,
};
use sceneworks_core::contracts::{JobStatus, JsonObject, ProgressRequest, ProgressStage};
use sceneworks_core::execution_receipt::WorkerExecutionReceipt;
use serde_json::Value;

use crate::{progress_payload, ApiClient, WorkerError, WorkerResult};

use super::staging::{
    finalize_cancel_barrier_conflict, handle_terminal_commit_error, is_cancel_requested_conflict,
    SharedAttemptStager,
};
use super::{
    AttemptAbortReason, AttemptPublisher, BoxFuture, GenerationExecutionReport, GenerationLanePlan,
    GenerationOutcome, GenerationStage, TerminalReceipt, TypedGenerationOutput,
};

/// Route a completed whole-clip payload `T` through the shared `PIPE-16`
/// [`gen_core::TerminalChunkCollector`] (`sequence = 0`, `is_final = true`,
/// `ChunkResidencyPolicy::TerminalWholeClip`) with zero extra copies (`§6.9`, `SW-7062`).
pub(crate) fn deliver_terminal_chunk<T>(
    payload: T,
    cancel: &gen_core::CancelFlag,
    causal_codec_policy: Option<gen_core::CausalCodecStatePolicy>,
) -> WorkerResult<gen_core::OutputChunk<T>> {
    let mut collector = gen_core::TerminalChunkCollector::new(cancel.clone());
    gen_core::emit_terminal_chunk(&mut collector, payload, causal_codec_policy).map_err(
        |error| match error {
            gen_core::Error::Canceled => WorkerError::Canceled("Generation canceled.".to_owned()),
            other => WorkerError::Engine(format!("terminal chunk emission failed: {other}")),
        },
    )?;
    collector
        .into_chunk()
        .map_err(|error| WorkerError::Engine(format!("terminal chunk unwrap failed: {error}")))
}

/// Convert a project-relative media path (e.g. `assets/videos/<gs>/<clip>.mp4`) into its sibling
/// poster path (`assets/videos/<gs>/<clip>.poster.jpg`) using portable `/` separators.
pub(crate) fn sibling_poster_rel(media_rel: &str) -> String {
    let path = Path::new(media_rel).with_extension("poster.jpg");
    path.to_string_lossy().replace('\\', "/")
}

/// Attach `stagedMediaPath` (and optional `stagedCompanions` when a staged poster or companion file
/// exists on disk) onto an `assetWrites` fact object (`LANE-4`, `M11`).
pub(crate) fn attach_staged_video_paths(
    fact: &mut Value,
    media_rel: &str,
    staged_media_rel: String,
    staged_media_abs: &Path,
) -> WorkerResult<()> {
    let Some(object) = fact.as_object_mut() else {
        return Err(WorkerError::InvalidPayload(
            "video asset fact must be a JSON object".to_owned(),
        ));
    };
    object.insert(
        STAGED_MEDIA_PATH_KEY.to_owned(),
        Value::String(staged_media_rel.clone()),
    );
    let staged_poster_abs = staged_media_abs.with_extension("poster.jpg");
    if staged_poster_abs.is_file() {
        let companion = StagedCompanionFile {
            staged_path: sibling_poster_rel(&staged_media_rel),
            target_path: sibling_poster_rel(media_rel),
        };
        object.insert(
            STAGED_COMPANIONS_KEY.to_owned(),
            serde_json::to_value(vec![companion]).map_err(WorkerError::Json)?,
        );
    }
    Ok(())
}

/// Shared attempt-bound [`AttemptPublisher`] for staged single- and multi-artifact lanes
/// (video generation, SeedVR2 video upscale, SenseNova VQA & interleaved documents, and
/// Real-ESRGAN / SeedVR2 / Iris image upscale/restore) (`SW-7062` / `LANE-4` / `M11`).
///
/// Guarantees:
/// 1. Pre-commit `AttemptOutputStager::verify_and_hash_manifest` verifies every staged primary
///    file and companion file in exact output order before any terminal network POST.
/// 2. Terminal `Completed` posts through [`crate::progress::update_job_terminal_with_redelivery`]
///    with identical `(attemptId, attemptToken, finalizationKey)` across transient retries.
/// 3. Transfers staging ownership to the API (`mark_committed()`) ONLY on accepted commit.
/// 4. Handles 409 `cancel_requested` via [`finalize_cancel_barrier_conflict`] and cleans ONLY
///    this attempt's staging dir on definite rejections/aborts while preserving staging on
///    ambiguous 5xx/transport failures for server recovery.
pub(crate) struct StagedAssetAttemptPublisher<'a> {
    api: &'a ApiClient,
    job_id: &'a str,
    backend: Option<&'a str>,
    cancel_message: &'a str,
    result_payload: Option<JsonObject>,
    stager: Option<SharedAttemptStager>,
}

impl<'a> StagedAssetAttemptPublisher<'a> {
    pub(crate) fn new(
        api: &'a ApiClient,
        job_id: &'a str,
        backend: Option<&'a str>,
        cancel_message: &'a str,
        result_payload: Option<JsonObject>,
        stager: Option<SharedAttemptStager>,
    ) -> Self {
        Self {
            api,
            job_id,
            backend,
            cancel_message,
            result_payload,
            stager,
        }
    }

    fn build_progress(
        &self,
        status: JobStatus,
        stage: ProgressStage,
        message: &str,
        result: Option<JsonObject>,
    ) -> ProgressRequest {
        let mut payload = progress_payload(status, stage, 1.0, message, None, result, None);
        if let Some(backend) = self.backend {
            payload
                .extra
                .insert("backend".to_owned(), Value::String(backend.to_owned()));
        }
        payload
    }
}

impl AttemptPublisher for StagedAssetAttemptPublisher<'_> {
    fn attempt_id(&self) -> Option<String> {
        self.stager.as_ref().map(|stager| {
            stager
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .attempt_id()
                .to_owned()
        })
    }

    fn build_execution_receipt<'a>(
        &'a self,
        asset_writes: &'a [Value],
    ) -> BoxFuture<'a, WorkerResult<Option<WorkerExecutionReceipt>>> {
        Box::pin(async move {
            // Verify and hash every staged file & companion in exact output order before commit.
            if let Some(stager) = self.stager.clone() {
                let writes = asset_writes.to_vec();
                let has_staged = writes
                    .iter()
                    .any(|fact| fact.get(STAGED_MEDIA_PATH_KEY).is_some());
                if has_staged {
                    crate::load_progress::spawn_blocking(move || {
                        stager
                            .lock()
                            .unwrap_or_else(|poison| poison.into_inner())
                            .verify_and_hash_manifest(&writes)
                    })
                    .await
                    .map_err(|error| crate::task_join_error("verify staged manifest", error))??;
                }
            }
            // Leave `executionReceipt` construction to `progress::prepare_job_progress_payload`
            // (which reads `STAGED_MEDIA_PATH_KEY`, `workerExecutionReport`, and
            // `workerExecutionStages` on `result_payload` whenever `EXECUTION_CLAIM_CAPABILITY`
            // is active), preserving exact receipt parity across video, interleave, VQA, and upscale.
            Ok(None)
        })
    }

    fn commit_completed<'a>(
        &'a mut self,
        receipt: &'a TerminalReceipt,
    ) -> BoxFuture<'a, WorkerResult<()>> {
        Box::pin(async move {
            let mut terminal = self.build_progress(
                JobStatus::Completed,
                ProgressStage::Completed,
                &receipt.message,
                self.result_payload.clone(),
            );
            if let Some(execution_receipt) = &receipt.execution_receipt {
                terminal.extra.insert(
                    "executionReceipt".to_owned(),
                    serde_json::to_value(execution_receipt).map_err(WorkerError::Json)?,
                );
            }
            match crate::progress::update_job_terminal_with_redelivery(
                self.api,
                self.job_id,
                terminal,
            )
            .await
            {
                Ok(_) => {
                    if let Some(stager) = &self.stager {
                        stager
                            .lock()
                            .unwrap_or_else(|poison| poison.into_inner())
                            .mark_committed();
                    }
                    Ok(())
                }
                Err(err) if is_cancel_requested_conflict(&err) => {
                    finalize_cancel_barrier_conflict(
                        self.api,
                        self.job_id,
                        self.stager.as_ref(),
                        self.build_progress(
                            JobStatus::Canceled,
                            ProgressStage::Canceled,
                            self.cancel_message,
                            None,
                        ),
                    )
                    .await;
                    Err(WorkerError::Canceled(self.cancel_message.to_owned()))
                }
                Err(err) => {
                    if let Some(stager) = &self.stager {
                        handle_terminal_commit_error(stager, &err);
                    }
                    Err(err)
                }
            }
        })
    }

    fn on_abort<'a>(&'a mut self, _reason: &'a AttemptAbortReason) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            if let Some(stager) = &self.stager {
                let _ = stager
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .cleanup();
            }
        })
    }
}

/// Commit a staged generation-lane job's terminal receipt through [`AttemptPublisher`] (`SW-7062` /
/// `LANE-4`), preserving exact terminal messages and triggering `on_abort` cleanup on any pre-commit
/// or commit error.
pub(crate) async fn commit_staged_generation_outcome<P: AttemptPublisher + ?Sized>(
    mut lane_plan: GenerationLanePlan,
    message: String,
    asset_writes: Vec<Value>,
    outputs: Vec<TypedGenerationOutput>,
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
    lane_plan.stages.push(GenerationStage::CommitTerminal);
    let report = GenerationExecutionReport {
        outputs,
        asset_writes: asset_writes.clone(),
        chunks_delivered: 1,
        terminal_chunk_delivered: true,
        ..Default::default()
    };
    let receipt = TerminalReceipt {
        job_id: lane_plan.job_id.clone(),
        attempt_id: publisher.attempt_id(),
        message,
        warnings: Vec::new(),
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

/// Commit a staged asset-producing `LaneHooks` job (`ImageDepth`, `ImageSegment`, `ImageDlss5`)
/// through [`StagedAssetAttemptPublisher`] (`SW-7063` / `LANE-4` / `M11`): verifies and hashes
/// every staged primary and companion file before network POST, posts terminal `Completed` via
/// [`crate::progress::update_job_terminal_with_redelivery`], handles 409 `cancel_requested`
/// conflicts cleanly, cleans staging on definite 4xx/pre-commit errors, and preserves staging on
/// ambiguous 5xx/transport errors for server recovery.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn commit_staged_lane_hooks_result(
    api: &ApiClient,
    job_id: &str,
    backend: Option<&str>,
    cancel_message: &str,
    message: String,
    result_payload: JsonObject,
    stager: SharedAttemptStager,
) -> WorkerResult<()> {
    let asset_writes = result_payload
        .get("assetWrites")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut publisher = StagedAssetAttemptPublisher::new(
        api,
        job_id,
        backend,
        cancel_message,
        Some(result_payload),
        Some(stager),
    );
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
    let receipt = TerminalReceipt {
        job_id: job_id.to_owned(),
        attempt_id: publisher.attempt_id(),
        message,
        warnings: Vec::new(),
        asset_writes: asset_writes.clone(),
        execution_receipt,
        report: GenerationExecutionReport {
            asset_writes,
            ..Default::default()
        },
        stages: Vec::new(),
    };
    if let Err(err) = publisher.commit_completed(&receipt).await {
        let reason = AttemptAbortReason::Failed {
            error: err.to_string(),
        };
        publisher.on_abort(&reason).await;
        return Err(err);
    }
    Ok(())
}
