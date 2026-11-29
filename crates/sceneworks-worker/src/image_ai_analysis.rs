//! CPU job execution. The installed detector receives only decoded pixels and its cancel signal.
use crate::{
    check_cancel, heartbeat, progress_payload, run_blocking_with_heartbeat, update_job, ApiClient,
    Settings, WorkerError, WorkerResult,
};
use gen_core::CancelFlag;
use image::{
    imageops::{resize, FilterType},
    ImageFormat, RgbImage, RgbaImage,
};
use sceneworks_core::contracts::{JobSnapshot, JobStatus, ProgressStage, WorkerStatus};
use sceneworks_core::image_ai_analysis::{
    self as analysis, AnalysisResult, Diagnostic, Diagnostics, Interpretation,
};
use sceneworks_image_quality::forensics::{ForensicSource, MAX_SOURCE_BYTES};
use std::path::Path;

const CANCEL: &str = "Image analysis canceled.";

pub struct DetectorOutput {
    pub score: f64,
    pub interpretation: Interpretation,
    pub detector_version: String,
    /// A validated regional detector maps its output back to the full analyzed frame.
    pub region: Option<RgbaImage>,
}

fn check_canceled(cancel: &CancelFlag) -> WorkerResult<()> {
    if cancel.is_cancelled() {
        return Err(WorkerError::Canceled(CANCEL.into()));
    }
    Ok(())
}

fn image_error(error: image::ImageError) -> WorkerError {
    WorkerError::Engine(error.to_string())
}

fn analyze(
    data_dir: &Path,
    job: &JobSnapshot,
    cancel: &CancelFlag,
    score: impl FnOnce(&RgbImage, &CancelFlag) -> WorkerResult<DetectorOutput>,
) -> WorkerResult<AnalysisResult> {
    check_canceled(cancel)?;
    let original = analysis::read_original(data_dir, job, MAX_SOURCE_BYTES)?;
    let source = ForensicSource::decode(&original)
        .map_err(|e| WorkerError::InvalidPayload(format!("Cannot decode original image: {e}")))?;
    drop(original);
    check_canceled(cancel)?;
    let scored = score(source.pixels(), cancel)?;
    check_canceled(cancel)?;
    let diagnostics = source.diagnostics().map_err(image_error)?;
    check_canceled(cancel)?;
    let dims = diagnostics.residual_overlay.dimensions();
    let project_id = job
        .project_id
        .as_deref()
        .ok_or_else(|| WorkerError::InvalidPayload("Missing image analysis project".into()))?;
    let result = AnalysisResult {
        score: scored.score,
        interpretation: scored.interpretation,
        detector_version: scored.detector_version,
        diagnostics: Diagnostics::for_job(
            project_id,
            &job.id,
            diagnostics.jpeg_ela.is_some(),
            scored.region.is_some(),
        )?,
    };
    result.validate(project_id, &job.id)?;
    let dir_name = analysis::output_directory_name(&job.id)?;
    let dir = analysis::private_directory(&analysis::cache_root(data_dir)?, &dir_name)?;
    let path = |kind: Diagnostic| kind.path(data_dir, &job.id);
    if source.pixels().dimensions() == dims {
        source
            .pixels()
            .save_with_format(path(Diagnostic::Base)?, ImageFormat::Png)
    } else {
        resize(source.pixels(), dims.0, dims.1, FilterType::Triangle)
            .save_with_format(path(Diagnostic::Base)?, ImageFormat::Png)
    }
    .map_err(image_error)?;
    diagnostics
        .residual_overlay
        .save_with_format(path(Diagnostic::Residual)?, ImageFormat::Png)
        .map_err(image_error)?;
    diagnostics
        .fft_spectrum
        .save_with_format(path(Diagnostic::Spectrum)?, ImageFormat::Png)
        .map_err(image_error)?;
    if let Some(ela) = diagnostics.jpeg_ela {
        ela.save_with_format(path(Diagnostic::Ela)?, ImageFormat::Png)
            .map_err(image_error)?;
    }
    if let Some(region) = scored.region {
        if region.dimensions() != dims && region.dimensions() != source.pixels().dimensions() {
            return Err(WorkerError::Engine(
                "Regional detector returned an unaligned overlay".into(),
            ));
        }
        let overlay = if region.dimensions() == dims {
            region
        } else {
            resize(&region, dims.0, dims.1, FilterType::Triangle)
        };
        overlay
            .save_with_format(path(Diagnostic::Region)?, ImageFormat::Png)
            .map_err(image_error)?;
    }
    check_canceled(cancel)?;
    // Readers check the durable terminal state. If the final report races with a cancellation or
    // the process exits here, the normal startup sweep reclaims this unpublished directory.
    let _ = dir.keep();
    Ok(result)
}

// The dispatcher binds this operation to the qualified detector at integration.
#[allow(dead_code)]
pub(crate) async fn run_job(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    score: impl FnOnce(&RgbImage, &CancelFlag) -> WorkerResult<DetectorOutput> + Send + 'static,
) -> WorkerResult<()> {
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    check_cancel(api, &job.id, CANCEL).await?;
    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Running,
            ProgressStage::Running,
            0.1,
            "Analyzing image on CPU.",
            None,
            None,
            None,
        ),
    )
    .await?;
    let cancel = CancelFlag::new();
    let worker_cancel = cancel.clone();
    let data_dir = settings.data_dir.clone();
    let source_job = job.clone();
    let result = run_blocking_with_heartbeat(
        api,
        settings,
        &job.id,
        Some(cancel),
        CANCEL,
        "image analysis",
        crate::no_cancel_ack(),
        crate::load_progress::spawn_blocking(move || {
            analyze(&data_dir, &source_job, &worker_cancel, score)
        }),
    )
    .await?;
    check_cancel(api, &job.id, CANCEL).await?;
    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Completed,
            ProgressStage::Completed,
            1.0,
            "Image analysis complete.",
            None,
            Some(serde_json::from_value(serde_json::to_value(result)?)?),
            None,
        ),
    )
    .await?;
    Ok(())
}
