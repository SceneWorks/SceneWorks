//! DLSS 5 (NVIDIA Neural Rendering) for the Image Editor (SW-F396).
//!
//! An `image_dlss5` job runs the user's own `video2dlssnr` program over one image and writes the
//! result as a child asset of the same size, which the editor adds as a new layer. The program is
//! never part of SceneWorks: the desktop shell names its folder and this worker's Direct3D adapter in
//! the spawn environment (see [`sceneworks_core::dlss5`]), and nothing in a job can change either.
//!
//! There is no fallback. A missing setup, too little GPU memory, a crash, or a missing or wrong-sized
//! result fails the job with the reason.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use image::{DynamicImage, GenericImageView};
use sceneworks_core::contracts::{JobSnapshot, JobStatus, ProgressStage, WorkerStatus};
use sceneworks_core::dlss5::{self, Dlss5Settings, ImageDlss5JobPayload};
use sceneworks_core::media_process::{self, ProcessError};
use sceneworks_core::project_store::ProjectStore;
use serde_json::json;
use tokio::process::Command;

use crate::asset_media::resolve_asset_media;
use crate::progress::{cancel_requested_peek, mark_job_canceled};
use crate::single_child_asset::{write_single_child_asset, SingleChildAssetSpec};
use crate::{
    heartbeat, progress_payload, progress_report_interval, task_join_error, update_job, ApiClient,
    Settings, WorkerError, WorkerResult,
};

/// A pass takes seconds (11 s at 4096×4096 on an RTX PRO 6000, most of it saving the PNG).
const TOOL_TIMEOUT: Duration = Duration::from_secs(5 * 60);
const CANCEL_POLL: Duration = Duration::from_secs(1);
const CANCEL_MESSAGE: &str = "DLSS 5 canceled.";

/// The program this worker may run, and the Direct3D adapter that is this worker's GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Dlss5Tool {
    program: PathBuf,
    adapter: u32,
}

impl Dlss5Tool {
    /// The setup the desktop shell passed for `gpu_id`, or `None` when DLSS 5 is not ready there.
    pub(crate) fn for_gpu(gpu_id: &str) -> Option<Self> {
        Self::from_setup(
            &std::env::var(dlss5::TOOL_DIR_ENV).ok()?,
            &std::env::var(dlss5::ADAPTERS_ENV).ok()?,
            gpu_id,
        )
    }

    fn from_setup(tool_dir: &str, adapters: &str, gpu_id: &str) -> Option<Self> {
        let dir = Path::new(tool_dir.trim());
        // An absolute path only: a bare name would be searched for on PATH.
        (cfg!(windows) && dir.is_absolute()).then_some(())?;
        Some(Self {
            program: dir.join(dlss5::TOOL_EXE),
            adapter: dlss5::adapter_for_gpu(adapters, gpu_id)?,
        })
    }

    fn command(&self, input: &Path, out_dir: &Path, settings: &Dlss5Settings) -> Command {
        let mut command = Command::new(&self.program);
        command
            .arg("--nr-run")
            .arg("--in")
            .arg(input)
            .arg("--out")
            .arg(out_dir)
            .arg("--adapter")
            .arg(self.adapter.to_string())
            .args(settings.tool_args());
        // Don't flash a console window (CREATE_NO_WINDOW).
        #[cfg(windows)]
        command.creation_flags(0x0800_0000);
        command
    }
}

pub(crate) async fn run_image_dlss5_job(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
) -> WorkerResult<()> {
    let tool =
        Dlss5Tool::for_gpu(crate::gpu::primary_gpu_id(&settings.gpu_id)).ok_or_else(|| {
            WorkerError::InvalidPayload(
                "DLSS 5 is not set up for this GPU. Choose the tool folder in the desktop app's \
             Settings > Device, then restart the inference worker."
                    .to_owned(),
            )
        })?;
    run_image_dlss5_job_using(api, settings, job, |input, out_dir, options| {
        tool.command(input, out_dir, options)
    })
    .await
}

/// [`run_image_dlss5_job`] with an injected command, so tests drive the whole job with a stand-in
/// program.
async fn run_image_dlss5_job_using(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    command: impl FnOnce(&Path, &Path, &Dlss5Settings) -> Command,
) -> WorkerResult<()> {
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    let request = ImageDlss5JobPayload::from_job_payload(&job.payload)
        .map_err(WorkerError::InvalidPayload)?;
    report(
        api,
        job,
        JobStatus::Preparing,
        ProgressStage::Preparing,
        0.1,
        "Loading the image.",
    )
    .await?;

    let store = ProjectStore::new(settings.data_dir.clone(), "worker");
    let project = store
        .get_project(&request.project_id)
        .map_err(|error| WorkerError::InvalidPayload(format!("project not found: {error}")))?;
    let project_path = PathBuf::from(project.path);
    let source = resolve_asset_media(
        &store,
        &request.project_id,
        &request.source_asset_id,
        &project_path,
    )
    .ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "Source image asset not found or missing: {}.",
            request.source_asset_id
        ))
    })?;
    let source_name = request
        .display_name
        .clone()
        .or(source.display_name)
        .unwrap_or_else(|| "Image".to_owned());

    // Removed on every exit, with whatever the tool left in it.
    let scratch = tempfile::Builder::new()
        .prefix("sceneworks-dlss5-")
        .tempdir()?;
    let input = scratch.path().join("source.png");
    let out_dir = scratch.path().join("out");
    std::fs::create_dir(&out_dir)?;
    let (source_path, staged) = (source.path, input.clone());
    let original = crate::load_progress::spawn_blocking(move || {
        let image = crate::image_decode::decode_image_any(&source_path).map_err(|error| {
            WorkerError::InvalidPayload(format!("Source image could not be loaded: {error}"))
        })?;
        dlss5::check_image_size(image.width(), image.height())
            .map_err(WorkerError::InvalidPayload)?;
        // The tool reads 8-bit PNG; RGBA keeps the transparency it copies through.
        let image = if image.color().has_alpha() {
            DynamicImage::ImageRgba8(image.into_rgba8())
        } else {
            DynamicImage::ImageRgb8(image.into_rgb8())
        };
        image
            .save_with_format(&staged, image::ImageFormat::Png)
            .map_err(|error| WorkerError::Io(std::io::Error::other(error)))?;
        Ok::<_, WorkerError>(image)
    })
    .await
    .map_err(|error| task_join_error("DLSS 5 source task", error))??;
    let (width, height) = original.dimensions();
    make_room(api, settings, job, width, height).await?;

    report(
        api,
        job,
        JobStatus::Running,
        ProgressStage::Running,
        0.3,
        "Applying DLSS 5.",
    )
    .await?;
    let mut command = command(&input, &out_dir, &request.settings);
    command.current_dir(scratch.path());
    run_tool(api, settings, &job.id, command).await?;

    let result = crate::load_progress::spawn_blocking(move || {
        let image = read_result(&out_dir, original.dimensions())?;
        Ok::<_, WorkerError>(restore_alpha(image, &original))
    })
    .await
    .map_err(|error| task_join_error("DLSS 5 result task", error))??;

    let stager = crate::generation_lane::staging::shared_stager(
        crate::generation_lane::staging::AttemptOutputStager::for_active_attempt(
            project_path.clone(),
            &job.id,
            &settings.worker_id,
        ),
    );
    let result = write_single_child_asset(
        &project_path,
        result,
        SingleChildAssetSpec {
            filename_stem: "dlss5",
            mode: "image_dlss5",
            model: "dlss5",
            adapter: "video2dlssnr",
            encode_label: "DLSS 5 encode task",
            // An editor layer with no generation recipe to replay. The edit and its settings are
            // recorded on the image the editor saves.
            workflow: None,
            stager: Some(&stager),
        },
        |write| {
            json!({
                "assetId": write.asset_id,
                "mediaPath": write.media_path,
                "mimeType": "image/png",
                "type": "image",
                "width": width,
                "height": height,
                "normalizedWidth": width,
                "normalizedHeight": height,
                "count": 1,
                "seed": 0,
                "displayName": format!("{source_name} (DLSS 5)"),
                "createdAt": write.created_at,
                "mode": "image_dlss5",
                "model": "dlss5",
                "adapter": "video2dlssnr",
                "prompt": "",
                "negativePrompt": "",
                "loras": [],
                "stylePreset": "",
                "sourceAssetId": request.source_asset_id,
                "rawAdapterSettings": { "dlss5": request.settings },
                "parents": [request.source_asset_id],
            })
        },
    )
    .await?;
    crate::generation_lane::video_adapter::commit_staged_lane_hooks_result(
        api,
        &job.id,
        None,
        CANCEL_MESSAGE,
        "DLSS 5 complete.".to_owned(),
        result,
        stager,
    )
    .await?;
    Ok(())
}

async fn report(
    api: &ApiClient,
    job: &JobSnapshot,
    status: JobStatus,
    stage: ProgressStage,
    progress: f64,
    message: &str,
) -> WorkerResult<()> {
    update_job(
        api,
        &job.id,
        progress_payload(status, stage, progress, message, None, None, None),
    )
    .await?;
    Ok(())
}

/// Refuse a pass the GPU has no room for. A model this worker keeps warm is released first; the
/// tool is another process, so it can't reuse that memory.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
async fn make_room(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    width: u32,
    height: u32,
) -> WorkerResult<()> {
    let free_gb = || async {
        let gpu_id = settings.gpu_id.clone();
        crate::load_progress::spawn_blocking(move || {
            crate::admission::budget::probe_candle_vram_fresh_blocking(&gpu_id)
                .ok()
                .map(|budget| budget.free_gb)
        })
        .await
        .ok()
        .flatten()
    };
    // An unreadable card is not refused: the tool reports its own failure.
    let required = dlss5::required_vram_gb(width, height);
    let manifest_entry = job
        .payload
        .get("modelManifestEntry")
        .and_then(serde_json::Value::as_object)
        .cloned()
        .unwrap_or_default();
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        "dlss5",
        &manifest_entry,
        "candle",
        "native",
        width,
        height,
        1,
        0,
        0,
        "image_dlss5",
        false,
    );
    let check = |free: Option<f64>| {
        let live_budget_bytes = free.map(|f| {
            let free_b = crate::admission::budget::gib_to_bytes_rounded(f);
            let default_res = crate::admission::budget::candle_vram_reserve_bytes();
            let res = cell_minimum.as_ref().map_or(default_res, |m| {
                m.reserve_rule.resolve_reserve_bytes(default_res)
            });
            free_b.saturating_sub(res)
        });
        let resolved = crate::admission::utility::admit_dlss5_with_minimum(
            required,
            free,
            live_budget_bytes,
            cell_minimum.as_ref(),
            None,
        );
        match resolved.decision {
            crate::admission::AdmissionDecision::Refuse(refusal) => {
                let message = dlss5::check_free_vram(width, height, free.unwrap_or(0.0))
                    .err()
                    .unwrap_or_else(|| refusal.message.clone());
                Err(Box::new(refusal.with_message(message)))
            }
            _ => Ok(resolved.warning),
        }
    };
    if let Ok(warning) = check(free_gb().await) {
        if let Some(warning) = warning {
            crate::progress::report_memory_warning(api, settings, &job.id, &warning).await;
        }
        return Ok(());
    }
    crate::generator_cache::evict_cached_generator().await?;
    crate::transform_cache::evict_resident_transform().await?;
    let warning = check(free_gb().await)
        .map_err(|refusal| crate::admission::refusal_to_worker_error(*refusal))?;
    if let Some(warning) = warning {
        crate::progress::report_memory_warning(api, settings, &job.id, &warning).await;
    }
    Ok(())
}

#[cfg(target_os = "macos")]
async fn make_room(
    _api: &ApiClient,
    _settings: &Settings,
    _job: &JobSnapshot,
    _width: u32,
    _height: u32,
) -> WorkerResult<()> {
    Ok(())
}

/// Run the tool to completion, keeping the worker's heartbeat alive. A cancel kills and reaps it.
async fn run_tool(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    command: Command,
) -> WorkerResult<()> {
    let control = async {
        let mut poll = tokio::time::interval(CANCEL_POLL);
        poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut last_heartbeat = Instant::now();
        loop {
            poll.tick().await;
            if cancel_requested_peek(api, job_id).await {
                return WorkerError::Canceled(CANCEL_MESSAGE.to_owned());
            }
            if last_heartbeat.elapsed() >= progress_report_interval(settings) {
                last_heartbeat = Instant::now();
                if let Err(error) = heartbeat(api, settings, WorkerStatus::Busy, Some(job_id)).await
                {
                    return error;
                }
            }
        }
    };
    let output = media_process::run_command(
        command,
        None,
        TOOL_TIMEOUT,
        control,
        media_process::read_tail,
    )
    .await;
    let output = match output {
        Ok(output) => output,
        Err(ProcessError::Control(error, cleanup)) => {
            if let Some(cleanup) = cleanup {
                tracing::error!(%cleanup, "DLSS 5 tool teardown reported a failure");
            }
            if matches!(error, WorkerError::Canceled(_)) {
                mark_job_canceled(api, job_id, CANCEL_MESSAGE).await?;
            }
            return Err(error);
        }
        Err(ProcessError::Spawn(error)) => {
            return Err(WorkerError::Engine(format!(
                "The DLSS 5 tool could not be started: {error}. Check it in Settings > Device."
            )))
        }
        Err(ProcessError::Io(error)) if error.kind() == std::io::ErrorKind::TimedOut => {
            return Err(WorkerError::Engine(format!(
                "The DLSS 5 tool did not finish within {} minutes and was stopped.",
                TOOL_TIMEOUT.as_secs() / 60
            )))
        }
        Err(ProcessError::Io(error)) => return Err(WorkerError::Io(error)),
    };
    if output.status.success() {
        return Ok(());
    }
    let log = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    tracing::warn!(
        event = "dlss5_tool_failed",
        jobId = %job_id,
        status = %output.status,
        log = %media_process::bounded_tail(&log, 20, 4000),
        "the DLSS 5 tool failed"
    );
    Err(WorkerError::Engine(dlss5::tool_failure(
        &log,
        &output.status.to_string(),
    )))
}

/// The tool writes exactly one PNG per input (`source.png_nr.png` in v1.4.1).
fn read_result(out_dir: &Path, expected: (u32, u32)) -> WorkerResult<DynamicImage> {
    let images: Vec<PathBuf> = std::fs::read_dir(out_dir)?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|extension| extension == "png"))
        .collect();
    let [path] = images.as_slice() else {
        return Err(WorkerError::Engine(format!(
            "The DLSS 5 tool finished but wrote {} images instead of one.",
            images.len()
        )));
    };
    let image = crate::image_decode::decode_image_any(path).map_err(|error| {
        WorkerError::Engine(format!("The DLSS 5 result could not be read: {error}"))
    })?;
    if image.dimensions() != expected {
        let ((width, height), (want_width, want_height)) = (image.dimensions(), expected);
        return Err(WorkerError::Engine(format!(
            "The DLSS 5 result is {width}×{height}, but the image is {want_width}×{want_height}."
        )));
    }
    Ok(image)
}

/// The result keeps the original's transparency exactly, and has none when the original had none.
fn restore_alpha(result: DynamicImage, original: &DynamicImage) -> DynamicImage {
    let DynamicImage::ImageRgba8(original) = original else {
        return DynamicImage::ImageRgb8(result.into_rgb8());
    };
    let mut result = result.into_rgba8();
    for (pixel, source) in result.pixels_mut().zip(original.pixels()) {
        pixel[3] = source[3];
    }
    DynamicImage::ImageRgba8(result)
}

#[cfg(test)]
mod tests;
