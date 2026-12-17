//! Continuous native generation uses one durable workspace and a separate attempt-local sink.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use gen_core::video_windows::{
    VideoWindowChunk, VideoWindowEvaluation, VideoWindowFusion, VideoWindowRequest, VideoWindowRun,
    VideoWindowSink, VideoWindowStatus,
};
use gen_core::{CancelFlag, GenerationRequest, Generator, Progress};
use gen_core_h3::h3_windows::{H3WindowAllowance, H3WindowPlan};
use sceneworks_core::project_store::{LongVideoWorkspace, LONG_VIDEO_RUN_ID_KEY};
use sceneworks_core::video_request::{native_video_window_request, VideoWindowOptions};

use super::{EncodedClip, VideoPlan, CANCEL_MESSAGE};
use crate::generation_lane::consumer::StreamEvent;
use crate::generation_lane::staging::{shared_stager, AttemptContext, AttemptOutputStager};
use crate::generation_lane::video_adapter::{
    attach_staged_video_paths, commit_staged_generation_outcome, StagedAssetAttemptPublisher,
};
use crate::generation_lane::{GenerationLanePlan, TypedGenerationOutput};
use crate::media_jobs::window_movie::{
    check_local_cancel, disk_reserve, encode_window_segment, WindowMovie,
};
use crate::media_jobs::FfmpegContext;
use crate::{
    check_cancel, json, update_job, ApiClient, JobSnapshot, JobStatus, JsonObject, ProgressStage,
    ProjectStore, Settings, Value, WorkerError, WorkerResult,
};
use tokio::sync::mpsc::Sender;

const FPS: u32 = gen_core::h3_continuity::H3_CONTINUITY_FPS;
pub(super) const ROUTE_REQUIRED: &str =
    "Continuous MiniMax-H3 video requires an installed native MLX or CUDA provider.";

pub(super) struct WindowExecution {
    pub native: VideoWindowRequest,
    attempt_root: PathBuf,
    api: ApiClient,
    settings: Settings,
    job_id: String,
    backend: String,
    attempt: AttemptContext,
    cache_read_budget: Duration,
}

pub(super) struct WindowOutput {
    run: VideoWindowRun,
    preview_window: Option<usize>,
    movie: Option<WindowMovie>,
    scratch: tempfile::TempDir,
    late_steps: usize,
    pub memory_decision: Option<super::VideoMemoryDecisionStamp>,
}

struct WindowCollector<'a> {
    execution: &'a WindowExecution,
    plan: &'a H3WindowPlan,
    runtime: &'a tokio::runtime::Handle,
    watchdog_events: &'a Sender<StreamEvent>,
    cancel: &'a CancelFlag,
    scratch: &'a Path,
    movie: Option<WindowMovie>,
    preview_window: Option<usize>,
    completed: Option<VideoWindowRun>,
    progress: ProgressThrottle,
    activity: ProgressThrottle,
    cache_read_budget: Duration,
    late_steps: usize,
}

#[derive(Default)]
struct ProgressThrottle(Option<std::time::Instant>);

impl ProgressThrottle {
    fn should_report(&mut self) -> bool {
        if self
            .0
            .is_some_and(|last| last.elapsed() < std::time::Duration::from_secs(1))
        {
            return false;
        }
        self.0 = Some(std::time::Instant::now());
        true
    }
}

impl WindowExecution {
    pub(super) fn prepare(
        &mut self,
        request: &GenerationRequest,
    ) -> WorkerResult<(H3WindowPlan, H3WindowAllowance)> {
        let native = |error| crate::classify_engine_error("Continuous H3 window plan", error);
        let plan = H3WindowPlan::new(request, &self.native).map_err(native)?;
        let (width, height) = plan.canvas();
        let largest = plan
            .windows()
            .iter()
            .map(|window| window.frames)
            .max()
            .ok_or_else(|| WorkerError::Engine("Continuous H3 planned zero windows.".into()))?;
        let geometry = sceneworks_core::admission::video_windows::h3_video_window_geometry(
            width,
            height,
            largest as u32,
        )
        .map_err(native)?;
        let allowance = plan.memory_allowance(geometry).map_err(native)?;
        let will_pause = self.native.pause_after_window.is_some()
            || self.native.pause_after_blend_step.is_some();
        let mux_reserve = disk_reserve(
            plan.canvas(),
            largest as u64,
            if will_pause { 0 } else { plan.total_frames() },
            if will_pause {
                0
            } else {
                plan.windows().len() as u64
            },
            self.native.preview_on_pause,
        )?;
        let native_free = sceneworks_core::disk::disk_free_bytes(&self.native.workspace)?;
        let output_free = sceneworks_core::disk::disk_free_bytes(&self.attempt_root)?;
        let known = owned_checkpoint_bytes(&self.native.workspace, &request.cancel)?;
        // Both paths are under the same project. Leave the media allowance free even when
        // a provider's exact conditioning workspace is larger than the shared slot estimate.
        let available = native_free.min(output_free);
        let cap = available.saturating_sub(mux_reserve).saturating_add(known);
        if available < mux_reserve || cap < allowance.checkpoint_bytes {
            return Err(WorkerError::InvalidPayload(format!(
                "Continuous video needs {} bytes for checkpoints and {mux_reserve} bytes to assemble its movie. The project has {available} bytes free and {known} bytes of existing checkpoints.",
                allowance.checkpoint_bytes,
            )));
        }
        self.native.checkpoint_byte_limit = Some(cap);
        let late_steps = plan.schedule().num_evals() - self.native.handoff_step;
        self.cache_read_budget =
            checkpoint_sweep_budget(known, allowance, self.native.handoff_step, late_steps);
        Ok((plan, allowance))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn render(
        &self,
        generator: &dyn Generator,
        request: &mut GenerationRequest,
        context: Option<&gen_core::MemoryRunContext>,
        native_workspace_bytes: u64,
        plan: &H3WindowPlan,
        runtime: &tokio::runtime::Handle,
        on_progress: &mut dyn FnMut(Progress),
        watchdog: (&Sender<StreamEvent>, bool),
    ) -> WorkerResult<WindowOutput> {
        check_local_cancel(&request.cancel)?;
        let scratch = tempfile::Builder::new()
            .prefix("h3-window-media-")
            .tempdir_in(&self.attempt_root)?;
        let late_steps = plan.schedule().num_evals() - self.native.handoff_step;
        let cancel = request.cancel.clone();
        let mut collector = WindowCollector {
            execution: self,
            plan,
            runtime,
            watchdog_events: watchdog.0,
            cache_read_budget: if watchdog.1 {
                self.cache_read_budget
            } else {
                Duration::ZERO
            },
            cancel: &cancel,
            scratch: scratch.path(),
            movie: None,
            preview_window: None,
            completed: None,
            progress: ProgressThrottle::default(),
            activity: ProgressThrottle::default(),
            late_steps,
        };
        let run = crate::memory_strategy::generate_video_windows_with_scope(
            generator,
            request,
            context,
            native_workspace_bytes,
            &self.native,
            &mut collector,
            on_progress,
        )
        .map_err(|error| match error {
            gen_core::Error::Backend(inner) if inner.is::<WorkerError>() => *inner
                .downcast::<WorkerError>()
                .expect("confirmed worker error type"),
            other => crate::classify_engine_error("Continuous H3 generation failed", other),
        })?;
        check_local_cancel(&request.cancel)?;
        let WindowCollector {
            movie,
            preview_window,
            completed,
            ..
        } = collector;
        verify_native_result(
            &self.native,
            plan,
            &run,
            completed.as_ref(),
            preview_window,
            movie.is_some(),
        )?;
        Ok(WindowOutput {
            run,
            preview_window,
            movie,
            scratch,
            late_steps,
            memory_decision: None,
        })
    }

    fn context<'a>(&'a self, cancel: &'a CancelFlag) -> FfmpegContext<'a> {
        FfmpegContext::new(&self.api, &self.settings, &self.job_id, CANCEL_MESSAGE)
            .leaving_cancel_to_caller()
            .with_local_cancel(cancel)
    }
}

fn verify_native_result(
    job: &VideoWindowRequest,
    plan: &H3WindowPlan,
    run: &VideoWindowRun,
    completed: Option<&VideoWindowRun>,
    preview: Option<usize>,
    has_movie: bool,
) -> WorkerResult<()> {
    use gen_core::h3_continuity::clock_boundary;
    use gen_core_h3::h3_audio_config::AUDIO_SAMPLE_RATE;
    let expected_samples = clock_boundary(plan.total_frames(), AUDIO_SAMPLE_RATE)
        .map_err(|error| crate::classify_engine_error("Continuous video audio clock", error))?;
    let late_steps = plan.schedule().num_evals() - job.handoff_step;
    let window_count = plan.windows().len();
    let plan_matches = run.frames == plan.total_frames()
        && run.sample_frames == expected_samples
        && run.window_count == window_count;
    let status_matches = match run.status {
        VideoWindowStatus::Complete => {
            completed == Some(run)
                && has_movie
                && preview.is_none()
                && job.pause_after_window.is_none()
                && job.pause_after_blend_step.is_none()
                && run.early_windows == window_count
                && run.blend_steps == late_steps
        }
        VideoWindowStatus::Paused => {
            let pause_matches = match (job.pause_after_window, job.pause_after_blend_step) {
                (Some(window), None) => {
                    run.early_windows == window + 1
                        && run.blend_steps == 0
                        && preview == job.preview_on_pause.then_some(window)
                }
                (None, Some(step)) => {
                    run.early_windows == window_count
                        && run.blend_steps == step
                        && preview.is_none()
                }
                _ => false,
            };
            pause_matches && completed.is_none() && preview.is_some() == has_movie
        }
    };
    if !plan_matches || !status_matches {
        return Err(WorkerError::Engine(
            "Native continuous video returned an inconsistent completion report.".into(),
        ));
    }
    Ok(())
}

fn checkpoint_sweep_budget(
    retained_bytes: u64,
    allowance: H3WindowAllowance,
    early_steps: usize,
    late_steps: usize,
) -> Duration {
    // Each cached late barrier verifies at most its predictions and blended slots.
    // Native allowance reserves at least one initial, all early, and both late slot
    // generations for every window. Use a conservative local read+hash throughput.
    const CACHE_READ_BYTES_PER_SECOND: u64 = 8 * 1024 * 1024;
    let slot_generations = (1 + early_steps + 2 * late_steps) as u64;
    let sweep_bytes = allowance
        .checkpoint_bytes
        .div_ceil(slot_generations)
        .saturating_mul(2);
    Duration::from_secs(
        retained_bytes
            .min(sweep_bytes)
            .div_ceil(CACHE_READ_BYTES_PER_SECOND),
    )
    .min(Duration::from_secs(12 * 60 * 60))
}

fn owned_checkpoint_bytes(workspace: &Path, cancel: &CancelFlag) -> WorkerResult<u64> {
    // The provider owns this versioned directory. Credit only its confined sealed slots,
    // not transient files, previous previews or arbitrary files in the project workspace.
    let root = workspace.join("h3-checkpoints-v1");
    match fs::symlink_metadata(&root) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error.into()),
        Ok(meta) if !meta.is_dir() || meta.file_type().is_symlink() => {
            return Err(WorkerError::InvalidPayload(
                "The native checkpoint directory is unsafe.".into(),
            ));
        }
        Ok(_) => {}
    }
    let mut bytes = 0u64;
    for entry in fs::read_dir(root)? {
        check_local_cancel(cancel)?;
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !name.ends_with(".bin") || name == "pending.bin" {
            continue;
        }
        let meta = fs::symlink_metadata(entry.path())?;
        if meta.is_file() && !meta.file_type().is_symlink() {
            bytes = bytes.saturating_add(meta.len());
        }
    }
    Ok(bytes)
}

impl WindowCollector<'_> {
    fn append(&mut self, chunk: VideoWindowChunk<'_>, preview: bool) -> WorkerResult<()> {
        check_local_cancel(self.cancel)?;
        if self.completed.is_some() || self.preview_window.is_some() {
            return Err(WorkerError::Engine(
                "Native continuous video wrote media after its output boundary.".into(),
            ));
        }
        self.pulse()?;
        let window = self.plan.windows().get(chunk.window).ok_or_else(|| {
            WorkerError::Engine("Native continuous video wrote an unknown window.".into())
        })?;
        let range = if preview {
            if Some(window.index) != self.execution.native.pause_after_window
                || !self.execution.native.preview_on_pause
            {
                return Err(WorkerError::Engine(
                    "Native continuous video wrote an unrequested preview.".into(),
                ));
            }
            window.start_frame
                ..(window.start_frame + window.frames as u64).min(self.plan.total_frames())
        } else {
            window.output_frames.clone()
        };
        if chunk.frame_start != range.start || chunk.frames.len() as u64 != range.end - range.start
        {
            return Err(WorkerError::Engine(
                "Native continuous video wrote the wrong retained frame span.".into(),
            ));
        }
        let movie = match self.movie.as_mut() {
            Some(movie) if !preview => movie,
            Some(_) => {
                return Err(WorkerError::Engine(
                    "Native continuous video mixed its preview and movie streams.".into(),
                ))
            }
            None => self.movie.insert(WindowMovie::new(
                self.scratch.join("picture"),
                self.plan.canvas(),
                if preview { chunk.frame_start } else { 0 },
            )?),
        };
        let (args, raw) = movie.append_picture_and_sound(chunk, self.cancel, || {
            pulse(self.cancel, &mut self.activity, self.watchdog_events)
        })?;
        let watchdog = self.watchdog_events.clone();
        self.runtime.block_on(crate::progress::with_active_attempt(
            Some(self.execution.attempt.clone()),
            encode_window_segment(args, Some(self.execution.context(self.cancel)), move || {
                let _ = watchdog.try_send(StreamEvent::Activity);
            }),
        ))?;
        fs::remove_file(raw)?;
        if preview {
            self.preview_window = Some(window.index);
        }
        self.pulse()
    }

    fn pulse(&mut self) -> WorkerResult<()> {
        pulse(self.cancel, &mut self.activity, self.watchdog_events)
    }
}

fn pulse(
    cancel: &CancelFlag,
    activity: &mut ProgressThrottle,
    events: &Sender<StreamEvent>,
) -> WorkerResult<()> {
    if activity.should_report() && events.blocking_send(StreamEvent::Activity).is_err() {
        cancel.cancel();
    }
    check_local_cancel(cancel)
}

impl VideoWindowSink for WindowCollector<'_> {
    fn push(&mut self, chunk: VideoWindowChunk<'_>) -> gen_core::Result<()> {
        self.append(chunk, false).map_err(sink_error)
    }

    fn preview(&mut self, chunk: VideoWindowChunk<'_>) -> gen_core::Result<()> {
        self.append(chunk, true).map_err(sink_error)
    }

    fn evaluation(&mut self, _evaluation: VideoWindowEvaluation) -> gen_core::Result<()> {
        self.pulse().map_err(sink_error)
    }

    fn fusion(&mut self, _fusion: VideoWindowFusion) -> gen_core::Result<()> {
        self.pulse().map_err(sink_error)
    }

    fn checkpoint(&mut self, run: &VideoWindowRun) -> gen_core::Result<()> {
        let cache_read_budget =
            if run.early_windows == run.window_count && run.blend_steps < self.late_steps {
                self.cache_read_budget
            } else {
                Duration::ZERO
            };
        if self
            .watchdog_events
            .blocking_send(StreamEvent::CheckpointActivity { cache_read_budget })
            .is_err()
        {
            self.cancel.cancel();
        }
        check_local_cancel(self.cancel).map_err(sink_error)?;
        if !self.progress.should_report() {
            return Ok(());
        }
        self.runtime
            .block_on(crate::progress::with_active_attempt(
                Some(self.execution.attempt.clone()),
                update_job(
                    &self.execution.api,
                    &self.execution.job_id,
                    super::video_progress(
                        JobStatus::Running,
                        ProgressStage::Checkpointing,
                        render_fraction(run, self.late_steps),
                        "Saved a continuous video checkpoint.",
                        Some(result_metadata(run, "rendering", None)),
                        &self.execution.backend,
                    ),
                ),
            ))
            .map_err(sink_error)?;
        Ok(())
    }

    fn complete(&mut self, run: &VideoWindowRun) -> gen_core::Result<()> {
        check_local_cancel(self.cancel).map_err(sink_error)?;
        let timing = self
            .movie
            .as_ref()
            .map(WindowMovie::timing)
            .transpose()
            .map_err(sink_error)?;
        if self.completed.is_some()
            || self.preview_window.is_some()
            || run.status != VideoWindowStatus::Complete
            || timing != Some((run.frames, run.sample_frames))
        {
            return Err(gen_core::Error::Msg(
                "Native continuous video did not complete the requested picture and audio span."
                    .into(),
            ));
        }
        self.completed = Some(run.clone());
        Ok(())
    }
}

fn sink_error(error: WorkerError) -> gen_core::Error {
    match error {
        WorkerError::Canceled(_) => gen_core::Error::Canceled,
        other => gen_core::Error::backend(other),
    }
}

fn render_fraction(run: &VideoWindowRun, late_steps: usize) -> f64 {
    let early = run.early_windows as f64 / run.window_count.max(1) as f64;
    let late = run.blend_steps as f64 / late_steps.max(1) as f64;
    0.2 + 0.28 * early.min(1.0) + 0.27 * late.min(1.0)
}

fn result_metadata(run: &VideoWindowRun, status: &str, preview: Option<usize>) -> JsonObject {
    let mut facts = json!({
        "status": status,
        "windowCount": run.window_count,
        "earlyWindows": run.early_windows,
        "blendSteps": run.blend_steps,
        "reusedCheckpoints": run.reused_checkpoints,
        "writtenCheckpoints": run.written_checkpoints,
        "auxiliaryEvaluations": run.auxiliary_evaluations,
        "frameCount": run.frames,
        "audioSampleCount": run.sample_frames
    });
    if let Some(window) = preview {
        facts["previewWindow"] = json!(window);
    }
    JsonObject::from_iter([("longVideo".to_owned(), facts)])
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn run(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &VideoPlan,
    project_path: &Path,
    backend: &str,
    lane_plan: GenerationLanePlan,
    preload_heartbeat: crate::progress::HeartbeatPump,
    engine_id: &'static str,
    options: VideoWindowOptions,
) -> WorkerResult<()> {
    let run_id = job
        .payload
        .get(LONG_VIDEO_RUN_ID_KEY)
        .and_then(Value::as_str)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(
                "Continuous video is missing its authorized workspace.".into(),
            )
        })?;
    let attempt = crate::progress::current_attempt_context().ok_or_else(|| {
        WorkerError::InvalidPayload("Continuous video requires an active worker attempt.".into())
    })?;
    let stager = shared_stager(AttemptOutputStager::for_active_attempt(
        project_path.to_owned(),
        &job.id,
        &settings.worker_id,
    ));
    let (staged_rel, staged) = stager
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .prepare_staged_target(&plan.media_rel)?;
    let attempt_root = staged
        .parent()
        .ok_or_else(|| WorkerError::Engine("Missing staged media parent.".into()))?
        .to_owned();

    let store = ProjectStore::new(settings.data_dir.clone(), "worker");
    let project_id = plan.request.project_id.clone();
    let run_id = run_id.to_owned();
    let workspace = crate::load_progress::spawn_blocking(move || {
        let workspace = store.lock_long_video_workspace(&project_id, &run_id)?;
        workspace.clear_previews()?;
        Ok::<_, WorkerError>(workspace)
    })
    .await
    .map_err(|error| crate::task_join_error("lock continuous video workspace", error))??;
    let preview_path = workspace.preview_path(&job.id, &attempt.attempt_id)?;
    let execution = WindowExecution {
        native: native_video_window_request(&options, workspace.path().to_owned(), None),
        attempt_root,
        api: api.clone(),
        settings: settings.clone(),
        job_id: job.id.clone(),
        backend: backend.to_owned(),
        attempt,
        cache_read_budget: Duration::ZERO,
    };
    let (mut output, raw_settings, adapter) = super::minimax_h3::generate_h3_windows(
        api,
        settings,
        job,
        &plan.request,
        project_path,
        engine_id,
        backend,
        &options,
        execution,
    )
    .await?;
    check_cancel(api, &job.id, CANCEL_MESSAGE).await?;
    let raw_settings =
        super::record_video_memory_decision(raw_settings, output.memory_decision.as_ref());
    let context = Some(FfmpegContext::new(api, settings, &job.id, CANCEL_MESSAGE));
    if output.run.status == VideoWindowStatus::Paused {
        if let Some(movie) = output.movie.take() {
            let preview = output.scratch.path().join("preview.mp4");
            movie.finish(&preview, None, context).await?;
            check_cancel(api, &job.id, CANCEL_MESSAGE).await?;
            tokio::fs::OpenOptions::new()
                .write(true)
                .open(&preview)
                .await?
                .sync_all()
                .await?;
            tokio::fs::rename(&preview, &preview_path).await?;
        }
        check_cancel(api, &job.id, CANCEL_MESSAGE).await?;
        drop(preload_heartbeat);
        report_pause(workspace, api, &job.id, backend, &output).await?;
        return Ok(());
    }
    update_job(
        api,
        &job.id,
        super::video_progress(
            JobStatus::Running,
            ProgressStage::Muxing,
            0.81,
            "Assembling continuous video.",
            Some(result_metadata(&output.run, "rendering", None)),
            backend,
        ),
    )
    .await?;
    // The native master seed remains a decimal string in videoWindows, even when it does
    // not fit the legacy i64 asset seed field.
    let seed =
        i64::try_from(options.seed).unwrap_or_else(|_| super::resolve_video_seed(&plan.request));
    let workflow = output.scratch.path().join("workflow.ffmeta");
    let embedded = super::video_workflow_metadata(
        settings,
        job,
        &plan.request,
        plan,
        seed,
        raw_settings.as_object(),
        &workflow,
    );
    let movie = output
        .movie
        .take()
        .expect("verified native completion has a movie");
    let (frames, samples) = movie
        .finish(&staged, embedded.then_some(workflow.as_path()), context)
        .await?;
    check_cancel(api, &job.id, CANCEL_MESSAGE).await?;
    super::write_poster_frame(&staged).await;
    let clip = EncodedClip {
        frames: frames as usize,
        fps: FPS,
        has_audio: samples != 0,
    };
    let mut fact = super::video_asset_fact(plan, seed, adapter, raw_settings, None, clip);
    fact["byteSize"] = json!(tokio::fs::metadata(&staged).await?.len());
    attach_staged_video_paths(&mut fact, &plan.media_rel, staged_rel, &staged)?;
    let mut result = super::streaming_result(plan, &fact, adapter);
    result.extend(result_metadata(&output.run, "complete", None));
    drop(output);
    drop(preload_heartbeat);
    let mut publisher = StagedAssetAttemptPublisher::new(
        api,
        &job.id,
        Some(backend),
        CANCEL_MESSAGE,
        Some(result),
        Some(stager),
    );
    // Release the project workspace lock before the API atomically promotes the attempt
    // and reclaims its checkpoints. The provider and movie writer have finished using it.
    drop(workspace);
    commit_staged_generation_outcome(
        lane_plan,
        "Generated continuous video.".to_owned(),
        vec![fact],
        vec![TypedGenerationOutput::Video {
            frames: frames as u32,
            fps: FPS as f32,
            has_audio: clip.has_audio,
        }],
        &mut publisher,
    )
    .await?;
    Ok(())
}

async fn report_pause(
    workspace: LongVideoWorkspace,
    api: &ApiClient,
    job_id: &str,
    backend: &str,
    output: &WindowOutput,
) -> WorkerResult<()> {
    // An authorized successor may claim the retry as soon as the API commits Interrupted.
    // Release the workspace after its preview is durable and before the terminal request.
    drop(workspace);
    crate::progress::update_job_terminal_with_redelivery(
        api,
        job_id,
        super::video_progress(
            JobStatus::Interrupted,
            ProgressStage::Interrupted,
            render_fraction(&output.run, output.late_steps),
            "Continuous video paused for review.",
            Some(result_metadata(
                &output.run,
                "paused",
                output.preview_window,
            )),
            backend,
        ),
    )
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::video_windows::VideoWindowBlend;

    #[tokio::test]
    async fn continuous_pause_releases_workspace_before_terminal_acknowledgment() {
        use axum::{routing::post, Json, Router};
        use sceneworks_core::contracts::{JobType, ProgressRequest};
        use sceneworks_core::jobs_store::{CreateJob, JobsStore};
        use sceneworks_core::project_store::new_long_video_run_id;

        let root = tempfile::tempdir().unwrap();
        let store = ProjectStore::new(root.path().to_owned(), "worker");
        let project = store.create_project("Continuous preview lock").unwrap();
        let run_id = new_long_video_run_id().unwrap();
        let workspace = store
            .lock_long_video_workspace(&project.id, &run_id)
            .unwrap();
        let jobs = JobsStore::new(root.path().join("fixture.sqlite"));
        jobs.initialize().unwrap();
        let mut job = jobs
            .create_job(CreateJob {
                job_type: JobType::VideoGenerate,
                project_id: Some(project.id.clone()),
                project_name: None,
                payload: JsonObject::new(),
                requested_gpu: "auto".into(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status: None,
                memory_warning: None,
            })
            .unwrap();
        job.status = JobStatus::Interrupted;
        let job_id = job.id.clone();
        fs::write(
            workspace.preview_path(&job_id, "first-attempt").unwrap(),
            b"review movie",
        )
        .unwrap();
        let owner = root.path().to_owned();
        let handler = move |Json(progress): Json<ProgressRequest>| {
            let job = job.clone();
            let run_id = run_id.clone();
            let project_id = project.id.clone();
            let owner = owner.clone();
            async move {
                assert_eq!(progress.status, JobStatus::Interrupted);
                let store = ProjectStore::new(owner, "successor");
                let resumed = store
                    .lock_long_video_workspace(&project_id, &run_id)
                    .unwrap();
                let reviewed = resumed.preview_path(&job.id, "first-attempt").unwrap();
                assert_eq!(fs::read(reviewed).unwrap(), b"review movie");
                Json(job)
            }
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let app = Router::new().route("/api/v1/jobs/:job_id/progress", post(handler));
        let mut settings = crate::test_env::offline_settings();
        settings.api_url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let api = ApiClient::new(&settings);
        let output = WindowOutput {
            run: VideoWindowRun {
                status: VideoWindowStatus::Paused,
                window_count: 2,
                early_windows: 1,
                blend_steps: 0,
                reused_checkpoints: 0,
                written_checkpoints: 3,
                auxiliary_evaluations: 0,
                frames: 245,
                sample_frames: 326_667,
            },
            preview_window: Some(0),
            movie: None,
            scratch: tempfile::tempdir().unwrap(),
            late_steps: 2,
            memory_decision: None,
        };
        let result = report_pause(workspace, &api, &job_id, "mlx", &output).await;
        server.abort();
        result.unwrap();
    }

    #[test]
    fn continuous_result_only_accepts_requested_review_and_verified_completion() {
        let mut job = VideoWindowRequest {
            total_frames: 482,
            window_frames: 192,
            overlap_frames: 39,
            handoff_step: 2,
            blend: VideoWindowBlend::Linear,
            blend_strength: 1.0,
            seed: u64::MAX,
            windows: Vec::new(),
            workspace: PathBuf::new(),
            checkpoint_byte_limit: None,
            pause_after_window: Some(1),
            pause_after_blend_step: None,
            require_resume_after_blend_step: None,
            preview_on_pause: true,
        };
        let request = GenerationRequest {
            prompt: "A rabbit crosses a meadow.".into(),
            width: 384,
            height: 256,
            count: 1,
            fps: Some(FPS),
            frames: Some(192),
            steps: Some(4),
            seed: Some(job.seed),
            ..GenerationRequest::default()
        };
        let plan = H3WindowPlan::new(&request, &job).unwrap();
        let mut report = VideoWindowRun {
            status: VideoWindowStatus::Paused,
            window_count: 3,
            early_windows: 2,
            blend_steps: 0,
            reused_checkpoints: 0,
            written_checkpoints: 6,
            auxiliary_evaluations: 2,
            frames: 482,
            sample_frames: 642_667,
        };

        assert!(verify_native_result(&job, &plan, &report, None, Some(1), true).is_ok());
        assert!(verify_native_result(&job, &plan, &report, None, Some(0), true).is_err());
        assert!(verify_native_result(&job, &plan, &report, None, Some(1), false).is_err());

        job.pause_after_window = None;
        job.preview_on_pause = false;
        assert!(verify_native_result(&job, &plan, &report, None, None, false).is_err());
        report.status = VideoWindowStatus::Complete;
        report.early_windows = 3;
        report.blend_steps = 2;
        assert!(verify_native_result(&job, &plan, &report, None, None, true).is_err());
        assert!(verify_native_result(&job, &plan, &report, Some(&report), None, true).is_ok());
        report.sample_frames -= 1;
        assert!(verify_native_result(&job, &plan, &report, Some(&report), None, true).is_err());
    }
}
