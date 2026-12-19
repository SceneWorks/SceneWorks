//! Adapt native family plans to the worker's shared window sink and admission.

use std::ops::Range;

use gen_core::video_windows::VideoWindowRequest;
use gen_core::GenerationRequest;
use gen_core_h3::h3_windows::H3WindowPlan;
use gen_core_ltx::ltx_windows::LtxWindowPlan;

use crate::media_jobs::window_movie::WindowMovieClock;
use crate::{WorkerError, WorkerResult};

#[derive(Clone, Copy)]
pub(super) enum WindowFamily {
    H3,
    Ltx,
}

impl WindowFamily {
    pub(super) fn for_engine(engine: &str) -> WorkerResult<Self> {
        match engine {
            "minimax_h3" => Ok(Self::H3),
            "ltx_2_3" | "ltx_2_3_distilled" => Ok(Self::Ltx),
            _ => Err(WorkerError::InvalidPayload(
                "Continuous video requires an installed native MiniMax-H3 or LTX-2.3 provider."
                    .into(),
            )),
        }
    }

    pub(super) fn checkpoint_directory(self) -> &'static str {
        match self {
            Self::H3 => "h3-checkpoints-v1",
            Self::Ltx => "ltx-checkpoints-v1",
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct WindowAllowance {
    pub host_bytes: u64,
    pub device_bytes: u64,
    pub checkpoint_bytes: u64,
}

impl WindowAllowance {
    pub(super) fn combined_bytes(self) -> u64 {
        self.host_bytes.saturating_add(self.device_bytes)
    }
}

pub(super) struct WindowPlan {
    native: NativePlan,
    pub canvas: (u32, u32),
    pub clock: WindowMovieClock,
    pub total_frames: u64,
    pub largest_window: usize,
    pub window_count: usize,
    pub late_steps: usize,
    pub cached_bytes_between_checkpoints: u64,
}

enum NativePlan {
    H3(H3WindowPlan),
    Ltx(LtxWindowPlan),
}

impl WindowPlan {
    pub(super) fn new(
        family: WindowFamily,
        request: &GenerationRequest,
        job: &VideoWindowRequest,
    ) -> WorkerResult<(Self, WindowAllowance)> {
        let invalid = |error| crate::classify_engine_error("Continuous video window plan", error);
        let total_frames = job.total_frames as u64;
        let handoff = job.handoff_step;
        match family {
            WindowFamily::H3 => {
                let plan = H3WindowPlan::new(request, job).map_err(invalid)?;
                let (width, height) = plan.canvas();
                let largest_window = plan
                    .windows()
                    .iter()
                    .map(|window| window.frames)
                    .max()
                    .ok_or_else(no_windows)?;
                let geometry = sceneworks_core::admission::video_windows::h3_video_window_geometry(
                    width,
                    height,
                    largest_window as u32,
                )
                .map_err(invalid)?;
                let allowance = plan.memory_allowance(geometry).map_err(invalid)?;
                let late_steps = plan.schedule().num_evals() - handoff;
                Ok((
                    Self {
                        canvas: (width, height),
                        clock: WindowMovieClock::H3,
                        total_frames,
                        largest_window,
                        window_count: plan.windows().len(),
                        late_steps,
                        cached_bytes_between_checkpoints: allowance
                            .checkpoint_bytes
                            .div_ceil((1 + handoff + 2 * late_steps) as u64)
                            .saturating_mul(2),
                        native: NativePlan::H3(plan),
                    },
                    WindowAllowance {
                        host_bytes: allowance.host_bytes,
                        device_bytes: allowance.device_bytes,
                        checkpoint_bytes: allowance.checkpoint_bytes,
                    },
                ))
            }
            WindowFamily::Ltx => {
                let plan = LtxWindowPlan::new(request, job).map_err(invalid)?;
                let largest = plan
                    .windows()
                    .iter()
                    .max_by_key(|window| window.frames)
                    .ok_or_else(no_windows)?;
                let geometry = plan.geometry(largest);
                let allowance = plan.memory_allowance().map_err(invalid)?;
                let early_steps = handoff + handoff.min(2);
                let late_steps = (gen_core_ltx::LTX_NATIVE_DISTILLED_STEPS
                    + gen_core_ltx::LTX_STAGE2_STEPS) as usize
                    - early_steps;
                let stage2_plane = geometry
                    .video_plane_values(gen_core::ltx_continuity::LtxCarryStage::Stage2)
                    .map_err(invalid)?;
                let stage2_sweep_bytes = plan
                    .windows()
                    .iter()
                    .try_fold(0u64, |sum, window| {
                        gen_core::window_checkpoint::file_bytes([
                            stage2_plane * window.video_latents.len(),
                            gen_core::ltx_continuity::LtxCarryGeometry::AUDIO_ROW_VALUES
                                * window.audio_latents.len(),
                        ])
                        .map(|bytes| sum.saturating_add(bytes))
                    })
                    .map_err(invalid)?;
                // A cache-only Stage2 early pass has no individual checkpoint callbacks.
                // Bound that whole pass, clean context reads and its first late sweep at full resolution.
                let cached_bytes_between_checkpoints =
                    stage2_sweep_bytes.saturating_mul((5 + handoff.min(2)) as u64);
                Ok((
                    Self {
                        canvas: (geometry.width, geometry.height),
                        clock: WindowMovieClock::Ltx {
                            fps: geometry.fps,
                            audio: plan.audio_enabled(),
                        },
                        total_frames,
                        largest_window: geometry.frames,
                        window_count: plan.windows().len(),
                        late_steps,
                        cached_bytes_between_checkpoints,
                        native: NativePlan::Ltx(plan),
                    },
                    WindowAllowance {
                        host_bytes: allowance.host_bytes,
                        device_bytes: allowance.device_bytes,
                        checkpoint_bytes: allowance.checkpoint_bytes,
                    },
                ))
            }
        }
    }

    pub(super) fn output_span(&self, index: usize, preview: bool) -> Option<Range<u64>> {
        let (start, frames, output) = match &self.native {
            NativePlan::H3(plan) => {
                let window = plan.windows().get(index)?;
                (window.start_frame, window.frames, &window.output_frames)
            }
            NativePlan::Ltx(plan) => {
                let window = plan.windows().get(index)?;
                (window.start_frame, window.frames, &window.output_frames)
            }
        };
        Some(if preview {
            start..(start + frames as u64).min(self.total_frames)
        } else {
            output.clone()
        })
    }
}

fn no_windows() -> WorkerError {
    WorkerError::Engine("Continuous video planned zero windows.".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::video_windows::VideoWindowBlend;

    #[test]
    fn ltx23_native_windows_plan_beyond_single_clip_with_two_stages_and_exact_sound() {
        let job = VideoWindowRequest {
            total_frames: 1027,
            window_frames: 361,
            overlap_frames: 25,
            handoff_step: 2,
            blend: VideoWindowBlend::Linear,
            blend_strength: 1.0,
            seed: u64::MAX,
            windows: Vec::new(),
            workspace: Default::default(),
            checkpoint_byte_limit: None,
            pause_after_window: None,
            pause_after_blend_step: None,
            require_resume_after_blend_step: None,
            preview_on_pause: false,
        };
        let mut request = GenerationRequest {
            prompt: "A cart moves through the village.".into(),
            width: 384,
            height: 256,
            fps: Some(24),
            frames: Some(361),
            count: 1,
            seed: Some(job.seed),
            steps: Some(gen_core_ltx::LTX_NATIVE_DISTILLED_STEPS),
            ..Default::default()
        };
        let (plan, allowance) = WindowPlan::new(WindowFamily::Ltx, &request, &job).unwrap();
        assert_eq!(plan.window_count, 3);
        assert_eq!(plan.late_steps, 7);
        assert_eq!(plan.largest_window, 361);
        assert_eq!(plan.output_span(2, true), Some(672..1027));
        assert_eq!(plan.output_span(2, false).unwrap().end, 1027);
        assert_eq!(plan.clock.sample_at(plan.total_frames).unwrap(), 2_054_000);
        assert!(allowance.device_bytes > 0);
        assert!(allowance.checkpoint_bytes > allowance.device_bytes);

        request.video_mode = Some("no_audio".into());
        let (muted, _) = WindowPlan::new(WindowFamily::Ltx, &request, &job).unwrap();
        assert_eq!(muted.clock.sample_rate(), None);
        assert_eq!(muted.clock.sample_at(muted.total_frames).unwrap(), 0);
    }
}
