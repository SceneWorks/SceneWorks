//! Pre-source admission for one physical video window and its continuous timeline bookkeeping.

use gen_core::{GenerationRequest, H3Checkpoint};
use gen_core_h3::h3_windows::{H3WindowAllowance, H3WindowPlan};
use gen_core_ltx::ltx_windows::{LtxWindowAllowance, LtxWindowPlan};
use sceneworks_options::video_windows::{requested_h3_window_steps, VideoWindowOptions};
use serde_json::Value;

use crate::contracts::JsonObject;
use crate::video_request::{h3_video_window_protection, native_video_window_request};

use super::ltx_guides::ltx_guide_host_bytes_from_payload;

/// Stock H3 packed shape for application-side admission, before loading checkpoint facts.
pub fn h3_video_window_geometry(
    width: u32,
    height: u32,
    frames: u32,
) -> gen_core::Result<gen_core::h3_continuity::H3CarryGeometry> {
    super::h3_continuity::geometry(width, height, frames)
}

/// Price geometry and timeline-dependent staging without opening project assets or checkpoints.
/// The worker and provider validate again with actual conditioning, codec and storage facts.
pub(super) fn estimate_h3_video_windows(
    model: &str,
    width: u32,
    height: u32,
    options: &VideoWindowOptions,
    payload: &JsonObject,
) -> Result<H3WindowAllowance, String> {
    let steps = requested_h3_window_steps(payload, model)?;
    let geometry = h3_video_window_geometry(width, height, options.largest_window_frames())
        .map_err(|error| error.to_string())?;
    let mut request = GenerationRequest {
        prompt: payload
            .get("prompt")
            .and_then(Value::as_str)
            .unwrap_or("Video")
            .to_owned(),
        width,
        height,
        count: 1,
        fps: Some(sceneworks_options::video_request::MINIMAX_H3_FPS),
        steps: Some(steps),
        ..GenerationRequest::default()
    };
    let h3 = request.extensions.h3_mut();
    h3.checkpoint = Some(if model == "minimax_h3_ref" {
        H3Checkpoint::Reference
    } else {
        H3Checkpoint::Base
    });
    h3.protection = h3_video_window_protection(options);
    let job = native_video_window_request(options, Default::default(), None);
    H3WindowPlan::new(&request, &job)
        .and_then(|plan| plan.memory_allowance(geometry))
        .map_err(|error| error.to_string())
}

/// Device and host allowance for both native LTX stages, before media and checkpoint preparation.
pub(super) fn estimate_ltx_video_windows(
    width: u32,
    height: u32,
    options: &VideoWindowOptions,
    payload: &JsonObject,
) -> Result<LtxWindowAllowance, String> {
    let guide_bytes =
        ltx_guide_host_bytes_from_payload(width, height, options.largest_window_frames(), payload)?;
    let request = GenerationRequest {
        prompt: payload
            .get("prompt")
            .and_then(Value::as_str)
            .unwrap_or("Video")
            .to_owned(),
        width,
        height,
        count: 1,
        fps: Some(options.fps),
        steps: Some(8),
        video_mode: (!options.audio_enabled).then_some(gen_core::VideoMode::NoAudio),
        ..GenerationRequest::default()
    };
    let job = native_video_window_request(options, Default::default(), None);
    let mut allowance = LtxWindowPlan::new(&request, &job)
        .and_then(|plan| plan.memory_allowance())
        .map_err(|error| error.to_string())?;
    allowance.host_bytes = allowance
        .host_bytes
        .checked_add(guide_bytes)
        .ok_or_else(|| {
            "The LTX-2.3 continuous job exceeds the supported host memory size.".to_owned()
        })?;
    Ok(allowance)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sceneworks_options::video_windows::video_windows_options;
    use serde_json::json;

    #[test]
    fn h3_window_admission_scales_disk_but_keeps_device_one_window_sized() {
        let estimate = |total| {
            let payload = json!({
                "prompt": "Walk through the doorway.",
                "advanced": {
                    "steps": 4,
                    "videoWindows": { "totalFrames": total, "windowFrames": 192, "overlapFrames": 39 }
                }
            });
            let payload = payload.as_object().unwrap();
            let options = video_windows_options(payload, "minimax_h3", "text_to_video")
                .unwrap()
                .unwrap();
            estimate_h3_video_windows("minimax_h3", 384, 256, &options, payload).unwrap()
        };
        let short = estimate(482);
        let long = estimate(2_400);
        assert!(short.device_bytes > 0);
        assert_eq!(short.device_bytes, long.device_bytes);
        assert!(long.checkpoint_bytes > short.checkpoint_bytes);
        assert!(long.output_bytes > short.output_bytes);
    }

    #[test]
    fn ltx_guide_admission_prices_continuous_sources_in_host_ram() {
        let mut payload = json!({
            "prompt": "Walk through the doorway.",
            "fps": 24,
            "advanced": {
                "videoWindows": { "totalFrames": 1027, "windowFrames": 361, "overlapFrames": 25 }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let options = video_windows_options(&payload, "ltx_2_3", "text_to_video")
            .unwrap()
            .unwrap();
        let baseline = estimate_ltx_video_windows(384, 256, &options, &payload).unwrap();
        payload.insert("sourceClipAssetIds".to_owned(), json!(["one", "two"]));
        payload.insert("ltxGuideFrameCounts".to_owned(), json!([57, 65]));
        let with_guides = estimate_ltx_video_windows(384, 256, &options, &payload).unwrap();
        assert_eq!(
            with_guides.host_bytes - baseline.host_bytes,
            384 * 256 * 6 * (58 + 66)
        );
        assert_eq!(with_guides.device_bytes, baseline.device_bytes);
        assert_eq!(with_guides.checkpoint_bytes, baseline.checkpoint_bytes);
        assert_eq!(with_guides.output_bytes, baseline.output_bytes);
    }
}
