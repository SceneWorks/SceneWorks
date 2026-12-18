//! Model-specific authoring validation for the shared continuous video request.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

use crate::contracts::JsonObject;
use crate::h3_composition::{is_minimax_h3_catalog_model, minimax_h3_catalog_modes};
use crate::ltx_continuity::{
    is_catalog_ltx23, ltx23_video_span, LTX23_AUDIO_RATE, LTX23_TEMPORAL_STRIDE,
};
use crate::video_request::{MINIMAX_H3_FPS, MINIMAX_H3_LEGAL_FRAME_COUNTS};

pub const VIDEO_WINDOWS_KEY: &str = "videoWindows";
pub const VIDEO_WINDOWS_NAG_REFUSAL: &str = "Turn off NAG to generate Continuous video.";
const MAX_H3_TIMELINE_FRAMES: u32 = 1 << 22;
const H3_SAMPLE_RATE: u64 = 32_000;
const DEFAULT_WINDOW: u32 = 192;
const DEFAULT_OVERLAP: u32 = 39;
const MAX_SAFE_JS_INTEGER: u64 = (1 << 53) - 1;
const LTX23_STAGE1_STEPS: u32 = 8;
const LTX23_STAGE2_STEPS: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoWindowFamily {
    H3,
    Ltx23,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoWindowBlend {
    Uniform,
    #[default]
    Linear,
    Cosine,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VideoWindowOverrideOptions {
    pub window: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(
        serialize_with = "serialize_optional_seed",
        skip_serializing_if = "Option::is_none"
    )]
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VideoWindowOptions {
    pub total_frames: u32,
    pub window_frames: u32,
    pub overlap_frames: u32,
    pub handoff_step: u32,
    pub blend: VideoWindowBlend,
    pub blend_strength: f32,
    #[serde(serialize_with = "serialize_seed")]
    pub seed: u64,
    pub windows: Vec<VideoWindowOverrideOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pause_after_window: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pause_after_blend_step: Option<u32>,
    pub preview_on_pause: bool,
    pub preserve_scene: bool,
    #[serde(skip)]
    pub family: VideoWindowFamily,
    #[serde(skip)]
    pub fps: u32,
    #[serde(skip)]
    pub audio_enabled: bool,
}

impl VideoWindowOptions {
    pub fn window_count(&self) -> u32 {
        window_count(self.total_frames, self.window_frames, self.overlap_frames)
    }

    /// Long-video memory admission still starts from one legal native window.
    pub fn largest_window_frames(&self) -> u32 {
        let logical = self.total_frames.min(self.window_frames);
        match self.family {
            VideoWindowFamily::H3 => MINIMAX_H3_LEGAL_FRAME_COUNTS
                .into_iter()
                .find(|frames| *frames >= logical)
                .unwrap_or(self.window_frames),
            VideoWindowFamily::Ltx23 => ltx_padded_frames(logical),
        }
    }

    pub fn window_duration(&self) -> f32 {
        self.largest_window_frames() as f32 / self.fps as f32
    }

    pub fn output_audio_sample_frames(&self) -> u64 {
        if !self.audio_enabled {
            return 0;
        }
        let rate = match self.family {
            VideoWindowFamily::H3 => H3_SAMPLE_RATE,
            VideoWindowFamily::Ltx23 => u64::from(LTX23_AUDIO_RATE),
        };
        let fps = u64::from(self.fps);
        (u64::from(self.total_frames) * rate + fps / 2) / fps
    }
}

fn window_count(total: u32, window: u32, overlap: u32) -> u32 {
    1 + total.saturating_sub(window).div_ceil(window - overlap)
}

fn ltx_padded_frames(logical: u32) -> u32 {
    1 + (logical - 1).div_ceil(LTX23_TEMPORAL_STRIDE) * LTX23_TEMPORAL_STRIDE
}

fn ltx_audio_lattice_boundary(frame: u32, fps: u32) -> u64 {
    let numerator = u64::from(frame) * 25;
    let denominator = u64::from(fps);
    let whole = numerator / denominator;
    let half_steps = 2 * (numerator % denominator);
    whole + u64::from(half_steps > denominator || half_steps == denominator && whole % 2 == 1)
}

fn ltx_audio_windows_fit(total: u32, window: u32, overlap: u32, fps: u32) -> bool {
    let stride = window - overlap;
    let last = window_count(total, window, overlap) - 1;
    // Every earlier physical window is full. Checking two clock periods covers the
    // varying phase and round-to-even parity without a walk of the logical timeline.
    let boundary = |frame| ltx_audio_lattice_boundary(frame, fps);
    for index in 0..last.min(2 * fps) {
        let start = index * stride;
        if boundary(start + window) <= boundary(start + stride) {
            return false;
        }
    }
    let final_start = last * stride;
    boundary(final_start + ltx_padded_frames(total - final_start)) > boundary(final_start)
}

#[derive(Deserialize)]
#[serde(untagged)]
enum SeedWire {
    Integer(u64),
    Decimal(String),
}

impl SeedWire {
    fn parse(self) -> Result<u64, String> {
        match self {
            Self::Integer(seed) if seed <= MAX_SAFE_JS_INTEGER => return Ok(seed),
            Self::Decimal(seed) if !seed.is_empty() && seed.bytes().all(|b| b.is_ascii_digit()) => {
                if let Ok(seed) = seed.parse() {
                    return Ok(seed);
                }
            }
            _ => {}
        }
        Err("A continuous video seed must be an unsigned 64-bit decimal string or a nonnegative safe integer.".to_owned())
    }
}

fn serialize_seed<S: Serializer>(seed: &u64, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_str(seed)
}

fn serialize_optional_seed<S: Serializer>(
    seed: &Option<u64>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match seed {
        Some(seed) => serialize_seed(seed, serializer),
        None => serializer.serialize_none(),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct WindowOverrideWire {
    window: u32,
    prompt: Option<String>,
    seed: Option<SeedWire>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct WindowWire {
    total_frames: u32,
    window_frames: Option<u32>,
    overlap_frames: Option<u32>,
    handoff_step: Option<u32>,
    #[serde(default)]
    blend: VideoWindowBlend,
    blend_strength: Option<f32>,
    seed: Option<SeedWire>,
    #[serde(default)]
    windows: Vec<WindowOverrideWire>,
    pause_after_window: Option<u32>,
    pause_after_blend_step: Option<u32>,
    #[serde(default)]
    preview_on_pause: bool,
    preserve_scene: Option<bool>,
}

pub fn video_windows_authored(payload: &JsonObject) -> bool {
    payload
        .get("advanced")
        .and_then(|advanced| advanced.get(VIDEO_WINDOWS_KEY))
        .is_some()
}

/// CUDA's continuous path uses exact dense attention. The MLX path supports Veda.
pub fn candle_supports_video_windows_options(payload: &JsonObject) -> bool {
    !video_windows_authored(payload)
        || payload
            .get("advanced")
            .and_then(|advanced| advanced.get("veda"))
            .and_then(|veda| veda.get("enabled"))
            .and_then(Value::as_bool)
            != Some(true)
}

pub fn model_supports_video_windows(model: &str, entry: &JsonObject) -> bool {
    is_catalog_ltx23(model, entry)
        || is_minimax_h3_catalog_model(model)
            && entry
                .get("importPlan")
                .and_then(|plan| plan.get("checkpointId"))
                .and_then(Value::as_str)
                .is_none_or(|value| value.trim().is_empty())
}

pub fn effective_h3_window_steps(
    model: &str,
    loras: &[Value],
    authored_steps: Option<u32>,
    catalog_steps: Option<u32>,
) -> Result<u32, String> {
    let turbo = crate::minimax_h3_turbo::resolve_turbo_recipe(model, loras)?;
    Ok(authored_steps
        .or_else(|| turbo.map(|recipe| recipe.steps))
        .or(catalog_steps)
        .unwrap_or(50))
}

pub fn requested_h3_window_steps(payload: &JsonObject, model: &str) -> Result<u32, String> {
    let loras = payload
        .get("loras")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let steps = crate::limits::requested_steps;
    effective_h3_window_steps(
        model,
        loras,
        payload
            .get("advanced")
            .and_then(Value::as_object)
            .and_then(steps),
        payload
            .get("modelManifestEntry")
            .and_then(|entry| entry.get("defaults"))
            .and_then(Value::as_object)
            .and_then(steps),
    )
}

pub fn video_windows_options(
    payload: &JsonObject,
    model: &str,
    mode: &str,
) -> Result<Option<VideoWindowOptions>, String> {
    let Some(advanced) = payload.get("advanced").and_then(Value::as_object) else {
        return Ok(None);
    };
    let Some(value) = advanced.get(VIDEO_WINDOWS_KEY) else {
        return Ok(None);
    };
    if crate::nag::authored_active_nag(advanced)
        .map_err(|error| error.detail)?
        .is_some()
    {
        return Err(VIDEO_WINDOWS_NAG_REFUSAL.to_owned());
    }
    let empty = JsonObject::new();
    let entry = payload
        .get("modelManifestEntry")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    if !model_supports_video_windows(model, entry) {
        return Err(
            "Continuous video requires catalog MiniMax-H3 or LTX-2.3 in Video Studio.".to_owned(),
        );
    }
    let family = if is_catalog_ltx23(model, entry) {
        if !matches!(
            mode,
            "text_to_video" | "image_to_video" | "first_last_frame"
        ) {
            return Err("Choose an LTX-2.3 generation mode for continuous video.".to_owned());
        }
        VideoWindowFamily::Ltx23
    } else {
        if mode == "extend_clip" || !minimax_h3_catalog_modes(model).contains(&mode) {
            return Err("Choose a MiniMax-H3 generation mode for continuous video.".to_owned());
        }
        VideoWindowFamily::H3
    };
    if advanced.contains_key(crate::h3_continuity::H3_CONTINUITY_KEY)
        || advanced.contains_key(crate::ltx_continuity::LTX_CONTINUITY_KEY)
    {
        return Err("Choose Continuous video or linked take capture for this render.".to_owned());
    }
    if advanced
        .get("timelineAction")
        .and_then(Value::as_str)
        .is_some_and(|action| !action.is_empty())
    {
        return Err(
            "Generate continuous video in Video Studio before adding it to a timeline.".to_owned(),
        );
    }
    let fps = match payload.get("fps").filter(|fps| !fps.is_null()) {
        Some(fps) => crate::video_request::resolve_fps(Some(fps), entry),
        None => crate::video_request::default_fps(entry).unwrap_or(match family {
            VideoWindowFamily::H3 => MINIMAX_H3_FPS,
            VideoWindowFamily::Ltx23 => 25,
        }),
    };
    let (steps, audio_enabled) = match family {
        VideoWindowFamily::H3 => (requested_h3_window_steps(payload, model)?, true),
        VideoWindowFamily::Ltx23 => {
            let flag = |value: Option<&Value>| value.and_then(Value::as_bool) == Some(true);
            if payload
                .get("negativePrompt")
                .and_then(Value::as_str)
                .is_some_and(|p| !p.trim().is_empty())
                || flag(advanced.get("enhancePrompt"))
                || flag(advanced.get("autoDuration"))
                || flag(advanced.get("useUncensoredEnhancer"))
                || advanced
                    .get("temporalUpsampleRounds")
                    .and_then(Value::as_u64)
                    .is_some_and(|value| value > 0)
                || advanced
                    .get("sampler")
                    .and_then(Value::as_str)
                    .is_some_and(|sampler| {
                        !matches!(sampler, "default" | "euler" | "rectified-flow")
                    })
                || crate::step_cache::requested_step_cache(model, advanced, entry)
                    .map_err(|error| error.detail)?
                    .is_some()
            {
                return Err("Continuous LTX-2.3 uses resolved prompts and the fixed Distilled Euler trajectory. Turn off incompatible sampling or enhancement controls.".to_owned());
            }
            (
                crate::limits::requested_steps(advanced).unwrap_or(LTX23_STAGE1_STEPS),
                !flag(advanced.get("noAudio")),
            )
        }
    };
    resolve_video_windows_for(
        value,
        steps,
        payload.get("seed").and_then(Value::as_u64),
        family,
        fps,
        audio_enabled,
    )
    .map(Some)
}

pub fn resolve_video_windows(
    value: &Value,
    steps: u32,
    fallback_seed: Option<u64>,
) -> Result<VideoWindowOptions, String> {
    resolve_video_windows_for(
        value,
        steps,
        fallback_seed,
        VideoWindowFamily::H3,
        MINIMAX_H3_FPS,
        true,
    )
}

pub fn resolve_video_windows_for(
    value: &Value,
    steps: u32,
    fallback_seed: Option<u64>,
    family: VideoWindowFamily,
    fps: u32,
    audio_enabled: bool,
) -> Result<VideoWindowOptions, String> {
    if !value.is_object() {
        return Err("advanced.videoWindows must be an object.".to_owned());
    }
    let wire: WindowWire = serde_path_to_error::deserialize(value.clone())
        .map_err(|error| format!("advanced.videoWindows: {error}"))?;
    if !(1..=MAX_H3_TIMELINE_FRAMES).contains(&wire.total_frames) {
        return Err(format!(
            "Continuous video totalFrames must be between one and {MAX_H3_TIMELINE_FRAMES}."
        ));
    }
    let (window, overlap, default_handoff) = match family {
        VideoWindowFamily::H3 => {
            if fps != MINIMAX_H3_FPS || !(2..=200).contains(&steps) {
                return Err("Continuous MiniMax-H3 video requires 24 fps and 2 through 200 denoising steps.".to_owned());
            }
            let window = wire.window_frames.unwrap_or(DEFAULT_WINDOW);
            let overlap = wire.overlap_frames.unwrap_or(DEFAULT_OVERLAP);
            if !MINIMAX_H3_LEGAL_FRAME_COUNTS.contains(&window)
                || overlap < 5
                || overlap >= window
                || !(overlap - 5).is_multiple_of(17)
            {
                return Err("The native window and overlap must use the H3 17n + 5 grid, with overlap smaller than the window.".to_owned());
            }
            (window, overlap, steps / 2)
        }
        VideoWindowFamily::Ltx23 => {
            if !matches!(fps, 24 | 25 | 30) || steps != LTX23_STAGE1_STEPS {
                return Err("Continuous LTX-2.3 requires 24, 25 or 30 fps and the fixed eight-step Distilled trajectory.".to_owned());
            }
            if wire.preserve_scene == Some(false) {
                return Err(
                    "Continuous LTX-2.3 uses its native fixed appearance reference.".to_owned(),
                );
            }
            let window = wire.window_frames.unwrap_or(361);
            let overlap = wire.overlap_frames.unwrap_or(25);
            if !ltx23_video_span(window) || !ltx23_video_span(overlap) || overlap >= window {
                return Err("The native window and overlap must use the LTX 8n + 1 grid, with overlap smaller than the window.".to_owned());
            }
            if !ltx_audio_windows_fit(wire.total_frames, window, overlap, fps) {
                return Err("LTX windows must overlap on the native audio clock. Increase the overlap or change frame rate.".to_owned());
            }
            (window, overlap, 2)
        }
    };
    let handoff = wire.handoff_step.unwrap_or(default_handoff);
    if handoff == 0 || handoff >= steps {
        return Err(
            "Handoff must leave at least one early and one blended denoising step.".to_owned(),
        );
    }
    let blend_strength = wire.blend_strength.unwrap_or(1.0);
    if !blend_strength.is_finite() || !(0.0..=1.0).contains(&blend_strength) {
        return Err("Blend strength must be between zero and one.".to_owned());
    }
    let count = window_count(wire.total_frames, window, overlap);
    let stage2_late = if family == VideoWindowFamily::Ltx23 {
        LTX23_STAGE2_STEPS - handoff.min(LTX23_STAGE2_STEPS - 1)
    } else {
        0
    };
    if wire
        .pause_after_window
        .is_some_and(|window| window >= count)
        || wire
            .pause_after_blend_step
            .is_some_and(|step| step == 0 || step > steps - handoff + stage2_late)
    {
        return Err(
            "The pause must be within the planned windows or blended denoising steps.".to_owned(),
        );
    }
    if wire.pause_after_window.is_some() && wire.pause_after_blend_step.is_some()
        || wire.preview_on_pause && wire.pause_after_window.is_none()
    {
        return Err("Choose one pause, and use an early window pause for a preview.".to_owned());
    }
    let mut indices = BTreeSet::new();
    let mut windows = Vec::with_capacity(wire.windows.len());
    for item in wire.windows {
        if item.window >= count || !indices.insert(item.window) {
            return Err("Window overrides need distinct indices within the timeline.".to_owned());
        }
        if item
            .prompt
            .as_ref()
            .is_some_and(|prompt| prompt.trim().is_empty() || prompt.chars().count() > 4000)
        {
            return Err("A window prompt must contain between 1 and 4000 characters.".to_owned());
        }
        if item.prompt.is_none() && item.seed.is_none() {
            return Err("A window override needs a prompt or a seed.".to_owned());
        }
        windows.push(VideoWindowOverrideOptions {
            window: item.window,
            prompt: item.prompt,
            seed: item.seed.map(SeedWire::parse).transpose()?,
        });
    }
    Ok(VideoWindowOptions {
        total_frames: wire.total_frames,
        window_frames: window,
        overlap_frames: overlap,
        handoff_step: handoff,
        blend: wire.blend,
        blend_strength,
        seed: wire
            .seed
            .map(SeedWire::parse)
            .transpose()?
            .or(fallback_seed)
            .unwrap_or(1),
        windows,
        pause_after_window: wire.pause_after_window,
        pause_after_blend_step: wire.pause_after_blend_step,
        preview_on_pause: wire.preview_on_pause,
        preserve_scene: wire.preserve_scene.unwrap_or(true),
        family,
        fps,
        audio_enabled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn video_windows_preserves_exact_timing_and_full_unsigned_seeds() {
        let options = resolve_video_windows(&json!({
            "totalFrames": 482,
            "seed": "18446744073709551615",
            "windows": [{"window": 1, "prompt": "A doorway at night", "seed": "9007199254740993"}],
            "pauseAfterWindow": 1,
            "previewOnPause": true,
        }), 4, None).unwrap();
        assert_eq!(options.handoff_step, 2);
        assert_eq!(options.window_count(), 3);
        assert_eq!(options.largest_window_frames(), 192);
        assert_eq!(options.output_audio_sample_frames(), 642_667);
        assert_eq!(options.seed, u64::MAX);
        let effective = serde_json::to_value(&options).unwrap();
        assert_eq!(effective["seed"], "18446744073709551615");
        assert_eq!(effective["windows"][0]["seed"], "9007199254740993");
        assert_eq!(resolve_video_windows(&effective, 4, None).unwrap(), options);

        let padded = resolve_video_windows(&json!({"totalFrames": 1}), 4, Some(73)).unwrap();
        assert_eq!(padded.window_count(), 1);
        assert_eq!(padded.largest_window_frames(), 124);
        assert_eq!(padded.output_audio_sample_frames(), 1_333);
        assert_eq!(padded.seed, 73);
    }

    #[test]
    fn video_windows_rejects_bad_timing_review_and_private_overrides() {
        for invalid in [
            json!({"totalFrames": MAX_H3_TIMELINE_FRAMES + 1}),
            json!({"totalFrames": 482, "windowFrames": 123}),
            json!({"totalFrames": 482, "overlapFrames": 192}),
            json!({"totalFrames": 482, "balance": 0.0}),
            json!({"totalFrames": 482, "handoffStep": 4}),
            json!({"totalFrames": 482, "pauseAfterWindow": 1, "pauseAfterBlendStep": 1}),
            json!({"totalFrames": 482, "pauseAfterWindow": 3}),
            json!({"totalFrames": 482, "pauseAfterBlendStep": 3}),
            json!({"totalFrames": 482, "previewOnPause": true}),
            json!({"totalFrames": 482, "windows": [{"window": 2, "seed": 3}, {"window": 2, "seed": 2}]}),
            json!({"totalFrames": 482, "windows": [{"window": 2, "prompt": " "}]}),
            json!({"totalFrames": 482, "seed": MAX_SAFE_JS_INTEGER + 1}),
            json!({"totalFrames": 482, "checkpointByteLimit": 4}),
            json!({"totalFrames": 482, "workspace": "private"}),
        ] {
            assert!(
                resolve_video_windows(&invalid, 4, None).is_err(),
                "{invalid}"
            );
        }
    }

    #[test]
    fn video_windows_keeps_native_catalog_and_turbo_rules() {
        let mut payload = json!({
            "loras": [{"id":"minimax_h3_turbo_4step_v01"}],
            "advanced": {"videoWindows": {"totalFrames": 482}}
        });
        let plan = |value: &Value, model, mode| {
            video_windows_options(value.as_object().unwrap(), model, mode)
        };
        assert_eq!(
            plan(&payload, "minimax_h3", "text_to_video")
                .unwrap()
                .unwrap()
                .handoff_step,
            2
        );
        assert!(plan(&payload, "ltx_2_5", "text_to_video").is_err());
        assert!(plan(&payload, "minimax_h3_ref", "reference_to_video").is_ok());
        assert!(plan(&payload, "minimax_h3", "extend_clip").is_err());
        payload["advanced"]["h3Continuity"] = json!({});
        assert!(plan(&payload, "minimax_h3", "text_to_video").is_err());
    }

    #[test]
    fn video_windows_refuses_active_nag_on_both_families() {
        let mut payload = json!({
            "fps": 24,
            "advanced": {"videoWindows": {"totalFrames": 1027}}
        });
        let plan = |value: &Value, model| {
            video_windows_options(value.as_object().unwrap(), model, "text_to_video")
        };
        for model in ["minimax_h3", "ltx_2_3"] {
            payload["advanced"]["nag"] = json!({"negativePrompt":"flicker","phi":3});
            assert_eq!(
                plan(&payload, model).unwrap_err(),
                VIDEO_WINDOWS_NAG_REFUSAL
            );
            payload["advanced"]["nag"] = json!({"phi":0});
            assert!(plan(&payload, model).unwrap().is_some());
        }
    }

    #[test]
    fn ltx_windows_preserve_the_two_stage_and_pcm_boundaries() {
        let mut payload = json!({
            "fps": 24,
            "advanced": {"videoWindows": {
                "totalFrames": 1027,
                "pauseAfterBlendStep": 7
            }}
        });
        let plan = |value: &Value| {
            video_windows_options(value.as_object().unwrap(), "ltx_2_3", "text_to_video")
        };
        let options = plan(&payload).unwrap().unwrap();
        assert_eq!(options.family, VideoWindowFamily::Ltx23);
        assert_eq!(options.window_count(), 3);
        assert_eq!(options.largest_window_frames(), 361);
        assert_eq!(options.overlap_frames, 25);
        assert_eq!(options.handoff_step, 2);
        assert_eq!(options.output_audio_sample_frames(), 2_054_000);
        payload["advanced"]["noAudio"] = true.into();
        assert_eq!(
            plan(&payload)
                .unwrap()
                .unwrap()
                .output_audio_sample_frames(),
            0
        );
        payload["advanced"]["videoWindows"]["pauseAfterBlendStep"] = 8.into();
        assert!(plan(&payload).is_err());
    }
}
