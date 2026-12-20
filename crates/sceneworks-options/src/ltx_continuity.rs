//! Authoring and queue-carrier options for catalog LTX-2.3 Distilled linked takes.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::contracts::JsonObject;
use crate::h3_continuity::{valid_asset_id, VideoContinuityOverlap, VideoEndAnchorOptions};

pub const LTX_CONTINUITY_KEY: &str = "ltxContinuity";
pub const LTX_CONTINUITY_SOURCE_KEY: &str = "ltxContinuitySource";
pub const LTX_CONTINUITY_SCENE_KEY: &str = "ltxContinuityScene";
pub const LTX_CONTINUITY_END_KEY: &str = "ltxContinuityEnd";
pub const LTX23_CONTINUITY_MODEL: &str = "ltx_2_3";
pub const LTX23_TEMPORAL_STRIDE: u32 = 8;
pub const LTX23_MAX_NATIVE_FRAMES: u32 = 1025;
pub const LTX23_AUDIO_RATE: u32 = 48_000;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LtxContinuitySource {
    pub project_id: String,
    pub asset_id: String,
    pub digest: String,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub start_frame: u64,
    pub tail_frames: u32,
    pub window_frames: u32,
    pub has_audio: bool,
    pub state_bytes: u64,
    pub head_frames: Option<u32>,
    pub scene_origin_asset_id: Option<String>,
}

impl LtxContinuitySource {
    pub fn matches_parent(&self, project_id: &str, asset_id: &str, digest: &str) -> bool {
        self.project_id == project_id && self.asset_id == asset_id && self.digest == digest
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum LtxSceneSourceOptions {
    #[default]
    Inherit,
    Replace,
    Reset,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LtxSceneOptions {
    #[serde(default)]
    pub source: LtxSceneSourceOptions,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asset_id: Option<String>,
    #[serde(default)]
    pub strength: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LtxContinuityOptions {
    pub capture_tail_frames: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capture_head_frames: Option<u32>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub overlap: Option<VideoContinuityOverlap>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_anchor: Option<VideoEndAnchorOptions>,
    pub scene: LtxSceneOptions,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replaces_asset_id: Option<String>,
    #[serde(skip)]
    pub fps: u32,
    #[serde(skip)]
    pub audio_enabled: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Wire {
    capture_tail_frames: Option<u32>,
    capture_head_frames: Option<u32>,
    overlap_frames: Option<u32>,
    regenerate_frames: Option<u32>,
    audio_hold_frames: Option<u32>,
    end_anchor: Option<VideoEndAnchorOptions>,
    #[serde(default)]
    scene: LtxSceneOptions,
    replaces_asset_id: Option<String>,
}

pub fn ltx_continuity_authored(payload: &JsonObject) -> bool {
    payload
        .get("advanced")
        .and_then(|value| value.get(LTX_CONTINUITY_KEY))
        .is_some()
}

pub fn is_catalog_ltx23(model: &str, entry: &JsonObject) -> bool {
    model == LTX23_CONTINUITY_MODEL
        && entry
            .get("importPlan")
            .and_then(|plan| plan.get("checkpointId"))
            .and_then(Value::as_str)
            .is_none_or(|id| id.trim().is_empty())
}

pub fn ltx23_video_span(frames: u32) -> bool {
    frames % LTX23_TEMPORAL_STRIDE == 1 && frames <= LTX23_MAX_NATIVE_FRAMES
}

fn rows(frames: u32) -> u32 {
    frames / LTX23_TEMPORAL_STRIDE + 1
}

/// Linked Bridge uses its left and right source clips as the only decoded clips.
pub fn validate_ltx_continuity_guides(mode: &str, has_guides: bool) -> Result<(), String> {
    if mode == "video_bridge" && has_guides {
        return Err("Linked LTX Bridge uses the left and right clips. Remove the extra guides or choose a different generation mode.".to_owned());
    }
    Ok(())
}

pub fn ltx_continuity_options(
    payload: &JsonObject,
    model: &str,
    mode: &str,
    render_frames: Option<u32>,
) -> Result<Option<LtxContinuityOptions>, String> {
    let Some(advanced) = payload.get("advanced").and_then(Value::as_object) else {
        return Ok(None);
    };
    let Some(value) = advanced.get(LTX_CONTINUITY_KEY) else {
        return Ok(None);
    };
    let empty = JsonObject::new();
    let entry = payload
        .get("modelManifestEntry")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    if !is_catalog_ltx23(model, entry)
        || !matches!(
            mode,
            "text_to_video"
                | "image_to_video"
                | "first_last_frame"
                | "extend_clip"
                | "video_bridge"
        )
    {
        return Err(
            "Linked LTX takes require the catalog LTX-2.3 Distilled video model in Video Studio."
                .to_owned(),
        );
    }
    validate_ltx_continuity_guides(
        mode,
        payload
            .get("sourceClipAssetIds")
            .and_then(Value::as_array)
            .is_some_and(|ids| !ids.is_empty()),
    )?;
    if advanced.contains_key(crate::h3_continuity::H3_CONTINUITY_KEY)
        || advanced.contains_key(crate::video_windows::VIDEO_WINDOWS_KEY)
    {
        return Err("Choose one linked or continuous video workflow per render.".to_owned());
    }
    if advanced
        .get("timelineAction")
        .and_then(Value::as_str)
        .is_some_and(|action| !action.is_empty())
    {
        return Err(
            "Generate the linked take in Video Studio before adding it to a timeline.".to_owned(),
        );
    }
    let fps = crate::video_request::resolve_fps(payload.get("fps"), entry);
    let audio_enabled = advanced.get("noAudio").and_then(Value::as_bool) != Some(true);
    let window = render_frames.unwrap_or_else(|| {
        let duration = crate::video_request::resolve_duration(payload.get("duration"), entry);
        crate::video_request::ltx_frame_count((duration * fps as f32).round() as u32)
    });
    let linked = mode == "extend_clip";
    if linked
        && payload
            .get("sourceClipAssetId")
            .and_then(Value::as_str)
            .is_none_or(|id| id.trim().is_empty())
    {
        return Err("Choose a source take with saved native LTX context.".to_owned());
    }
    let result = resolve_ltx_continuity(value, linked, window, fps, audio_enabled)?;
    if (result.overlap.is_some() || result.end_anchor.is_some() || result.scene.strength > 0.0)
        && advanced
            .get("sampler")
            .and_then(Value::as_str)
            .is_some_and(|sampler| !matches!(sampler, "default" | "euler" | "rectified-flow"))
    {
        return Err("LTX-2.3 latent holds require the native Euler sampler.".to_owned());
    }
    Ok(Some(result))
}

pub fn resolve_ltx_continuity(
    value: &Value,
    linked: bool,
    window: u32,
    fps: u32,
    audio_enabled: bool,
) -> Result<LtxContinuityOptions, String> {
    if !value.is_object() {
        return Err("advanced.ltxContinuity must be an object.".to_owned());
    }
    let options: Wire = serde_path_to_error::deserialize(value.clone())
        .map_err(|error| format!("advanced.ltxContinuity: {error}"))?;
    let span = |frames: u32| ltx23_video_span(frames) && frames <= window;
    let capture_tail_frames = options.capture_tail_frames.unwrap_or(49.min(window));
    if !ltx23_video_span(window)
        || !span(capture_tail_frames)
        || options
            .capture_head_frames
            .is_some_and(|frames| !span(frames))
    {
        return Err("LTX capture spans must be 8n + 1 and fit inside the render.".to_owned());
    }
    let overlap = if linked {
        let overlap_frames = options.overlap_frames.unwrap_or(25);
        let regenerate_frames = options.regenerate_frames.unwrap_or(0);
        if !span(overlap_frames)
            || overlap_frames >= window
            || regenerate_frames >= overlap_frames
            || !regenerate_frames.is_multiple_of(LTX23_TEMPORAL_STRIDE)
        {
            return Err("LTX motion overlap must be 8n + 1 below the window, with redraw in groups of eight.".to_owned());
        }
        let audio_hold_frames = options.audio_hold_frames.unwrap_or(if audio_enabled {
            overlap_frames - regenerate_frames
        } else {
            0
        });
        if audio_hold_frames > overlap_frames || (!audio_enabled && audio_hold_frames > 0) {
            return Err(
                "LTX audio hold may cover the overlap only and must be zero for a muted render."
                    .to_owned(),
            );
        }
        Some(VideoContinuityOverlap {
            overlap_frames,
            regenerate_frames,
            audio_hold_frames,
        })
    } else {
        if options.overlap_frames.is_some()
            || options.audio_hold_frames.is_some()
            || options.regenerate_frames.is_some()
        {
            return Err("Motion overlap and redraw require linked Extend.".to_owned());
        }
        None
    };
    let scene = options.scene;
    if !scene.strength.is_finite() || !(0.0..=1.0).contains(&scene.strength) {
        return Err("LTX appearance strength must be in [0, 1].".to_owned());
    }
    match scene.source {
        LtxSceneSourceOptions::Replace => {
            if !scene.asset_id.as_deref().is_some_and(valid_asset_id) {
                return Err("Select a saved take for the replacement LTX scene.".to_owned());
            }
        }
        LtxSceneSourceOptions::Reset | LtxSceneSourceOptions::Inherit => {
            if scene.asset_id.is_some()
                || (scene.strength > 0.0
                    && (!linked || scene.source == LtxSceneSourceOptions::Reset))
            {
                return Err("Positive LTX appearance strength needs an inherited or selected scene. A reset uses zero.".to_owned());
            }
        }
    }
    if let Some(end) = &options.end_anchor {
        if !valid_asset_id(&end.asset_id) {
            return Err("Select a saved take for the LTX end hold.".to_owned());
        }
        if !span(end.frames)
            || end.frames >= window
            || end.audio_hold_frames > end.frames
            || (!audio_enabled && end.audio_hold_frames != 0)
        {
            return Err(
                "The LTX end hold must fit the window and use zero audio on a muted render."
                    .to_owned(),
            );
        }
        let end_start = window - end.frames;
        let first_end_row = end_start / LTX23_TEMPORAL_STRIDE;
        if first_end_row <= overlap.map_or(0, |o| rows(o.retained_frames()))
            || (scene.strength > 0.0
                && first_end_row <= overlap.map_or(0, |o| rows(o.overlap_frames)))
        {
            return Err(
                "LTX start, scene and end holds must leave an unheld video row.".to_owned(),
            );
        }
        if end.audio_hold_frames > 0 && overlap.is_some_and(|o| o.audio_hold_frames > end_start) {
            return Err("LTX start and end audio holds overlap.".to_owned());
        }
    }
    if options
        .replaces_asset_id
        .as_deref()
        .is_some_and(|id| !valid_asset_id(id))
    {
        return Err("Select the saved LTX take to replace.".to_owned());
    }
    Ok(LtxContinuityOptions {
        capture_tail_frames,
        capture_head_frames: options.capture_head_frames,
        overlap,
        end_anchor: options.end_anchor,
        scene,
        replaces_asset_id: options.replaces_asset_id,
        fps,
        audio_enabled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn ltx_link_uses_its_causal_grid_and_preserves_scene_choice() {
        let options = resolve_ltx_continuity(
            &json!({
                "captureHeadFrames": 65,
                "overlapFrames": 25,
                "regenerateFrames": 8,
                "audioHoldFrames": 12,
                "scene": {"source":"inherit","strength":0.25}
            }),
            true,
            65,
            24,
            true,
        )
        .unwrap();
        assert_eq!(options.overlap.unwrap().retained_frames(), 17);
        assert_eq!(options.capture_head_frames, Some(65));
        assert_eq!(options.scene.strength, 0.25);
        assert_eq!(
            serde_json::to_value(options).unwrap()["audioHoldFrames"],
            12
        );
    }

    #[test]
    fn ltx_link_refuses_h3_spans_and_invalid_audio_or_scene_rows() {
        for invalid in [
            json!({"overlapFrames":22}),
            json!({"overlapFrames":25,"regenerateFrames":17}),
            json!({"audioHoldFrames":1}),
            json!({"scene":{"source":"reset","strength":0.25}}),
            json!({"scene":{"source":"replace"}}),
            json!({"overlapFrames":25,"scene":{"strength":0.25},"endAnchor":{"assetId":"end","frames":33}}),
        ] {
            assert!(
                resolve_ltx_continuity(&invalid, true, 65, 24, false).is_err(),
                "{invalid}"
            );
        }
        let reset =
            resolve_ltx_continuity(&json!({"scene":{"source":"reset"}}), true, 65, 24, false)
                .unwrap();
        assert_eq!(reset.overlap.unwrap().audio_hold_frames, 0);
    }

    #[test]
    fn linked_ltx_bridge_refuses_additional_decoded_guides() {
        let mut payload = json!({
            "fps":24,
            "sourceClipAssetId":"left",
            "bridgeRightClipAssetId":"right",
            "sourceClipAssetIds":["extra"]
        });
        let resolve = |value: &Value, mode: &str| {
            ltx_continuity_options(value.as_object().unwrap(), "ltx_2_3", mode, Some(65))
        };
        assert!(resolve(&payload, "video_bridge").unwrap().is_none());
        payload["advanced"] = json!({"ltxContinuity":{}});
        assert!(resolve(&payload, "video_bridge")
            .unwrap_err()
            .contains("Remove the extra guides"));
        assert!(resolve(&payload, "extend_clip").unwrap().is_some());
        payload["sourceClipAssetIds"] = json!([]);
        assert!(resolve(&payload, "video_bridge").unwrap().is_some());
    }
}
