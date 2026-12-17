//! Portable options for capturing an H3 take and continuing it from an authorized project asset.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::contracts::JsonObject;
use crate::h3_composition::{is_minimax_h3_catalog_model, minimax_h3_catalog_modes};
use crate::video_request::{MINIMAX_H3_FPS, MINIMAX_H3_LEGAL_FRAME_COUNTS};

pub const H3_CONTINUITY_KEY: &str = "h3Continuity";
/// Internal job payload field. The API replaces it with facts from the authorized attachment.
pub const H3_CONTINUITY_SOURCE_KEY: &str = "h3ContinuitySource";

const DEFAULT_TAIL_FRAMES: u32 = 56;
const DEFAULT_OVERLAP_FRAMES: u32 = 22;
const FRAME_STRIDE: u32 = 17;
const MIN_OVERLAP_FRAMES: u32 = 5;
const MAX_WINDOW_FRAMES: u32 =
    MINIMAX_H3_LEGAL_FRAME_COUNTS[MINIMAX_H3_LEGAL_FRAME_COUNTS.len() - 1];

/// Internal job binding. Authoring and portable recipes use the public source clip asset ID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct H3ContinuitySource {
    pub project_id: String,
    pub asset_id: String,
    pub digest: String,
    pub tail_frames: u32,
    pub window_frames: u32,
    pub has_audio: bool,
    pub state_bytes: u64,
}

impl H3ContinuitySource {
    pub fn matches_asset(&self, project_id: &str, asset_id: &str) -> bool {
        self.project_id == project_id && self.asset_id == asset_id
    }

    pub fn matches_parent(&self, project_id: &str, asset_id: &str, digest: &str) -> bool {
        self.matches_asset(project_id, asset_id) && self.digest == digest
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct H3ContinuityOptions {
    pub capture_tail_frames: u32,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub overlap: Option<H3ContinuityOverlap>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct H3ContinuityOverlap {
    pub overlap_frames: u32,
    pub regenerate_frames: u32,
    pub audio_hold_frames: u32,
}

impl H3ContinuityOverlap {
    pub fn retained_frames(self) -> u32 {
        self.overlap_frames - self.regenerate_frames
    }

    pub fn validate_source(
        self,
        tail_frames: u32,
        window_frames: u32,
        has_audio: bool,
    ) -> Result<(), String> {
        if self.overlap_frames > tail_frames || self.overlap_frames >= window_frames {
            return Err(format!(
                "The linked take does not have {} frames of saved context. Reduce the overlap or use ordinary Extend.",
                self.overlap_frames
            ));
        }
        if !has_audio {
            return Err(
                "The linked take has no saved audio latents. Choose a compatible linked take or use ordinary Extend."
                    .to_owned(),
            );
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct H3ContinuityWire {
    capture_tail_frames: Option<u32>,
    overlap_frames: Option<u32>,
    regenerate_frames: Option<u32>,
    audio_hold_frames: Option<u32>,
}

fn validate_span(key: &str, frames: u32, window: u32) -> Result<(), String> {
    if frames >= MIN_OVERLAP_FRAMES
        && frames < window
        && (frames - MIN_OVERLAP_FRAMES).is_multiple_of(FRAME_STRIDE)
    {
        return Ok(());
    }
    Err(format!(
        "advanced.h3Continuity.{key} must be 5, 22, 39, … (17n + 5) and smaller than the {window}-frame render."
    ))
}

pub fn h3_continuity_authored(payload: &JsonObject) -> bool {
    payload
        .get("advanced")
        .and_then(|advanced| advanced.get(H3_CONTINUITY_KEY))
        .is_some()
}

pub fn h3_continuity_options(
    payload: &JsonObject,
    model: &str,
    mode: &str,
    render_frames: Option<u32>,
) -> Result<Option<H3ContinuityOptions>, String> {
    let Some(advanced) = payload.get("advanced").and_then(Value::as_object) else {
        return Ok(None);
    };
    let Some(value) = advanced.get(H3_CONTINUITY_KEY) else {
        return Ok(None);
    };
    if mode == "extend_clip"
        && advanced.get("timelineAction").and_then(Value::as_str) == Some("extend")
    {
        return Err(
            "Generate the linked take in Video Studio or use ordinary Extend for automatic timeline placement."
                .to_owned(),
        );
    }
    let empty = JsonObject::new();
    let entry = payload
        .get("modelManifestEntry")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    let default_fps = Value::from(MINIMAX_H3_FPS);
    let fps = crate::video_request::resolve_fps(
        payload
            .get("fps")
            .or_else(|| entry.is_empty().then_some(&default_fps)),
        entry,
    );
    let imported = entry
        .get("importPlan")
        .and_then(|plan| plan.get("checkpointId"))
        .and_then(Value::as_str)
        .is_some_and(|id| !id.trim().is_empty());
    let has_source = payload
        .get("sourceClipAssetId")
        .and_then(Value::as_str)
        .is_some_and(|id| !id.trim().is_empty());
    resolve_h3_continuity(value, model, mode, fps, imported, has_source, render_frames).map(Some)
}

pub fn resolve_h3_continuity(
    value: &Value,
    model: &str,
    mode: &str,
    fps: u32,
    imported: bool,
    has_source: bool,
    render_frames: Option<u32>,
) -> Result<H3ContinuityOptions, String> {
    if imported || !is_minimax_h3_catalog_model(model) {
        return Err("advanced.h3Continuity requires a catalog MiniMax-H3 video model.".to_owned());
    }
    if !minimax_h3_catalog_modes(model).contains(&mode) {
        return Err(format!(
            "advanced.h3Continuity is unavailable in {mode} on {model}."
        ));
    }
    if fps != MINIMAX_H3_FPS {
        return Err(format!(
            "advanced.h3Continuity requires {MINIMAX_H3_FPS} fps."
        ));
    }
    if !value.is_object() {
        return Err("advanced.h3Continuity must be an object.".to_owned());
    }
    let wire: H3ContinuityWire = serde_path_to_error::deserialize(value.clone())
        .map_err(|error| format!("advanced.h3Continuity: {error}"))?;
    let window = render_frames.unwrap_or(MAX_WINDOW_FRAMES);
    let capture_tail_frames = wire.capture_tail_frames.unwrap_or_else(|| {
        crate::h3_composition::minimax_h3_guide_kept_frames(
            DEFAULT_TAIL_FRAMES.min(window.saturating_sub(1)),
        )
    });
    validate_span("captureTailFrames", capture_tail_frames, window)?;

    let overlap = if mode == "extend_clip" {
        if !has_source {
            return Err("Linked continuation requires sourceClipAssetId. Choose a take with saved context or use ordinary Extend.".to_owned());
        }
        let overlap_frames = wire.overlap_frames.unwrap_or(DEFAULT_OVERLAP_FRAMES);
        validate_span("overlapFrames", overlap_frames, window)?;
        let regenerate_frames = wire.regenerate_frames.unwrap_or(0);
        if !regenerate_frames.is_multiple_of(FRAME_STRIDE) || regenerate_frames >= overlap_frames {
            return Err(format!(
                "advanced.h3Continuity.regenerateFrames must be a multiple of {FRAME_STRIDE} smaller than overlapFrames."
            ));
        }
        let audio_hold_frames = wire
            .audio_hold_frames
            .unwrap_or(overlap_frames - regenerate_frames);
        if audio_hold_frames > overlap_frames {
            return Err(
                "advanced.h3Continuity.audioHoldFrames must be between zero and overlapFrames."
                    .to_owned(),
            );
        }
        Some(H3ContinuityOverlap {
            overlap_frames,
            regenerate_frames,
            audio_hold_frames,
        })
    } else {
        if wire.overlap_frames.is_some()
            || wire.regenerate_frames.is_some()
            || wire.audio_hold_frames.is_some()
        {
            return Err("advanced.h3Continuity overlap controls require extend_clip.".to_owned());
        }
        None
    };
    Ok(H3ContinuityOptions {
        capture_tail_frames,
        overlap,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_studio_options() {
        let cases: Vec<Value> = serde_json::from_str(include_str!(
            "../../../tests/fixtures/h3_continuity_cases.json"
        ))
        .unwrap();
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let payload = case["payload"].as_object().unwrap();
            let model = payload["model"].as_str().unwrap();
            let mode = payload["mode"].as_str().unwrap();
            let frames = case["renderFrames"].as_u64().unwrap() as u32;
            let result = h3_continuity_options(payload, model, mode, Some(frames));
            if let Some(expected) = case["errorContains"].as_str() {
                let error = result.expect_err(name);
                assert!(error.contains(expected), "{name}: {error}");
            } else {
                let actual = serde_json::to_value(result.expect(name)).unwrap();
                assert_eq!(actual, case["expected"], "{name}");
            }
        }
    }

    #[test]
    fn linked_overlap_requires_available_source_video_and_audio() {
        let overlap = H3ContinuityOverlap {
            overlap_frames: 39,
            regenerate_frames: 17,
            audio_hold_frames: 12,
        };
        assert_eq!(overlap.retained_frames(), 22);
        assert!(overlap.validate_source(39, 192, true).is_ok());
        assert!(overlap.validate_source(22, 192, true).is_err());
        assert!(overlap.validate_source(39, 39, true).is_err());
        assert!(overlap.validate_source(39, 192, false).is_err());
        let no_audio_hold = H3ContinuityOverlap {
            audio_hold_frames: 0,
            ..overlap
        };
        assert!(no_audio_hold.validate_source(39, 192, true).is_ok());
        assert!(no_audio_hold.validate_source(39, 192, false).is_err());
    }

    #[test]
    fn parent_binding_requires_project_asset_and_digest() {
        let wire = serde_json::json!({
            "projectId": "project",
            "assetId": "take",
            "digest": "12".repeat(32),
            "tailFrames": 56,
            "windowFrames": 192,
            "hasAudio": true,
            "stateBytes": 12345,
        });
        let source: H3ContinuitySource = serde_json::from_value(wire.clone()).unwrap();
        assert!(source.matches_parent("project", "take", &"12".repeat(32)));
        assert!(!source.matches_parent("project", "take", &"34".repeat(32)));
        assert!(!source.matches_parent("other-project", "take", &"12".repeat(32)));
        assert!(!source.matches_parent("project", "other-take", &"12".repeat(32)));
        for field in ["projectId", "assetId", "digest"] {
            let mut missing = wire.as_object().unwrap().clone();
            missing.remove(field);
            assert!(serde_json::from_value::<H3ContinuitySource>(Value::Object(missing)).is_err());
        }
    }
}
