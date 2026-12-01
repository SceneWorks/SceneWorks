//! MiniMax-H3 request composition (SW-6060): which keyframes, continuation clip, native references
//! and RefMods one request may combine on each catalog entry, and the clip-continuation guide
//! arithmetic. ONE rule shared by the API's portable validator, the scheduler's claim predicates,
//! the MCP tool and the worker; the web mirrors it against the shared fixture table
//! (`tests/fixtures/h3_composition_cases.json`).
//!
//! # Checkpoints follow the catalog entry
//!
//! SceneWorks always states the engine checkpoint: `minimax_h3` loads the base `transformer/`
//! (`H3Checkpoint::Base`), `minimax_h3_ref` the reference `transformer_ref/`
//! (`H3Checkpoint::Reference`). A request never moves to the other checkpoint. The engine composes
//! keyframes, guide clips, native references and RefMods in one packed sequence (upstream
//! `PackedLayout`) on either checkpoint, and refuses exactly one thing: native image / video /
//! audio references on `Base`, whose `<Picture i>` presentation only the reference checkpoint is
//! trained on (`gen_core_h3::h3_task::resolve_task`). So:
//!
//! | entry | modes | keyframes | continuation clip | native refs | RefMods |
//! |---|---|---|---|---|---|
//! | `minimax_h3` | t2v, i2v, first/last, extend_clip | per mode (extend: last only) | extend_clip | refused | yes |
//! | `minimax_h3_ref` | reference_to_video, extend_clip | optional first/last (extend: last only) | extend_clip | yes | yes |
//!
//! A text-only (or zero-strength-RefMod-only) `reference_to_video` on `minimax_h3_ref` is a plain
//! text render on the reference checkpoint — what a zero-strength comparison needs.
//!
//! A native reference set must still carry an image or a video clip: an audio reference never
//! reaches the conditioner, and a RefMod does not stand in for one (the engine's
//! `Ref2VaReferences::validate_borrowed_with_refmods`).
//!
//! # Clip continuation
//!
//! `extend_clip` turns the source clip's last `motionAnchorFrames` frames and their soundtrack into
//! one `Conditioning::GuideClip` anchored at frame 0 (upstream `MiniMaxH3AddGuide`). The engine
//! keeps a `17k + 5` prefix of a guide (or its first frame below five), so only those counts are
//! accepted — anything else would be cropped silently. With `trimOverlap` (default on) the engine
//! drops the guided head from the output, video and audio together, so the asset is the
//! continuation alone.

use crate::contracts::JsonObject;
use crate::ref_mods::{contributing_ref_mod_count, RefModSelection};
use serde_json::Value;

/// The catalog id of the base (`transformer/`) entry.
pub const MINIMAX_H3_BASE_MODEL: &str = "minimax_h3";
/// The catalog id of the reference (`transformer_ref/`) entry.
pub const MINIMAX_H3_REFERENCE_MODEL: &str = "minimax_h3_ref";

/// The guide frames a continuation keeps when the request names none: one `17k + 5` clip of 22
/// frames (≈0.92 s at 24 fps), enough motion for the model to carry velocity across the seam.
pub const MINIMAX_H3_CONTINUATION_DEFAULT_ANCHOR_FRAMES: u32 = 22;

/// The fewest frames the engine keeps as a guide CLIP; fewer anchor the first frame alone.
pub const MINIMAX_H3_GUIDE_MIN_CLIP_FRAMES: u32 = 5;

/// The checkpoint name SceneWorks records for a catalog entry (`None` for any other id).
pub fn minimax_h3_catalog_checkpoint_name(model: &str) -> Option<&'static str> {
    match model {
        MINIMAX_H3_BASE_MODEL => Some("base"),
        MINIMAX_H3_REFERENCE_MODEL => Some("reference"),
        _ => None,
    }
}

/// Whether `model` is one of the two catalog H3 entries this module governs. Imported H3
/// checkpoints keep their own declared-partition rules (`h3_import_facts`).
pub fn is_minimax_h3_catalog_model(model: &str) -> bool {
    minimax_h3_catalog_checkpoint_name(model).is_some()
}

/// The modes each catalog entry serves.
pub fn minimax_h3_catalog_modes(model: &str) -> &'static [&'static str] {
    match model {
        MINIMAX_H3_BASE_MODEL => &[
            "text_to_video",
            "image_to_video",
            "first_last_frame",
            "extend_clip",
        ],
        MINIMAX_H3_REFERENCE_MODEL => &["reference_to_video", "extend_clip"],
        _ => &[],
    }
}

/// The pixel frames the engine keeps of a `supplied`-frame guide — the mirror of
/// `gen_core_h3::h3_task::guide_kept_frames` (pinned equal by the worker's agreement test).
pub fn minimax_h3_guide_kept_frames(supplied: u32) -> u32 {
    match supplied {
        0 => 0,
        n if n < MINIMAX_H3_GUIDE_MIN_CLIP_FRAMES => 1,
        n => n - (n + 17 - 5) % 17,
    }
}

/// The H3 frame count a duration renders at (`round(duration · 24)` aligned up the lattice).
pub fn minimax_h3_frames_for_duration(duration: f32) -> u32 {
    let raw = ((duration * crate::video_request::MINIMAX_H3_FPS as f32).round() as i64).max(1);
    let legal = crate::video_request::MINIMAX_H3_LEGAL_FRAME_COUNTS;
    legal
        .iter()
        .copied()
        .find(|frames| i64::from(*frames) >= raw)
        .unwrap_or(legal[legal.len() - 1])
}

/// A resolved clip continuation: how many source frames guide the render and whether their overlap
/// is trimmed from the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MinimaxH3Continuation {
    pub anchor_frames: u32,
    pub trim_overlap: bool,
}

/// What one H3 request composes, counted the way the rule needs it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MinimaxH3Composition {
    pub model: String,
    pub mode: String,
    pub first_frame: bool,
    pub last_frame: bool,
    /// `sourceClipAssetId` — the clip a continuation continues.
    pub continuation_clip: bool,
    pub bridge_clip: bool,
    pub images: usize,
    pub clips: usize,
    pub audio: usize,
    /// RefMods that contribute (strength > 0); zero-strength selections inject nothing.
    pub ref_mods: usize,
    /// `advanced.motionAnchorFrames` as authored (`None` = default).
    pub anchor_frames: Option<Value>,
    /// `advanced.trimOverlap` as authored (`None` = default on).
    pub trim_overlap: Option<Value>,
    /// The rendered frame count when known (the API and worker know it; shape-only callers not).
    pub frames: Option<u32>,
}

fn nonempty(payload: &JsonObject, key: &str) -> bool {
    payload
        .get(key)
        .and_then(Value::as_str)
        .is_some_and(|value| !value.trim().is_empty())
}

fn list_len(payload: &JsonObject, key: &str) -> usize {
    payload
        .get(key)
        .and_then(Value::as_array)
        .map_or(0, Vec::len)
}

impl MinimaxH3Composition {
    /// Count a raw video payload. `frames` is the rendered count when the caller knows it.
    pub fn from_payload(payload: &JsonObject, frames: Option<u32>) -> Self {
        let ref_mods: Vec<RefModSelection> = payload
            .get("refModIds")
            .and_then(Value::as_array)
            .map(|entries| {
                entries
                    .iter()
                    .filter_map(|entry| serde_json::from_value(entry.clone()).ok())
                    .collect()
            })
            .unwrap_or_default();
        let advanced = payload.get("advanced").and_then(Value::as_object);
        Self {
            model: payload
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            mode: payload
                .get("mode")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            first_frame: nonempty(payload, "sourceAssetId"),
            last_frame: nonempty(payload, "lastFrameAssetId"),
            continuation_clip: nonempty(payload, "sourceClipAssetId"),
            bridge_clip: nonempty(payload, "bridgeRightClipAssetId"),
            images: list_len(payload, "referenceAssetIds"),
            clips: list_len(payload, "sourceClipAssetIds"),
            audio: list_len(payload, "referenceAudioAssetIds"),
            ref_mods: contributing_ref_mod_count(&ref_mods),
            anchor_frames: advanced.and_then(|a| a.get("motionAnchorFrames")).cloned(),
            trim_overlap: advanced.and_then(|a| a.get("trimOverlap")).cloned(),
            frames,
        }
    }

    fn native_references(&self) -> usize {
        self.images + self.clips + self.audio
    }
}

/// Resolve `advanced.motionAnchorFrames` / `advanced.trimOverlap` for a continuation, refusing a
/// count the engine would crop or a value that is not the declared type.
pub fn minimax_h3_continuation(
    anchor_frames: Option<&Value>,
    trim_overlap: Option<&Value>,
) -> Result<MinimaxH3Continuation, String> {
    let anchor_frames = match anchor_frames {
        None | Some(Value::Null) => MINIMAX_H3_CONTINUATION_DEFAULT_ANCHOR_FRAMES,
        Some(value) => value
            .as_u64()
            .or_else(|| {
                value
                    .as_f64()
                    .filter(|v| v.fract() == 0.0 && *v >= 0.0)
                    .map(|v| v as u64)
            })
            .and_then(|v| u32::try_from(v).ok())
            .filter(|v| *v >= 1)
            .ok_or_else(|| {
                format!(
                    "advanced.motionAnchorFrames must be a whole number of frames (1, or 5, 22, \
                     39, … on the 17k + 5 spacing), got {value}"
                )
            })?,
    };
    if minimax_h3_guide_kept_frames(anchor_frames) != anchor_frames {
        let kept = minimax_h3_guide_kept_frames(anchor_frames);
        return Err(format!(
            "advanced.motionAnchorFrames {anchor_frames} is not a MiniMax-H3 guide length — the \
             model keeps 1 frame or a 17k + 5 clip (5, 22, 39, 56, …), so it would silently use \
             only {kept}. Choose {kept} or {}.",
            kept + 17
        ));
    }
    let trim_overlap = match trim_overlap {
        None | Some(Value::Null) => true,
        Some(Value::Bool(value)) => *value,
        Some(other) => {
            return Err(format!(
                "advanced.trimOverlap must be true or false, got {other}"
            ))
        }
    };
    Ok(MinimaxH3Continuation {
        anchor_frames,
        trim_overlap,
    })
}

/// The actionable refusal for a catalog H3 request whose composition the engine cannot render on
/// that entry's checkpoint, or `None` to admit. Non-H3 models and imported checkpoints are never
/// judged here.
pub fn minimax_h3_composition_error(c: &MinimaxH3Composition) -> Option<String> {
    let model = c.model.as_str();
    if !is_minimax_h3_catalog_model(model) {
        return None;
    }
    let reference_entry = model == MINIMAX_H3_REFERENCE_MODEL;
    let modes = minimax_h3_catalog_modes(model);
    if !modes.contains(&c.mode.as_str()) {
        return Some(format!(
            "{model} does not serve the \"{}\" mode — it serves {}.{}",
            c.mode,
            modes.join(", "),
            if reference_entry {
                " On the reference checkpoint, text-only renders, keyframes, references and RefMods \
                 all use reference_to_video; renders on the base checkpoint use minimax_h3."
            } else {
                " Reference-to-video uses minimax_h3_ref, which loads the reference checkpoint."
            }
        ));
    }
    if c.bridge_clip {
        return Some(format!(
            "{model} has no bridge mode: bridgeRightClipAssetId is not a MiniMax-H3 input."
        ));
    }
    let native = c.native_references();
    if native > 0 && !reference_entry {
        return Some(format!(
            "{model} loads the base checkpoint, which cannot take native image, video or audio \
             references ({native} supplied) — their <Picture>/<Video>/<Audio> presentation is what \
             the reference checkpoint is trained on. Use minimax_h3_ref, or send the identity as a \
             RefMod, which works on either entry."
        ));
    }
    if native > 0 && c.images + c.clips == 0 {
        return Some(format!(
            "{model}: an audio reference must be paired with at least one image or video \
             reference — a waveform never reaches the conditioner, and a RefMod does not count \
             here because it is latent-only."
        ));
    }
    match c.mode.as_str() {
        "text_to_video" if c.first_frame || c.last_frame => {
            return Some(format!(
                "{model}: text_to_video takes no keyframes; use image_to_video or first_last_frame."
            ))
        }
        // One keyframe (first or last); a second one rides along as fl2va anchors, exactly as
        // first_last_frame would send it.
        "image_to_video" if !c.first_frame && !c.last_frame => {
            return Some(format!(
                "{model}: image_to_video needs a keyframe (sourceAssetId or lastFrameAssetId)."
            ))
        }
        "first_last_frame" if !(c.first_frame && c.last_frame) => {
            return Some(format!(
                "{model}: first_last_frame needs both sourceAssetId and lastFrameAssetId."
            ))
        }
        _ => {}
    }
    if c.mode != "extend_clip" {
        if c.continuation_clip {
            return Some(format!(
                "{model}: sourceClipAssetId continues a clip and needs the extend_clip mode; \
                 reference video clips go in sourceClipAssetIds."
            ));
        }
        return None;
    }
    // Continuation.
    if !c.continuation_clip {
        return Some(format!(
            "{model}: extend_clip needs sourceClipAssetId (the clip to continue)."
        ));
    }
    if c.first_frame {
        return Some(format!(
            "{model}: a continuation's opening frames come from the source clip, so it takes no \
             sourceAssetId (first frame). A lastFrameAssetId end frame is allowed."
        ));
    }
    let continuation =
        match minimax_h3_continuation(c.anchor_frames.as_ref(), c.trim_overlap.as_ref()) {
            Ok(continuation) => continuation,
            Err(error) => return Some(format!("{model}: {error}")),
        };
    if let Some(frames) = c.frames {
        let kept = continuation.anchor_frames;
        let reserved = u32::from(c.last_frame);
        if kept + reserved >= frames {
            return Some(format!(
                "{model}: the continuation guide keeps {kept} source frames, which leaves nothing \
                 to generate in a {frames}-frame clip{}. Lower advanced.motionAnchorFrames or \
                 choose a longer duration.",
                if reserved > 0 {
                    " with a pinned last frame"
                } else {
                    ""
                }
            ));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn composition(payload: Value, frames: Option<u32>) -> MinimaxH3Composition {
        MinimaxH3Composition::from_payload(payload.as_object().unwrap(), frames)
    }

    #[test]
    fn guide_kept_frames_mirror_add_guide() {
        assert_eq!(
            [0, 1, 4, 5, 6, 21, 22, 38, 39, 40].map(minimax_h3_guide_kept_frames),
            [0, 1, 1, 5, 5, 5, 22, 22, 39, 39]
        );
    }

    #[test]
    fn frames_for_duration_align_up_the_lattice() {
        assert_eq!(minimax_h3_frames_for_duration(5.1667), 124);
        assert_eq!(minimax_h3_frames_for_duration(5.5), 141);
        assert_eq!(minimax_h3_frames_for_duration(30.0), 481);
    }

    #[test]
    fn continuation_resolves_defaults_and_refuses_cropped_or_malformed_counts() {
        assert_eq!(
            minimax_h3_continuation(None, None),
            Ok(MinimaxH3Continuation {
                anchor_frames: 22,
                trim_overlap: true
            })
        );
        for ok in [1, 5, 22, 39, 56] {
            assert_eq!(
                minimax_h3_continuation(Some(&json!(ok)), Some(&json!(false)))
                    .unwrap()
                    .anchor_frames,
                ok
            );
        }
        for bad in [
            json!(0),
            json!(-5),
            json!(3),
            json!(23),
            json!(2.5),
            json!("x"),
        ] {
            assert!(minimax_h3_continuation(Some(&bad), None).is_err(), "{bad}");
        }
        assert!(minimax_h3_continuation(None, Some(&json!("yes"))).is_err());
    }

    #[test]
    fn non_catalog_models_are_not_judged() {
        assert_eq!(
            minimax_h3_composition_error(&composition(
                json!({"model":"ltx_2_5","mode":"extend_clip"}),
                None
            )),
            None
        );
    }
}
