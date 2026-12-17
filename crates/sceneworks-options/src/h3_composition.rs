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
//! An audio reference needs a visual partner: an image, a video clip or a CONTRIBUTING RefMod
//! (a stored visual latent; SW-6062, the engine's `Ref2VaReferences::validate_borrowed_with_refmods`
//! from inference 971ba904f). Native audio alone — or beside only zero-strength RefMods — is still
//! refused, and on `Base` every native reference (audio included) is refused anyway.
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
    /// A linked take uses native saved latents instead of the decoded guide.
    pub linked_take: bool,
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
            ref_mods: contributing_ref_mod_count(
                &ref_mods,
                payload.get(crate::ref_mods::REF_MOD_COMPOSITION_FIELD),
            ),
            anchor_frames: advanced.and_then(|a| a.get("motionAnchorFrames")).cloned(),
            trim_overlap: advanced.and_then(|a| a.get("trimOverlap")).cloned(),
            linked_take: crate::h3_continuity::h3_continuity_authored(payload),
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
    if native > 0 && c.images + c.clips + c.ref_mods == 0 {
        return Some(format!(
            "{model}: an audio reference must be paired with at least one image or video \
             reference or a contributing RefMod — a waveform never reaches the visual \
             conditioner on its own."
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
    if c.linked_take {
        return None;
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

/// How far a continuation's source aspect ratio may differ from the render canvas, relatively,
/// before the engine's cover-crop of the guide would visibly reframe the seam. Wide enough for a
/// 16:9 source on the 1344x768 (1.75:1) bucket (1.6%), tight enough to refuse a portrait clip on a
/// landscape canvas.
pub const MINIMAX_H3_GUIDE_ASPECT_TOLERANCE: f64 = 0.03;

/// The refusal for a continuation whose source clip (`source_width` x `source_height`) does not
/// match the render canvas's aspect ratio within [`MINIMAX_H3_GUIDE_ASPECT_TOLERANCE`], or `None`.
/// The engine cover-crops a guide onto the canvas, so a mismatch would silently crop the source
/// frames and reframe the shot at the seam. Shared by the API (from the asset's recorded size) and
/// the worker (from the decoded guide frames).
pub fn minimax_h3_guide_aspect_error(
    model: &str,
    source_width: u32,
    source_height: u32,
    canvas_width: u32,
    canvas_height: u32,
) -> Option<String> {
    if source_width == 0 || source_height == 0 || canvas_width == 0 || canvas_height == 0 {
        return None;
    }
    let source = f64::from(source_width) / f64::from(source_height);
    let canvas = f64::from(canvas_width) / f64::from(canvas_height);
    ((source / canvas - 1.0).abs() > MINIMAX_H3_GUIDE_ASPECT_TOLERANCE).then(|| {
        format!(
            "{model}: the clip being continued is {source_width}x{source_height} ({source:.3}:1) \
             but the render is {canvas_width}x{canvas_height} ({canvas:.3}:1); its frames would \
             be cropped and the shot would reframe at the seam. Render at the resolution closest \
             to the clip's aspect ratio."
        )
    })
}

/// The refusal for an IMPORTED H3 checkpoint bound to `c.model`'s partition (SW-6060 review), or
/// `None`. Apply the catalog conditioning rule and then the imported partition's task limits:
///
/// * the reference partition: `reference_to_video` with at least one CONTRIBUTING reference — a
///   native one or a RefMod with strength > 0 — and no keyframe or continuation, because a
///   text-only or zero-strength-only request is not part of its declared task;
/// * the base partition: text or keyframe generation with optional RefMods.
pub fn minimax_h3_imported_composition_error(c: &MinimaxH3Composition) -> Option<String> {
    if let Some(error) = minimax_h3_composition_error(c) {
        return Some(error);
    }
    if c.model == MINIMAX_H3_REFERENCE_MODEL {
        if c.mode != "reference_to_video" || c.first_frame || c.last_frame || c.continuation_clip {
            return Some(
                "an imported Ref2VA checkpoint serves reference_to_video with references only — \
                 no keyframes and no clip continuation."
                    .to_owned(),
            );
        }
        if c.native_references() + c.ref_mods == 0 {
            return Some(
                "an imported Ref2VA checkpoint needs at least one reference: an image, a video \
                 clip, or a RefMod with strength above 0. A text-only or zero-strength-only \
                 request is not part of its declared task."
                    .to_owned(),
            );
        }
    } else if c.mode == "extend_clip" {
        return Some(
            "an imported base-partition checkpoint serves text, image and first/last-frame \
             renders, with optional RefMods."
                .to_owned(),
        );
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
    fn guide_aspect_tolerates_a_bucket_and_refuses_a_reframe() {
        assert_eq!(
            minimax_h3_guide_aspect_error("minimax_h3", 1920, 1080, 1344, 768),
            None
        );
        assert_eq!(
            minimax_h3_guide_aspect_error("minimax_h3", 1344, 768, 1344, 768),
            None
        );
        let message = minimax_h3_guide_aspect_error("minimax_h3", 768, 1344, 1344, 768).unwrap();
        assert!(message.contains("reframe"), "{message}");
        assert!(minimax_h3_guide_aspect_error("minimax_h3", 1024, 768, 1344, 768).is_some());
        assert_eq!(
            minimax_h3_guide_aspect_error("minimax_h3", 0, 0, 1344, 768),
            None
        );
    }

    #[test]
    fn imported_partitions_keep_their_audited_shapes() {
        let imported = |payload: Value| {
            minimax_h3_imported_composition_error(&composition(payload, Some(124)))
        };
        assert!(imported(
            json!({"model":"minimax_h3_ref","mode":"reference_to_video","referenceAssetIds":["i"]})
        )
        .is_none());
        assert!(imported(json!({"model":"minimax_h3_ref","mode":"reference_to_video","refModIds":[{"id":"a","strength":0.5}]})).is_none());
        for refused in [
            json!({"model":"minimax_h3_ref","mode":"reference_to_video"}),
            json!({"model":"minimax_h3_ref","mode":"reference_to_video","refModIds":[{"id":"a","strength":0}]}),
            json!({"model":"minimax_h3_ref","mode":"reference_to_video","referenceAssetIds":["i"],"sourceAssetId":"k"}),
            json!({"model":"minimax_h3_ref","mode":"extend_clip","sourceClipAssetId":"c","referenceAssetIds":["i"]}),
            json!({"model":"minimax_h3","mode":"extend_clip","sourceClipAssetId":"c"}),
        ] {
            assert!(imported(refused.clone()).is_some(), "{refused}");
        }
        assert!(imported(json!({"model":"minimax_h3","mode":"first_last_frame","sourceAssetId":"a","lastFrameAssetId":"b","refModIds":[{"id":"a"}]})).is_none());
        assert!(imported(json!({"model":"minimax_h3","mode":"text_to_video","refModIds":[{"id":"a","strength":0}]})).is_none());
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
