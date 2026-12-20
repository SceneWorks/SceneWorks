//! Capacity estimate for LTX-2.3 carry above the ordinary single-clip plan.

use std::collections::BTreeMap;

use gen_core::ltx_continuity::{
    audio_rows, video_rows, LtxCarryGeometry, LtxCarryMetadata, LtxCarrySampling, LtxCarryStage,
    LTX_CARRY_STEPS, LTX_CARRY_TEMPORAL_SCALE,
};
use gen_core_ltx::ltx_continuity::LtxCarryMemory;
use sceneworks_options::ltx_continuity::{
    LtxContinuityOptions, LtxContinuitySource, LTX_CONTINUITY_END_KEY, LTX_CONTINUITY_SCENE_KEY,
    LTX_CONTINUITY_SOURCE_KEY,
};
use serde_json::Value;

use crate::contracts::JsonObject;

use super::ltx_guides::ltx_guide_host_bytes_from_payload;

/// Native two-stage attachment allowance at the requested absolute clock phase.
pub fn ltx_capture_state_bytes(
    geometry: LtxCarryGeometry,
    start_frame: u64,
    tail_frames: u32,
    head_frames: Option<u32>,
    audio_enabled: bool,
) -> gen_core::Result<u64> {
    LtxCarryMetadata {
        geometry,
        weights: [0; 32],
        start_frame,
        tail_frames: tail_frames as usize,
        head_frames: head_frames.map(|frames| frames as usize),
        audio_enabled,
        parent: None,
        end_anchor: None,
        scene_source: None,
        sampling: LtxCarrySampling {
            seed: 0,
            stage1_steps: LTX_CARRY_STEPS[0],
            stage2_steps: LTX_CARRY_STEPS[1],
            invocation: [0; 32],
            scene_strength: 0.0,
            solver: "euler".to_owned(),
            overlap: None,
            end: None,
            scene_anchor_row: None,
            scene_reset: false,
            scene_reference: None,
        },
    }
    .max_state_bytes()
}

pub(super) fn estimate_ltx_continuity(
    geometry: LtxCarryGeometry,
    options: &LtxContinuityOptions,
    payload: &JsonObject,
) -> Result<LtxCarryMemory, String> {
    geometry.validate().map_err(|error| error.to_string())?;
    let guide_bytes = ltx_guide_host_bytes_from_payload(
        geometry.width,
        geometry.height,
        geometry.frames as u32,
        payload,
    )?;
    let parent = options
        .overlap
        .and_then(|_| payload.get("sourceClipAssetId")?.as_str());
    let project = payload
        .get("projectId")
        .and_then(Value::as_str)
        .map(str::trim);
    let end_id = options
        .end_anchor
        .as_ref()
        .map(|anchor| anchor.asset_id.as_str());
    let mut start = None;
    let mut sources = BTreeMap::<&str, u64>::new();
    for (key, id) in [
        (LTX_CONTINUITY_SOURCE_KEY, parent),
        (LTX_CONTINUITY_SCENE_KEY, options.scene.asset_id.as_deref()),
        (LTX_CONTINUITY_END_KEY, end_id),
    ] {
        let Some(id) = id.map(str::trim) else {
            continue;
        };
        let source = payload
            .get(key)
            .filter(|value| !value.is_null())
            .map(|value| {
                serde_json::from_value::<LtxContinuitySource>(value.clone())
                    .map_err(|error| error.to_string())
            })
            .transpose()?;
        let bytes = if let Some(source) = source {
            if project != Some(source.project_id.as_str())
                || id != source.asset_id
                || (geometry.width, geometry.height, geometry.fps)
                    != (source.width, source.height, source.fps)
            {
                return Err(
                    "LTX continuity state does not match the project, canvas or frame rate."
                        .to_owned(),
                );
            }
            if let (LTX_CONTINUITY_SOURCE_KEY, Some(overlap)) = (key, options.overlap) {
                overlap.validate_source(
                    source.tail_frames,
                    source.window_frames,
                    source.has_audio,
                )?;
                start = Some(
                    source
                        .start_frame
                        .checked_add(u64::from(source.window_frames - overlap.overlap_frames))
                        .ok_or_else(|| "LTX continuation exceeds the timeline clock.".to_owned())?,
                );
            }
            if let (LTX_CONTINUITY_END_KEY, Some(end)) = (key, options.end_anchor.as_ref()) {
                end.validate_source(source.head_frames, source.has_audio)?;
            }
            source.state_bytes
        } else {
            // Before project binding, reserve the maximum accepted native FP32 capture
            // (128 Mi values) and header. The authorized byte count replaces this estimate.
            512 * 1024 * 1024 + 64 * 1024
        };
        sources
            .entry(id)
            .and_modify(|old| *old = (*old).max(bytes))
            .or_insert(bytes);
    }
    let (first_start, phase_count) = match start {
        Some(start) => (start, 1),
        None if options.overlap.is_none() => (0, 1),
        // Children advance in whole video latent intervals. After 2 * fps such intervals
        // the audio clock advances by an even integer, preserving ties-to-even parity.
        None => (0, 2 * u64::from(geometry.fps)),
    };
    let mut capture_storage_bytes = 0;
    let mut audio_lattice_rows = 0;
    for phase in 0..phase_count {
        let start = first_start + phase * LTX_CARRY_TEMPORAL_SCALE as u64;
        capture_storage_bytes = capture_storage_bytes.max(
            ltx_capture_state_bytes(
                geometry,
                start,
                options.capture_tail_frames,
                options.capture_head_frames,
                options.audio_enabled,
            )
            .map_err(|error| error.to_string())?,
        );
        let range =
            audio_rows(start, geometry.frames, geometry.fps).map_err(|error| error.to_string())?;
        audio_lattice_rows = audio_lattice_rows.max(range.end - range.start);
    }
    let mut device_bytes = capture_storage_bytes;
    if parent.is_some() || end_id.is_some() || options.scene.strength > 0.0 {
        let plane = geometry
            .video_plane_values(LtxCarryStage::Stage2)
            .map_err(|error| error.to_string())? as u64;
        let video = plane * video_rows(geometry.frames).map_err(|error| error.to_string())? as u64;
        let audio = audio_lattice_rows * LtxCarryGeometry::AUDIO_ROW_VALUES as u64;
        // Native plan charges current and clean rows, masks, assembly and transfer buffers
        // at the larger second stage. Muted output cannot remove joint denoising storage.
        device_bytes = device_bytes.saturating_add((video + audio) * 5 * 4);
    }
    let overflow = || "The linked LTX-2.3 job exceeds the supported host memory size.".to_owned();
    let host_bytes = sources
        .into_values()
        .try_fold(capture_storage_bytes, u64::checked_add)
        .and_then(|carry| carry.checked_add(guide_bytes))
        .ok_or_else(overflow)?;
    Ok(LtxCarryMemory {
        host_bytes,
        device_bytes,
        capture_storage_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sceneworks_options::ltx_continuity::ltx_continuity_options;
    use serde_json::json;

    fn geometry(fps: u32) -> LtxCarryGeometry {
        LtxCarryGeometry {
            width: 384,
            height: 256,
            frames: 65,
            fps,
        }
    }

    #[test]
    fn ltx_admission_prices_default_root_at_frame_zero() {
        let payload = json!({"fps":24, "advanced":{"ltxContinuity":{}}});
        let payload = payload.as_object().unwrap();
        let options = ltx_continuity_options(payload, "ltx_2_3", "text_to_video", Some(65))
            .unwrap()
            .unwrap();
        let estimate = estimate_ltx_continuity(geometry(24), &options, payload).unwrap();
        let expected = ltx_capture_state_bytes(geometry(24), 0, 49, None, true).unwrap();
        assert_eq!(estimate.capture_storage_bytes, expected);
        assert_eq!(estimate.host_bytes, expected);
        assert_eq!(estimate.device_bytes, expected);
    }

    #[test]
    fn ltx_admission_prices_unresolved_child_across_reachable_audio_phases() {
        let payload = json!({
            "fps":30, "sourceClipAssetId":"parent",
            "advanced":{"ltxContinuity":{"captureHeadFrames":65}}
        });
        let payload = payload.as_object().unwrap();
        let options = ltx_continuity_options(payload, "ltx_2_3", "extend_clip", Some(65))
            .unwrap()
            .unwrap();
        let estimate = estimate_ltx_continuity(geometry(30), &options, payload).unwrap();
        let expected = (0..480)
            .step_by(8)
            .map(|start| ltx_capture_state_bytes(geometry(30), start, 49, Some(65), true).unwrap())
            .max()
            .unwrap();
        assert_eq!(estimate.capture_storage_bytes, expected);
        assert!(estimate.host_bytes > expected);
    }

    #[test]
    fn ltx_admission_uses_off_zero_parent_clock_without_repricing_other_phases() {
        let parent_bytes = ltx_capture_state_bytes(geometry(24), 24, 49, Some(65), true).unwrap();
        let payload = json!({
            "projectId":"project", "fps":24, "sourceClipAssetId":"parent",
            "advanced":{"ltxContinuity":{"captureHeadFrames":65}},
            "ltxContinuitySource":{
                "projectId":"project", "assetId":"parent", "digest":"ab".repeat(32),
                "width":384, "height":256, "fps":24, "startFrame":24, "tailFrames":49,
                "windowFrames":65, "hasAudio":true, "stateBytes":parent_bytes, "headFrames":65
            }
        });
        let payload = payload.as_object().unwrap();
        let options = ltx_continuity_options(payload, "ltx_2_3", "extend_clip", Some(65))
            .unwrap()
            .unwrap();
        let estimate = estimate_ltx_continuity(geometry(24), &options, payload).unwrap();
        let expected = ltx_capture_state_bytes(geometry(24), 64, 49, Some(65), true).unwrap();
        assert_ne!(
            expected,
            ltx_capture_state_bytes(geometry(24), 0, 49, Some(65), true).unwrap()
        );
        assert_eq!(estimate.capture_storage_bytes, expected);
        assert_eq!(estimate.host_bytes, expected + parent_bytes);
    }

    #[test]
    fn ltx_guide_admission_prices_linked_guides_separately_from_native_parent() {
        let mut payload = json!({
            "fps": 24,
            "sourceClipAssetId": "parent",
            "advanced": { "ltxContinuity": {} }
        })
        .as_object()
        .unwrap()
        .clone();
        let options = ltx_continuity_options(&payload, "ltx_2_3", "extend_clip", Some(65))
            .unwrap()
            .unwrap();
        let baseline = estimate_ltx_continuity(geometry(24), &options, &payload).unwrap();
        payload.insert("sourceClipAssetIds".to_owned(), json!(["guide"]));
        payload.insert("ltxGuideFrameCounts".to_owned(), json!([57]));
        let with_guide = estimate_ltx_continuity(geometry(24), &options, &payload).unwrap();
        assert_eq!(
            with_guide.host_bytes - baseline.host_bytes,
            384 * 256 * 6 * 58
        );
        assert_eq!(with_guide.device_bytes, baseline.device_bytes);
        assert_eq!(
            with_guide.capture_storage_bytes,
            baseline.capture_storage_bytes
        );
    }
}
