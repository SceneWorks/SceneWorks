//! Capacity estimate for LTX-2.3 carry above the ordinary single-clip plan.

use std::collections::BTreeMap;

use gen_core::ltx_continuity::{
    audio_rows, video_rows, LtxCarryGeometry, LtxCarryMetadata, LtxCarrySampling, LtxCarryStage,
    LTX_CARRY_STEPS,
};
use gen_core_ltx::ltx_continuity::LtxCarryMemory;
use sceneworks_options::ltx_continuity::{
    LtxContinuityOptions, LtxContinuitySource, LTX_CONTINUITY_END_KEY, LTX_CONTINUITY_SCENE_KEY,
    LTX_CONTINUITY_SOURCE_KEY,
};
use serde_json::Value;

use crate::contracts::JsonObject;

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
    let phases = start.map_or(0..2 * u64::from(geometry.fps), |start| {
        start..start.saturating_add(1)
    });
    let mut capture_storage_bytes = 0;
    let mut audio_lattice_rows = 0;
    for start in phases {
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
    Ok(LtxCarryMemory {
        host_bytes: sources
            .into_values()
            .fold(capture_storage_bytes, u64::saturating_add),
        device_bytes,
        capture_storage_bytes,
    })
}
