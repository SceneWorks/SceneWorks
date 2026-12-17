//! Weights-free carry pricing for the video pre-guard. Native planning prices the actual
//! conditioning rows and the verified attachment before execution.

use gen_core::h3_continuity::{audio_latents_for_frames, video_latents_for_span, H3CarryGeometry};
use gen_core_h3::h3_continuity::H3CarryMemoryAllowance;
use gen_core_h3::h3_memory::{AUDIO_OUTPUT_CHANNELS, MAX_FRAMES, SPATIAL_STRIDE};
use gen_core_h3::h3_plan::{H3_AUDIO_LATENT_CHANNELS, H3_PATCH_SIZE, H3_VIDEO_LATENT_CHANNELS};
use gen_core_h3::h3_protection::H3_PROTECTION_SCORE_ELEMENTS;
use sceneworks_options::h3_continuity::{
    H3ContinuityOptions, H3ContinuitySource, H3_CONTINUITY_END_KEY, H3_CONTINUITY_SCENE_KEY,
    H3_CONTINUITY_SOURCE_KEY,
};
use serde_json::Value;

use crate::contracts::JsonObject;

const F32_BYTES: u64 = size_of::<f32>() as u64;
pub(super) fn geometry(width: u32, height: u32, frames: u32) -> gen_core::Result<H3CarryGeometry> {
    gen_core_h3::h3_memory::validate_request_geometry(width, height, u64::from(frames), 1)?;
    Ok(H3CarryGeometry {
        width,
        height,
        frames: frames as usize,
        video_rows_per_latent: ((width / SPATIAL_STRIDE) * (height / SPATIAL_STRIDE)) as usize,
        video_features: (u32::from(H3_VIDEO_LATENT_CHANNELS)
            * H3_PATCH_SIZE.iter().product::<u32>()) as usize,
        audio_channels: usize::from(AUDIO_OUTPUT_CHANNELS),
        audio_features: usize::from(H3_AUDIO_LATENT_CHANNELS),
    })
}

/// An upper bound on one serialized carry attachment for the requested H3 canvas and tail.
pub fn h3_capture_state_bytes(
    width: u32,
    height: u32,
    frames: u32,
    tail_frames: u32,
) -> gen_core::Result<u64> {
    h3_capture_state_bytes_with_head(width, height, frames, tail_frames, None, false)
}

/// An upper bound including an optional captured head and separate v2 scene tail.
pub fn h3_capture_state_bytes_with_head(
    width: u32,
    height: u32,
    frames: u32,
    tail_frames: u32,
    head_frames: Option<u32>,
    store_scene_tail: bool,
) -> gen_core::Result<u64> {
    geometry(width, height, frames)?.max_capture_state_bytes(
        tail_frames as usize,
        head_frames.map(|frames| frames as usize),
        store_scene_tail,
    )
}

fn attachment_bytes(
    payload: &JsonObject,
    geometry: H3CarryGeometry,
    options: &H3ContinuityOptions,
) -> Result<u64, String> {
    let motion = options
        .overlap
        .and_then(|_| payload.get("sourceClipAssetId")?.as_str());
    let scene = options
        .protection
        .as_ref()
        .and_then(|p| p.scene_asset_id.as_deref());
    let end = options.end_anchor.as_ref().map(|end| end.asset_id.as_str());
    let project = payload
        .get("projectId")
        .and_then(Value::as_str)
        .map(str::trim);
    let needs_tail = options
        .protection
        .as_ref()
        .is_some_and(|p| p.needs_scene_tail());
    let mut sizes = std::collections::BTreeMap::new();
    for (key, asset_id) in [
        (H3_CONTINUITY_SOURCE_KEY, motion),
        (H3_CONTINUITY_SCENE_KEY, scene),
        (H3_CONTINUITY_END_KEY, end),
    ] {
        let Some(asset_id) = asset_id.map(str::trim) else {
            continue;
        };
        let source = payload
            .get(key)
            .filter(|value| !value.is_null())
            .map(|value| {
                serde_json::from_value::<H3ContinuitySource>(value.clone())
                    .map_err(|error| error.to_string())
            })
            .transpose()?;
        let bytes = if let Some(source) = source {
            if !project.is_some_and(|project| source.matches_asset(project, asset_id)) {
                return Err(
                    "H3 continuity is bound to a different project or source take.".to_owned(),
                );
            }
            if key == H3_CONTINUITY_SOURCE_KEY {
                if let Some(overlap) = options.overlap {
                    overlap.validate_source(
                        source.tail_frames,
                        source.window_frames,
                        source.has_audio,
                    )?;
                }
            }
            if key == H3_CONTINUITY_END_KEY {
                if let Some(end) = &options.end_anchor {
                    end.validate_source(source.head_frames, source.has_audio)?;
                }
            }
            if needs_tail
                && (key == H3_CONTINUITY_SCENE_KEY
                    || key == H3_CONTINUITY_SOURCE_KEY && scene.is_none())
                && source.has_scene_tail == Some(false)
            {
                return Err("The selected H3 scene has no clean tail. Choose an opening anchor, select the original scene take, or render a scene reset to save a clean tail.".to_owned());
            }
            source.state_bytes
        } else {
            // Before a project lookup, budget enough for a complete compatible native window.
            // The scheduler never reads project files.
            h3_capture_state_bytes_with_head(
                geometry.width,
                geometry.height,
                MAX_FRAMES,
                MAX_FRAMES,
                Some(MAX_FRAMES),
                true,
            )
            .map_err(|error| error.to_string())?
        };
        if let Some(existing) = sizes.insert(asset_id, bytes) {
            sizes.insert(asset_id, existing.max(bytes));
        }
    }
    Ok(sizes.into_values().fold(0, u64::saturating_add))
}

pub(super) fn estimate_carry_with_geometry(
    width: u32,
    height: u32,
    frames: u32,
    options: &H3ContinuityOptions,
    payload: &JsonObject,
) -> Result<H3CarryMemoryAllowance, String> {
    let geometry = geometry(width, height, frames).map_err(|error| error.to_string())?;
    let bytes = attachment_bytes(payload, geometry, options)?;
    estimate_carry(geometry, options, bytes).map_err(|error| error.to_string())
}

fn estimate_carry(
    geometry: H3CarryGeometry,
    options: &H3ContinuityOptions,
    source_bytes: u64,
) -> gen_core::Result<H3CarryMemoryAllowance> {
    let capture = geometry.max_capture_payload_counts(
        options.capture_tail_frames as usize,
        options.capture_head_frames.map(|frames| frames as usize),
        true, // Fresh captures establish a scene; linked captures can inherit it.
    )?;
    let video_row = (geometry.video_rows_per_latent * geometry.video_features) as u64;
    let audio_row = (geometry.audio_channels * geometry.audio_features) as u64;
    let window = geometry.frames;
    let target_video = video_latents_for_span(window, window)? as u64 * video_row;
    let target_audio = audio_latents_for_frames(window)? as u64 * audio_row;
    let capture_device =
        target_video + target_audio + capture.into_iter().max().unwrap_or(0) as u64;
    let capture_host =
        (capture.into_iter().sum::<usize>() + capture[2].max(capture[4])) as u64 * F32_BYTES;
    let mut held_video = 0;
    let mut held_audio = 0;
    for (video, audio) in options
        .overlap
        .map(|overlap| (overlap.retained_frames(), overlap.audio_hold_frames))
        .into_iter()
        .chain(
            options
                .end_anchor
                .as_ref()
                .map(|end| (end.frames, end.audio_hold_frames)),
        )
    {
        held_video += video_latents_for_span(video as usize, window)? as u64 * video_row;
        if audio > 0 {
            held_audio += (audio_latents_for_frames(audio as usize)? as u64 + 1) * audio_row;
        }
    }
    let replacement = held_video
        + held_audio
        + if held_video == 0 { 0 } else { target_video }
        + if held_audio == 0 { 0 } else { target_audio };
    let protected_bytes = options.protection.as_ref().map_or(0, |protection| {
        let scene_planes =
            u64::from(protection.front.is_some()) + u64::from(protection.trailing.is_some());
        let noise_work = if protection.context_noise > 0.0 {
            held_video * 5
        } else {
            0
        };
        let model_view = if scene_planes > 0 || noise_work > 0 {
            (target_video + scene_planes * video_row + noise_work) * F32_BYTES
        } else {
            0
        };
        // Price the extra packed trailing rows and the bounded exact-attention score workspace
        // against the target grid. The native plan accounts for all actual conditioning rows.
        let projection_width = 56 * 128;
        let trailing = u64::from(protection.trailing.is_some())
            * geometry.video_rows_per_latent as u64
            * (12 * projection_width + 2 * 14_336)
            * F32_BYTES;
        let attention = if protection
            .attention
            .as_ref()
            .is_some_and(|attention| attention.balance != 1.0)
        {
            let tokens = (target_video + scene_planes * video_row) / geometry.video_features as u64;
            (H3_PROTECTION_SCORE_ELEMENTS as u64 * 6 + tokens * 4 * projection_width) * F32_BYTES
        } else {
            0
        };
        model_view + trailing + attention
    });
    Ok(H3CarryMemoryAllowance {
        host_bytes: capture_host
            .saturating_add(source_bytes)
            .saturating_add((held_video + held_audio) * F32_BYTES),
        device_bytes: (capture_device * F32_BYTES).max(replacement * F32_BYTES + protected_bytes),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sceneworks_options::h3_continuity::h3_continuity_options;
    use serde_json::json;

    #[test]
    fn prices_v2_capture_and_counts_each_authorized_input_once() {
        let state_bytes = h3_capture_state_bytes(1344, 768, 192, 56).unwrap();
        let with_head =
            h3_capture_state_bytes_with_head(1344, 768, 192, 56, Some(39), true).unwrap();
        assert!(with_head > state_bytes);

        let source = json!({
            "projectId": "project", "assetId": "take", "digest": "ab".repeat(32),
            "tailFrames": 56, "windowFrames": 192, "headFrames": 39,
            "hasAudio": true, "hasSceneTail": true, "stateBytes": with_head,
        });
        let payload = json!({
            "projectId": "project", "sourceClipAssetId": "take",
            "h3ContinuitySource": source, "h3ContinuityEnd": source, "h3ContinuityScene": source,
            "advanced": {"h3Continuity": {
                "overlapFrames": 39, "regenerateFrames": 17, "audioHoldFrames": 12,
                "captureHeadFrames": 39,
                "endAnchor": {"assetId": "take", "frames": 22},
                "protection": {
                    "preset": "strong", "scene": "replace", "sceneAssetId": "take",
                    "attention": {"balance": 10.0}
                }
            }}
        });
        let payload = payload.as_object().unwrap();
        let options = h3_continuity_options(payload, "minimax_h3", "extend_clip", Some(192))
            .unwrap()
            .unwrap();
        let geometry = geometry(1344, 768, 192).unwrap();
        let baseline = estimate_carry(
            geometry,
            &H3ContinuityOptions {
                protection: None,
                ..options.clone()
            },
            with_head,
        )
        .unwrap();
        let linked = estimate_carry_with_geometry(1344, 768, 192, &options, payload).unwrap();
        assert_eq!(
            attachment_bytes(payload, geometry, &options).unwrap(),
            with_head
        );
        assert!(linked.host_bytes > with_head);
        assert!(linked.device_bytes > baseline.device_bytes);
        assert_eq!(
            linked.combined_bytes(),
            linked.host_bytes + linked.device_bytes
        );
    }
}
