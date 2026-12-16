//! Weights-free carry pricing for the video pre-guard. Native planning prices the actual
//! conditioning rows and the verified attachment before execution.

use gen_core::h3_continuity::{
    audio_latents_for_frames, video_latents_for_span, H3CarryGeometry, H3CarryMetadata,
    H3CarrySampling, H3_CONTINUITY_FPS,
};
use gen_core_h3::h3_continuity::H3CarryMemoryAllowance;
use gen_core_h3::h3_memory::{AUDIO_OUTPUT_CHANNELS, MAX_FRAMES, SPATIAL_STRIDE};
use gen_core_h3::h3_plan::{H3_AUDIO_LATENT_CHANNELS, H3_PATCH_SIZE, H3_VIDEO_LATENT_CHANNELS};
use sceneworks_options::h3_continuity::{H3ContinuityOptions, H3ContinuitySource};

const F32_BYTES: u64 = size_of::<f32>() as u64;
// The native file bounds its metadata to 16 KiB. Include room for all framing and the digest.
const STATE_FRAMING_BYTES: u64 = 32 * 1024;

fn geometry(width: u32, height: u32, frames: u32) -> gen_core::Result<H3CarryGeometry> {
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

fn capture_values(geometry: H3CarryGeometry, tail_frames: u32) -> gen_core::Result<[usize; 5]> {
    let mut metadata = H3CarryMetadata {
        geometry,
        checkpoint: gen_core::H3Checkpoint::Base,
        weights: [0; 32],
        start_frame: 0,
        tail_frames: tail_frames as usize,
        head_frames: None,
        parent: None,
        end_anchor: None,
        invocation: [0; 32],
        sampling: H3CarrySampling {
            seed: 0,
            steps: 1,
            guidance: 1.0,
            shift: 1.0,
        },
    };
    let mut largest = metadata.value_counts()?;
    // The capture audio span can vary by a row with the window start phase.
    for phase in 1..u64::from(H3_CONTINUITY_FPS) {
        metadata.start_frame = phase;
        let counts = metadata.value_counts()?;
        if counts[2] > largest[2] {
            largest = counts;
        }
    }
    Ok(largest)
}

/// An upper bound on one serialized carry attachment for the requested H3 canvas and tail.
pub fn h3_capture_state_bytes(
    width: u32,
    height: u32,
    frames: u32,
    tail_frames: u32,
) -> gen_core::Result<u64> {
    let values = capture_values(geometry(width, height, frames)?, tail_frames)?;
    Ok(values.into_iter().sum::<usize>() as u64 * F32_BYTES + STATE_FRAMING_BYTES)
}

pub(super) fn estimate_carry_with_geometry(
    width: u32,
    height: u32,
    frames: u32,
    options: H3ContinuityOptions,
    source: Option<H3ContinuitySource>,
) -> gen_core::Result<H3CarryMemoryAllowance> {
    let geometry = geometry(width, height, frames)?;
    let capture = capture_values(geometry, options.capture_tail_frames)?;
    let video_row = (geometry.video_rows_per_latent * geometry.video_features) as u64;
    let audio_row = (geometry.audio_channels * geometry.audio_features) as u64;
    let window = geometry.frames;
    let target_video = video_latents_for_span(window, window)? as u64 * video_row;
    let target_audio = audio_latents_for_frames(window)? as u64 * audio_row;
    let capture_device =
        target_video + target_audio + capture.into_iter().max().unwrap_or(0) as u64;
    let capture_host = (capture.into_iter().sum::<usize>() + capture[2]) as u64 * F32_BYTES;

    let Some(overlap) = options.overlap else {
        return Ok(H3CarryMemoryAllowance {
            host_bytes: capture_host,
            device_bytes: capture_device * F32_BYTES,
        });
    };
    let held_video =
        video_latents_for_span(overlap.retained_frames() as usize, window)? as u64 * video_row;
    let held_audio = if overlap.audio_hold_frames == 0 {
        0
    } else {
        (audio_latents_for_frames(overlap.audio_hold_frames as usize)? as u64 + 1) * audio_row
    };
    // Include the source's packed file bytes, or price a full tail until an authorized source
    // snapshot is available. The post-materialization plan accounts for conditioning rows.
    let source_bytes = match source {
        Some(source) => source.state_bytes,
        None => h3_capture_state_bytes(width, height, MAX_FRAMES, MAX_FRAMES)?,
    };
    let replacement =
        held_video + held_audio + target_video + if held_audio == 0 { 0 } else { target_audio };
    Ok(H3CarryMemoryAllowance {
        host_bytes: capture_host
            .saturating_add(source_bytes)
            .saturating_add((held_video + held_audio) * F32_BYTES),
        device_bytes: capture_device.max(replacement) * F32_BYTES,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sceneworks_options::h3_continuity::H3ContinuityOverlap;

    #[test]
    fn prices_capture_and_the_authorized_input_separately() {
        let capture = H3ContinuityOptions {
            capture_tail_frames: 56,
            overlap: None,
        };
        let initial = estimate_carry_with_geometry(1344, 768, 192, capture, None).unwrap();
        let state_bytes = h3_capture_state_bytes(1344, 768, 192, 56).unwrap();
        let source = H3ContinuitySource {
            project_id: "project".to_owned(),
            asset_id: "take".to_owned(),
            digest: "ab".repeat(32),
            tail_frames: 56,
            window_frames: 192,
            has_audio: true,
            state_bytes,
        };
        let linked = estimate_carry_with_geometry(
            1344,
            768,
            192,
            H3ContinuityOptions {
                overlap: Some(H3ContinuityOverlap {
                    overlap_frames: 39,
                    regenerate_frames: 17,
                    audio_hold_frames: 12,
                }),
                ..capture
            },
            Some(source),
        )
        .unwrap();
        assert!(initial.device_bytes > 0);
        assert!(linked.host_bytes > initial.host_bytes + state_bytes);
        assert!(linked.device_bytes >= initial.device_bytes);
        assert_eq!(
            linked.combined_bytes(),
            linked.host_bytes + linked.device_bytes
        );
    }
}
