//! Measured LTX-2.5 Q4 clip encoder working sets. Generation conditioning and decode have
//! different resident weights and activation shapes, so their anchors cannot price this stage.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use super::{video_admission_bytes, AnchorBackend};
use crate::training::ltx_clip::ClipGeometry;

const CAPTURES: &str = include_str!("../../../../config/ltx25-clip-encoder-memory-anchors.json");

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ClipEncoderCaptures {
    geometry: ClipGeometry,
    video_encoder_sha256: String,
    video_config_sha256: String,
    audio_encoder_sha256: String,
    mlx: ClipEncoderCapture,
    candle: ClipEncoderCapture,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ClipEncoderCapture {
    observed_peak_bytes: u64,
    evidence_url: String,
    proof_source_commit: String,
    scope: String,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ClipEncodingMemoryEstimate {
    pub estimated_bytes: u64,
    pub observed_anchor_bytes: u64,
    pub anchor_geometry: ClipGeometry,
    pub evidence_url: &'static str,
    pub proof_source_commit: &'static str,
    pub measurement_scope: &'static str,
}

/// Both encoders use fixed convolutional stacks in this route. Video activations follow the
/// pixel volume, and the pinned attention-free audio encoder follows clip duration. The two
/// forwards are sequential. Scale the entire measured peak by the larger growth ratio, keep
/// its residency floor when shrinking either input, then use the shared backend margin.
/// This prices a future run as an estimate. It cannot certify fit on another device or driver.
pub fn estimate_ltx25_clip_encoding(
    backend: AnchorBackend,
    geometry: ClipGeometry,
    video_encoder_sha256: &str,
    video_config_sha256: &str,
    audio_encoder_sha256: &str,
) -> Option<ClipEncodingMemoryEstimate> {
    static MEASUREMENTS: OnceLock<Option<ClipEncoderCaptures>> = OnceLock::new();
    let captures = MEASUREMENTS
        .get_or_init(|| serde_json::from_str(CAPTURES).ok())
        .as_ref()?;
    if video_encoder_sha256 != captures.video_encoder_sha256
        || video_config_sha256 != captures.video_config_sha256
        || audio_encoder_sha256 != captures.audio_encoder_sha256
    {
        return None;
    }
    geometry.validate().ok()?;
    let anchor = captures.geometry;
    anchor.validate().ok()?;
    let capture = match backend {
        AnchorBackend::Mlx => &captures.mlx,
        AnchorBackend::Candle => &captures.candle,
    };
    let peak = u128::from(capture.observed_peak_bytes);
    let video_volume =
        |g: ClipGeometry| u128::from(g.width) * u128::from(g.height) * u128::from(g.frames);
    let video = (peak * video_volume(geometry)).div_ceil(video_volume(anchor));
    let audio = (peak * u128::from(geometry.frames) * u128::from(anchor.fps))
        .div_ceil(u128::from(anchor.frames) * u128::from(geometry.fps));
    let scaled = i128::try_from(peak.max(video).max(audio)).ok()?;
    Some(ClipEncodingMemoryEstimate {
        estimated_bytes: video_admission_bytes(scaled, backend)?,
        observed_anchor_bytes: capture.observed_peak_bytes,
        anchor_geometry: anchor,
        evidence_url: &capture.evidence_url,
        proof_source_commit: &capture.proof_source_commit,
        measurement_scope: &capture.scope,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn estimate(backend: AnchorBackend, geometry: ClipGeometry) -> ClipEncodingMemoryEstimate {
        let captures: ClipEncoderCaptures = serde_json::from_str(CAPTURES).unwrap();
        estimate_ltx25_clip_encoding(
            backend,
            geometry,
            &captures.video_encoder_sha256,
            &captures.video_config_sha256,
            &captures.audio_encoder_sha256,
        )
        .unwrap()
    }

    #[test]
    fn clip_encoding_uses_the_backend_capture_and_keeps_its_residency_floor() {
        let small = ClipGeometry {
            width: 512,
            height: 512,
            frames: 9,
            fps: 24,
        };
        for backend in [AnchorBackend::Mlx, AnchorBackend::Candle] {
            let estimate = estimate(backend, small);
            assert!(estimate.estimated_bytes >= estimate.observed_anchor_bytes);
            assert!(estimate.estimated_bytes < 8 * 1024 * 1024 * 1024);
            assert!(estimate
                .evidence_url
                .starts_with("https://github.com/SceneWorks/inference/actions/runs/"));
        }
        assert_ne!(
            estimate(AnchorBackend::Mlx, small).observed_anchor_bytes,
            estimate(AnchorBackend::Candle, small).observed_anchor_bytes
        );
    }

    #[test]
    fn clip_encoding_prices_video_volume_audio_duration_and_verified_weights() {
        let base = ClipGeometry {
            width: 768,
            height: 512,
            frames: 25,
            fps: 24,
        };
        let backend = AnchorBackend::Candle;
        let standard = estimate(backend, base).estimated_bytes;
        assert!(
            estimate(
                backend,
                ClipGeometry {
                    width: 1024,
                    ..base
                }
            )
            .estimated_bytes
                > standard
        );
        assert!(estimate(backend, ClipGeometry { fps: 12, ..base }).estimated_bytes > standard);
        let oversized = ClipGeometry {
            width: 2048,
            height: 2048,
            frames: 513,
            fps: 24,
        };
        assert!(estimate(backend, oversized).estimated_bytes > 24 * 1024 * 1024 * 1024);
        assert!(estimate_ltx25_clip_encoding(backend, base, "wrong", "wrong", "wrong").is_none());
    }
}
