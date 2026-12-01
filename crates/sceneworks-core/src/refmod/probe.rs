//! RefMod source probing (SW-6057): each source's geometry read without decoding its pixels, and
//! upstream's load-time caps applied, so the engine plan — and every bound it enforces — is known
//! before anything is decoded.
//!
//! * **Stills** read their size from the file header.
//! * **GIFs** taken as stills (`gifFrames: first`, upstream's folder loader) read their header; taken
//!   as videos (`gifFrames: all`) count their frames and delays by streaming the decoder, one frame
//!   at a time.
//! * **Videos** read width, height, rotation, duration and frame rate from the container header
//!   that `ffmpeg -i` prints (the desktop bundle ships no `ffprobe`). The frame count is
//!   `round(duration × rate)` — a header estimate, as upstream's `CAP_PROP_FRAME_COUNT` is — so the
//!   plan marks it estimated and the worker plans again from the frames it actually decoded.
//!
//! Load caps follow upstream's loader (`common.load_image_file`, `common.load_video_file`): a video
//! or animated GIF keeps `folder_video_frame_indices(total, maxFrames)` frames at
//! `folder_image_size(.., maxEdge)`; a folder still is downscaled to `maxEdge`; a project asset or
//! dataset still keeps its size (an upstream image slot).

use super::sources::{
    RefModResolution, RefModResolvedEntry, RefModResolvedSource, RefModSourceFormat,
};
use super::RefModError;
use gen_core::refmod::{
    folder_image_size, folder_video_frame_indices, RefModFolderOptions, RefModMediaKind,
    RefModSourceInfo, REFMOD_MAX_SOURCE_EDGE,
};
use serde::Serialize;
use std::path::Path;
use std::time::Duration;

/// The longest a header probe may run.
const VIDEO_PROBE_TIMEOUT: Duration = Duration::from_secs(60);
/// Frames counted in an animated GIF before it is refused as unbounded.
const MAX_GIF_FRAMES_COUNTED: usize = 100_000;
/// Browsers' delay for a GIF frame that declares none (10 fps).
const GIF_DEFAULT_FPS: f32 = 10.0;

/// A source's geometry as stored.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModMediaGeometry {
    pub width: u32,
    pub height: u32,
    pub frames: usize,
    pub fps: Option<f32>,
}

/// A probed source: as stored, the load decisions, and what the engine plans from.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModProbe {
    pub original: RefModMediaGeometry,
    /// Whether `original.frames` is the container's duration × rate estimate.
    pub frames_estimated: bool,
    /// Frames to decode, as indices into the stored frames (load-time sampling).
    pub frame_indices: Vec<usize>,
    /// The decoded frame size (load-time downscale).
    pub decode_width: u32,
    pub decode_height: u32,
    /// The decoded geometry the engine plans from.
    pub info: RefModSourceInfo,
}

/// Why a source could not be probed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RefModProbeError {
    /// Unreadable: excluded from the plan with this reason (upstream skips it).
    Unreadable(String),
    /// Readable but outside a bound no load cap repairs: the request is refused.
    Refused(String),
}

/// A probed entry, aligned with [`RefModResolution::entries`].
#[derive(Debug, Clone, PartialEq)]
pub enum RefModEntryProbe {
    Probed(RefModProbe),
    Unreadable(String),
}

impl RefModEntryProbe {
    pub fn probe(&self) -> Option<&RefModProbe> {
        match self {
            Self::Probed(probe) => Some(probe),
            Self::Unreadable(_) => None,
        }
    }
}

/// Probe every entry, in order. An unreadable source becomes an exclusion; a refused one fails the
/// whole request, naming the source.
pub async fn probe_refmod_entries(
    resolution: &RefModResolution,
    load: &RefModFolderOptions,
    ffmpeg: &str,
) -> Result<Vec<RefModEntryProbe>, RefModError> {
    let mut probes = Vec::with_capacity(resolution.entries.len());
    for entry in &resolution.entries {
        probes.push(match entry {
            RefModResolvedEntry::Unreadable { reason, .. } => {
                RefModEntryProbe::Unreadable(reason.clone())
            }
            RefModResolvedEntry::Source(source) => match probe_refmod_source(source, load, ffmpeg)
                .await
            {
                Ok(probe) => RefModEntryProbe::Probed(probe),
                Err(RefModProbeError::Unreadable(reason)) => RefModEntryProbe::Unreadable(reason),
                Err(RefModProbeError::Refused(message)) => {
                    return Err(RefModError::new(
                        "inputs",
                        format!("{} ({}): {message}", source.label, source.path.display()),
                    ))
                }
            },
        });
    }
    Ok(probes)
}

fn check_edges(width: u32, height: u32) -> Result<(), RefModProbeError> {
    if width == 0 || height == 0 {
        return Err(RefModProbeError::Unreadable(format!(
            "the file reports a {width}x{height} picture"
        )));
    }
    if width > REFMOD_MAX_SOURCE_EDGE || height > REFMOD_MAX_SOURCE_EDGE {
        return Err(RefModProbeError::Refused(format!(
            "{width}x{height} has a side above {REFMOD_MAX_SOURCE_EDGE} px — downscale it first"
        )));
    }
    Ok(())
}

fn image_header(path: &Path) -> Result<(u32, u32), RefModProbeError> {
    let size = imagesize::size(path)
        .map_err(|error| RefModProbeError::Unreadable(format!("not a readable image: {error}")))?;
    let width = u32::try_from(size.width).unwrap_or(u32::MAX);
    let height = u32::try_from(size.height).unwrap_or(u32::MAX);
    check_edges(width, height)?;
    Ok((width, height))
}

fn multi_frame_probe(
    original: RefModMediaGeometry,
    frames_estimated: bool,
    label: &str,
    load: &RefModFolderOptions,
) -> RefModProbe {
    let frame_indices = folder_video_frame_indices(original.frames, load.max_frames);
    let (decode_width, decode_height) =
        folder_image_size(original.width, original.height, load.max_edge);
    RefModProbe {
        info: RefModSourceInfo {
            label: label.to_owned(),
            kind: RefModMediaKind::Video,
            width: decode_width,
            height: decode_height,
            frames: frame_indices.len(),
            fps: original.fps,
        },
        original,
        frames_estimated,
        frame_indices,
        decode_width,
        decode_height,
    }
}

/// Probe one resolved source (see the module docs).
pub async fn probe_refmod_source(
    source: &RefModResolvedSource,
    load: &RefModFolderOptions,
    ffmpeg: &str,
) -> Result<RefModProbe, RefModProbeError> {
    let load = *load;
    match source.format {
        RefModSourceFormat::Video => {
            let header = probe_video_header(&source.path, ffmpeg).await?;
            Ok(multi_frame_probe(header, true, &source.label, &load))
        }
        format if format.decodes_frames(&load) => {
            let path = source.path.clone();
            let original = tokio::task::spawn_blocking(move || count_gif_frames(&path))
                .await
                .map_err(|error| RefModProbeError::Unreadable(error.to_string()))??;
            Ok(multi_frame_probe(original, false, &source.label, &load))
        }
        _ => {
            let path = source.path.clone();
            let (width, height) = tokio::task::spawn_blocking(move || image_header(&path))
                .await
                .map_err(|error| RefModProbeError::Unreadable(error.to_string()))??;
            let (decode_width, decode_height) = if source.still_downscale {
                folder_image_size(width, height, load.max_edge)
            } else {
                (width, height)
            };
            Ok(RefModProbe {
                original: RefModMediaGeometry {
                    width,
                    height,
                    frames: 1,
                    fps: None,
                },
                frames_estimated: false,
                frame_indices: vec![0],
                decode_width,
                decode_height,
                info: RefModSourceInfo {
                    label: source.label.clone(),
                    kind: RefModMediaKind::Image,
                    width: decode_width,
                    height: decode_height,
                    frames: 1,
                    fps: None,
                },
            })
        }
    }
}

/// An animated GIF's canvas, frame count and mean rate, streamed one frame at a time.
fn count_gif_frames(path: &Path) -> Result<RefModMediaGeometry, RefModProbeError> {
    use image::AnimationDecoder;
    let (width, height) = image_header(path)?;
    let unreadable =
        |error: String| RefModProbeError::Unreadable(format!("not a readable GIF: {error}"));
    let file = std::fs::File::open(path).map_err(|error| unreadable(error.to_string()))?;
    let decoder = image::codecs::gif::GifDecoder::new(std::io::BufReader::new(file))
        .map_err(|error| unreadable(error.to_string()))?;
    let (mut frames, mut millis) = (0usize, 0f64);
    for frame in decoder.into_frames() {
        let frame = frame.map_err(|error| unreadable(error.to_string()))?;
        let (numer, denom) = frame.delay().numer_denom_ms();
        millis += f64::from(numer) / f64::from(denom.max(1));
        frames += 1;
        if frames > MAX_GIF_FRAMES_COUNTED {
            return Err(RefModProbeError::Refused(format!(
                "the GIF has more than {MAX_GIF_FRAMES_COUNTED} frames"
            )));
        }
    }
    if frames == 0 {
        return Err(unreadable("it has no frames".to_owned()));
    }
    let fps = if millis > 0.0 {
        (frames as f64 * 1000.0 / millis) as f32
    } else {
        GIF_DEFAULT_FPS
    };
    Ok(RefModMediaGeometry {
        width,
        height,
        frames,
        fps: Some(fps),
    })
}

/// A video's geometry from the header `ffmpeg -i` prints (no decode).
pub async fn probe_video_header(
    path: &Path,
    ffmpeg: &str,
) -> Result<RefModMediaGeometry, RefModProbeError> {
    let mut command = tokio::process::Command::new(ffmpeg);
    command
        .arg("-hide_banner")
        .arg("-nostdin")
        .arg("-i")
        .arg(path);
    let output = crate::media_process::run_command(
        command,
        None,
        VIDEO_PROBE_TIMEOUT,
        std::future::pending::<()>(),
        crate::media_process::discard_stdout,
    )
    .await
    .map_err(|error| {
        RefModProbeError::Unreadable(match error {
            crate::media_process::ProcessError::Spawn(error) => {
                format!("ffmpeg could not be started to read the video: {error}")
            }
            crate::media_process::ProcessError::Io(error) => {
                format!("ffmpeg could not read the video: {error}")
            }
            crate::media_process::ProcessError::Control((), _) => {
                "the video probe was interrupted".to_owned()
            }
        })
    })?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    let header = parse_video_header(&stderr).ok_or_else(|| {
        RefModProbeError::Unreadable(
            "no video stream with a size, duration and frame rate was found".to_owned(),
        )
    })?;
    check_edges(header.width, header.height)?;
    Ok(header)
}

fn parse_duration_seconds(line: &str) -> Option<f64> {
    let rest = line.split("Duration:").nth(1)?.trim_start();
    let stamp = rest.split(',').next()?.trim();
    let mut parts = stamp.split(':');
    let hours: f64 = parts.next()?.parse().ok()?;
    let minutes: f64 = parts.next()?.parse().ok()?;
    let seconds: f64 = parts.next()?.parse().ok()?;
    Some(hours * 3600.0 + minutes * 60.0 + seconds)
}

fn parse_rate(value: &str) -> Option<f64> {
    let value = value.trim();
    let (number, scale) = match value.strip_suffix('k') {
        Some(number) => (number, 1000.0),
        None => (value, 1.0),
    };
    number
        .parse::<f64>()
        .ok()
        .map(|rate| rate * scale)
        .filter(|rate| rate.is_finite() && *rate > 0.0)
}

fn parse_stream_size(line: &str) -> Option<(u32, u32)> {
    line.split([',', ' ', '[', ']'])
        .filter(|token| !token.starts_with("0x"))
        .find_map(|token| {
            let (width, height) = token.split_once('x')?;
            let width: u32 = width.parse().ok()?;
            let height: u32 = height.parse().ok()?;
            (width > 0 && height > 0).then_some((width, height))
        })
}

fn parse_stream_rate(line: &str, unit: &str) -> Option<f64> {
    line.split(',').find_map(|part| {
        let part = part.trim();
        part.strip_suffix(unit).and_then(parse_rate)
    })
}

fn parse_rotation(line: &str) -> Option<f64> {
    let line = line.trim();
    if let Some(value) = line.strip_prefix("rotate") {
        return value.trim().strip_prefix(':')?.trim().parse().ok();
    }
    let rest = line.split("rotation of").nth(1)?;
    rest.split_whitespace().next()?.parse().ok()
}

/// Parse the first video stream of an `ffmpeg -i` header: size (swapped when the stream is rotated
/// a quarter turn, as ffmpeg's autorotate decodes it), rate (`fps`, else `tbr`), and a frame count
/// of `round(duration × rate)`.
pub fn parse_video_header(stderr: &str) -> Option<RefModMediaGeometry> {
    let mut duration = None;
    let mut stream: Option<(u32, u32, f64)> = None;
    let mut rotation = 0.0f64;
    let mut in_video_stream = false;
    for line in stderr.lines() {
        if line.trim_start().starts_with("Output #") {
            break;
        }
        if duration.is_none() && line.contains("Duration:") {
            duration = parse_duration_seconds(line);
        }
        if line.contains("Stream #") {
            in_video_stream = false;
            if stream.is_none() && line.contains(": Video:") {
                let (width, height) = parse_stream_size(line)?;
                let rate =
                    parse_stream_rate(line, " fps").or_else(|| parse_stream_rate(line, " tbr"))?;
                stream = Some((width, height, rate));
                in_video_stream = true;
            }
            continue;
        }
        if in_video_stream {
            if let Some(degrees) = parse_rotation(line) {
                rotation = degrees;
            }
        }
    }
    let (mut width, mut height, rate) = stream?;
    let duration = duration.filter(|seconds| seconds.is_finite() && *seconds > 0.0)?;
    if (rotation.abs().round() as i64) % 180 == 90 {
        std::mem::swap(&mut width, &mut height);
    }
    let frames = ((duration * rate).round() as usize).max(1);
    Some(RefModMediaGeometry {
        width,
        height,
        frames,
        fps: Some(rate as f32),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const H264: &str = "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'clip.mp4':\n  Metadata:\n    major_brand     : isom\n  Duration: 00:00:05.00, start: 0.000000, bitrate: 1032 kb/s\n  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 1280x720 [SAR 1:1 DAR 16:9], 1028 kb/s, 24 fps, 24 tbr, 12288 tbn (default)\n  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, stereo, fltp, 2 kb/s (default)\nAt least one output file must be specified\n";

    #[test]
    fn a_header_yields_size_rate_and_estimated_frames() {
        let header = parse_video_header(H264).unwrap();
        assert_eq!((header.width, header.height), (1280, 720));
        assert_eq!(header.frames, 120);
        assert_eq!(header.fps, Some(24.0));
    }

    #[test]
    fn a_quarter_turn_swaps_the_decoded_size_and_fractional_rates_round() {
        let rotated = "  Duration: 00:00:02.00, start: 0.0\n  Stream #0:0: Video: hevc, yuv420p, 1920x1080, 29.97 fps, 29.97 tbr\n    Side data:\n      displaymatrix: rotation of -90.00 degrees\n";
        let header = parse_video_header(rotated).unwrap();
        assert_eq!((header.width, header.height), (1080, 1920));
        assert_eq!(header.frames, 60);
        let legacy = "  Duration: 00:00:01.00, start: 0.0\n  Stream #0:0: Video: h264, yuv420p, 640x480, 25 tbr\n    Metadata:\n      rotate          : 90\n";
        let header = parse_video_header(legacy).unwrap();
        assert_eq!((header.width, header.height, header.frames), (480, 640, 25));
    }

    #[test]
    fn a_header_without_a_video_stream_or_duration_is_unreadable() {
        assert!(
            parse_video_header("  Duration: 00:00:05.00\n  Stream #0:0: Audio: aac\n").is_none()
        );
        assert!(
            parse_video_header("  Duration: N/A\n  Stream #0:0: Video: h264, 64x64, 24 fps\n")
                .is_none()
        );
        assert!(parse_video_header("garbage").is_none());
    }
}
