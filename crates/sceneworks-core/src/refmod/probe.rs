//! RefMod source probing (SW-6057): each source's geometry read without decoding its pixels, and
//! upstream's load-time caps applied, so the engine plan — and every bound it enforces — is known
//! before anything is decoded.
//!
//! * **Stills** read their size from the file header.
//! * **GIFs** taken as stills (`gifFrames: first`, upstream's folder loader) read their header; taken
//!   as videos (`gifFrames: all`) count their frames and delays from the GIF block structure (image
//!   descriptors and graphic-control extensions) without decoding a pixel, bounded in file size and
//!   frame count and polling the cancel flag.
//! * **Videos** read width, height, rotation, duration and frame rate from the container header
//!   that `ffmpeg -i` prints (the desktop bundle ships no `ffprobe`). The preview's frame count is
//!   `round(duration × rate)` — a header estimate, as upstream's `CAP_PROP_FRAME_COUNT` is — and is
//!   marked estimated. With [`RefModProbeOptions::exact_video_frames`] (the worker) the count is
//!   exact instead: ffmpeg stream-copies the video packets to a null muxer (no decode) and the
//!   packet count is the frame count the decode will see, so the planned frame indices are the
//!   frames that are decoded.
//!
//! Every ffmpeg run is bounded by a timeout and stops when the caller's cancel flag trips.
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
use gen_core::CancelFlag;
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::Path;
use std::time::Duration;

/// The longest a header probe may run.
const VIDEO_PROBE_TIMEOUT: Duration = Duration::from_secs(60);
/// The longest an exact packet count (stream copy, no decode) may run.
const VIDEO_COUNT_TIMEOUT: Duration = Duration::from_secs(300);
/// How often a running probe polls the cancel flag.
const CANCEL_POLL: Duration = Duration::from_millis(100);
/// Frames counted in an animated GIF before it is refused as unbounded.
const MAX_GIF_FRAMES_COUNTED: usize = 100_000;
/// The largest GIF whose block structure is walked.
const MAX_GIF_BYTES: u64 = 1 << 30;
/// Browsers' delay for a GIF frame that declares none (10 fps).
const GIF_DEFAULT_FPS: f32 = 10.0;

/// A source's geometry as stored.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModMediaGeometry {
    pub width: u32,
    pub height: u32,
    pub frames: usize,
    pub fps: Option<f32>,
}

/// A probed source: as stored, the load decisions, and what the engine plans from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// The caller's cancel flag tripped.
    Canceled,
}

/// Why probing a whole request stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RefModProbeAbort {
    /// A source is out of contract; the message names it.
    Refused(RefModError),
    /// The caller's cancel flag tripped.
    Canceled,
}

/// How to probe.
#[derive(Debug, Clone)]
pub struct RefModProbeOptions {
    /// The ffmpeg program headers and packet counts are read with.
    pub ffmpeg: String,
    /// Count video frames exactly (a stream-copy packet count) instead of estimating them.
    pub exact_video_frames: bool,
    /// Stops a running probe.
    pub cancel: CancelFlag,
}

impl RefModProbeOptions {
    /// A preview probe: estimated video frame counts, never canceled.
    pub fn preview(ffmpeg: impl Into<String>) -> Self {
        Self {
            ffmpeg: ffmpeg.into(),
            exact_video_frames: false,
            cancel: CancelFlag::default(),
        }
    }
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
    options: &RefModProbeOptions,
) -> Result<Vec<RefModEntryProbe>, RefModProbeAbort> {
    let mut probes = Vec::with_capacity(resolution.entries.len());
    for entry in &resolution.entries {
        if options.cancel.is_cancelled() {
            return Err(RefModProbeAbort::Canceled);
        }
        probes.push(match entry {
            RefModResolvedEntry::Unreadable { reason, .. } => {
                RefModEntryProbe::Unreadable(reason.clone())
            }
            RefModResolvedEntry::Source(source) => {
                match probe_refmod_source(source, load, options).await {
                    Ok(probe) => RefModEntryProbe::Probed(probe),
                    Err(RefModProbeError::Unreadable(reason)) => {
                        RefModEntryProbe::Unreadable(reason)
                    }
                    Err(RefModProbeError::Canceled) => return Err(RefModProbeAbort::Canceled),
                    Err(RefModProbeError::Refused(message)) => {
                        return Err(RefModProbeAbort::Refused(RefModError::new(
                            "inputs",
                            format!("{} ({}): {message}", source.label, source.path.display()),
                        )))
                    }
                }
            }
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

/// The load decisions for a multi-frame source of `original` geometry.
pub fn multi_frame_probe(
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
    options: &RefModProbeOptions,
) -> Result<RefModProbe, RefModProbeError> {
    let load = *load;
    match source.format {
        RefModSourceFormat::Video => {
            let mut header =
                probe_video_header(&source.path, &options.ffmpeg, &options.cancel).await?;
            if options.exact_video_frames {
                header.frames =
                    count_video_frames(&source.path, &options.ffmpeg, &options.cancel).await?;
            }
            Ok(multi_frame_probe(
                header,
                !options.exact_video_frames,
                &source.label,
                &load,
            ))
        }
        format if format.decodes_frames(&load) => {
            let path = source.path.clone();
            let cancel = options.cancel.clone();
            let original = tokio::task::spawn_blocking(move || count_gif_frames(&path, &cancel))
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

/// An animated GIF's canvas, frame count and mean rate (see [`gif_block_stats`]).
fn count_gif_frames(
    path: &Path,
    cancel: &CancelFlag,
) -> Result<RefModMediaGeometry, RefModProbeError> {
    let (width, height) = image_header(path)?;
    let unreadable =
        |error: String| RefModProbeError::Unreadable(format!("not a readable GIF: {error}"));
    let file = std::fs::File::open(path).map_err(|error| unreadable(error.to_string()))?;
    let length = file
        .metadata()
        .map_err(|error| unreadable(error.to_string()))?
        .len();
    if length > MAX_GIF_BYTES {
        return Err(RefModProbeError::Refused(format!(
            "the GIF is {length} bytes, above the {MAX_GIF_BYTES}-byte bound"
        )));
    }
    let (frames, centiseconds) =
        gif_block_stats(std::io::BufReader::new(file), cancel).map_err(|error| match error {
            GifWalkError::Canceled => RefModProbeError::Canceled,
            GifWalkError::TooManyFrames => RefModProbeError::Refused(format!(
                "the GIF has more than {MAX_GIF_FRAMES_COUNTED} frames"
            )),
            GifWalkError::Malformed(message) => unreadable(message),
        })?;
    let fps = if centiseconds > 0 {
        (frames as f64 * 100.0 / centiseconds as f64) as f32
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

/// Why a GIF block walk stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GifWalkError {
    Canceled,
    TooManyFrames,
    Malformed(String),
}

fn read_exact_or<R: Read>(reader: &mut R, buffer: &mut [u8]) -> Result<(), GifWalkError> {
    reader
        .read_exact(buffer)
        .map_err(|error| GifWalkError::Malformed(error.to_string()))
}

fn read_u8<R: Read>(reader: &mut R) -> Result<u8, GifWalkError> {
    let mut byte = [0u8; 1];
    read_exact_or(reader, &mut byte)?;
    Ok(byte[0])
}

fn skip_bytes<R: Read>(reader: &mut R, count: u64) -> Result<(), GifWalkError> {
    let copied = std::io::copy(&mut reader.by_ref().take(count), &mut std::io::sink())
        .map_err(|error| GifWalkError::Malformed(error.to_string()))?;
    if copied != count {
        return Err(GifWalkError::Malformed(
            "the file ends inside a block".to_owned(),
        ));
    }
    Ok(())
}

/// Skip a chain of data sub-blocks (length-prefixed, ended by a zero length).
fn skip_sub_blocks<R: Read>(reader: &mut R) -> Result<(), GifWalkError> {
    loop {
        let length = read_u8(reader)?;
        if length == 0 {
            return Ok(());
        }
        skip_bytes(reader, u64::from(length))?;
    }
}

/// Walk a GIF's block structure without decoding pixels: the number of image descriptors (frames)
/// and the sum of their graphic-control delays in centiseconds. The image data sub-blocks are
/// skipped unread; the cancel flag is polled every 64 frames.
pub fn gif_block_stats<R: Read>(
    mut reader: R,
    cancel: &CancelFlag,
) -> Result<(usize, u64), GifWalkError> {
    let mut header = [0u8; 13];
    read_exact_or(&mut reader, &mut header)?;
    if &header[..3] != b"GIF" {
        return Err(GifWalkError::Malformed("no GIF signature".to_owned()));
    }
    let packed = header[10];
    if packed & 0x80 != 0 {
        skip_bytes(&mut reader, 3 * (1u64 << ((packed & 0x07) + 1)))?;
    }
    let (mut frames, mut centiseconds, mut pending_delay) = (0usize, 0u64, 0u64);
    loop {
        match read_u8(&mut reader)? {
            0x3B => break,
            0x21 => {
                let label = read_u8(&mut reader)?;
                if label == 0xF9 {
                    let size = read_u8(&mut reader)?;
                    let mut block = vec![0u8; usize::from(size)];
                    read_exact_or(&mut reader, &mut block)?;
                    if block.len() >= 3 {
                        pending_delay = u64::from(u16::from_le_bytes([block[1], block[2]]));
                    }
                }
                skip_sub_blocks(&mut reader)?;
            }
            0x2C => {
                let mut descriptor = [0u8; 9];
                read_exact_or(&mut reader, &mut descriptor)?;
                if descriptor[8] & 0x80 != 0 {
                    skip_bytes(&mut reader, 3 * (1u64 << ((descriptor[8] & 0x07) + 1)))?;
                }
                // LZW minimum code size, then the image data sub-blocks.
                read_u8(&mut reader)?;
                skip_sub_blocks(&mut reader)?;
                frames += 1;
                centiseconds += pending_delay;
                pending_delay = 0;
                if frames > MAX_GIF_FRAMES_COUNTED {
                    return Err(GifWalkError::TooManyFrames);
                }
                if frames.is_multiple_of(64) && cancel.is_cancelled() {
                    return Err(GifWalkError::Canceled);
                }
            }
            other => {
                return Err(GifWalkError::Malformed(format!(
                    "unexpected block 0x{other:02x}"
                )))
            }
        }
    }
    if frames == 0 {
        return Err(GifWalkError::Malformed("it has no frames".to_owned()));
    }
    Ok((frames, centiseconds))
}

/// A control future that resolves once `cancel` trips.
async fn canceled(cancel: CancelFlag) {
    while !cancel.is_cancelled() {
        tokio::time::sleep(CANCEL_POLL).await;
    }
}

/// Run ffmpeg with `args`, bounded by `timeout` and stopped by `cancel`; the stderr tail.
async fn run_probe(
    ffmpeg: &str,
    args: &[&std::ffi::OsStr],
    timeout: Duration,
    cancel: &CancelFlag,
) -> Result<String, RefModProbeError> {
    let mut command = tokio::process::Command::new(ffmpeg);
    command.args(args);
    let output = crate::media_process::run_command(
        command,
        None,
        timeout,
        canceled(cancel.clone()),
        crate::media_process::discard_stdout,
    )
    .await
    .map_err(|error| match error {
        crate::media_process::ProcessError::Spawn(error) => RefModProbeError::Unreadable(format!(
            "ffmpeg could not be started to read the video: {error}"
        )),
        crate::media_process::ProcessError::Io(error) => {
            RefModProbeError::Unreadable(format!("ffmpeg could not read the video: {error}"))
        }
        crate::media_process::ProcessError::Control((), _) => RefModProbeError::Canceled,
    })?;
    Ok(String::from_utf8_lossy(&output.stderr).into_owned())
}

/// A video's geometry from the header `ffmpeg -i` prints (no decode).
pub async fn probe_video_header(
    path: &Path,
    ffmpeg: &str,
    cancel: &CancelFlag,
) -> Result<RefModMediaGeometry, RefModProbeError> {
    let stderr = run_probe(
        ffmpeg,
        &[
            "-hide_banner".as_ref(),
            "-nostdin".as_ref(),
            "-i".as_ref(),
            path.as_os_str(),
        ],
        VIDEO_PROBE_TIMEOUT,
        cancel,
    )
    .await?;
    let header = parse_video_header(&stderr).ok_or_else(|| {
        RefModProbeError::Unreadable(
            "no video stream with a size, duration and frame rate was found".to_owned(),
        )
    })?;
    check_edges(header.width, header.height)?;
    Ok(header)
}

/// The exact frame count of a video's first stream: ffmpeg stream-copies its packets to a null
/// muxer (nothing is decoded) and reports how many it wrote.
pub async fn count_video_frames(
    path: &Path,
    ffmpeg: &str,
    cancel: &CancelFlag,
) -> Result<usize, RefModProbeError> {
    let stderr = run_probe(
        ffmpeg,
        &[
            "-hide_banner".as_ref(),
            "-nostdin".as_ref(),
            "-i".as_ref(),
            path.as_os_str(),
            "-map".as_ref(),
            "0:v:0".as_ref(),
            "-c".as_ref(),
            "copy".as_ref(),
            "-f".as_ref(),
            "null".as_ref(),
            "-".as_ref(),
        ],
        VIDEO_COUNT_TIMEOUT,
        cancel,
    )
    .await?;
    parse_frame_counter(&stderr)
        .filter(|frames| *frames > 0)
        .ok_or_else(|| {
            RefModProbeError::Unreadable("ffmpeg reported no video frames to count".to_owned())
        })
}

/// The last `frame=<N>` counter ffmpeg printed (its final packet/frame count).
pub fn parse_frame_counter(stderr: &str) -> Option<usize> {
    stderr.rmatch_indices("frame=").find_map(|(index, _)| {
        stderr[index + "frame=".len()..]
            .trim_start()
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .filter(|digits| !digits.is_empty())
            .and_then(|digits| digits.parse().ok())
    })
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

    fn animated_gif(frames: u8, delay_ms: u32) -> Vec<u8> {
        use image::codecs::gif::GifEncoder;
        let mut out = Vec::new();
        {
            let mut encoder = GifEncoder::new(&mut out);
            for shade in 0..frames {
                encoder
                    .encode_frame(image::Frame::from_parts(
                        image::RgbaImage::from_pixel(9, 5, image::Rgba([shade, 0, 0, 255])),
                        0,
                        0,
                        image::Delay::from_numer_denom_ms(delay_ms, 1),
                    ))
                    .unwrap();
            }
        }
        out
    }

    /// The block walk counts the frames and delays the decoder would yield, without decoding.
    #[test]
    fn gif_frames_and_delays_are_counted_from_the_block_structure() {
        use image::AnimationDecoder;
        let bytes = animated_gif(7, 40);
        let (frames, centiseconds) =
            gif_block_stats(std::io::Cursor::new(&bytes), &CancelFlag::default()).unwrap();
        let decoded = image::codecs::gif::GifDecoder::new(std::io::Cursor::new(&bytes))
            .unwrap()
            .into_frames()
            .count();
        assert_eq!(frames, decoded);
        assert_eq!(frames, 7);
        assert_eq!(centiseconds, 28);
        // Truncated or foreign bytes are unreadable, not a panic.
        assert!(matches!(
            gif_block_stats(
                std::io::Cursor::new(&bytes[..bytes.len() / 2]),
                &CancelFlag::default()
            ),
            Err(GifWalkError::Malformed(_))
        ));
        assert!(matches!(
            gif_block_stats(
                std::io::Cursor::new(b"PNG not a gif".to_vec()),
                &CancelFlag::default()
            ),
            Err(GifWalkError::Malformed(_))
        ));
        // A tripped cancel flag stops the walk.
        let cancel = CancelFlag::default();
        cancel.cancel();
        assert_eq!(
            gif_block_stats(std::io::Cursor::new(animated_gif(70, 10)), &cancel),
            Err(GifWalkError::Canceled)
        );
    }

    #[test]
    fn the_last_frame_counter_is_the_count() {
        assert_eq!(
            parse_frame_counter("frame=   10 fps=0.0\rframe=  118 fps=0.0 q=-1.0 Lsize=N/A\n"),
            Some(118)
        );
        assert_eq!(parse_frame_counter("no counter"), None);
    }

    /// A probe in flight stops when its cancel flag trips, without waiting out the timeout.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_running_probe_stops_on_cancel() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let program = dir.path().join("slow-ffmpeg.sh");
        std::fs::write(&program, "#!/bin/sh\nsleep 30\n").unwrap();
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
        let cancel = CancelFlag::default();
        let trip = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            trip.cancel();
        });
        let started = std::time::Instant::now();
        let outcome =
            probe_video_header(Path::new("clip.mp4"), program.to_str().unwrap(), &cancel).await;
        assert_eq!(outcome, Err(RefModProbeError::Canceled));
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "{:?}",
            started.elapsed()
        );
    }
}
