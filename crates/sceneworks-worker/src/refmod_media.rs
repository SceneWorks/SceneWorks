//! Decoding RefMod sources for an extraction (SW-6057).
//!
//! Every decode here is bounded by the probe the engine plan was checked against
//! ([`sceneworks_core::refmod::probe`]): a still is decoded at its stored size and, for a folder
//! file, downscaled to its planned size; an animated GIF keeps only its planned frames; a video is
//! decoded through the shared ffmpeg runner (heartbeat + cooperative cancel) straight to its planned
//! frame indices and size, so a long or large clip is never materialized at full length or full
//! resolution. Upstream's loaders resample stills with Lanczos and video frames bilinearly; this
//! does the same. Masks decode to weights in `0..=1`: the alpha channel when the image has
//! transparency (a cut-out), else its luma (white keeps, black suppresses).
//!
//! SW-6062: every file is decoded from the very bytes whose digest the job recorded. A still, a GIF
//! or a mask is read once, hashed and decoded from that buffer; a video is copied once into the
//! decode's work directory while it is hashed, and ffmpeg decodes the copy. A file that changed
//! after it was fingerprinted is refused, so the provenance digests always describe the content
//! that was encoded.

use crate::media_jobs::{run_ffmpeg, FfmpegContext};
use crate::{ApiClient, Settings, WorkerError, WorkerResult};
use gen_core::refmod::{RefModMask, RefModMaskInput, RefModMediaKind, RefModSource};
use sceneworks_core::refmod::{
    RefModDecodedMedia, RefModExtractMaskImage, RefModExtractRequest, RefModExtractSource,
    RefModMaskSpec, RefModSourceFormat,
};
use std::path::{Path, PathBuf};

/// Decode every source and mask of `request`, in order. While any decode is running, keep the
/// job heart-beating and poll cancellation. A batch settles cancellation after releasing its
/// extractor and recording its items (SW-6061); a single job settles it here.
pub(crate) async fn decode_refmod_media(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    cancel_message: &str,
    settle_cancel: bool,
    request: &RefModExtractRequest,
) -> WorkerResult<RefModDecodedMedia> {
    decode_refmod_media_with(
        api,
        settings,
        job_id,
        cancel_message,
        settle_cancel,
        request,
        decode_image_source_with_cancel,
    )
    .await
}

pub(crate) async fn decode_refmod_media_with(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    cancel_message: &str,
    settle_cancel: bool,
    request: &RefModExtractRequest,
    decode_image: impl Fn(&RefModExtractSource, &gen_core::CancelFlag, &str) -> WorkerResult<RefModSource>
        + Clone
        + Send
        + 'static,
) -> WorkerResult<RefModDecodedMedia> {
    let watch = crate::refmod_jobs::watch_job_cancel(api, settings, job_id);
    let check_cancel = async || {
        check_decode_cancel(&watch.flag, cancel_message)?;
        if crate::cancel_requested_peek(api, job_id).await {
            watch.flag.cancel();
        }
        check_decode_cancel(&watch.flag, cancel_message)
    };
    let result = async {
        let mut sources = Vec::with_capacity(request.sources.len());
        for (index, source) in request.sources.iter().enumerate() {
            check_cancel().await?;
            let decoded = match source.format {
                RefModSourceFormat::Video => {
                    let context = FfmpegContext::new(api, settings, job_id, cancel_message)
                        .leaving_cancel_to_caller();
                    decode_video(source, index, job_id, &watch.flag, cancel_message, context)
                        .await?
                }
                _ => {
                    let source = source.clone();
                    let flag = watch.flag.clone();
                    let message = cancel_message.to_owned();
                    let decode = decode_image.clone();
                    crate::load_progress::spawn_blocking(move || decode(&source, &flag, &message))
                        .await
                        .map_err(|error| crate::task_join_error("refmod source decode", error))??
                }
            };
            sources.push(decoded);
        }
        check_cancel().await?;
        let mask = match &request.mask {
            None => None,
            Some(mask) => {
                let spec = mask.spec.clone();
                let images = mask.images.clone();
                let flag = watch.flag.clone();
                let message = cancel_message.to_owned();
                Some(
                    crate::load_progress::spawn_blocking(move || {
                        decode_masks(&spec, &images, &flag, &message)
                    })
                    .await
                    .map_err(|error| crate::task_join_error("refmod mask decode", error))??,
                )
            }
        };
        check_cancel().await?;
        Ok(RefModDecodedMedia { sources, mask })
    }
    .await;
    drop(watch);
    if let Err(WorkerError::Canceled(message)) = &result {
        if settle_cancel {
            crate::mark_job_canceled(api, job_id, message).await?;
        }
    }
    result
}

fn check_decode_cancel(cancel: &gen_core::CancelFlag, message: &str) -> WorkerResult<()> {
    if cancel.is_cancelled() {
        Err(WorkerError::Canceled(message.to_owned()))
    } else {
        Ok(())
    }
}

/// The refusal for a file whose bytes no longer have the digest the job recorded.
fn changed_since_fingerprint(label: &str, expected: &str, actual: &str) -> WorkerError {
    WorkerError::InvalidPayload(format!(
        "RefMod source {label} changed after it was fingerprinted (recorded {expected}, now \
         {actual}); nothing was encoded from it. Create the RefMod again from the current file."
    ))
}

/// Read `path` once and prove the bytes are the ones the job fingerprinted.
pub(crate) fn read_fingerprinted(
    path: &Path,
    expected: &str,
    label: &str,
) -> WorkerResult<Vec<u8>> {
    let bytes = std::fs::read(path)?;
    let actual = sceneworks_core::hashing::sha256_bytes(&bytes);
    if !actual.eq_ignore_ascii_case(expected) {
        return Err(changed_since_fingerprint(label, expected, &actual));
    }
    Ok(bytes)
}

/// Room the copy leaves free on its volume beyond its own size (the decoded frames land beside it).
const COPY_FREE_SPACE_MARGIN: u64 = 256 * 1024 * 1024;

/// Copy `source` to `copy` in one streamed pass, hashing the bytes as they are written, and prove
/// they are the ones the job fingerprinted. The decode then reads only the copy. The copy is
/// refused up front when its volume cannot hold it, and stops (removing the partial copy) at the
/// first chunk after `is_canceled` turns true.
pub(crate) fn copy_fingerprinted(
    source: &Path,
    copy: &Path,
    expected: &str,
    label: &str,
    is_canceled: &dyn Fn() -> bool,
    cancel_message: &str,
) -> WorkerResult<()> {
    copy_media_fingerprinted(
        source,
        copy,
        expected,
        &format!("RefMod source {label}"),
        is_canceled,
        cancel_message,
    )
}

/// Copy media to private scratch while proving its frozen digest before any decode.
pub(crate) fn copy_media_fingerprinted(
    source: &Path,
    copy: &Path,
    expected: &str,
    label: &str,
    is_canceled: &dyn Fn() -> bool,
    cancel_message: &str,
) -> WorkerResult<()> {
    use sha2::Digest as _;
    use std::io::{Read, Write};
    let mut reader = std::fs::File::open(source)?;
    let size = reader.metadata()?.len();
    if let Some(dir) = copy.parent() {
        let free = sceneworks_core::disk::disk_free_bytes(dir)?;
        if free < size.saturating_add(COPY_FREE_SPACE_MARGIN) {
            return Err(WorkerError::InvalidPayload(format!(
                "{label} needs {} free in {} to be decoded (a {} copy plus room for \
                 its frames), but only {} is free. Free space on that volume and try again.",
                sceneworks_core::display_util::format_bytes(
                    size.saturating_add(COPY_FREE_SPACE_MARGIN)
                ),
                dir.display(),
                sceneworks_core::display_util::format_bytes(size),
                sceneworks_core::display_util::format_bytes(free),
            )));
        }
    }
    let mut writer = std::io::BufWriter::new(std::fs::File::create(copy)?);
    let mut digest = sha2::Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        if is_canceled() {
            drop(writer);
            let _ = std::fs::remove_file(copy);
            return Err(WorkerError::Canceled(cancel_message.to_owned()));
        }
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
        writer.write_all(&buffer[..read])?;
    }
    writer.flush()?;
    let actual = sceneworks_core::hashing::hex(&digest.finalize());
    if !actual.eq_ignore_ascii_case(expected) {
        let _ = std::fs::remove_file(copy);
        return Err(WorkerError::InvalidPayload(format!(
            "{label} changed after it was fingerprinted (recorded {expected}, now {actual}). Restore the source or recreate it from the current file."
        )));
    }
    Ok(())
}

fn decode_failure(source: &RefModExtractSource, detail: impl std::fmt::Display) -> WorkerError {
    WorkerError::InvalidPayload(format!(
        "RefMod source {} could not be decoded: {detail}",
        source.label
    ))
}

fn rgb_image(rgb: image::RgbImage) -> gen_core::Image {
    gen_core::Image {
        width: rgb.width(),
        height: rgb.height(),
        pixels: rgb.into_raw(),
    }
}

/// Resize to the planned decode size when it differs, with upstream's own still resampler: PIL's
/// Lanczos, bit for bit. The H3 video VAE turns another Lanczos's one-level pixel differences into
/// a 4% latent difference (SW-6062).
pub(crate) fn to_decode_size(
    source: &RefModExtractSource,
    rgb: image::RgbImage,
) -> WorkerResult<gen_core::Image> {
    let (width, height) = (source.probe.decode_width, source.probe.decode_height);
    if (rgb.width(), rgb.height()) == (width, height) {
        return Ok(rgb_image(rgb));
    }
    let pixels = gen_core::imageops::resize_lanczos_u8(
        rgb.as_raw(),
        rgb.height() as usize,
        rgb.width() as usize,
        height as usize,
        width as usize,
    )
    .map_err(|error| decode_failure(source, error))?;
    Ok(gen_core::Image {
        width,
        height,
        // Integer-valued in 0..=255 by construction.
        pixels: pixels.into_iter().map(|value| value as u8).collect(),
    })
}

/// A still, or an animated GIF's planned frames.
#[cfg(test)]
pub(crate) fn decode_image_source(source: &RefModExtractSource) -> WorkerResult<RefModSource> {
    decode_image_source_with_cancel(
        source,
        &gen_core::CancelFlag::new(),
        "RefMod decode canceled.",
    )
}

fn decode_image_source_with_cancel(
    source: &RefModExtractSource,
    cancel: &gen_core::CancelFlag,
    message: &str,
) -> WorkerResult<RefModSource> {
    check_decode_cancel(cancel, message)?;
    let probe = &source.probe;
    let bytes = read_fingerprinted(&source.path, &source.sha256, &source.label)?;
    check_decode_cancel(cancel, message)?;
    if source.format == RefModSourceFormat::Gif && probe.info.kind == RefModMediaKind::Video {
        return decode_gif_frames(source, bytes, cancel, message);
    }
    let decoded = crate::image_decode::decode_image_bytes_any(&bytes)
        .map_err(|error| decode_failure(source, error))?;
    if (decoded.width(), decoded.height()) != (probe.original.width, probe.original.height) {
        return Err(decode_failure(
            source,
            format!(
                "it is {}x{} but was planned as {}x{} — the file changed after the job was queued",
                decoded.width(),
                decoded.height(),
                probe.original.width,
                probe.original.height
            ),
        ));
    }
    check_decode_cancel(cancel, message)?;
    let image = to_decode_size(source, decoded.to_rgb8())?;
    check_decode_cancel(cancel, message)?;
    Ok(RefModSource::image(&source.label, image))
}

fn decode_gif_frames(
    source: &RefModExtractSource,
    bytes: Vec<u8>,
    cancel: &gen_core::CancelFlag,
    message: &str,
) -> WorkerResult<RefModSource> {
    use image::AnimationDecoder;
    let probe = &source.probe;
    let decoder = image::codecs::gif::GifDecoder::new(std::io::Cursor::new(bytes))
        .map_err(|error| decode_failure(source, error))?;
    let mut wanted = probe.frame_indices.iter().copied().peekable();
    let mut frames = Vec::with_capacity(probe.frame_indices.len());
    let mut decoded = decoder.into_frames().enumerate();
    while let Some(&next) = wanted.peek() {
        check_decode_cancel(cancel, message)?;
        let Some((index, frame)) = decoded.next() else {
            break;
        };
        let frame = frame.map_err(|error| decode_failure(source, error))?;
        if index != next {
            continue;
        }
        wanted.next();
        // Upstream `convert("RGB")`: the alpha channel is dropped.
        let rgb = image::DynamicImage::ImageRgba8(frame.into_buffer()).to_rgb8();
        frames.push(to_decode_size(source, rgb)?);
    }
    check_decode_cancel(cancel, message)?;
    if frames.is_empty() {
        return Err(decode_failure(source, "the GIF produced no frames"));
    }
    Ok(RefModSource::video(
        &source.label,
        frames,
        probed_fps(source),
    ))
}

/// The ffmpeg `-vf` chain that keeps exactly the planned frames at the planned size.
///
/// The planned indices are `folder_video_frame_indices(total, kept)`:
/// `round_half_even(k · step)` for `step = (total − 1) / (kept − 1)`, of the exact (packet-counted)
/// total. With `step ≥ 1` the only candidate `k` for a source frame `n` is `round(n / step)`, so
/// `select` keeps frame `n` iff `round_half_even(round(n / step) · step) = n` — one forward pass,
/// no per-index list on the command line. ffmpeg's `round` rounds halves away from zero, so the
/// half-even rounding is spelled out: at an exact `.5`, `floor(v) + mod(floor(v), 2)` is the even
/// neighbour. `step` is written in Rust's shortest round-trip form, so ffmpeg multiplies the same
/// double the plan did. `-frames:v` caps the output at the planned count.
///
/// The scale is a deliberate difference from upstream, whose OpenCV bilinear samples two pixels and
/// aliases when it shrinks: ffmpeg's bilinear widens its filter, so a downscaled clip is smoother
/// than upstream's. A clip already within `maxEdge` is decoded unscaled and is the same either way.
pub(crate) fn video_decode_filter(total: usize, kept: usize, width: u32, height: u32) -> String {
    let scale = format!("scale={width}:{height}:flags=bilinear,format=rgb24");
    if kept >= total || kept < 2 {
        return scale;
    }
    let step = (total - 1) as f64 / (kept - 1) as f64;
    let v = format!("(round(n/{step:?})*{step:?})");
    format!(
        "select=eq(n\\,if(eq({v}-floor({v})\\,0.5)\\,floor({v})+mod(floor({v})\\,2)\\,round({v}))),\
         {scale}"
    )
}

async fn decode_video(
    source: &RefModExtractSource,
    index: usize,
    job_id: &str,
    cancel: &gen_core::CancelFlag,
    cancel_message: &str,
    context: FfmpegContext<'_>,
) -> WorkerResult<RefModSource> {
    let probe = &source.probe;
    // A fresh directory of this decode's own (and only this user's): two workers on one job, such as a
    // stale one and its replacement, never delete each other's copy. Removed on every path below, and
    // on drop should the decode itself be dropped.
    let work_guard = tempfile::Builder::new()
        .prefix(&format!(
            "sw-refmod-src-{}-{index}-",
            crate::paths::safe_download_dir(job_id)
        ))
        .tempdir()?;
    let work_dir = work_guard.path().to_path_buf();
    // ffmpeg decodes a copy taken while hashing, never the live file.
    let input = work_dir.join(format!(
        "source.{}",
        source
            .path
            .extension()
            .and_then(|extension| extension.to_str())
            .filter(|extension| extension.chars().all(|c| c.is_ascii_alphanumeric()))
            .unwrap_or("bin")
    ));
    let copied = crate::load_progress::spawn_blocking({
        let (path, input, sha, label, cancel, message) = (
            source.path.clone(),
            input.clone(),
            source.sha256.clone(),
            source.label.clone(),
            cancel.clone(),
            cancel_message.to_owned(),
        );
        move || {
            copy_fingerprinted(
                &path,
                &input,
                &sha,
                &label,
                &|| cancel.is_cancelled(),
                &message,
            )
        }
    })
    .await
    .map_err(|error| crate::task_join_error("refmod source copy", error))
    .and_then(|copied| copied);
    if let Err(error) = copied {
        let _ = tokio::fs::remove_dir_all(&work_dir).await;
        return Err(error);
    }
    let kept = probe.frame_indices.len();
    let args = vec![
        "ffmpeg".to_owned(),
        "-nostdin".to_owned(),
        "-y".to_owned(),
        "-i".to_owned(),
        input.display().to_string(),
        "-map".to_owned(),
        "0:v:0".to_owned(),
        "-vf".to_owned(),
        video_decode_filter(
            probe.original.frames,
            kept,
            probe.decode_width,
            probe.decode_height,
        ),
        "-fps_mode".to_owned(),
        "passthrough".to_owned(),
        "-frames:v".to_owned(),
        kept.to_string(),
        "-start_number".to_owned(),
        "0".to_owned(),
        work_dir.join("f_%05d.png").display().to_string(),
    ];
    let decoded = match run_ffmpeg(args, Some(context)).await {
        Ok(()) => {
            let dir = work_dir.clone();
            let source = source.clone();
            crate::load_progress::spawn_blocking(move || load_video_frames(&source, &dir))
                .await
                .map_err(|error| crate::task_join_error("refmod frame load", error))
                .and_then(|frames| frames)
        }
        Err(WorkerError::Canceled(message)) => Err(WorkerError::Canceled(message)),
        Err(error) => Err(decode_failure(source, error)),
    };
    let _ = tokio::fs::remove_dir_all(&work_dir).await;
    decoded
}

fn load_video_frames(source: &RefModExtractSource, dir: &Path) -> WorkerResult<RefModSource> {
    let probe = &source.probe;
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("png"))
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("f_"))
        })
        .collect();
    // `%05d` makes the lexical order the frame order.
    paths.sort();
    if paths.is_empty() {
        return Err(decode_failure(
            source,
            "the video produced no decodable frames",
        ));
    }
    let frames = paths
        .iter()
        .map(|path| {
            let rgb = crate::image_decode::decode_image_any(path)
                .map_err(|error| decode_failure(source, error))?
                .to_rgb8();
            if (rgb.width(), rgb.height()) != (probe.decode_width, probe.decode_height) {
                return Err(decode_failure(
                    source,
                    format!(
                        "a frame decoded at {}x{}, not the planned {}x{}",
                        rgb.width(),
                        rgb.height(),
                        probe.decode_width,
                        probe.decode_height
                    ),
                ));
            }
            Ok(rgb_image(rgb))
        })
        .collect::<WorkerResult<Vec<_>>>()?;
    // Exactly the planned source frames, or the recorded indices would misdescribe the encode.
    if frames.len() != probe.frame_indices.len() {
        return Err(decode_failure(
            source,
            format!(
                "ffmpeg decoded {} frames but {} were planned from its {} counted frames",
                frames.len(),
                probe.frame_indices.len(),
                probe.original.frames
            ),
        ));
    }
    // A one-frame video plans as a still (upstream classifies by frame count), so the kind is
    // always the decoded media's own.
    Ok(RefModSource::video(
        &source.label,
        frames,
        probed_fps(source),
    ))
}

/// The probed frame rate (the probe always reads one for a multi-frame source; the engine only
/// records it).
fn probed_fps(source: &RefModExtractSource) -> f32 {
    source
        .probe
        .original
        .fps
        .filter(|fps| fps.is_finite() && *fps > 0.0)
        .unwrap_or(24.0)
}

/// One mask image as weights: alpha when the image is transparent anywhere, else luma. A source
/// with no mask (`path` absent) gets an all-keep mask, which the engine's blend leaves unchanged.
pub(crate) fn decode_mask(image: &RefModExtractMaskImage) -> WorkerResult<RefModMask> {
    let Some(path) = &image.path else {
        return Ok(RefModMask {
            width: 1,
            height: 1,
            values: vec![1.0],
        });
    };
    let origin = serde_json::to_string(&image.origin).unwrap_or_default();
    let bytes = match &image.sha256 {
        Some(sha256) => read_fingerprinted(path, sha256, &format!("mask {origin}"))?,
        None => std::fs::read(path)?,
    };
    let decoded = crate::image_decode::decode_image_bytes_any(&bytes).map_err(|error| {
        WorkerError::InvalidPayload(format!(
            "RefMod mask ({origin}) could not be decoded: {error}"
        ))
    })?;
    let rgba = decoded.to_rgba8();
    let transparent = decoded.color().has_alpha() && rgba.pixels().any(|pixel| pixel[3] < 255);
    let values = if transparent {
        rgba.pixels()
            .map(|pixel| f32::from(pixel[3]) / 255.0)
            .collect()
    } else {
        decoded
            .to_luma8()
            .pixels()
            .map(|pixel| f32::from(pixel[0]) / 255.0)
            .collect()
    };
    Ok(RefModMask {
        width: rgba.width(),
        height: rgba.height(),
        values,
    })
}

fn decode_masks(
    spec: &RefModMaskSpec,
    images: &[RefModExtractMaskImage],
    cancel: &gen_core::CancelFlag,
    message: &str,
) -> WorkerResult<RefModMaskInput> {
    let masks = images
        .iter()
        .map(|image| {
            check_decode_cancel(cancel, message)?;
            decode_mask(image)
        })
        .collect::<WorkerResult<Vec<_>>>()?;
    check_decode_cancel(cancel, message)?;
    Ok(match spec {
        RefModMaskSpec::Broadcast { .. } => {
            RefModMaskInput::Broadcast(masks.into_iter().next().ok_or_else(|| {
                WorkerError::InvalidPayload("the RefMod mask is missing".to_owned())
            })?)
        }
        RefModMaskSpec::PerSource { .. } | RefModMaskSpec::DatasetSubjectMasks {} => {
            RefModMaskInput::PerSource(masks)
        }
    })
}
