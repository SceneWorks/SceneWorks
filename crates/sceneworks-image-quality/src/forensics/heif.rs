use std::{
    convert::Infallible,
    future::pending,
    io::{self, Write},
    path::Path,
    time::{Duration, Instant},
};

use image::{
    error::{DecodingError, ImageFormatHint, LimitError, LimitErrorKind},
    DynamicImage, ImageError, ImageResult,
};
use sceneworks_core::{
    image_decode::{decode_image_bounded, ImageDecodeLimits},
    media_convert::ImageKind,
    media_process::{ffmpeg_execution_timeout, ffmpeg_program, run_command, ProcessOutput},
};
use tokio::{io::AsyncReadExt, process::Command};

use super::SOURCE_LIMITS;

// Uncompressed RGB/alpha pixels plus space for PNG scanline filters and chunk framing.
const MAX_PNG_BYTES: usize = SOURCE_LIMITS.max_pixels as usize * 4 + 1024 * 1024;
const MAX_DECODE_TIME: Duration = Duration::from_secs(30);

pub(super) fn decode(bytes: &[u8], kind: ImageKind) -> ImageResult<DynamicImage> {
    let fail = |message: String| {
        ImageError::Decoding(DecodingError::new(
            ImageFormatHint::Name(kind.label().into()),
            message,
        ))
    };
    let size = imagesize::blob_size(bytes).map_err(|error| fail(error.to_string()))?;
    // The header reader may swap axes for a rotation tag. The bounds are identical on both
    // axes and the header's orientation never controls the decoded raster.
    if size.width == 0
        || size.height == 0
        || size.width > SOURCE_LIMITS.max_width as usize
        || size.height > SOURCE_LIMITS.max_height as usize
        || size.width as u64 * size.height as u64 > SOURCE_LIMITS.max_pixels
    {
        return Err(ImageError::Limits(LimitError::from_kind(
            LimitErrorKind::DimensionError,
        )));
    }

    // BMFF can refer back to metadata and item offsets, so give the demuxer a seekable file.
    let mut source = tempfile::NamedTempFile::new()?;
    source.write_all(bytes)?;
    let timeout = ffmpeg_execution_timeout().min(MAX_DECODE_TIME);
    let png = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("forensics-image-decode".into())
            .spawn_scoped(scope, || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|error| error.to_string())?;
                runtime.block_on(decode_raster(source.path(), timeout))
            })
            .map_err(|error| error.to_string())?
            .join()
            .map_err(|_| "image decode thread panicked".to_owned())?
    })
    .map_err(fail)?;
    let (decoded, _) = decode_image_bounded(
        &png,
        ImageDecodeLimits {
            max_bytes: MAX_PNG_BYTES,
            ..SOURCE_LIMITS
        },
    )?;
    Ok(decoded)
}

async fn decode_raster(path: &Path, timeout: Duration) -> Result<Vec<u8>, String> {
    let deadline = Instant::now() + timeout;
    let with_alpha = decode_frame(path, timeout, true).await?;
    let frame = match with_alpha.failure_detail() {
        // FFmpeg exposes a HEIF auxiliary alpha item as a separate video stream. Use the named
        // item when present. Retry on an absent alpha item only, under the original deadline.
        Some(error)
            if error.contains("Stream specifier ':v:m:title:Alpha'")
                && error.contains("matches no streams") =>
        {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err("FFmpeg timed out decoding the image".to_owned());
            }
            decode_frame(path, remaining, false).await?
        }
        _ => with_alpha,
    };
    if let Some(error) = frame.failure_detail() {
        return Err(format!(
            "FFmpeg could not decode the original raster ({error})"
        ));
    }
    Ok(frame.stdout)
}

async fn decode_frame(
    path: &Path,
    timeout: Duration,
    with_alpha: bool,
) -> Result<ProcessOutput<Vec<u8>>, String> {
    let mut command = Command::new(ffmpeg_program("ffmpeg"));
    command
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-max_alloc",
            &SOURCE_LIMITS.max_alloc.to_string(),
            "-protocol_whitelist",
            "file,pipe",
            "-noautorotate",
            "-threads",
            "1",
            "-filter_complex_threads",
            "1",
            "-max_pixels",
            &SOURCE_LIMITS.max_pixels.to_string(),
            "-f",
            "mov",
            "-enable_drefs",
            "0",
            "-i",
        ])
        .arg(path);
    if with_alpha {
        command.args([
            "-filter_complex",
            "[0:v:disp:default][0:v:m:title:Alpha]alphamerge[out]",
            "-map",
            "[out]",
        ]);
    } else {
        command.args(["-map", "0:v:disp:default"]);
    }
    command.args([
        "-frames:v",
        "1",
        "-c:v",
        "png",
        "-threads",
        "1",
        "-pix_fmt",
        "rgba",
        "-compression_level",
        "0",
        "-f",
        "image2pipe",
        "pipe:1",
    ]);
    run_command(
        command,
        None,
        timeout,
        pending::<Infallible>(),
        |stdout| async move {
            let mut png = Vec::new();
            stdout
                .take(MAX_PNG_BYTES as u64 + 1)
                .read_to_end(&mut png)
                .await?;
            if png.len() > MAX_PNG_BYTES {
                return Err(io::Error::other(
                    "decoded frame exceeds its output byte limit",
                ));
            }
            Ok(png)
        },
    )
    .await
    .map_err(|error| format!("FFmpeg could not read the original image ({error})"))
}
