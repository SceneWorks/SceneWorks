use std::{
    convert::Infallible,
    fs::File,
    future::pending,
    io::{BufReader, Write},
    path::Path,
    time::{Duration, Instant},
};

use image::{
    error::{DecodingError, ImageFormatHint, LimitError, LimitErrorKind},
    DynamicImage, ImageError, ImageFormat, ImageResult,
};
use sceneworks_core::{
    media_convert::ImageKind,
    media_process::{
        discard_stdout, ffmpeg_execution_timeout, ffmpeg_program, run_command, ProcessOutput,
    },
};
use tokio::process::Command;

use super::{
    decode_native,
    heif_grid::{self, Layout},
    source_file::SourceFile,
    SOURCE_LIMITS,
};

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
    let layout = heif_grid::inspect(bytes).map_err(|error| fail(error.to_owned()))?;
    if !matches!(layout, Layout::Grid(_)) {
        let size = imagesize::blob_size(bytes).map_err(|error| fail(error.to_string()))?;
        // The header reader can swap axes for a rotation tag. Identical bounds on both axes
        // let us validate the header without letting the tag control the decoded raster.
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
    }

    // BMFF can refer back to metadata and item offsets, so give the demuxer a seekable file.
    let mut source = tempfile::NamedTempFile::new()?;
    source.write_all(bytes)?;
    let timeout = ffmpeg_execution_timeout().min(MAX_DECODE_TIME);
    let output_dir = tempfile::tempdir()?;
    let png = output_dir.path().join("image.png");
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("forensics-image-decode".into())
            .spawn_scoped(scope, || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|error| error.to_string())?;
                runtime.block_on(decode_raster(
                    source.path(),
                    &png,
                    timeout,
                    &layout,
                    kind,
                    bytes,
                ))
            })
            .map_err(|error| error.to_string())?
            .join()
            .map_err(|_| "image decode thread panicked".to_owned())?
    })
    .map_err(fail)?;
    let png = SourceFile::new(File::open(png)?, MAX_PNG_BYTES)?;
    let decoded = decode_native(BufReader::new(png), ImageFormat::Png)?;
    if matches!(&layout, Layout::Grid(grid) if grid.dimensions() != (decoded.width(), decoded.height()))
    {
        return Err(fail(
            "FFmpeg raster dimensions disagree with the primary grid".to_owned(),
        ));
    }
    Ok(decoded)
}

enum FrameMap<'a> {
    Stream(String),
    Filter(String),
    Grid {
        plan: &'a heif_grid::GridPlan,
        script: &'a Path,
    },
    SeparatedAvifAlpha {
        primary: u32,
        path: &'a Path,
    },
}

async fn decode_raster(
    path: &Path,
    output: &Path,
    timeout: Duration,
    layout: &Layout,
    kind: ImageKind,
    bytes: &[u8],
) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    let (primary, alpha) = match layout {
        Layout::Grid(plan) => {
            // Large grids can exceed Windows' command-line length. Pass the generated graph via
            // a private file while keeping every stream selector and dimension numeric.
            let mut script = tempfile::NamedTempFile::new().map_err(|error| error.to_string())?;
            script
                .write_all(plan.filter().as_bytes())
                .map_err(|error| error.to_string())?;
            let map = FrameMap::Grid {
                plan,
                script: script.path(),
            };
            return finished_frame(decode_frame(path, output, timeout, map).await?);
        }
        Layout::Unspecified => {
            let map = FrameMap::Stream("0:v:disp:default".into());
            return finished_frame(decode_frame(path, output, timeout, map).await?);
        }
        Layout::Single { primary, alpha } => (*primary, *alpha),
    };
    let Some(alpha) = alpha else {
        let map = FrameMap::Stream(format!("0:i:{primary}"));
        return finished_frame(decode_frame(path, output, timeout, map).await?);
    };
    let map = FrameMap::Filter(format!("[0:i:{primary}][0:i:{alpha}]alphamerge[out]"));
    let frame = decode_frame(path, output, timeout, map).await?;
    if kind == ImageKind::Avif
        && frame.failure_detail().is_some_and(|error| {
            error.contains(&format!("Stream specifier ':i:{alpha}'"))
                && error.contains("matches no streams")
        })
    {
        // Older FFmpeg MOV demuxers expose the primary item but hide the associated AV1 alpha
        // item. Decode its own bitstream as a second input, retaining the original deadline.
        let payload = heif_grid::avif_alpha_payload(bytes, alpha)?;
        let mut alpha_file = tempfile::NamedTempFile::new().map_err(|error| error.to_string())?;
        alpha_file
            .write_all(payload)
            .map_err(|error| error.to_string())?;
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err("FFmpeg timed out decoding the image".to_owned());
        }
        let map = FrameMap::SeparatedAvifAlpha {
            primary,
            path: alpha_file.path(),
        };
        return finished_frame(decode_frame(path, output, remaining, map).await?);
    }
    finished_frame(frame)
}

fn finished_frame(frame: ProcessOutput<()>) -> Result<(), String> {
    if let Some(error) = frame.failure_detail() {
        return Err(format!(
            "FFmpeg could not decode the original raster ({error})"
        ));
    }
    Ok(())
}

async fn decode_frame(
    path: &Path,
    output: &Path,
    timeout: Duration,
    map: FrameMap<'_>,
) -> Result<ProcessOutput<()>, String> {
    let max_pixels = match map {
        FrameMap::Grid { plan, .. } => plan.max_tile_pixels(),
        _ => SOURCE_LIMITS.max_pixels,
    };
    let mut command = Command::new(ffmpeg_program("ffmpeg"));
    command.args([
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
        &max_pixels.to_string(),
        "-f",
        "mov",
        "-enable_drefs",
        "0",
        "-max_streams",
        "512",
    ]);
    if let FrameMap::Grid { plan, .. } = &map {
        for (item, pixels) in plan.item_limits() {
            command.args([format!("-max_pixels:i:{item}"), pixels.to_string()]);
        }
    }
    command.arg("-i").arg(path);
    match map {
        FrameMap::Stream(stream) => {
            command.args(["-map", &stream]);
        }
        FrameMap::Filter(graph) => {
            command.args(["-filter_complex", &graph, "-map", "[out]"]);
        }
        FrameMap::Grid { script, .. } => {
            command
                .arg("-/filter_complex")
                .arg(script)
                .args(["-map", "[out]"]);
        }
        FrameMap::SeparatedAvifAlpha { primary, path } => {
            command
                .args([
                    "-noautorotate",
                    "-threads",
                    "1",
                    "-max_pixels",
                    &max_pixels.to_string(),
                    "-protocol_whitelist",
                    "file,pipe",
                    "-f",
                    "obu",
                    "-i",
                ])
                .arg(path)
                .args([
                    "-filter_complex",
                    &format!("[0:i:{primary}][1:v:0]alphamerge[out]"),
                    "-map",
                    "[out]",
                ]);
        }
    }
    // Write the bounded interchange file directly to disk. A full 8K RGBA PNG would otherwise
    // coexist with its decoded raster in the worker, even without considering the original.
    command
        .args([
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
            "-fs",
            &MAX_PNG_BYTES.to_string(),
            "-update",
            "1",
            "-f",
            "image2",
        ])
        .arg(output);
    run_command(
        command,
        None,
        timeout,
        pending::<Infallible>(),
        discard_stdout,
    )
    .await
    .map_err(|error| format!("FFmpeg could not read the original image ({error})"))
}
