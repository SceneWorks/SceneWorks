//! FFmpeg operations for exact catalog clip ranges, using the scanner's input and
//! clock conventions. All paths are owned staging files, never source paths.

use super::inspect::{media_command, process_error};
use super::{FsPath, VideoFormat, VideoShot};
use sceneworks_core::media_process::{discard_stdout, run_command};
use std::{io, time::Duration};
use tokio_util::sync::CancellationToken;

const CLIP_TIMEOUT: Duration = Duration::from_secs(5 * 60);

async fn cancelled(token: &CancellationToken) -> io::Error {
    token.cancelled().await;
    io::ErrorKind::Interrupted.into()
}

fn seconds(microseconds: u64) -> String {
    format!(
        "{}.{:06}",
        microseconds / 1_000_000,
        microseconds % 1_000_000
    )
}

fn audio_trim(shot: VideoShot) -> String {
    format!(
        "atrim=start={}:end={}",
        seconds(shot.start_us),
        seconds(shot.end_us)
    )
}

pub(super) async fn audio_present(
    input: &FsPath,
    format: VideoFormat,
    shot: VideoShot,
    token: &CancellationToken,
) -> io::Result<bool> {
    let mut command = media_command(input, format.demuxer);
    command.args([
        "-map",
        "0:a:0?",
        "-vn",
        "-sn",
        "-dn",
        "-af",
        &audio_trim(shot),
        "-c:a",
        "pcm_s16le",
        "-f",
        "s16le",
        "pipe:1",
    ]);
    let output = run_command(
        command,
        None,
        CLIP_TIMEOUT,
        cancelled(token),
        |mut pipe| async move { tokio::io::copy(&mut pipe, &mut tokio::io::sink()).await },
    )
    .await
    .map_err(process_error)?;
    if output.status.success()
        || String::from_utf8_lossy(&output.stderr).contains("does not contain any stream")
    {
        return Ok(output.stdout > 0);
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "Could not read the clip's audio stream",
    ))
}

pub(super) async fn sample_frames(
    input: &FsPath,
    format: VideoFormat,
    frames: &[usize],
    destination: &FsPath,
    token: &CancellationToken,
) -> io::Result<()> {
    let selected = frames
        .iter()
        .map(|frame| format!("eq(n\\,{frame})"))
        .collect::<Vec<_>>()
        .join("+");
    let filter = format!(
        "select={selected},scale=512:512:force_original_aspect_ratio=decrease:force_divisible_by=2"
    );
    let mut command = media_command(input, format.demuxer);
    command
        .args([
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-fps_mode",
            "passthrough",
            "-vf",
            &filter,
            "-frames:v",
            &frames.len().to_string(),
            "-q:v",
            "4",
            "-threads",
            "1",
            "-f",
            "image2",
            "-start_number",
            "0",
        ])
        .arg(destination.join("%02d.jpg"));
    let result = run_command(
        command,
        None,
        CLIP_TIMEOUT,
        cancelled(token),
        discard_stdout,
    )
    .await
    .map_err(process_error)?;
    if result.status.success()
        && (0..frames.len()).all(|i| destination.join(format!("{i:02}.jpg")).is_file())
    {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "Could not read all of the requested shot frames",
    ))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Geometry {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
}

impl Geometry {
    pub(super) fn duration_us(self) -> u64 {
        // Round to the catalog's microsecond timestamp representation.
        (u64::from(self.frames) * 1_000_000 + u64::from(self.fps) / 2) / u64::from(self.fps)
    }
}

pub(super) async fn encode(
    input: &FsPath,
    format: VideoFormat,
    shot: VideoShot,
    geometry: Geometry,
    audio: bool,
    output: &FsPath,
    token: &CancellationToken,
) -> io::Result<()> {
    super::check_cancelled(token)?;
    let mut command = media_command(input, format.demuxer);
    // Trim by exact presentation index before resampling. fps has no access to
    // adjacent shots. A final frame held within its source span can be resampled
    // like any other VFR interval. The caller proves the selected duration fits.
    let filter = format!(
        "trim=start_frame={}:end_frame={},setpts=PTS-STARTPTS,fps={}:start_time=0,         scale={}:{}:force_original_aspect_ratio=decrease:force_divisible_by=2,         pad={}:{}:(ow-iw)/2:(oh-ih)/2,setsar=1",
        shot.start_frame, shot.end_frame, geometry.fps,
        geometry.width, geometry.height, geometry.width, geometry.height,
    );
    let length = seconds(geometry.duration_us());
    command.args([
        "-map",
        "0:v:0",
        "-sn",
        "-dn",
        "-vf",
        &filter,
        "-frames:v",
        &geometry.frames.to_string(),
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
    ]);
    if audio {
        // Retain the original audio offset. Fill only gaps inside a verified source
        // stream; clips without actual overlapping audio never enter this branch.
        let filter = format!(
            "{},asetpts=PTS-{}/TB,aresample=16000:async=1:first_pts=0,apad,atrim=duration={length}",
            audio_trim(shot),
            seconds(shot.start_us)
        );
        command.args([
            "-map", "0:a:0", "-af", &filter, "-c:a", "aac", "-ac", "2", "-ar", "16000",
        ]);
    } else {
        command.arg("-an");
    }
    command
        .args([
            "-t",
            &length,
            "-movflags",
            "+faststart",
            "-map_metadata",
            "-1",
            "-f",
            "mp4",
        ])
        .arg(output);
    let result = run_command(
        command,
        None,
        CLIP_TIMEOUT,
        cancelled(token),
        discard_stdout,
    )
    .await
    .map_err(process_error)?;
    if let Some(detail) = result.failure_detail() {
        tracing::warn!(%detail, "catalog clip encoding failed");
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Could not encode the checked clip",
        ));
    }
    verify(output, geometry, audio, token).await
}

async fn verify(
    path: &FsPath,
    geometry: Geometry,
    has_audio: bool,
    token: &CancellationToken,
) -> io::Result<()> {
    // framemd5 produces one small line per decoded video frame, with actual
    // decoded dimensions and a rational timebase. Limit hostile/unexpected output.
    let mut command = media_command(path, "mov");
    command.args([
        "-map",
        "0:v:0",
        "-an",
        "-fps_mode",
        "passthrough",
        "-threads",
        "1",
        "-f",
        "framemd5",
        "pipe:1",
    ]);
    let result = run_command(
        command,
        None,
        CLIP_TIMEOUT,
        cancelled(token),
        |pipe| async move {
            use tokio::io::AsyncReadExt;
            let mut text = String::new();
            pipe.take(256 * 1024).read_to_string(&mut text).await?;
            Ok(text)
        },
    )
    .await
    .map_err(process_error)?;
    let expected_size = format!("#dimensions 0: {}x{}", geometry.width, geometry.height);
    let expected_fps = format!("#tb 0: 1/{}", geometry.fps);
    let ticks = result.stdout.lines().filter(|line| !line.starts_with('#'));
    let actual: Vec<_> = ticks
        .filter_map(|line| line.split(',').nth(2)?.trim().parse::<u32>().ok())
        .collect();
    let verified = result.status.success()
        && result.stdout.lines().any(|line| line == expected_size)
        && result.stdout.lines().any(|line| line == expected_fps)
        && actual.into_iter().eq(0..geometry.frames);
    let output_range = VideoShot {
        start_frame: 0,
        end_frame: geometry.frames as usize,
        start_us: 0,
        end_us: geometry.duration_us(),
        frame_count: geometry.frames as usize,
        duration_us: geometry.duration_us(),
        manual: false,
    };
    if !verified
        || audio_present(
            path,
            VideoFormat {
                demuxer: "mov",
                mime: "video/mp4",
            },
            output_range,
            token,
        )
        .await?
            != has_audio
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Encoded clip did not match its confirmed video and audio profile",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn local_video_encoding_cancellation_never_creates_a_clip() {
        let scratch = tempfile::tempdir().unwrap();
        let output = scratch.path().join("output.mp4");
        let token = CancellationToken::new();
        token.cancel();
        let error = encode(
            &scratch.path().join("not-opened.mp4"),
            VideoFormat {
                demuxer: "mov",
                mime: "video/mp4",
            },
            VideoShot {
                start_frame: 0,
                end_frame: 9,
                start_us: 0,
                end_us: 375_000,
                frame_count: 9,
                duration_us: 375_000,
                manual: false,
            },
            Geometry {
                width: 512,
                height: 512,
                frames: 9,
                fps: 24,
            },
            true,
            &output,
            &token,
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        assert!(!output.exists());
    }
}
