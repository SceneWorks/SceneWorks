//! FFmpeg inspection of one staged local source. No clip is rendered here.

use std::future::Future;
use std::io;
use std::path::Path;
use std::time::Duration;

use sceneworks_core::media_process::{
    discard_stdout, ffmpeg_program, run_command, run_command_with_stderr,
};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::process::{ChildStderr, Command};

pub(super) const MAX_FRAMES: usize = 350_000;
const MAX_SHOTS: usize = 2_000;
pub(super) const MAX_DIAGNOSTIC_LINE: u64 = 32 * 1024;
const INSPECTION_TIMEOUT: Duration = Duration::from_secs(20 * 60);
const FRAME_TIMEOUT: Duration = Duration::from_secs(120);
const JPEG_EDGE: &str = "scale=w='min(iw,256)':h=-2";

pub(super) struct Inspection {
    pub timeline: Vec<u64>,
    pub cuts: Vec<usize>,
}

#[derive(Default)]
struct TimelineReader {
    time_base: Option<(i64, i64)>,
    frame_rate: Option<(i64, i64)>,
    last_pts: Option<i64>,
    frames: Vec<u64>,
    cuts: Vec<u64>,
    last_duration: Option<i64>,
}

impl TimelineReader {
    fn consume(&mut self, line: &str) -> io::Result<()> {
        let source = line.contains("[Parsed_showinfo_0 ");
        let selected = line.contains("[Parsed_showinfo_3 ");
        if source && line.contains("config in time_base:") {
            self.time_base = rational_field(line, "time_base:");
            self.frame_rate = rational_field(line, "frame_rate:");
            return Ok(());
        }
        if !(source || selected) || !line.contains(" n:") {
            return Ok(());
        }
        let pts: i64 = number_field(line, " pts:").ok_or_else(invalid_timestamps)?;
        // FFmpeg normalizes the container clock, not each stream independently.
        // A positive first video PTS is real when audio leads the picture.
        let time = self.to_micros(pts)?;
        if source {
            if self.frames.len() == MAX_FRAMES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Video exceeds this catalog's frame limit",
                ));
            }
            if self.frames.last().is_some_and(|previous| time <= *previous) {
                return Err(invalid_timestamps());
            }
            self.frames.push(time);
            self.last_pts = Some(pts);
            self.last_duration = number_field(line, " duration:").filter(|duration| *duration > 0);
        } else {
            if self.cuts.len() == MAX_SHOTS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Video exceeds this catalog's detected shot limit",
                ));
            }
            self.cuts.push(time);
        }
        Ok(())
    }

    fn to_micros(&self, ticks: i64) -> io::Result<u64> {
        let (num, den) = self.time_base.ok_or_else(invalid_timestamps)?;
        timestamp_us(ticks, num, den)
    }

    fn finish(mut self) -> io::Result<Inspection> {
        let last = *self.frames.last().ok_or_else(invalid_timestamps)?;
        let duration = match self.last_duration {
            Some(duration) => self.to_micros(duration)?,
            None => match self.frames.as_slice() {
                [.., penultimate, last] => {
                    let trailing_duration = last - penultimate;
                    if !self
                        .frames
                        .windows(2)
                        .all(|pair| (pair[1] - pair[0]).abs_diff(trailing_duration) <= 1)
                    {
                        return Err(invalid_timestamps());
                    }
                    trailing_duration
                }
                [_] => {
                    let (num, den) = self.frame_rate.ok_or_else(invalid_timestamps)?;
                    u64::try_from(i128::from(den) * 1_000_000 / i128::from(num))
                        .map_err(|_| invalid_timestamps())?
                }
                [] => return Err(invalid_timestamps()),
            },
        };
        if duration == 0 || self.cuts.first() != self.frames.first() {
            return Err(invalid_timestamps());
        }
        let cuts = self
            .cuts
            .iter()
            .map(|time| {
                self.frames
                    .binary_search(time)
                    .map_err(|_| invalid_timestamps())
            })
            .collect::<io::Result<Vec<_>>>()?;
        let end = match (self.last_pts, self.last_duration) {
            (Some(last_pts), Some(duration)) => self.to_micros(
                last_pts
                    .checked_add(duration)
                    .ok_or_else(invalid_timestamps)?,
            )?,
            _ => last.checked_add(duration).ok_or_else(invalid_timestamps)?,
        };
        self.frames.push(end);
        Ok(Inspection {
            timeline: self.frames,
            cuts,
        })
    }
}

pub(super) fn timestamp_us(ticks: i64, num: i64, den: i64) -> io::Result<u64> {
    if ticks < 0 {
        return Err(invalid_timestamps());
    }
    let scaled = i128::from(ticks)
        .checked_mul(i128::from(num))
        .and_then(|product| product.checked_mul(1_000_000))
        .and_then(|product| product.checked_add(i128::from(den / 2)))
        .ok_or_else(invalid_timestamps)?;
    let time = u64::try_from(scaled / i128::from(den)).map_err(|_| invalid_timestamps())?;
    // Catalog times are also browser-facing JSON integers.
    (time < (1_u64 << 53))
        .then_some(time)
        .ok_or_else(invalid_timestamps)
}

fn invalid_timestamps() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "Source does not expose a complete, increasing video frame timeline",
    )
}

pub(super) fn number_field<T: std::str::FromStr>(line: &str, key: &str) -> Option<T> {
    line.split_once(key)?
        .1
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

pub(super) fn rational_field(line: &str, key: &str) -> Option<(i64, i64)> {
    let pair = line
        .split_once(key)?
        .1
        .split_whitespace()
        .next()?
        .trim_end_matches(',');
    let (num, den) = pair.split_once('/')?;
    let num = num.parse().ok()?;
    let den = den.parse().ok()?;
    (num > 0 && den > 0).then_some((num, den))
}

async fn timeline_from_stderr(pipe: ChildStderr) -> io::Result<Inspection> {
    let mut reader = BufReader::new(pipe);
    let mut parsed = TimelineReader::default();
    let mut line = Vec::new();
    loop {
        line.clear();
        let count = (&mut reader)
            .take(MAX_DIAGNOSTIC_LINE)
            .read_until(b'\n', &mut line)
            .await?;
        if count == 0 {
            return parsed.finish();
        }
        if count as u64 == MAX_DIAGNOSTIC_LINE && line.last() != Some(&b'\n') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Video diagnostics exceed the supported line size",
            ));
        }
        // Container titles may not be UTF-8. FFmpeg's frame fields are ASCII.
        parsed.consume(&String::from_utf8_lossy(&line))?;
    }
}

pub(super) fn media_command(input: &Path, format: &str) -> Command {
    let mut command = Command::new(ffmpeg_program("ffmpeg"));
    command.args([
        "-hide_banner",
        "-nostats",
        "-nostdin",
        "-xerror",
        "-y",
        "-max_alloc",
        "268435456",
        "-filter_threads",
        "1",
        "-threads",
        "2",
        "-protocol_whitelist",
        "file,pipe",
        "-f",
        format,
    ]);
    // A MOV data reference must never make FFmpeg open a second file by pathname.
    if format == "mov" {
        command.args(["-enable_drefs", "0", "-use_absolute_path", "0"]);
    }
    command.arg("-i").arg(input);
    command
}

fn video_command(input: &Path, format: &str) -> Command {
    let mut command = media_command(input, format);
    command.args([
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-fps_mode",
        "passthrough",
    ]);
    command
}

pub(super) async fn inspect(
    input: &Path,
    format: &str,
    thumbnail_pattern: &Path,
    control: impl Future<Output = io::Error>,
) -> io::Result<Inspection> {
    let filter = format!(
        "showinfo=checksum=0,{JPEG_EDGE},select=eq(n\\,0)+gte(scene\\,0.30),showinfo=checksum=0"
    );
    let mut command = video_command(input, format);
    command
        .args(["-vf", &filter, "-q:v", "4", "-threads", "1", "-f", "image2"])
        .arg(thumbnail_pattern);
    let output = run_command_with_stderr(
        command,
        None,
        INSPECTION_TIMEOUT,
        control,
        discard_stdout,
        timeline_from_stderr,
    )
    .await
    .map_err(process_error)?;
    if !output.status.success() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Could not decode the source video",
        ));
    }
    Ok(output.stderr)
}

pub(super) async fn thumbnail(
    input: &Path,
    format: &str,
    frame: usize,
    output_path: &Path,
    control: impl Future<Output = io::Error>,
) -> io::Result<()> {
    let filter = format!("select=eq(n\\,{frame}),{JPEG_EDGE}");
    let mut command = video_command(input, format);
    command
        .args([
            "-vf",
            &filter,
            "-frames:v",
            "1",
            "-q:v",
            "4",
            "-threads",
            "1",
            "-f",
            "image2",
            "-update",
            "1",
        ])
        .arg(output_path);
    let output = run_command(command, None, FRAME_TIMEOUT, control, discard_stdout)
        .await
        .map_err(process_error)?;
    if !output.status.success() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Could not read the requested video frame",
        ));
    }
    Ok(())
}

pub(super) fn process_error(
    error: sceneworks_core::media_process::ProcessError<io::Error>,
) -> io::Error {
    use sceneworks_core::media_process::ProcessError;
    match error {
        ProcessError::Spawn(error) if error.kind() == io::ErrorKind::NotFound => {
            io::Error::new(io::ErrorKind::NotFound, "FFmpeg is unavailable")
        }
        ProcessError::Io(error) | ProcessError::Control(error, _) => error,
        error => io::Error::other(error.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cancelled_inspection_stops_before_publishing_a_timeline() {
        if !crate::tests::film_harness::ffmpeg_reachable() {
            return;
        }
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("long.mp4");
        let status = std::process::Command::new(ffmpeg_program("ffmpeg"))
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=96x64:r=24:d=30",
                "-c:v",
                "mpeg4",
                "-threads",
                "1",
            ])
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success());
        let result = inspect(
            &path,
            "mov",
            &scratch.path().join("preview-%06d.jpg"),
            std::future::ready(io::ErrorKind::Interrupted.into()),
        )
        .await;
        assert_eq!(
            result.err().expect("cancelled scan").kind(),
            io::ErrorKind::Interrupted
        );
    }

    #[test]
    fn presentation_clock_uses_integer_ticks_and_the_last_frame_duration() {
        let mut reader = TimelineReader::default();
        let source = "[Parsed_showinfo_0 @ 0x1]";
        let selected = "[Parsed_showinfo_3 @ 0x2]";
        for line in [
            format!("{source} config in time_base: 1/90000, frame_rate: 24/1"),
            format!("{source} n: 0 pts: 90000 pts_time:1 duration: 3000"),
            format!("{selected} n: 0 pts: 90000 pts_time:1 duration: 3000"),
            format!("{source} n: 1 pts: 93000 pts_time:1.033333 duration: 4500"),
            format!("{source} n: 2 pts: 97500 pts_time:1.083333 duration: 6750"),
            format!("{selected} n: 1 pts: 97500 pts_time:1.083333 duration: 6750"),
        ] {
            reader.consume(&line).unwrap();
        }
        let result = reader.finish().unwrap();
        assert_eq!(
            result.timeline,
            [1_000_000, 1_033_333, 1_083_333, 1_158_333]
        );
        assert_eq!(result.cuts, [0, 2]);
    }
}
