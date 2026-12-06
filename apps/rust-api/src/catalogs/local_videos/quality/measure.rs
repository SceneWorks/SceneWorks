use std::collections::{HashMap, HashSet};
use std::io;
use std::path::Path;
use std::time::Duration;

use sceneworks_core::media_process::{discard_stdout, run_command_with_stderr};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, BufReader};
use tokio_util::sync::CancellationToken;

use super::super::inspect::{
    media_command, number_field, process_error, rational_field, timestamp_us, MAX_DIAGNOSTIC_LINE,
    MAX_FRAMES,
};
use super::super::VideoShot;
use super::similarity::{SAMPLE_BYTES, SAMPLE_HEIGHT, SAMPLE_STRIDE, SAMPLE_WIDTH};
use super::{check_running, AudioEvidence, AudioState, Flag, Report};

const ANALYSIS_TIMEOUT: Duration = Duration::from_secs(20 * 60);
const AUDIO_SAMPLE_RATE: u64 = 8_000;
const AUDIO_WINDOW: u64 = AUDIO_SAMPLE_RATE / 20;
const SILENCE_DBFS: f64 = -50.0;
const LOW_SOUND_DBFS: f64 = -30.0;

// Fixed advisory heuristics for decoded 8-bit video. Scores from a codec filter
// may also reflect the photographed scene (e.g. a true grid or a static title).
// Attach measurements to findings and leave final review entirely to the user.
const BLUR_WIDTH_PX: f64 = 7.0;
const BLOCK_SCORE: f64 = 25.0;
const BLACK_PIXEL_PERCENT: f64 = 98.0;
const LOW_LUMA_CHANGE: f32 = 2.0;
const FROZEN_LUMA_CHANGE: f32 = 0.25;
const FROZEN_MIN_US: u64 = 350_000;
const INTERIOR_SCENE_SCORE: f32 = 10.0;
const CANCELLATION_CHECK_INTERVAL: usize = 1024;

#[derive(Debug, Default)]
struct Frame {
    at_us: u64,
    luma_change: Option<f32>,
    blue_change: Option<f32>,
    red_change: Option<f32>,
    blur_width: Option<f32>,
    block_score: Option<f32>,
    black_percent: Option<f32>,
    scene_score: Option<f32>,
    crop_x: Option<i32>,
    crop_y: Option<i32>,
    crop_w: Option<i32>,
    crop_h: Option<i32>,
    width: Option<i32>,
    height: Option<i32>,
}

impl Frame {
    fn exact_repeat(&self) -> Option<bool> {
        Some(self.luma_change? == 0.0 && self.blue_change? == 0.0 && self.red_change? == 0.0)
    }

    fn bars(&self) -> Option<bool> {
        let (width, height) = (self.width?, self.height?);
        let (left, top, inner_width, inner_height) =
            (self.crop_x?, self.crop_y?, self.crop_w?, self.crop_h?);
        if inner_width <= 0 || inner_height <= 0 || left < 0 || top < 0 {
            return None;
        }
        let right = width - inner_width - left;
        let bottom = height - inner_height - top;
        let bilateral = |near: i32, far: i32, length: i32| {
            let minimum = (length / 25).max(3);
            near >= minimum && far >= minimum && (near - far).abs() <= minimum
        };
        Some(bilateral(top, bottom, height) || bilateral(left, right, width))
    }
}

#[derive(Default)]
struct FrameReader {
    time_base: Option<(i64, i64)>,
    dimensions: (Option<i32>, Option<i32>),
    frames: Vec<Frame>,
}

fn tagged<'a>(line: &'a str, filter: &str) -> Option<&'a str> {
    line.strip_prefix(filter)?
        .split_once("] ")
        .map(|(_, payload)| payload)
}

fn finite(raw: &str) -> Option<f32> {
    raw.parse::<f32>().ok().filter(|value| value.is_finite())
}

impl FrameReader {
    fn push(&mut self, line: &str) -> io::Result<()> {
        if let Some(payload) = tagged(line, "[Parsed_showinfo_") {
            if payload.starts_with("config in time_base:") {
                self.time_base = rational_field(payload, "time_base:");
            } else if let Some((width, height)) = payload
                .split_once(" s:")
                .and_then(|(_, dimensions)| dimensions.split_whitespace().next())
                .and_then(|dimensions| dimensions.split_once('x'))
            {
                self.dimensions = (width.parse().ok(), height.parse().ok());
            }
            return Ok(());
        }
        let Some(payload) = tagged(line, "[Parsed_metadata_") else {
            return Ok(());
        };
        if payload.starts_with("frame:") {
            let index = number_field::<usize>(payload, "frame:");
            if self.frames.len() == MAX_FRAMES || index != Some(self.frames.len()) {
                return Err(io::ErrorKind::InvalidData.into());
            }
            let pts = number_field(payload, "pts:").ok_or(io::ErrorKind::InvalidData)?;
            let (num, den) = self.time_base.ok_or(io::ErrorKind::InvalidData)?;
            self.frames.push(Frame {
                at_us: timestamp_us(pts, num, den)?,
                width: self.dimensions.0,
                height: self.dimensions.1,
                ..Frame::default()
            });
        } else if let (Some(frame), Some((key, value))) =
            (self.frames.last_mut(), payload.split_once('='))
        {
            match key {
                "lavfi.signalstats.YDIF" => frame.luma_change = finite(value),
                "lavfi.signalstats.UDIF" => frame.blue_change = finite(value),
                "lavfi.signalstats.VDIF" => frame.red_change = finite(value),
                "lavfi.blur" => frame.blur_width = finite(value),
                "lavfi.block" => frame.block_score = finite(value),
                "lavfi.blackframe.pblack" => frame.black_percent = finite(value),
                "lavfi.scd.score" => frame.scene_score = finite(value),
                "lavfi.cropdetect.x" => frame.crop_x = value.parse().ok(),
                "lavfi.cropdetect.y" => frame.crop_y = value.parse().ok(),
                "lavfi.cropdetect.w" => frame.crop_w = value.parse().ok(),
                "lavfi.cropdetect.h" => frame.crop_h = value.parse().ok(),
                _ => {}
            }
        }
        Ok(())
    }
}

async fn each_diagnostic(
    pipe: impl AsyncRead + Unpin,
    mut parse: impl FnMut(&str) -> io::Result<()>,
) -> io::Result<()> {
    let mut reader = BufReader::new(pipe);
    let mut line = Vec::new();
    loop {
        line.clear();
        if (&mut reader)
            .take(MAX_DIAGNOSTIC_LINE)
            .read_until(b'\n', &mut line)
            .await?
            == 0
        {
            return Ok(());
        }
        if line.len() as u64 == MAX_DIAGNOSTIC_LINE && line.last() != Some(&b'\n') {
            return Err(io::ErrorKind::InvalidData.into());
        }
        parse(String::from_utf8_lossy(&line).trim_end())?;
    }
}

async fn samples_from_pipe(
    mut pipe: impl AsyncRead + Unpin,
    wanted: HashSet<usize>,
    source_frames: usize,
) -> io::Result<HashMap<usize, Vec<u8>>> {
    let mut samples = HashMap::with_capacity(wanted.len());
    let mut data = vec![0; SAMPLE_BYTES];
    let mut cursor = 0;
    for frame in (0..source_frames).step_by(SAMPLE_STRIDE) {
        if pipe.read(&mut data[..1]).await? == 0 {
            return Err(io::ErrorKind::InvalidData.into());
        }
        pipe.read_exact(&mut data[1..]).await?;
        if wanted.contains(&frame) {
            samples.insert(frame, data.clone());
        }
        cursor += 1;
    }
    if pipe.read(&mut data[..1]).await? != 0 || cursor == 0 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(samples)
}

pub(super) struct VideoMeasurements {
    frames: Vec<Frame>,
    pub(super) samples: HashMap<usize, Vec<u8>>,
}

pub(super) async fn video(
    input: &Path,
    format: &str,
    timeline: &[u64],
    wanted: HashSet<usize>,
    cancel: &CancellationToken,
) -> io::Result<VideoMeasurements> {
    let filters = format!(
        "[0:v:0]split=2[frames][sample];[frames]format=yuv420p,signalstats,\
         blurdetect=radius=16,blockdetect=period_max=16,blackframe=amount=0:threshold=32,\
         scdet,cropdetect=round=2:reset=1,showinfo=checksum=0,metadata=mode=print[measured];\
         [sample]select=not(mod(n\\,{SAMPLE_STRIDE})),scale={SAMPLE_WIDTH}:{SAMPLE_HEIGHT},format=gray[sampled]"
    );
    let mut command = media_command(input, format);
    command
        .args(["-filter_complex_threads", "1", "-filter_complex"])
        .arg(filters)
        .args([
            "-map",
            "[measured]",
            "-an",
            "-sn",
            "-dn",
            "-fps_mode",
            "passthrough",
            "-f",
            "null",
            "-",
            "-map",
            "[sampled]",
            "-an",
            "-sn",
            "-dn",
            "-fps_mode",
            "passthrough",
            "-threads",
            "1",
            "-c:v",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "pipe:1",
        ]);
    let source_frames = timeline.len() - 1;
    let output = run_command_with_stderr(
        command,
        None,
        ANALYSIS_TIMEOUT,
        interrupted(cancel),
        move |pipe| samples_from_pipe(pipe, wanted, source_frames),
        |pipe| async move {
            let mut reader = FrameReader::default();
            each_diagnostic(pipe, |line| reader.push(line)).await?;
            Ok(reader.frames)
        },
    )
    .await
    .map_err(process_error)?;
    if !output.status.success() {
        return Err(io::Error::other("FFmpeg video analysis failed"));
    }
    if output.stderr.len() != source_frames
        || output
            .stderr
            .iter()
            .zip(timeline)
            .any(|(frame, time)| frame.at_us != *time)
    {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(VideoMeasurements {
        frames: output.stderr,
        samples: output.stdout,
    })
}

async fn interrupted(cancel: &CancellationToken) -> io::Error {
    cancel.cancelled().await;
    io::ErrorKind::Interrupted.into()
}

#[derive(Clone, Copy, Default)]
pub(super) struct AudioWindow {
    start_us: u64,
    end_us: u64,
    power: Option<f64>,
}

#[derive(Default)]
struct AudioReader {
    current: Option<AudioWindow>,
    windows: Vec<AudioWindow>,
    no_track: bool,
}

impl AudioReader {
    fn finish_window(&mut self) -> io::Result<()> {
        if let Some(window) = self.current.take() {
            if window.power.is_some() && window.end_us > window.start_us {
                if self.windows.len() == MAX_FRAMES
                    || self
                        .windows
                        .last()
                        .is_some_and(|last| last.end_us > window.start_us)
                {
                    return Err(io::ErrorKind::InvalidData.into());
                }
                self.windows.push(window);
            }
        }
        Ok(())
    }

    fn push(&mut self, line: &str) -> io::Result<()> {
        // FFmpeg 7.1 prints the selector after consuming it, as an empty string.
        // This command maps exactly one stream, the first audio track.
        if matches!(
            line,
            "Stream map '0:a:0' matches no streams." | "Stream map '' matches no streams."
        ) {
            self.no_track = true;
        }
        let Some(payload) = tagged(line, "[Parsed_ametadata_") else {
            return Ok(());
        };
        if payload.starts_with("frame:") {
            self.finish_window()?;
            let pts = number_field::<i64>(payload, "pts:").ok_or(io::ErrorKind::InvalidData)?;
            if pts >= 0 {
                self.current = Some(AudioWindow {
                    start_us: timestamp_us(pts, 1, AUDIO_SAMPLE_RATE as i64)?,
                    ..AudioWindow::default()
                });
            }
        } else if let (Some(window), Some((key, value))) =
            (self.current.as_mut(), payload.split_once('='))
        {
            match key {
                "lavfi.astats.Overall.RMS_level" => {
                    window.power = match value {
                        "-inf" => Some(0.0),
                        value => finite(value).map(|db| 10_f64.powf(f64::from(db) / 10.0)),
                    };
                }
                "lavfi.astats.Overall.Number_of_samples" => {
                    if let Some(count) = finite(value)
                        .filter(|n| *n > 0.0 && *n <= AUDIO_WINDOW as f32 && n.fract() == 0.0)
                    {
                        window.end_us =
                            window.start_us + count as u64 * 1_000_000 / AUDIO_SAMPLE_RATE;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

pub(super) enum AudioMeasurements {
    NoTrack,
    Unavailable,
    Track(Vec<AudioWindow>),
}

pub(super) async fn audio(
    input: &Path,
    format: &str,
    cancel: &CancellationToken,
) -> io::Result<AudioMeasurements> {
    let filters = format!(
        "aresample={AUDIO_SAMPLE_RATE},asetnsamples=n={AUDIO_WINDOW}:p=0,asettb=1/{AUDIO_SAMPLE_RATE},\
         astats=metadata=1:reset=1:measure_overall=RMS_level+Number_of_samples:measure_perchannel=none,\
         ametadata=mode=print"
    );
    let mut command = media_command(input, format);
    command
        .args(["-map", "0:a:0", "-vn", "-sn", "-dn", "-af"])
        .arg(filters)
        .args(["-f", "null", "-"]);
    let output = run_command_with_stderr(
        command,
        None,
        ANALYSIS_TIMEOUT,
        interrupted(cancel),
        discard_stdout,
        |pipe| async move {
            let mut reader = AudioReader::default();
            each_diagnostic(pipe, |line| reader.push(line)).await?;
            reader.finish_window()?;
            Ok(reader)
        },
    )
    .await
    .map_err(process_error);
    match output {
        Ok(output) if output.status.success() => {
            Ok(AudioMeasurements::Track(output.stderr.windows))
        }
        Ok(output) if output.stderr.no_track => Ok(AudioMeasurements::NoTrack),
        Err(error) if error.kind() == io::ErrorKind::Interrupted => Err(error),
        _ => Ok(AudioMeasurements::Unavailable),
    }
}

#[derive(Default)]
struct Mean {
    sum: f64,
    count: usize,
}

impl Mean {
    fn add(&mut self, value: Option<f32>) {
        if let Some(value) = value {
            self.sum += f64::from(value);
            self.count += 1;
        }
    }

    fn value(&self) -> Option<f64> {
        (self.count > 0).then(|| self.sum / self.count as f64)
    }
}

#[derive(Default)]
struct DurationFraction {
    finding: u64,
    measured: u64,
}

impl DurationFraction {
    fn add(&mut self, finding: Option<bool>, duration: u64) {
        if let Some(finding) = finding {
            self.finding += if finding { duration } else { 0 };
            self.measured += duration;
        }
    }

    fn value(&self) -> Option<f64> {
        (self.measured > 0).then(|| self.finding as f64 / self.measured as f64)
    }
}

fn shot_audio(
    shot: VideoShot,
    audio: &AudioMeasurements,
    cancellation: &CancellationToken,
) -> io::Result<AudioEvidence> {
    let AudioMeasurements::Track(audio) = audio else {
        let status = if matches!(audio, AudioMeasurements::NoTrack) {
            AudioState::NoTrack
        } else {
            AudioState::Unmeasured
        };
        return Ok(AudioEvidence::missing(status));
    };
    let start = audio.partition_point(|window| window.end_us <= shot.start_us);
    let silence = 10_f64.powf(SILENCE_DBFS / 10.0);
    let mut weighted_power = 0.0;
    let mut measured = 0;
    let mut silent = 0;
    for (index, window) in audio[start..]
        .iter()
        .take_while(|window| window.start_us < shot.end_us)
        .enumerate()
    {
        if index.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
            check_running(cancellation)?;
        }
        let Some(power) = window.power else { continue };
        let overlap = window
            .end_us
            .min(shot.end_us)
            .saturating_sub(window.start_us.max(shot.start_us));
        measured += overlap;
        weighted_power += overlap as f64 * power;
        if power < silence {
            silent += overlap;
        }
    }
    if measured == 0 {
        return Ok(AudioEvidence::missing(AudioState::Unmeasured));
    }
    let power = weighted_power / measured as f64;
    Ok(AudioEvidence {
        state: if silent == measured {
            AudioState::Silent
        } else {
            AudioState::Measured
        },
        rms_dbfs: (power > 0.0).then(|| 10.0 * power.log10()),
        silent_fraction: Some(silent as f64 / measured as f64),
    })
}

pub(super) fn shot_report(
    shot: VideoShot,
    timeline: &[u64],
    video: &VideoMeasurements,
    audio: &AudioMeasurements,
    cancellation: &CancellationToken,
) -> io::Result<Report> {
    let frames = &video.frames[shot.start_frame..shot.end_frame];
    let mut blur = Mean::default();
    let mut blocks = Mean::default();
    let mut still = DurationFraction::default();
    let mut black = DurationFraction::default();
    let mut bars = DurationFraction::default();
    let mut duplicates = DurationFraction::default();
    let mut frozen_run = 0;
    let mut longest_freeze: Option<u64> = None;
    let mut scene_measured = false;
    let mut transition: Option<(f32, u64)> = None;
    for (index, frame) in frames.iter().enumerate() {
        if index.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
            check_running(cancellation)?;
        }
        let frame_index = shot.start_frame + index;
        let duration = timeline[frame_index + 1] - timeline[frame_index];
        blur.add(frame.blur_width);
        blocks.add(frame.block_score);
        black.add(
            frame
                .black_percent
                .map(|value| f64::from(value) >= BLACK_PIXEL_PERCENT),
            duration,
        );
        bars.add(frame.bars(), duration);
        if index > 0 {
            still.add(
                frame.luma_change.map(|value| value <= LOW_LUMA_CHANGE),
                duration,
            );
            duplicates.add(frame.exact_repeat(), duration);
            frozen_run = match frame.luma_change {
                Some(change) if change <= FROZEN_LUMA_CHANGE => frozen_run + duration,
                _ => 0,
            };
            if frame.luma_change.is_some() {
                longest_freeze = Some(longest_freeze.unwrap_or_default().max(frozen_run));
            }
        }
        if let Some(score) = frame
            .scene_score
            .filter(|_| index >= 2 && index + 1 < frames.len())
        {
            scene_measured = true;
            if score >= INTERIOR_SCENE_SCORE
                && transition.is_none_or(|(previous, _)| score >= previous)
            {
                transition = Some((score, frame.at_us));
            }
        }
    }

    let mut report = Report::new();
    for (flag, name, measurement, threshold, reason) in [
        (
            Flag::Blur,
            "blurWidthPx",
            blur.value(),
            BLUR_WIDTH_PX,
            "Blur cannot be measured on these frames.",
        ),
        (
            Flag::Still,
            "lowMotionFraction",
            still.value(),
            0.8,
            "Too few frames to measure motion.",
        ),
        (
            Flag::Frozen,
            "longestFreezeSeconds",
            longest_freeze.map(|value| value as f64 / 1_000_000.0),
            FROZEN_MIN_US as f64 / 1_000_000.0,
            "Too few frames to measure freezing.",
        ),
        (
            Flag::Black,
            "blackFraction",
            black.value(),
            0.1,
            "Black levels were unavailable.",
        ),
        (
            Flag::Letterbox,
            "letterboxFraction",
            bars.value(),
            0.8,
            "Frame edges could not be measured.",
        ),
        (
            Flag::DuplicateFrames,
            "duplicateFrameFraction",
            duplicates.value(),
            0.15,
            "Too few comparable frames.",
        ),
        (
            Flag::Compression,
            "blockScore",
            blocks.value(),
            BLOCK_SCORE,
            "Block scores were unavailable.",
        ),
    ] {
        report.metric(name, measurement);
        report.set(flag, measurement.map(|value| value >= threshold), reason);
    }

    report.transition_at_us = transition.map(|(_, time)| time);
    report.set(
        Flag::Transition,
        scene_measured.then_some(transition.is_some()),
        "Too few interior frames to look for missed transitions.",
    );
    report.audio = shot_audio(shot, audio, cancellation)?;
    let silence = report.audio.silent_fraction;
    let low = match report.audio.state {
        AudioState::Silent => Some(false),
        _ => report.audio.rms_dbfs.map(|db| db < LOW_SOUND_DBFS),
    };
    // No track is a definite state, unlike a track that could not be measured.
    if !matches!(report.audio.state, AudioState::NoTrack) {
        report.set(
            Flag::Silence,
            silence.map(|fraction| fraction >= 0.95),
            "No sound samples could be measured in this shot.",
        );
        report.set(
            Flag::LowSound,
            low,
            "No sound level could be measured in this shot.",
        );
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sceneworks_core::media_process::ffmpeg_program;

    fn fixture(path: &Path, args: &[&str]) {
        let result = std::process::Command::new(ffmpeg_program("ffmpeg"))
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-filter_threads",
                "1",
            ])
            .args(args)
            .args(["-c:v", "mpeg4", "-q:v", "2", "-threads", "1"])
            .arg(path)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }

    #[tokio::test]
    async fn cpu_video_quality_measures_picture_and_preserves_audio_states() {
        if !crate::tests::film_harness::ffmpeg_reachable() {
            return;
        }
        let scratch = tempfile::tempdir().unwrap();
        let normal = scratch.path().join("normal.mp4");
        let blurred = scratch.path().join("blurred.mp4");
        let audible = scratch.path().join("audible.mp4");
        let input = "testsrc2=size=192x128:rate=24:d=1";
        fixture(&normal, &["-f", "lavfi", "-i", input]);
        fixture(
            &blurred,
            &[
                "-f",
                "lavfi",
                "-i",
                input,
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=8000:cl=stereo:d=1",
                "-vf",
                "gblur=sigma=5,pad=192:160:0:16",
                "-c:a",
                "aac",
                "-shortest",
            ],
        );
        fixture(
            &audible,
            &[
                "-f",
                "lavfi",
                "-i",
                input,
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=8000:duration=1",
                "-c:a",
                "aac",
                "-shortest",
            ],
        );
        let timeline = (0..=24)
            .map(|frame| (frame * 1_000_000 + 12) / 24)
            .collect::<Vec<_>>();
        let shot = VideoShot::new(&timeline, 0, 24, false).unwrap();
        let cancel = CancellationToken::new();
        let pictures = |path: std::path::PathBuf| {
            let timeline = timeline.clone();
            let cancel = cancel.clone();
            async move {
                video(&path, "mov", &timeline, HashSet::from([0, 8, 16]), &cancel)
                    .await
                    .unwrap()
            }
        };
        let clean = pictures(normal.clone()).await;
        let soft = pictures(blurred.clone()).await;
        assert_eq!(clean.samples.len(), 3);
        let silence = audio(&blurred, "mov", &cancel).await.unwrap();
        let none = audio(&normal, "mov", &cancel).await.unwrap();
        let tone = audio(&audible, "mov", &cancel).await.unwrap();
        let clear = shot_report(shot, &timeline, &clean, &none, &cancel).unwrap();
        let distorted = shot_report(shot, &timeline, &soft, &silence, &cancel).unwrap();
        assert!(distorted.measurements["blurWidthPx"] > clear.measurements["blurWidthPx"]);
        assert_eq!(distorted.flags.get(&Flag::Blur), Some(&true));
        assert_eq!(distorted.flags.get(&Flag::Letterbox), Some(&true));
        assert_eq!(clear.flags.get(&Flag::Letterbox), Some(&false));
        assert!(matches!(clear.audio.state, AudioState::NoTrack));
        assert!(matches!(distorted.audio.state, AudioState::Silent));
        assert_eq!(distorted.flags.get(&Flag::Silence), Some(&true));
        let tone = shot_audio(shot, &tone, &cancel).unwrap();
        assert!(matches!(tone.state, AudioState::Measured));
        assert!((-27.0..-13.0).contains(&tone.rms_dbfs.unwrap()));
        let unmeasured = shot_audio(shot, &AudioMeasurements::Unavailable, &cancel).unwrap();
        assert!(matches!(unmeasured.state, AudioState::Unmeasured));
    }

    #[test]
    fn finite_statistics_and_vfr_intervals_drive_shot_findings() {
        let timeline = [0, 200_000, 450_000, 650_000, 700_000, 800_000, 900_000];
        let mut frames = Vec::new();
        for (n, &at_us) in timeline[..6].iter().enumerate() {
            frames.push(Frame {
                luma_change: Some(if n == 4 { 25.0 } else { 0.0 }),
                blue_change: Some(0.0),
                red_change: Some(0.0),
                black_percent: Some(if n == 1 { 100.0 } else { 0.0 }),
                block_score: Some(31.0),
                at_us,
                scene_score: Some(if n == 4 { 15.5 } else { 0.0 }),
                ..Frame::default()
            });
        }
        let video = VideoMeasurements {
            frames,
            samples: HashMap::new(),
        };
        let shot = VideoShot::new(&timeline, 0, 6, false).unwrap();
        let report = shot_report(
            shot,
            &timeline,
            &video,
            &AudioMeasurements::Unavailable,
            &CancellationToken::new(),
        )
        .unwrap();
        for flag in [
            Flag::Black,
            Flag::Frozen,
            Flag::Still,
            Flag::DuplicateFrames,
            Flag::Compression,
            Flag::Transition,
        ] {
            assert_eq!(report.flags.get(&flag), Some(&true), "{flag:?}");
        }
        assert_eq!(report.transition_at_us, Some(700_000));
        assert!(report.unavailable.contains_key(&Flag::Blur));
        assert!(report.unavailable.contains_key(&Flag::Letterbox));
        assert!(finite("nan").is_none());
    }
}
