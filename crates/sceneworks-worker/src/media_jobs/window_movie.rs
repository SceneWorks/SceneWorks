//! Bounded, attempt-owned picture segments and one sample-contiguous soundtrack.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use gen_core::h3_continuity::{clock_boundary, H3_CONTINUITY_FPS};
use gen_core::video_windows::VideoWindowChunk;
use gen_core::{CancelFlag, Image};

use super::linked_h3_export::{mux_h3_picture_args, verify_h3_packet_timeline, H3MovieTiming};
use super::{run_ffmpeg, run_ffmpeg_with_stderr, FfmpegContext};
use crate::{WorkerError, WorkerResult};
use tokio::io::{AsyncBufReadExt, BufReader};

const FPS: u32 = H3_CONTINUITY_FPS;
const RATE: u32 = gen_core_h3::h3_audio_config::AUDIO_SAMPLE_RATE;
const CHANNELS: u16 = 2;
const MAXRATE: u64 = 24_000_000;
const VBV_BUFFER: u64 = 12_000_000;
const CANCEL: &str = "Continuous video canceled while writing media.";

#[derive(Clone, Copy)]
pub(crate) enum WindowMovieClock {
    H3,
    Ltx { fps: u32, audio: bool },
}

impl WindowMovieClock {
    pub(crate) fn fps(self) -> u32 {
        match self {
            Self::H3 => FPS,
            Self::Ltx { fps, .. } => fps,
        }
    }

    pub(crate) fn sample_rate(self) -> Option<u32> {
        match self {
            Self::H3 => Some(RATE),
            Self::Ltx { audio: true, .. } => Some(48_000),
            Self::Ltx { audio: false, .. } => None,
        }
    }

    pub(crate) fn sample_at(self, frame: u64) -> WorkerResult<u64> {
        let result = match self {
            Self::H3 => clock_boundary(frame, RATE),
            Self::Ltx { fps, audio: true } => {
                gen_core::ltx_continuity::pcm_boundary(frame, fps, 48_000)
            }
            Self::Ltx { audio: false, .. } => Ok(0),
        };
        result.map_err(|error| crate::classify_engine_error("Continuous video audio clock", error))
    }
}

pub(crate) struct WindowMovie {
    concat: BufWriter<File>,
    pcm: Option<BufWriter<File>>,
    clock: WindowMovieClock,
    root: PathBuf,
    canvas: (u32, u32),
    origin: u64,
    end_frame: u64,
    end_sample: u64,
    segments: usize,
}

impl WindowMovie {
    pub(crate) fn new(
        root: PathBuf,
        canvas: (u32, u32),
        origin: u64,
        clock: WindowMovieClock,
    ) -> WorkerResult<Self> {
        std::fs::create_dir_all(&root)?;
        Ok(Self {
            concat: BufWriter::new(File::create(root.join("picture.ffconcat"))?),
            pcm: clock
                .sample_rate()
                .map(|_| {
                    File::create(root.join("sound.f32"))
                        .map(|file| BufWriter::with_capacity(64 * 1024, file))
                })
                .transpose()?,
            clock,
            root,
            canvas,
            origin,
            end_frame: origin,
            end_sample: clock.sample_at(origin)?,
            segments: 0,
        })
    }

    pub(crate) fn append_picture_and_sound(
        &mut self,
        chunk: VideoWindowChunk<'_>,
        cancel: &CancelFlag,
        mut on_progress: impl FnMut() -> WorkerResult<()>,
    ) -> WorkerResult<(Vec<String>, PathBuf)> {
        let end = chunk
            .frame_start
            .checked_add(chunk.frames.len() as u64)
            .ok_or_else(invalid_chunk)?;
        let sample_end = self.clock.sample_at(end)?;
        let audio_values =
            (sample_end - self.clock.sample_at(chunk.frame_start)?) * u64::from(CHANNELS);
        let audio_shape_matches = match self.clock.sample_rate() {
            Some(rate) => chunk.sample_rate == rate && chunk.channels == CHANNELS,
            None => chunk.channels == 0 && chunk.audio.is_empty(),
        };
        if chunk.frame_start != self.end_frame
            || chunk.sample_start != self.end_sample
            || !audio_shape_matches
            || chunk.frames.is_empty()
            || chunk.audio.len() as u64 != audio_values
        {
            return Err(invalid_chunk());
        }

        let name = format!("window-{}.mp4", self.segments);
        let path = self.root.join(&name);
        let raw = self.root.join("window.rgb");
        write_picture(&raw, chunk.frames, self.canvas, cancel, &mut on_progress)?;
        if let Some(pcm) = &mut self.pcm {
            for samples in chunk.audio.chunks(8192) {
                check_local_cancel(cancel)?;
                for sample in samples {
                    if !sample.is_finite() {
                        return Err(invalid_chunk());
                    }
                    pcm.write_all(&sample.to_le_bytes())?;
                }
                on_progress()?;
            }
        }
        writeln!(self.concat, "file {name}")?;
        self.end_frame = end;
        self.end_sample = sample_end;
        self.segments += 1;
        Ok((
            segment_args(&raw, &path, self.canvas, self.clock.fps()),
            raw,
        ))
    }

    pub(crate) async fn finish(
        mut self,
        output: &Path,
        metadata: Option<&Path>,
        context: Option<FfmpegContext<'_>>,
    ) -> WorkerResult<(u64, u64)> {
        let frames = self.end_frame - self.origin;
        let samples = self.end_sample - self.clock.sample_at(self.origin)?;
        if frames == 0 {
            return Err(invalid_chunk());
        }
        self.concat.flush()?;
        if let Some(pcm) = &mut self.pcm {
            pcm.flush()?;
        }
        let pcm_path = self.root.join("sound.f32");
        let sample_rate = self.clock.sample_rate();
        let fps = self.clock.fps();
        run_ffmpeg(
            mux_h3_picture_args(
                &self.root.join("picture.ffconcat"),
                sample_rate.map(|_| pcm_path.as_path()),
                output,
                fps,
                sample_rate.unwrap_or(0),
                true,
                metadata,
            ),
            context,
        )
        .await?;
        verify_h3_packet_timeline(
            output,
            H3MovieTiming {
                fps,
                sample_rate: sample_rate.unwrap_or(0),
                frames,
                samples: sample_rate.map(|_| samples),
            },
            context,
        )
        .await?;
        Ok((frames, samples))
    }

    pub(crate) fn timing(&self) -> WorkerResult<(u64, u64)> {
        Ok((
            self.end_frame - self.origin,
            self.end_sample - self.clock.sample_at(self.origin)?,
        ))
    }
}

/// Surface work from the picture encoder to the render watchdog only when FFmpeg
/// advances its frame counter. Its independent heartbeat still owns process cancellation.
pub(crate) async fn encode_window_segment(
    args: Vec<String>,
    context: Option<FfmpegContext<'_>>,
    mut on_progress: impl FnMut() + Send + 'static,
) -> WorkerResult<()> {
    run_ffmpeg_with_stderr(args, context, |stderr| async move {
        let mut lines = BufReader::new(stderr).lines();
        let mut last_frame = 0;
        let mut errors = Vec::new();
        while let Some(line) = lines.next_line().await? {
            if let Some(frame) = line
                .strip_prefix("frame=")
                .and_then(|value| value.trim().parse::<u64>().ok())
            {
                if frame > last_frame {
                    last_frame = frame;
                    on_progress();
                }
            } else if !line.contains('=') && errors.len() + line.len() < 8192 {
                errors.extend(line.as_bytes());
                errors.push(b'\n');
            }
        }
        Ok(errors)
    })
    .await
    .map(|_| ())
}

fn write_picture(
    path: &Path,
    frames: &[Image],
    (width, height): (u32, u32),
    cancel: &CancelFlag,
    on_progress: &mut impl FnMut() -> WorkerResult<()>,
) -> WorkerResult<()> {
    let mut rgb = BufWriter::new(File::create(path)?);
    let expected = u64::from(width) * u64::from(height) * 3;
    for frame in frames {
        check_local_cancel(cancel)?;
        if (frame.width, frame.height) != (width, height) || frame.pixels.len() as u64 != expected {
            return Err(invalid_chunk());
        }
        rgb.write_all(&frame.pixels)?;
        on_progress()?;
    }
    rgb.flush()?;
    Ok(())
}

fn segment_args(input: &Path, output: &Path, (width, height): (u32, u32), fps: u32) -> Vec<String> {
    [
        "ffmpeg".into(),
        "-v".into(),
        "error".into(),
        "-y".into(),
        "-nostats".into(),
        "-progress".into(),
        "pipe:2".into(),
        "-f".into(),
        "rawvideo".into(),
        "-pixel_format".into(),
        "rgb24".into(),
        "-video_size".into(),
        format!("{width}x{height}"),
        "-framerate".into(),
        fps.to_string(),
        "-i".into(),
        input.display().to_string(),
        "-an".into(),
        "-enc_time_base".into(),
        format!("1:{fps}"),
        "-c:v".into(),
        "libx264".into(),
        "-threads".into(),
        "2".into(),
        "-preset".into(),
        "fast".into(),
        "-crf".into(),
        "18".into(),
        "-maxrate".into(),
        MAXRATE.to_string(),
        "-bufsize".into(),
        VBV_BUFFER.to_string(),
        "-bf".into(),
        "0".into(),
        "-pix_fmt".into(),
        "yuv420p".into(),
        "-video_track_timescale".into(),
        fps.to_string(),
        output.display().to_string(),
    ]
    .to_vec()
}

#[cfg(native_lane)]
pub(crate) fn disk_reserve(
    (width, height): (u32, u32),
    largest_window: u64,
    total_frames: u64,
    windows: u64,
    preview: bool,
    clock: WindowMovieClock,
) -> WorkerResult<u64> {
    let rgb = u128::from(width) * u128::from(height) * 3 * u128::from(largest_window);
    let frames = total_frames + if preview { largest_window } else { 0 };
    let segments = windows + u64::from(preview);
    let pcm = u128::from(clock.sample_at(frames)?) * u128::from(CHANNELS) * 4;
    let picture = u128::from(MAXRATE) * u128::from(frames) / u128::from(clock.fps()) / 8
        + u128::from(VBV_BUFFER / 8 + 128 * 1024) * u128::from(segments);
    // Keep the compressed segments while the fast-start mux writes the winning file.
    // Reserve a second complete picture, plus an AAC payload bounded by the PCM size.
    u64::try_from(rgb + 2 * (pcm + picture) + 16 * 1024 * 1024).map_err(|_| {
        WorkerError::InvalidPayload("Continuous video media reserve overflows.".into())
    })
}
pub(crate) fn check_local_cancel(cancel: &CancelFlag) -> WorkerResult<()> {
    if cancel.is_cancelled() {
        return Err(WorkerError::Canceled(CANCEL.into()));
    }
    Ok(())
}

fn invalid_chunk() -> WorkerError {
    WorkerError::Engine("Native video windows returned an invalid picture or sample span.".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_at(frame: u64) -> WorkerResult<u64> {
        WindowMovieClock::H3.sample_at(frame)
    }

    fn chunk_audio(start: u64, frames: usize, amplitude: f32) -> Vec<f32> {
        (sample_at(start).unwrap()..sample_at(start + frames as u64).unwrap())
            .flat_map(|sample| {
                let phase = (sample % 80) as f32 * std::f32::consts::TAU / 80.0;
                [phase.sin() * amplitude, phase.cos() * amplitude]
            })
            .collect()
    }

    fn picture(frames: usize, color: [u8; 3]) -> Vec<Image> {
        let frame = Image {
            width: 16,
            height: 16,
            pixels: color.repeat(16 * 16),
        };
        vec![frame; frames]
    }

    #[tokio::test]
    async fn continuous_movie_keeps_packet_clock_and_media_across_fractional_joins() {
        if !tokio::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .await
            .is_ok_and(|result| result.status.success())
        {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut movie =
            WindowMovie::new(root.path().join("mux"), (16, 16), 0, WindowMovieClock::H3).unwrap();
        // Joins at frame phases 1 and 2 must round PCM from the absolute frame clock.
        // The last window contains a single retained frame after native border cropping.
        let lengths = [124, 124, 1];
        let mut start = 0;
        for (index, n) in lengths.into_iter().enumerate() {
            let color = match index {
                0 => [230, 20, 20],
                1 => [20, 230, 20],
                _ => [20, 20, 230],
            };
            let frames = picture(n, color);
            let audio = chunk_audio(start, n, (index + 1) as f32 * 0.1);
            let (args, raw) = movie
                .append_picture_and_sound(
                    VideoWindowChunk {
                        window: index,
                        frame_start: start,
                        frames: &frames,
                        sample_start: sample_at(start).unwrap(),
                        audio: &audio,
                        sample_rate: RATE,
                        channels: CHANNELS,
                    },
                    &CancelFlag::new(),
                    || Ok(()),
                )
                .unwrap();
            let notices = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let progressed = notices.clone();
            encode_window_segment(args, None, move || {
                progressed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            })
            .await
            .unwrap();
            assert!(notices.load(std::sync::atomic::Ordering::Relaxed) > 0);
            std::fs::remove_file(raw).unwrap();
            start += n as u64;
        }
        let output = root.path().join("movie.mp4");
        assert_eq!(
            movie.finish(&output, None, None).await.unwrap(),
            (249, 332_000)
        );
        let raw = root.path().join("markers.rgb");
        run_ffmpeg(
            [
                "ffmpeg".into(),
                "-v".into(),
                "error".into(),
                "-y".into(),
                "-i".into(),
                output.display().to_string(),
                "-vf".into(),
                "select=eq(n\\,123)+eq(n\\,124)+eq(n\\,248)".into(),
                "-fps_mode".into(),
                "passthrough".into(),
                "-f".into(),
                "rawvideo".into(),
                "-pix_fmt".into(),
                "rgb24".into(),
                raw.display().to_string(),
            ]
            .to_vec(),
            None,
        )
        .await
        .unwrap();
        let markers = std::fs::read(raw).unwrap();
        assert_eq!(markers.len(), 3 * 16 * 16 * 3);
        for index in 0..3 {
            let pixel = &markers[index * 16 * 16 * 3..][..3];
            assert!(pixel[index] > 180, "expected channel {index} in {pixel:?}");
        }
    }

    #[tokio::test]
    async fn ltx23_streamed_movie_keeps_long_picture_and_optional_native_sound() {
        if !tokio::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .await
            .is_ok_and(|result| result.status.success())
        {
            return;
        }
        for audible in [true, false] {
            let root = tempfile::tempdir().unwrap();
            let clock = WindowMovieClock::Ltx {
                fps: 24,
                audio: audible,
            };
            let mut movie = WindowMovie::new(root.path().join("mux"), (16, 16), 0, clock).unwrap();
            let mut start = 0;
            for (window, count) in [336, 336, 355].into_iter().enumerate() {
                let end = start + count;
                let start_sample = clock.sample_at(start).unwrap();
                let len = clock.sample_at(end).unwrap() - start_sample;
                let frames = picture(count as usize, [220 - window as u8 * 50, 15, 130]);
                let audio = vec![0.1; len as usize * 2];
                let (args, raw) = movie
                    .append_picture_and_sound(
                        VideoWindowChunk {
                            window,
                            frame_start: start,
                            frames: &frames,
                            sample_start: start_sample,
                            audio: &audio,
                            sample_rate: clock.sample_rate().unwrap_or(0),
                            channels: if audible { 2 } else { 0 },
                        },
                        &CancelFlag::new(),
                        || Ok(()),
                    )
                    .unwrap();
                encode_window_segment(args, None, || {}).await.unwrap();
                std::fs::remove_file(raw).unwrap();
                start = end;
            }
            assert_eq!(
                movie
                    .finish(&root.path().join("ltx23.mp4"), None, None)
                    .await
                    .unwrap(),
                (1027, if audible { 2_054_000 } else { 0 })
            );
        }
    }

    #[test]
    fn continuous_movie_refuses_local_clock_reset_and_canceled_writes() {
        let root = tempfile::tempdir().unwrap();
        let mut movie =
            WindowMovie::new(root.path().join("mux"), (16, 16), 1, WindowMovieClock::H3).unwrap();
        let frames = picture(1, [220, 0, 0]);
        let audio = chunk_audio(1, 1, 0.1);
        let cancel = CancelFlag::new();
        let chunk = |sample_start| VideoWindowChunk {
            window: 0,
            frame_start: 1,
            frames: &frames,
            sample_start,
            audio: &audio,
            sample_rate: RATE,
            channels: CHANNELS,
        };
        assert!(movie
            .append_picture_and_sound(chunk(0), &cancel, || Ok(()))
            .is_err());
        assert_eq!(movie.timing().unwrap(), (0, 0));
        cancel.cancel();
        assert!(matches!(
            movie.append_picture_and_sound(chunk(sample_at(1).unwrap()), &cancel, || Ok(())),
            Err(WorkerError::Canceled(_))
        ));
        assert_eq!(movie.timing().unwrap(), (0, 0));
    }
}
