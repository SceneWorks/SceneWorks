//! Publish an exact linked-take export through the ordinary timeline job and attempt staging.

use std::io::{Read, Write};
use std::path::Path;

use sceneworks_core::h3_sequence::{H3SequencePlan, H3SequenceSegment};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, BufWriter};

use super::*;
use crate::generation_lane::staging::{shared_stager, AttemptOutputStager};
use crate::generation_lane::video_adapter::{
    attach_staged_video_paths, StagedAssetAttemptPublisher,
};
use crate::generation_lane::{AttemptPublisher, GenerationExecutionReport, TerminalReceipt};
use crate::progress::{no_cancel_ack, run_blocking_with_heartbeat, HeartbeatPump};

const CANCEL_EXPORT: &str = "Linked take export canceled by user.";
const AUDIO_SAMPLE_BYTES: u64 = 8; // Two little-endian f32 values per stereo sample frame.
const VIDEO_RATE_BYTES: u64 = 3_000_000; // FFmpeg's 24 Mbps segment VBV rate.
const VIDEO_BUFFER_BYTES: u64 = 1_500_000; // FFmpeg's 12 Mbit VBV buffer.

#[derive(Clone, Copy)]
pub(super) enum LinkedVideoFamily {
    H3,
    Ltx,
}

pub(super) async fn run_linked_export(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    queued: &Value,
    family: LinkedVideoFamily,
) -> WorkerResult<()> {
    let heartbeat = HeartbeatPump::start_overdue(api, settings, &job.id);
    let project_id = required_payload_string(&job.payload, "projectId")?;
    if job.project_id.as_deref() != Some(project_id) {
        return Err(invalid(
            "The linked sequence does not belong to this export's project.",
        ));
    }
    let tip_key = match family {
        LinkedVideoFamily::H3 => "h3SequenceTipAssetId",
        LinkedVideoFamily::Ltx => "ltxSequenceTipAssetId",
    };
    let tip_id = required_payload_string(&job.payload, tip_key)?;
    let queued: H3SequencePlan =
        serde_json::from_value(queued.clone()).map_err(WorkerError::Json)?;
    let takes = queued
        .takes
        .iter()
        .map(|segment| segment.take.clone())
        .collect();
    let plan = match family {
        LinkedVideoFamily::H3 => H3SequencePlan::build(takes, queued.audio_feather_samples),
        LinkedVideoFamily::Ltx => {
            H3SequencePlan::build_ltx(takes, queued.fps, queued.audio_feather_samples)
        }
    }
    .map_err(invalid)?;
    if plan != queued
        || plan
            .takes
            .last()
            .is_none_or(|segment| segment.take.asset_id != tip_id)
    {
        return Err(invalid(
            "The saved linked sequence does not match its export plan.",
        ));
    }
    let data_dir = settings.data_dir.clone();
    let source_project_id = project_id.to_owned();
    let project_path = crate::load_progress::spawn_blocking(move || {
        ProjectStore::new(data_dir, "worker")
            .get_project(&source_project_id)
            .map(|project| PathBuf::from(project.path))
    })
    .await
    .map_err(|error| crate::task_join_error("resolve linked export project", error))??;
    let asset_id = fresh_asset_id();
    let (slug, title) = match family {
        LinkedVideoFamily::H3 => ("linked-h3", "Linked H3 sequence"),
        LinkedVideoFamily::Ltx => ("linked-ltx", "Linked LTX sequence"),
    };
    let media_rel = format!(
        "assets/renders/{}_{slug}-{}.mp4",
        &now_rfc3339()[..10],
        asset_suffix(&asset_id)
    );
    let stager = shared_stager(AttemptOutputStager::for_active_attempt(
        project_path.clone(),
        &job.id,
        &settings.worker_id,
    ));
    let (staged_rel, staged) = stager
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .prepare_staged_target(&media_rel)?;
    let output_dir = staged
        .parent()
        .ok_or_else(|| invalid("Missing the linked sequence staging directory."))?;
    let scratch = tempfile::Builder::new()
        .prefix("sequence-")
        .tempdir_in(output_dir)?;
    let context = FfmpegContext::new(api, settings, &job.id, CANCEL_EXPORT);
    let duration = plan.frame_count as f64 / f64::from(plan.fps);
    let ffmpeg_context = Some(context);

    let video_bytes = video_disk_bytes(plan.frame_count, plan.fps, plan.takes.len() as u64);
    // Each sample frame consumes eight bytes in the assembled stereo PCM, plus the
    // encoded AAC and packet/index overhead in the final MP4.
    let audio_bytes = if plan.has_audio {
        plan.audio_sample_count
            .saturating_mul(AUDIO_SAMPLE_BYTES + 2)
    } else {
        0
    };
    let scratch_bytes = video_bytes
        .saturating_mul(3)
        .saturating_add(audio_bytes)
        .saturating_add(16 * 1024 * 1024);
    require_disk(output_dir, scratch_bytes)?;

    let input = scratch.path().join("take.mp4");
    let pcm = scratch.path().join("take.pcm");
    let audio_path = scratch.path().join("sequence.pcm");
    let mut audio_output = if plan.has_audio {
        Some(BufWriter::new(tokio::fs::File::create(&audio_path).await?))
    } else {
        None
    };
    let mut previous_audio: Option<PcmWindow> = None;
    let mut audio_cursor = 0;
    let mut picture = String::new();
    for (index, segment) in plan.takes.iter().enumerate() {
        check_cancel(api, &job.id, CANCEL_EXPORT).await?;
        update_job(
            api,
            &job.id,
            progress_payload(
                JobStatus::Running,
                ProgressStage::Generating,
                0.1 + 0.62 * (index as f64 / plan.takes.len() as f64),
                "Assembling linked takes.",
                None,
                None,
                None,
            ),
        )
        .await?;

        let expected = segment.take.media_sha256.clone().ok_or_else(|| {
            invalid("The linked export is missing a verified media source. Queue the export again.")
        })?;
        let video_frames = segment.video_frames[1] - segment.video_frames[0];
        let extra_scratch = video_disk_bytes(video_frames, plan.fps, u64::from(video_frames != 0))
            .saturating_add(if plan.has_audio { 16 * 1024 * 1024 } else { 0 });
        let data_dir = settings.data_dir.clone();
        let owned_project = project_id.to_owned();
        let source_id = segment.take.asset_id.clone();
        let snapshot = input.clone();
        run_source_snapshot(context, move |cancel| {
            let store = ProjectStore::new(data_dir, "worker");
            let source = match family {
                LinkedVideoFamily::H3 => {
                    store.resolve_h3_sequence_media(&owned_project, &source_id)
                }
                LinkedVideoFamily::Ltx => {
                    store.resolve_ltx_sequence_media(&owned_project, &source_id)
                }
            }?;
            snapshot_source_file(&source, &snapshot, &expected, extra_scratch, cancel)
        })
        .await?;
        check_cancel(api, &job.id, CANCEL_EXPORT).await?;

        if video_frames != 0 {
            let output = scratch.path().join(format!("picture-{index}.mp4"));
            run_ffmpeg(
                segment_args(&input, &output, segment, plan.fps),
                ffmpeg_context,
            )
            .await?;
            use std::fmt::Write as _;
            writeln!(picture, "file picture-{index}.mp4")
                .expect("writing to a String is infallible");
        }
        if let Some(writer) = audio_output
            .as_mut()
            .filter(|_| segment.audio_samples[0] != segment.audio_samples[1])
        {
            let current = PcmWindow::decode(&input, &pcm, segment, &plan, ffmpeg_context).await?;
            if let Some(previous) = previous_audio.take() {
                let cut = current.start + segment.audio_samples[0];
                let (body_end, next_start) = segment
                    .audio_feather
                    .map_or((cut, cut), |[start, end]| (start, end));
                writer
                    .write_all(&previous.render(audio_cursor..body_end, None)?)
                    .await?;
                if body_end != next_start {
                    writer
                        .write_all(&previous.render(body_end..next_start, Some(&current))?)
                        .await?;
                }
                audio_cursor = next_start;
            }
            previous_audio = Some(current);
        }
        tokio::fs::remove_file(&input).await?;
    }
    if let Some(mut writer) = audio_output {
        let last = previous_audio
            .ok_or_else(|| invalid("The linked sequence contains no exportable audio span."))?;
        writer
            .write_all(&last.render(audio_cursor..plan.audio_sample_count, None)?)
            .await?;
        writer.flush().await?;
        if tokio::fs::metadata(&audio_path).await?.len()
            != plan.audio_sample_count.saturating_mul(AUDIO_SAMPLE_BYTES)
        {
            return Err(invalid(
                "The linked sequence audio length did not match its sample plan.",
            ));
        }
    }

    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Saving,
            ProgressStage::Muxing,
            0.79,
            "Muxing linked take export.",
            None,
            None,
            None,
        ),
    )
    .await?;
    let picture_path = scratch.path().join("picture.ffconcat");
    tokio::fs::write(&picture_path, picture).await?;
    run_ffmpeg(
        mux_h3_picture_args(
            &picture_path,
            plan.has_audio.then_some(audio_path.as_path()),
            &staged,
            plan.fps,
            plan.audio_sample_rate,
            true,
            None,
        ),
        ffmpeg_context,
    )
    .await?;
    verify_packet_timeline(&staged, &plan, ffmpeg_context).await?;
    // Release intermediate media before transferring the attempt to API publication.
    crate::load_progress::spawn_blocking(move || scratch.close())
        .await
        .map_err(|error| crate::task_join_error("remove linked export scratch", error))??;
    check_cancel(api, &job.id, CANCEL_EXPORT).await?;

    let source_ids: Vec<_> = plan
        .takes
        .iter()
        .map(|segment| &segment.take.asset_id)
        .collect();
    let mut fact = json!({
        "assetId":asset_id, "type":"render", "mimeType":"video/mp4", "mediaPath":media_rel,
        "displayName":title, "createdAt":now_rfc3339(), "mode":"timeline_export",
        "model":"ffmpeg", "adapter":"ffmpeg_timeline", "duration":duration, "encodedDuration":duration,
        "fps":plan.fps, "encodedFps":plan.fps, "width":plan.width, "height":plan.height,
        "encodedFrameCount":plan.frame_count, "hasAudio":plan.has_audio, "sourceClipAssetIds":source_ids,
        "rawAdapterSettings":{
            "sequenceTipAssetId":tip_id, "audioSampleCount":plan.audio_sample_count,
            "audioSampleRate":plan.audio_sample_rate, "audioFeatherSamples":plan.audio_feather_samples,
            "takes":plan.takes.iter().map(|segment| json!({
                "assetId":segment.take.asset_id, "startFrame":segment.start_frame,
                "videoFrames":segment.video_frames, "audioSamples":segment.audio_samples,
                "audioFeather":segment.audio_feather
            })).collect::<Vec<_>>()
        }
    });
    if matches!(family, LinkedVideoFamily::Ltx) {
        let media = tokio::fs::OpenOptions::new()
            .write(true)
            .open(&staged)
            .await?;
        media.sync_all().await?;
        fact["byteSize"] = json!(media.metadata().await?.len());
    }
    attach_staged_video_paths(&mut fact, &media_rel, staged_rel, &staged)?;
    let mut result = JsonObject::new();
    result.insert("assetWrites".to_owned(), json!([fact]));
    result.insert("renderPath".to_owned(), json!(media_rel));
    result.insert("adapter".to_owned(), json!("ffmpeg_timeline"));
    result.insert("sequenceTipAssetId".to_owned(), json!(tip_id));
    result.insert("frameCount".to_owned(), json!(plan.frame_count));
    result.insert(
        "audioSampleCount".to_owned(),
        json!(plan.audio_sample_count),
    );

    let mut publisher = StagedAssetAttemptPublisher::new(
        api,
        &job.id,
        None,
        CANCEL_EXPORT,
        Some(result),
        Some(stager),
    );
    let asset_writes = vec![fact];
    let execution_receipt = publisher.build_execution_receipt(&asset_writes).await?;
    check_cancel(api, &job.id, CANCEL_EXPORT).await?;
    // Terminal progress takes over the heartbeat through receipt binding and redelivery.
    drop(heartbeat);
    publisher
        .commit_completed(&TerminalReceipt {
            job_id: job.id.clone(),
            attempt_id: publisher.attempt_id(),
            message: format!("{title} saved."),
            warnings: Vec::new(),
            asset_writes,
            execution_receipt,
            report: GenerationExecutionReport::default(),
            stages: Vec::new(),
        })
        .await?;
    Ok(())
}

fn segment_args(input: &Path, output: &Path, segment: &H3SequenceSegment, fps: u32) -> Vec<String> {
    let [start, end] = segment.video_frames;
    vec![
        "ffmpeg".into(),
        "-v".into(),
        "error".into(),
        "-y".into(),
        "-threads".into(),
        "2".into(),
        "-i".into(),
        input.display().to_string(),
        "-map".into(),
        "0:v:0".into(),
        "-map_metadata".into(),
        "-1".into(),
        "-map_chapters".into(),
        "-1".into(),
        "-vf".into(),
        format!("trim=start_frame={start}:end_frame={end},settb=1/{fps},setpts=N,setsar=1"),
        "-fps_mode".into(),
        "passthrough".into(),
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
        "24M".into(),
        "-bufsize".into(),
        "12M".into(),
        "-bf".into(),
        "0".into(),
        "-pix_fmt".into(),
        "yuv420p".into(),
        "-video_track_timescale".into(),
        fps.to_string(),
        output.display().to_string(),
    ]
}

#[cfg(test)]
fn mux_args(
    picture: &Path,
    audio: Option<&Path>,
    output: &Path,
    plan: &H3SequencePlan,
) -> Vec<String> {
    mux_h3_picture_args(
        picture,
        audio,
        output,
        plan.fps,
        plan.audio_sample_rate,
        false,
        None,
    )
}

pub(crate) fn mux_h3_picture_args(
    picture: &Path,
    audio: Option<&Path>,
    output: &Path,
    fps: u32,
    sample_rate: u32,
    concat: bool,
    metadata: Option<&Path>,
) -> Vec<String> {
    let mut args = ["ffmpeg", "-v", "error", "-y"].map(str::to_owned).to_vec();
    if concat {
        args.extend(["-f", "concat", "-safe", "1"].map(str::to_owned));
    }
    args.extend(["-i".into(), picture.display().to_string()]);
    if let Some(audio) = audio {
        args.extend([
            "-f".into(),
            "f32le".into(),
            "-ar".into(),
            sample_rate.to_string(),
            "-ac".into(),
            "2".into(),
            "-i".into(),
            audio.display().to_string(),
        ]);
    }
    if let Some(metadata) = metadata {
        args.extend([
            "-f".into(),
            "ffmetadata".into(),
            "-i".into(),
            metadata.display().to_string(),
        ]);
    }
    args.extend([
        "-map".into(),
        "0:v:0".into(),
        "-map_metadata".into(),
        match (metadata.is_some(), audio.is_some()) {
            (true, true) => "2",
            (true, false) => "1",
            (false, _) => "-1",
        }
        .into(),
        "-map_chapters".into(),
        "-1".into(),
        "-c:v".into(),
        "copy".into(),
        "-video_track_timescale".into(),
        fps.to_string(),
        // A movie tick divides both the 24 fps picture and the 32 kHz soundtrack exactly.
        "-movie_timescale".into(),
        crate::video_jobs::media::linked_movie_timescale(fps).to_string(),
        "-movflags".into(),
        "+faststart".into(),
    ]);
    if concat {
        // The input segments use one tick per frame and contain no B-frames. Rebuild
        // packet timestamps from their ordinal to eliminate concat demuxer rounding.
        args.extend(["-bsf:v", "setts=pts=N:dts=N:duration=1"].map(str::to_owned));
    }
    if audio.is_some() {
        args.extend(["-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"].map(str::to_owned));
    }
    args.push(output.display().to_string());
    args
}

struct PcmWindow {
    start: u64,
    end: u64,
    samples: Option<Vec<u8>>,
}

impl PcmWindow {
    async fn decode(
        source: &Path,
        pcm: &Path,
        segment: &H3SequenceSegment,
        plan: &H3SequencePlan,
        context: Option<FfmpegContext<'_>>,
    ) -> WorkerResult<Self> {
        let rate = plan.audio_sample_rate;
        let start = plan.sample_boundary(segment.start_frame).map_err(invalid)?;
        let end = plan
            .sample_boundary(segment.start_frame + segment.take.window_frames as u64)
            .map_err(invalid)?;
        let samples = if segment.take.has_audio {
            let length = end - start;
            run_ffmpeg(
                vec![
                    "ffmpeg".into(),
                    "-v".into(),
                    "error".into(),
                    "-y".into(),
                    "-i".into(),
                    source.display().to_string(),
                    "-map".into(),
                    "0:a:0".into(),
                    "-af".into(),
                    format!("aresample={rate},atrim=end_sample={length}"),
                    "-ac".into(),
                    "2".into(),
                    "-c:a".into(),
                    "pcm_f32le".into(),
                    "-f".into(),
                    "f32le".into(),
                    pcm.display().to_string(),
                ],
                context,
            )
            .await?;
            let mut data = tokio::fs::read(pcm).await?;
            tokio::fs::remove_file(pcm).await?;
            let needed = length * AUDIO_SAMPLE_BYTES;
            // Older MP4s use a millisecond movie timebase. Its edit list can round a track's
            // endpoint by up to one millisecond; recover that edge with silence only.
            if !(data.len() as u64).is_multiple_of(AUDIO_SAMPLE_BYTES)
                || (data.len() as u64) > needed
                || needed - (data.len() as u64) > u64::from(rate / 1000) * AUDIO_SAMPLE_BYTES
            {
                return Err(invalid(
                    "A linked take's audio could not be decoded at its recorded length.",
                ));
            }
            data.resize(needed as usize, 0);
            Some(data)
        } else {
            None
        };
        Ok(Self {
            start,
            end,
            samples,
        })
    }

    fn render(&self, span: std::ops::Range<u64>, next: Option<&Self>) -> WorkerResult<Vec<u8>> {
        let range = self.byte_range(&span)?;
        if let Some(next) = next {
            let next_range = next.byte_range(&span)?;
            let previous = self.samples.as_ref().map(|bytes| &bytes[range.clone()]);
            let incoming = next.samples.as_ref().map(|bytes| &bytes[next_range]);
            let len = span.end - span.start;
            let mut blended = Vec::with_capacity(range.len());
            for frame in 0..len as usize {
                let weight = frame as f32 / (len - 1).max(1) as f32;
                for channel in 0..2 {
                    let offset = (frame * 2 + channel) * size_of::<f32>();
                    let read = |input: Option<&[u8]>| {
                        input.map_or(0.0, |bytes| {
                            f32::from_le_bytes(
                                bytes[offset..offset + size_of::<f32>()]
                                    .try_into()
                                    .expect("one sample"),
                            )
                        })
                    };
                    let mixed = read(previous) * (1.0 - weight) + read(incoming) * weight;
                    blended.extend_from_slice(&mixed.to_le_bytes());
                }
            }
            Ok(blended)
        } else {
            Ok(match &self.samples {
                Some(bytes) => bytes[range].to_vec(),
                None => vec![0; range.len()],
            })
        }
    }

    fn byte_range(&self, span: &std::ops::Range<u64>) -> WorkerResult<std::ops::Range<usize>> {
        if span.start < self.start || span.end > self.end || span.start > span.end {
            return Err(invalid(
                "A linked audio splice exceeds its saved source coverage.",
            ));
        }
        Ok(((span.start - self.start) * AUDIO_SAMPLE_BYTES) as usize
            ..((span.end - self.start) * AUDIO_SAMPLE_BYTES) as usize)
    }
}

async fn run_source_snapshot(
    context: FfmpegContext<'_>,
    copy: impl FnOnce(&gen_core::CancelFlag) -> WorkerResult<()> + Send + 'static,
) -> WorkerResult<()> {
    let cancel = gen_core::CancelFlag::new();
    let task_cancel = cancel.clone();
    let task = crate::load_progress::spawn_blocking(move || copy(&task_cancel));
    run_blocking_with_heartbeat(
        context.api,
        context.settings,
        context.job_id,
        Some(cancel),
        CANCEL_EXPORT,
        "snapshot linked take media",
        no_cancel_ack(),
        task,
    )
    .await
}

fn snapshot_source_file(
    source: &Path,
    snapshot: &Path,
    expected_digest: &str,
    extra_scratch: u64,
    cancel: &gen_core::CancelFlag,
) -> WorkerResult<()> {
    let reader = std::fs::File::open(source)?;
    let length = reader.metadata()?.len();
    let parent = snapshot
        .parent()
        .ok_or_else(|| invalid("Missing the linked source staging directory."))?;
    require_disk(parent, length.saturating_add(extra_scratch))?;
    let mut writer = std::fs::File::create(snapshot)?;
    let (digest, copied) = copy_source_bytes(reader, &mut writer, length, cancel)?;
    if digest != expected_digest || copied != length {
        return Err(changed_source());
    }
    Ok(())
}

fn copy_source_bytes(
    reader: impl Read,
    mut writer: impl Write,
    length: u64,
    cancel: &gen_core::CancelFlag,
) -> WorkerResult<(String, u64)> {
    use sceneworks_core::hashing::{try_sha256_reader_with, ReadEvent};
    // Bound disk writes even if the source grows during the copy. The extra byte can only
    // invalidate the snapshot; it never reaches the scratch file.
    try_sha256_reader_with(
        reader.take(length.saturating_add(1)),
        |offset, event| {
            if cancel.is_cancelled() {
                return Err(WorkerError::Canceled(CANCEL_EXPORT.to_owned()));
            }
            if let ReadEvent::After(bytes) = event {
                if bytes.len() as u64 > length - offset {
                    return Err(changed_source());
                }
                writer.write_all(bytes)?;
            }
            Ok(())
        },
        WorkerError::Io,
    )
}

fn changed_source() -> WorkerError {
    invalid("A linked take's media changed while this export was queued. Review the selected take and queue a new export.")
}

fn video_disk_bytes(frames: u64, fps: u32, segments: u64) -> u64 {
    frames
        .saturating_mul(VIDEO_RATE_BYTES)
        .div_ceil(u64::from(fps))
        .saturating_add(segments.saturating_mul(VIDEO_BUFFER_BYTES))
}

fn require_disk(path: &Path, bytes: u64) -> WorkerResult<()> {
    let available = sceneworks_core::disk::disk_free_bytes(path)?;
    if available < bytes {
        return Err(invalid(format!("Assembling this linked sequence needs {bytes} bytes of free project disk space. This project has {available} bytes available.")));
    }
    Ok(())
}

fn invalid(reason: impl Into<String>) -> WorkerError {
    WorkerError::InvalidPayload(reason.into())
}

async fn verify_packet_timeline(
    path: &Path,
    plan: &H3SequencePlan,
    context: Option<FfmpegContext<'_>>,
) -> WorkerResult<()> {
    verify_h3_packet_timeline(
        path,
        H3MovieTiming {
            fps: plan.fps,
            sample_rate: plan.audio_sample_rate,
            frames: plan.frame_count,
            samples: plan.has_audio.then_some(plan.audio_sample_count),
        },
        context,
    )
    .await
}

pub(crate) struct H3MovieTiming {
    pub fps: u32,
    pub sample_rate: u32,
    pub frames: u64,
    pub samples: Option<u64>,
}

pub(crate) async fn verify_h3_packet_timeline(
    path: &Path,
    expected: H3MovieTiming,
    context: Option<FfmpegContext<'_>>,
) -> WorkerResult<()> {
    let packets = run_ffmpeg_with_stderr(
        vec![
            "ffmpeg".into(),
            "-v".into(),
            "error".into(),
            "-i".into(),
            path.display().to_string(),
            "-map".into(),
            "0:v:0".into(),
            "-map".into(),
            "0:a:0?".into(),
            "-c".into(),
            "copy".into(),
            "-f".into(),
            "framecrc".into(),
            "pipe:2".into(),
        ],
        context,
        read_packet_times,
    )
    .await?;
    let [video, audio] = packets.tracks;
    if video.invalid
        || video.scale != Some(expected.fps)
        || video.first != Some(0)
        || video.end != Some(expected.frames as i64)
        || video.count != expected.frames
        || (expected.samples.is_some()
            && (audio.invalid
                || audio.scale != Some(expected.sample_rate)
                || audio.first.is_none_or(|pts| pts > 0)
                || audio.end != Some(expected.samples.unwrap_or_default() as i64)))
        || (!expected.samples.is_some() && audio.count != 0)
    {
        return Err(invalid(
            "The finished H3 movie does not match its planned frame and sample timeline.",
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct TrackPackets {
    scale: Option<u32>,
    first: Option<i64>,
    end: Option<i64>,
    count: u64,
    invalid: bool,
}

#[derive(Default)]
struct PacketTimes {
    tracks: [TrackPackets; 2],
    stderr: Vec<u8>,
}

impl AsRef<[u8]> for PacketTimes {
    fn as_ref(&self) -> &[u8] {
        &self.stderr
    }
}

async fn read_packet_times(stderr: tokio::process::ChildStderr) -> std::io::Result<PacketTimes> {
    let mut lines = BufReader::new(stderr).lines();
    let mut packets = PacketTimes::default();
    while let Some(line) = lines.next_line().await? {
        if let Some((stream, base)) = line
            .strip_prefix("#tb ")
            .and_then(|line| line.split_once(':'))
        {
            if let (Ok(stream), Some(scale)) = (
                stream.trim().parse::<usize>(),
                base.trim().strip_prefix("1/"),
            ) {
                if let Some(track) = packets.tracks.get_mut(stream) {
                    track.scale = scale.parse().ok();
                }
            }
        } else if !line.starts_with('#') {
            let mut fields = line.split(',').map(|field| field.trim().parse::<i64>());
            match (fields.next(), fields.next(), fields.next(), fields.next()) {
                (Some(Ok(stream @ 0..=1)), Some(Ok(dts)), Some(Ok(pts)), Some(Ok(duration))) => {
                    let track = &mut packets.tracks[stream as usize];
                    track.first.get_or_insert(pts);
                    track.invalid |= pts != dts
                        || track.end.is_some_and(|end| end != pts)
                        || duration <= 0
                        || (stream == 0 && duration != 1);
                    track.end = pts.checked_add(duration);
                    track.count += 1;
                }
                _ if packets.stderr.len() + line.len() < 8192 => {
                    packets.stderr.extend_from_slice(line.as_bytes());
                    packets.stderr.push(b'\n');
                }
                _ => {}
            }
        }
    }
    Ok(packets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn linked_h3_snapshot_keeps_the_worker_live_during_slow_io() {
        use axum::{extract::State, routing::post, Json, Router};
        use std::sync::{mpsc, Arc};
        use tokio::sync::Notify;

        async fn heartbeat_during_copy(
            State((entered, release)): State<(Arc<Notify>, mpsc::Sender<()>)>,
        ) -> Json<Value> {
            // Reply only after the blocking snapshot has entered its slow I/O. A heartbeat
            // outside the snapshot's lifetime cannot allow the task to finish.
            entered.notified().await;
            release.send(()).unwrap();
            Json(crate::tests::worker_snapshot_json(
                "linked-export-slow-copy",
            ))
        }

        let entered = Arc::new(Notify::new());
        let (release, copied) = mpsc::channel();
        let app = Router::new()
            .route(
                "/api/v1/workers/:worker_id/heartbeat",
                post(heartbeat_during_copy),
            )
            .with_state((entered.clone(), release));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut settings = crate::test_env::offline_settings();
        settings.api_url = format!("http://{}", listener.local_addr().unwrap());
        settings.worker_id = "linked-export-slow-copy".to_owned();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let api = ApiClient::new(&settings);
        let context = FfmpegContext::new(&api, &settings, "job-copy", CANCEL_EXPORT);
        let result = run_source_snapshot(context, move |cancel| {
            entered.notify_one();
            copied
                .recv_timeout(Duration::from_secs(30))
                .map_err(|error| {
                    WorkerError::Engine(format!(
                        "Snapshot received no heartbeat while I/O was waiting: {error}"
                    ))
                })?;
            let mut bytes = Vec::new();
            let (hash, count) = copy_source_bytes(&b"take"[..], &mut bytes, 4, cancel)?;
            assert_eq!(hash, sceneworks_core::hashing::sha256_bytes(b"take"));
            assert_eq!(count, 4);
            assert_eq!(bytes, b"take");
            Ok(())
        })
        .await;
        server.abort();
        result.unwrap();
    }

    #[test]
    fn linked_h3_snapshot_copy_limits_growth_and_honors_cancellation() {
        let cancel = gen_core::CancelFlag::new();
        let mut snapshot = Vec::new();
        let grown = copy_source_bytes(&b"unexpected growth"[..], &mut snapshot, 10, &cancel);
        assert!(matches!(grown, Err(WorkerError::InvalidPayload(_))));
        assert!(snapshot.len() <= 10);

        cancel.cancel();
        let mut snapshot = Vec::new();
        let canceled = copy_source_bytes(&b"take"[..], &mut snapshot, 4, &cancel);
        assert!(matches!(canceled, Err(WorkerError::Canceled(_))));
        assert!(snapshot.is_empty());
    }

    fn marker(start: u64, frames: u64, values: Option<[f32; 2]>) -> PcmWindow {
        let samples = values.map(|values| {
            (0..frames)
                .flat_map(|_| values.into_iter().flat_map(f32::to_le_bytes))
                .collect()
        });
        PcmWindow {
            start,
            end: start + frames,
            samples,
        }
    }

    #[test]
    fn linked_h3_audio_feather_preserves_each_stereo_sample_slot() {
        let previous = marker(0, 20, Some([1., -1.]));
        let current = marker(10, 20, Some([-1., 1.]));
        let silent = marker(10, 20, None);
        let samples = |bytes: Vec<u8>| -> Vec<f32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|sample| f32::from_le_bytes(*sample))
                .collect()
        };
        assert_eq!(
            samples(previous.render(12..17, Some(&current)).unwrap()),
            [1., -1., 0.5, -0.5, 0., 0., -0.5, 0.5, -1., 1.]
        );
        assert_eq!(
            samples(silent.render(11..14, Some(&current)).unwrap()),
            [0., 0., -0.5, 0.5, -1., 1.]
        );
        assert_eq!(previous.render(12..17, None).unwrap().len(), 5 * 8);
        assert_eq!(silent.render(12..17, None).unwrap(), vec![0; 5 * 8]);
        assert!(previous.render(8..12, Some(&current)).is_err());
    }

    #[tokio::test]
    async fn linked_h3_movie_has_one_exact_frame_and_sample_timeline() {
        if !Command::new("ffmpeg")
            .arg("-version")
            .output()
            .await
            .is_ok_and(|result| result.status.success())
        {
            return;
        }
        use sceneworks_core::h3_sequence::{
            h3_sequence_sample, H3SequenceTake, H3_SEQUENCE_AUDIO_HZ,
        };
        let scratch = tempfile::tempdir().unwrap();
        let root = scratch.path();
        let red = root.join("red.mp4");
        let blue = root.join("blue.mp4");
        for (color, source, count) in [("red", &red, 124), ("blue", &blue, 141)] {
            run_ffmpeg(
                vec![
                    "ffmpeg".into(),
                    "-v".into(),
                    "error".into(),
                    "-y".into(),
                    "-f".into(),
                    "lavfi".into(),
                    "-i".into(),
                    format!("color={color}:s=32x32:r=24"),
                    "-frames:v".into(),
                    count.to_string(),
                    "-c:v".into(),
                    "libx264".into(),
                    source.display().to_string(),
                ],
                None,
            )
            .await
            .unwrap();
        }
        let ranges = [[0, 121], [5, 141]];
        let mut rendered = Vec::new();
        for (i, source) in [&red, &blue].into_iter().enumerate() {
            let out = root.join(format!("segment-{i}.mp4"));
            let segment = H3SequenceSegment {
                take: H3SequenceTake {
                    asset_id: format!("asset-{i}"),
                    media_sha256: None,
                    width: 32,
                    height: 32,
                    window_frames: [124, 141][i],
                    has_audio: false,
                    join: None,
                },
                start_frame: 0,
                video_frames: ranges[i],
                audio_samples: [0, 0],
                audio_feather: None,
            };
            run_ffmpeg(segment_args(source, &out, &segment, 24), None)
                .await
                .unwrap();
            rendered.push(TimelineSegment {
                path: out,
                duration: (ranges[i][1] - ranges[i][0]) as f64 / 24.0,
                transition: None,
                transition_duration: 0.0,
            });
        }
        let picture = root.join("picture.mp4");
        mux_segments("ffmpeg", &rendered, root, &picture, None)
            .await
            .unwrap();
        let audio = root.join("audio.pcm");
        let frame_count = 257;
        let sample_count = h3_sequence_sample(frame_count).unwrap();
        let plan = H3SequencePlan {
            width: 32,
            height: 32,
            fps: 24,
            audio_sample_rate: H3_SEQUENCE_AUDIO_HZ,
            frame_count,
            audio_sample_count: sample_count,
            audio_feather_samples: 0,
            has_audio: true,
            takes: Vec::new(),
        };
        let samples = marker(0, sample_count, Some([0.125, -0.25]))
            .samples
            .unwrap();
        std::fs::write(&audio, samples).unwrap();
        let output = root.join("output.mp4");
        run_ffmpeg(mux_args(&picture, Some(&audio), &output, &plan), None)
            .await
            .unwrap();
        verify_packet_timeline(&output, &plan, None).await.unwrap();

        let markers = root.join("markers.rgb");
        run_ffmpeg(
            vec![
                "ffmpeg".into(),
                "-v".into(),
                "error".into(),
                "-i".into(),
                output.display().to_string(),
                "-vf".into(),
                "select='eq(n,120)+eq(n,121)'".into(),
                "-fps_mode".into(),
                "passthrough".into(),
                "-pix_fmt".into(),
                "rgb24".into(),
                "-f".into(),
                "rawvideo".into(),
                markers.display().to_string(),
            ],
            None,
        )
        .await
        .unwrap();
        let markers = std::fs::read(markers).unwrap();
        let stride = 32 * 32 * 3;
        assert_eq!(markers.len(), 2 * stride);
        assert!(markers[0] > 220 && markers[2] < 30);
        assert!(markers[stride] < 30 && markers[stride + 2] > 220);
    }
}
