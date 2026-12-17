//! Preflight all decoded LTX-2.3 guide inputs before allocating their retained RGB frames.

use std::io;
use std::path::{Path, PathBuf};

use gen_core::Image;
use sceneworks_core::admission::ltx_guides::{
    ltx_guide_decode_limit, ltx_guide_host_bytes, LTX_GUIDE_FRAME_COUNTS_KEY,
};
use sceneworks_core::admission::{BudgetDomain, DomainBudget};
use sceneworks_core::project_store::ProjectStore;
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt};

use super::ltx::{clip_media_path_from_asset, clip_rgb_filter, loras_contain_ic_lora};
use super::{ApiClient, JobSnapshot, Settings, VideoRequest, WorkerError, WorkerResult};
use crate::media_jobs::{run_ffmpeg_with_stderr, run_ffmpeg_with_stdout, FfmpegContext};

const CANCEL: &str = "LTX-2.3 decoded guide preparation canceled.";

pub(super) struct PreparedGuide {
    asset_id: String,
    path: PathBuf,
    indexed_frames: Option<u32>,
    limit: u32,
    placement_limit: u32,
    source_pixels: u64,
    require_frame_grid: bool,
}

impl PreparedGuide {
    pub(super) async fn decode(
        self,
        api: &ApiClient,
        settings: &Settings,
        job: &JobSnapshot,
        canvas: (u32, u32),
    ) -> WorkerResult<Vec<Image>> {
        let context = FfmpegContext::new(api, settings, &job.id, CANCEL);
        let images = decode_guide_frames(
            &self.path,
            canvas,
            self.limit,
            self.source_pixels,
            Some(context),
        )
        .await?;
        if self
            .indexed_frames
            .is_some_and(|frames| frames as usize != images.len())
        {
            return Err(WorkerError::InvalidPayload(format!(
                "LTX-2.3 guide {} no longer matches its recorded frame count. Re-import it or choose another clip.",
                self.asset_id,
            )));
        }
        validate_placement(images.len(), self.placement_limit, self.require_frame_grid)?;
        Ok(images)
    }
}

pub(super) async fn prepare(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    physical_frames: u32,
    total_frames: Option<u32>,
) -> WorkerResult<Vec<PreparedGuide>> {
    if request.source_clip_asset_ids.is_empty() {
        return Ok(Vec::new());
    }
    if !loras_contain_ic_lora(&request.loras) {
        return Err(WorkerError::InvalidPayload(
            "A decoded LTX-2.3 guide requires a compatible installed IC-LoRA.".into(),
        ));
    }
    let project_id = job
        .project_id
        .as_deref()
        .filter(|id| *id == request.project_id)
        .ok_or_else(|| {
            WorkerError::InvalidPayload("LTX-2.3 guides require the authorized project.".into())
        })?;
    let store = ProjectStore::new(settings.data_dir.clone(), "worker");
    let placement_limit = total_frames.map_or(physical_frames, |total| total.min(physical_frames));
    let frozen: Option<Vec<Option<u32>>> = job
        .payload
        .get(LTX_GUIDE_FRAME_COUNTS_KEY)
        .map(|value| serde_json::from_value(value.clone()).map_err(WorkerError::Json))
        .transpose()?;
    if frozen
        .as_ref()
        .is_some_and(|counts| counts.len() != request.source_clip_asset_ids.len())
    {
        return Err(WorkerError::InvalidPayload(
            "The queued LTX-2.3 guide frame facts do not match the selected clips.".into(),
        ));
    }

    // Native continuous plans require the temporal lattice on both backends.
    // The Candle linked provider also requires it, while MLX pads its guide internally.
    let require_frame_grid = total_frames.is_some() || cfg!(not(target_os = "macos"));
    let project_id = project_id.to_owned();
    let project_root = project_path.to_owned();
    let asset_ids = request.source_clip_asset_ids.clone();
    let mut guides = crate::load_progress::spawn_blocking(
        move || -> WorkerResult<Vec<PreparedGuide>> {
            let mut guides = Vec::with_capacity(asset_ids.len());
            for (index, asset_id) in asset_ids.iter().enumerate() {
                let asset = store.get_asset(&project_id, asset_id)?;
                if !matches!(asset.get("type").and_then(Value::as_str), Some("video" | "render")) {
                    return Err(WorkerError::InvalidPayload(format!(
                        "LTX-2.3 guide {asset_id} is not a project video."
                    )));
                }
                let path = clip_media_path_from_asset(&asset, asset_id, &project_root)?;
                let live = asset
                    .pointer("/file/frameCount")
                    .and_then(Value::as_u64)
                    .map(|value| {
                        u32::try_from(value).map_err(|_| {
                            WorkerError::InvalidPayload(format!(
                                "LTX-2.3 guide {asset_id} exceeds the supported frame count."
                            ))
                        })
                    })
                    .transpose()?;
                let queued = frozen.as_ref().and_then(|counts| counts[index]);
                if queued
                    .zip(live)
                    .is_some_and(|(queued, live)| queued != live)
                {
                    return Err(WorkerError::InvalidPayload(format!(
                        "LTX-2.3 guide {asset_id} changed since it was queued. Queue the job again with the selected guide."
                    )));
                }
                let indexed_frames = live.or(queued);
                if let Some(count) = indexed_frames {
                    validate_placement(count as usize, placement_limit, require_frame_grid)?;
                }
                let limit = ltx_guide_decode_limit(placement_limit, indexed_frames)
                    .map_err(WorkerError::InvalidPayload)?;
                guides.push(PreparedGuide {
                    asset_id: asset_id.clone(),
                    path,
                    indexed_frames,
                    limit,
                    placement_limit,
                    source_pixels: 0,
                    require_frame_grid,
                });
            }
            Ok(guides)
        },
    )
    .await
    .map_err(|error| crate::task_join_error("read LTX-2.3 guide assets", error))??;

    // A stream-copy probe reads the source codec geometry, without decoding pictures.
    // The decoder later uses this pixel count as a hard cap even if the file is replaced.
    let context = FfmpegContext::new(api, settings, &job.id, CANCEL);
    for guide in &mut guides {
        guide.source_pixels =
            read_source_pixels(&guide.path, &guide.asset_id, Some(context)).await?;
    }
    let available = crate::admission::budget::probe_host_ram_pre_guard_snapshot()
        .await
        .ok()
        .and_then(|snapshot| {
            snapshot
                .domain(BudgetDomain::HostRam)
                .map(DomainBudget::free_bytes)
        });
    admit_guides(
        guides,
        (request.width, request.height),
        placement_limit,
        available,
    )
}

fn admit_guides(
    guides: Vec<PreparedGuide>,
    canvas: (u32, u32),
    placement_limit: u32,
    available: Option<u64>,
) -> WorkerResult<Vec<PreparedGuide>> {
    let required = guide_host_reserve(canvas, placement_limit, &guides)?;
    admit_host_reserve(required, available)?;
    Ok(guides)
}

fn guide_host_reserve(
    canvas: (u32, u32),
    placement_limit: u32,
    guides: &[PreparedGuide],
) -> WorkerResult<u64> {
    let frames = guides
        .iter()
        .map(|guide| guide.indexed_frames)
        .collect::<Vec<_>>();
    let aggregate = ltx_guide_host_bytes(canvas.0, canvas.1, placement_limit, &frames)
        .map_err(WorkerError::InvalidPayload)?;
    let largest = guides
        .iter()
        .map(|guide| guide.source_pixels)
        .max()
        .unwrap_or(0);
    // Only one FFmpeg decoder is active. Price its software frame surfaces and scaler
    // separately from the simultaneously retained model-sized RGB guide frames.
    const DECODER_SURFACES: u64 = 20;
    const MAX_PIXEL_BYTES: u64 = 16;
    largest
        .checked_mul(DECODER_SURFACES * MAX_PIXEL_BYTES)
        .and_then(|transient| aggregate.checked_add(transient))
        .ok_or_else(|| {
            WorkerError::InvalidPayload(
                "LTX-2.3 guide host reserve exceeds platform limits.".into(),
            )
        })
}

fn admit_host_reserve(required: u64, available: Option<u64>) -> WorkerResult<()> {
    match crate::admission::video::admit_video_host_ram("ltx_2_3", "ltx23_guide_frames", required, available) {
        crate::admission::AdmissionDecision::Refuse(refusal) => Err(crate::admission::refusal_to_worker_error(
            refusal.with_message(match available {
                Some(free) => format!("Decoding these LTX-2.3 guides needs {required} bytes of host memory, with {free} bytes available. Shorten or remove guides."),
                None => "Available host memory could not be verified before decoding the LTX-2.3 guides.".to_owned(),
            }),
        )),
        _ => Ok(()),
    }
}

async fn decode_guide_frames(
    path: &Path,
    (width, height): (u32, u32),
    limit: u32,
    source_pixels: u64,
    context: Option<FfmpegContext<'_>>,
) -> WorkerResult<Vec<Image>> {
    let frame_bytes = usize::try_from(u64::from(width) * u64::from(height))
        .ok()
        .and_then(|pixels| pixels.checked_mul(3))
        .filter(|&bytes| bytes > 0)
        .ok_or_else(|| WorkerError::InvalidPayload("LTX-2.3 guide canvas is invalid.".into()))?;
    run_ffmpeg_with_stdout(
        vec![
            "ffmpeg".into(),
            "-nostdin".into(),
            "-v".into(),
            "error".into(),
            "-threads".into(),
            "2".into(),
            "-filter_threads".into(),
            "2".into(),
            "-max_pixels".into(),
            source_pixels.to_string(),
            "-i".into(),
            path.display().to_string(),
            "-map".into(),
            "0:V:0".into(),
            "-fps_mode".into(),
            "passthrough".into(),
            "-vf".into(),
            clip_rgb_filter(width, height),
            "-frames:v".into(),
            limit.to_string(),
            "-threads:v".into(),
            "1".into(),
            "-f".into(),
            "rawvideo".into(),
            "pipe:1".into(),
        ],
        context,
        move |stdout| read_guide_frames(stdout, width, height, frame_bytes, limit),
    )
    .await
}

async fn read_guide_frames(
    mut source: impl AsyncRead + Unpin,
    width: u32,
    height: u32,
    frame_bytes: usize,
    limit: u32,
) -> io::Result<Vec<Image>> {
    let mut frames = Vec::new();
    while frames.len() < limit as usize {
        let mut pixels = vec![0; frame_bytes];
        let read = source.read(&mut pixels).await?;
        if read == 0 {
            return Ok(frames);
        }
        source.read_exact(&mut pixels[read..]).await?;
        frames.push(Image {
            width,
            height,
            pixels,
        });
    }
    if source.read(&mut [0]).await? > 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "The decoded LTX-2.3 guide exceeded its reserved frame count.",
        ));
    }
    Ok(frames)
}

async fn read_source_pixels(
    path: &Path,
    asset_id: &str,
    context: Option<FfmpegContext<'_>>,
) -> WorkerResult<u64> {
    let parsed = run_ffmpeg_with_stderr(
        vec![
            "ffmpeg".into(),
            "-hide_banner".into(),
            "-nostdin".into(),
            "-v".into(),
            "error".into(),
            // Disable FFmpeg's optional decoder-assisted heuristic stream discovery.
            "-nofind_stream_info".into(),
            "-i".into(),
            path.display().to_string(),
            "-map".into(),
            "0:V:0".into(),
            "-c:v".into(),
            "copy".into(),
            "-frames:v".into(),
            "0".into(),
            "-f".into(),
            "framecrc".into(),
            "pipe:2".into(),
        ],
        context,
        |stderr| {
            sceneworks_core::media_process::read_stderr_lines(
                stderr,
                None,
                |dimensions: &mut Option<(u64, u64)>, line| {
                    if let Some((width, height)) = line
                        .strip_prefix("#dimensions 0:")
                        .and_then(|value| value.trim().split_once('x'))
                        .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
                    {
                        *dimensions = Some((width, height));
                    }
                },
            )
        },
    )
    .await?;
    parsed
        .data
        .and_then(|(width, height)| {
            if width == 0 || height == 0 {
                return None;
            }
            width
                .checked_add(63)
                .map(|width| width & !63)?
                .checked_mul(height.checked_add(63).map(|height| height & !63)?)
                .filter(|pixels| *pixels <= i32::MAX as u64)
        })
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "The source dimensions of LTX-2.3 guide {asset_id} could not be verified."
            ))
        })
}

fn validate_placement(
    actual: usize,
    placement_limit: u32,
    require_frame_grid: bool,
) -> WorkerResult<()> {
    if actual == 0 || actual > placement_limit as usize {
        return Err(WorkerError::InvalidPayload(format!(
            "The selected LTX-2.3 guide must fit within {placement_limit} frames. Trim it or choose another clip."
        )));
    }
    if require_frame_grid && gen_core::ltx_continuity::video_rows(actual).is_err() {
        let trimmed = (actual - 1) / 8 * 8 + 1;
        return Err(WorkerError::InvalidPayload(format!(
            "The LTX-2.3 guide has {actual} frames. This render requires guide clips with 8n + 1 frames. Trim this clip to {trimmed} frames or choose another clip."
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ltx23_guide_budget_refuses_the_aggregate_before_any_decoder() {
        let guides = || {
            (0..8)
                .map(|index| PreparedGuide {
                    asset_id: format!("guide-{index}"),
                    path: PathBuf::from("a decoder must never open this file"),
                    indexed_frames: Some(1025),
                    limit: 1026,
                    placement_limit: 1025,
                    source_pixels: 1280 * 704,
                    require_frame_grid: true,
                })
                .collect::<Vec<_>>()
        };
        let canvas = (1280, 704);
        let retained_and_temporary = guide_host_reserve(canvas, 1025, &guides()).unwrap();
        assert!(retained_and_temporary > 2 * 22_167_552_000);
        let mut decoded = 0;
        let decode = |guides: Vec<PreparedGuide>| {
            decoded += guides.len();
        };
        let result =
            admit_guides(guides(), canvas, 1025, Some(16 * 1024 * 1024 * 1024)).map(decode);
        assert!(matches!(result, Err(WorkerError::AdmissionRefused(_))));
        assert_eq!(decoded, 0);
        assert_eq!(
            admit_guides(guides(), canvas, 1025, Some(retained_and_temporary))
                .unwrap()
                .len(),
            8
        );
    }

    #[test]
    fn ltx23_continuous_guide_refuses_64_decoded_frames_and_accepts_65() {
        let err = validate_placement(64, 361, true).unwrap_err();
        assert!(err.to_string().contains("has 64 frames"));
        assert!(err.to_string().contains("Trim this clip to 57 frames"));
        assert!(validate_placement(65, 361, true).is_ok());
        assert!(validate_placement(65, 60, true).is_err());
        assert!(validate_placement(64, 361, false).is_ok());
    }

    #[tokio::test]
    async fn ltx23_guide_rgb_stream_rejects_overflow_and_partial_frames() {
        let frame = [1, 2, 3];
        let images = read_guide_frames(frame.as_slice(), 1, 1, 3, 1)
            .await
            .unwrap();
        assert_eq!(images[0].pixels, frame);
        let too_many = read_guide_frames([1, 2, 3, 4, 5, 6].as_slice(), 1, 1, 3, 1).await;
        assert!(matches!(too_many, Err(error) if error.kind() == io::ErrorKind::InvalidData));
        let partial = read_guide_frames([1, 2].as_slice(), 1, 1, 3, 1).await;
        assert!(matches!(partial, Err(error) if error.kind() == io::ErrorKind::UnexpectedEof));
    }

    #[tokio::test]
    async fn ltx23_guide_streams_bounded_rgb_without_disk_scratch() {
        if !tokio::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .await
            .is_ok_and(|result| result.status.success())
        {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("guide.mp4");
        crate::media_jobs::run_ffmpeg(
            [
                "ffmpeg".into(),
                "-v".into(),
                "error".into(),
                "-y".into(),
                "-f".into(),
                "lavfi".into(),
                "-i".into(),
                "color=blue:s=130x70:r=24".into(),
                "-frames:v".into(),
                "3".into(),
                path.display().to_string(),
            ]
            .to_vec(),
            None,
        )
        .await
        .unwrap();
        let pixels = read_source_pixels(&path, "guide", None).await.unwrap();
        assert_eq!(pixels, 192 * 128);
        let frames = decode_guide_frames(&path, (64, 64), 2, pixels, None)
            .await
            .unwrap();
        assert_eq!(frames.len(), 2);
        for frame in frames {
            assert_eq!(
                (frame.width, frame.height, frame.pixels.len()),
                (64, 64, 64 * 64 * 3)
            );
            assert!(frame.pixels[(32 * 64 + 32) * 3 + 2] > 180);
        }
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
    }
}
