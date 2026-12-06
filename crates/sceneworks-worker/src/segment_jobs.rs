//! Smart-select image segmentation on the native MLX/Candle workers (epic 6087, sc-6105).
//!
//! The backend half of the Image Editor's "smart-select" tool (sc-3751): an `image_segment` job
//! takes a source image asset + a box prompt and returns a binary inpaint mask asset (white-on-black
//! PNG at the source dims) the editor loads into the existing sc-2436 mask layer / sc-2476 inpaint
//! seam (`maskAssetId`). It mirrors the standalone `image_upscale` / `image_detail` job shape
//! (`upscale_jobs`): resolve the `sourceAssetId` against its project, decode, run the engine under
//! `spawn_blocking`, write one child asset with lineage back to the source.
//!
//! Engine (native **SAM3**, prompt-driven, one checkpoint): a **box** prompt runs SAM3's
//! concept *detector* (`person_segment_sam3::segment_box_blocking` →
//! `Sam3ImageSegmenter::segment_with_boxes`, sc-4923/sc-6105); **fg/bg click points** run SAM3's
//! *tracker* single-frame PVS (`person_segment_sam3::segment_points_blocking` →
//! `Sam3Tracker::segment_points`, sc-6346). Both load from the same `facebook/sam3` checkpoint —
//! SAM3 does interactive point refinement via its SAM2-lineage tracker, so no second model/download.
//! Points take precedence when both are present; exactly one path runs per job and both return the
//! same `maskAssetId` shape. The Candle provider exposes the box detector but no tracker point API at
//! this pin, so point prompts fail before project or weight resolution with an explicit validation
//! error; the box surface is advertised and dispatched on both native backends.

use std::path::PathBuf;

use serde_json::{json, Value};

use crate::asset_media::resolve_asset_media;
#[cfg(target_os = "macos")]
use crate::person_segment_sam3::{
    require_segmenter_weights, segment_box_blocking, segment_points_blocking,
};
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use crate::person_segment_sam3_candle::{require_segmenter_weights, segment_box_blocking};
use crate::single_child_asset::{write_single_child_asset, SingleChildAssetSpec};
use crate::{
    heartbeat, progress_payload, update_job, ApiClient, Settings, WorkerError, WorkerResult,
};
use sceneworks_core::contracts::{JobSnapshot, JobStatus, JsonObject, ProgressStage, WorkerStatus};
use sceneworks_core::project_store::ProjectStore;

/// SAM3 post-process defaults for a single box prompt (the engine parity defaults, geometry_parity
/// test): keep an instance when `σ(logit)·σ(presence) > THRESHOLD`, binarize its mask at `σ > MASK`.
const SEGMENT_THRESHOLD: f32 = 0.5;
const SEGMENT_MASK_THRESHOLD: f32 = 0.5;

/// Parse `payload.box` (the box prompt in source-image pixel coords). Accepts either the canonical
/// 4-array `[x1, y1, x2, y2]` or an `{x, y, width, height}` object (the editor's rect shape), so the
/// frontend can send whichever is convenient.
fn parse_box(payload: &JsonObject) -> WorkerResult<[f32; 4]> {
    let value = payload.get("box").ok_or_else(|| {
        WorkerError::InvalidPayload("Smart-select requires a 'box' prompt.".to_owned())
    })?;
    if let Some(arr) = value.as_array() {
        if arr.len() == 4 {
            let mut out = [0f32; 4];
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = arr[i].as_f64().ok_or_else(|| {
                    WorkerError::InvalidPayload("Smart-select box must be four numbers.".to_owned())
                })? as f32;
            }
            return Ok(out);
        }
    }
    if let Some(obj) = value.as_object() {
        let f = |key: &str| obj.get(key).and_then(Value::as_f64).map(|v| v as f32);
        if let (Some(x), Some(y), Some(w), Some(h)) = (f("x"), f("y"), f("width"), f("height")) {
            return Ok([x, y, x + w, y + h]);
        }
    }
    Err(WorkerError::InvalidPayload(
        "Smart-select box must be [x1,y1,x2,y2] or {x,y,width,height}.".to_owned(),
    ))
}

/// Parse `payload.points` (fg/bg click prompts in source-image pixel coords) for the SAM3 tracker
/// point path (sc-6346). Each entry is `{x, y, label}` — `label` `1` = foreground / `0` = background
/// (accepts an integer `label`, or a boolean `fg`; defaults to foreground). Returns `None` when
/// `points` is absent or an empty array (→ the caller falls back to the box path), `Err` on a
/// malformed entry. Points and box are alternative prompt modes; when both are present, points win.
fn parse_points(payload: &JsonObject) -> WorkerResult<Option<Vec<(f32, f32, i32)>>> {
    let Some(value) = payload.get("points") else {
        return Ok(None);
    };
    let arr = value.as_array().ok_or_else(|| {
        WorkerError::InvalidPayload("Smart-select 'points' must be an array.".to_owned())
    })?;
    if arr.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        let obj = entry.as_object().ok_or_else(|| {
            WorkerError::InvalidPayload(
                "Smart-select point must be an object {x, y, label}.".to_owned(),
            )
        })?;
        let coord = |key: &str| obj.get(key).and_then(Value::as_f64).map(|v| v as f32);
        let (Some(x), Some(y)) = (coord("x"), coord("y")) else {
            return Err(WorkerError::InvalidPayload(
                "Smart-select point needs numeric 'x' and 'y'.".to_owned(),
            ));
        };
        // label: 1 = foreground (default), 0 = background. Accept an int `label` or a bool `fg`.
        let label = obj
            .get("label")
            .and_then(Value::as_i64)
            .map(|v| i32::from(v != 0))
            .or_else(|| obj.get("fg").and_then(Value::as_bool).map(i32::from))
            .unwrap_or(1);
        out.push((x, y, label));
    }
    Ok(Some(out))
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn reject_unsupported_candle_points(points: Option<&[(f32, f32, i32)]>) -> WorkerResult<()> {
    if let Some(points) = points {
        return Err(WorkerError::InvalidPayload(format!(
            "Candle SAM3 smart-select currently accepts the box prompt surface; {} interactive point prompt(s) require the MLX tracker lane",
            points.len()
        )));
    }
    Ok(())
}

pub(crate) async fn run_image_segment_job(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
) -> WorkerResult<()> {
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Preparing,
            ProgressStage::Preparing,
            0.12,
            "Loading source image.",
            None,
            None,
            None,
        ),
    )
    .await?;

    let payload = &job.payload;
    let source_asset_id = payload
        .get("sourceAssetId")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            WorkerError::InvalidPayload("Smart-select requires a source image asset.".to_owned())
        })?
        .to_owned();
    // Smart-select prompt: fg/bg points (SAM3 tracker — the interactive-click path) take precedence;
    // else a box (SAM3 concept detector, sc-6105). Both use the same SAM3 checkpoint (sc-6346).
    // Exactly one prompt mode runs per job.
    let points = parse_points(payload)?;
    // The pinned Candle SAM3 provider has no point-prompt API. Reject before project lookup, source
    // decoding, or weight resolution so this advertised box-only surface cannot silently download
    // or compute for a request shape it cannot execute.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    reject_unsupported_candle_points(points.as_deref())?;
    let box_xyxy = match &points {
        Some(_) => None,
        None => Some(parse_box(payload)?),
    };
    // The optional text concept paired with the box (SAM3 PVS is text⊕box). Empty = rely on the
    // geometric prompt — the smart-select default, since the user draws a box around any object.
    let concept = payload
        .get("concept")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let threshold = payload
        .get("threshold")
        .and_then(Value::as_f64)
        .map(|v| v.clamp(0.0, 1.0) as f32)
        .unwrap_or(SEGMENT_THRESHOLD);
    let mask_threshold = payload
        .get("maskThreshold")
        .and_then(Value::as_f64)
        .map(|v| v.clamp(0.0, 1.0) as f32)
        .unwrap_or(SEGMENT_MASK_THRESHOLD);

    // The prompt recorded on the mask asset's `rawAdapterSettings` (both modes are engine "sam3"):
    // the click points for the point path, the box + thresholds for the box path. Built now, before
    // the prompt is moved into the segmentation task below.
    let segment_settings = if let Some(points) = &points {
        json!({
            "engine": "sam3",
            "points": points
                .iter()
                .map(|&(x, y, label)| json!({ "x": x, "y": y, "label": label }))
                .collect::<Vec<_>>(),
        })
    } else {
        json!({
            "engine": "sam3",
            "box": box_xyxy.expect("box prompt present when there are no points"),
            "threshold": threshold,
            "maskThreshold": mask_threshold,
        })
    };

    let project_id = payload
        .get("projectId")
        .and_then(Value::as_str)
        .or(job.project_id.as_deref())
        .ok_or_else(|| {
            WorkerError::InvalidPayload("Smart-select requires a projectId.".to_owned())
        })?
        .to_owned();
    let store = ProjectStore::new(settings.data_dir.clone(), "worker");
    let project = store
        .get_project(&project_id)
        .map_err(|e| WorkerError::InvalidPayload(format!("project not found: {e}")))?;
    let project_path = PathBuf::from(project.path);
    let source = resolve_asset_media(&store, &project_id, &source_asset_id, &project_path)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "Source image asset not found or missing: {source_asset_id}."
            ))
        })?;
    let source_path = source.path;
    let source_display = source.display_name;

    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Running,
            ProgressStage::Downloading,
            0.25,
            crate::load_progress::PREPARING_MODEL,
            None,
            None,
            None,
        ),
    )
    .await?;
    // Both prompt modes load the same facebook/sam3 checkpoint — one resolve.
    let (model_path, tokenizer_path) = require_segmenter_weights(settings)?;

    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Running,
            ProgressStage::Running,
            0.5,
            "Segmenting the selection.",
            None,
            None,
            None,
        ),
    )
    .await?;
    // The source read + full image decode is folded into each blocking task below (sc-8909 / F-107)
    // so it never stalls the async runtime thread; the task returns the decoded dimensions alongside
    // the mask so the `src_w*src_h` GrayImage can be built after.
    // Points → SAM3 tracker single-frame PVS (interactive clicks); box → SAM3 concept detector.
    //
    // Supervised through `StreamSupervisor` / `consume_stream_events` (`SW-7063` / `LANE-4`):
    // SAM3 single-frame image ops run one bounded forward pass with no engine-side cancel flag
    // (explicit per-engine decision, sc-8908 / F-106), so supervision keeps heartbeats alive and
    // honors user cancel at the bounded join before any output is staged or published.
    let (mask, src_w, src_h) = if let Some(points) = points {
        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        {
            let _ = points;
            unreachable!("Candle point prompts are rejected before project and weight resolution");
        }
        #[cfg(target_os = "macos")]
        {
            supervise_segment_task(
                api,
                settings,
                &job.id,
                crate::load_progress::spawn_blocking(move || {
                    let source_image = crate::image_decode::decode_image_any(&source_path)
                        .map_err(|e| {
                            WorkerError::InvalidPayload(format!(
                                "Source image could not be loaded: {e}"
                            ))
                        })?
                        .to_rgb8();
                    let (src_w, src_h) = (source_image.width(), source_image.height());
                    let mask = segment_points_blocking(model_path, source_image, points)?;
                    Ok::<_, WorkerError>((mask, src_w, src_h))
                }),
            )
            .await?
        }
    } else {
        let box_xyxy = box_xyxy.expect("box prompt present when there are no points");
        supervise_segment_task(
            api,
            settings,
            &job.id,
            crate::load_progress::spawn_blocking(move || {
                let source_image = crate::image_decode::decode_image_any(&source_path)
                    .map_err(|e| {
                        WorkerError::InvalidPayload(format!(
                            "Source image could not be loaded: {e}"
                        ))
                    })?
                    .to_rgb8();
                let (src_w, src_h) = (source_image.width(), source_image.height());
                let mask = segment_box_blocking(
                    model_path,
                    tokenizer_path,
                    source_image,
                    box_xyxy,
                    &concept,
                    threshold,
                    mask_threshold,
                )?;
                Ok::<_, WorkerError>((mask, src_w, src_h))
            }),
        )
        .await?
    };

    // The mask is a row-major `src_w*src_h` 0/255 grayscale buffer (white = the selected region).
    let mask_image = image::GrayImage::from_raw(src_w, src_h, mask)
        .ok_or_else(|| WorkerError::Engine("smart-select mask buffer size mismatch".to_owned()))?;

    let source_name = payload
        .get("displayName")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or(source_display)
        .unwrap_or_else(|| "Image".to_owned());
    let stager = crate::generation_lane::staging::shared_stager(
        crate::generation_lane::staging::AttemptOutputStager::for_active_attempt(
            project_path.clone(),
            &job.id,
            &settings.worker_id,
        ),
    );
    let result = write_single_child_asset(
        &project_path,
        image::DynamicImage::ImageLuma8(mask_image),
        SingleChildAssetSpec {
            filename_stem: "mask",
            mode: "image_segment",
            model: "sam3",
            adapter: "sam3",
            encode_label: "smart-select mask encode task",
            // Deliberately NO workflow (epic 15945, sc-15948). This asset is not a generated image:
            // it is a binary selection mask derived from a box prompt plus a concept string, and it
            // has no generation recipe to replay — sc-15952 would prefill the Image Studio with a
            // "recipe" that produces nothing. It is also grayscale (`ImageLuma8`), and the chunk
            // writer encodes RGB8, so embedding would triple a mask's size and change its colour
            // type, which `writes_one_png_and_builds_the_shared_result_envelope` pins.
            workflow: None,
            stager: Some(&stager),
        },
        |write| {
            json!({
                "assetId": write.asset_id,
                "mediaPath": write.media_path,
                "mimeType": "image/png",
                "type": "image",
                "width": src_w,
                "height": src_h,
                "normalizedWidth": src_w,
                "normalizedHeight": src_h,
                "count": 1,
                "seed": 0,
                "displayName": format!("{source_name} (mask)"),
                "createdAt": write.created_at,
                "mode": "image_segment",
                "model": "sam3",
                "adapter": "sam3",
                "prompt": "",
                "negativePrompt": "",
                "loras": [],
                "stylePreset": "",
                "sourceAssetId": source_asset_id,
                "rawAdapterSettings": {
                    "segment": segment_settings,
                },
                "parents": [source_asset_id],
                "extra": {
                    "isMask": true,
                    "maskOfAssetId": source_asset_id,
                },
            })
        },
    )
    .await?;

    crate::generation_lane::video_adapter::commit_staged_lane_hooks_result(
        api,
        &job.id,
        None,
        "Smart-select segmentation canceled.",
        "Smart-select complete.".to_owned(),
        result,
        stager,
    )
    .await?;
    Ok(())
}

type SegmentMaskResult = (Vec<u8>, u32, u32);

/// Supervise the single-shot blocking SAM3 segmentation task through `StreamSupervisor` /
/// `consume_stream_events` (`SW-7063` / `LANE-4`).
async fn supervise_segment_task(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    task: tokio::task::JoinHandle<WorkerResult<SegmentMaskResult>>,
) -> WorkerResult<SegmentMaskResult> {
    struct SegmentStreamSink<'a> {
        api: &'a ApiClient,
        job_id: &'a str,
    }

    impl crate::generation_lane::OutputSink for SegmentStreamSink<'_> {
        fn on_progress(
            &mut self,
            _update: crate::generation_lane::ProgressUpdate,
        ) -> crate::generation_lane::BoxFuture<'_, WorkerResult<()>> {
            Box::pin(async { Ok(()) })
        }

        fn stage_output(
            &mut self,
            _input: crate::generation_lane::StagedOutputInput,
        ) -> crate::generation_lane::BoxFuture<
            '_,
            WorkerResult<crate::generation_lane::StagedOutputArtifact>,
        > {
            Box::pin(async {
                Err(WorkerError::InvalidPayload(
                    "segment stream sink does not stage inline outputs".to_owned(),
                ))
            })
        }

        fn on_cancel_detected(&mut self) -> crate::generation_lane::BoxFuture<'_, ()> {
            Box::pin(async {})
        }

        fn on_canceled(
            &mut self,
            message: &str,
        ) -> crate::generation_lane::BoxFuture<'_, WorkerResult<()>> {
            let message = message.to_owned();
            Box::pin(async move {
                crate::progress::update_job_terminal_with_redelivery(
                    self.api,
                    self.job_id,
                    progress_payload(
                        JobStatus::Canceled,
                        ProgressStage::Canceled,
                        1.0,
                        &message,
                        None,
                        None,
                        None,
                    ),
                )
                .await?;
                Ok(())
            })
        }

        fn asset_writes(&self) -> &[Value] {
            &[]
        }
    }

    let result_slot: std::sync::Arc<std::sync::Mutex<Option<SegmentMaskResult>>> =
        std::sync::Arc::new(std::sync::Mutex::new(None));
    let slot_for_task = result_slot.clone();
    let (event_tx, event_rx) =
        tokio::sync::mpsc::channel::<crate::generation_lane::consumer::StreamEvent>(4);
    drop(event_tx);
    let producer = crate::load_progress::spawn(async move {
        let value = task
            .await
            .map_err(|error| crate::task_join_error("smart-select task", error))??;
        *slot_for_task
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Some(value);
        Ok(())
    });
    let cancel = gen_core::CancelFlag::new();
    let watchdog = crate::generation_lane::WatchdogPolicy::for_settings(settings)
        .with_cancel_poll_min_interval(std::time::Duration::ZERO);
    let config = crate::generation_lane::consumer::StreamConsumerConfig::for_lane(
        1,
        watchdog,
        "Smart-select segmentation canceled.",
    );
    let mut control = crate::stream_supervision::ApiStreamControl::new(api, settings, job_id);
    let mut sink = SegmentStreamSink { api, job_id };
    match crate::generation_lane::consumer::consume_stream_events(
        config,
        event_rx,
        cancel,
        producer,
        &mut control,
        &mut sink,
        crate::mlx_worker_recovery::global(),
    )
    .await?
    {
        crate::generation_lane::consumer::StreamConsumeOutcome::Canceled { message, .. } => {
            Err(WorkerError::Canceled(message))
        }
        crate::generation_lane::consumer::StreamConsumeOutcome::Completed(_) => result_slot
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take()
            .ok_or_else(|| WorkerError::Engine("smart-select task produced no mask".to_owned())),
    }
}

#[cfg(test)]
mod tests;
