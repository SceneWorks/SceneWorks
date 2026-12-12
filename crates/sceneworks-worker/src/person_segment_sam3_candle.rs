//! Off-Mac (Windows/CUDA) **SAM3** text-concept person segmentation on the Rust worker — the candle
//! sibling of [`crate::person_segment_sam3`] (epic 5482, sc-6247 under sc-5062).
//!
//! Drives `candle-gen-sam3`'s `Sam3VideoModel::propagate("person")` exactly as the macOS path drives
//! the MLX twin: SAM3 detects + tracks *every* person across the clip with its own memory bank, and
//! we pick the object whose masks best fall inside the selected ByteTrack track's boxes (the per-frame
//! box is an *association hint*, never a segmenter prompt) and emit that object's per-frame binary
//! mask. The downstream contract is identical to the Mac SAM3 / SAM2 paths — one `L` mask per clip
//! frame, written under `person-tracks/{track_id}/masks/` by `media_jobs::segment_assembly_frames` —
//! so this **replaces the off-Mac SAM2 box-prompt stub** (`maskState = "missing"`) with real masks.
//!
//! Off-Mac + `backend-candle` only (`candle-gen-sam3` builds candle/CUDA). It loads the **stock
//! `facebook/sam3` checkpoint directly** (`model.safetensors` + `tokenizer.json`; no conversion).
//! By default (`OPT-24` / `SW-7451`), precision follows `Sam3Precision::recommended_for_device`:
//! **BF16 compute on CUDA** (~2× VRAM reduction + BF16 Tensor Cores/FlashAttention with F32 norms
//! and coordinate heads, mask IoU ≥ 0.998 vs F32, avoiding the `sc-6361` PE ViT GGUF overflow) and
//! clean **F32 fallback on CPU**. Operators can override via `SCENEWORKS_SAM3_PRECISION` (`bf16`,
//! `f32`, `bf16_selective_q8`, `f32_selective_q8`) or legacy `SCENEWORKS_SAM3_QUANT` (`q8`/`q4`).
//! The pure association/mask helpers are shared line-for-line with the MLX module; only the seam
//! is candle.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::inference_runtime::cuda::media::candle_core::{DType, Device, DeviceLocation, Tensor};
use crate::inference_runtime::cuda::media::{default_device, CandleError};
use crate::inference_runtime::cuda::utilities::sam3::{
    estimate_sam3_memory_for_device, Sam3ImageSegmenter, Sam3MemoryEstimate, Sam3Precision,
    Sam3TextConfig, Sam3Tokenizer, Sam3VideoModel, Sam3Workload, VideoFrameOutput, Weights,
};
use gen_core::CancelFlag;
use gen_core::Quant;

use crate::person_segment_sam3_common::{
    check_segment_canceled, frame_mask_for_object, mask_to_frame, normalize_chw, paint_order,
    per_frame_masks, segment_images_in_one_session, select_object, single_frame_person_masks,
    BoxNorm, Sam3FrameOutput, SegmentProgress, CANCEL_MESSAGE, CONCEPT_PROMPT, INPUT_SIZE,
};
use crate::{WorkerError, WorkerResult};

// Backend-neutral SAM3 helpers now live in `person_segment_sam3_common` (sc-8847, F-045). Re-export
// the download helper + `AllPersonMasks` under this module's path so the existing off-Mac callers
// (`media_jobs`, `video_jobs`, `scail2_masks`) keep referencing `person_segment_sam3_candle::…`
// unchanged.
pub(crate) use crate::person_segment_sam3_common::{require_segmenter_weights, AllPersonMasks};

/// Adapt this backend's `candle-gen-sam3` `VideoFrameOutput` to the shared association math
/// ([`select_object`]); the two backends' `VideoFrameOutput` are the same shape but distinct types,
/// so each module impls the neutral accessor on its own.
impl Sam3FrameOutput for VideoFrameOutput {
    fn obj_ids(&self) -> &[i32] {
        &self.obj_ids
    }
    fn masks(&self) -> &[Vec<f32>] {
        &self.masks
    }
}

/// Parse the legacy `SCENEWORKS_SAM3_QUANT` affine-quant override (split out so the mapping is
/// unit-testable). Explicit full-model `q8`/`q4` remain opt-in; unset/`off`/`none`/unrecognized
/// leave full-model quant disabled so the precision policy ([`resolve_precision_config`]) stays in
/// control without quantizing the `sc-6361` PE ViT vision backbone.
fn parse_quant(value: &str) -> Option<Quant> {
    match value.trim().to_ascii_lowercase().as_str() {
        "q4" | "4" => Some(Quant::Q4),
        "q8" | "8" => Some(Quant::Q8),
        _ => None,
    }
}

/// Resolve the effective Candle SAM3 precision and optional explicit full-model quant override for
/// `device` (`OPT-24` / `SW-7451`):
///
/// 1. `SCENEWORKS_SAM3_PRECISION` (`bf16`, `f32`, `bf16_selective_q8`, `f32_selective_q8`,
///    `selective_q8`, `dense`, `off`) takes precedence when set and recognized, resolved onto
///    `device` via [`Sam3Precision::effective_for_device`].
/// 2. Otherwise, `SCENEWORKS_SAM3_QUANT` honors precision-style overrides (`f32`/`fp32`/`dense` →
///    `F32`, `bf16_selective_q8`/`selective_q8`/`f32_selective_q8` → selective Q8 heads) as well
///    as explicit legacy `q8`/`q4` full-model opt-ins (`off`/`none`/unset stay on the device
///    default).
/// 3. Default: [`Sam3Precision::recommended_for_device`] (`Bf16` on CUDA, clean `F32` fallback on
///    CPU) with no full-model backbone quantization.
fn resolve_precision_config(
    precision_env: Option<&str>,
    quant_env: Option<&str>,
    device: &Device,
) -> (Sam3Precision, Option<Quant>) {
    if let Some(precision) = precision_env.and_then(Sam3Precision::parse_name) {
        // Explicit `SCENEWORKS_SAM3_PRECISION` takes strict precedence over any stale
        // `SCENEWORKS_SAM3_QUANT` so setting `bf16` / `f32` / `dense` / `off` never falls through
        // into full-model PE ViT backbone quantization (`sc-6361`).
        return (precision.effective_for_device(device), None);
    }

    if let Some(raw_quant) = quant_env {
        let normalized = raw_quant.trim().to_ascii_lowercase();
        if matches!(normalized.as_str(), "f32" | "fp32" | "dense") {
            return (Sam3Precision::F32, None);
        }
        if let Some(precision) = (!matches!(normalized.as_str(), "" | "off" | "none"))
            .then(|| Sam3Precision::parse_name(&normalized))
            .flatten()
        {
            return (precision.effective_for_device(device), None);
        }
        return (
            Sam3Precision::recommended_for_device(device),
            parse_quant(&normalized),
        );
    }

    (Sam3Precision::recommended_for_device(device), None)
}

/// Read `SCENEWORKS_SAM3_PRECISION` and `SCENEWORKS_SAM3_QUANT` for `device`.
fn configured_precision(device: &Device) -> (Sam3Precision, Option<Quant>) {
    let precision_env = std::env::var("SCENEWORKS_SAM3_PRECISION").ok();
    let quant_env = std::env::var("SCENEWORKS_SAM3_QUANT").ok();
    resolve_precision_config(precision_env.as_deref(), quant_env.as_deref(), device)
}

/// Single-source Candle SAM3 memory estimate for `precision` on `device` (`OPT-24` / `SW-7451`),
/// delegating directly to `candle-gen-sam3`'s [`estimate_sam3_memory_for_device`].
pub(crate) fn estimate_sam3_memory_for_precision(
    precision: Sam3Precision,
    device: &Device,
    workload: Sam3Workload,
) -> Sam3MemoryEstimate {
    estimate_sam3_memory_for_device(precision, device, workload)
}

struct CachedSam3Weights {
    model_path: PathBuf,
    compute_dtype: DType,
    device_location: DeviceLocation,
    weights: Weights,
}

/// The parsed SAM3 checkpoint is cached process-wide keyed by `(model_path, compute_dtype,
/// device_location)` (the multi-GB safetensors parse is the expensive part). Keying on
/// [`DeviceLocation`] (not `Device::same_device`, which compares monotonic `DeviceId`s allocated
/// fresh on each `Device::new_cuda(0)` call) keeps the cache hit rate at 100% on CUDA. On a
/// genuine miss, the previous entry is dropped before loading so two multi-GB checkpoints never
/// coexist in GPU VRAM. A fresh `Sam3VideoModel` or `Sam3ImageSegmenter` is assembled from it per
/// call. The engine resets its per-session tracking state at every `propagate` (F-093), which is
/// what lets [`segment_persons_per_image`] reuse ONE built model across a whole dataset of stills.
/// Mirrors the MLX module's cache + poison-recovery idiom.
static WEIGHTS: OnceLock<Mutex<Option<CachedSam3Weights>>> = OnceLock::new();

/// Evict the resident parsed Candle SAM3 checkpoint cache (`SW-7063` / `LANE-3`).
#[allow(dead_code)] // Called by `cache_thread::evict_lane_managed_caches` and tests.
pub(crate) fn evict_cached_weights() -> bool {
    let Some(cell) = WEIGHTS.get() else {
        return false;
    };
    let mut guard = crate::cache_thread::lock_resetting(cell, |slot| *slot = None);
    guard.take().is_some()
}

/// Run `f` with the process-wide cached SAM3 checkpoint loaded for `(model_path, device, precision)`,
/// holding its lock for the duration — the one place the per-clip, per-image-batch, and box-PVS
/// paths acquire it.
fn with_sam3_weights<R>(
    model_path: &Path,
    device: &Device,
    precision: Sam3Precision,
    f: impl FnOnce(&Weights) -> WorkerResult<R>,
) -> WorkerResult<R> {
    let effective = precision.effective_for_device(device);
    let target_dtype = effective.compute_dtype();
    let target_location = device.location();
    let cell = WEIGHTS.get_or_init(|| Mutex::new(None));
    let mut guard = crate::cache_thread::lock_resetting(cell, |slot| *slot = None);
    let matches = guard.as_ref().is_some_and(|entry| {
        entry.model_path == model_path
            && entry.compute_dtype == target_dtype
            && entry.device_location == target_location
    });
    if !matches {
        // Release any prior checkpoint BEFORE loading the replacement so two multi-GB SAM3 copies
        // never coexist in VRAM on a precision/path/device switch.
        *guard = None;
    }
    let cached = crate::cache_thread::get_or_load(
        &mut guard,
        |_| true,
        || {
            let weights = Weights::from_file_with_precision(model_path, device, effective)
                .map_err(|e| crate::generation_error("sam3 weights load", e))?;
            Ok(CachedSam3Weights {
                model_path: model_path.to_path_buf(),
                compute_dtype: target_dtype,
                device_location: target_location,
                weights,
            })
        },
    )?;
    f(&cached.weights)
}

/// A built (BF16/F32 or selectively/explicitly quantized) `Sam3VideoModel` with the `"person"`
/// concept already tokenized. `propagate` resets the engine's session state on entry (F-093), so
/// one session serves any number of independent propagations (a clip, or a dataset's stills one
/// frame at a time).
struct PersonConceptSession {
    model: Sam3VideoModel,
    input_ids: Tensor,
    text_mask: Vec<i32>,
}

impl PersonConceptSession {
    fn build(
        weights: &Weights,
        tokenizer_path: &Path,
        device: &Device,
        precision: Sam3Precision,
        explicit_quant: Option<Quant>,
        cancel: Option<&CancelFlag>,
    ) -> WorkerResult<Self> {
        let estimate =
            estimate_sam3_memory_for_precision(precision, device, Sam3Workload::video_default());
        tracing::info!(
            precision = estimate.precision.label(),
            compute_dtype = ?estimate.compute_dtype,
            selective_q8_heads = estimate.selective_q8_heads,
            resident_weight_bytes = estimate.resident_weight_bytes,
            working_set_bytes = estimate.working_set_bytes,
            estimated_peak_bytes = estimate.estimated_peak_bytes,
            "sam3 candle video session configured (OPT-24)"
        );
        let mut model = Sam3VideoModel::from_weights_with_precision(weights, precision)
            .map_err(|e| crate::generation_error("sam3 model build", e))?;
        if let Some(quant) = explicit_quant.filter(|_| precision.heads_quant().is_none()) {
            model
                .quantize(quant)
                .map_err(|e| crate::generation_error("sam3 quantize", e))?;
        }
        let tokenizer = Sam3Tokenizer::from_file(tokenizer_path, &Sam3TextConfig::sam3())
            .map_err(|e| crate::generation_error("sam3 tokenizer load", e))?;
        let (input_ids, text_mask) = tokenizer
            .encode(CONCEPT_PROMPT, device)
            .map_err(|e| crate::generation_error("sam3 tokenize", e))?;
        check_segment_canceled(cancel)?;
        Ok(Self {
            model,
            input_ids,
            text_mask,
        })
    }

    fn propagate(
        &mut self,
        frames: &[Tensor],
        cancel: Option<&CancelFlag>,
        mut progress: Option<SegmentProgress>,
    ) -> WorkerResult<Vec<VideoFrameOutput>> {
        self.model
            .propagate(
                frames,
                &self.input_ids,
                &self.text_mask,
                cancel,
                progress
                    .as_deref_mut()
                    .map(|cb| cb as &mut dyn FnMut(usize, usize)),
            )
            .map_err(|e| match e {
                CandleError::Canceled => WorkerError::Canceled(CANCEL_MESSAGE.to_owned()),
                e => crate::generation_error("sam3 propagate", e),
            })
    }
}

fn propagate_person_concept(
    model_path: &Path,
    tokenizer_path: &Path,
    frames: &[Tensor],
    device: &Device,
    cancel: Option<&CancelFlag>,
    progress: Option<SegmentProgress>,
) -> WorkerResult<Vec<VideoFrameOutput>> {
    check_segment_canceled(cancel)?;
    let (precision, explicit_quant) = configured_precision(device);
    with_sam3_weights(model_path, device, precision, |weights| {
        PersonConceptSession::build(
            weights,
            tokenizer_path,
            device,
            precision,
            explicit_quant,
            cancel,
        )?
        .propagate(frames, cancel, progress)
    })
}

/// SAM3 "person" masks for `count` unrelated stills with ONE model build + concept tokenize
/// (sc-2126 review) — the candle twin of `crate::person_segment_sam3::segment_persons_per_image`:
/// each image is `load`ed, segmented by a one-frame propagate at its own size, and handed with every
/// detected person's binary `width*height` mask (0/255, empty when nobody is found) to `finish`; the
/// results come back in order. The clip and single-image entry points are unchanged. Run under
/// `spawn_blocking` (decode + GPU inference are blocking).
pub(crate) fn segment_persons_per_image<T, L, F>(
    model_path: PathBuf,
    tokenizer_path: PathBuf,
    count: usize,
    load: L,
    finish: F,
    cancel: Option<CancelFlag>,
) -> WorkerResult<Vec<T>>
where
    T: Send + 'static,
    L: FnMut(usize) -> WorkerResult<image::RgbImage> + Send + 'static,
    F: FnMut(usize, &image::RgbImage, Vec<Vec<u8>>) -> WorkerResult<T> + Send + 'static,
{
    let cancel = cancel.as_ref();
    check_segment_canceled(cancel)?;
    let device = default_device().map_err(|e| crate::generation_error("sam3 device", e))?;
    let (precision, explicit_quant) = configured_precision(&device);
    with_sam3_weights(&model_path, &device, precision, |weights| {
        segment_images_in_one_session(
            count,
            cancel,
            || {
                PersonConceptSession::build(
                    weights,
                    &tokenizer_path,
                    &device,
                    precision,
                    explicit_quant,
                    cancel,
                )
            },
            load,
            |session, image| {
                let (width, height) = image.dimensions();
                let outputs = session.propagate(&[input_tensor(image, &device)?], cancel, None)?;
                single_frame_person_masks(&outputs, width, height)
            },
            finish,
        )
    })
}

/// Preprocess an RGB frame to the SAM3 input tensor: resize to a 1008×1008 square (bilinear, fixed-
/// square — *not* aspect-preserving), normalize by mean/std `0.5` to `[-1,1]`, packed NCHW
/// `[1,3,1008,1008]` f32 on `device`.
fn input_tensor<I>(img: &I, device: &Device) -> WorkerResult<Tensor>
where
    I: image::GenericImageView<Pixel = image::Rgb<u8>>,
{
    let resized = image::imageops::resize(
        img,
        INPUT_SIZE,
        INPUT_SIZE,
        image::imageops::FilterType::Triangle,
    );
    let chw = normalize_chw(resized.as_raw(), INPUT_SIZE as usize);
    let n = INPUT_SIZE as usize;
    Tensor::from_vec(chw, (1, 3, n, n), device)
        .map_err(|e| WorkerError::Engine(format!("sam3 input tensor: {e}")))
}

fn normalize_box_cxcywh(box_xyxy: [f32; 4], width: u32, height: u32) -> [f32; 4] {
    let (w, h) = (width.max(1) as f32, height.max(1) as f32);
    let x1 = box_xyxy[0].min(box_xyxy[2]).clamp(0.0, w);
    let y1 = box_xyxy[1].min(box_xyxy[3]).clamp(0.0, h);
    let x2 = box_xyxy[0].max(box_xyxy[2]).clamp(0.0, w);
    let y2 = box_xyxy[1].max(box_xyxy[3]).clamp(0.0, h);
    [
        (x1 + x2) * 0.5 / w,
        (y1 + y2) * 0.5 / h,
        (x2 - x1) / w,
        (y2 - y1) / h,
    ]
}

/// Single-image SAM3 box-PVS path used by the backend-neutral `image_segment` job.
pub(crate) fn segment_box_blocking(
    model_path: PathBuf,
    tokenizer_path: PathBuf,
    image: image::RgbImage,
    box_xyxy: [f32; 4],
    concept: &str,
    threshold: f32,
    mask_threshold: f32,
) -> WorkerResult<Vec<u8>> {
    let (width, height) = image.dimensions();
    if width == 0 || height == 0 {
        return Err(WorkerError::InvalidPayload(
            "smart-select source image has zero dimension".to_owned(),
        ));
    }
    let device = default_device().map_err(|e| crate::generation_error("sam3 device", e))?;
    let (precision, explicit_quant) = configured_precision(&device);
    let estimate =
        estimate_sam3_memory_for_precision(precision, &device, Sam3Workload::ImageSegment);
    tracing::info!(
        precision = estimate.precision.label(),
        compute_dtype = ?estimate.compute_dtype,
        selective_q8_heads = estimate.selective_q8_heads,
        resident_weight_bytes = estimate.resident_weight_bytes,
        working_set_bytes = estimate.working_set_bytes,
        estimated_peak_bytes = estimate.estimated_peak_bytes,
        "sam3 candle image segmenter configured (OPT-24)"
    );
    let segmenter = with_sam3_weights(&model_path, &device, precision, |weights| {
        let mut segmenter = Sam3ImageSegmenter::from_weights_with_precision(weights, precision)
            .map_err(|e| crate::generation_error("sam3 image model build", e))?;
        if let Some(quant) = explicit_quant.filter(|_| precision.heads_quant().is_none()) {
            segmenter
                .quantize(quant)
                .map_err(|e| crate::generation_error("sam3 image quantize", e))?;
        }
        Ok(segmenter)
    })?;
    let tokenizer = Sam3Tokenizer::from_file(&tokenizer_path, &Sam3TextConfig::sam3())
        .map_err(|e| crate::generation_error("sam3 tokenizer load", e))?;
    let (input_ids, text_mask) = tokenizer
        .encode(concept, &device)
        .map_err(|e| crate::generation_error("sam3 tokenize", e))?;
    let pixels = input_tensor(&image, &device)?;
    let cxcywh = normalize_box_cxcywh(box_xyxy, width, height);
    let boxes = Tensor::from_vec(cxcywh.to_vec(), (1, 1, 4), &device)
        .map_err(|e| WorkerError::Engine(format!("sam3 box tensor: {e}")))?;
    let instances = segmenter
        .segment_with_boxes(
            &pixels,
            &input_ids,
            &text_mask,
            &boxes,
            &[1],
            (width as f32, height as f32),
            threshold,
            mask_threshold,
        )
        .map_err(|e| crate::generation_error("sam3 segment_with_boxes", e))?;
    let nx1 = (box_xyxy[0].min(box_xyxy[2]) / width as f32).clamp(0.0, 1.0);
    let ny1 = (box_xyxy[1].min(box_xyxy[3]) / height as f32).clamp(0.0, 1.0);
    let nx2 = (box_xyxy[0].max(box_xyxy[2]) / width as f32).clamp(0.0, 1.0);
    let ny2 = (box_xyxy[1].max(box_xyxy[3]) / height as f32).clamp(0.0, 1.0);
    let mut best: Option<(u64, usize, Vec<f32>)> = None;
    for instance in instances {
        let grid = instance
            .mask
            .dim(0)
            .map_err(|e| WorkerError::Engine(e.to_string()))?;
        let values = instance
            .mask
            .to_dtype(DType::F32)
            .and_then(|mask| mask.flatten_all())
            .and_then(|mask| mask.to_vec1::<f32>())
            .map_err(|e| WorkerError::Engine(format!("sam3 mask read: {e}")))?;
        let mut inside = 0u64;
        for gy in 0..grid {
            for gx in 0..grid {
                if values[gy * grid + gx] > 0.0 {
                    let cx = (gx as f32 + 0.5) / grid as f32;
                    let cy = (gy as f32 + 0.5) / grid as f32;
                    if cx >= nx1 && cx < nx2 && cy >= ny1 && cy < ny2 {
                        inside += 1;
                    }
                }
            }
        }
        if best.as_ref().is_none_or(|(score, _, _)| inside > *score) {
            best = Some((inside, grid, values));
        }
    }
    let (_, grid, values) = best.filter(|(score, _, _)| *score > 0).ok_or_else(|| {
        WorkerError::InvalidPayload(
            "SAM3 found no object in the selection box â€” try a tighter box or use the brush."
                .to_owned(),
        )
    })?;
    mask_to_frame(&values, grid, width, height)
}

/// Segment the selected person across a clip with the off-Mac candle SAM3 **text-concept (PCS) video
/// pipeline** (sc-6247). `clip_frame_paths` is the contiguous detected span (clip-local frame `0` =
/// first detected frame); `anchors[i]` is the frame's ByteTrack box in normalized `(x, y, width,
/// height)` when frame `i` was detected, else `None`. At least one anchor must be `Some` — it is the
/// association hint, not a prompt.
///
/// Returns one binary mask (row-major `width*height`, `0`/`255`) per clip frame, in clip order; an
/// empty vec for a frame where the selected object was absent (orchestrator skips empties → box
/// fallback). The checkpoint parses once and is cached process-wide; run under `spawn_blocking` (image
/// decode + GPU inference are blocking).
///
/// `cancel` is the user-cancel flag (sc-8807): checked at the coarse phase boundaries here (frame
/// decode, cold checkpoint parse, model build/quantize) and threaded into the engine's per-frame
/// propagate cancel contract (sc-8972, the candle sibling of gen-core d8038beb), so a tripped flag
/// stops the clip between frames with [`WorkerError::Canceled`]. `progress` is invoked
/// `(frame_index, total_frames)` after each propagated frame.
pub(crate) fn segment_track_blocking(
    model_path: PathBuf,
    tokenizer_path: PathBuf,
    clip_frame_paths: Vec<PathBuf>,
    anchors: Vec<Option<BoxNorm>>,
    cancel: Option<CancelFlag>,
    progress: Option<SegmentProgress>,
) -> WorkerResult<Vec<Vec<u8>>> {
    // A frames/anchors length mismatch is a caller contract violation. The old `assert_eq!`
    // panicked inside `spawn_blocking`, which `media_jobs` absorbed as a silent "degraded"
    // (box-fallback) result rather than a surfaced error — return `InvalidPayload` so the
    // mismatch fails the job loudly (sc-8903, F-101). Kept in sync with the MLX twin.
    if clip_frame_paths.len() != anchors.len() {
        return Err(WorkerError::InvalidPayload(format!(
            "segment clip frames ({}) and anchors ({}) length mismatch",
            clip_frame_paths.len(),
            anchors.len()
        )));
    }
    check_segment_canceled(cancel.as_ref())?;
    if !anchors.iter().any(Option::is_some) {
        return Err(WorkerError::InvalidPayload(
            "person segmentation clip needs at least one detected frame to associate".into(),
        ));
    }

    let device = default_device().map_err(|e| crate::generation_error("sam3 device", e))?;

    // Decode every clip frame to RGB8 (shared rendered size) and build the SAM3 input tensors.
    let mut frames: Vec<Tensor> = Vec::with_capacity(clip_frame_paths.len());
    let (mut width, mut height) = (0u32, 0u32);
    for path in &clip_frame_paths {
        let img = crate::image_decode::decode_image_any(path)
            .map_err(|e| WorkerError::InvalidPayload(format!("person frame open: {e}")))?
            .to_rgb8();
        if width == 0 {
            (width, height) = (img.width(), img.height());
        } else if img.width() != width || img.height() != height {
            return Err(WorkerError::InvalidPayload(
                "person clip frames are not all the same size".into(),
            ));
        }
        frames.push(input_tensor(&img, &device)?);
    }

    let outputs = propagate_person_concept(
        &model_path,
        &tokenizer_path,
        &frames,
        &device,
        cancel.as_ref(),
        progress,
    )?;

    // Associate SAM3's identities to the selected track, then emit that object's per-frame mask.
    let Some(selected) = select_object(&outputs, &anchors) else {
        // SAM3 found no "person" overlapping any anchor → no masks (degrade to box fallback).
        return Ok(vec![Vec::new(); clip_frame_paths.len()]);
    };
    let masks = outputs
        .iter()
        .map(|frame| frame_mask_for_object(frame, selected, width, height))
        .collect::<WorkerResult<Vec<_>>>()?;
    Ok(masks)
}

/// Segment + track every "person" across already-decoded RGB `frames` with the off-Mac candle SAM3
/// text-concept (PCS) video pipeline (sc-6837), returning all objects' per-frame masks + the
/// left-to-right paint order — the input to [`crate::scail2_masks`]. The candle sibling of
/// `crate::person_segment_sam3::segment_all_persons_in_memory`; in-memory (no temp frame files, unlike
/// [`segment_track_blocking`]) since the SCAIL-2 reference / driving frames are already decoded
/// `Image`s. `frames` must be non-empty and uniform-sized. The checkpoint parses once and is cached
/// process-wide; a fresh `Sam3VideoModel` is built per call (clean tracking state). Run under
/// `spawn_blocking` (GPU inference is blocking).
///
/// `cancel`/`progress` follow [`segment_track_blocking`] (sc-8807): coarse checks around the cold
/// checkpoint parse + model build, the engine's per-frame cancel between frames (sc-8972), and a
/// `(frame_index, total_frames)` callback after each propagated frame.
pub(crate) fn segment_all_persons_in_memory(
    model_path: &Path,
    tokenizer_path: &Path,
    frames: &[gen_core::Image],
    cancel: Option<CancelFlag>,
    progress: Option<SegmentProgress>,
) -> WorkerResult<AllPersonMasks> {
    check_segment_canceled(cancel.as_ref())?;
    let first = frames.first().ok_or_else(|| {
        WorkerError::InvalidPayload("scail2 segmentation: no frames to segment".into())
    })?;
    let (width, height) = (first.width, first.height);
    if frames
        .iter()
        .any(|f| f.width != width || f.height != height)
    {
        return Err(WorkerError::InvalidPayload(
            "scail2 segmentation: frames are not all the same size".into(),
        ));
    }

    // Validate borrowed frame views before opening a device: a malformed CPU payload must be a
    // typed InvalidPayload even on a host with no CUDA device. The views borrow pixels, not clone
    // them, and only valid views reach tensor creation.
    let views = frames
        .iter()
        .map(|frame| {
            image::ImageBuffer::<image::Rgb<u8>, &[u8]>::from_raw(
                frame.width,
                frame.height,
                frame.pixels.as_slice(),
            )
            .ok_or_else(|| {
                WorkerError::InvalidPayload("scail2 segmentation: malformed RGB frame".into())
            })
        })
        .collect::<WorkerResult<Vec<_>>>()?;
    let device = default_device().map_err(|e| crate::generation_error("sam3 device", e))?;
    let tensors: Vec<Tensor> = views
        .iter()
        .map(|view| input_tensor(view, &device))
        .collect::<WorkerResult<Vec<_>>>()?;

    let outputs = propagate_person_concept(
        model_path,
        tokenizer_path,
        &tensors,
        &device,
        cancel.as_ref(),
        progress,
    )?;

    // Paint order + per-frame masks are backend-neutral pure logic shared with the MLX twin via
    // `person_segment_sam3_common` (sc-11191, F-018), so the tie-break and mask selection stay
    // byte-identical on both platforms.
    let order = paint_order(&outputs);
    let per_frame = per_frame_masks(&outputs, width, height)?;

    Ok(AllPersonMasks {
        order,
        per_frame,
        width,
        height,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_defaults_to_dense_and_honors_opt_in() {
        assert_eq!(
            parse_quant(""),
            None,
            "unset → dense (SAM3 backbone quant overflows GGUF f16 scale, sc-6361)"
        );
        assert_eq!(parse_quant("q8"), Some(Quant::Q8), "explicit opt-in");
        assert_eq!(parse_quant("8"), Some(Quant::Q8));
        assert_eq!(
            parse_quant(" Q4 "),
            Some(Quant::Q4),
            "trimmed + case-insensitive"
        );
        assert_eq!(parse_quant("4"), Some(Quant::Q4));
        assert_eq!(parse_quant("off"), None);
        assert_eq!(parse_quant("F32"), None);
        assert_eq!(parse_quant("none"), None);
        assert_eq!(parse_quant("garbage"), None, "unrecognized → dense");
    }

    #[test]
    fn precision_defaults_to_recommended_and_honors_env_overrides() {
        let cpu = Device::Cpu;
        // Default on CPU falls back cleanly to F32 (recommended_for_device(&Cpu) == F32).
        assert_eq!(
            resolve_precision_config(None, None, &cpu),
            (Sam3Precision::F32, None)
        );
        // BF16 requested on CPU resolves cleanly via effective_for_device(&Cpu) -> F32.
        assert_eq!(
            resolve_precision_config(Some("bf16"), None, &cpu),
            (Sam3Precision::F32, None)
        );
        // Selective Q8 on CPU resolves cleanly to F32SelectiveQ8 (never quantizes PE ViT backbone).
        assert_eq!(
            resolve_precision_config(Some("bf16_selective_q8"), None, &cpu),
            (Sam3Precision::F32SelectiveQ8, None)
        );
        assert_eq!(
            resolve_precision_config(Some("f32_selective_q8"), None, &cpu),
            (Sam3Precision::F32SelectiveQ8, None)
        );
        // Selective Q8 ignores full-model quant overrides so the sc-6361 backbone stays dense.
        assert_eq!(
            resolve_precision_config(Some("selective_q8"), Some("q8"), &cpu),
            (Sam3Precision::F32SelectiveQ8, None)
        );
        // Explicit SCENEWORKS_SAM3_PRECISION always overrides stale SCENEWORKS_SAM3_QUANT so
        // operators never fall through into full-model sc-6361 PE ViT backbone quantization.
        assert_eq!(
            resolve_precision_config(Some("f32"), Some("q8"), &cpu),
            (Sam3Precision::F32, None)
        );
        assert_eq!(
            resolve_precision_config(Some("bf16"), Some("q8"), &cpu),
            (Sam3Precision::F32, None)
        );
        // Explicit F32 override via SCENEWORKS_SAM3_PRECISION or SCENEWORKS_SAM3_QUANT.
        assert_eq!(
            resolve_precision_config(Some("f32"), None, &cpu),
            (Sam3Precision::F32, None)
        );
        assert_eq!(
            resolve_precision_config(None, Some("f32"), &cpu),
            (Sam3Precision::F32, None)
        );
        // Legacy SCENEWORKS_SAM3_QUANT opt-ins preserved.
        assert_eq!(
            resolve_precision_config(None, Some("q8"), &cpu),
            (Sam3Precision::F32, Some(Quant::Q8))
        );
        assert_eq!(
            resolve_precision_config(None, Some("q4"), &cpu),
            (Sam3Precision::F32, Some(Quant::Q4))
        );
        assert_eq!(
            resolve_precision_config(None, Some("selective_q8"), &cpu),
            (Sam3Precision::F32SelectiveQ8, None)
        );

        // Single-source memory estimation helper delegates to estimate_sam3_memory_for_device.
        let img_est = estimate_sam3_memory_for_precision(
            Sam3Precision::Bf16,
            &cpu,
            Sam3Workload::ImageSegment,
        );
        let vid_est = estimate_sam3_memory_for_precision(
            Sam3Precision::Bf16,
            &cpu,
            Sam3Workload::video_default(),
        );
        assert_eq!(img_est.precision, Sam3Precision::F32);
        assert_eq!(img_est.compute_dtype, DType::F32);
        assert!(vid_est.estimated_peak_bytes > img_est.estimated_peak_bytes);
    }

    #[test]
    fn image_segment_box_is_normalized_clamped_and_order_independent() {
        assert_eq!(
            normalize_box_cxcywh([80.0, 60.0, 20.0, 10.0], 100, 100),
            [0.5, 0.35, 0.6, 0.5]
        );
        assert_eq!(
            normalize_box_cxcywh([-20.0, -10.0, 140.0, 120.0], 100, 100),
            [0.5, 0.5, 1.0, 1.0]
        );
    }

    /// sc-8807: a pre-tripped cancel flag short-circuits BEFORE frame decode / the cold multi-GB
    /// checkpoint parse — the paths point at nothing, so reaching either would error with
    /// `InvalidPayload`/`Engine` instead of `Canceled`. Pins the coarse cancel seam ordering.
    #[test]
    fn pre_tripped_cancel_short_circuits_both_video_paths() {
        let cancel = CancelFlag::new();
        cancel.cancel();
        let track = segment_track_blocking(
            PathBuf::from("/nonexistent/model.safetensors"),
            PathBuf::from("/nonexistent/tokenizer.json"),
            vec![PathBuf::from("/nonexistent/frame.png")],
            vec![Some((0.1, 0.1, 0.5, 0.5))],
            Some(cancel.clone()),
            None,
        );
        assert!(
            matches!(track, Err(WorkerError::Canceled(_))),
            "segment_track_blocking: expected Canceled, got {track:?}"
        );
        let frames = vec![gen_core::Image {
            pixels: vec![0; 4 * 4 * 3],
            width: 4,
            height: 4,
        }];
        let all = segment_all_persons_in_memory(
            Path::new("/nonexistent/model.safetensors"),
            Path::new("/nonexistent/tokenizer.json"),
            &frames,
            Some(cancel),
            None,
        );
        assert!(
            matches!(all, Err(WorkerError::Canceled(_))),
            "segment_all_persons_in_memory: expected Canceled"
        );
    }

    #[test]
    fn in_memory_segmentation_rejects_malformed_engine_image_without_cloning() {
        let frames = vec![gen_core::Image {
            pixels: vec![0; 4 * 4 * 3 - 1],
            width: 4,
            height: 4,
        }];
        let result = segment_all_persons_in_memory(
            Path::new("/nonexistent/model.safetensors"),
            Path::new("/nonexistent/tokenizer.json"),
            &frames,
            None,
            None,
        );
        assert!(
            matches!(result, Err(WorkerError::InvalidPayload(ref m)) if m.contains("malformed RGB frame")),
            "malformed borrowed frame must fail before loading weights"
        );
    }

    /// sc-8903 / F-101: a frames/anchors length mismatch returns `InvalidPayload` (a surfaced
    /// error) instead of the old `assert_eq!` panic that `media_jobs` absorbed as a silent
    /// "degraded" box-fallback. Kept in sync with the MLX twin's test. The length check runs
    /// before any frame decode / weight load, so the nonexistent paths are never touched.
    #[test]
    fn frames_anchors_length_mismatch_returns_invalid_payload() {
        let result = segment_track_blocking(
            PathBuf::from("/nonexistent/model.safetensors"),
            PathBuf::from("/nonexistent/tokenizer.json"),
            vec![
                PathBuf::from("/nonexistent/a.png"),
                PathBuf::from("/nonexistent/b.png"),
            ],
            vec![Some((0.1, 0.1, 0.5, 0.5))], // one anchor for two frames
            None,
            None,
        );
        assert!(
            matches!(result, Err(WorkerError::InvalidPayload(ref m)) if m.contains("length mismatch")),
            "expected InvalidPayload length mismatch, got {result:?}"
        );
    }

    // The pure-helper tests (`normalize_chw`, `mask_box_containment`, `select_object`,
    // `mask_to_frame`) moved to `person_segment_sam3_common` (sc-8847, F-045) — they exercise the
    // backend-neutral math once, compiled on both the MLX and candle lanes.
}
