//! Prepares saved Catalog MP4s before the existing LTX-2.5 training preflight.

use std::{
    fs,
    path::{Path, PathBuf},
};

use sceneworks_core::{
    contracts::{JobSnapshot, JobStatus, ProgressStage},
    hashing::sha256_digest_from_hex,
    memory_anchor::{estimate_ltx25_clip_encoding, AnchorBackend},
    training::{
        ltx_clip::{ClipGeometry, ClipPreparation, AUDIO_ENCODER_COMPONENT, AUDIO_ENCODER_SHA256},
        TrainingPlan,
    },
    training_store::NativeLtxPreparedCache,
};
use serde_json::{json, Value};

use crate::{
    api_client::ApiClient,
    error::{WorkerError, WorkerResult},
    image_jobs::backend_label,
    inference_runtime::converters::ltx::training as native,
    media_jobs::{run_ffmpeg, FfmpegContext},
    paths::resolve_dataset_item_path,
    progress::{no_cancel_ack, run_blocking_with_heartbeat, update_job},
    training_jobs::{training_progress, TrainerLoadInputs},
    Settings,
};

const CANCELED: &str = "LTX-2.5 clip preparation canceled.";

pub(crate) async fn prepare(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    mut plan: TrainingPlan,
    preparation: ClipPreparation,
    engine_id: &str,
) -> WorkerResult<(TrainingPlan, Vec<Value>)> {
    let audio = plan
        .extra
        .get("__portableAuxPaths")
        .and_then(|paths| paths[AUDIO_ENCODER_COMPONENT].as_str())
        .map(PathBuf::from)
        .ok_or_else(|| invalid("Install or update LTX-2.5 Q4 in Models to prepare saved clips."))?;
    let spec = TrainerLoadInputs::resolve(settings, &plan, engine_id)?.load_spec(engine_id, "f32");
    let dataset_root =
        resolve_dataset_item_path(settings, &plan.dataset.root_path, ".", "Saved clip dataset")?;
    let workflow = match preparation.workflow.as_str() {
        "t2v_lora" => native::Ltx25ClipWorkflow::TextToVideo,
        "i2v_lora" => native::Ltx25ClipWorkflow::ImageToVideo,
        _ => return Err(invalid("Unsupported native LTX-2.5 clip workflow.")),
    };
    let cancel = gen_core::CancelFlag::new();
    let task_cancel = cancel.clone();
    let task_api = api.clone();
    let task_settings = settings.clone();
    let job_id = job.id.clone();
    let runtime = tokio::runtime::Handle::current();
    // Keep device model construction and all forwards on a single native worker thread. FFmpeg and
    // API calls still use their usual async cancellation and progress mechanisms.
    let task = crate::load_progress::spawn_blocking(move || {
        let cancel = task_cancel;
        let api = task_api;
        let settings = task_settings;
        let mut encoder = None;
        let mut initial_encoder_residency = None;
        let mut receipts = Vec::new();
        let total = preparation.items.len();
        let backend = backend_label(&settings.gpu_id);
        for (index, clip) in preparation.items.into_iter().enumerate() {
            let check_canceled = || -> WorkerResult<()> {
                let state: JobSnapshot =
                    runtime.block_on(api.get_json(&format!("/api/v1/jobs/{job_id}")))?;
                if cancel.is_cancelled() || state.cancel_requested {
                    return Err(WorkerError::Canceled(CANCELED.into()));
                }
                Ok(())
            };
            check_canceled()?;
            let item = &mut plan.dataset.items[clip.item_index];
            let geometry = native::Ltx25ClipGeometry {
                width: clip.geometry.width,
                height: clip.geometry.height,
                frames: clip.geometry.frames,
                fps_numerator: clip.geometry.fps,
                fps_denominator: 1,
            };
            let source = resolve_dataset_item_path(
                &settings,
                &plan.dataset.root_path,
                &item.image_path,
                "Saved clip",
            )?;
            let media_digest = sha256_digest_from_hex(&clip.media_sha256)
                .ok_or_else(|| invalid("The saved clip has an invalid fingerprint."))?;
            runtime.block_on(update_job(
                &api,
                &job_id,
                training_progress(
                    JobStatus::Preparing,
                    ProgressStage::Preparing,
                    0.01 + 0.03 * index as f64 / total as f64,
                    &format!("Preparing clip {} of {total}.", index + 1),
                    None,
                    backend,
                ),
            ))?;
            let scratch = tempfile::Builder::new().prefix("ltx-clip-").tempdir()?;
            let input = scratch.path().join("source.mp4");
            let minimum_free = fs::metadata(&source)?
                .len()
                .saturating_add(geometry.raw_video_bytes().map_err(invalid)? as u64)
                .saturating_add(256 * 1024 * 1024);
            if sceneworks_core::disk::disk_free_bytes(scratch.path())? < minimum_free {
                return Err(invalid("The temporary volume lacks space to decode this saved clip. Free space and retry."));
            }
            crate::refmod_media::copy_media_fingerprinted(
                &source,
                &input,
                &clip.media_sha256,
                &format!("Saved LTX-2.5 clip {}", clip.item_id),
                &|| cancel.is_cancelled(),
                CANCELED,
            )?;
            let context = FfmpegContext::new(&api, &settings, &job_id, CANCELED)
                .leaving_cancel_to_caller()
                .with_local_cancel(&cancel);
            let (rgb24, audio_track) =
                runtime.block_on(decode(&input, scratch.path(), geometry, context))?;
            check_canceled()?;
            if encoder.is_none() {
                let loaded = native::Ltx25ClipEncoder::load_with_cancel(&spec, &audio, &cancel)
                    .map_err(|error| native_error("LTX-2.5 clip encoder load failed", error))?;
                encoder = Some(crate::DeviceOwned::new(loaded));
            }
            let encoder = encoder.as_mut().expect("encoder was loaded above");
            let input = native::Ltx25ClipInput {
                geometry,
                rgb24: &rgb24,
                audio: Some(&audio_track),
                caption: &item.caption,
                workflow,
                source_sha256: media_digest,
            };
            let expected = encoder.fingerprint(&input).map_err(invalid)?;
            if expected.audio_encoder_sha256 != AUDIO_ENCODER_SHA256 {
                return Err(invalid(
                    "The installed LTX-2.5 audio encoder has changed. Update the Q4 installation.",
                ));
            }
            let cache =
                NativeLtxPreparedCache::open(&dataset_root, &clip.item_id, &expected.fingerprint)?;
            let cached = cache.lookup()?;
            let reused = cached.is_some();
            let (bundle, memory_admission) = if let Some(cached) = cached {
                (cached, None)
            } else {
                // The prior clip's retained weights already consume free memory and also
                // appear in the full measured peak. Credit only this encoder's own growth.
                let residency = encoder_residency_bytes();
                let retained_bytes = residency
                    .zip(initial_encoder_residency)
                    .map_or(0, |(resident, initial)| resident.saturating_sub(initial));
                if initial_encoder_residency.is_none() {
                    initial_encoder_residency = residency;
                }
                let admission = runtime.block_on(admit_encoder(
                    &settings,
                    clip.geometry,
                    &expected,
                    retained_bytes,
                ))?;
                check_canceled()?;
                let staged = scratch.path().join("bundle.safetensors");
                let actual = encoder
                    .prepare(&input, &staged, &cancel)
                    .map_err(|error| native_error("LTX-2.5 clip encoding failed", error))?;
                if actual != expected {
                    return Err(invalid(
                        "LTX-2.5 preparation identity changed during encoding.",
                    ));
                }
                check_canceled()?;
                (cache.install(&staged)?, Some(admission))
            };
            item.extra.insert(
                "ltxPreparedBundlePath".to_owned(),
                json!(cache.relative_path()),
            );
            item.extra
                .insert("ltxPreparedBundleSize".to_owned(), json!(bundle.size));
            item.extra
                .insert("ltxPreparedBundleSha256".to_owned(), json!(bundle.sha256));
            receipts.push(json!({
                "itemId": clip.item_id, "mediaSha256": clip.media_sha256, "caption": item.caption,
                "fingerprint": expected.fingerprint, "bundleSha256": bundle.sha256, "reused": reused,
                "geometry": expected.geometry, "videoEncoderSha256": expected.video_encoder_sha256,
                "audioEncoderSha256": expected.audio_encoder_sha256, "videoConfigSha256": expected.video_config_sha256,
                "workflow": workflow.trainer_id(), "memoryAdmission": memory_admission,
            }));
            let label = if reused {
                "Reused prepared clip"
            } else {
                "Prepared clip"
            };
            runtime.block_on(update_job(
                &api,
                &job_id,
                training_progress(
                    JobStatus::Preparing,
                    ProgressStage::Preparing,
                    0.01 + 0.03 * (index + 1) as f64 / total as f64,
                    &format!("{label} {} of {total}.", index + 1),
                    None,
                    backend,
                ),
            ))?;
            check_canceled()?;
        }
        Ok((plan, receipts))
    });
    run_blocking_with_heartbeat(
        api,
        settings,
        &job.id,
        Some(cancel),
        CANCELED,
        "LTX-2.5 clip preparation",
        no_cancel_ack(),
        task,
    )
    .await
}

#[cfg(target_os = "macos")]
fn encoder_residency_bytes() -> Option<u64> {
    crate::inference_runtime::mlx::clear_cache();
    Some(crate::inference_runtime::mlx::active_memory_bytes())
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn encoder_residency_bytes() -> Option<u64> {
    crate::inference_runtime::cuda::release_cuda_backend_cache_after_evict();
    crate::inference_runtime::cuda::current_pool_reserved_bytes()
}

#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
fn candle_encoder_budget_bytes(vram: crate::fit_gate::VramBudget, retained_bytes: u64) -> u64 {
    let bytes = |gib: f64| (gib.max(0.0) * 1024f64.powi(3)) as u64;
    crate::fit_gate::with_reclaimable_bytes(
        bytes(vram.free_gb),
        bytes(vram.total_gb),
        retained_bytes,
    )
    .saturating_sub(bytes(crate::fit_gate::dedicated_vram_reserve().gb))
}

async fn admit_encoder(
    settings: &Settings,
    geometry: ClipGeometry,
    receipt: &native::Ltx25PreparedReceipt,
    retained_bytes: u64,
) -> WorkerResult<Value> {
    use crate::admission::budget;
    #[cfg(target_os = "macos")]
    let backend = AnchorBackend::Mlx;
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let backend = AnchorBackend::Candle;
    let estimate = estimate_ltx25_clip_encoding(
        backend, geometry, &receipt.video_encoder_sha256, &receipt.video_config_sha256,
        &receipt.audio_encoder_sha256,
    ).ok_or_else(|| invalid(
        "This LTX-2.5 clip encoder has no matching memory measurements. Update LTX-2.5 Q4 in Models or attach prepared bundles.",
    ))?;
    #[cfg(target_os = "macos")]
    let available = budget::probe_mlx_working_set_components(retained_bytes)
        .map_err(invalid)?
        .effective_bytes()
        .min(
            budget::probe_macos_available_unified_bytes()
                .await
                .ok_or_else(|| {
                    invalid("Could not measure available memory for LTX-2.5 clip preparation.")
                })?
                .saturating_add(retained_bytes),
        );
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let available = {
        let vram = budget::probe_candle_vram_budget_fresh(&settings.gpu_id)
            .await
            .map_err(invalid)?;
        candle_encoder_budget_bytes(vram, retained_bytes)
    };
    let effective = if settings.gpu_memory_limit_bytes == 0 {
        available
    } else {
        available.min(settings.gpu_memory_limit_bytes)
    };
    // The materialized F32 RGB input is also a direct lower bound, independent of the estimate.
    let minimum_rgb = (receipt.geometry.raw_video_bytes().map_err(invalid)? as u64)
        .checked_mul(std::mem::size_of::<f32>() as u64)
        .ok_or_else(|| invalid("Saved LTX-2.5 clip RGB allocation is too large."))?;
    let required_bytes = estimate.estimated_bytes.max(minimum_rgb);
    tracing::info!(
        gpu = %settings.gpu_id,
        width = geometry.width,
        height = geometry.height,
        frames = geometry.frames,
        required_bytes,
        available_bytes = effective,
        anchor_bytes = estimate.observed_anchor_bytes,
        memory_evidence = estimate.evidence_url,
        "LTX-2.5 clip encoder memory admission"
    );
    if required_bytes > effective {
        use sceneworks_core::display_util::format_bytes;
        return Err(invalid(format!(
            "LTX-2.5 clip preparation estimates {} device memory for {}×{}×{} and has {} available. Build a smaller clip or use a worker with more available memory.",
            format_bytes(required_bytes), geometry.width, geometry.height, geometry.frames, format_bytes(effective)
        )));
    }
    Ok(json!({
        "backend": backend.as_key(),
        "estimate": estimate,
        "requiredBytes": required_bytes,
        "availableBytes": effective,
        "residentCreditBytes": retained_bytes,
    }))
}

fn native_error(context: &str, error: gen_core::Error) -> WorkerError {
    match error {
        gen_core::Error::Canceled => WorkerError::Canceled(CANCELED.to_owned()),
        error => crate::generation_error(context, error),
    }
}

fn invalid(error: impl std::fmt::Display) -> WorkerError {
    WorkerError::InvalidPayload(error.to_string())
}

async fn decode(
    input: &Path,
    scratch: &Path,
    geometry: native::Ltx25ClipGeometry,
    context: FfmpegContext<'_>,
) -> WorkerResult<(Vec<u8>, gen_core::AudioTrack)> {
    let raw_bytes = geometry.raw_video_bytes().map_err(invalid)?;
    let pcm_frames = geometry.audio_samples_per_channel().map_err(invalid)?;
    let host_bytes = (raw_bytes as u64)
        .saturating_mul(5)
        .saturating_add(256 * 1024 * 1024);
    #[cfg(target_os = "macos")]
    let available = crate::admission::budget::probe_macos_available_unified_bytes().await;
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let available = crate::admission::budget::probe_host_available_bytes().await;
    if available.is_none_or(|available| available < host_bytes) {
        return Err(invalid("Not enough available host memory for this clip. Build a smaller LTX-2.5 clip and retry."));
    }
    let rgb = scratch.join("clip.rgb24");
    let wav = scratch.join("clip.wav");
    let common = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-protocol_whitelist",
        "file,pipe",
        "-f",
        "mov",
        "-enable_drefs",
        "0",
        "-use_absolute_path",
        "0",
        "-noautorotate",
        "-i",
    ]
    .map(str::to_owned)
    .into_iter()
    .chain([input.display().to_string()])
    .collect::<Vec<_>>();
    let mut video = common.clone();
    video.extend(
        [
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-frames:v",
        ]
        .map(str::to_owned),
    );
    video.extend([(geometry.frames + 1).to_string(), rgb.display().to_string()]);
    run_ffmpeg(video, Some(context)).await?;
    if fs::metadata(&rgb)?.len() != raw_bytes as u64 {
        return Err(invalid(
            "Saved clip did not decode to its verified frame count and dimensions.",
        ));
    }
    let mut audio = common;
    audio.extend(["-map", "0:a:0", "-vn", "-sn", "-dn", "-af"].map(str::to_owned));
    audio.push(format!("aresample=16000:async=1:first_pts=0,apad=whole_len={pcm_frames},atrim=end_sample={pcm_frames}"));
    audio.extend(["-ac", "2", "-ar", "16000", "-c:a", "pcm_f32le"].map(str::to_owned));
    audio.push(wav.display().to_string());
    run_ffmpeg(audio, Some(context)).await?;
    if fs::metadata(&wav)?.len() > (pcm_frames as u64 * 8 + 4096) {
        return Err(invalid(
            "Saved clip audio exceeded the verified sample clock.",
        ));
    }
    let pcm = crate::audio_jobs::read_wav_f32(&wav)?;
    if pcm.sample_rate != 16_000 || pcm.channels != 2 || pcm.samples.len() != pcm_frames * 2 {
        return Err(invalid(
            "Saved clip audio did not match its verified sample clock.",
        ));
    }
    Ok((fs::read(rgb)?, pcm))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit_gate::VramBudget;

    #[test]
    fn warm_clip_budget_does_not_charge_the_same_owned_cuda_bytes_twice() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let cold = VramBudget {
            total_gb: 8.0,
            free_gb: 7.0,
        };
        let warm = VramBudget {
            total_gb: 8.0,
            free_gb: 5.0,
        };
        let retained = 2 * GIB;
        let required = candle_encoder_budget_bytes(cold, 0);

        assert!(candle_encoder_budget_bytes(warm, 0) < required);
        assert_eq!(candle_encoder_budget_bytes(warm, retained), required);
        assert!(candle_encoder_budget_bytes(warm, 8 * GIB) < 8 * GIB);
    }
}
