use super::*;

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn extend_capabilities_unique(
    target: &mut Vec<WorkerCapability>,
    capabilities: impl IntoIterator<Item = WorkerCapability>,
) {
    for capability in capabilities {
        if !target.contains(&capability) {
            target.push(capability);
        }
    }
}

/// Parse a comma-separated GPU id selector (e.g. `"0,1"` for TP=2) into trimmed non-empty ids.
pub(crate) fn parse_gpu_id_list(gpu_id: &str) -> Vec<&str> {
    gpu_id
        .split(',')
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .collect()
}

/// Primary single GPU id from a selector (returns `"0"` for `"0,1"` and `gpu_id` for `"0"`).
pub(crate) fn primary_gpu_id(gpu_id: &str) -> &str {
    parse_gpu_id_list(gpu_id)
        .into_iter()
        .next()
        .unwrap_or(gpu_id)
}

/// Return the two explicit GPU ids when `gpu_id` names a distinct 2-GPU pair (e.g. `"0,1"`).
pub(crate) fn explicit_tp2_gpu_pair(gpu_id: &str) -> Option<(&str, &str)> {
    let ids = parse_gpu_id_list(gpu_id);
    if ids.len() >= 2 && ids[0] != ids[1] {
        Some((ids[0], ids[1]))
    } else {
        None
    }
}

pub(crate) async fn discover_gpu(settings: &Settings, health: &GpuHealth) -> DiscoveredGpu {
    let requested_gpu_id = primary_gpu_id(settings.gpu_id.as_str());
    if is_cpu_worker(requested_gpu_id) {
        return cpu_gpu();
    }
    // Apple-Silicon native MLX GPU worker (epic 3018): an explicit `mlx` gpu id
    // selects the in-process mlx-gen engine. Kept off the `auto`/nvidia paths so
    // the existing macOS CPU utility worker is unaffected; the desktop launch +
    // routing wiring that selects `mlx` lands in sc-3021/sc-3032.
    #[cfg(target_os = "macos")]
    if requested_gpu_id == "mlx" {
        // The worker's advertised capabilities are derived from the linked engine
        // registry + the enabled tensor backends in `settings` (sc-3723).
        let mut gpu = mlx_gpu(settings);
        // Seed the registration with a live snapshot so the worker shows
        // memory/load immediately, mirroring the nvidia path (heartbeats refresh
        // it). `query_mlx_utilization` reads Apple-Silicon unified-memory + GPU
        // load from the same unprivileged probes the retired Python mps worker used.
        gpu.utilization = query_mlx_utilization().await;
        return gpu;
    }
    let gpus = discover_gpus().await;
    let gpu = if requested_gpu_id.is_empty() || requested_gpu_id == "auto" {
        gpus.into_iter().next().unwrap_or_else(cpu_gpu)
    } else {
        gpus.into_iter()
            .find(|gpu| gpu.id == requested_gpu_id)
            .unwrap_or_else(|| fallback_gpu(requested_gpu_id))
    };
    // Selected-GPU compute-capability probe for the INT8-ConvRot sm_89 gate (sc-9300), the NVFP4
    // sm_120 gate, and request-scoped calibration evidence. Never borrow another visible GPU's cap.
    // (sc-11042). Probed here (the async discovery) and threaded into the sync
    // `with_candle_capabilities` — the worker has no nvml, so this is a bounded
    // `nvidia-smi --query-gpu=compute_cap` subprocess like the utilization query.
    // Only meaningful on the candle lane; a cheap no-op probe on CPU / non-NVIDIA (returns `None`).
    let compute_cap = nvidia_compute_cap(&gpu.id).await;
    // Publish the probed cap for the SYNC tier-select path (sc-11042). `discover_gpu` runs once at
    // startup (`lib.rs`) BEFORE the job-claim loop, so every generation resolves against a populated
    // value; a worker that somehow never probed reads `None` and is treated as NVFP4-INELIGIBLE
    // (fail-safe: the tier falls back rather than routing an FP4 load at hardware that can't run it).
    //
    // Skipped while the GPU is UNUSABLE (sc-16260). `cache_compute_cap` is first-call-wins by
    // design, and sc-16260 gave `discover_gpu` a second caller: the recovery re-check. Caching an
    // unhealthy startup's probe would therefore be permanent — and on a host whose driver stack
    // was still coming up, `nvidia-smi` can be unready too, so that permanent value would be the
    // fail-safe `None`. The worker would recover, re-advertise everything, and still hide the
    // NVFP4/ConvRot tiers for the rest of the process. Deferring means the recovery pass makes the
    // first (and correct) call. An unhealthy worker publishing no cap is right anyway: it routes
    // nothing, so there is no tier decision for it to inform.
    if health.is_usable() {
        cache_compute_cap(compute_cap);
    }
    with_candle_capabilities(gpu, settings, compute_cap, health)
}

/// Light up the Windows/CUDA candle SDXL lane on the discovered nvidia GPU (epic 3672, sc-3678).
/// When the candle backend is enabled, extend the GPU's advertised capabilities with the
/// registry-DERIVED core (`engines::registry_capabilities` → `image_generate` / `video_generate`
/// from the linked candle generator descriptors, plus `lora_train` + `lora_train_execute` from the
/// linked candle trainers — sc-7817) plus a `candle` marker capability. The marker lets the API
/// routing gate (`jobs_store::worker_supports_job`) recognize this worker and confine each lane to
/// the candle-served shapes (txt2img/txt2video, the candle-trainable kernels, …); every unsupported
/// shape is refused and remains queued. Mirrors the macOS `mlx_gpu` derivation, but bolted onto
/// the real nvidia GPU descriptor rather than a sentinel id.
///
/// All-targets signature so `discover_gpu` is uniform; a no-op everywhere except the Windows candle
/// build with `backend_candle_enabled`, so production routing is unchanged until the lane is on.
///
/// **A failed startup CUDA preflight withholds this entire block (sc-16260).** `health` is the
/// verdict of `preflight::cuda_preflight`, run once at GPU-worker startup by
/// `crate::cuda_startup_health`. When the driver stack is unusable, every capability advertised
/// below is one this worker is *certain* to fail — the generation would die at the first model
/// load with the same `DriverError` the probe already saw. Withholding them degrades the worker
/// so `jobs_store::worker_supports_job` refuses every generation job and the work stays QUEUED for
/// a host that gets fixed instead of being claimed and failed one job at a time.
///
/// **The `candle` LANE MARKER is kept even when unhealthy — that is load-bearing, not an
/// oversight.** The marker says "this host serves the candle lane", not "this worker can run your
/// job", and two things read it that way:
///
///   * `jobs_store::fail_stranded_candle_jobs` treats "no live worker advertising `candle`" as
///     candle being *unavailable* and TERMINALLY FAILS every queued candle-eligible job after the
///     grace window — with a `candle_unavailable: ... confirm the candle worker is running`
///     message that is both wrong (it is running) and silent about the driver. Since
///     `SCENEWORKS_CANDLE_REQUIRED=1` ships in `docker-compose.yml`, `docker/rust.Dockerfile` and
///     the desktop, dropping the marker would convert this story's "jobs wait for a fixed host"
///     into "jobs fail en masse with a misleading error" — the exact opposite of AC 2.
///   * `appHelpers::isPlaceholderOnlyGpuWorker` matches the bare `[placeholder, gpu, nvidia]`
///     triple, and `App.jsx` filters those workers out of `visibleWorkers` entirely. Without the
///     marker the Queue screen would render "No GPU workers registered" for a worker that is
///     registered, heartbeating and reporting exactly why it cannot work — hiding the remedy this
///     story exists to surface.
///
/// The marker routes nothing on its own: every candle branch in `worker_supports_job` falls
/// through to the advertised-capability check, which now fails for every job type, and the
/// `WorkerStatus::Unhealthy` backstop refuses the claim before that. So the marker buys the two
/// behaviours above at no routing cost.
///
/// The routing consequence is deliberately paired with the visible one: the same verdict puts the
/// worker in `WorkerStatus::Unhealthy` with the remedy attached, because a worker that silently
/// advertises nothing while reporting "Ready" would leave an operator staring at a stalled queue.
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(unused_mut, unused_variables)
)]
pub(crate) fn with_candle_capabilities(
    mut gpu: DiscoveredGpu,
    settings: &Settings,
    compute_cap: Option<f32>,
    health: &GpuHealth,
) -> DiscoveredGpu {
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    if settings.backend_candle_enabled && gpu.capabilities.contains(&WorkerCapability::Gpu) {
        let derived = crate::engines::registry_capabilities(settings);
        if !derived.is_empty() {
            // sc-16260: an unusable GPU advertises the lane marker and NOTHING ELSE. Every
            // capability below names work this worker would be certain to fail — the generation
            // would die at the first model load with the same `DriverError` the probe already saw
            // — so none of them may be claimed. Returning here rather than filtering afterwards
            // means a capability added below is withheld by construction, with no second list to
            // keep in sync. See the doc comment for why the marker itself stays.
            if !health.is_usable() {
                gpu.capabilities
                    .push(WorkerCapability::Unknown("candle".to_owned()));
                return gpu;
            }
            extend_capabilities_unique(&mut gpu.capabilities, derived);
            // Advanced video generation is routed through production video-engine predicates,
            // not the generic descriptor modality: Candle's Wan-VACE/SCAIL providers serve
            // replace_person, extend_clip, and video_bridge, but `registry_capabilities` can only
            // derive the coarse `video_generate` capability. Advertise the three concrete job
            // types so scheduler eligibility, worker claiming, and the rich descriptor mappings
            // describe the same executable surface. Per-model/mode routing remains fail-closed in
            // `jobs_store::video_job_is_candle_eligible`; advertising these capabilities does not
            // admit unsupported video models.
            extend_capabilities_unique(
                &mut gpu.capabilities,
                [
                    WorkerCapability::VideoExtend,
                    WorkerCapability::VideoBridge,
                    WorkerCapability::PersonReplace,
                ],
            );
            // Plain Image Edit (sc-5487, epic 5480): the distinct `image_edit` job type
            // (`mode == "edit_image"` + `sourceAssetId`, epic 2427) runs the bespoke candle edit lanes
            // (SdxlEdit / Flux2Edit / QwenEdit) via `run_image_generate_job`, which dispatches by payload
            // model+mode, not job type. Like the MLX carve-out (`mlx_gpu`), `image_edit` is NOT derivable
            // from a single generator descriptor (`registry_capabilities` only emits `image_generate`),
            // so advertise it explicitly — otherwise the candle worker never claims an edit job and the
            // API enforce-fails it `candle_unsupported`. The routing gate confines the claim to the
            // candle-eligible edit models (`image_job_is_candle_eligible`); unsupported edit models
            // are refused and remain queued.
            extend_capabilities_unique(&mut gpu.capabilities, [WorkerCapability::ImageEdit]);
            // SenseNova-U1 VQA + Document-Studio interleave (sc-5501) run off the `Generator`
            // registry via the concrete candle `T2iModel::{vqa, interleave_gen}` (their text /
            // text+image output the neutral contract can't express), so they are NOT in
            // `registry_capabilities`. Advertise them explicitly — the candle SenseNova provider is
            // owned by `runtime-cuda`, and the routing gate confines them to the
            // SenseNova-U1 ids (`understanding_job_is_mlx_eligible`).
            extend_capabilities_unique(
                &mut gpu.capabilities,
                [
                    WorkerCapability::ImageVqa,
                    WorkerCapability::ImageInterleave,
                ],
            );
            // Image + video upscaling (sc-5928 SeedVR2 + sc-5499 Real-ESRGAN, epic 4811 / epic 5482):
            // off-Mac the candle worker serves `image_upscale` for BOTH Real-ESRGAN (`ort`/CUDA in
            // `upscale_jobs`, the off-Mac sibling of the Mac CoreML path — sc-5499) and SeedVR2
            // (`candle-gen-seedvr2`, bundled under backend-candle, via `crate::inference_runtime::load("seedvr2")`),
            // AND the net-new SeedVR2 `video_upscale`. These are job-type capabilities (not a generation
            // modality), so they aren't in `registry_capabilities`; advertise them explicitly. The
            // routing gate (`upscale_job_is_candle_eligible` / `video_upscale_job_is_candle_eligible`)
            // admits Real-ESRGAN + SeedVR2; only `aura-sr` has no candle path (dropped as an offered
            // engine, sc-3668 / sc-5499) and remains queued if submitted defensively.
            extend_capabilities_unique(
                &mut gpu.capabilities,
                [
                    WorkerCapability::ImageUpscale,
                    WorkerCapability::VideoUpscale,
                    WorkerCapability::DatasetUpscale,
                ],
            );
            // SCRFD 5-point face-landmark extraction (sc-5497, epic 5482): the candle SCRFD/ArcFace face
            // stack (`candle-gen-face`, the InstantID/PuLID detector reused directly from kps_jobs.rs)
            // serves `kps_extract` for the Key Point Library "extract kps from this image" flow — the
            // off-Mac sibling of the native-MLX path. A job-type capability (not a generation modality),
            // so it isn't in `registry_capabilities`; advertise it explicitly. The candle face stack is
            // the off-Mac native path, so a build without it leaves the job queued.
            extend_capabilities_unique(&mut gpu.capabilities, [WorkerCapability::KpsExtract]);
            // Dataset Doctor face pass (sc-6538): the off-Mac sibling of the macOS face stack — the
            // candle SCRFD/ArcFace stack (`candle-gen-face`, reused from kps_jobs.rs) embeds the largest
            // face of each Person-dataset image. A job-type capability (not a generation modality), so
            // it isn't in `registry_capabilities`; advertise it explicitly, like kps_extract.
            extend_capabilities_unique(
                &mut gpu.capabilities,
                [WorkerCapability::DatasetFaceAnalysis],
            );
            // On-demand face-likeness compare (sc-4415): the off-Mac sibling of the macOS face stack —
            // the candle SCRFD/ArcFace stack scores a candidate asset against a source identity
            // reference. A job-type capability (not a generation modality), so it isn't in
            // `registry_capabilities`; advertise it explicitly, like dataset_face_analysis.
            extend_capabilities_unique(
                &mut gpu.capabilities,
                [WorkerCapability::FaceLikenessCompare],
            );
            // SDXL-family tile detail and SAM3 box smart-select are bespoke job surfaces rather
            // than registry modalities, so advertise the concrete handlers explicitly. The SAM3
            // handler rejects point prompts before I/O because the pinned Candle provider exposes
            // box PVS only; the capability truthfully advertises the executable box surface.
            extend_capabilities_unique(
                &mut gpu.capabilities,
                [
                    WorkerCapability::ImageDetail,
                    WorkerCapability::ImageSegment,
                ],
            );
            // Iris-3B monocular depth (sc-25682): `runtime-cuda` links `candle-gen-iris`, whose
            // depth task `depth_jobs::run_image_depth_job` loads from the installed `depth/` export.
            // A job-type capability (the depth task is not a registry modality), advertised
            // explicitly like smart-select.
            extend_capabilities_unique(&mut gpu.capabilities, [WorkerCapability::ImageDepth]);
            // DLSS 5 (SW-F396): only when the desktop shell's setup check passed for THIS GPU. The
            // card floor is checked again here so the spawn environment alone can't advertise it.
            if compute_cap.is_some_and(|cap| cap >= sceneworks_core::dlss5::MIN_COMPUTE_CAP)
                && crate::dlss5_jobs::Dlss5Tool::for_gpu(&gpu.id).is_some()
            {
                extend_capabilities_unique(&mut gpu.capabilities, [WorkerCapability::ImageDlss5]);
            }
            // DWPose whole-body pose detection (sc-5496, epic 5482): the off-Mac sibling of the macOS
            // `ort`/CoreML path (sc-3487) — the same RTMW detector via `pose_jobs::run_pose_detect_job`
            // with the CUDA execution provider, serving `pose_detect` for the Pose Library "create from
            // photo" flow + InstantID pose conditioning. A job-type capability (not a generation modality),
            // so it isn't in `registry_capabilities`; advertise it explicitly. The candle RTMW stack is
            // the off-Mac native path, so a build without it leaves the job queued.
            extend_capabilities_unique(&mut gpu.capabilities, [WorkerCapability::PoseDetect]);
            // YOLO11 person detection + selected-person ByteTrack tracking (sc-5498, epic 5482):
            // the off-Mac sibling of the macOS native-MLX path (sc-3633/sc-3634) — `yolo11m.onnx`
            // via `ort`/CUDA in `person_jobs` + the pure-Rust SORT/ByteTrack in `person_track`,
            // serving `person_detect` (Replace-Person candidate boxes) + `person_track` (the
            // reusable selected-person track). Job-type capabilities (not generation modalities),
            // so they aren't in `registry_capabilities`; advertise them explicitly. The candle
            // YOLO11/ByteTrack stack is the off-Mac native path, and `media_jobs::run_candle_segmenter`
            // adds SAM3 masks to tracked people (sc-8847 / sc-8833), so off-Mac tracks are not
            // box-only.
            extend_capabilities_unique(
                &mut gpu.capabilities,
                [
                    WorkerCapability::PersonDetect,
                    WorkerCapability::PersonTrack,
                ],
            );
            // Pure audio synthesis (SceneWorks Audio Studio, epic 13400 / sc-13404): audio is
            // candle-native on every platform, and `runtime-cuda` ships the same audio lane default-on
            // as `runtime-macos` — so the off-Mac candle worker serves `audio_generate` too when the
            // lane is linked (`inference_runtime::audio()`). Advertised explicitly like the mlx worker's
            // carve-out (the audio generators live in a separate registry from the media graph
            // `registry_capabilities` iterates); a build without the lane never advertises it.
            if crate::inference_runtime::audio().is_some() {
                extend_capabilities_unique(
                    &mut gpu.capabilities,
                    [WorkerCapability::AudioGenerate],
                );
            }
            // The lane marker the routing gate keys off (mirrors the existing `nvidia` marker).
            gpu.capabilities
                .push(WorkerCapability::Unknown("candle".to_owned()));
            // Krea 2 INT8-ConvRot eligibility marker (sc-9300, epic 9083). Advertised ONLY when this
            // candle worker's GPU clears the sm_89 compute-cap floor (the online-rotation IGEMM path;
            // the candle-gen engine hard-floors it via `ensure_int8_floor` too). Bundling the candle
            // lane (this block only runs under `backend_candle_enabled`) with the compute-cap check
            // into one advertised capability lets the api/web picker HIDE the `int8-convrot` tier on
            // an ineligible card (macOS/MLX never reaches here; a pre-Ada NVIDIA GPU probes < 8.9) —
            // graceful, rather than only erroring at generate time. Per-tier VRAM is the manifest's
            // separate memory-eligibility gate, like every other tier.
            if compute_cap_meets_int8_convrot(compute_cap) {
                gpu.capabilities.push(WorkerCapability::Unknown(
                    INT8_CONVROT_CAPABILITY.to_owned(),
                ));
            }
            // Krea 2 W4A8 eligibility marker (SW-6135, feature SW-F287). Same shape as `int8_convrot`:
            // advertised ONLY when this candle (CUDA) worker's GPU clears the sm_80 floor of the int8
            // `mma.sync` tensor-core instruction the fused W4A8 GEMM issues (the inference loader
            // refuses the tier below it too, typed). The web picker shows the `w4a8` tier only when a
            // live worker advertises this.
            if compute_cap_meets_w4a8(compute_cap) {
                gpu.capabilities
                    .push(WorkerCapability::Unknown(W4A8_CAPABILITY.to_owned()));
            }
            // NVFP4 tier eligibility marker (sc-11042, epic 11037). Advertised ONLY when this candle
            // worker's GPU clears the sm_120 consumer-Blackwell floor (the FP4 tensor cores the
            // cuBLASLt NVFP4 GEMM needs). Exactly the `int8_convrot` shape above: bundling the candle
            // lane with the compute-cap check into one advertised capability lets the api/web picker
            // HIDE the `nvfp4` tier on an ineligible card (macOS/MLX never reaches here; a pre-Blackwell
            // NVIDIA GPU probes < 12.0) rather than only erroring at generate time.
            //
            // NVFP4 is an OPT-IN tier (epic 11037 SC#5): advertising the capability only says the host
            // COULD serve NVFP4 if the user picks it — it never selects NVFP4 for anyone, and never
            // alters what `q4`/`q8`/`bf16` resolve to on this worker.
            if compute_cap_meets_nvfp4(compute_cap) {
                gpu.capabilities
                    .push(WorkerCapability::Unknown(NVFP4_CAPABILITY.to_owned()));
            }
            // These loaders have their own CUDA kernels. Advertise each only after a live
            // compute-capability check and packaged per-tier Candle qualification.
            let dev_id = sceneworks_core::image_request::ideogram46::ID;
            if let (Some(cap), Some(rows)) = (
                compute_cap,
                sceneworks_core::registry::builtin_model_spec(dev_id)
                    .filter(|_| crate::engines::mlx_model(dev_id).is_some())
                    .and_then(|spec| spec.evidence.get("candle"))
                    .and_then(|evidence| evidence.vram_gb_by_tier.as_ref()),
            ) {
                for &(tier, marker, floor) in
                    sceneworks_core::image_request::ideogram46::CANDLE_FORMATS
                {
                    if cap >= floor
                        && rows
                            .get(tier)
                            .and_then(serde_json::Value::as_f64)
                            .is_some_and(|gb| gb > 0.0)
                    {
                        gpu.capabilities
                            .push(WorkerCapability::Unknown(marker.to_owned()));
                    }
                }
            }
            // FLUX 3 publisher FP8R eligibility marker (sc-26241): the linked provider advertises
            // `Quant::Fp8Rowwise` AND the GPU clears its sm_89 floor (the inference
            // `DitFormat::check_device` rule). The scheduler requires it for an FP8R job, so a
            // worker that would refuse the package at load never claims it.
            if fp8r_worker_eligible(compute_cap) {
                gpu.capabilities
                    .push(WorkerCapability::Unknown(FP8R_CAPABILITY.to_owned()));
            }
            // Unlike the older generic NVFP4 marker (used by other families too), this one
            // additionally proves that the linked FLUX 3 provider advertises NVFP4.
            if compute_cap_meets_nvfp4(compute_cap)
                && crate::engines::mlx_model("flux3_klein").is_some_and(|model| {
                    model
                        .descriptor
                        .capabilities
                        .supported_quants
                        .contains(&gen_core::Quant::Nvfp4)
                })
            {
                gpu.capabilities
                    .push(WorkerCapability::Unknown("flux3_nvfp4".to_owned()));
            }
        }
    }
    gpu
}

pub(crate) async fn discover_gpus() -> Vec<DiscoveredGpu> {
    discover_gpus_attempt().await.gpus
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum GpuDiscoveryFailure {
    ExplicitlyDisabled,
    Timeout,
    CommandNotFound,
    LaunchFailed,
    NonZeroExit,
    NoGpusReported,
}

impl GpuDiscoveryFailure {
    pub(crate) fn event_reason(self) -> &'static str {
        match self {
            Self::ExplicitlyDisabled => "explicitly_disabled",
            Self::Timeout => "timeout",
            Self::CommandNotFound => "command_not_found",
            Self::LaunchFailed => "launch_failed",
            Self::NonZeroExit => "nonzero_exit",
            Self::NoGpusReported => "no_gpus_reported",
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct GpuDiscoveryAttempt {
    pub(crate) gpus: Vec<DiscoveredGpu>,
    pub(crate) failure: Option<GpuDiscoveryFailure>,
    pub(crate) retryable: bool,
}

impl GpuDiscoveryAttempt {
    pub(crate) fn success(gpus: Vec<DiscoveredGpu>) -> Self {
        Self {
            gpus,
            failure: None,
            retryable: false,
        }
    }

    pub(crate) fn retryable_failure(failure: GpuDiscoveryFailure) -> Self {
        Self {
            gpus: Vec::new(),
            failure: Some(failure),
            retryable: true,
        }
    }

    pub(crate) fn configured_ids(gpus: Vec<DiscoveredGpu>, failure: GpuDiscoveryFailure) -> Self {
        Self {
            gpus,
            failure: Some(failure),
            retryable: false,
        }
    }

    fn final_failure(failure: GpuDiscoveryFailure) -> Self {
        Self {
            gpus: Vec::new(),
            failure: Some(failure),
            retryable: false,
        }
    }
}

pub(crate) async fn discover_gpus_attempt() -> GpuDiscoveryAttempt {
    let visible_ids = visible_gpu_ids_from_env();
    if visible_ids.as_ref().is_some_and(Vec::is_empty) {
        return GpuDiscoveryAttempt::final_failure(GpuDiscoveryFailure::ExplicitlyDisabled);
    }

    let query = query_nvidia_gpus_attempt().await;
    if let Some(ids) = visible_ids.filter(|ids| !ids.is_empty()) {
        // An explicit NVIDIA_VISIBLE_DEVICES list is itself a positive GPU
        // configuration signal. Preserve the long-standing fallback descriptors
        // when nvidia-smi is still initializing so the supervisor selects GPU
        // children immediately for those configured ids.
        let (discovered, failure) = match query {
            Ok(gpus) if gpus.is_empty() => (gpus, Some(GpuDiscoveryFailure::NoGpusReported)),
            Ok(gpus) => (gpus, None),
            Err(failure) => (Vec::new(), Some(failure)),
        };
        let by_id = discovered
            .into_iter()
            .map(|gpu| (gpu.id.clone(), gpu))
            .collect::<BTreeMap<_, _>>();
        let gpus = ids
            .into_iter()
            .map(|gpu_id| {
                by_id
                    .get(&gpu_id)
                    .cloned()
                    .unwrap_or_else(|| fallback_gpu(&gpu_id))
            })
            .collect();
        return match failure {
            Some(failure) => GpuDiscoveryAttempt::configured_ids(gpus, failure),
            None => GpuDiscoveryAttempt::success(gpus),
        };
    }

    match query {
        Ok(gpus) if !gpus.is_empty() => GpuDiscoveryAttempt::success(gpus),
        Ok(_) => GpuDiscoveryAttempt::retryable_failure(GpuDiscoveryFailure::NoGpusReported),
        Err(failure) => {
            // Missing nvidia-smi on a host with no NVIDIA container configuration
            // is a genuine CPU-only host, so it falls back immediately. A timeout,
            // non-zero driver response, empty output, or other launch failure means
            // the NVIDIA runtime may be present but not ready yet and merits the
            // supervisor's bounded startup retries.
            let configured = nvidia_runtime_configured_from_env();
            if configured || failure != GpuDiscoveryFailure::CommandNotFound {
                GpuDiscoveryAttempt::retryable_failure(failure)
            } else {
                GpuDiscoveryAttempt::final_failure(failure)
            }
        }
    }
}

pub(crate) async fn query_nvidia_gpus() -> Vec<DiscoveredGpu> {
    query_nvidia_gpus_attempt().await.unwrap_or_default()
}

async fn query_nvidia_gpus_attempt() -> Result<Vec<DiscoveredGpu>, GpuDiscoveryFailure> {
    let mut command = Command::new("nvidia-smi");
    command.args([
        "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]);
    let output = run_bounded_command(command, Duration::from_secs(3)).await?;
    Ok(parse_nvidia_smi_gpus(&String::from_utf8_lossy(
        &output.stdout,
    )))
}

pub(crate) async fn run_bounded_command(
    mut command: Command,
    timeout: Duration,
) -> Result<std::process::Output, GpuDiscoveryFailure> {
    // Tokio leaves a spawned child running when its future is dropped unless
    // kill-on-drop is explicit. Discovery is raced against both a timeout and
    // supervisor shutdown, so make either cancellation path reap the in-flight
    // nvidia-smi instead of leaking one process per retry.
    command.kill_on_drop(true);
    match tokio::time::timeout(timeout, command.output()).await {
        Ok(Ok(output)) if output.status.success() => Ok(output),
        Ok(Ok(_)) => Err(GpuDiscoveryFailure::NonZeroExit),
        Ok(Err(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            Err(GpuDiscoveryFailure::CommandNotFound)
        }
        Ok(Err(_)) => Err(GpuDiscoveryFailure::LaunchFailed),
        Err(_) => Err(GpuDiscoveryFailure::Timeout),
    }
}

/// The advertised marker capability meaning "this candle worker can run the Krea 2 INT8-ConvRot
/// variant" (sc-9300, epic 9083). It bundles the two worker-side gates the ConvRot lane needs
/// (locked decision 7): the candle lane (only pushed under `backend_candle_enabled` in
/// [`with_candle_capabilities`]) AND a GPU compute capability >= 8.9 (sm_89 / RTX 40xx+, the online-
/// rotation IGEMM floor the candle-gen engine enforces via `ensure_int8_floor`). The api surfaces
/// this on the worker snapshot and the web picker (`quantTier.js`) shows the `int8-convrot` tier only
/// when a registered worker advertises it — so an ineligible card (macOS/MLX, or a pre-Ada NVIDIA GPU)
/// HIDES the variant gracefully rather than only failing at generate time. The third gate (per-tier
/// VRAM / `candle.minMemoryGb`) rides the existing manifest memory-eligibility path, like every tier.
///
/// Consumed only by the candle-lane capability block in [`with_candle_capabilities`], so gate to the
/// candle build to avoid a dead-code warning in the non-candle (macOS / plain-CUDA) build.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) const INT8_CONVROT_CAPABILITY: &str = "int8_convrot";

/// The minimum NVIDIA compute capability the INT8-ConvRot online-rotation IGEMM path requires
/// (sm_89 / Ada — RTX 40xx and the RTX PRO Blackwell line). Pre-Ada cards (sm_80 A100, sm_86 RTX 30xx)
/// lack the int8 IMMA throughput the path assumes; the candle-gen engine hard-floors it too.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
const INT8_CONVROT_MIN_COMPUTE_CAP: f32 = 8.9;

/// CUDA compute capability for the exact GPU selected by this worker, via
/// `nvidia-smi --query-gpu=compute_cap` (e.g. `8.9`, `12.0`). `None` when nvidia-smi is absent /
/// times out / reports no parseable cap (a non-NVIDIA or CPU worker) — the caller then treats the
/// worker as ConvRot-ineligible. Cheap, bounded (3s) subprocess, matching [`query_nvidia_gpus`]; the
/// `compute_cap` query field is a stable nvidia-smi column (driver R495+, well below any CUDA-12 box).
pub(crate) async fn nvidia_compute_cap(gpu_id: &str) -> Option<f32> {
    let primary = primary_gpu_id(gpu_id);
    if primary.is_empty() || primary == "auto" || primary == "cpu" {
        return None;
    }
    let mut command = Command::new("nvidia-smi");
    command
        .arg(format!("--id={primary}"))
        .args(["--query-gpu=compute_cap", "--format=csv,noheader,nounits"]);
    let output = run_bounded_command(command, Duration::from_secs(3))
        .await
        .ok()?;
    parse_selected_compute_cap(&String::from_utf8_lossy(&output.stdout))
}

pub(crate) fn parse_selected_compute_cap(output: &str) -> Option<f32> {
    output
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())?
        .parse::<f32>()
        .ok()
}

/// Parse the highest `major.minor` compute cap from the `nvidia-smi --query-gpu=compute_cap` CSV
/// (one row per GPU). Ignores blank / unparseable rows; `None` when nothing parses.
#[cfg(test)]
pub(crate) fn parse_max_compute_cap(output: &str) -> Option<f32> {
    output
        .lines()
        .filter_map(|line| line.trim().parse::<f32>().ok())
        .fold(None, |acc, cap| Some(acc.map_or(cap, |m: f32| m.max(cap))))
}

/// Whether a probed compute cap clears the INT8-ConvRot sm_89 floor. `None` (no probe) ⇒ ineligible.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn compute_cap_meets_int8_convrot(cap: Option<f32>) -> bool {
    cap.is_some_and(|c| c >= INT8_CONVROT_MIN_COMPUTE_CAP)
}

/// The advertised marker capability meaning "this candle worker can run the Krea 2 W4A8 tier"
/// (SW-6135). Mirrors [`INT8_CONVROT_CAPABILITY`]: the candle (CUDA) lane plus a GPU compute
/// capability >= [`W4A8_MIN_COMPUTE_CAP`]. Its name is the tier key itself.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) const W4A8_CAPABILITY: &str = sceneworks_core::image_request::W4A8_QUANT_TIER;

/// The W4A8 tier's compute-capability floor: **8.0** (Ampere `sm_80`), the first architecture with
/// the int8 `mma.sync.m16n8k32` tensor-core instruction — the inference `W4A8_COMPUTE_CAP_FLOOR`.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) const W4A8_MIN_COMPUTE_CAP: f32 = 8.0;

/// Whether a probed compute cap clears the W4A8 sm_80 floor. `None` (no probe) ⇒ ineligible.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn compute_cap_meets_w4a8(cap: Option<f32>) -> bool {
    cap.is_some_and(|c| c >= W4A8_MIN_COMPUTE_CAP)
}

/// The advertised marker capability meaning "this candle worker can run the NVFP4 tier" (sc-11042,
/// epic 11037). Mirrors [`INT8_CONVROT_CAPABILITY`]: it bundles the candle lane (only pushed under
/// `backend_candle_enabled` in [`with_candle_capabilities`]) AND a GPU compute capability >= 12.0
/// (consumer Blackwell sm_120 — the FP4 tensor cores the cuBLASLt NVFP4 GEMM dispatches on). The api
/// surfaces it on the worker snapshot and the web picker (`quantTier.js`) shows the `nvfp4` tier only
/// when a registered worker advertises it, so an ineligible host hides the tier gracefully.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) const NVFP4_CAPABILITY: &str = sceneworks_core::contracts::NVFP4_WORKER_CAPABILITY;

/// The minimum NVIDIA compute capability the NVFP4 tier requires: **12.0** (consumer Blackwell
/// sm_120 — RTX PRO 6000 / RTX 50-series), the hardware epic 11037 targets and validates on.
///
/// A FLOOR, matching [`INT8_CONVROT_MIN_COMPUTE_CAP`]'s shape. Note this deliberately excludes
/// **datacenter Blackwell sm_100** (B100/B200, which probes `10.0`): sm_100 *has* FP4 tensor cores,
/// but it is explicitly out of scope for epic 11037 and the lane is neither built for it
/// (`CUDA_COMPUTE_CAP=120` emits sm_120 SASS + compute_120 PTX, not sm_100) nor validated on it — so
/// `10.0 < 12.0` keeps it off the tier by construction rather than by accident.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) const NVFP4_MIN_COMPUTE_CAP: f32 = 12.0;

/// Whether a probed compute cap clears the NVFP4 sm_120 floor. `None` (no probe — CPU / non-NVIDIA /
/// nvidia-smi absent) ⇒ ineligible, so an unprobed host never routes an FP4 load at hardware that
/// can't run it.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn compute_cap_meets_nvfp4(cap: Option<f32>) -> bool {
    cap.is_some_and(|c| c >= NVFP4_MIN_COMPUTE_CAP)
}

/// The advertised marker capability meaning "this candle worker can run a publisher FP8 rowwise
/// package" (sc-26241). Its name is the request tier key the scheduler requires for such a job
/// ([`sceneworks_core::image_request::Flux3Tier::required_worker_capability`]).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) const FP8R_CAPABILITY: &str = sceneworks_core::image_request::FP8R_QUANT_TIER;

/// The FP8R device floor: compute capability 8.9 (Ada), mirroring the inference
/// `DitFormat::check_device` rule for `Fp8Rowwise`.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) const FP8R_MIN_COMPUTE_CAP: f32 = 8.9;

/// Whether this worker can run FP8R: its GPU clears the floor AND the linked FLUX 3 provider
/// advertises the tier (only the CUDA build does). `None` (no probe) ⇒ ineligible.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn fp8r_worker_eligible(cap: Option<f32>) -> bool {
    cap.is_some_and(|c| c >= FP8R_MIN_COMPUTE_CAP)
        && crate::engines::mlx_model("flux3_klein").is_some_and(|model| {
            model
                .descriptor
                .capabilities
                .supported_quants
                .contains(&gen_core::Quant::Fp8Rowwise)
        })
}

/// Process-wide cache of the selected GPU's startup compute-cap probe, published by [`discover_gpu`].
///
/// The NVFP4 tier gate (sc-11042) is consulted from the SYNC tier-select path (`image_jobs/base.rs`),
/// which has no async context to re-probe `nvidia-smi` from and must not spawn a subprocess per job.
/// `discover_gpu` already probes the cap once at startup, before the job-claim loop, so caching that
/// value here gives the resolver a free, always-populated read. The outer `OnceLock` distinguishes
/// "never probed" (⇒ `None` ⇒ ineligible, fail-safe) from "probed, no NVIDIA GPU" (also `None`).
static COMPUTE_CAP: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();

/// Publish the selected GPU's startup compute-cap probe. First call wins; later calls are ignored.
pub(crate) fn cache_compute_cap(cap: Option<f32>) {
    let _ = COMPUTE_CAP.set(cap);
}

/// The cached startup compute-cap probe, or `None` when never probed. See [`COMPUTE_CAP`].
///
/// Consumed only by the candle-lane NVFP4 tier gate, so gate it to the candle build to avoid a
/// dead-code warning on the macOS / neither builds.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn cached_compute_cap() -> Option<f32> {
    COMPUTE_CAP.get().copied().flatten()
}

pub(crate) fn parse_nvidia_smi_gpus(output: &str) -> Vec<DiscoveredGpu> {
    output
        .trim()
        .lines()
        .filter_map(|line| {
            let parts = line.split(',').map(str::trim).collect::<Vec<_>>();
            if parts.len() < 3 {
                return None;
            }
            let index = parts[0];
            let name = parts[1];
            let memory_mb = parts[2];
            Some(DiscoveredGpu {
                id: index.to_owned(),
                name: format!("{name} ({memory_mb} MB)"),
                capabilities: vec![
                    WorkerCapability::Placeholder,
                    WorkerCapability::Gpu,
                    WorkerCapability::Unknown("nvidia".to_owned()),
                ],
                utilization: utilization_from_parts(&parts),
            })
        })
        .collect()
}

pub(crate) fn utilization_from_parts(parts: &[&str]) -> Option<WorkerUtilizationSnapshot> {
    if parts.len() < 6 {
        return None;
    }
    Some(WorkerUtilizationSnapshot {
        memory_total_mb: parse_u64(parts[2]),
        memory_used_mb: parse_u64(parts[3]),
        memory_free_mb: parse_u64(parts[4]),
        gpu_load_percent: parse_f64(parts[5]),
    })
}

pub(crate) fn parse_u64(value: &str) -> Option<u64> {
    value.parse().ok()
}

pub(crate) fn parse_f64(value: &str) -> Option<f64> {
    value.parse().ok()
}

const GPU_UTILIZATION_CACHE_AGE: Duration = Duration::from_secs(1);
type GpuUtilizationCache =
    tokio::sync::Mutex<HashMap<String, (Instant, Option<WorkerUtilizationSnapshot>)>>;
static GPU_UTILIZATION_CACHE: std::sync::OnceLock<GpuUtilizationCache> = std::sync::OnceLock::new();

fn gpu_utilization_cache() -> &'static GpuUtilizationCache {
    GPU_UTILIZATION_CACHE.get_or_init(|| tokio::sync::Mutex::new(HashMap::new()))
}

/// Forget a pre-eviction snapshot so admission reads the memory the next job can actually use.
#[cfg(any(native_lane, test))]
pub(crate) async fn invalidate_gpu_utilization(gpu_id: &str) {
    if let Some(cache) = GPU_UTILIZATION_CACHE.get() {
        cache.lock().await.remove(gpu_id);
    }
}

/// Drop the cached 1-second `nvidia-smi` heartbeat reading for `gpu_id` so the next admission
/// probe after a cache eviction queries fresh driver free memory (`SW-7060`).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn invalidate_gpu_utilization_cache(gpu_id: &str) {
    invalidate_gpu_utilization(gpu_id).await;
}

pub(crate) async fn gpu_utilization(gpu_id: &str) -> Option<WorkerUtilizationSnapshot> {
    if is_cpu_worker(gpu_id) {
        return None;
    }
    cached_gpu_utilization_with(
        gpu_id,
        gpu_utilization_cache(),
        GPU_UTILIZATION_CACHE_AGE,
        |gpu_id| async move { query_gpu_utilization(&gpu_id).await },
    )
    .await
}

async fn query_gpu_utilization(gpu_id: &str) -> Option<WorkerUtilizationSnapshot> {
    // The Apple-Silicon `mlx` worker has no nvidia-smi to query; read its
    // unified-memory + GPU load from IOKit instead (epic 3018) so the dashboard
    // preserves the telemetry surface formerly supplied by the Python `mps` worker.
    #[cfg(target_os = "macos")]
    if gpu_id == "mlx" {
        return query_mlx_utilization().await;
    }
    let primary = primary_gpu_id(gpu_id);
    let gpus = query_nvidia_gpus().await;
    if primary.is_empty() || primary == "auto" {
        gpus.into_iter().next().and_then(|gpu| gpu.utilization)
    } else {
        gpus.into_iter()
            .find(|gpu| gpu.id == primary)
            .and_then(|gpu| gpu.utilization)
    }
}

pub(crate) async fn cached_gpu_utilization_with<F, Fut>(
    gpu_id: &str,
    cache: &GpuUtilizationCache,
    max_age: Duration,
    query: F,
) -> Option<WorkerUtilizationSnapshot>
where
    F: FnOnce(String) -> Fut,
    Fut: std::future::Future<Output = Option<WorkerUtilizationSnapshot>>,
{
    // Hold the mutex across a stale/missing probe so a heartbeat, per-job sampler,
    // and fit-gate arriving together share one subprocess instead of stampeding.
    // A worker process serves one GPU id, so cross-id serialization is immaterial.
    let mut entries = cache.lock().await;
    if let Some((sampled_at, snapshot)) = entries.get(gpu_id) {
        if sampled_at.elapsed() < max_age {
            return snapshot.clone();
        }
    }
    let snapshot = query(gpu_id.to_owned()).await;
    entries.insert(gpu_id.to_owned(), (Instant::now(), snapshot.clone()));
    snapshot
}

/// Live per-GPU VRAM budget (free/total, GB) for the candle/CUDA fit-gate (epic 10765 Phase 0,
/// sc-10766). Reuses the same `nvidia-smi` snapshot the utilization heartbeat parses
/// (`memory.free`/`memory.total`, MiB → GiB). `None` off-NVIDIA (CPU / macOS with no visible NVIDIA
/// GPU) or when the probe fails — the gate then no-ops.
///
/// NOTE (caching allocator): `memory.free` reflects DRIVER-resident free. Under sequential residency a
/// freed WITHIN-DEVICE component (device still alive) returns to cudarc's in-process pool, so `free`
/// does NOT drop back for it — but a full generator DROP (a cache evict) does return its VRAM to the
/// driver (GPU-measured sc-13960: `free` rises). Either way, treat this as a pre-load admission signal,
/// not a post-free accounting number; the gate predicts the post-evict `free` via `reclaimable_pool_gb`
/// (see `crate::vram_gate` module docs).
///
/// Gated to the candle lane (its only consumer, `generate_candle_stream`) so it isn't dead code under
/// `-D warnings` in the non-candle / macOS builds.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn nvidia_vram_budget_gb(gpu_id: &str) -> Option<crate::vram_gate::VramBudget> {
    if gpu_id == "cpu" {
        return None;
    }
    let snapshot = gpu_utilization(gpu_id).await?;
    let total_mb = snapshot.memory_total_mb?;
    let free_mb = snapshot.memory_free_mb?;
    Some(crate::vram_gate::VramBudget {
        free_gb: free_mb as f64 / 1024.0,
        total_gb: total_mb as f64 / 1024.0,
    })
}

/// Async fresh NVIDIA VRAM budget probe bypassing [`gpu_utilization`]'s 1-second heartbeat cache
/// (`SW-7060`). Callers that run immediately after a preflight cache eviction use this so
/// follow-up strategy selection observes actual post-evict free VRAM rather than a stale
/// pre-eviction reading.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn nvidia_vram_budget_gb_fresh(
    gpu_id: &str,
) -> Option<crate::vram_gate::VramBudget> {
    if gpu_id == "cpu" {
        return None;
    }
    let snapshot = query_gpu_utilization(gpu_id).await;
    gpu_utilization_cache()
        .lock()
        .await
        .insert(gpu_id.to_owned(), (Instant::now(), snapshot.clone()));
    let snapshot = snapshot?;
    let total_mb = snapshot.memory_total_mb?;
    let free_mb = snapshot.memory_free_mb?;
    Some(crate::vram_gate::VramBudget {
        free_gb: free_mb as f64 / 1024.0,
        total_gb: total_mb as f64 / 1024.0,
    })
}

/// Fresh, bounded NVIDIA budget probe for the serialized generator-cache cold-load transaction.
///
/// The cache worker is a dedicated OS thread, not a Tokio executor thread. Building a private
/// current-thread runtime here therefore cannot block the worker runtime that owns the request, and
/// lets [`run_bounded_command`] retain its three-second timeout/kill-on-drop contract. This bypasses
/// [`gpu_utilization`]'s one-second heartbeat cache deliberately: SCAIL calls it only after evicting
/// a different resident generator, so a pre-eviction sample could reject a load whose reclaimed VRAM
/// now fits (or, worse, credit memory that was not actually returned).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn nvidia_vram_budget_gb_fresh_blocking(
    gpu_id: &str,
) -> Option<crate::vram_gate::VramBudget> {
    if gpu_id == "cpu" {
        return None;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .ok()?;
    let snapshot = runtime.block_on(query_gpu_utilization(gpu_id))?;
    Some(crate::vram_gate::VramBudget {
        free_gb: snapshot.memory_free_mb? as f64 / 1024.0,
        total_gb: snapshot.memory_total_mb? as f64 / 1024.0,
    })
}

/// Fresh per-GPU VRAM budgets for a 2-GPU Candle/CUDA tensor-parallel pair (`SW-7362` / `SW-7363`).
///
/// Respects `CUDA_VISIBLE_DEVICES` and maps strictly to the two physical cards that correspond to
/// logical CUDA ordinals `0` and `1` (the exact devices `candle-llm::device::select_cuda_devices(2)`
/// opens). Returns `None` when fewer than two distinct CUDA GPUs are visible to this process, when
/// `gpu_id == "cpu"`, or when an explicit pair does not match logical ordinals `0` and `1`.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn nvidia_tp2_pair_budgets_fresh(
    gpu_id: &str,
) -> Option<[crate::fit_gate::VramBudget; 2]> {
    if is_cpu_worker(gpu_id) {
        return None;
    }
    let gpus = query_nvidia_gpus().await;
    let visible_env = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let [(free0, total0), (free1, total1)] =
        select_tp2_pair_budgets_for_visible(gpu_id, &gpus, visible_env.as_deref())?;
    Some([
        crate::fit_gate::VramBudget {
            free_gb: free0,
            total_gb: total0,
        },
        crate::fit_gate::VramBudget {
            free_gb: free1,
            total_gb: total1,
        },
    ])
}

/// Filter and order `nvidia-smi` GPUs into the logical CUDA ordinal order visible to this process
/// under `CUDA_VISIBLE_DEVICES`.
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn visible_nvidia_gpus<'a>(
    gpus: &'a [DiscoveredGpu],
    cuda_visible_devices: Option<&str>,
) -> Vec<&'a DiscoveredGpu> {
    let Some(raw) = cuda_visible_devices else {
        return gpus.iter().collect();
    };
    let tokens: Vec<&str> = raw
        .split(',')
        .map(str::trim)
        .filter(|tok| !tok.is_empty())
        .collect();
    if tokens.is_empty() {
        return Vec::new();
    }
    let mut visible = Vec::with_capacity(tokens.len());
    for token in tokens {
        if token == "-1"
            || token.eq_ignore_ascii_case("none")
            || token.eq_ignore_ascii_case("nodevfiles")
        {
            return Vec::new();
        }
        if let Some(gpu) = gpus.iter().find(|g| g.id == token) {
            if !visible
                .iter()
                .any(|seen: &&DiscoveredGpu| seen.id == gpu.id)
            {
                visible.push(gpu);
            }
        }
    }
    visible
}

/// Returns `[(free_gb, total_gb); 2]` for the two physical cards backing logical CUDA ordinals `0`
/// and `1` (the exact devices `candle-llm::device::select_cuda_devices(2)` opens).
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn select_tp2_pair_budgets_for_visible(
    gpu_id: &str,
    gpus: &[DiscoveredGpu],
    cuda_visible_devices: Option<&str>,
) -> Option<[(f64, f64); 2]> {
    let budget_of = |gpu: &DiscoveredGpu| -> Option<(f64, f64)> {
        let util = gpu.utilization.as_ref()?;
        Some((
            util.memory_free_mb? as f64 / 1024.0,
            util.memory_total_mb? as f64 / 1024.0,
        ))
    };
    let visible = visible_nvidia_gpus(gpus, cuda_visible_devices);
    if visible.len() < 2 {
        return None;
    }
    let g0 = visible[0];
    let g1 = visible[1];
    if let Some((a, b)) = explicit_tp2_gpu_pair(gpu_id) {
        let matches_physical = (g0.id == a && g1.id == b) || (g0.id == b && g1.id == a);
        let matches_logical = (a == "0" && b == "1") || (a == "1" && b == "0");
        if !matches_physical && !matches_logical {
            return None;
        }
    }
    // Always preserve logical CUDA ordinal order `[0, 1]` so callers crediting a resident TP=1
    // refiner on logical GPU 0 (and matching `candle-llm::device::select_cuda_devices(2)`) credit
    // the exact card holding that model even when `CUDA_VISIBLE_DEVICES` reorders physical indices.
    Some([budget_of(g0)?, budget_of(g1)?])
}

/// Apple-Silicon unified-memory + GPU-load snapshot for the `mlx` worker, shaped
/// like the nvidia path. Total = the machine's unified RAM (`sysctl hw.memsize`).
/// Used = **system-wide** memory pressure from `vm_stat` and the kernel's pageable internal
/// page count (App + Wired + Compressed, the same figure Activity Monitor shows as
/// "Memory Used") — on unified memory the GPU draws from this whole pool, so the
/// IOAccelerator "In use system memory" stat (GPU-resident only) badly under-reports
/// it (it stays ~5-7% while the machine is half-full). Load = IOKit's `IOAccelerator` "Device Utilization %" (`ioreg`,
/// unprivileged). Returns `None` only when no probe yields anything.
#[cfg(target_os = "macos")]
pub(crate) async fn query_mlx_utilization() -> Option<WorkerUtilizationSnapshot> {
    // Run the three independent probes concurrently rather than serially: awaited back-to-back their
    // per-probe timeouts (sysctl 2s + vm_stat 2s + ioreg 3s) could stack to ~7s of latency on a hung
    // machine and push a heartbeat past the sweep budget; `join!` bounds the wait to the slowest
    // single probe (~3s) instead (sc-8928).
    let (total_mb, used_bytes, gpu_load_percent) =
        tokio::join!(sysctl_memsize_mb(), vm_stat_used_bytes(), ioreg_gpu_load(),);
    mlx_utilization_from(
        total_mb,
        used_bytes.map(|bytes| bytes >> 20),
        gpu_load_percent,
    )
}

#[cfg(target_os = "macos")]
static PHYSICAL_MEMORY_BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

/// Physical RAM, cached after the first successful bounded read. Failure is retried, never cached.
/// The synchronous accessor also serves admission callers that have no Tokio runtime.
pub(crate) fn total_unified_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        if let Some(bytes) = PHYSICAL_MEMORY_BYTES.get() {
            return Some(*bytes);
        }
        static PROBE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _probe = PROBE.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(bytes) = PHYSICAL_MEMORY_BYTES.get() {
            return Some(*bytes);
        }
        let bytes = probe_physical_memory_bytes()?;
        let _ = PHYSICAL_MEMORY_BYTES.set(bytes);
        Some(bytes)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

#[cfg(target_os = "macos")]
fn probe_physical_memory_bytes() -> Option<u64> {
    let mut command = std::process::Command::new("sysctl");
    command.args(["-n", "hw.memsize"]);
    let output = run_bounded_sync_probe(command, Duration::from_secs(2))?;
    String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse::<u64>()
        .ok()
        .filter(|bytes| *bytes > 0)
}

/// Small-output probe only: timeout/error always kills AND waits for the child. This synchronous
/// primitive is needed by cache-thread admission and never enters a nested async runtime.
#[cfg(any(target_os = "macos", all(test, unix)))]
fn run_bounded_sync_probe(
    mut command: std::process::Command,
    timeout: Duration,
) -> Option<std::process::Output> {
    use std::process::Stdio;
    let mut child = command
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let started = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => {
                return child
                    .wait_with_output()
                    .ok()
                    .filter(|out| out.status.success())
            }
            Ok(None) if started.elapsed() < timeout => std::thread::sleep(
                Duration::from_millis(10).min(timeout.saturating_sub(started.elapsed())),
            ),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// Total unified memory (MB) via `sysctl -n hw.memsize`. The machine's physical RAM never changes at
/// runtime, so the first successful read is cached process-wide and every subsequent call (each
/// heartbeat) skips the subprocess entirely (sc-8928). A failed probe is NOT cached — it re-probes
/// next time.
#[cfg(target_os = "macos")]
async fn sysctl_memsize_mb() -> Option<u64> {
    if let Some(bytes) = PHYSICAL_MEMORY_BYTES.get() {
        return Some(bytes / (1024 * 1024));
    }
    tokio::task::spawn_blocking(total_unified_memory_bytes)
        .await
        .ok()
        .flatten()
        .map(|bytes| bytes / (1024 * 1024))
}

/// Total unified memory in GB (`sysctl hw.memsize`), for per-job memory-budget guards such as the
/// FLUX.2-dev multi-reference edit footprint check (sc-6124). `None` if the probe fails (the guard
/// then no-ops rather than blocking a possibly-fine job). This helper is macOS-only because its sole
/// caller is the MLX FLUX.2 edit path; the native Candle lane applies its own device-memory policy.
#[cfg(target_os = "macos")]
#[cfg_attr(test, allow(dead_code))]
pub(crate) async fn total_unified_memory_gb() -> Option<f64> {
    sysctl_memsize_mb().await.map(|mb| mb as f64 / 1024.0)
}

/// Numeric `PerformanceStatistics` from the `IOAccelerator` IOKit node, via
/// `ioreg -r -c IOAccelerator -d 1` (the integrated GPU's live stats, no elevated
/// privileges). Empty when ioreg is unavailable.
#[cfg(target_os = "macos")]
async fn ioreg_accelerator_stats() -> BTreeMap<String, u64> {
    let mut command = Command::new("ioreg");
    command.args(["-r", "-c", "IOAccelerator", "-d", "1"]);
    match run_bounded_command(command, Duration::from_secs(3)).await {
        Ok(output) => parse_ioreg_accelerator_stats(&String::from_utf8_lossy(&output.stdout)),
        Err(_) => BTreeMap::new(),
    }
}

/// Parse every `"key" = <integer>` pair from `ioreg` output (last value wins per
/// key), mirroring the Python `re.findall(r'"([^"]+)"\s*=\s*(\d+)', ...)`.
#[cfg(target_os = "macos")]
fn parse_ioreg_accelerator_stats(output: &str) -> BTreeMap<String, u64> {
    let mut stats = BTreeMap::new();
    let bytes = output.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] != b'"' {
            index += 1;
            continue;
        }
        let Some(relative_close) = output[index + 1..].find('"') else {
            break;
        };
        let key_end = index + 1 + relative_close;
        let key = &output[index + 1..key_end];
        let mut cursor = key_end + 1;
        while bytes
            .get(cursor)
            .is_some_and(|byte| byte.is_ascii_whitespace())
        {
            cursor += 1;
        }
        if bytes.get(cursor) == Some(&b'=') {
            cursor += 1;
            while bytes
                .get(cursor)
                .is_some_and(|byte| byte.is_ascii_whitespace())
            {
                cursor += 1;
            }
            let digits_start = cursor;
            while bytes.get(cursor).is_some_and(u8::is_ascii_digit) {
                cursor += 1;
            }
            if cursor > digits_start {
                if let Ok(value) = output[digits_start..cursor].parse::<u64>() {
                    stats.insert(key.to_owned(), value);
                }
            }
        }
        index = key_end + 1;
    }
    stats
}

/// Integrated-GPU load percent from the IOAccelerator stats: "Device Utilization %"
/// (preferred), else "GPU Activity(%)".
#[cfg(target_os = "macos")]
async fn ioreg_gpu_load() -> Option<f64> {
    let stats = ioreg_accelerator_stats().await;
    stats
        .get("Device Utilization %")
        .or_else(|| stats.get("GPU Activity(%)"))
        .map(|value| *value as f64)
}

/// System-wide used memory (bytes), i.e. Activity Monitor's "Memory Used" = App
/// Memory + Wired + Compressed. App Memory comes from the kernel's
/// `vm.page_pageable_internal_count`; wired, compressor, purgeable and the page size
/// come from `vm_stat`. Returns `None` when either probe or a required counter fails.
#[cfg(target_os = "macos")]
async fn vm_stat_used_bytes() -> Option<u64> {
    let mut sysctl = Command::new("sysctl");
    sysctl.args(["-n", "vm.page_pageable_internal_count"]);
    // Boxed: the two bounded-command futures joined inline would enlarge every future that
    // awaits this probe (the utility-job dispatcher included) and overflowed a 2 MiB test stack.
    let (vm_stat, internal) = Box::pin(async {
        tokio::join!(
            run_bounded_command(Command::new("vm_stat"), Duration::from_secs(2)),
            run_bounded_command(sysctl, Duration::from_secs(2)),
        )
    })
    .await;
    let pageable_internal_pages = String::from_utf8_lossy(&internal.ok()?.stdout)
        .trim()
        .parse::<u64>()
        .ok()?;
    system_used_bytes_from_vm_stat(
        &String::from_utf8_lossy(&vm_stat.ok()?.stdout),
        pageable_internal_pages,
    )
}

/// Physical capacity still available for a new request, including reclaimable file cache.
#[cfg(target_os = "macos")]
pub(crate) async fn available_unified_memory_bytes() -> Option<u64> {
    let used = vm_stat_used_bytes().await?;
    available_unified_memory_from_used(total_unified_memory_bytes()?, used)
}

/// Physical memory minus system-wide used memory. `None` when the used reading exceeds
/// physical memory: that reading is inconsistent, and admission reports it as a typed
/// unavailable host-RAM budget rather than a zero or wrapped budget.
#[cfg(target_os = "macos")]
pub(crate) fn available_unified_memory_from_used(total: u64, used: u64) -> Option<u64> {
    total.checked_sub(used)
}

/// The page size (bytes) from the `vm_stat` header `(page size of N bytes)`.
#[cfg(target_os = "macos")]
fn parse_vm_stat_page_size(output: &str) -> Option<u64> {
    const MARKER: &str = "page size of ";
    let start = output.find(MARKER)? + MARKER.len();
    output[start..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .ok()
}

/// Each `Label: <count>.` line of `vm_stat` as a page-count map.
#[cfg(target_os = "macos")]
fn parse_vm_stat_counts(output: &str) -> BTreeMap<String, u64> {
    let mut counts = BTreeMap::new();
    for line in output.lines() {
        let Some((label, value)) = line.split_once(':') else {
            continue;
        };
        if let Ok(pages) = value.trim().trim_end_matches('.').parse::<u64>() {
            counts.insert(label.trim().to_owned(), pages);
        }
    }
    counts
}

/// Compute Activity Monitor's "Memory Used" (App + Wired + Compressed) in bytes from
/// raw `vm_stat` output and the kernel's pageable internal (anonymous) page count.
/// App Memory = pageable internal pages minus the purgeable (cache) pages that can be
/// reclaimed. `vm_stat`'s own "Anonymous pages" line is deliberately ignored: on
/// macOS 27 it can exceed physical memory under load (8.64M pages on an 8.39M-page
/// Mac, while `vm.page_pageable_internal_count` read 5.14M and Activity Monitor
/// agreed with the latter, SW-7512). `None` if the page size or any required counter
/// is absent.
#[cfg(target_os = "macos")]
pub(crate) fn system_used_bytes_from_vm_stat(
    output: &str,
    pageable_internal_pages: u64,
) -> Option<u64> {
    let page_size = parse_vm_stat_page_size(output)?;
    let counts = parse_vm_stat_counts(output);
    let wired = counts.get("Pages wired down").copied()?;
    let compressed = counts.get("Pages occupied by compressor").copied()?;
    let purgeable = counts.get("Pages purgeable").copied().unwrap_or(0);
    let app_pages = pageable_internal_pages.saturating_sub(purgeable);
    app_pages
        .checked_add(wired)?
        .checked_add(compressed)?
        .checked_mul(page_size)
}

/// Build the snapshot from the unified-memory total, system-wide used memory, and
/// GPU load. Free = total − used (saturating). Returns `None` only when no field
/// is available (non-Apple-Silicon, sandboxed, etc.).
#[cfg(target_os = "macos")]
fn mlx_utilization_from(
    total_mb: Option<u64>,
    used_mb: Option<u64>,
    gpu_load_percent: Option<f64>,
) -> Option<WorkerUtilizationSnapshot> {
    let free_mb = match (total_mb, used_mb) {
        (Some(total), Some(used)) => Some(total.saturating_sub(used)),
        _ => None,
    };
    if total_mb.is_none() && used_mb.is_none() && gpu_load_percent.is_none() {
        return None;
    }
    Some(WorkerUtilizationSnapshot {
        memory_total_mb: total_mb,
        memory_used_mb: used_mb,
        memory_free_mb: free_mb,
        gpu_load_percent,
    })
}

pub(crate) fn visible_gpu_ids_from_env() -> Option<Vec<String>> {
    visible_gpu_ids(std::env::var("NVIDIA_VISIBLE_DEVICES").ok().as_deref())
}

fn nvidia_runtime_configured_from_env() -> bool {
    std::env::var("NVIDIA_VISIBLE_DEVICES")
        .ok()
        .map(|value| value.trim().to_ascii_lowercase())
        .is_some_and(|value| !value.is_empty() && !matches!(value.as_str(), "void" | "none"))
}

pub(crate) fn visible_gpu_ids(value: Option<&str>) -> Option<Vec<String>> {
    let value = value.map(str::trim).filter(|value| !value.is_empty())?;
    match value {
        "all" => None,
        "void" | "none" => Some(Vec::new()),
        _ => Some(
            value
                .split(',')
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
                .collect(),
        ),
    }
}

pub(crate) fn cpu_gpu() -> DiscoveredGpu {
    DiscoveredGpu {
        id: "cpu".to_owned(),
        name: "CPU utility worker".to_owned(),
        capabilities: vec![WorkerCapability::Placeholder, WorkerCapability::Cpu],
        utilization: None,
    }
}

/// The Apple-Silicon native MLX GPU worker (epic 3018): advertises `image_generate`,
/// `image_edit` (plain Image Edit, sc-3513), `image_detail` (tile-ControlNet refine,
/// sc-3060), `video_generate` (+ the `video_extend` / `video_bridge` clip-conditioning
/// modes on the LTX IC-LoRA path, sc-3522), and LoRA/LoKr
/// `lora_train` + `lora_train_execute` (epic 3039), served in-process by the linked
/// mlx-gen engine. `Gpu` (not
/// `Cpu`) so the API's `worker_supports_job` lets GPU jobs route here; it deliberately
/// does NOT carry the CPU utility capabilities, so downloads/imports/etc. still go to
/// the CPU worker. `video_generate` is claimed from the video runtime onward (sc-3033);
/// the procedural stub backs models whose real MLX path is not yet linked (Wan sc-3034,
/// LTX+audio sc-3035), and the API-side native-worker routing is sc-3036.
///
/// Training (epic 3039, sc-3043/3049): the engine is always linked on macOS, so this
/// worker can both validate plans (`lora_train`) and run real training
/// (`lora_train_execute`). The API gates which `lora_train` jobs reach
/// here to the MLX-native families (`jobs_store::training_job_is_mlx_eligible`);
/// unsupported training shapes are refused and remain queued.
///
/// Dataset captioning (sc-3556): JoyCaption is linked through mlx-gen's captioner
/// registry and runs in-process on this worker; other platforms require a compatible native
/// captioner or leave the job queued.
#[cfg(target_os = "macos")]
pub(crate) fn mlx_gpu(settings: &Settings) -> DiscoveredGpu {
    let mut capabilities = vec![WorkerCapability::Gpu];
    // Registry-DERIVED core (sc-3723): exactly the capabilities backed by a linked engine
    // descriptor whose tensor backend is enabled in `settings` — `image_generate`,
    // `video_generate`, `lora_train`, `lora_train_execute`, `training_caption`. Adding a
    // family (or a whole new candle backend) lights these up with no change here; see
    // `engines::registry_capabilities`.
    capabilities.extend(crate::engines::registry_capabilities(settings));
    // Hardcoded CARVE-OUTS: capabilities the worker serves that are NOT expressible as a
    // single registered generator descriptor (bespoke understanding/edit modes, advanced
    // video modes on the LTX IC-LoRA path, and the onnx / native-MLX side stacks). These stay
    // explicit until each grows its own registry surface.
    capabilities.extend([
        // Plain Image Edit (sc-3513): the `image_edit` job type
        // (`mode=edit_image` + `sourceAssetId`, epic 2427) runs the same engine
        // edit paths as the `character_image` reference flow — qwen/flux2/sdxl
        // edit dispatched by payload model+mode in `run_image_generate_job`. The
        // API only routes MLX-eligible edit models here (`image_job_is_mlx_eligible`);
        // unsupported edit models are refused and remain queued.
        WorkerCapability::ImageEdit,
        // Tile-ControlNet detail refine (epic 3041, sc-3060) — the SDXL-family
        // `image_detail` job runs in-process on the engine here too.
        WorkerCapability::ImageDetail,
        // SenseNova-U1 understanding + Document Studio (epic 3180, sc-3905): visual
        // question answering (`image_vqa`) and interleaved text-image generation
        // (`image_interleave`) run in-process via the concrete `T2iModel` (the modes the
        // `Generator` contract can't express). The API routes these here only for the
        // SenseNova-U1 ids (`jobs_store::understanding_job_is_mlx_eligible`). Off macOS the candle
        // worker advertises the same capabilities through `with_candle_capabilities`.
        WorkerCapability::ImageVqa,
        WorkerCapability::ImageInterleave,
        // Clip-conditioning advanced video modes (epic 3040, sc-3522): extend_clip /
        // video_bridge run the LTX IC-LoRA keyframe-append path in-process. The API gates
        // these `video_extend` / `video_bridge` jobs to the LTX engines
        // (`jobs_store::video_job_is_mlx_eligible`). LTX and Wan TI2V-5B are native; 14B Wan MoE
        // engines have no `Keyframe` path, so their extend/bridge requests are refused and remain queued.
        WorkerCapability::VideoExtend,
        WorkerCapability::VideoBridge,
        // replace_person → native Wan-VACE (epic 3040, sc-3521): the `PersonReplace`
        // job builds the masked control inputs (source clip + onnx-track mask + character
        // refs) and runs the engine `wan_vace` provider in-process — the native
        // equivalent of the torch `WanVACEPipeline` path. The API routes only
        // MLX-eligible replace_person jobs here; off-Mac, candle Wan-VACE/SCAIL-2 serves eligible
        // replacements, while unsupported models are refused and remain queued.
        WorkerCapability::PersonReplace,
        // DWPose whole-body pose detection (epic 3482, sc-3487): RTMW via
        // onnxruntime/CoreML, served in-process by `pose_jobs::run_pose_detect_job`.
        // Replaces the Python rtmlib `pose_detect` path so the Pose Library
        // "create from photo" flow + InstantID pose conditioning keep working on a
        // Python-free Mac. The detector auto-provisions its onnx weights on first
        // use (download-on-first-use parity with rtmlib).
        WorkerCapability::PoseDetect,
        // SCRFD 5-point face-landmark extraction (epic 4422, sc-4433): native-MLX
        // SCRFD in-process (`kps_jobs::run_kps_extract_job`, the InstantID face-stack
        // detector) for the Key Point Library "extract kps from this image" flow,
        // Python-free on Mac. Reuses the InstantID `scrfd_10g` bundle (cached on
        // first InstantID/extraction use).
        WorkerCapability::KpsExtract,
        // Dataset Doctor face pass (epic 6529 P3, sc-6538): the native SCRFD+ArcFace stack
        // (`mlx-gen-face`, the same detector+recognizer the InstantID/kps paths use) embeds the
        // largest face of each Person-dataset image for the identity / subject-prominence checks
        // (`face_analysis_jobs::run_dataset_face_analysis_job`). Hardcoded like KpsExtract — the
        // `FaceEmbedder` stack has no gen-core registry, so it isn't in `registry_capabilities`;
        // advertised here so a `dataset_face_analysis` job routes to the Mac worker by construction.
        WorkerCapability::DatasetFaceAnalysis,
        // On-demand face-likeness compare (epic 4406, sc-4415): scores a CANDIDATE asset against a
        // SOURCE identity reference through the same native SCRFD+ArcFace stack
        // (`face_likeness_compare_jobs::run_face_likeness_compare_job`). Hardcoded like
        // DatasetFaceAnalysis — the `FaceEmbedder` stack has no gen-core registry, so it isn't in
        // `registry_capabilities`; advertised here so the Character Studio Assets compare tool routes
        // to the Mac worker by construction.
        WorkerCapability::FaceLikenessCompare,
        // Real-ESRGAN image upscaling (epic 3482, sc-3489): RRDBNet x2/x4 via
        // onnxruntime/CoreML, served in-process by `upscale_jobs::run_image_upscale_job`.
        // Replaces the Python torch Real-ESRGAN path so the Image Editor upscale tool
        // works on a Python-free Mac. Only `engine=real-esrgan` (the default) is
        // served here; `aura-sr` is dropped and remains queued if submitted defensively.
        WorkerCapability::ImageUpscale,
        // Dataset Doctor one-tap upscale (sc-6539): reuses the Real-ESRGAN engine to upscale flagged
        // low-resolution training items, then re-points each. Advertised wherever image_upscale is.
        WorkerCapability::DatasetUpscale,
        // Smart-select segmentation (epic 6087, sc-6105): native-MLX SAM3 box-prompt
        // segmentation, served in-process by `segment_jobs::run_image_segment_job` (the
        // box-PVS path of the sc-4926 SAM3 stack). The Image Editor smart-select tool's
        // backend: a box prompt → a binary inpaint mask asset. The off-Mac Candle worker advertises
        // the sibling box-PVS handler explicitly in `with_candle_capabilities`.
        WorkerCapability::ImageSegment,
        // Iris-3B monocular depth (sc-25682): the native-MLX `mlx-gen-iris` depth task, served
        // in-process by `depth_jobs::run_image_depth_job` from the installed `depth/` export. The
        // off-Mac Candle worker advertises the sibling handler in `with_candle_capabilities`.
        WorkerCapability::ImageDepth,
        // SeedVR2 video upscaling (epic 4811, sc-4816): native-MLX one-step super-resolution
        // (`mlx-gen-seedvr2`), served in-process by `video_jobs::run_video_upscale_job` —
        // SceneWorks' first video upscaler. Decodes the source clip, runs the temporal-chunked
        // 5D upscale, re-encodes, and passes the source audio through. The off-Mac
        // twin is advertised by `with_candle_capabilities`; no other lane serves it.
        WorkerCapability::VideoUpscale,
        // Real, model-backed person detection + tracking (epic 3482, sc-3488 /
        // sc-3633/3634/3709): the native-MLX YOLO11 detector + SORT/ByteTrack tracker +
        // SAM2 segmenter run in-process (`person_jobs` / `person_track` /
        // `person_segment`), replacing the Python onnxruntime/torch path so the
        // Replace-Person detect → track → mask flow works on a Python-free Mac. A
        // `preview: true` job still routes to the CPU placeholder's procedural preview
        // capability (`required_capability` in jobs_store).
        WorkerCapability::PersonDetect,
        WorkerCapability::PersonTrack,
    ]);
    // Pure audio synthesis (SceneWorks Audio Studio, epic 13400 / sc-13404): Kokoro TTS (and future
    // SFX/music) runs in-process through the runtime's candle audio lane. Advertised ONLY when the
    // lane is actually linked (`inference_runtime::audio()` — `runtime-macos` ships it default-on, so
    // this is true on the mlx worker), not registry-derived: the audio generators live in a SEPARATE
    // registry (`catalog().audio()`) from the mlx media graph that `registry_capabilities` iterates,
    // so — like the onnx/face carve-outs above — it must be advertised explicitly. A build without
    // the lane never advertises it, so an `audio_generate` job stays queued rather than mis-claimed.
    if crate::inference_runtime::audio().is_some() {
        capabilities.push(WorkerCapability::AudioGenerate);
    }
    DiscoveredGpu {
        id: "mlx".to_owned(),
        name: "Apple Silicon (MLX)".to_owned(),
        capabilities,
        utilization: None,
    }
}

pub(crate) fn fallback_gpu(gpu_id: &str) -> DiscoveredGpu {
    DiscoveredGpu {
        id: gpu_id.to_owned(),
        name: format!("GPU {gpu_id}"),
        capabilities: vec![WorkerCapability::Placeholder, WorkerCapability::Gpu],
        utilization: None,
    }
}

pub(crate) use sceneworks_core::worker_scope::{is_cpu_worker, utility_job_scope, UtilityJobScope};

pub(crate) fn worker_capabilities_for_scope(
    gpu: &DiscoveredGpu,
    scope: UtilityJobScope,
) -> Vec<WorkerCapability> {
    if scope == UtilityJobScope::ModelDownload {
        return if is_cpu_worker(&gpu.id) && gpu.capabilities.contains(&WorkerCapability::Cpu) {
            vec![WorkerCapability::Cpu, WorkerCapability::ModelDownload]
        } else {
            Vec::new()
        };
    }
    worker_capabilities_with_utility(gpu, scope == UtilityJobScope::All)
}

pub(crate) fn worker_capabilities(gpu: &DiscoveredGpu) -> Vec<WorkerCapability> {
    worker_capabilities_for_scope(
        gpu,
        utility_job_scope(std::env::var("SCENEWORKS_UTILITY_JOBS").ok().as_deref()),
    )
}

pub(crate) fn worker_capabilities_with_utility(
    gpu: &DiscoveredGpu,
    utility_jobs_enabled: bool,
) -> Vec<WorkerCapability> {
    let mut capabilities = gpu.capabilities.clone();
    let is_cpu = capabilities.contains(&WorkerCapability::Cpu);
    if is_cpu && utility_jobs_enabled {
        capabilities.extend([
            WorkerCapability::FrameExtract,
            WorkerCapability::TimelineExport,
            WorkerCapability::ModelDownload,
            WorkerCapability::ModelImport,
            WorkerCapability::ModelConvert,
            WorkerCapability::LoraImport,
            // SW-6058: portable RefMod download import — fetch, validate with the inference
            // reader and publish; no model loads, so it runs on the CPU utility lane.
            WorkerCapability::RefModImport,
            // Explicit built-in LoRA download (sc-5944): fetches the catalog LoRA's HF
            // repo/file into the shared HF cache, same as model_download.
            WorkerCapability::LoraDownload,
            // LAION-style URL/caption Parquet materialization is local metadata scanning
            // plus bounded public image downloads, so it belongs on the CPU utility lane.
            WorkerCapability::DatasetParquetImport,
            // Procedural detection/tracking is a preview only. Real, model-backed
            // PersonDetect/PersonTrack run on the macOS MLX worker (native
            // YOLO11/SAM2, epic 3482) or the off-Mac candle worker (YOLO11/SAM3);
            // advertising the preview capabilities here keeps the CPU placeholder
            // claimable solely for explicit `preview: true` jobs
            // (jobs_store::worker_supports_job).
            WorkerCapability::PersonDetectPreview,
            WorkerCapability::PersonTrackPreview,
        ]);
    }
    capabilities.sort();
    capabilities.dedup();
    capabilities
}

pub(crate) fn gpu_worker_id(base_worker_id: &str, gpu_id: &str) -> String {
    let safe_gpu_id = slugify_worker_id_part(gpu_id, "gpu");
    if safe_gpu_id == "0" && base_worker_id.ends_with("-0") {
        return base_worker_id.to_owned();
    }
    if base_worker_id.ends_with("-0") && safe_gpu_id.chars().all(|value| value.is_ascii_digit()) {
        return format!(
            "{}{}",
            &base_worker_id[..base_worker_id.len() - 1],
            safe_gpu_id
        );
    }
    format!("{base_worker_id}-gpu-{safe_gpu_id}")
}

pub(crate) fn cpu_worker_id(base_worker_id: &str) -> String {
    let base = base_worker_id.strip_suffix("-0").unwrap_or(base_worker_id);
    format!("{base}-cpu")
}

pub(crate) use sceneworks_core::slug::slugify_worker_id_part;

#[cfg(all(test, target_os = "macos"))]
mod mlx_utilization_tests {
    use super::*;

    // Trimmed, realistic `ioreg -r -c IOAccelerator -d 1` excerpt: the load stat
    // lives in a nested `PerformanceStatistics = {...}` dict and string values must
    // be ignored.
    const IOREG_SAMPLE: &str = r#"
+-o IOAccelerator  <class IOAccelerator>
    {
      "IOPlatformUUID" = "ABCD-1234-NOT-A-NUMBER"
      "PerformanceStatistics" = {"Device Utilization %"=37,"GPU Activity(%)"=12}
      "IOGVAStatistics" = {"someText"="skip me"}
    }
"#;

    // Trimmed real `vm_stat` output (16 KB pages).
    const VM_STAT_SAMPLE: &str = "Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                    38555.
Pages active:                                2048579.
Pages inactive:                              2046703.
Pages speculative:                               609.
Pages wired down:                            1655232.
Pages purgeable:                               18353.
Anonymous pages:                             3033035.
Pages stored in compressor:                  3915548.
Pages occupied by compressor:                2483449.
";

    // Trimmed `vm_stat` output from a loaded macOS 27.0.1 Mac with 8,388,608 physical pages.
    const MACOS27_LOADED_VM_STAT_SAMPLE: &str =
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                   345690.
Pages active:                                3066332.
Pages inactive:                              6548014.
Pages speculative:                             22181.
Pages wired down:                             819290.
Pages purgeable:                               40067.
File-backed pages:                            995858.
Anonymous pages:                             8640669.
Pages stored in compressor:                  1998241.
Pages occupied by compressor:                1002015.
";

    #[test]
    fn ioreg_parser_extracts_load_and_skips_string_values() {
        let stats = parse_ioreg_accelerator_stats(IOREG_SAMPLE);
        assert_eq!(stats.get("Device Utilization %"), Some(&37));
        assert_eq!(stats.get("GPU Activity(%)"), Some(&12));
        // String-valued keys are never recorded as numbers.
        assert_eq!(stats.get("IOPlatformUUID"), None);
        assert_eq!(stats.get("someText"), None);
    }

    #[test]
    fn vm_stat_page_size_parsed_from_header() {
        assert_eq!(parse_vm_stat_page_size(VM_STAT_SAMPLE), Some(16_384));
        assert_eq!(parse_vm_stat_page_size("no header here"), None);
    }

    #[test]
    fn vm_stat_counts_parsed_and_header_skipped() {
        let counts = parse_vm_stat_counts(VM_STAT_SAMPLE);
        assert_eq!(counts.get("Anonymous pages"), Some(&3_033_035));
        assert_eq!(counts.get("Pages wired down"), Some(&1_655_232));
        assert_eq!(counts.get("Pages occupied by compressor"), Some(&2_483_449));
        assert_eq!(counts.get("Pages purgeable"), Some(&18_353));
        // The header line's value is non-numeric and must not become a count.
        assert_eq!(counts.get("Mach Virtual Memory Statistics"), None);
    }

    #[test]
    fn vm_stat_used_is_app_plus_wired_plus_compressed() {
        let used =
            system_used_bytes_from_vm_stat(VM_STAT_SAMPLE, 3_033_035).expect("used computed");
        // App (pageable internal - purgeable) + wired + compressed, in 16 KB pages.
        let expected = (3_033_035u64 - 18_353 + 1_655_232 + 2_483_449) * 16_384;
        assert_eq!(used, expected);
        // ~109 GB on this sample — system-wide, not the ~few-GB GPU-resident figure.
        assert!(
            used > 100_000 << 20,
            "expected system-wide used, got {used} bytes"
        );
    }

    #[test]
    fn vm_stat_used_is_none_without_required_counters() {
        assert!(system_used_bytes_from_vm_stat("Pages free: 10.\n", 1).is_none());
        assert!(system_used_bytes_from_vm_stat("garbage", 1).is_none());
    }

    /// SW-7512: recorded on a loaded 128 GiB M5 Max under macOS 27.0.1. `vm_stat`'s
    /// "Anonymous pages" (8,640,669) exceeds the 8,388,608 physical pages, so the old
    /// anonymous-based figure (170.8 GB) underflowed `physical - used`. The kernel's
    /// `vm.page_pageable_internal_count` read 5,143,848 at the same moment, and
    /// Activity Monitor's Memory Used agreed with the figure built from it.
    #[test]
    fn vm_stat_used_ignores_anonymous_pages_that_exceed_physical_memory() {
        const PHYSICAL: u64 = 137_438_953_472;
        let used = system_used_bytes_from_vm_stat(MACOS27_LOADED_VM_STAT_SAMPLE, 5_143_848)
            .expect("used computed");
        assert_eq!(used, (5_143_848u64 - 40_067 + 819_290 + 1_002_015) * 16_384);
        assert!(used < PHYSICAL);
        let old_anonymous_based = (8_640_669u64 - 40_067 + 819_290 + 1_002_015) * 16_384;
        assert!(old_anonymous_based > PHYSICAL);

        assert_eq!(
            available_unified_memory_from_used(PHYSICAL, used),
            Some(PHYSICAL - used)
        );
        // An inconsistent reading above physical memory is unavailable, never wrapped.
        assert_eq!(
            available_unified_memory_from_used(PHYSICAL, old_anonymous_based),
            None
        );
    }

    #[test]
    fn builds_snapshot_with_total_used_and_load() {
        let snapshot = mlx_utilization_from(Some(131_072), Some(111_771), Some(37.0))
            .expect("snapshot built from real data");
        assert_eq!(snapshot.memory_total_mb, Some(131_072));
        assert_eq!(snapshot.memory_used_mb, Some(111_771));
        assert_eq!(snapshot.memory_free_mb, Some(131_072 - 111_771));
        assert_eq!(snapshot.gpu_load_percent, Some(37.0));
    }

    #[test]
    fn free_is_clamped_when_used_exceeds_total() {
        let snapshot =
            mlx_utilization_from(Some(8_192), Some(9_216), None).expect("snapshot built");
        assert_eq!(snapshot.memory_free_mb, Some(0));
    }

    #[test]
    fn returns_none_when_nothing_is_available() {
        assert!(mlx_utilization_from(None, None, None).is_none());
    }

    #[test]
    fn load_only_snapshot_leaves_memory_unset() {
        let snapshot =
            mlx_utilization_from(None, None, Some(55.0)).expect("snapshot built from load only");
        assert_eq!(snapshot.gpu_load_percent, Some(55.0));
        assert_eq!(snapshot.memory_total_mb, None);
        assert_eq!(snapshot.memory_free_mb, None);
    }

    // Live end-to-end probe against this machine's real `sysctl`/`vm_stat`/`ioreg`.
    // Ignored by default (machine-dependent); run with `--ignored` on Apple Silicon.
    #[tokio::test]
    #[ignore]
    async fn live_mlx_utilization_probe_reports_system_memory() {
        let snapshot = query_mlx_utilization()
            .await
            .expect("Apple Silicon should report a utilization snapshot");
        let total = snapshot
            .memory_total_mb
            .expect("total unified memory present");
        let used = snapshot.memory_used_mb.expect("system used memory present");
        assert!(used <= total, "used {used} must not exceed total {total}");
        assert_eq!(snapshot.memory_free_mb, Some(total - used));
        eprintln!("live mlx utilization snapshot: {snapshot:?}");
    }
}

#[cfg(test)]
mod preparation_scope_tests {
    use super::*;
    #[test]
    fn cpu_preparation_scope_preserves_legacy_parser_and_capabilities() {
        for value in [
            None,
            Some(""),
            Some("1"),
            Some("true"),
            Some("false"),
            Some("anything"),
        ] {
            assert_eq!(utility_job_scope(value), UtilityJobScope::All);
            assert_eq!(
                worker_capabilities_for_scope(&cpu_gpu(), utility_job_scope(value)),
                worker_capabilities_with_utility(&cpu_gpu(), true)
            );
        }
        assert_eq!(utility_job_scope(Some(" 0 ")), UtilityJobScope::Disabled);
        assert_eq!(
            worker_capabilities_for_scope(&cpu_gpu(), UtilityJobScope::Disabled),
            worker_capabilities_with_utility(&cpu_gpu(), false)
        );
        assert_eq!(
            worker_capabilities_for_scope(&cpu_gpu(), utility_job_scope(Some("model_download"))),
            vec![WorkerCapability::Cpu, WorkerCapability::ModelDownload]
        );
        for id in ["0", "1", "mlx", "auto", "CPU", " cpu "] {
            assert!(!is_cpu_worker(id));
            assert!(worker_capabilities_for_scope(
                &fallback_gpu(id),
                UtilityJobScope::ModelDownload
            )
            .is_empty());
            assert_eq!(
                worker_capabilities_for_scope(&fallback_gpu(id), UtilityJobScope::All),
                worker_capabilities_with_utility(&fallback_gpu(id), true)
            );
        }
    }
}

#[cfg(all(test, unix))]
mod bounded_probe_tests {
    use super::*;
    use nix::{sys::signal::kill, unistd::Pid};

    fn fake_probe(pid_file: &Path) -> Command {
        let mut command = Command::new("sh");
        command
            .args(["-c", "echo $$ > \"$1\"; exec sleep 30", "probe"])
            .arg(pid_file);
        command
    }
    async fn assert_reaped(pid_file: &Path) {
        let pid: i32 = std::fs::read_to_string(pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        for _ in 0..100 {
            if kill(Pid::from_raw(pid), None).is_err() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("bounded probe child {pid} is still alive or unreaped");
    }
    #[tokio::test]
    async fn timeout_kills_and_reaps_async_probe() {
        let dir = tempfile::tempdir().unwrap();
        let pid = dir.path().join("pid");
        assert!(matches!(
            run_bounded_command(fake_probe(&pid), Duration::from_millis(200)).await,
            Err(GpuDiscoveryFailure::Timeout)
        ));
        assert_reaped(&pid).await;
    }
    #[tokio::test]
    async fn cancellation_kills_and_reaps_async_probe() {
        let dir = tempfile::tempdir().unwrap();
        let pid = dir.path().join("pid");
        let command = fake_probe(&pid);
        let job = tokio::spawn(run_bounded_command(command, Duration::from_secs(30)));
        // The shell creates the file before it writes the pid.
        let written = || std::fs::read_to_string(&pid).is_ok_and(|text| text.ends_with('\n'));
        for _ in 0..100 {
            if written() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(written());
        job.abort();
        assert!(job.await.unwrap_err().is_cancelled());
        assert_reaped(&pid).await;
    }
    #[tokio::test]
    async fn probe_success_and_nonzero_exit_are_distinct() {
        let mut success = Command::new("sh");
        success.args(["-c", "printf 137438953472"]);
        let output = run_bounded_command(success, Duration::from_secs(1))
            .await
            .unwrap();
        assert_eq!(output.stdout, b"137438953472");
        let mut failure = Command::new("sh");
        failure.args(["-c", "exit 7"]);
        assert!(matches!(
            run_bounded_command(failure, Duration::from_secs(1)).await,
            Err(GpuDiscoveryFailure::NonZeroExit)
        ));
    }
    #[tokio::test]
    async fn sync_probe_timeout_kills_and_waits_and_success_keeps_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let pid = dir.path().join("pid");
        let mut command = std::process::Command::new("sh");
        command
            .args(["-c", "echo $$ > \"$1\"; exec sleep 30", "probe"])
            .arg(&pid);
        assert!(run_bounded_sync_probe(command, Duration::from_millis(200)).is_none());
        assert_reaped(&pid).await;
        let mut command = std::process::Command::new("sh");
        command.args(["-c", "printf 137438953472"]);
        assert_eq!(
            run_bounded_sync_probe(command, Duration::from_secs(1))
                .unwrap()
                .stdout,
            b"137438953472"
        );
    }
}

#[cfg(test)]
mod utilization_eviction_tests {
    use super::*;

    #[tokio::test]
    async fn eviction_invalidates_the_old_budget_and_preserves_other_devices() {
        let gpu_id = "llm-eviction-test";
        let other_id = "llm-eviction-other-device";
        let cache = GPU_UTILIZATION_CACHE.get_or_init(Default::default);
        let snapshot = |free| WorkerUtilizationSnapshot {
            memory_total_mb: Some(98_000),
            memory_used_mb: Some(98_000 - free),
            memory_free_mb: Some(free),
            gpu_load_percent: Some(0.0),
        };
        {
            let mut entries = cache.lock().await;
            entries.insert(gpu_id.to_owned(), (Instant::now(), Some(snapshot(35_000))));
            entries.insert(
                other_id.to_owned(),
                (Instant::now(), Some(snapshot(35_000))),
            );
        }
        invalidate_gpu_utilization(gpu_id).await;
        let refreshed =
            cached_gpu_utilization_with(gpu_id, cache, Duration::from_secs(60), |_| async {
                Some(snapshot(90_000))
            })
            .await;
        assert_eq!(refreshed, Some(snapshot(90_000)));
        let mut entries = cache.lock().await;
        assert_eq!(entries[other_id].1, Some(snapshot(35_000)));
        entries.remove(gpu_id);
        entries.remove(other_id);
    }
}
