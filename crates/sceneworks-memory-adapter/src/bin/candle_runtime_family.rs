//! Candle CUDA hardware probe, VRAM sampling, generic endpoint helpers, and exceeded-bound
//! checks (`SW-7069`).
use super::*;

pub(super) const ENDPOINT_ADMISSION_WAIT: Duration = Duration::from_secs(600);
pub(super) const ENDPOINT_MAX_UTILIZATION_PERCENT: u64 = 30;

pub(super) fn certifying_wddm_idle_config() -> StableIdleConfig {
    StableIdleConfig::new(2.0, 5, 64, 200)
}

pub(super) fn certifying_vram_probe() -> VramProbe {
    VramProbe::start_rendered().assert_stable_idle(certifying_wddm_idle_config())
}

pub(super) fn decimal_gb_to_bytes(value: f64) -> u64 {
    (value * 1.0e9).round() as u64
}

pub(super) fn nvcc_runtime() -> Result<String, String> {
    let executable = if cfg!(windows) {
        PathBuf::from(protocol::required_env("CUDA_PATH")?)
            .join("bin")
            .join("nvcc.exe")
    } else {
        PathBuf::from("/usr/local/cuda/bin/nvcc")
    };
    let output = Command::new(&executable)
        .arg("--version")
        .output()
        .map_err(|error| format!("start {}: {error}", executable.display()))?;
    if !output.status.success() {
        return Err(format!("{} --version failed", executable.display()));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    stdout
        .split("release ")
        .nth(1)
        .and_then(|tail| tail.split(',').next())
        .map(str::trim)
        .map(str::to_owned)
        .ok_or_else(|| format!("cannot parse CUDA runtime from {}", executable.display()))
}

pub(super) fn probe_hardware() -> Result<Value, String> {
    let smi = NvidiaSmi::resolve()?;
    let fields = smi.query("index,name,compute_cap,driver_version,memory.total")?;
    let columns: Vec<_> = fields.split(',').map(str::trim).collect();
    if columns.len() != 5 {
        return Err(format!(
            "nvidia-smi returned {} fields instead of 5: {fields:?}",
            columns.len()
        ));
    }
    let total_mib: u64 = columns[4]
        .parse()
        .map_err(|error| format!("parse nvidia-smi memory.total: {error}"))?;
    Ok(json!({
        "hardware": {
            "probe": format!("{} selected through CUDA_VISIBLE_DEVICES", smi.executable.display()),
            "memoryBytes": total_mib * MIB,
            "deviceId": columns[0],
            "name": columns[1],
            "computeCapability": columns[2],
            "driverVersion": columns[3],
            "runtimeVersion": nvcc_runtime()?,
        }
    }))
}

pub(super) fn valid_gpu_uuid(value: &str) -> bool {
    let Some(uuid) = value.strip_prefix("GPU-") else {
        return false;
    };
    uuid.len() == 36
        && uuid.bytes().enumerate().all(|(index, byte)| {
            if [8, 13, 18, 23].contains(&index) {
                byte == b'-'
            } else {
                byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)
            }
        })
}

pub(super) fn validate_endpoint_device_binding(
    visible: &str,
    physical: &str,
    uuid: &str,
) -> Result<(), String> {
    if !matches!(visible, "0" | "1") || visible != physical || !valid_gpu_uuid(uuid) {
        return Err("endpoint capture requires identical physical index 0/1 in CUDA_VISIBLE_DEVICES and SCENEWORKS_GPU_ID, plus a canonical expected GPU UUID".into());
    }
    Ok(())
}

pub(super) fn endpoint_expected_uuid() -> Result<String, String> {
    let visible = protocol::required_env("CUDA_VISIBLE_DEVICES")?;
    let physical = protocol::required_env("SCENEWORKS_GPU_ID")?;
    let expected = protocol::required_env("SCENEWORKS_ENDPOINT_EXPECTED_GPU_UUID")
        .or_else(|_| protocol::required_env("SCENEWORKS_SDXL_EXPECTED_GPU_UUID"))?;
    validate_endpoint_device_binding(&visible, &physical, &expected)?;
    Ok(expected)
}

pub(super) fn endpoint_context_uuid() -> Result<String, String> {
    let device = runtime_cuda::media::default_device()
        .map_err(|error| format!("endpoint CUDA context: {error}"))?;
    let cuda = device.as_cuda_device().map_err(|error| error.to_string())?;
    let uuid = cuda
        .cuda_stream()
        .context()
        .uuid()
        .map_err(|error| error.to_string())?;
    let bytes = uuid.bytes.map(|byte| byte as u8);
    let hex = sceneworks_core::hashing::hex(&bytes);
    Ok(format!(
        "GPU-{}-{}-{}-{}-{}",
        &hex[..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..]
    ))
}

pub(super) fn wait_for_endpoint_idle(
    mut query: impl FnMut(Duration) -> Result<String, String>,
    elapsed: impl Fn() -> Duration,
    mut sleep: impl FnMut(Duration),
) -> Result<Vec<u64>, String> {
    let timeout = ENDPOINT_ADMISSION_WAIT;
    let mut samples = std::collections::VecDeque::new();
    let mut used = Vec::new();
    let mut last_log: Option<Duration> = None;
    while elapsed() < timeout {
        let fields = query(
            timeout
                .saturating_sub(elapsed())
                .min(Duration::from_secs(5)),
        )
        .map_err(|error| format!("endpoint activity telemetry: {error}; samples={samples:?}"))?;
        if samples.len() == 20 {
            samples.pop_front();
        }
        samples.push_back(format!("{}ms:{fields}", elapsed().as_millis()));
        if last_log.is_none_or(|at| elapsed().saturating_sub(at) >= Duration::from_secs(60)) {
            last_log = Some(elapsed());
            eprintln!(
                "endpoint selected-device admission sample (memory.used,memory.free,utilization.gpu,utilization.memory): {}",
                samples.back().unwrap()
            );
        }
        let values = fields
            .split(',')
            .map(|value| value.trim().parse::<u64>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| {
                format!("endpoint invalid activity telemetry: {error}; samples={samples:?}")
            })?;
        if values.len() != 4
            || values[2] > 100
            || values[3] > 100
            || values[0].checked_mul(MIB).is_none()
            || values[1].checked_mul(MIB).is_none()
        {
            return Err(format!(
                "endpoint invalid activity telemetry; samples={samples:?}"
            ));
        }
        if values[1] < 16 * 1024 || values[2] > ENDPOINT_MAX_UTILIZATION_PERCENT {
            used.clear();
        } else {
            used.push(values[0]);
            if used.iter().max().unwrap() - used.iter().min().unwrap() > 64 {
                used.clear();
                used.push(values[0]);
            }
            if used.len() == 5 && elapsed() <= timeout {
                return Ok(used);
            }
        }
        sleep(Duration::from_millis(200).min(timeout.saturating_sub(elapsed())));
    }
    Err(format!("endpoint did not settle within {}s to five consecutive samples with at least 16 GiB free, utilization <= {ENDPOINT_MAX_UTILIZATION_PERCENT}% and <=64 MiB drift; samples={samples:?}", timeout.as_secs()))
}

pub(super) fn endpoint_vram_probe() -> Result<VramProbe, String> {
    let expected = endpoint_expected_uuid()?;
    let smi = NvidiaSmi::resolve()?;
    let physical_uuid = smi.query_bounded("uuid", Duration::from_secs(5))?;
    if physical_uuid != expected {
        return Err(format!(
            "endpoint physical UUID mismatch: expected {expected}, observed {physical_uuid}"
        ));
    }
    let started = Instant::now();
    let _samples = wait_for_endpoint_idle(
        |timeout| {
            smi.query_bounded(
                "memory.used,memory.free,utilization.gpu,utilization.memory",
                timeout,
            )
        },
        || started.elapsed(),
        std::thread::sleep,
    )?;
    let uuid = endpoint_context_uuid()?;
    if uuid != expected {
        return Err(format!(
            "endpoint CUDA context UUID mismatch: expected {expected}, observed {uuid}"
        ));
    }
    Ok(VramProbe::start_rendered())
}

pub(super) fn retain_endpoint_output(request: &Value, output: &Image) -> Result<Value, String> {
    let path = request
        .get("outputPath")
        .and_then(Value::as_str)
        .ok_or("endpoint output retention requires outputPath")?;
    let (width, height) = protocol::target_geometry(request)?;
    if output.width != width
        || output.height != height
        || output.pixels.len() != output.width as usize * output.height as usize * 3
        || output.pixels.len() < 3
    {
        return Err("endpoint output is not the requested RGB8 geometry".into());
    }
    if !output
        .pixels
        .chunks_exact(3)
        .any(|pixel| pixel != &output.pixels[..3])
    {
        return Err("endpoint output is spatially flat".into());
    }
    image::save_buffer_with_format(
        path,
        &output.pixels,
        output.width,
        output.height,
        image::ColorType::Rgb8,
        image::ImageFormat::Png,
    )
    .map_err(|error| format!("retain endpoint PNG: {error}"))?;
    let rgb_path = PathBuf::from(path).with_extension("rgb");
    std::fs::write(&rgb_path, &output.pixels)
        .map_err(|error| format!("retain endpoint RGB: {error}"))?;
    let minimum = output.pixels.iter().min().copied().unwrap_or(0);
    let maximum = output.pixels.iter().max().copied().unwrap_or(0);
    Ok(json!({
        "path": path,
        "rgbPath": rgb_path,
        "width": output.width,
        "height": output.height,
        "channels": 3,
        "rgbBytes": output.pixels.len(),
        "spatiallyNonFlat": true,
        "minimumChannel": minimum,
        "maximumChannel": maximum,
        "rgbSha256": format!("{:x}", Sha256::digest(&output.pixels)),
    }))
}

pub(super) fn inspect_output(request: &Value) -> Result<Value, String> {
    let input = request
        .get("inputPath")
        .and_then(Value::as_str)
        .ok_or("PNG inputPath is required")?;
    let rgb = image::open(input)
        .map_err(|error| format!("decode served PNG: {error}"))?
        .into_rgb8();
    let output = Image {
        width: rgb.width(),
        height: rgb.height(),
        pixels: rgb.into_raw(),
    };
    Ok(json!({ "output": retain_endpoint_output(request, &output)? }))
}

pub(super) fn probe_endpoint() -> Result<Value, String> {
    let expected = endpoint_expected_uuid()?;
    let uuid = NvidiaSmi::resolve()?.query_bounded("uuid", Duration::from_secs(5))?;
    if uuid != expected {
        return Err(format!(
            "endpoint probe physical UUID mismatch: expected {expected}, observed {uuid}"
        ));
    }
    let mut response = probe()?;
    response["hardware"]["deviceId"] = json!(uuid);
    Ok(response)
}

pub(super) fn run_endpoint_capture(request: &Value) -> Result<Value, String> {
    let endpoint = request
        .get("endpoint")
        .or_else(|| request.get("sdxlEndpoint"))
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or("endpoint name is required")?;
    let expected = endpoint_expected_uuid()?;
    let smi = NvidiaSmi::resolve()?;
    let uuid = smi.query_bounded("uuid", Duration::from_secs(5))?;
    if uuid != expected {
        return Err(format!(
            "endpoint physical UUID mismatch: expected {expected}, observed {uuid}"
        ));
    }
    let used_bytes = || -> Result<u64, String> {
        let mib = smi
            .query_bounded("memory.used", Duration::from_secs(5))?
            .parse::<u64>()
            .map_err(|error| format!("endpoint memory.used: {error}"))?;
        mib.checked_mul(MIB)
            .ok_or_else(|| "endpoint memory.used overflow".into())
    };
    let before = used_bytes()?;
    let mut run_request = request.clone();
    run_request["action"] = json!("run");
    let mut fragment = run(&run_request)?;
    let after = used_bytes()?;
    let context_uuid = endpoint_context_uuid()?;
    if context_uuid != expected {
        return Err(format!(
            "endpoint logical CUDA0 context UUID mismatch: expected {expected}, observed {context_uuid}"
        ));
    }
    let whole_run_peak = fragment
        .pointer("/observedMemory/overall/activeBytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let load_peak = fragment
        .pointer("/observedMemory/conditioning/activeBytes")
        .and_then(Value::as_u64)
        .unwrap_or(whole_run_peak);
    let retained_output = fragment
        .as_object_mut()
        .and_then(|obj| obj.remove("retainedOutput"));
    let mut measurement = json!({
        "endpoint": endpoint,
        "inferencePin": protocol::INFERENCE_PIN,
        "deviceUuid": uuid,
        "cudaContextUuid": context_uuid,
        "logicalCudaDevice": 0,
        "baselineBytes": before,
        "loadPeakBytes": load_peak,
        "wholeRunPeakBytes": whole_run_peak,
        "wholeDevicePeakBytes": before.saturating_add(whole_run_peak),
        "providerDrop": {
            "beforeBytes": before,
            "afterBytes": after,
            "generatorDropped": true,
        },
        "engineBuild": {
            "adapterCandleFeature": cfg!(feature = "candle"),
        },
    });
    if let Some(output) = retained_output {
        measurement["output"] = output;
    }
    fragment["endpointMeasurement"] = measurement;
    Ok(fragment)
}

pub(super) fn packaged_anchor_loader_closures(
) -> Result<sceneworks_core::memory_anchor::AnchorLoaderClosures, String> {
    sceneworks_core::memory_anchor::load_anchor_loader_closures(
        sceneworks_core::memory_anchor::PACKAGED_ANCHOR_LOADER_CLOSURES,
    )
    .map_err(|error| format!("packaged anchor loader closures: {error}"))
}

pub(super) fn exceeded_bound_is_current(
    bound: &sceneworks_core::memory_anchor::ExceededBound,
    closures: &sceneworks_core::memory_anchor::AnchorLoaderClosures,
) -> bool {
    closures.digest_for(&bound.model_id, bound.backend)
        == Some(bound.source.loader_closure_digest.as_str())
}

pub(super) fn exceeded_bound_capture_refusal_in(
    store: &sceneworks_core::memory_anchor::MemoryAnchorStore,
    closures: &sceneworks_core::memory_anchor::AnchorLoaderClosures,
    request: &Value,
) -> Result<Option<String>, String> {
    let planned = protocol::planned(request)?;
    let target = planned
        .get("target")
        .ok_or_else(|| "planned.target must be an object".to_owned())?;
    let text = |field: &str| protocol::plan_optional_str(target, &format!("/{field}"));
    let (Some(model_id), Some(provider), Some(tier), Some(mode)) = (
        text("modelId"),
        text("provider"),
        text("tier"),
        text("mode"),
    ) else {
        return Ok(None);
    };
    let geometry = target.get("geometry");
    let dimension = |name: &str| geometry.and_then(|g| g.get(name)).and_then(Value::as_u64);
    let (Some(width), Some(height), Some(frames)) =
        (dimension("width"), dimension("height"), dimension("frames"))
    else {
        return Ok(None);
    };
    let variant = match text("transformerVariant") {
        Some("distilled") => {
            Some(sceneworks_core::memory_calibration::Ltx25TransformerVariant::Distilled)
        }
        Some("dev") => Some(sceneworks_core::memory_calibration::Ltx25TransformerVariant::Dev),
        _ => None,
    };
    let decoder = match text("decoder") {
        Some("conv") => Some(sceneworks_core::memory_calibration::Ltx25Decoder::Conv),
        Some("diffvae") => Some(sceneworks_core::memory_calibration::Ltx25Decoder::DiffVae),
        _ => None,
    };
    let current = sceneworks_core::memory_anchor::MemoryAnchorStore {
        schema_version: store.schema_version,
        anchors: Vec::new(),
        analytic_only: Vec::new(),
        component_deltas: Vec::new(),
        regime_anchors: Vec::new(),
        observed_operating_envelopes: Vec::new(),
        exceeded_bounds: store
            .exceeded_bounds
            .iter()
            .filter(|bound| exceeded_bound_is_current(bound, closures))
            .cloned()
            .collect(),
    };
    let Some(bound) =
        current.binding_exceeded_bound(sceneworks_core::memory_anchor::ExceededBoundQuery {
            model_id,
            model_family: None,
            route: None,
            provider,
            backend: sceneworks_core::memory_anchor::AnchorBackend::Candle,
            tier,
            transformer_variant: variant,
            decoder,
            mode,
            overlay: text("overlay").filter(|overlay| *overlay != "none"),
            reference_count: 0,
            width: u32::try_from(width)
                .map_err(|_| "planned geometry width overflows".to_owned())?,
            height: u32::try_from(height)
                .map_err(|_| "planned geometry height overflows".to_owned())?,
            frames: u32::try_from(frames)
                .map_err(|_| "planned geometry frames overflows".to_owned())?,
        })
    else {
        return Ok(None);
    };
    let Some(total_bytes) = request
        .pointer("/hardware/memoryBytes")
        .and_then(Value::as_u64)
    else {
        return Ok(None);
    };
    let headroom = 2 * GIB;
    let effective_bytes = total_bytes.saturating_sub(headroom);
    if !bound.refuses_host(total_bytes, effective_bytes, headroom) {
        return Ok(None);
    }
    Ok(Some(format!(
        "refusing capture under measured lower bound {}: observed {} bytes exceeds available budget on {} byte GPU",
        bound.id, bound.observed_footprint_bytes, total_bytes
    )))
}
