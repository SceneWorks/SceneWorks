//! Auxiliary Candle SDXL endpoint special actions retained for SW-7069 retirement.
//! Standard `"run"` dispatches `sdxl` through the generic registered-route runner.
use super::*;

pub(super) fn inspect_sdxl_output(request: &Value) -> Result<Value, String> {
    let input = request
        .get("inputPath")
        .and_then(Value::as_str)
        .ok_or("PNG inputPath is required")?;
    let rgb = image::open(input)
        .map_err(|error| format!("decode served SDXL PNG: {error}"))?
        .into_rgb8();
    let output = Image {
        width: rgb.width(),
        height: rgb.height(),
        pixels: rgb.into_raw(),
    };
    Ok(json!({ "output": retain_sdxl_endpoint_output(request, &output)? }))
}

pub(super) fn probe_sdxl_endpoint() -> Result<Value, String> {
    let expected = sdxl_endpoint_expected_uuid()?;
    let uuid = NvidiaSmi::resolve()?.query_bounded("uuid", Duration::from_secs(5))?;
    if uuid != expected {
        return Err(format!(
            "SDXL endpoint probe physical UUID mismatch: expected {expected}, observed {uuid}"
        ));
    }
    let mut response = probe()?;
    response["hardware"]["deviceId"] = json!(uuid);
    Ok(response)
}

pub(super) fn valid_sdxl_gpu_uuid(value: &str) -> bool {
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

pub(super) fn validate_sdxl_endpoint_binding(
    visible: &str,
    physical: &str,
    uuid: &str,
) -> Result<(), String> {
    if !matches!(visible, "0" | "1") || visible != physical || !valid_sdxl_gpu_uuid(uuid) {
        return Err("SDXL endpoint requires identical physical index 0/1 in CUDA_VISIBLE_DEVICES and SCENEWORKS_GPU_ID, plus a canonical SCENEWORKS_SDXL_EXPECTED_GPU_UUID".into());
    }
    Ok(())
}

pub(super) fn sdxl_endpoint_expected_uuid() -> Result<String, String> {
    let visible = protocol::required_env("CUDA_VISIBLE_DEVICES")?;
    let physical = protocol::required_env("SCENEWORKS_GPU_ID")?;
    let expected = protocol::required_env("SCENEWORKS_SDXL_EXPECTED_GPU_UUID")?;
    validate_sdxl_endpoint_binding(&visible, &physical, &expected)?;
    Ok(expected)
}

pub(super) fn sdxl_endpoint_context_uuid() -> Result<String, String> {
    let device = runtime_cuda::media::default_device()
        .map_err(|error| format!("SDXL endpoint CUDA context: {error}"))?;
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

#[allow(dead_code)]
pub(super) const SDXL_ADMISSION_WAIT: Duration = Duration::from_secs(600);
#[allow(dead_code)]
pub(super) const SDXL_MAX_UTILIZATION_PERCENT: u64 = 30;

#[allow(dead_code)]
pub(super) fn wait_for_sdxl_idle(
    mut query: impl FnMut(Duration) -> Result<String, String>,
    elapsed: impl Fn() -> Duration,
    mut sleep: impl FnMut(Duration),
) -> Result<Vec<u64>, String> {
    let timeout = SDXL_ADMISSION_WAIT;
    let mut samples = std::collections::VecDeque::new();
    let mut used = Vec::new();
    let mut last_log: Option<Duration> = None;
    while elapsed() < timeout {
        let fields = query(
            timeout
                .saturating_sub(elapsed())
                .min(Duration::from_secs(5)),
        )
        .map_err(|error| {
            format!("SDXL endpoint activity telemetry: {error}; samples={samples:?}")
        })?;
        if samples.len() == 20 {
            samples.pop_front();
        }
        samples.push_back(format!("{}ms:{fields}", elapsed().as_millis()));
        if last_log.is_none_or(|at| elapsed().saturating_sub(at) >= Duration::from_secs(60)) {
            last_log = Some(elapsed());
            eprintln!(
                "SDXL endpoint selected-device admission sample (memory.used,memory.free,utilization.gpu,utilization.memory): {}",
                samples.back().unwrap()
            );
        }
        let values = fields
            .split(',')
            .map(|value| value.trim().parse::<u64>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| {
                format!("SDXL endpoint invalid activity telemetry: {error}; samples={samples:?}")
            })?;
        if values.len() != 4
            || values[2] > 100
            || values[3] > 100
            || values[0].checked_mul(MIB).is_none()
            || values[1].checked_mul(MIB).is_none()
        {
            return Err(format!(
                "SDXL endpoint invalid activity telemetry; samples={samples:?}"
            ));
        }
        if values[1] < 16 * 1024 || values[2] > SDXL_MAX_UTILIZATION_PERCENT {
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
    Err(format!("SDXL endpoint did not settle within {}s to five consecutive samples with at least 16 GiB free, utilization <= {SDXL_MAX_UTILIZATION_PERCENT}% and <=64 MiB drift; samples={samples:?}", timeout.as_secs()))
}

pub(super) fn retain_sdxl_endpoint_output(
    request: &Value,
    output: &Image,
) -> Result<Value, String> {
    let path = request
        .get("outputPath")
        .and_then(Value::as_str)
        .ok_or("SDXL endpoint requires outputPath")?;
    let (width, height) = protocol::target_geometry(request)?;
    if output.width != width
        || output.height != height
        || output.pixels.len() != output.width as usize * output.height as usize * 3
        || output.pixels.len() < 3
    {
        return Err("SDXL endpoint output is not the requested RGB8 geometry".into());
    }
    if !output
        .pixels
        .as_chunks::<3>()
        .0
        .iter()
        .any(|pixel| pixel.as_slice() != &output.pixels[..3])
    {
        return Err("SDXL endpoint output is spatially flat".into());
    }
    image::save_buffer_with_format(
        path,
        &output.pixels,
        output.width,
        output.height,
        image::ColorType::Rgb8,
        image::ImageFormat::Png,
    )
    .map_err(|error| format!("retain SDXL endpoint PNG: {error}"))?;
    let rgb_path = PathBuf::from(path).with_extension("rgb");
    std::fs::write(&rgb_path, &output.pixels)
        .map_err(|error| format!("retain SDXL endpoint RGB: {error}"))?;
    let minimum = output.pixels.iter().min().copied().unwrap_or(0);
    let maximum = output.pixels.iter().max().copied().unwrap_or(0);
    Ok(json!({
        "path": path, "rgbPath": rgb_path, "width": output.width, "height": output.height,
        "channels": 3, "rgbBytes": output.pixels.len(), "spatiallyNonFlat": true,
        "minimumChannel": minimum, "maximumChannel": maximum,
        "rgbSha256": format!("{:x}", Sha256::digest(&output.pixels)),
    }))
}

pub(super) fn run_sdxl_endpoint(request: &Value) -> Result<Value, String> {
    let endpoint = request
        .get("sdxlEndpoint")
        .and_then(Value::as_str)
        .ok_or("SDXL endpoint name is required")?;
    let expected_rung = match endpoint {
        "resident" => "resident",
        "sequential" => "bounded_attention",
        _ => return Err("SDXL endpoint must be resident or sequential".into()),
    };
    if protocol::planned_provider(request)? != "sdxl"
        || protocol::planned_tier(request)? != "q4"
        || protocol::planned_rung(request)? != expected_rung
        || protocol::planned_optional_str(request, "/target/modelId")? != Some("sdxl")
    {
        return Err("SDXL endpoint only accepts base SDXL q4 and its exact endpoint rung".into());
    }
    let expected = sdxl_endpoint_expected_uuid()?;
    let (width, height) = protocol::target_geometry(request)?;
    let parameters = protocol::strategy_parameters(request)?;
    let expected_parameters = if endpoint == "resident" {
        json!({})
    } else {
        json!({
            "stageResidency": true, "decodeTileEdge": 256, "decodeOverlap": 64,
            "attentionChunkSize": 16_777_216,
        })
    };
    if (width, height) != (1024, 1024) || json!(parameters) != expected_parameters {
        return Err("SDXL endpoint requires 1024-square geometry and the exact resident/fully-optimized composition".into());
    }
    let smi = NvidiaSmi::resolve()?;
    let uuid = smi.query_bounded("uuid", Duration::from_secs(5))?;
    if uuid != expected {
        return Err(format!(
            "SDXL endpoint physical UUID mismatch: expected {expected}, observed {uuid}"
        ));
    }
    let used_bytes = || -> Result<u64, String> {
        let mib = smi
            .query_bounded("memory.used", Duration::from_secs(5))?
            .parse::<u64>()
            .map_err(|error| format!("SDXL endpoint memory.used: {error}"))?;
        mib.checked_mul(MIB)
            .ok_or_else(|| "SDXL endpoint memory.used overflow".into())
    };
    let before = used_bytes()?;
    let mut fragment = run(request)?;
    let after = used_bytes()?;
    fragment["endpointMeasurement"]["providerDrop"] = json!({
        "beforeBytes": before, "afterBytes": after, "generatorDropped": true,
    });
    fragment["endpointMeasurement"]["deviceUuid"] = json!(uuid);
    let context_uuid = sdxl_endpoint_context_uuid()?;
    if context_uuid != expected {
        return Err(format!(
            "SDXL endpoint logical CUDA0 context UUID mismatch: expected {expected}, observed {context_uuid}"
        ));
    }
    fragment["endpointMeasurement"]["cudaContextUuid"] = json!(context_uuid);
    fragment["endpointMeasurement"]["logicalCudaDevice"] = json!(0);
    fragment["endpointMeasurement"]["endpoint"] = json!(endpoint);
    Ok(fragment)
}
