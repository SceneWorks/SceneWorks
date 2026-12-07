//! Candle CUDA hardware probe, VRAM sampling, and exceeded-bound helpers.
use super::*;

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
