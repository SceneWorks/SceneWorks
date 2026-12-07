//! MLX runtime hardware probe, telemetry, watchdog, and exceeded-bound helpers (`SW-7069`).
use super::*;

pub(super) fn command(program: &str, args: &[&str]) -> Result<String, String> {
    let output = Command::new(program)
        .args(args)
        .output()
        .map_err(|error| format!("start {program}: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "{program} {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

pub(super) fn sysctl(name: &str) -> Result<String, String> {
    command("/usr/sbin/sysctl", &["-n", name])
}

pub(super) fn integer(value: &str, label: &str) -> Result<u64, String> {
    value
        .trim()
        .parse()
        .map_err(|error| format!("parse {label}={value:?}: {error}"))
}

pub(super) fn positive_integer(value: Option<&str>, label: &str) -> Result<Option<u64>, String> {
    value
        .map(|value| integer(value, label))
        .transpose()
        .map(|value| value.filter(|value| *value > 0))
}

pub(super) fn resolve_wired_limit(
    override_bytes: Option<&str>,
    iogpu_limit_mb: Option<&str>,
    kernel_limit_bytes: Option<&str>,
    mlx_default_memory_limit: usize,
) -> Result<WiredLimit, String> {
    if let Some(value) = override_bytes {
        let bytes = integer(value, "SCENEWORKS_MLX_WIRED_LIMIT_BYTES")?;
        if bytes == 0 {
            return Err("SCENEWORKS_MLX_WIRED_LIMIT_BYTES must be greater than zero".to_owned());
        }
        return Ok(WiredLimit {
            bytes,
            source: "SCENEWORKS_MLX_WIRED_LIMIT_BYTES",
        });
    }
    if let Some(megabytes) = positive_integer(iogpu_limit_mb, "iogpu.wired_limit_mb")? {
        let bytes = megabytes
            .checked_mul(1024 * 1024)
            .ok_or_else(|| "iogpu.wired_limit_mb overflows bytes".to_owned())?;
        return Ok(WiredLimit {
            bytes,
            source: "iogpu.wired_limit_mb",
        });
    }
    if let Some(bytes) = positive_integer(kernel_limit_bytes, "kern.memorystatus_wired_mem_limit")?
    {
        return Ok(WiredLimit {
            bytes,
            source: "kern.memorystatus_wired_mem_limit",
        });
    }

    // MLX documents its untouched default memory limit as 1.5x recommendedMaxWorkingSetSize.
    let bytes = u64::try_from(mlx_default_memory_limit)
        .map_err(|_| "MLX default memory limit does not fit u64".to_owned())?
        / 3
        * 2;
    if bytes == 0 {
        return Err(
            "cannot resolve a nonzero wired ceiling from host policy or the MLX default memory limit"
                .to_owned(),
        );
    }
    Ok(WiredLimit {
        bytes,
        source: "mlx_default_memory_limit/1.5",
    })
}

pub(super) fn metal_device() -> Result<String, String> {
    let raw = command(
        "/usr/sbin/system_profiler",
        &["SPDisplaysDataType", "-json"],
    )?;
    let value: Value = serde_json::from_str(&raw)
        .map_err(|error| format!("parse system_profiler JSON: {error}"))?;
    fn find_name(value: &Value) -> Option<&str> {
        match value {
            Value::Object(map) => map
                .get("sppci_model")
                .and_then(Value::as_str)
                .or_else(|| map.values().find_map(find_name)),
            Value::Array(items) => items.iter().find_map(find_name),
            _ => None,
        }
    }
    find_name(&value)
        .map(str::to_owned)
        .ok_or_else(|| "system_profiler did not report a Metal display device".to_owned())
}

pub(super) fn probe() -> Result<Value, String> {
    let memory_bytes = integer(&sysctl("hw.memsize")?, "hw.memsize")?;
    let override_bytes = std::env::var("SCENEWORKS_MLX_WIRED_LIMIT_BYTES").ok();
    let iogpu_limit_mb = sysctl("iogpu.wired_limit_mb").ok();
    let kernel_limit_bytes = sysctl("kern.memorystatus_wired_mem_limit").ok();
    let mlx_default_memory_limit = get_memory_limit();
    let wired_limit = resolve_wired_limit(
        override_bytes.as_deref(),
        iogpu_limit_mb.as_deref(),
        kernel_limit_bytes.as_deref(),
        mlx_default_memory_limit,
    )?;
    Ok(json!({
        "hardware": {
            "probe": format!(
                "sysctl + sw_vers + system_profiler + mlx_rs::memory::get_memory_limit; wired={}",
                wired_limit.source
            ),
            "memoryBytes": memory_bytes,
            "model": sysctl("hw.model")?,
            "chip": sysctl("machdep.cpu.brand_string")?,
            "osVersion": command("/usr/bin/sw_vers", &["-productVersion"])?,
            "metalDevice": metal_device()?,
            "mlxMemoryLimitBytes": mlx_default_memory_limit,
            "wiredLimitBytes": wired_limit.bytes,
        }
    }))
}

pub(super) fn gpu_view_retries() -> (u64, u64) {
    (
        runtime_macos::media::coherence::retries(),
        runtime_macos::llm::primitives::coherence::retries(),
    )
}

pub(super) fn report_gpu_view_retries(before: (u64, u64)) {
    let after = gpu_view_retries();
    protocol::defer_note(format!(
        "GPU-view coherence retries during this render: mlx_gen={} mlx_llm={} (sc-22414)",
        after.0.saturating_sub(before.0),
        after.1.saturating_sub(before.1),
    ));
}

/// Generic watchdog attestation handshake for watched canary / campaign-entry actions.
pub(super) fn read_watchdog_attestation(request: &Value) -> Result<Option<Value>, String> {
    let required = request.pointer("/planned/_watchdog").is_some();
    let socket_path = std::env::var("SCENEWORKS_MEMORY_WATCHDOG_SOCKET")
        .ok()
        .filter(|value| !value.trim().is_empty());
    let Some(socket_path) = socket_path else {
        if required {
            return Err(
                "watched canary/campaign action requires SCENEWORKS_MEMORY_WATCHDOG_SOCKET"
                    .to_owned(),
            );
        }
        return Ok(None);
    };
    let mut stream = UnixStream::connect(&socket_path)
        .map_err(|error| format!("connect watchdog socket {socket_path}: {error}"))?;
    let mut payload = Vec::new();
    for _ in 0..4096 {
        let mut byte = [0_u8; 1];
        stream
            .read_exact(&mut byte)
            .map_err(|error| format!("read watchdog attestation: {error}"))?;
        if byte[0] == b'\n' {
            let line = String::from_utf8(payload)
                .map_err(|error| format!("watchdog attestation is not UTF-8: {error}"))?;
            let attestation: Value = serde_json::from_str(&line)
                .map_err(|error| format!("parse watchdog attestation JSON: {error}"))?;
            return Ok(Some(attestation));
        }
        payload.push(byte[0]);
    }
    Err("watchdog attestation exceeded 4096 bytes".to_owned())
}

/// Apply optional generic MLX footprint/wired limits declared on `planned._watchdog`.
pub(super) fn apply_watchdog_mlx_limits(request: &Value) -> Result<Option<Value>, String> {
    let Some(max_footprint) = request
        .pointer("/planned/_watchdog/maxFootprintBytes")
        .and_then(Value::as_u64)
    else {
        return Ok(None);
    };
    if max_footprint == 0 {
        return Err("planned._watchdog.maxFootprintBytes must be positive".to_owned());
    }
    let limit = usize::try_from(max_footprint)
        .map_err(|_| "planned._watchdog.maxFootprintBytes overflows usize".to_owned())?;
    let untouched = get_memory_limit();
    let wired = limit.min(untouched / 3 * 2).max(1);
    let _ = mlx_rs::memory::set_memory_limit(limit);
    let _ = mlx_rs::memory::set_wired_limit(wired);
    Ok(Some(json!({
        "memoryLimitBytes": max_footprint,
        "wiredLimitBytes": wired as u64,
    })))
}

/// Generic watched route execution: runs any registered route through `generic_runner` while
/// enforcing watchdog attestation and MLX footprint caps when requested.
pub(super) fn run_watched_registered_route(action: &str, request: &Value) -> Result<Value, String> {
    let watchdog = read_watchdog_attestation(request)?;
    let mlx_limits = apply_watchdog_mlx_limits(request)?;
    let mut run_request = request.clone();
    run_request["action"] = json!("run");
    let fragment = run(&run_request)?;
    if matches!(action, "campaign_entry" | "bounded_campaign_entry") {
        return Ok(fragment);
    }
    // Non-ingestible diagnostic canary envelope derived solely from generic `planned` fields.
    let planned = protocol::planned(request)?;
    Ok(json!({
        "schemaVersion": 1,
        "action": action,
        "diagnosticOnly": true,
        "promotable": false,
        "ingestible": false,
        "inferenceRevision": protocol::INFERENCE_PIN,
        "calibrationFingerprint": planned.get("calibrationFingerprint").cloned().unwrap_or(Value::Null),
        "fixture": planned.get("fixture").cloned().unwrap_or(Value::Null),
        "target": planned.get("target").cloned().unwrap_or(Value::Null),
        "strategy": planned.get("strategy").cloned().unwrap_or(Value::Null),
        "watchdog": watchdog.unwrap_or_else(|| json!({ "required": false })),
        "mlxLimits": mlx_limits,
        "result": fragment,
    }))
}

pub(super) fn exceeded_bound_headroom_bytes() -> u64 {
    sceneworks_core::memory_anchor::gib_to_bytes(
        (sceneworks_core::memory_anchor::MLX_GENERIC_HEADROOM_GB
            - sceneworks_core::memory_anchor::LEGACY_UNIFIED_FALLBACK_RESERVE_GB)
            .max(0.0),
    )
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
            backend: sceneworks_core::memory_anchor::AnchorBackend::Mlx,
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
    let hardware_bytes = request
        .pointer("/hardware/memoryBytes")
        .and_then(Value::as_u64)
        .ok_or_else(|| "run request.hardware.memoryBytes must be an integer".to_owned())?;
    let budget_bytes = hardware_bytes.saturating_sub(sceneworks_core::memory_anchor::gib_to_bytes(
        sceneworks_core::memory_anchor::LEGACY_UNIFIED_FALLBACK_RESERVE_GB,
    ));
    let headroom_bytes = exceeded_bound_headroom_bytes();
    let required_bytes = bound.required_bytes(headroom_bytes);
    if !bound.refuses_host(hardware_bytes, budget_bytes, headroom_bytes) {
        return Ok(None);
    }
    Ok(Some(format!(
        "{model_id}:{tier}:mlx at {width}x{height}x{frames} carries a CURRENT measured lower bound \
         this host cannot carry: {bound} recorded {} bytes of physical footprint at {}x{}x{} on a \
         {}-byte host without completing ({}), under the loader closure this run loads \
         (config/anchor-loader-closures.json declares the same digest for {model_id}:mlx at the \
         pinned inference revision). This capture needs at least {required_bytes} bytes and an \
         empty host offers {budget_bytes}. Refusing before the load: the runner classifies this \
         cell exceeded_current and never schedules it, and re-running it would spend the session \
         re-measuring a stop already on file. Once the loader closure moves, the bound stales, the \
         cell is runnable again and this seam refuses nothing — the capture then supersedes the \
         bound. Production keeps refusing this request whether or not the bound is current \
         (video_admission::exceeded_bound_refusal): the runtime never demotes a measurement.",
        bound.observed_footprint_bytes,
        bound.geometry.width,
        bound.geometry.height,
        bound.geometry.frames,
        bound.host_memory_bytes,
        bound.reason,
        bound = bound.id,
    )))
}
