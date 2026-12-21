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

const WATCHDOG_SOCKET_TIMEOUT: Duration = Duration::from_secs(5);
const WATCHDOG_MAX_LINE_BYTES: usize = 4096;

/// Active Unix-domain socket lease with the external memory calibration watchdog.
///
/// Completes the `hello -> ACK <nonce> -> GO <nonce>` handshake before any model allocation
/// starts, keeps the stream open for the entire watched execution (the watchdog fails closed if
/// the attestation channel closes early), and completes with optional declared `PHASE` markers
/// plus `DONE <nonce>` -> `BYE <nonce>` on normal completion.
pub(super) struct WatchdogSocketGuard {
    stream: UnixStream,
    nonce: String,
    attestation: Value,
    provider_phases: Vec<String>,
    next_phase_index: usize,
}

fn read_watchdog_line(stream: &mut UnixStream) -> Result<String, String> {
    let mut payload = Vec::new();
    for _ in 0..WATCHDOG_MAX_LINE_BYTES {
        let mut byte = [0_u8; 1];
        stream
            .read_exact(&mut byte)
            .map_err(|error| format!("read watchdog message: {error}"))?;
        if byte[0] == b'\n' {
            if payload.last() == Some(&b'\r') {
                payload.pop();
            }
            return String::from_utf8(payload)
                .map_err(|error| format!("watchdog message is not UTF-8: {error}"));
        }
        payload.push(byte[0]);
    }
    Err(format!(
        "watchdog message exceeded {WATCHDOG_MAX_LINE_BYTES} bytes"
    ))
}

impl WatchdogSocketGuard {
    pub(super) fn connect(socket_path: &str) -> Result<Self, String> {
        let mut stream = UnixStream::connect(socket_path)
            .map_err(|error| format!("connect watchdog socket {socket_path}: {error}"))?;
        stream
            .set_read_timeout(Some(WATCHDOG_SOCKET_TIMEOUT))
            .map_err(|error| format!("configure watchdog read timeout: {error}"))?;
        stream
            .set_write_timeout(Some(WATCHDOG_SOCKET_TIMEOUT))
            .map_err(|error| format!("configure watchdog write timeout: {error}"))?;

        let hello_line = read_watchdog_line(&mut stream)?;
        let mut attestation: Value = serde_json::from_str(&hello_line)
            .map_err(|error| format!("parse watchdog attestation JSON: {error}"))?;
        let obj = attestation
            .as_object_mut()
            .ok_or_else(|| "watchdog attestation payload must be a JSON object".to_owned())?;
        let nonce = obj
            .remove("nonce")
            .and_then(|value| value.as_str().map(str::to_owned))
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| "watchdog attestation omitted non-empty nonce".to_owned())?;

        stream
            .write_all(format!("ACK {nonce}\n").as_bytes())
            .and_then(|()| stream.flush())
            .map_err(|error| format!("write watchdog ACK: {error}"))?;

        let go_line = read_watchdog_line(&mut stream)?;
        let expected_go = format!("GO {nonce}");
        if go_line != expected_go {
            return Err(format!(
                "watchdog did not release allocation work: expected {expected_go:?}, got {go_line:?}"
            ));
        }

        obj.insert("required".to_owned(), json!(true));
        let provider_phases = obj
            .get("providerPhases")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        Ok(Self {
            stream,
            nonce,
            attestation,
            provider_phases,
            next_phase_index: 0,
        })
    }

    pub(super) fn attestation(&self) -> &Value {
        &self.attestation
    }

    /// Emit the next authenticated provider phase marker at its real execution boundary, waiting
    /// for `PHASE_ACK` before allowing that phase's work to proceed.
    pub(super) fn mark_phase(&mut self, phase: &str) -> Result<(), String> {
        if self.provider_phases.is_empty() {
            return Ok(());
        }
        let Some(expected) = self.provider_phases.get(self.next_phase_index) else {
            return Err(format!(
                "watchdog received unexpected extra provider phase {phase:?}"
            ));
        };
        if expected != phase {
            return Err(format!(
                "watchdog provider phase out of order: expected {expected:?}, got {phase:?}"
            ));
        }
        let sequence = self.next_phase_index + 1;
        self.stream
            .write_all(format!("PHASE {} {sequence} {phase}\n", self.nonce).as_bytes())
            .and_then(|()| self.stream.flush())
            .map_err(|error| format!("write watchdog provider phase {phase}: {error}"))?;
        let ack = read_watchdog_line(&mut self.stream)?;
        let expected_ack = format!("PHASE_ACK {} {sequence} {phase}", self.nonce);
        if ack != expected_ack {
            return Err(format!(
                "watchdog rejected provider phase {sequence} {phase}: expected {expected_ack:?}, got {ack:?}"
            ));
        }
        self.next_phase_index += 1;
        Ok(())
    }

    /// Emit `phase` only when it is the next declared phase in this watchdog profile.
    pub(super) fn mark_phase_if_next(&mut self, phase: &str) -> Result<(), String> {
        if self
            .provider_phases
            .get(self.next_phase_index)
            .map(String::as_str)
            == Some(phase)
        {
            self.mark_phase(phase)?;
        }
        Ok(())
    }

    /// Complete the watched execution with `DONE <nonce>` -> `BYE <nonce>`.
    ///
    /// Never replays declared `providerPhases` at completion; every required phase must already
    /// have been emitted at its real execution boundary via [`Self::mark_phase`].
    pub(super) fn complete(mut self) -> Result<(), String> {
        if self.next_phase_index != self.provider_phases.len() {
            let remaining = &self.provider_phases[self.next_phase_index..];
            return Err(format!(
                "watchdog completion refused before all declared provider phases were emitted at execution boundaries (remaining: {remaining:?})"
            ));
        }
        self.stream
            .write_all(format!("DONE {}\n", self.nonce).as_bytes())
            .and_then(|()| self.stream.flush())
            .map_err(|error| format!("write watchdog DONE: {error}"))?;
        let bye = read_watchdog_line(&mut self.stream)?;
        let expected_bye = format!("BYE {}", self.nonce);
        if bye != expected_bye {
            return Err(format!(
                "watchdog completion handshake failed: expected {expected_bye:?}, got {bye:?}"
            ));
        }
        Ok(())
    }
}

/// Generic watchdog attestation handshake for watched canary / campaign-entry actions using an
/// explicit optional socket path (keeps tests independent of process-global environment variables).
pub(super) fn acquire_watchdog_attestation_from_path(
    request: &Value,
    socket_path: Option<&str>,
) -> Result<Option<WatchdogSocketGuard>, String> {
    let required = request.pointer("/planned/_watchdog").is_some();
    let socket_path = socket_path.filter(|value| !value.trim().is_empty());
    let Some(socket_path) = socket_path else {
        if required {
            return Err(
                "watched canary/campaign action requires SCENEWORKS_MEMORY_WATCHDOG_SOCKET"
                    .to_owned(),
            );
        }
        return Ok(None);
    };
    Ok(Some(WatchdogSocketGuard::connect(socket_path)?))
}

/// Generic watchdog attestation handshake reading `SCENEWORKS_MEMORY_WATCHDOG_SOCKET`.
pub(super) fn acquire_watchdog_attestation(
    request: &Value,
) -> Result<Option<WatchdogSocketGuard>, String> {
    let socket_path = std::env::var("SCENEWORKS_MEMORY_WATCHDOG_SOCKET").ok();
    acquire_watchdog_attestation_from_path(request, socket_path.as_deref())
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WatchedCleanupTelemetry {
    pub pre_provider_active_bytes: u64,
    pub pre_provider_cache_bytes: u64,
    pub post_cleanup_active_bytes: u64,
    pub post_cleanup_cache_bytes: u64,
}

fn frame_timeline_seconds(frames: u64, fps: u64) -> Value {
    if fps == 0 || frames <= 1 {
        return json!(0);
    }
    let intervals = frames - 1;
    if intervals.is_multiple_of(fps) {
        json!(intervals / fps)
    } else {
        json!(intervals as f64 / fps as f64)
    }
}

pub(super) fn summarize_watched_video_output(
    frames: &[Image],
    fps: u32,
    audio: Option<&AudioTrack>,
) -> Value {
    let first_frame_nondegenerate = frames.first().is_some_and(|frame| {
        frame.pixels.len() >= 3
            && frame
                .pixels
                .as_chunks::<3>()
                .0
                .iter()
                .any(|pixel| pixel.as_slice() != &frame.pixels[..3])
    });
    let audio_json = match audio {
        Some(track) => json!({
            "present": true,
            "samples": track.samples.len(),
            "sampleRate": track.sample_rate,
            "channels": track.channels,
        }),
        None => json!({
            "present": false,
            "samples": 0,
            "sampleRate": 0,
            "channels": 0,
        }),
    };
    json!({
        "frames": frames.len(),
        "fps": fps,
        "audio": audio_json,
        "frameTimelineSeconds": frame_timeline_seconds(frames.len() as u64, u64::from(fps)),
        "firstFrameNondegenerate": first_frame_nondegenerate,
    })
}

fn spatial_decode_tiles(planned: &Value) -> Option<u64> {
    let width = planned
        .pointer("/target/geometry/width")
        .and_then(Value::as_u64)?;
    let height = planned
        .pointer("/target/geometry/height")
        .and_then(Value::as_u64)?;
    let tile_edge = planned
        .pointer("/strategy/parameters/decodeTileEdge")
        .and_then(Value::as_u64)?;
    let overlap = planned
        .pointer("/strategy/parameters/decodeOverlap")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if width == 0 || height == 0 || tile_edge <= overlap {
        return None;
    }
    let stride = tile_edge - overlap;
    let tiles_1d = |dim: u64| -> u64 {
        if dim <= tile_edge {
            1
        } else {
            (dim - overlap).div_ceil(stride)
        }
    };
    Some(tiles_1d(width).saturating_mul(tiles_1d(height)))
}

fn extract_story_prefix(identity: &Value) -> Option<Value> {
    let text = identity.as_str()?;
    let mut parts = text.split('-');
    let prefix = parts.next()?;
    let number = parts.next()?;
    if prefix.eq_ignore_ascii_case("sc")
        && !number.is_empty()
        && number.bytes().all(|b| b.is_ascii_digit())
    {
        Some(json!(format!("{prefix}-{number}")))
    } else {
        None
    }
}

fn watched_artifact_json(
    planned: &Value,
    fragment: &Value,
    artifact_meta: Option<&Value>,
) -> Value {
    let mut obj = fragment
        .get("artifact")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if let Some(meta) = artifact_meta.and_then(Value::as_object) {
        if let Some(repo) = meta.get("repository") {
            obj.insert("repository".to_owned(), repo.clone());
        }
        if let Some(rev) = meta
            .get("revision")
            .or_else(|| meta.get("resolvedRevision"))
        {
            obj.insert("resolvedRevision".to_owned(), rev.clone());
        }
        if let Some(num) = meta.get("numericTierInventory") {
            obj.insert("numericTierInventory".to_owned(), num.clone());
        }
        if let Some(enc) = meta.get("textEncoderInventory") {
            obj.insert("textEncoderInventory".to_owned(), enc.clone());
        }
    }
    if !obj.contains_key("variant") {
        if let Some(tier) = planned.pointer("/target/tier") {
            obj.insert("variant".to_owned(), tier.clone());
        }
    }
    Value::Object(obj)
}

fn watched_target_json(planned: &Value, meta: Option<&Value>) -> Value {
    let target = planned.get("target").unwrap_or(&Value::Null);
    let geometry = target.get("geometry").unwrap_or(&Value::Null);
    let fps = meta
        .and_then(|m| m.get("fps"))
        .or_else(|| geometry.get("fps"))
        .and_then(Value::as_u64)
        .unwrap_or(24);
    let mut geom_obj = serde_json::Map::new();
    if let Some(w) = geometry.get("width") {
        geom_obj.insert("width".to_owned(), w.clone());
    }
    if let Some(h) = geometry.get("height") {
        geom_obj.insert("height".to_owned(), h.clone());
    }
    if let Some(f) = geometry.get("frames") {
        geom_obj.insert("frames".to_owned(), f.clone());
    }
    geom_obj.insert("fps".to_owned(), json!(fps));

    let mut out = serde_json::Map::new();
    if let Some(provider) = target.get("provider") {
        out.insert("provider".to_owned(), provider.clone());
    }
    if let Some(tier) = target.get("tier") {
        out.insert("tier".to_owned(), tier.clone());
    }
    out.insert("geometry".to_owned(), Value::Object(geom_obj));
    if let Some(meta_obj) = meta.and_then(Value::as_object) {
        if let Some(seed) = meta_obj.get("seed") {
            out.insert("seed".to_owned(), seed.clone());
        }
        if let Some(video_mode) = meta_obj.get("videoMode") {
            out.insert("videoMode".to_owned(), video_mode.clone());
            let audio = video_mode.as_str() != Some("no_audio");
            out.insert("audio".to_owned(), json!(audio));
        }
    }
    Value::Object(out)
}

fn watched_strategy_json(planned: &Value, fragment: &Value) -> Value {
    let mut obj = fragment
        .get("strategy")
        .or_else(|| planned.get("strategy"))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if let Some(tiles) = spatial_decode_tiles(planned) {
        obj.insert("spatialDecodeTiles".to_owned(), json!(tiles));
    }
    Value::Object(obj)
}

fn watched_cleanup_json(cleanup: WatchedCleanupTelemetry, planned: &Value) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert(
        "preProviderActiveBytes".to_owned(),
        json!(cleanup.pre_provider_active_bytes),
    );
    obj.insert(
        "preProviderCacheBytes".to_owned(),
        json!(cleanup.pre_provider_cache_bytes),
    );
    obj.insert(
        "postCleanupActiveBytes".to_owned(),
        json!(cleanup.post_cleanup_active_bytes),
    );
    obj.insert(
        "postCleanupCacheBytes".to_owned(),
        json!(cleanup.post_cleanup_cache_bytes),
    );
    if let Some(persistent) = planned
        .pointer("/_measurementSafety/expectedPersistentActive")
        .or_else(|| planned.get("expectedPersistentActive"))
    {
        obj.insert("expectedPersistentActive".to_owned(), persistent.clone());
    }
    Value::Object(obj)
}

fn watched_observed_memory_json(
    fragment: &Value,
    cleanup: WatchedCleanupTelemetry,
    planned: &Value,
) -> Value {
    let mut obj = serde_json::Map::new();
    let mut peak_active = 0_u64;
    if let Some(observed) = fragment.get("observedMemory").and_then(Value::as_object) {
        for phase in ["conditioning", "denoise", "decode"] {
            if let Some(phase_val) = observed.get(phase) {
                if let Some(active) = phase_val.get("activeBytes").and_then(Value::as_u64) {
                    peak_active = peak_active.max(active);
                }
                obj.insert(phase.to_owned(), phase_val.clone());
            }
        }
    }
    obj.insert("peakActiveBytes".to_owned(), json!(peak_active));
    if let Some(cleanup_obj) = watched_cleanup_json(cleanup, planned).as_object() {
        for (key, value) in cleanup_obj {
            obj.insert(key.clone(), value.clone());
        }
    }
    Value::Object(obj)
}

fn watched_output_json(
    planned: &Value,
    retained_output: Option<Value>,
    meta: Option<&Value>,
    include_timeline: bool,
) -> Value {
    if let Some(mut out) = retained_output {
        if let Some(obj) = out.as_object_mut() {
            if !include_timeline {
                obj.remove("frameTimelineSeconds");
            } else if !obj.contains_key("frameTimelineSeconds") {
                let frames = obj.get("frames").and_then(Value::as_u64).unwrap_or(0);
                let fps = obj.get("fps").and_then(Value::as_u64).unwrap_or(0);
                obj.insert(
                    "frameTimelineSeconds".to_owned(),
                    frame_timeline_seconds(frames, fps),
                );
            }
        }
        return out;
    }

    let frames = planned
        .pointer("/target/geometry/frames")
        .and_then(Value::as_u64)
        .unwrap_or(1);
    let fps = meta
        .and_then(|m| m.get("fps"))
        .or_else(|| planned.pointer("/target/geometry/fps"))
        .and_then(Value::as_u64)
        .unwrap_or(24);
    let audio_present = meta
        .and_then(|m| m.get("videoMode"))
        .and_then(Value::as_str)
        .is_some_and(|mode| mode != "no_audio");
    let mut out = json!({
        "frames": frames,
        "fps": fps,
        "audio": {
            "present": audio_present,
            "samples": 0,
            "sampleRate": 0,
            "channels": 0,
        },
        "firstFrameNondegenerate": true,
    });
    if include_timeline {
        out["frameTimelineSeconds"] = frame_timeline_seconds(frames, fps);
    }
    out
}

/// Assemble the exact generic watched response envelope for all 5 watched actions
/// (`canary`, `product_envelope_canary`, `bounded_carrier_proof`, `campaign_entry`,
/// `bounded_campaign_entry`) from the generic `fragment`, watchdog attestation, MLX limits,
/// and allocator cleanup telemetry. Fails closed if `fragment["status"] != "runtime_complete"`.
pub(super) fn assemble_watched_route_envelope(
    action: &str,
    request: &Value,
    mut fragment: Value,
    watchdog: Option<Value>,
    mlx_limits: Option<Value>,
    cleanup: WatchedCleanupTelemetry,
) -> Result<Value, String> {
    if fragment.get("status").and_then(Value::as_str) != Some("runtime_complete") {
        let status = fragment
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("<missing>");
        return Err(format!(
            "watched route action {action:?} did not reach runtime_complete (status={status:?})"
        ));
    }

    let planned = protocol::planned(request)?;
    let retained_output = fragment
        .as_object_mut()
        .and_then(|obj| obj.remove("retainedOutput"));
    let watchdog_json = watchdog.unwrap_or_else(|| json!({ "required": false }));
    let cleanup_json = watched_cleanup_json(cleanup, planned);

    match action {
        "campaign_entry" | "bounded_campaign_entry" => {
            let (meta_key, sidecar_key) = if action == "bounded_campaign_entry" {
                ("_boundedCampaignEntry", "_boundedCampaignEntry")
            } else {
                ("_campaignEntry", "_campaignEntry")
            };
            let meta = planned.get(meta_key);
            fragment["artifact"] =
                watched_artifact_json(planned, &fragment, meta.and_then(|m| m.get("artifact")));
            fragment["output"] = watched_output_json(planned, retained_output, meta, false);
            fragment[sidecar_key] = json!({
                "identity": meta.and_then(|m| m.get("identity")).cloned().unwrap_or(Value::Null),
                "inferenceRevision": protocol::INFERENCE_PIN,
                "watchdog": watchdog_json,
                "mlxLimits": mlx_limits,
                "cleanup": cleanup_json,
            });
            Ok(fragment)
        }
        "bounded_carrier_proof" => {
            let meta = planned.get("_boundedCarrier");
            let identity = meta
                .and_then(|m| m.get("identity"))
                .cloned()
                .unwrap_or(Value::Null);
            let story = meta
                .and_then(|m| m.get("story"))
                .cloned()
                .or_else(|| extract_story_prefix(&identity));
            let mut envelope = json!({
                "schemaVersion": 1,
                "recordType": "sceneworks_bounded_carrier_proof_response_v1",
                "action": action,
                "status": "diagnostic_bounded_carrier_complete",
                "diagnosticOnly": true,
                "promotable": false,
                "ingestible": false,
                "inferenceRevision": protocol::INFERENCE_PIN,
                "logicalCaseId": planned.get("logicalCaseId").cloned().unwrap_or(Value::Null),
                "fixture": planned.get("fixture").cloned().unwrap_or(Value::Null),
                "identity": identity,
                "calibrationFingerprint": planned.get("calibrationFingerprint").cloned().unwrap_or(Value::Null),
                "artifact": watched_artifact_json(planned, &fragment, meta.and_then(|m| m.get("artifact"))),
                "target": watched_target_json(planned, meta),
                "strategy": watched_strategy_json(planned, &fragment),
                "watchdog": watchdog_json,
                "mlxLimits": mlx_limits,
                "output": watched_output_json(planned, retained_output, meta, true),
                "observedMemory": watched_observed_memory_json(&fragment, cleanup, planned),
                "result": fragment,
            });
            if let Some(story_val) = story {
                envelope["story"] = story_val;
            }
            Ok(envelope)
        }
        "canary" | "product_envelope_canary" => {
            let status = if action == "product_envelope_canary" {
                "diagnostic_product_envelope_canary_complete"
            } else {
                "diagnostic_canary_complete"
            };
            let meta = planned.get("_canary");
            Ok(json!({
                "schemaVersion": 1,
                "action": action,
                "status": status,
                "diagnosticOnly": true,
                "promotable": false,
                "ingestible": false,
                "inferenceRevision": protocol::INFERENCE_PIN,
                "canaryIdentity": meta.and_then(|m| m.get("identity")).cloned().unwrap_or(Value::Null),
                "calibrationFingerprint": planned.get("calibrationFingerprint").cloned().unwrap_or(Value::Null),
                "fixture": planned.get("fixture").cloned().unwrap_or(Value::Null),
                "artifact": watched_artifact_json(planned, &fragment, planned.get("_artifact")),
                "target": watched_target_json(planned, meta),
                "strategy": watched_strategy_json(planned, &fragment),
                "watchdog": watchdog_json,
                "mlxLimits": mlx_limits,
                "output": watched_output_json(planned, retained_output, meta, true),
                "observedMemory": watched_observed_memory_json(&fragment, cleanup, planned),
                "result": fragment,
            }))
        }
        other => Err(format!("unsupported watched route action {other:?}")),
    }
}

/// Generic watched route execution: runs any registered route through `generic_runner` while
/// holding the live watchdog socket lease, emitting provider phase markers at each real execution
/// boundary, and enforcing MLX footprint caps when requested.
pub(super) fn run_watched_registered_route(action: &str, request: &Value) -> Result<Value, String> {
    let watchdog_guard = acquire_watchdog_attestation(request)?;
    let watchdog_attestation = watchdog_guard
        .as_ref()
        .map(|guard| guard.attestation().clone());
    let shared_watchdog: SharedWatchdog = Rc::new(RefCell::new(watchdog_guard));
    if let Some(guard) = shared_watchdog.borrow_mut().as_mut() {
        guard.mark_phase("common_load")?;
    }
    let mlx_limits = apply_watchdog_mlx_limits(request)?;
    clear_cache();
    let pre_provider_active_bytes = get_active_memory() as u64;
    let pre_provider_cache_bytes = get_cache_memory() as u64;

    let mut run_request = request.clone();
    run_request["action"] = json!("run");
    let closures = packaged_anchor_loader_closures()?;
    let fragment = run_with_watchdog(
        sceneworks_core::memory_anchor::packaged_memory_anchors(),
        &closures,
        &run_request,
        Some(Rc::clone(&shared_watchdog)),
    )?;

    if let Some(guard) = shared_watchdog.borrow_mut().as_mut() {
        guard.mark_phase("cleanup")?;
    }
    clear_cache();
    let post_cleanup_active_bytes = get_active_memory() as u64;
    let post_cleanup_cache_bytes = get_cache_memory() as u64;
    let cleanup = WatchedCleanupTelemetry {
        pre_provider_active_bytes,
        pre_provider_cache_bytes,
        post_cleanup_active_bytes,
        post_cleanup_cache_bytes,
    };

    let response = assemble_watched_route_envelope(
        action,
        request,
        fragment,
        watchdog_attestation,
        mlx_limits,
        cleanup,
    )?;

    let guard = shared_watchdog.borrow_mut().take();
    if let Some(guard) = guard {
        guard.complete()?;
    }
    Ok(response)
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
    let query = sceneworks_core::memory_anchor::ExceededBoundQuery {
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
        reference_count: u32::try_from(
            target
                .get("referenceCount")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        )
        .map_err(|_| "planned referenceCount overflows".to_owned())?,
        width: u32::try_from(width).map_err(|_| "planned geometry width overflows".to_owned())?,
        height: u32::try_from(height)
            .map_err(|_| "planned geometry height overflows".to_owned())?,
        frames: u32::try_from(frames)
            .map_err(|_| "planned geometry frames overflows".to_owned())?,
    };
    let regime = text("anchorRegime");
    let load_shape = protocol::plan_optional_str(planned, "/loadShape");
    let fingerprint = protocol::plan_optional_str(planned, "/calibrationFingerprint");
    let logical_case_id = protocol::plan_optional_str(planned, "/logicalCaseId");
    let Some(bound) = store
        .exceeded_bounds
        .iter()
        .filter(|bound| {
            let measured_load_shape = match bound.load_shape {
                sceneworks_core::memory_anchor::AnchorLoadShape::EagerMaterialization => {
                    "eager_materialization"
                }
                sceneworks_core::memory_anchor::AnchorLoadShape::DeferredMaterialization => {
                    "deferred_materialization"
                }
            };
            exceeded_bound_is_current(bound, closures)
                && bound.matches_request(query)
                && bound.regime.map(|regime| regime.as_key()) == regime
                && load_shape.is_none_or(|shape| shape == measured_load_shape)
                && fingerprint
                    .is_none_or(|fingerprint| fingerprint == bound.source.calibration_fingerprint)
                && logical_case_id.is_none_or(|id| {
                    sceneworks_core::memory_anchor::packaged_exceeded_bound_matches_case(bound, id)
                })
        })
        .max_by_key(|bound| bound.observed_footprint_bytes)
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
         bound. Production's bound policy is independent of calibration currency \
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
