//! Shared MLX runtime out-of-memory guard primitives (SW-7426 / E12 / D13).
//!
//! Shared between `sceneworks-worker` (in-process cooperative guard), `apps/desktop` (last-resort
//! supervisor watchdog on the `mlx_worker` child process only), and `sceneworks-core` / `rust-api`
//! (typed job failure persistence on both cooperative stop and last-resort worker termination).

use std::fmt;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Stable machine-readable error code for runtime out-of-memory job failures (E12).
pub const OUT_OF_MEMORY_ERROR_CODE: &str = "out_of_memory";

/// Job result key carrying the serialized [`OutOfMemoryFailure`] payload.
pub const OUT_OF_MEMORY_RESULT_KEY: &str = "outOfMemory";

/// Cadence at which the worker's in-process memory guard and desktop last-resort watchdog sample
/// system memory pressure and `ri_phys_footprint` (~4x/sec per E12).
pub const MLX_MEMORY_GUARD_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Grace period after cooperative cancel before the desktop app terminates and restarts ONLY the
/// MLX worker process when pressure remains critical (D13 / E12).
pub const MLX_OOM_LAST_RESORT_GRACE: Duration = Duration::from_secs(10);

const BYTES_PER_GIB: f64 = (1_u64 << 30) as f64;

/// System memory pressure level (macOS `kern.memorystatus_vm_pressure_level` /
/// `DISPATCH_MEMORYPRESSURE_*`).
///
/// Only [`Self::Critical`] stops a running job (E12). [`Self::Warning`] (elevated pressure /
/// recoverable swap) never stops a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPressureLevel {
    Normal,
    Warning,
    Critical,
}

impl MemoryPressureLevel {
    /// Decode macOS `kern.memorystatus_vm_pressure_level` / `DISPATCH_MEMORYPRESSURE_*` values:
    /// `0x01` = normal, `0x02` = warn (elevated), `0x04` = critical.
    #[must_use]
    pub const fn from_macos_vm_pressure_level(raw: i32) -> Self {
        if (raw & 0x04) != 0 {
            Self::Critical
        } else if (raw & 0x02) != 0 {
            Self::Warning
        } else {
            Self::Normal
        }
    }

    #[must_use]
    pub const fn is_critical(self) -> bool {
        matches!(self, Self::Critical)
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Warning => "warning",
            Self::Critical => "critical",
        }
    }
}

/// One point-in-time reading of system memory pressure and process physical footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySample {
    pub pressure: MemoryPressureLevel,
    /// Process physical footprint in bytes (`proc_pid_rusage` `ri_phys_footprint` on macOS).
    pub footprint_bytes: u64,
}

/// Injectable source of system memory pressure and process physical footprint.
///
/// Production uses [`SystemMemoryProbe`]; tests inject deterministic stubs.
pub trait MemoryProbe: Send + Sync {
    fn sample(&self) -> MemorySample;
}

/// Typed runtime out-of-memory failure (E12 / SW-7426).
///
/// Shared verbatim between the cooperative in-process stop (worker) and the last-resort MLX worker
/// termination (desktop supervisor -> API `/terminated`), so both paths produce the exact same
/// typed error naming peak footprint, minimum, and budget.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OutOfMemoryFailure {
    /// Machine-readable code (`"out_of_memory"`).
    pub code: String,
    /// Execution backend (e.g. `"mlx"`).
    pub backend: String,
    /// Peak process physical footprint observed during the job, in bytes.
    pub peak_footprint_bytes: u64,
    /// Job's minimum memory requirement in bytes, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum_bytes: Option<u64>,
    /// Memory budget in bytes available for the job, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_bytes: Option<u64>,
    /// True when the desktop supervisor terminated and restarted the MLX worker process past the
    /// critical-pressure grace period (D13); false when the cooperative stop succeeded in-process.
    #[serde(default)]
    pub worker_restarted: bool,
}

impl OutOfMemoryFailure {
    #[must_use]
    pub fn new(
        backend: impl Into<String>,
        peak_footprint_bytes: u64,
        minimum_bytes: Option<u64>,
        budget_bytes: Option<u64>,
    ) -> Self {
        Self {
            code: OUT_OF_MEMORY_ERROR_CODE.to_owned(),
            backend: backend.into(),
            peak_footprint_bytes,
            minimum_bytes,
            budget_bytes,
            worker_restarted: false,
        }
    }

    #[must_use]
    pub const fn with_worker_restarted(mut self, restarted: bool) -> Self {
        self.worker_restarted = restarted;
        self
    }

    #[must_use]
    pub const fn summary_message(&self) -> &'static str {
        "Job ran out of memory."
    }

    #[must_use]
    pub fn format_error(&self) -> String {
        let peak = format_gib(self.peak_footprint_bytes);
        let minimum = self
            .minimum_bytes
            .map(format_gib)
            .unwrap_or_else(|| "unknown".to_owned());
        let budget = self
            .budget_bytes
            .map(format_gib)
            .unwrap_or_else(|| "unknown".to_owned());
        format!(
            "[{}] Job ran out of memory on {}: peak footprint {} (minimum {}, budget {}).",
            self.code, self.backend, peak, minimum, budget
        )
    }
}

impl fmt::Display for OutOfMemoryFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.format_error())
    }
}

impl std::error::Error for OutOfMemoryFailure {}

fn format_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / BYTES_PER_GIB)
}

/// Worker-to-desktop handoff written to [`crate::app_paths::mlx_oom_guard_file`] when the MLX
/// worker's in-process memory guard trips cooperative cancel on critical memory pressure.
///
/// The desktop supervisor's last-resort watchdog reads this file so it knows (1) an MLX job on
/// `worker_pid` has already been asked to cancel cooperatively, and (2) the exact peak footprint,
/// minimum, and budget to attribute if pressure remains critical past [`MLX_OOM_LAST_RESORT_GRACE`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MlxOomGuardState {
    pub worker_pid: u32,
    pub worker_id: String,
    pub job_id: String,
    pub triggered_at_unix_ms: u64,
    pub failure: OutOfMemoryFailure,
}

impl MlxOomGuardState {
    #[must_use]
    pub fn now_unix_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or(0)
    }
}

/// Atomically persist `state` to `path` (write temp sibling + rename) so the desktop watchdog
/// never observes a truncated JSON file.
pub fn write_mlx_oom_guard_state(path: &Path, state: &MlxOomGuardState) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = serde_json::to_vec(state)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Read the active MLX OOM guard handoff file if present and valid JSON.
#[must_use]
pub fn read_mlx_oom_guard_state(path: &Path) -> Option<MlxOomGuardState> {
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Remove the MLX OOM guard handoff file (best-effort; missing file is ignored).
pub fn clear_mlx_oom_guard_state(path: &Path) {
    let _ = std::fs::remove_file(path);
}

/// Read macOS system memory pressure (`kern.memorystatus_vm_pressure_level`) via `sysctlbyname`
/// without forking a subprocess (safe under critical memory pressure).
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
#[must_use]
pub fn read_system_memory_pressure() -> MemoryPressureLevel {
    const KEY: &[u8] = b"kern.memorystatus_vm_pressure_level\0";
    let mut level: libc::c_int = 1;
    let mut size = std::mem::size_of::<libc::c_int>();
    // SAFETY: `KEY` is a NUL-terminated static byte slice; `level` and `size` are valid stack
    // pointers matching `sizeof(c_int)`; `newp` is null (read-only query).
    let rc = unsafe {
        libc::sysctlbyname(
            KEY.as_ptr().cast::<libc::c_char>(),
            (&mut level as *mut libc::c_int).cast::<libc::c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && size == std::mem::size_of::<libc::c_int>() {
        MemoryPressureLevel::from_macos_vm_pressure_level(level)
    } else {
        MemoryPressureLevel::Normal
    }
}

/// Off macOS there is no Darwin memory-pressure level; report [`MemoryPressureLevel::Normal`].
#[cfg(not(target_os = "macos"))]
#[must_use]
pub const fn read_system_memory_pressure() -> MemoryPressureLevel {
    MemoryPressureLevel::Normal
}

/// Read the kernel-accounted physical footprint (`proc_pid_rusage` `RUSAGE_INFO_V4`
/// `ri_phys_footprint`, including Metal / unified-memory buffers) of `pid` in bytes.
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
#[must_use]
pub fn read_process_phys_footprint_bytes(pid: u32) -> Option<u64> {
    let pid = libc::c_int::try_from(pid).ok()?;
    // SAFETY: `rusage_info_v4` is a plain C POD struct of integer fields; zero-initialization is
    // valid, and `proc_pid_rusage` populates it when returning 0.
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::proc_pid_rusage(
            pid,
            libc::RUSAGE_INFO_V4,
            (&mut info as *mut libc::rusage_info_v4).cast::<libc::rusage_info_t>(),
        )
    };
    (rc == 0).then_some(info.ri_phys_footprint)
}

/// Off macOS `proc_pid_rusage` is unavailable.
#[cfg(not(target_os = "macos"))]
#[must_use]
pub const fn read_process_phys_footprint_bytes(_pid: u32) -> Option<u64> {
    None
}

/// Live OS [`MemoryProbe`] reading macOS system memory pressure and a target process's physical
/// footprint (`ri_phys_footprint`).
#[derive(Debug, Clone, Copy)]
pub struct SystemMemoryProbe {
    pid: u32,
}

impl SystemMemoryProbe {
    #[must_use]
    pub fn current_process() -> Self {
        Self {
            pid: std::process::id(),
        }
    }

    #[must_use]
    pub const fn for_pid(pid: u32) -> Self {
        Self { pid }
    }
}

impl MemoryProbe for SystemMemoryProbe {
    fn sample(&self) -> MemorySample {
        MemorySample {
            pressure: read_system_memory_pressure(),
            footprint_bytes: read_process_phys_footprint_bytes(self.pid).unwrap_or(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_macos_vm_pressure_levels_and_treats_only_critical_as_critical() {
        assert_eq!(
            MemoryPressureLevel::from_macos_vm_pressure_level(1),
            MemoryPressureLevel::Normal
        );
        assert!(!MemoryPressureLevel::Normal.is_critical());

        assert_eq!(
            MemoryPressureLevel::from_macos_vm_pressure_level(2),
            MemoryPressureLevel::Warning
        );
        assert!(!MemoryPressureLevel::Warning.is_critical());

        assert_eq!(
            MemoryPressureLevel::from_macos_vm_pressure_level(4),
            MemoryPressureLevel::Critical
        );
        assert!(MemoryPressureLevel::Critical.is_critical());

        // Bitmask combinations prioritize critical over warn/normal.
        assert_eq!(
            MemoryPressureLevel::from_macos_vm_pressure_level(0x06),
            MemoryPressureLevel::Critical
        );
        assert_eq!(
            MemoryPressureLevel::from_macos_vm_pressure_level(0),
            MemoryPressureLevel::Normal
        );
    }

    #[test]
    fn out_of_memory_failure_formats_peak_minimum_and_budget_identically_across_recovery_paths() {
        let gib = 1_u64 << 30;
        let cooperative = OutOfMemoryFailure::new("mlx", 90 * gib, Some(72 * gib), Some(64 * gib));
        let restarted = cooperative.clone().with_worker_restarted(true);

        let text = cooperative.to_string();
        assert!(text.contains("[out_of_memory]"), "got: {text}");
        assert!(text.contains("peak footprint 90.00 GiB"), "got: {text}");
        assert!(text.contains("minimum 72.00 GiB"), "got: {text}");
        assert!(text.contains("budget 64.00 GiB"), "got: {text}");
        assert_eq!(
            text,
            restarted.to_string(),
            "AC3: last-resort restart must report the exact same error text as cooperative stop"
        );

        let unknown = OutOfMemoryFailure::new("mlx", 12 * gib, None, None);
        assert!(unknown.to_string().contains("minimum unknown"));
        assert!(unknown.to_string().contains("budget unknown"));

        let json = serde_json::to_string(&restarted).expect("serialize");
        let parsed: OutOfMemoryFailure = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed, restarted);
    }

    #[test]
    fn mlx_oom_guard_state_round_trips_atomically_and_clears() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("mlx_oom_guard.json");
        let state = MlxOomGuardState {
            worker_pid: 4242,
            worker_id: "mlx-worker-local-1-2".to_owned(),
            job_id: "job-oom-1".to_owned(),
            triggered_at_unix_ms: 1_700_000_000_000,
            failure: OutOfMemoryFailure::new("mlx", 10 << 30, Some(8 << 30), Some(6 << 30)),
        };
        write_mlx_oom_guard_state(&path, &state).expect("write");
        assert_eq!(read_mlx_oom_guard_state(&path), Some(state));
        clear_mlx_oom_guard_state(&path);
        assert_eq!(read_mlx_oom_guard_state(&path), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_native_probe_reads_current_process_footprint_and_pressure() {
        let probe = SystemMemoryProbe::current_process();
        let sample = probe.sample();
        assert!(
            sample.footprint_bytes > 0,
            "current process ri_phys_footprint must be positive on macOS"
        );
        // Pressure level can be Normal/Warning/Critical depending on host state, just ensure the
        // sysctl call succeeds cleanly and maps to a valid enum variant.
        let _ = sample.pressure.as_str();
    }
}
