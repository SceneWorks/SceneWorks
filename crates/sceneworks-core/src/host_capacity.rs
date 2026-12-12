//! Backend-neutral host memory capacity helpers shared by the API submit-time gate and the
//! worker admission budget (`SW-7065` / `LANE-6`, `SW-7417` / `E4`, `SW-7423` / `D9 a`).
//!
//! Lives outside `sceneworks_core::admission` so `admission/` stays free of OS-conditional code
//! (`ADM-2`) while keeping `sceneworks-rust-api` free of `sceneworks-worker` edges (`SW-7065`).

use crate::admission::{BudgetDomain, BudgetUnavailable, HostCapacity};
use crate::memory_anchor::{DEDICATED_VRAM_ALLOCATOR_SLACK_GB, LEGACY_UNIFIED_FALLBACK_RESERVE_GB};

/// Exact bytes per binary gigabyte (GiB = 2^30) as `f64`.
pub const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Emulate a smaller Mac: force the total unified-memory budget (GiB).
pub const MLX_MEMORY_CAP_ENV: &str = "SCENEWORKS_MLX_MEMORY_CAP_GB";

/// Emulate a smaller NVIDIA card: cap usable VRAM (GiB).
pub const CUDA_VRAM_CAP_ENV: &str = "SCENEWORKS_CUDA_VRAM_CAP_GB";

/// Convert GiB to exact bytes with nearest-byte rounding (non-finite / non-positive => `0`).
pub fn gib_to_bytes_rounded(gib: f64) -> u64 {
    if !gib.is_finite() || gib <= 0.0 {
        return 0;
    }
    (gib * BYTES_PER_GIB).round().clamp(0.0, u64::MAX as f64) as u64
}

/// Convert GiB to exact bytes with floor rounding (non-finite / non-positive => `0`).
pub fn gib_to_bytes_floor(gib: f64) -> u64 {
    if !gib.is_finite() || gib <= 0.0 {
        return 0;
    }
    (gib * BYTES_PER_GIB).floor().clamp(0.0, u64::MAX as f64) as u64
}

/// Convert GiB to exact bytes with ceiling rounding (non-finite / non-positive => `0`).
pub fn gib_to_bytes_ceil(gib: f64) -> u64 {
    if !gib.is_finite() || gib <= 0.0 {
        return 0;
    }
    (gib * BYTES_PER_GIB).ceil().clamp(0.0, u64::MAX as f64) as u64
}

/// Convert bytes to GiB.
pub fn bytes_to_gib(bytes: u64) -> f64 {
    bytes as f64 / BYTES_PER_GIB
}

/// Parse a positive finite GiB emulation cap from an environment string.
pub fn parse_memory_cap(raw: Option<&str>) -> Option<f64> {
    let value = raw?.trim().parse::<f64>().ok()?;
    (value.is_finite() && value > 0.0).then_some(value)
}

/// Read the active MLX small-Mac emulation cap (`SCENEWORKS_MLX_MEMORY_CAP_GB`).
pub fn mlx_memory_cap_gb() -> Option<f64> {
    parse_memory_cap(std::env::var(MLX_MEMORY_CAP_ENV).ok().as_deref())
}

/// Read the active Candle small-card emulation cap (`SCENEWORKS_CUDA_VRAM_CAP_GB`).
pub fn cuda_vram_cap_gb() -> Option<f64> {
    parse_memory_cap(std::env::var(CUDA_VRAM_CAP_ENV).ok().as_deref())
}

/// Resolve the emulated unified-memory total (GiB) or return typed [`BudgetUnavailable`] (`ADM-8`).
pub fn resolve_emulated_unified_total_gib(
    probed_gib: Option<f64>,
    cap_gb: Option<f64>,
) -> Result<f64, BudgetUnavailable> {
    cap_gb.or(probed_gib).ok_or_else(|| {
        BudgetUnavailable::new(
            BudgetDomain::UnifiedMemory,
            "unified_memory_probe_unavailable",
            "unified memory total could not be read from sysctl hw.memsize and no emulation cap is set",
        )
        .with_source("sysctl:hw.memsize")
    })
}

/// Unified-memory operational reserve in bytes for a host with `total_gib` GiB (`SW-7417`, `E4`).
pub fn mlx_unified_reserve_bytes(_total_gib: f64) -> u64 {
    gib_to_bytes_rounded(LEGACY_UNIFIED_FALLBACK_RESERVE_GB)
}

/// Dedicated-VRAM allocator slack in bytes for Candle capacity/budget checks (`SW-7417`, `E3`,
/// `E4`, `E10`). Matches SW-F352's [`DEDICATED_VRAM_ALLOCATOR_SLACK_GB`].
pub fn candle_vram_reserve_bytes() -> u64 {
    gib_to_bytes_rounded(DEDICATED_VRAM_ALLOCATOR_SLACK_GB)
}

/// Raw physical unified memory in bytes (`sysctl hw.memsize` on macOS, `None` elsewhere).
pub fn raw_unified_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        static PHYSICAL_MEMORY_BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        if let Some(bytes) = PHYSICAL_MEMORY_BYTES.get() {
            return Some(*bytes);
        }
        static PROBE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _probe = PROBE.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(bytes) = PHYSICAL_MEMORY_BYTES.get() {
            return Some(*bytes);
        }
        let output = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let bytes = String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse::<u64>()
            .ok()?;
        let _ = PHYSICAL_MEMORY_BYTES.set(bytes);
        Some(bytes)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Raw physical unified memory in GiB (`None` off macOS or on probe error).
pub fn raw_unified_memory_gib() -> Option<f64> {
    raw_unified_memory_bytes().map(bytes_to_gib)
}

/// Emulation-capped MLX unified-memory total in GiB, returning typed [`BudgetUnavailable`].
pub fn probe_mlx_total_unified_gib() -> Result<f64, BudgetUnavailable> {
    resolve_emulated_unified_total_gib(raw_unified_memory_gib(), mlx_memory_cap_gb())
}

/// Emulation-capped MLX unified-memory total in exact bytes, returning typed [`BudgetUnavailable`].
pub fn probe_mlx_total_unified_bytes() -> Result<u64, BudgetUnavailable> {
    let cap_gb = mlx_memory_cap_gb();
    let total_gib = resolve_emulated_unified_total_gib(raw_unified_memory_gib(), cap_gb)?;
    if cap_gb.is_some() {
        Ok(gib_to_bytes_rounded(total_gib))
    } else {
        Ok(raw_unified_memory_bytes().unwrap_or_else(|| gib_to_bytes_rounded(total_gib)))
    }
}

/// Probe the co-located macOS MLX host's total unified capacity less the SW-F352 reserve
/// (`SW-7417`, `E4`). Honours `SCENEWORKS_MLX_MEMORY_CAP_GB`.
pub fn probe_mlx_total_unified_capacity() -> Result<HostCapacity, BudgetUnavailable> {
    let total_gib = probe_mlx_total_unified_gib()?;
    let total_bytes = probe_mlx_total_unified_bytes()?;
    let reserve_bytes = mlx_unified_reserve_bytes(total_gib);
    Ok(HostCapacity::new(
        BudgetDomain::UnifiedMemory,
        total_bytes,
        reserve_bytes,
    ))
}

/// Parse a Windows KiB integer output (`FreePhysicalMemory` / `TotalVisibleMemorySize`) into bytes.
pub fn parse_windows_kib_output(text: &str) -> Option<u64> {
    text.trim()
        .parse::<u64>()
        .ok()
        .filter(|&kib| kib > 0)
        .and_then(|kib| kib.checked_mul(1024))
}

/// Probe the co-located host's total physical host-RAM capacity for API submit-time checks on
/// [`BudgetDomain::HostRam`] jobs (`SW-7423`, `D9 a`, `E4`).
pub fn probe_local_host_ram_total_capacity() -> Result<HostCapacity, BudgetUnavailable> {
    #[cfg(target_os = "macos")]
    {
        let total_bytes = probe_mlx_total_unified_bytes()?;
        Ok(HostCapacity::new(BudgetDomain::HostRam, total_bytes, 0))
    }
    #[cfg(target_os = "linux")]
    {
        let meminfo = std::fs::read_to_string("/proc/meminfo").map_err(|error| {
            BudgetUnavailable::new(
                BudgetDomain::HostRam,
                "proc_meminfo_unreadable",
                format!("failed to read /proc/meminfo: {error}"),
            )
            .with_source("linux:/proc/meminfo")
        })?;
        let total_bytes = meminfo
            .lines()
            .find_map(|line| {
                let rest = line.strip_prefix("MemTotal:")?;
                let kib: u64 = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
                kib.checked_mul(1024)
            })
            .ok_or_else(|| {
                BudgetUnavailable::new(
                    BudgetDomain::HostRam,
                    "proc_meminfo_missing_total",
                    "/proc/meminfo did not contain a parseable MemTotal entry",
                )
                .with_source("linux:/proc/meminfo")
            })?;
        Ok(HostCapacity::new(BudgetDomain::HostRam, total_bytes, 0))
    }
    #[cfg(target_os = "windows")]
    {
        let output = std::process::Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "(Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize",
            ])
            .output()
            .map_err(|error| {
                BudgetUnavailable::new(
                    BudgetDomain::HostRam,
                    "windows_host_total_probe_failed",
                    format!("TotalVisibleMemorySize probe failed: {error}"),
                )
                .with_source("windows:Win32_OperatingSystem")
            })?;
        if !output.status.success() {
            return Err(BudgetUnavailable::new(
                BudgetDomain::HostRam,
                "windows_host_total_probe_nonzero",
                "TotalVisibleMemorySize PowerShell probe exited non-zero",
            )
            .with_source("windows:Win32_OperatingSystem"));
        }
        let total_bytes = parse_windows_kib_output(&String::from_utf8_lossy(&output.stdout))
            .ok_or_else(|| {
                BudgetUnavailable::new(
                    BudgetDomain::HostRam,
                    "windows_host_total_probe_parse_failed",
                    "TotalVisibleMemorySize output could not be parsed as KiB",
                )
                .with_source("windows:Win32_OperatingSystem")
            })?;
        Ok(HostCapacity::new(BudgetDomain::HostRam, total_bytes, 0))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        Err(BudgetUnavailable::new(
            BudgetDomain::HostRam,
            "host_ram_total_capacity_unavailable",
            "synchronous total host RAM probe is not available on this OS",
        )
        .with_source("host:total"))
    }
}
