//! Unified backend budget probes, byte-denominated accounting, typed `BudgetUnavailable`, and
//! shared eviction-credit helpers (`SW-7053` / `APP-4`).
//!
//! Covers `ADM-1`, `ADM-2`, `ADM-7`, `ADM-8`, and `E2`:
//! - All backend-specific memory probes live here behind [`BackendBudget`] implementations
//!   ([`MlxBackendBudget`], [`CandleBackendBudget`], [`HostRamBudget`]).
//! - Every probe returns typed [`BudgetUnavailable`] on failure rather than coercing to zero or
//!   silently synthesizing a memory refusal (`ADM-8`).
//! - Emulation caps (`SCENEWORKS_MLX_MEMORY_CAP_GB`, `SCENEWORKS_CUDA_VRAM_CAP_GB`) are applied
//!   in one canonical place across every admission route.
//! - Discrete `DeviceVram`, `HostRam`, and `UnifiedMemory` domains stay strictly distinct (`E2`).
//! - [`probe_with_evict_reclaim`] shares one bounded, non-double-counting eviction-credit driver
//!   across Candle bespoke lanes, refiner caches, audio, DLSS 5, RefMod, and video.

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use gen_core::MemoryCacheState;
use sceneworks_core::admission::{
    AdmissionPhase, BackendBudget, BudgetDomain, BudgetUnavailable, DomainBudget, EvictionCredit,
    MarginPolicy, MemoryBudgetSnapshot,
};

use crate::fit_gate::{VramBudget, BYTES_PER_GIB};
use crate::WorkerResult;

/// Emulate a smaller Mac: force the total unified-memory budget (GiB).
pub(crate) const MLX_MEMORY_CAP_ENV: &str = "SCENEWORKS_MLX_MEMORY_CAP_GB";

/// Emulate a smaller NVIDIA card: cap usable VRAM (GiB).
pub(crate) const CUDA_VRAM_CAP_ENV: &str = "SCENEWORKS_CUDA_VRAM_CAP_GB";

/// Exact bytes per binary gigabyte (GiB = 2^30).
pub const BYTES_PER_GIB_U64: u64 = 1u64 << 30;

/// Callback invoked by [`BackendBudget::evict_to_reclaim`] to release cached state.
pub type EvictReclaimHook = Arc<dyn Fn(u64) -> Result<u64, BudgetUnavailable> + Send + Sync>;

/// Selects how MLX unified-memory capacity is probed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MlxProbeMode {
    /// Physical unified RAM (`sysctl hw.memsize`) under `SCENEWORKS_MLX_MEMORY_CAP_GB`, with zero
    /// committed/reclaimable bytes (pre-load tier checks, residency floors, total-capacity gates).
    TotalUnifiedCapacity,
    /// Cold tier-probe budget: clears MLX allocator cache on the serialized cache thread, resolves
    /// capped unified capacity + legacy reserve, and zeroes committed/reclaimable bytes so the
    /// candidate grades a cold complete pipeline.
    ColdTierProbe,
    /// Live request snapshot: clears MLX allocator cache, reads live active and cache bytes, and
    /// applies `SCENEWORKS_MLX_MEMORY_CAP_GB` + legacy unified reserve.
    LiveAllocatorRequest,
    /// Metal recommended working-set ceiling (`recommendedMaxWorkingSetSize`, falling back to
    /// reserve-adjusted unified RAM, capped by `SCENEWORKS_MLX_MEMORY_CAP_GB`) with live MLX
    /// active/cache/cached-generator accounting (YuE / YuE2 / SCAIL-2).
    MetalWorkingSet,
}

/// Selects how Candle/CUDA device VRAM is probed (`ADM-8`).
///
/// # `cudarc` `cuInit` context-creation cost vs `nvidia-smi` / NVML preflight (`ADM-8`)
///
/// - [`Self::CachedNvidiaSmiPreflight`]: Reads the worker's 1-second bounded `nvidia-smi`
///   heartbeat snapshot (`crate::gpu::nvidia_vram_budget_gb`). It never invokes `cuInit` or
///   creates a CUDA primary context, so it incurs **0 MiB** of sticky driver residency and is
///   safe on async preflight paths, multi-GPU inventory checks, and pre-download admission.
/// - [`Self::FreshBlockingNvidiaSmi`]: Runs a fresh bounded `nvidia-smi` query on a private
///   current-thread runtime (`crate::gpu::nvidia_vram_budget_gb_fresh_blocking`), deliberately
///   bypassing the 1-second heartbeat cache so post-eviction checks on the dedicated cache OS
///   thread observe newly reclaimed VRAM without blocking the request Tokio runtime or paying
///   `cuInit` context-creation cost.
/// - [`Self::LiveCudaDriverMemGetInfo`]: Calls `cudarc::driver::result::mem_get_info`
///   (`cuMemGetInfo_v2`) directly on the dedicated cache OS thread **only when a CUDA primary
///   context is already bound** (inside a load/reconfiguration transaction). Calling `cuInit` and
///   retaining a primary context during cold preflight would pin ~200–400 MiB of sticky CUDA
///   driver residency per card and fails with `CUDA_ERROR_INVALID_CONTEXT` on threads without a
///   bound context; therefore preflight callers MUST select an `nvidia-smi` mode and reserve this
///   mode strictly for in-context cache-thread snapshots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CandleProbeMode {
    CachedNvidiaSmiPreflight,
    FreshBlockingNvidiaSmi,
    LiveCudaDriverMemGetInfo,
}

/// Selects how host system RAM is probed (`E2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HostRamProbeMode {
    /// General available host RAM: Linux `/proc/meminfo` `MemAvailable`, Windows
    /// `Win32_OperatingSystem.FreePhysicalMemory`, or macOS `vm_stat` available unified bytes.
    AvailablePhysical,
    /// Windows commit-bounded host RAM (`min(AvailableBytes, CommitLimit - CommittedBytes)` from
    /// `Win32_PerfRawData_PerfOS_Memory`), used where WDDM private commit and resident RAM both
    /// constrain large host buffers (e.g. SCAIL-2 plural).
    WindowsCommitBounded,
}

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

/// Apply the small-card emulation cap to a real VRAM reading.
///
/// The cap emulates a card whose total VRAM is `cap` GiB (`total := cap`, `free := min(real_free,
/// cap)`). With no real reading a cap still yields a full emulated budget (`free = total = cap`)
/// so unit tests and no-GPU harnesses can exercise admission deterministically.
pub(crate) fn apply_vram_cap(real: Option<VramBudget>, cap: Option<f64>) -> Option<VramBudget> {
    match cap {
        Some(cap) => {
            let free_gb = real.map_or(cap, |budget| budget.free_gb.min(cap));
            Some(VramBudget {
                free_gb,
                total_gb: cap,
            })
        }
        None => real,
    }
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

/// Resolve the emulated Candle VRAM budget or return typed [`BudgetUnavailable`] (`ADM-8`).
pub(crate) fn resolve_emulated_vram_budget(
    probed: Option<VramBudget>,
    cap_gb: Option<f64>,
    mode: CandleProbeMode,
    gpu_id: &str,
) -> Result<VramBudget, BudgetUnavailable> {
    apply_vram_cap(probed, cap_gb).ok_or_else(|| {
        let source = match mode {
            CandleProbeMode::CachedNvidiaSmiPreflight => "nvidia_smi:cached_preflight",
            CandleProbeMode::FreshBlockingNvidiaSmi => "nvidia_smi:fresh_blocking",
            CandleProbeMode::LiveCudaDriverMemGetInfo => "cudarc:cuMemGetInfo_v2",
        };
        BudgetUnavailable::new(
            BudgetDomain::DeviceVram,
            "vram_probe_unavailable",
            format!("CUDA VRAM budget unavailable for GPU {gpu_id:?}"),
        )
        .with_source(source)
    })
}

/// Parse `/proc/meminfo` `MemAvailable` (kB) into exact bytes.
pub fn parse_meminfo_available_bytes(meminfo: &str) -> Option<u64> {
    meminfo.lines().find_map(|line| {
        let rest = line.strip_prefix("MemAvailable:")?;
        let kib: u64 = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
        kib.checked_mul(1024)
    })
}

/// Parse Windows `Win32_PerfRawData_PerfOS_Memory` (`AvailableBytes`, `CommitLimit`,
/// `CommittedBytes`) into `min(AvailableBytes, CommitLimit - CommittedBytes)`.
pub fn parse_windows_commit_bounded_host_bytes(text: &str) -> Option<u64> {
    let mut counters = text.lines().map(|s| s.trim().parse::<u64>().ok());
    let physical = counters.next()??;
    let commit_limit = counters.next()??;
    let committed = counters.next()??;
    if counters.next().is_some() || commit_limit == 0 {
        return None;
    }
    Some(physical.min(commit_limit.checked_sub(committed)?))
}

/// Build a unified-memory [`MemoryBudgetSnapshot`] from byte-denominated inputs.
pub fn mlx_unified_snapshot_from_bytes(
    total_bytes: u64,
    committed_bytes: u64,
    reclaimable_bytes: u64,
    reserve_bytes: u64,
    cache_state: MemoryCacheState,
) -> MemoryBudgetSnapshot {
    let domain = DomainBudget::new(
        BudgetDomain::UnifiedMemory,
        total_bytes,
        committed_bytes,
        reclaimable_bytes.min(committed_bytes),
        reserve_bytes,
    );
    MemoryBudgetSnapshot::single_domain(domain, cache_state)
}

/// Build a Candle [`MemoryBudgetSnapshot`] from a [`VramBudget`] and optional discrete `HostRam`
/// reading (`E2`: host and device domains stay strictly separate and are never summed).
pub(crate) fn candle_vram_snapshot_from_budget(
    budget: VramBudget,
    reclaimable_gb: f64,
    reserve_gb: f64,
    cache_state: MemoryCacheState,
    host_available_bytes: Option<u64>,
) -> MemoryBudgetSnapshot {
    let total_bytes = gib_to_bytes_rounded(budget.total_gb);
    let free_bytes = gib_to_bytes_rounded(budget.free_gb).min(total_bytes);
    let reclaimable_bytes = gib_to_bytes_rounded(reclaimable_gb);
    let reserve_bytes = gib_to_bytes_rounded(reserve_gb);
    let device = DomainBudget::from_total_and_free(
        BudgetDomain::DeviceVram,
        total_bytes,
        free_bytes,
        reclaimable_bytes,
        reserve_bytes,
    );
    if let Some(host_free) = host_available_bytes {
        let host = DomainBudget::new(BudgetDomain::HostRam, host_free, 0, 0, 0);
        MemoryBudgetSnapshot::discrete_and_host(device, host, cache_state)
    } else {
        MemoryBudgetSnapshot::single_domain(device, cache_state)
    }
}

/// Build a Candle driver-level [`MemoryBudgetSnapshot`] from raw `cuMemGetInfo_v2` `(total, free)`
/// bytes, optional emulation cap, retained warm-set bytes, and already-credited
/// `provider_resident_bytes` (`E2`, `ADM-8`).
///
/// Mirrors the exact cap-clipping and non-double-counting arithmetic of [`EvictionCredit::bounded`]:
/// retained warm bytes already discarded by clipping `raw_committed` to `cap_bytes` are subtracted
/// from the credit, and `provider_resident_bytes` are excluded so no byte is credited twice.
pub fn candle_driver_snapshot_from_total_free(
    raw_total_bytes: u64,
    raw_free_bytes: u64,
    cap_bytes: Option<u64>,
    retained_bytes: Option<u64>,
    provider_resident_bytes: u64,
    reserve_bytes: u64,
    cache_state: MemoryCacheState,
) -> Result<MemoryBudgetSnapshot, BudgetUnavailable> {
    if raw_total_bytes == 0 || raw_free_bytes > raw_total_bytes {
        return Err(BudgetUnavailable::new(
            BudgetDomain::DeviceVram,
            "invalid_driver_vram_reading",
            format!(
                "invalid CUDA driver reading total_bytes={raw_total_bytes} free_bytes={raw_free_bytes}"
            ),
        )
        .with_source("cudarc:cuMemGetInfo_v2"));
    }
    let raw_committed = raw_total_bytes.saturating_sub(raw_free_bytes);
    let total_bytes = cap_bytes.unwrap_or(raw_total_bytes).min(raw_total_bytes);
    let committed_bytes = raw_committed.min(total_bytes);
    let clipped = raw_committed.saturating_sub(committed_bytes);
    let credit = EvictionCredit::bounded(
        BudgetDomain::DeviceVram,
        retained_bytes.unwrap_or(0),
        raw_committed,
        provider_resident_bytes,
        clipped,
        "retained_warm_weights",
    );
    let domain = DomainBudget::new(
        BudgetDomain::DeviceVram,
        total_bytes,
        committed_bytes,
        credit.reclaimable_bytes,
        reserve_bytes,
    );
    Ok(MemoryBudgetSnapshot::single_domain(domain, cache_state))
}

/// Convert a [`VramBudget`] into a byte-denominated [`DomainBudget`] on [`BudgetDomain::DeviceVram`].
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn vram_budget_to_domain_budget(budget: VramBudget, reserve_gb: f64) -> DomainBudget {
    let total_bytes = gib_to_bytes_rounded(budget.total_gb);
    let free_bytes = gib_to_bytes_rounded(budget.free_gb).min(total_bytes);
    let reserve_bytes = gib_to_bytes_rounded(reserve_gb);
    DomainBudget::from_total_and_free(
        BudgetDomain::DeviceVram,
        total_bytes,
        free_bytes,
        0,
        reserve_bytes,
    )
}

/// Convert a [`DomainBudget`] back into a [`VramBudget`] (`free_gb` includes `reclaimable_bytes`
/// clamped to `total_bytes`, matching `fit_gate::with_reclaimable`).
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn domain_budget_to_vram_budget(budget: DomainBudget) -> VramBudget {
    let effective_free = budget
        .free_bytes()
        .saturating_add(budget.reclaimable_bytes)
        .min(budget.total_bytes);
    VramBudget {
        free_gb: bytes_to_gib(effective_free),
        total_gb: bytes_to_gib(budget.total_bytes),
    }
}

// ---------------------------------------------------------------------------
// Process-wide Candle reclaimable-pool high-water store (shared with vram_gate)
// ---------------------------------------------------------------------------

pub(crate) fn reclaimable_pool_store() -> &'static Mutex<std::collections::HashMap<String, f64>> {
    static STORE: OnceLock<Mutex<std::collections::HashMap<String, f64>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

static CACHED_GENERATOR_RESIDENCY_BYTES: AtomicU64 = AtomicU64::new(0);

/// Record exact current resident bytes for the single generator owned by `generator_cache`
/// (`SW-7060` / `LANE-3`).
///
/// Replaces manual per-lane `note_loaded_peak` bookkeeping in `image_jobs/*`: every cached
/// generator load or in-place reconfiguration stores the exact current resident footprint (never a
/// monotonic high-water), and every cache eviction/discard resets this value to `0` so admission
/// never credits phantom VRAM from an already-evicted model.
pub(crate) fn record_cached_generator_residency_bytes(bytes: u64) {
    CACHED_GENERATOR_RESIDENCY_BYTES.store(bytes, Ordering::Relaxed);
}

/// Process-wide current resident bytes observed by `generator_cache` (`0` when no cached
/// generator is resident).
pub(crate) fn cached_generator_residency_bytes() -> u64 {
    CACHED_GENERATOR_RESIDENCY_BYTES.load(Ordering::Relaxed)
}

/// Test synchronization guard for tests that inspect or mutate the process-wide cached generator
/// residency / reclaimable pool (`SW-7060`). Resets `CACHED_GENERATOR_RESIDENCY_BYTES` to `0` on
/// drop so parallel tests never observe stale cached residency.
#[cfg(test)]
pub(crate) struct CachedResidencyTestGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl Drop for CachedResidencyTestGuard {
    fn drop(&mut self) {
        record_cached_generator_residency_bytes(0);
    }
}

#[cfg(test)]
pub(crate) fn cached_residency_test_lock() -> CachedResidencyTestGuard {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let guard = LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    record_cached_generator_residency_bytes(0);
    CachedResidencyTestGuard { _lock: guard }
}

/// Record the peak VRAM (GiB) an admitted load will occupy on `gpu_id`, as a monotonic high-water.
///
/// Retained strictly for unit tests and the CUDA GPU smoke harness (`qwen_edit_candle_gpu_smoke`);
/// production image lanes rely on `generator_cache` -> [`record_cached_generator_residency_bytes`].
#[cfg(test)]
pub(crate) fn note_loaded_peak(gpu_id: &str, peak_gb: f64) {
    if !peak_gb.is_finite() || peak_gb <= 0.0 {
        return;
    }
    let mut store = reclaimable_pool_store()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let entry = store.entry(gpu_id.to_owned()).or_insert(0.0);
    if peak_gb > *entry {
        *entry = peak_gb;
    }
}

/// Pure helper combining any per-GPU recorded pool (GiB) with the cache-owned current residency.
pub(crate) fn reclaimable_pool_gb_with_cached_bytes(gpu_id: &str, cached_bytes: u64) -> f64 {
    let per_gpu = reclaimable_pool_store()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .get(gpu_id)
        .copied()
        .unwrap_or(0.0);
    let cached_gb = cached_bytes as f64 / BYTES_PER_GIB;
    per_gpu.max(cached_gb)
}

/// Reclaimable in-process VRAM pool (GiB) recorded for `gpu_id` (`0.0` on cold start or empty cache).
pub(crate) fn reclaimable_pool_gb(gpu_id: &str) -> f64 {
    reclaimable_pool_gb_with_cached_bytes(gpu_id, cached_generator_residency_bytes())
}

/// Reclaimable in-process VRAM pool in exact bytes for `gpu_id`.
pub(crate) fn reclaimable_pool_bytes(gpu_id: &str) -> u64 {
    gib_to_bytes_rounded(reclaimable_pool_gb(gpu_id))
}

/// Compute bounded retained warm-set credit (GiB) against a capped VRAM budget.
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn retained_credit_gb(budget: Option<VramBudget>, retained_gb: f64) -> f64 {
    budget.map_or(0.0, |budget| {
        ((budget.free_gb + retained_gb.max(0.0)).min(budget.total_gb) - budget.free_gb).max(0.0)
    })
}

// ---------------------------------------------------------------------------
// Shared Eviction-Credit Driver (`E2`)
// ---------------------------------------------------------------------------

/// Result of [`probe_with_evict_reclaim`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvictionOutcome<D> {
    pub decision: D,
    pub budget: Option<DomainBudget>,
    pub evicted: bool,
    pub reclaimed_bytes: u64,
}

/// Unified two-pass eviction-credit admission driver (`E2`).
///
/// 1. **Raw pass**: evaluates `gate(raw_budget)` with zero eviction credit so a warm resident
///    generator/transform is preserved whenever the incoming job already fits (or cannot be
///    saved by eviction).
/// 2. **Bounded reclaim pass**: when `reclaimable_bytes > 0` and `raw_budget` is `Some(raw)`,
///    applies a bounded [`EvictionCredit::for_domain_budget`] (capped at `committed_bytes`, never
///    double-counting) and re-evaluates `gate(Some(credited))`.
/// 3. **Single eviction**: invokes `evict().await?` at most once **only if**
///    `reclaim_improves(&raw, &reclaimed)` returns `true`.
pub async fn probe_with_evict_reclaim<D, Fut>(
    raw_budget: Option<DomainBudget>,
    reclaimable_bytes: u64,
    credit_source: &str,
    gate: impl Fn(Option<DomainBudget>) -> D,
    reclaim_improves: impl Fn(&D, &D) -> bool,
    evict: impl FnOnce() -> Fut,
) -> WorkerResult<EvictionOutcome<D>>
where
    Fut: Future<Output = WorkerResult<bool>>,
{
    let raw = gate(raw_budget);
    if reclaimable_bytes == 0 {
        return Ok(EvictionOutcome {
            decision: raw,
            budget: raw_budget,
            evicted: false,
            reclaimed_bytes: 0,
        });
    }
    let Some(raw_domain) = raw_budget else {
        return Ok(EvictionOutcome {
            decision: raw,
            budget: None,
            evicted: false,
            reclaimed_bytes: 0,
        });
    };
    let credit =
        EvictionCredit::for_domain_budget(&raw_domain, reclaimable_bytes, 0, credit_source);
    if credit.is_empty() {
        return Ok(EvictionOutcome {
            decision: raw,
            budget: raw_budget,
            evicted: false,
            reclaimed_bytes: 0,
        });
    }
    let credited_domain = raw_domain.with_eviction_credit(&credit);
    let reclaimed = gate(Some(credited_domain));
    if !reclaim_improves(&raw, &reclaimed) {
        return Ok(EvictionOutcome {
            decision: raw,
            budget: raw_budget,
            evicted: false,
            reclaimed_bytes: 0,
        });
    }
    let evicted = evict().await?;
    Ok(EvictionOutcome {
        decision: reclaimed,
        budget: Some(credited_domain),
        evicted,
        reclaimed_bytes: credit.reclaimable_bytes,
    })
}

/// Candle VRAM specialization of [`probe_with_evict_reclaim`] (`SW-7060` / `LANE-3`):
/// adapts an optional [`VramBudget`] to a [`DomainBudget`], credits [`reclaimable_pool_bytes`]
/// on the second pass, and invokes `evict` at most once only when `reclaim_improves` returns
/// `true`. Replaces the deleted `image_jobs::memory::gate_with_evict_reclaim` wrapper.
#[cfg(any(all(not(target_os = "macos"), feature = "backend-candle"), test))]
pub(crate) async fn probe_candle_vram_with_evict_reclaim<D, Fut>(
    gpu_id: &str,
    raw_budget: Option<VramBudget>,
    gate: impl Fn(Option<VramBudget>) -> D,
    reclaim_improves: impl Fn(&D, &D) -> bool,
    evict: impl FnOnce() -> Fut,
) -> WorkerResult<(D, Option<VramBudget>)>
where
    Fut: Future<Output = WorkerResult<bool>>,
{
    let reclaimable_bytes = reclaimable_pool_bytes(gpu_id);
    let raw_domain = raw_budget.map(|budget| vram_budget_to_domain_budget(budget, 0.0));
    let outcome = probe_with_evict_reclaim(
        raw_domain,
        reclaimable_bytes,
        "candle_reclaimable_pool",
        |domain| {
            let budget = match (raw_budget, domain) {
                (Some(raw), Some(d)) if d.reclaimable_bytes == 0 => Some(raw),
                (_, Some(d)) => Some(domain_budget_to_vram_budget(d)),
                _ => None,
            };
            gate(budget)
        },
        reclaim_improves,
        evict,
    )
    .await?;
    if outcome.evicted {
        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        crate::gpu::invalidate_gpu_utilization_cache(gpu_id).await;
    }
    if outcome.reclaimed_bytes > 0 {
        tracing::info!(
            gpu_id,
            evicted = outcome.evicted,
            reclaimable_bytes = outcome.reclaimed_bytes,
            "candle VRAM admission: evicted the resident generator to reclaim its pool for a \
             higher-residency plan"
        );
    }
    let resolved_budget = match (raw_budget, outcome.budget) {
        (Some(raw), Some(d)) if d.reclaimable_bytes == 0 => Some(raw),
        (_, Some(d)) => Some(domain_budget_to_vram_budget(d)),
        _ => None,
    };
    Ok((outcome.decision, resolved_budget))
}

// ---------------------------------------------------------------------------
// Concrete BackendBudget Implementations (`ADM-1`, `ADM-2`, `ADM-8`)
// ---------------------------------------------------------------------------

/// MLX unified-memory [`BackendBudget`] owner (`ADM-1`, `ADM-2`, `ADM-8`).
#[derive(Clone)]
pub struct MlxBackendBudget {
    pub mode: MlxProbeMode,
    pub cache_state: MemoryCacheState,
    pub margin_policy: MarginPolicy,
    pub reclaimable_resident_bytes: u64,
    evict_hook: Option<EvictReclaimHook>,
}

impl std::fmt::Debug for MlxBackendBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MlxBackendBudget")
            .field("mode", &self.mode)
            .field("cache_state", &self.cache_state)
            .field("margin_policy", &self.margin_policy)
            .field(
                "reclaimable_resident_bytes",
                &self.reclaimable_resident_bytes,
            )
            .finish()
    }
}

impl MlxBackendBudget {
    pub fn total_capacity() -> Self {
        Self {
            mode: MlxProbeMode::TotalUnifiedCapacity,
            cache_state: MemoryCacheState::Cold,
            margin_policy: MarginPolicy::ZERO,
            reclaimable_resident_bytes: 0,
            evict_hook: None,
        }
    }

    pub fn tier_probe() -> Self {
        Self {
            mode: MlxProbeMode::ColdTierProbe,
            cache_state: MemoryCacheState::Cold,
            margin_policy: MarginPolicy::ZERO,
            reclaimable_resident_bytes: 0,
            evict_hook: None,
        }
    }

    pub fn live_request(cache_state: MemoryCacheState) -> Self {
        Self {
            mode: MlxProbeMode::LiveAllocatorRequest,
            cache_state,
            margin_policy: MarginPolicy::ZERO,
            reclaimable_resident_bytes: 0,
            evict_hook: None,
        }
    }

    pub fn metal_working_set(cached_generator_bytes: u64) -> Self {
        Self {
            mode: MlxProbeMode::MetalWorkingSet,
            cache_state: MemoryCacheState::Warm,
            margin_policy: MarginPolicy::ZERO,
            reclaimable_resident_bytes: cached_generator_bytes,
            evict_hook: None,
        }
    }

    pub fn with_margin_policy(mut self, margin_policy: MarginPolicy) -> Self {
        self.margin_policy = margin_policy;
        self
    }

    pub fn with_reclaimable_resident_bytes(mut self, bytes: u64) -> Self {
        self.reclaimable_resident_bytes = bytes;
        self
    }

    pub fn with_evict_hook(mut self, hook: EvictReclaimHook) -> Self {
        self.evict_hook = Some(hook);
        self
    }
}

impl BackendBudget for MlxBackendBudget {
    fn backend_id(&self) -> &'static str {
        "mlx"
    }

    fn probe(
        &self,
        phase: AdmissionPhase,
        _route_id: &str,
    ) -> Result<MemoryBudgetSnapshot, BudgetUnavailable> {
        let cap_gb = mlx_memory_cap_gb();
        match self.mode {
            MlxProbeMode::TotalUnifiedCapacity => {
                let total_gib =
                    resolve_emulated_unified_total_gib(raw_unified_memory_gib(), cap_gb)?;
                let total_bytes = if cap_gb.is_some() {
                    gib_to_bytes_rounded(total_gib)
                } else {
                    raw_unified_memory_bytes().unwrap_or_else(|| gib_to_bytes_rounded(total_gib))
                };
                let reserve_bytes =
                    gib_to_bytes_rounded(crate::fit_gate::legacy_unified_reserve(total_gib).gb);
                Ok(mlx_unified_snapshot_from_bytes(
                    total_bytes,
                    0,
                    0,
                    reserve_bytes,
                    self.cache_state,
                ))
            }
            MlxProbeMode::ColdTierProbe | MlxProbeMode::LiveAllocatorRequest => {
                #[cfg(target_os = "macos")]
                {
                    // Reclaim only allocator-cache buffers from prior geometries; live arrays
                    // remain committed so A->B->A stays independent of B's freed scratch.
                    mlx_rs::memory::clear_cache();
                    let active = mlx_rs::memory::get_active_memory() as u64;
                    let cached = mlx_rs::memory::get_cache_memory() as u64;
                    let total_gib =
                        resolve_emulated_unified_total_gib(raw_unified_memory_gib(), cap_gb)?;
                    let total_bytes = gib_to_bytes_rounded(total_gib);
                    let reserve_bytes =
                        gib_to_bytes_rounded(crate::fit_gate::legacy_unified_reserve(total_gib).gb);
                    let (committed_bytes, reclaimable_bytes) =
                        if matches!(self.mode, MlxProbeMode::ColdTierProbe)
                            || (phase == AdmissionPhase::Plan
                                && self.cache_state == MemoryCacheState::Cold
                                && matches!(self.mode, MlxProbeMode::ColdTierProbe))
                        {
                            (0, 0)
                        } else {
                            (active, cached)
                        };
                    Ok(MemoryBudgetSnapshot::single_domain(
                        DomainBudget::new(
                            BudgetDomain::UnifiedMemory,
                            total_bytes,
                            committed_bytes,
                            reclaimable_bytes,
                            reserve_bytes,
                        ),
                        self.cache_state,
                    ))
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let _ = phase;
                    Err(BudgetUnavailable::new(
                        BudgetDomain::UnifiedMemory,
                        "mlx_allocator_unavailable_off_macos",
                        "MLX unified-memory allocator probe is only available on macOS",
                    )
                    .with_source("mlx_rs:memory"))
                }
            }
            MlxProbeMode::MetalWorkingSet => {
                #[cfg(target_os = "macos")]
                {
                    let capacity_bytes = crate::fit_gate::working_set_capacity_bytes(
                        mlx_working_set_ceiling_bytes(),
                        || {
                            raw_unified_memory_bytes()
                                .map(crate::fit_gate::unified_available_bytes)
                        },
                        cap_gb,
                    )
                    .ok_or_else(|| {
                        BudgetUnavailable::new(
                            BudgetDomain::UnifiedMemory,
                            "metal_working_set_unavailable",
                            "Metal recommended working set and unified RAM fallback are unavailable",
                        )
                        .with_source("metal:recommendedMaxWorkingSetSize")
                    })?;
                    let active = mlx_rs::memory::get_active_memory() as u64;
                    let cached = mlx_rs::memory::get_cache_memory() as u64;
                    let resident_bytes = active.saturating_add(cached);
                    let reclaimable_bytes = cached
                        .saturating_add(self.reclaimable_resident_bytes.min(active))
                        .min(resident_bytes);
                    Ok(mlx_unified_snapshot_from_bytes(
                        capacity_bytes,
                        resident_bytes,
                        reclaimable_bytes,
                        0,
                        self.cache_state,
                    )
                    .with_reclaimable_resident_bytes(reclaimable_bytes))
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let _ = phase;
                    Err(BudgetUnavailable::new(
                        BudgetDomain::UnifiedMemory,
                        "metal_working_set_unavailable_off_macos",
                        "Metal working-set budget probe is only available on macOS",
                    )
                    .with_source("metal:recommendedMaxWorkingSetSize"))
                }
            }
        }
    }

    fn reclaimable(&self, _route_id: &str) -> u64 {
        self.reclaimable_resident_bytes
    }

    fn margins(&self, _domain: BudgetDomain) -> MarginPolicy {
        self.margin_policy
    }

    fn evict_to_reclaim(&self, target_bytes: u64) -> Result<u64, BudgetUnavailable> {
        if let Some(hook) = &self.evict_hook {
            hook(target_bytes)
        } else {
            Ok(0)
        }
    }
}

/// Candle CUDA VRAM + discrete host RAM [`BackendBudget`] owner (`ADM-1`, `ADM-2`, `ADM-8`).
#[derive(Clone)]
pub struct CandleBackendBudget {
    pub gpu_id: String,
    pub mode: CandleProbeMode,
    pub cache_state: MemoryCacheState,
    pub include_host_ram: bool,
    pub provider_resident_bytes: u64,
    pub retained_weight_bytes: Option<u64>,
    pub reserve_gb: f64,
    pub margin_policy: MarginPolicy,
    evict_hook: Option<EvictReclaimHook>,
}

impl std::fmt::Debug for CandleBackendBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CandleBackendBudget")
            .field("gpu_id", &self.gpu_id)
            .field("mode", &self.mode)
            .field("cache_state", &self.cache_state)
            .field("include_host_ram", &self.include_host_ram)
            .field("provider_resident_bytes", &self.provider_resident_bytes)
            .field("retained_weight_bytes", &self.retained_weight_bytes)
            .field("reserve_gb", &self.reserve_gb)
            .field("margin_policy", &self.margin_policy)
            .finish()
    }
}

impl CandleBackendBudget {
    pub fn cached_preflight(gpu_id: impl Into<String>) -> Self {
        Self {
            gpu_id: gpu_id.into(),
            mode: CandleProbeMode::CachedNvidiaSmiPreflight,
            cache_state: MemoryCacheState::Cold,
            include_host_ram: false,
            provider_resident_bytes: 0,
            retained_weight_bytes: None,
            reserve_gb: crate::fit_gate::DEDICATED_VRAM_ALLOCATOR_SLACK_GB,
            margin_policy: MarginPolicy::ZERO,
            evict_hook: None,
        }
    }

    pub fn fresh_blocking(gpu_id: impl Into<String>) -> Self {
        Self {
            mode: CandleProbeMode::FreshBlockingNvidiaSmi,
            ..Self::cached_preflight(gpu_id)
        }
    }

    pub fn live_driver(gpu_id: impl Into<String>) -> Self {
        Self {
            mode: CandleProbeMode::LiveCudaDriverMemGetInfo,
            ..Self::cached_preflight(gpu_id)
        }
    }

    pub fn with_cache_state(mut self, cache_state: MemoryCacheState) -> Self {
        self.cache_state = cache_state;
        self
    }

    pub fn with_host_ram(mut self, include_host_ram: bool) -> Self {
        self.include_host_ram = include_host_ram;
        self
    }

    pub fn with_provider_resident_bytes(mut self, bytes: u64) -> Self {
        self.provider_resident_bytes = bytes;
        self
    }

    pub fn with_retained_weight_bytes(mut self, bytes: Option<u64>) -> Self {
        self.retained_weight_bytes = bytes;
        self
    }

    pub fn with_reserve_gb(mut self, reserve_gb: f64) -> Self {
        self.reserve_gb = reserve_gb.max(0.0);
        self
    }

    pub fn with_margin_policy(mut self, margin_policy: MarginPolicy) -> Self {
        self.margin_policy = margin_policy;
        self
    }

    pub fn with_evict_hook(mut self, hook: EvictReclaimHook) -> Self {
        self.evict_hook = Some(hook);
        self
    }

    /// Async live probe supporting [`CandleProbeMode::CachedNvidiaSmiPreflight`] and optional
    /// separate `HostRam` domain capture (`E2`).
    pub async fn probe_async(
        &self,
        phase: AdmissionPhase,
        route_id: &str,
    ) -> Result<MemoryBudgetSnapshot, BudgetUnavailable> {
        let mut snapshot = match self.mode {
            CandleProbeMode::CachedNvidiaSmiPreflight => {
                let budget = probe_candle_vram_budget(&self.gpu_id).await?;
                candle_vram_snapshot_from_budget(
                    budget,
                    reclaimable_pool_gb(&self.gpu_id),
                    self.reserve_gb,
                    self.cache_state,
                    None,
                )
            }
            CandleProbeMode::FreshBlockingNvidiaSmi | CandleProbeMode::LiveCudaDriverMemGetInfo => {
                self.probe(phase, route_id)?
            }
        };
        if self.include_host_ram {
            if let Ok(host_bytes) = HostRamBudget::available_physical()
                .probe_available_bytes()
                .await
            {
                snapshot = snapshot.with_domain(DomainBudget::new(
                    BudgetDomain::HostRam,
                    host_bytes,
                    0,
                    0,
                    0,
                ));
            }
        }
        Ok(snapshot)
    }
}

impl BackendBudget for CandleBackendBudget {
    fn backend_id(&self) -> &'static str {
        "candle"
    }

    fn probe(
        &self,
        _phase: AdmissionPhase,
        _route_id: &str,
    ) -> Result<MemoryBudgetSnapshot, BudgetUnavailable> {
        match self.mode {
            CandleProbeMode::CachedNvidiaSmiPreflight => Err(BudgetUnavailable::new(
                BudgetDomain::DeviceVram,
                "async_probe_required",
                "CandleProbeMode::CachedNvidiaSmiPreflight must be queried via probe_async or FreshBlockingNvidiaSmi",
            )
            .with_source("nvidia_smi:cached_preflight")),
            CandleProbeMode::FreshBlockingNvidiaSmi => {
                let budget = probe_candle_vram_fresh_blocking(&self.gpu_id)?;
                Ok(candle_vram_snapshot_from_budget(
                    budget,
                    0.0,
                    self.reserve_gb,
                    self.cache_state,
                    None,
                ))
            }
            CandleProbeMode::LiveCudaDriverMemGetInfo => {
                let (free, total) = probe_cuda_driver_mem_get_info()?;
                let cap_bytes = cuda_vram_cap_gb().map(gib_to_bytes_floor);
                let reserve_bytes = gib_to_bytes_ceil(self.reserve_gb);
                candle_driver_snapshot_from_total_free(
                    total,
                    free,
                    cap_bytes,
                    self.retained_weight_bytes,
                    self.provider_resident_bytes,
                    reserve_bytes,
                    self.cache_state,
                )
            }
        }
    }

    fn reclaimable(&self, _route_id: &str) -> u64 {
        reclaimable_pool_bytes(&self.gpu_id).max(self.retained_weight_bytes.unwrap_or(0))
    }

    fn margins(&self, _domain: BudgetDomain) -> MarginPolicy {
        self.margin_policy
    }

    fn evict_to_reclaim(&self, target_bytes: u64) -> Result<u64, BudgetUnavailable> {
        if let Some(hook) = &self.evict_hook {
            hook(target_bytes)
        } else {
            Ok(0)
        }
    }
}

/// Cross-platform host system RAM [`BackendBudget`] owner (`E2`, `ADM-1`, `ADM-8`).
///
/// Replaces `yue2_admission::host_available_bytes()` and `video_admission::scail2::available_host()`
/// as the single host-RAM probe owner across the worker.
#[derive(Clone, Copy, Debug)]
pub struct HostRamBudget {
    pub mode: HostRamProbeMode,
    pub margin_policy: MarginPolicy,
}

impl HostRamBudget {
    pub const fn available_physical() -> Self {
        Self {
            mode: HostRamProbeMode::AvailablePhysical,
            margin_policy: MarginPolicy::ZERO,
        }
    }

    pub const fn windows_commit_bounded() -> Self {
        Self {
            mode: HostRamProbeMode::WindowsCommitBounded,
            margin_policy: MarginPolicy::ZERO,
        }
    }

    pub const fn with_margin_policy(mut self, margin_policy: MarginPolicy) -> Self {
        self.margin_policy = margin_policy;
        self
    }

    /// Async host-RAM availability probe returning typed [`BudgetUnavailable`] when unreadable.
    pub async fn probe_available_bytes(&self) -> Result<u64, BudgetUnavailable> {
        match self.mode {
            HostRamProbeMode::AvailablePhysical => {
                #[cfg(target_os = "linux")]
                {
                    let meminfo =
                        tokio::fs::read_to_string("/proc/meminfo")
                            .await
                            .map_err(|error| {
                                BudgetUnavailable::new(
                                    BudgetDomain::HostRam,
                                    "proc_meminfo_unreadable",
                                    format!("failed to read /proc/meminfo: {error}"),
                                )
                                .with_source("linux:/proc/meminfo")
                            })?;
                    parse_meminfo_available_bytes(&meminfo).ok_or_else(|| {
                        BudgetUnavailable::new(
                            BudgetDomain::HostRam,
                            "proc_meminfo_missing_available",
                            "/proc/meminfo did not contain a parseable MemAvailable entry",
                        )
                        .with_source("linux:/proc/meminfo")
                    })
                }
                #[cfg(windows)]
                {
                    let output = tokio::time::timeout(
                        std::time::Duration::from_secs(10),
                        tokio::process::Command::new("powershell.exe")
                            .args([
                                "-NoProfile",
                                "-NonInteractive",
                                "-Command",
                                "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory",
                            ])
                            .kill_on_drop(true)
                            .output(),
                    )
                    .await
                    .map_err(|_| {
                        BudgetUnavailable::new(
                            BudgetDomain::HostRam,
                            "windows_host_probe_timeout",
                            "FreePhysicalMemory probe timed out",
                        )
                        .with_source("windows:Win32_OperatingSystem")
                    })?
                    .map_err(|error| {
                        BudgetUnavailable::new(
                            BudgetDomain::HostRam,
                            "windows_host_probe_failed",
                            format!("FreePhysicalMemory probe failed: {error}"),
                        )
                        .with_source("windows:Win32_OperatingSystem")
                    })?;
                    if !output.status.success() {
                        return Err(BudgetUnavailable::new(
                            BudgetDomain::HostRam,
                            "windows_host_probe_nonzero",
                            "FreePhysicalMemory PowerShell probe exited non-zero",
                        )
                        .with_source("windows:Win32_OperatingSystem"));
                    }
                    parse_windows_kib_output(&String::from_utf8_lossy(&output.stdout)).ok_or_else(
                        || {
                            BudgetUnavailable::new(
                                BudgetDomain::HostRam,
                                "windows_host_probe_parse_failed",
                                "FreePhysicalMemory output could not be parsed as KiB",
                            )
                            .with_source("windows:Win32_OperatingSystem")
                        },
                    )
                }
                #[cfg(target_os = "macos")]
                {
                    crate::gpu::available_unified_memory_bytes()
                        .await
                        .ok_or_else(|| {
                            BudgetUnavailable::new(
                                BudgetDomain::HostRam,
                                "macos_vm_stat_unavailable",
                                "macOS vm_stat / hw.memsize available memory probe failed",
                            )
                            .with_source("macos:vm_stat")
                        })
                }
                #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
                {
                    Err(BudgetUnavailable::new(
                        BudgetDomain::HostRam,
                        "host_ram_probe_unsupported",
                        "host RAM probe is not implemented on this OS",
                    )
                    .with_source("host:unsupported"))
                }
            }
            HostRamProbeMode::WindowsCommitBounded => {
                #[cfg(windows)]
                {
                    let mut command = tokio::process::Command::new("powershell.exe");
                    command.args([
                        "-NoProfile",
                        "-NonInteractive",
                        "-Command",
                        "$m = Get-CimInstance Win32_PerfRawData_PerfOS_Memory -ErrorAction Stop; $m.AvailableBytes; $m.CommitLimit; $m.CommittedBytes",
                    ]);
                    let output = crate::gpu::run_bounded_command(
                        command,
                        std::time::Duration::from_secs(10),
                    )
                    .await
                    .map_err(|error| {
                        BudgetUnavailable::new(
                            BudgetDomain::HostRam,
                            "windows_commit_host_probe_failed",
                            format!("Win32_PerfRawData_PerfOS_Memory probe failed: {error:?}"),
                        )
                        .with_source("windows:Win32_PerfRawData_PerfOS_Memory")
                    })?;
                    let text = std::str::from_utf8(&output.stdout).map_err(|error| {
                        BudgetUnavailable::new(
                            BudgetDomain::HostRam,
                            "windows_commit_host_probe_utf8",
                            format!("invalid UTF-8 from Windows memory probe: {error}"),
                        )
                        .with_source("windows:Win32_PerfRawData_PerfOS_Memory")
                    })?;
                    parse_windows_commit_bounded_host_bytes(text).ok_or_else(|| {
                        BudgetUnavailable::new(
                            BudgetDomain::HostRam,
                            "windows_commit_host_probe_parse_failed",
                            "could not parse AvailableBytes/CommitLimit/CommittedBytes counters",
                        )
                        .with_source("windows:Win32_PerfRawData_PerfOS_Memory")
                    })
                }
                #[cfg(not(windows))]
                {
                    Err(BudgetUnavailable::new(
                        BudgetDomain::HostRam,
                        "windows_commit_host_probe_unavailable",
                        "Windows commit-bounded host probe is only available on Windows",
                    )
                    .with_source("windows:Win32_PerfRawData_PerfOS_Memory"))
                }
            }
        }
    }
}

impl BackendBudget for HostRamBudget {
    fn backend_id(&self) -> &'static str {
        "host"
    }

    fn probe(
        &self,
        _phase: AdmissionPhase,
        _route_id: &str,
    ) -> Result<MemoryBudgetSnapshot, BudgetUnavailable> {
        #[cfg(target_os = "linux")]
        {
            if self.mode == HostRamProbeMode::AvailablePhysical {
                let meminfo = std::fs::read_to_string("/proc/meminfo").map_err(|error| {
                    BudgetUnavailable::new(
                        BudgetDomain::HostRam,
                        "proc_meminfo_unreadable",
                        format!("failed to read /proc/meminfo: {error}"),
                    )
                    .with_source("linux:/proc/meminfo")
                })?;
                let bytes = parse_meminfo_available_bytes(&meminfo).ok_or_else(|| {
                    BudgetUnavailable::new(
                        BudgetDomain::HostRam,
                        "proc_meminfo_missing_available",
                        "/proc/meminfo did not contain a parseable MemAvailable entry",
                    )
                    .with_source("linux:/proc/meminfo")
                })?;
                return Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(BudgetDomain::HostRam, bytes, 0, 0, 0),
                    MemoryCacheState::Cold,
                ));
            }
        }
        Err(BudgetUnavailable::new(
            BudgetDomain::HostRam,
            "sync_host_ram_probe_unavailable",
            "host RAM probe requires async execution on this platform/mode; use HostRamBudget::probe_available_bytes()",
        )
        .with_source("host:sync"))
    }

    fn reclaimable(&self, _route_id: &str) -> u64 {
        0
    }

    fn margins(&self, _domain: BudgetDomain) -> MarginPolicy {
        self.margin_policy
    }
}

// ---------------------------------------------------------------------------
// Canonical Worker Probe Entry Points (sole bridge to low-level OS/driver primitives)
// ---------------------------------------------------------------------------

/// Raw physical unified memory in bytes (`sysctl hw.memsize` on macOS, `None` elsewhere).
pub(crate) fn raw_unified_memory_bytes() -> Option<u64> {
    crate::gpu::total_unified_memory_bytes()
}

/// Raw physical unified memory in GiB (`None` off macOS or on probe error).
pub(crate) fn raw_unified_memory_gib() -> Option<f64> {
    raw_unified_memory_bytes().map(bytes_to_gib)
}

/// Emulation-capped MLX unified-memory total in GiB, returning typed [`BudgetUnavailable`].
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn probe_mlx_total_unified_gib() -> Result<f64, BudgetUnavailable> {
    resolve_emulated_unified_total_gib(raw_unified_memory_gib(), mlx_memory_cap_gb())
}

/// Emulation-capped MLX unified-memory total in exact bytes, returning typed [`BudgetUnavailable`].
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn probe_mlx_total_unified_bytes() -> Result<u64, BudgetUnavailable> {
    let cap_gb = mlx_memory_cap_gb();
    let total_gib = resolve_emulated_unified_total_gib(raw_unified_memory_gib(), cap_gb)?;
    if cap_gb.is_some() {
        Ok(gib_to_bytes_rounded(total_gib))
    } else {
        Ok(raw_unified_memory_bytes().unwrap_or_else(|| gib_to_bytes_rounded(total_gib)))
    }
}

/// Unified-memory operational reserve in bytes for a host with `total_gib` GiB (`SW-7417`, `E4`).
pub fn mlx_unified_reserve_bytes(total_gib: f64) -> u64 {
    gib_to_bytes_rounded(crate::fit_gate::legacy_unified_reserve(total_gib).gb)
}

/// Dedicated-VRAM allocator slack in bytes for Candle capacity/budget checks (`SW-7417`, `E3`,
/// `E4`, `E10`). Matches SW-F352's [`crate::fit_gate::DEDICATED_VRAM_ALLOCATOR_SLACK_GB`].
pub fn candle_vram_reserve_bytes() -> u64 {
    gib_to_bytes_rounded(crate::fit_gate::DEDICATED_VRAM_ALLOCATOR_SLACK_GB)
}

/// Probe the co-located macOS MLX host's total unified capacity less the SW-F352 reserve
/// (`SW-7417`, `E4`). Honours `SCENEWORKS_MLX_MEMORY_CAP_GB`.
pub fn probe_mlx_total_unified_capacity(
) -> Result<sceneworks_core::admission::HostCapacity, BudgetUnavailable> {
    let total_gib = probe_mlx_total_unified_gib()?;
    let total_bytes = probe_mlx_total_unified_bytes()?;
    let reserve_bytes = mlx_unified_reserve_bytes(total_gib);
    Ok(sceneworks_core::admission::HostCapacity::new(
        BudgetDomain::UnifiedMemory,
        total_bytes,
        reserve_bytes,
    ))
}

/// Build a non-evicting live unified-memory snapshot for worker claim-time pre-guard admission
/// (`SW-7417`, `E3`, `E5`).
///
/// Combines total unified memory (honouring `SCENEWORKS_MLX_MEMORY_CAP_GB`), live available
/// unified memory (from `vm_stat`, capturing active non-reclaimable memory from other apps/OS),
/// and reclaimable in-process memory (`cached_generator_bytes + mlx_allocator_cache_bytes`,
/// clamped to `committed_bytes`) WITHOUT calling `mlx_rs::memory::clear_cache()`.
pub(crate) fn mlx_live_pre_guard_snapshot_from_readings(
    raw_total_bytes: Option<u64>,
    cap_gb: Option<f64>,
    raw_available_bytes: Option<u64>,
    mlx_allocator_cache_bytes: u64,
    cached_generator_bytes: u64,
) -> Result<MemoryBudgetSnapshot, BudgetUnavailable> {
    let total_gib = resolve_emulated_unified_total_gib(raw_total_bytes.map(bytes_to_gib), cap_gb)?;
    let total_bytes = if cap_gb.is_some() {
        gib_to_bytes_rounded(total_gib)
    } else {
        raw_total_bytes.unwrap_or_else(|| gib_to_bytes_rounded(total_gib))
    };
    let reserve_bytes = mlx_unified_reserve_bytes(total_gib);
    let free_bytes = raw_available_bytes.map_or(total_bytes, |avail| avail.min(total_bytes));
    let committed_bytes = total_bytes.saturating_sub(free_bytes);
    let reclaimable_bytes = cached_generator_bytes
        .saturating_add(mlx_allocator_cache_bytes)
        .min(committed_bytes);
    let cache_state = if reclaimable_bytes > 0 {
        MemoryCacheState::Warm
    } else {
        MemoryCacheState::Cold
    };
    Ok(mlx_unified_snapshot_from_bytes(
        total_bytes,
        committed_bytes,
        reclaimable_bytes,
        reserve_bytes,
        cache_state,
    ))
}

/// Non-evicting live unified-memory snapshot for worker claim-time pre-guard checks (`SW-7417`,
/// `E3`). Never calls `mlx_rs::memory::clear_cache()` and never evicts cached generators.
pub(crate) async fn probe_mlx_pre_guard_live_snapshot(
) -> Result<MemoryBudgetSnapshot, BudgetUnavailable> {
    let raw_total_bytes = raw_unified_memory_bytes();
    let cap_gb = mlx_memory_cap_gb();
    #[cfg(target_os = "macos")]
    let (raw_available_bytes, mlx_allocator_cache_bytes) = (
        probe_macos_available_unified_bytes().await,
        mlx_rs::memory::get_cache_memory() as u64,
    );
    #[cfg(not(target_os = "macos"))]
    let (raw_available_bytes, mlx_allocator_cache_bytes) = (None, 0u64);
    let cached_generator_bytes = cached_generator_residency_bytes();
    mlx_live_pre_guard_snapshot_from_readings(
        raw_total_bytes,
        cap_gb,
        raw_available_bytes,
        mlx_allocator_cache_bytes,
        cached_generator_bytes,
    )
}

/// Aggregate a worker's single- or multi-GPU (`"0,1"`) Candle preflight snapshots over an
/// injectable per-card probe (`SW-7417`, `E3`, `E10`).
///
/// Splits comma-separated `gpu_id` using [`crate::iris_training::worker_gpu_ids`]:
/// - Fails closed with [`BudgetUnavailable`] if `gpu_id` lists no NVIDIA GPU or if any listed
///   card is unreadable (matching `iris_training::worker_card_capacity_gb`).
/// - For multiple cards, takes the smallest card's `total_bytes` (matching Iris per-card capacity)
///   and the busiest/smallest card's live headroom (`free + reclaimable`), preserving SW-F352's
///   dedicated-VRAM reserve.
pub(crate) async fn probe_candle_multi_gpu_preflight_snapshot_with<F, Fut>(
    gpu_id: &str,
    probe_card: F,
) -> Result<MemoryBudgetSnapshot, BudgetUnavailable>
where
    F: Fn(String) -> Fut,
    Fut: Future<Output = Result<MemoryBudgetSnapshot, BudgetUnavailable>>,
{
    let ids = crate::iris_training::worker_gpu_ids(gpu_id);
    if ids.is_empty() {
        return Err(BudgetUnavailable::new(
            BudgetDomain::DeviceVram,
            "vram_probe_unavailable",
            format!("no NVIDIA GPU id configured in {gpu_id:?}"),
        )
        .with_source("nvidia_smi:cached_preflight"));
    }
    if ids.len() == 1 {
        return probe_card(ids[0].clone()).await;
    }
    let mut min_total: Option<u64> = None;
    let mut min_live_before_reserve: Option<u64> = None;
    let mut max_reserve: u64 = 0;
    let mut cache_state = MemoryCacheState::Cold;
    for id in ids {
        let snapshot = probe_card(id).await?;
        let domain = snapshot.domain(BudgetDomain::DeviceVram).ok_or_else(|| {
            BudgetUnavailable::new(
                BudgetDomain::DeviceVram,
                "vram_probe_unavailable",
                "Candle preflight snapshot omitted DeviceVram domain",
            )
            .with_source("nvidia_smi:cached_preflight")
        })?;
        let live_before_reserve = domain
            .free_bytes()
            .saturating_add(domain.reclaimable_bytes)
            .min(domain.total_bytes);
        min_total = Some(min_total.map_or(domain.total_bytes, |prev| prev.min(domain.total_bytes)));
        min_live_before_reserve = Some(
            min_live_before_reserve
                .map_or(live_before_reserve, |prev| prev.min(live_before_reserve)),
        );
        max_reserve = max_reserve.max(domain.reserve_bytes);
        if snapshot.cache_state == MemoryCacheState::Warm {
            cache_state = MemoryCacheState::Warm;
        }
    }
    let total_bytes = min_total.ok_or_else(|| {
        BudgetUnavailable::new(
            BudgetDomain::DeviceVram,
            "vram_probe_unavailable",
            format!("CUDA VRAM budget unavailable for GPUs {gpu_id:?}"),
        )
        .with_source("nvidia_smi:cached_preflight")
    })?;
    let live_bytes = min_live_before_reserve.unwrap_or(0).min(total_bytes);
    let device = DomainBudget::from_total_and_free(
        BudgetDomain::DeviceVram,
        total_bytes,
        live_bytes,
        0,
        max_reserve,
    );
    Ok(MemoryBudgetSnapshot::single_domain(device, cache_state))
}

/// Non-evicting Candle preflight snapshot for worker claim-time pre-guard checks (`SW-7417`, `E3`).
///
/// Supports both single-GPU (`"0"`) and comma-separated multi-GPU (`"0,1"`) worker configs and
/// retains SW-F352's [`crate::fit_gate::DEDICATED_VRAM_ALLOCATOR_SLACK_GB`] (2.0 GiB) reserve
/// (`MinimumReserveRule` avoids double-subtracting it for Iris Candle floors).
pub(crate) async fn probe_candle_pre_guard_snapshot(
    gpu_id: &str,
) -> Result<MemoryBudgetSnapshot, BudgetUnavailable> {
    if crate::iris_training::worker_gpu_ids(gpu_id).is_empty() && cuda_vram_cap_gb().is_some() {
        return CandleBackendBudget::cached_preflight(gpu_id.to_owned())
            .probe_async(AdmissionPhase::Plan, "")
            .await;
    }
    probe_candle_multi_gpu_preflight_snapshot_with(gpu_id, |id| async move {
        CandleBackendBudget::cached_preflight(id)
            .probe_async(AdmissionPhase::Plan, "")
            .await
    })
    .await
}

/// Non-evicting host-RAM snapshot for worker claim-time pre-guard checks (`SW-7423`, `D9 a`, `E3`).
///
/// Used by host-memory-routed jobs such as `ModelConvert` (and off-Mac SheetSage2 transcription).
/// Honours `SCENEWORKS_MLX_MEMORY_CAP_GB` on macOS unified-memory hosts so small-Mac emulation
/// caps apply uniformly.
pub(crate) async fn probe_host_ram_pre_guard_snapshot(
) -> Result<MemoryBudgetSnapshot, BudgetUnavailable> {
    let raw_avail_bytes = HostRamBudget::available_physical()
        .probe_available_bytes()
        .await?;
    #[cfg(target_os = "macos")]
    let avail_bytes = mlx_memory_cap_gb()
        .map(|cap_gb| raw_avail_bytes.min(gib_to_bytes_rounded(cap_gb)))
        .unwrap_or(raw_avail_bytes);
    #[cfg(not(target_os = "macos"))]
    let avail_bytes = raw_avail_bytes;
    Ok(MemoryBudgetSnapshot::single_domain(
        DomainBudget::new(BudgetDomain::HostRam, avail_bytes, 0, 0, 0),
        MemoryCacheState::Cold,
    ))
}

/// Parse a Windows `Win32_OperatingSystem` KiB output (`FreePhysicalMemory` or
/// `TotalVisibleMemorySize`) into bytes. Returns `None` on empty, zero, non-numeric, or
/// overflowing input.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn parse_windows_kib_output(text: &str) -> Option<u64> {
    text.trim()
        .parse::<u64>()
        .ok()
        .filter(|&kib| kib > 0)
        .and_then(|kib| kib.checked_mul(1024))
}

/// Probe the co-located host's total physical host-RAM capacity for API submit-time checks on
/// [`BudgetDomain::HostRam`] jobs (`SW-7423`, `D9 a`, `E4`).
pub fn probe_local_host_ram_total_capacity(
) -> Result<sceneworks_core::admission::HostCapacity, BudgetUnavailable> {
    #[cfg(target_os = "macos")]
    {
        let total_bytes = probe_mlx_total_unified_bytes()?;
        Ok(sceneworks_core::admission::HostCapacity::new(
            BudgetDomain::HostRam,
            total_bytes,
            0,
        ))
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
        Ok(sceneworks_core::admission::HostCapacity::new(
            BudgetDomain::HostRam,
            total_bytes,
            0,
        ))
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
        Ok(sceneworks_core::admission::HostCapacity::new(
            BudgetDomain::HostRam,
            total_bytes,
            0,
        ))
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

/// Metal recommended working-set ceiling in bytes on macOS (`None` if zero or unavailable).
#[cfg(target_os = "macos")]
pub(crate) fn mlx_working_set_ceiling_bytes() -> Option<u64> {
    Some(crate::generator_cache::device_wired_ceiling_bytes() as u64).filter(|&bytes| bytes > 0)
}

/// Live MLX request budget via [`MlxBackendBudget::live_request`].
#[cfg(target_os = "macos")]
pub(crate) fn probe_mlx_live_request_budget(
    engine_id: &str,
) -> WorkerResult<gen_core::MemoryBudget> {
    let refusal_err = || {
        super::refusal_to_worker_error(
            sceneworks_core::admission::AdmissionRefusal::probe_unavailable(
                engine_id,
                AdmissionPhase::Run,
                BudgetDomain::UnifiedMemory,
                Vec::new(),
                Vec::new(),
                "MLX unified-memory budget is unavailable",
            )
            .with_message(
                "MLX unified-memory budget is unavailable; refusing an unbounded request",
            ),
        )
    };
    let snapshot = MlxBackendBudget::live_request(MemoryCacheState::Cold)
        .probe(AdmissionPhase::Run, engine_id)
        .map_err(|_| refusal_err())?;
    snapshot
        .domain(BudgetDomain::UnifiedMemory)
        .map(DomainBudget::to_gen_core_budget)
        .ok_or_else(refusal_err)
}

/// Cold MLX tier-probe budget via [`MlxBackendBudget::tier_probe`] on the serialized generator
/// cache worker thread.
#[cfg(target_os = "macos")]
pub(crate) async fn probe_mlx_tier_budget(
    engine_id: &'static str,
) -> WorkerResult<gen_core::MemoryBudget> {
    crate::generator_cache::mlx_tier_budget(engine_id).await
}

/// Cold MLX tier-probe budget evaluated synchronously inside the serialized generator cache worker.
#[cfg(target_os = "macos")]
pub(crate) fn probe_mlx_tier_budget_sync(engine_id: &str) -> WorkerResult<gen_core::MemoryBudget> {
    let refusal_err = || {
        super::refusal_to_worker_error(
            sceneworks_core::admission::AdmissionRefusal::probe_unavailable(
                engine_id,
                AdmissionPhase::Plan,
                BudgetDomain::UnifiedMemory,
                Vec::new(),
                Vec::new(),
                "MLX unified-memory budget is unavailable",
            )
            .with_message(
                "MLX unified-memory budget is unavailable; refusing an unbounded request",
            ),
        )
    };
    let snapshot = MlxBackendBudget::tier_probe()
        .probe(AdmissionPhase::Plan, engine_id)
        .map_err(|_| refusal_err())?;
    snapshot
        .domain(BudgetDomain::UnifiedMemory)
        .map(DomainBudget::to_gen_core_budget)
        .ok_or_else(refusal_err)
}

/// MLX working-set capacity in GiB for YuE admission (honors `SCENEWORKS_MLX_MEMORY_CAP_GB`).
#[cfg(target_os = "macos")]
pub(crate) fn probe_mlx_working_set_gb(use_metal_ceiling: bool) -> Result<f64, BudgetUnavailable> {
    let ceiling = use_metal_ceiling
        .then(mlx_working_set_ceiling_bytes)
        .flatten()
        .map(bytes_to_gib);
    crate::fit_gate::working_set_capacity_gb(
        ceiling,
        || raw_unified_memory_gib().map(crate::fit_gate::unified_available_gb),
        mlx_memory_cap_gb(),
    )
    .ok_or_else(|| {
        BudgetUnavailable::new(
            BudgetDomain::UnifiedMemory,
            "mlx_working_set_unavailable",
            "MLX working-set capacity could not be probed",
        )
        .with_source("metal:recommendedMaxWorkingSetSize")
    })
}

/// MLX working-set byte snapshot `(capacity_bytes, active_bytes, cached_bytes)` for YuE2.
#[cfg(target_os = "macos")]
pub(crate) fn probe_mlx_working_set_components(
    cached_generator_bytes: u64,
) -> Result<DomainBudget, BudgetUnavailable> {
    let snapshot = MlxBackendBudget::metal_working_set(cached_generator_bytes)
        .probe(AdmissionPhase::Plan, "yue2")?;
    snapshot
        .domain(BudgetDomain::UnifiedMemory)
        .copied()
        .ok_or_else(|| {
            BudgetUnavailable::new(
                BudgetDomain::UnifiedMemory,
                "mlx_working_set_unavailable",
                "MLX working-set snapshot missing UnifiedMemory domain",
            )
            .with_source("metal:recommendedMaxWorkingSetSize")
        })
}

/// Async Candle/CUDA VRAM budget using [`CandleProbeMode::CachedNvidiaSmiPreflight`] with
/// `SCENEWORKS_CUDA_VRAM_CAP_GB` applied exactly once.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn probe_candle_vram_budget(
    gpu_id: &str,
) -> Result<VramBudget, BudgetUnavailable> {
    let raw = crate::gpu::nvidia_vram_budget_gb(gpu_id).await;
    resolve_emulated_vram_budget(
        raw,
        cuda_vram_cap_gb(),
        CandleProbeMode::CachedNvidiaSmiPreflight,
        gpu_id,
    )
}

#[cfg(not(all(not(target_os = "macos"), feature = "backend-candle")))]
pub(crate) async fn probe_candle_vram_budget(
    gpu_id: &str,
) -> Result<VramBudget, BudgetUnavailable> {
    resolve_emulated_vram_budget(
        None,
        cuda_vram_cap_gb(),
        CandleProbeMode::CachedNvidiaSmiPreflight,
        gpu_id,
    )
}

/// Async fresh post-eviction Candle/CUDA VRAM budget bypassing the 1-second `nvidia-smi`
/// heartbeat cache, with `SCENEWORKS_CUDA_VRAM_CAP_GB` applied once (`SW-7060`).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn probe_candle_vram_budget_fresh(
    gpu_id: &str,
) -> Result<VramBudget, BudgetUnavailable> {
    let raw = crate::gpu::nvidia_vram_budget_gb_fresh(gpu_id).await;
    resolve_emulated_vram_budget(
        raw,
        cuda_vram_cap_gb(),
        CandleProbeMode::FreshBlockingNvidiaSmi,
        gpu_id,
    )
}

#[cfg(all(not(all(not(target_os = "macos"), feature = "backend-candle")), test))]
pub(crate) async fn probe_candle_vram_budget_fresh(
    gpu_id: &str,
) -> Result<VramBudget, BudgetUnavailable> {
    resolve_emulated_vram_budget(
        None,
        cuda_vram_cap_gb(),
        CandleProbeMode::FreshBlockingNvidiaSmi,
        gpu_id,
    )
}

/// Blocking fresh post-eviction Candle/CUDA VRAM budget using
/// [`CandleProbeMode::FreshBlockingNvidiaSmi`] (bypasses the 1-second heartbeat cache).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn probe_candle_vram_fresh_blocking(
    gpu_id: &str,
) -> Result<VramBudget, BudgetUnavailable> {
    let raw = crate::gpu::nvidia_vram_budget_gb_fresh_blocking(gpu_id);
    resolve_emulated_vram_budget(
        raw,
        cuda_vram_cap_gb(),
        CandleProbeMode::FreshBlockingNvidiaSmi,
        gpu_id,
    )
}

#[cfg(not(all(not(target_os = "macos"), feature = "backend-candle")))]
pub(crate) fn probe_candle_vram_fresh_blocking(
    gpu_id: &str,
) -> Result<VramBudget, BudgetUnavailable> {
    resolve_emulated_vram_budget(
        None,
        cuda_vram_cap_gb(),
        CandleProbeMode::FreshBlockingNvidiaSmi,
        gpu_id,
    )
}

/// Async Candle/CUDA VRAM budget with this process's reclaimable pool folded in (for cached video
/// routes that evict the single-slot generator cache before loading).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn probe_candle_vram_with_reclaimable(
    gpu_id: &str,
) -> Result<VramBudget, BudgetUnavailable> {
    let budget = probe_candle_vram_budget(gpu_id).await?;
    Ok(crate::fit_gate::with_reclaimable(
        budget,
        reclaimable_pool_gb(gpu_id),
    ))
}

/// Direct `cuMemGetInfo_v2` probe (`CandleProbeMode::LiveCudaDriverMemGetInfo`).
///
/// MUST only be called on the dedicated cache OS thread while a CUDA primary context is bound
/// (`ADM-8`).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle", not(test)))]
pub(crate) fn probe_cuda_driver_mem_get_info() -> Result<(u64, u64), BudgetUnavailable> {
    runtime_cuda::media::candle_core::cuda::cudarc::driver::result::mem_get_info()
        .map(|(free, total)| (free as u64, total as u64))
        .map_err(|error| {
            BudgetUnavailable::new(
                BudgetDomain::DeviceVram,
                "cuda_driver_mem_get_info_failed",
                format!("cuMemGetInfo_v2 failed: {error}"),
            )
            .with_source("cudarc:cuMemGetInfo_v2")
        })
}

#[cfg(not(all(not(target_os = "macos"), feature = "backend-candle", not(test))))]
pub(crate) fn probe_cuda_driver_mem_get_info() -> Result<(u64, u64), BudgetUnavailable> {
    Err(BudgetUnavailable::new(
        BudgetDomain::DeviceVram,
        "cuda_driver_mem_get_info_unavailable",
        "cuMemGetInfo_v2 live driver probe is unavailable in this build configuration",
    )
    .with_source("cudarc:cuMemGetInfo_v2"))
}

/// In-context adapter-reconfiguration budget for `generator_cache`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn probe_adapter_reconfiguration_budget(
    engine_id: &str,
) -> WorkerResult<gen_core::MemoryBudget> {
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle", not(test)))]
    {
        let _ = engine_id;
        let (free, total) = probe_cuda_driver_mem_get_info().map_err(|error| {
            crate::WorkerError::Engine(format!(
                "CUDA VRAM snapshot around generator load failed: {error}"
            ))
        })?;
        let raw = VramBudget {
            free_gb: bytes_to_gib(free),
            total_gb: bytes_to_gib(total),
        };
        let capped = apply_vram_cap(Some(raw), cuda_vram_cap_gb())
            .expect("a live budget stays present under optional cap");
        Ok(gen_core::MemoryBudget {
            total_bytes: (capped.total_gb * BYTES_PER_GIB) as u64,
            committed_bytes: ((capped.total_gb - capped.free_gb).max(0.0) * BYTES_PER_GIB) as u64,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: (crate::fit_gate::DEDICATED_VRAM_ALLOCATOR_SLACK_GB
                * BYTES_PER_GIB) as u64,
        })
    }
    #[cfg(all(target_os = "macos", not(test)))]
    {
        probe_mlx_live_request_budget(engine_id)
    }
    #[cfg(any(test, not(native_lane)))]
    {
        let _ = engine_id;
        Ok(gen_core::MemoryBudget {
            total_bytes: u64::MAX,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        })
    }
}

/// Live video runtime memory budget for `video_admission::live_video_runtime_state`.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn probe_video_runtime_memory_budget(
    engine_id: &str,
    cache_state: MemoryCacheState,
    provider_resident_bytes: u64,
    retained_weight_bytes: Option<u64>,
) -> WorkerResult<Option<gen_core::MemoryBudget>> {
    #[cfg(target_os = "macos")]
    {
        let _ = (cache_state, provider_resident_bytes, retained_weight_bytes);
        Ok(Some(probe_mlx_live_request_budget(engine_id)?))
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle", not(test)))]
    {
        let snapshot = CandleBackendBudget::live_driver("0")
            .with_cache_state(cache_state)
            .with_provider_resident_bytes(provider_resident_bytes)
            .with_retained_weight_bytes(retained_weight_bytes)
            .with_reserve_gb(crate::fit_gate::DEDICATED_VRAM_ALLOCATOR_SLACK_GB)
            .probe(AdmissionPhase::Run, engine_id);
        match snapshot {
            Ok(snapshot) => Ok(snapshot
                .domain(BudgetDomain::DeviceVram)
                .map(DomainBudget::to_gen_core_budget)),
            Err(error) if error.reason_code == "invalid_driver_vram_reading" => Ok(None),
            Err(error) => Err(crate::WorkerError::Engine(format!(
                "CUDA VRAM snapshot failed: {error}"
            ))),
        }
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle", test))]
    {
        let _ = (
            engine_id,
            cache_state,
            provider_resident_bytes,
            retained_weight_bytes,
        );
        const TEST_TOTAL_BYTES: u64 = 24 * BYTES_PER_GIB_U64;
        let reserve_bytes = gib_to_bytes_ceil(crate::fit_gate::DEDICATED_VRAM_ALLOCATOR_SLACK_GB);
        Ok(candle_driver_snapshot_from_total_free(
            TEST_TOTAL_BYTES,
            TEST_TOTAL_BYTES,
            None,
            None,
            0,
            reserve_bytes,
            cache_state,
        )
        .ok()
        .and_then(|s| s.domain(BudgetDomain::DeviceVram).copied())
        .map(|d| d.to_gen_core_budget()))
    }
    #[cfg(not(native_lane))]
    {
        let _ = (
            engine_id,
            cache_state,
            provider_resident_bytes,
            retained_weight_bytes,
        );
        Ok(None)
    }
}

/// Live MOSS-Image device/unified budget (fail-closed on probe unavailable for both MLX & Candle).
#[cfg(native_lane)]
pub(crate) fn probe_moss_live_budget(gpu_id: &str) -> WorkerResult<gen_core::MemoryBudget> {
    #[cfg(target_os = "macos")]
    {
        let _ = gpu_id;
        probe_mlx_live_request_budget("moss_image_sft")
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        let budget = probe_candle_vram_fresh_blocking(gpu_id).map_err(|_| {
            super::refusal_to_worker_error(
                sceneworks_core::admission::AdmissionRefusal::probe_unavailable(
                    "moss_image_sft",
                    AdmissionPhase::Run,
                    BudgetDomain::DeviceVram,
                    Vec::new(),
                    Vec::new(),
                    "MOSS-Image device memory budget unavailable",
                )
                .with_message(
                    "MOSS-Image device memory budget unavailable; refusing an unbounded load",
                ),
            )
        })?;
        let bytes = |n: f64| (n * BYTES_PER_GIB).max(0.0) as u64;
        Ok(gen_core::MemoryBudget {
            total_bytes: bytes(budget.total_gb),
            committed_bytes: bytes((budget.total_gb - budget.free_gb).max(0.0)),
            reclaimable_bytes: 0,
            reserved_headroom_bytes: bytes(crate::fit_gate::DEDICATED_VRAM_ALLOCATOR_SLACK_GB),
        })
    }
}

/// Active native lane's total capacity (GiB) honoring emulation caps.
#[cfg(native_lane)]
pub(crate) async fn probe_lane_total_gb(gpu_id: &str) -> Result<f64, BudgetUnavailable> {
    #[cfg(target_os = "macos")]
    {
        let _ = gpu_id;
        probe_mlx_total_unified_gib()
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        probe_candle_vram_budget(gpu_id)
            .await
            .map(|budget| budget.total_gb)
    }
}

/// Active native lane's reserve-adjusted available capacity (GiB) honoring emulation caps.
#[cfg(native_lane)]
pub(crate) async fn probe_lane_available_gb(gpu_id: &str) -> Result<f64, BudgetUnavailable> {
    #[cfg(target_os = "macos")]
    {
        let _ = gpu_id;
        probe_mlx_total_unified_gib().map(crate::fit_gate::unified_available_gb)
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        probe_candle_vram_budget(gpu_id)
            .await
            .map(|budget| budget.free_gb - crate::fit_gate::dedicated_vram_reserve().gb)
    }
}

/// Async discrete host-RAM availability probe (`MemAvailable` on Linux, `FreePhysicalMemory` on
/// Windows). Returns `None` when unavailable (matching legacy fail-open host RAM callers).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn probe_host_available_bytes() -> Option<u64> {
    HostRamBudget::available_physical()
        .probe_available_bytes()
        .await
        .ok()
}

/// Async macOS available unified memory bytes (`vm_stat` + `hw.memsize`) via [`HostRamBudget`].
#[cfg(target_os = "macos")]
pub(crate) async fn probe_macos_available_unified_bytes() -> Option<u64> {
    HostRamBudget::available_physical()
        .probe_available_bytes()
        .await
        .ok()
}

/// Async Windows commit-bounded host memory probe (`AvailableBytes` bounded by `CommitLimit -
/// CommittedBytes`) via [`HostRamBudget::windows_commit_bounded`].
#[cfg(all(windows, feature = "backend-candle"))]
pub(crate) async fn probe_windows_commit_bounded_host_bytes() -> Option<u64> {
    HostRamBudget::windows_commit_bounded()
        .probe_available_bytes()
        .await
        .ok()
}
