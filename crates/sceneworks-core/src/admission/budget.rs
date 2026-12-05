use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use super::AdmissionPhase;

/// Physical memory budget domain (`MEM-3`, §3.9).
///
/// Re-exported directly from [`gen_core::MemoryBudgetDomain`] so core pricing, worker admission,
/// and provider live-set plans share one canonical enum without drift.
pub use gen_core::MemoryBudgetDomain as BudgetDomain;

/// Byte-denominated capacity snapshot for a single [`BudgetDomain`].
///
/// Admission requires only the job's real estimate free plus `reserve_bytes`; it never reserves
/// nearly an entire host's memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DomainBudget {
    pub domain: BudgetDomainDto,
    pub total_bytes: u64,
    pub committed_bytes: u64,
    pub reclaimable_bytes: u64,
    pub reserve_bytes: u64,
}

/// Serializable wire mirror of [`BudgetDomain`] so snapshots can be embedded in receipts/telemetry
/// while keeping `gen_core::MemoryBudgetDomain` as the runtime vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetDomainDto {
    DeviceVram,
    HostRam,
    UnifiedMemory,
}

impl From<BudgetDomain> for BudgetDomainDto {
    fn from(domain: BudgetDomain) -> Self {
        match domain {
            BudgetDomain::DeviceVram => Self::DeviceVram,
            BudgetDomain::HostRam => Self::HostRam,
            BudgetDomain::UnifiedMemory => Self::UnifiedMemory,
        }
    }
}

impl From<BudgetDomainDto> for BudgetDomain {
    fn from(dto: BudgetDomainDto) -> Self {
        match dto {
            BudgetDomainDto::DeviceVram => Self::DeviceVram,
            BudgetDomainDto::HostRam => Self::HostRam,
            BudgetDomainDto::UnifiedMemory => Self::UnifiedMemory,
        }
    }
}

impl DomainBudget {
    pub fn new(
        domain: BudgetDomain,
        total_bytes: u64,
        committed_bytes: u64,
        reclaimable_bytes: u64,
        reserve_bytes: u64,
    ) -> Self {
        Self {
            domain: domain.into(),
            total_bytes,
            committed_bytes,
            reclaimable_bytes,
            reserve_bytes,
        }
    }

    pub fn from_gen_core(domain: BudgetDomain, budget: gen_core::MemoryBudget) -> Self {
        Self::new(
            domain,
            budget.total_bytes,
            budget.committed_bytes,
            budget.reclaimable_bytes,
            budget.reserved_headroom_bytes,
        )
    }

    pub fn domain_kind(&self) -> BudgetDomain {
        self.domain.into()
    }

    pub fn to_gen_core_budget(&self) -> gen_core::MemoryBudget {
        gen_core::MemoryBudget {
            total_bytes: self.total_bytes,
            committed_bytes: self.committed_bytes,
            reclaimable_bytes: self.reclaimable_bytes,
            reserved_headroom_bytes: self.reserve_bytes,
        }
    }

    /// Effective bytes available for a request's demand in this domain, using the shared
    /// [`gen_core::MemoryBudget::effective_bytes`] arithmetic.
    pub fn effective_bytes(&self) -> u64 {
        self.to_gen_core_budget().effective_bytes()
    }

    /// Exact-fit comparison (`needed_bytes <= effective_bytes()`): exact equality fits, one byte
    /// under refuses (§6.12).
    pub fn fits(&self, needed_bytes: u64) -> bool {
        self.to_gen_core_budget().fits(needed_bytes)
    }

    /// Total capacity required to accommodate `needed_bytes` given this snapshot.
    pub fn required_total_bytes(&self, needed_bytes: u64) -> u64 {
        self.to_gen_core_budget().required_total_bytes(needed_bytes)
    }

    /// Return a copy with an explicit reserve override (e.g. from [`MarginPolicy`]).
    pub fn with_reserve_bytes(mut self, reserve_bytes: u64) -> Self {
        self.reserve_bytes = reserve_bytes;
        self
    }

    /// Return a copy adding reclaimable resident bytes (capped at `committed_bytes` so reclaimable
    /// memory never invents capacity that was not first committed).
    pub fn with_additional_reclaimable(mut self, additional_bytes: u64) -> Self {
        self.reclaimable_bytes = self
            .reclaimable_bytes
            .saturating_add(additional_bytes)
            .min(self.committed_bytes);
        self
    }
}

/// Complete multi-domain memory budget snapshot taken at `Plan` or `Run` admission.
///
/// Separate budget domains (`DeviceVram`, `HostRam`, `UnifiedMemory`) are stored distinctly and
/// never silently summed or converted into one another.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryBudgetSnapshot {
    pub domains: BTreeMap<BudgetDomain, DomainBudget>,
    pub cache_state: gen_core::MemoryCacheState,
    pub reclaimable_resident_bytes: u64,
}

impl MemoryBudgetSnapshot {
    pub fn single_domain(budget: DomainBudget, cache_state: gen_core::MemoryCacheState) -> Self {
        let mut domains = BTreeMap::new();
        domains.insert(budget.domain_kind(), budget);
        Self {
            domains,
            cache_state,
            reclaimable_resident_bytes: budget.reclaimable_bytes,
        }
    }

    pub fn discrete_and_host(
        device_vram: DomainBudget,
        host_ram: DomainBudget,
        cache_state: gen_core::MemoryCacheState,
    ) -> Self {
        let mut domains = BTreeMap::new();
        domains.insert(BudgetDomain::DeviceVram, device_vram);
        domains.insert(BudgetDomain::HostRam, host_ram);
        Self {
            domains,
            cache_state,
            reclaimable_resident_bytes: device_vram.reclaimable_bytes,
        }
    }

    pub fn domain(&self, domain: BudgetDomain) -> Option<&DomainBudget> {
        self.domains.get(&domain)
    }

    pub fn with_reclaimable_resident_bytes(mut self, bytes: u64) -> Self {
        self.reclaimable_resident_bytes = bytes;
        self
    }
}

/// Typed probe failure (`ADM-8`).
///
/// A live budget probe failure returns [`BudgetUnavailable`] instead of silently coercing to zero
/// available memory or unconditionally turning into a memory refusal. Callers consult the route's
/// [`super::FailurePosture`] to decide whether to admit fail-open or refuse fail-closed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BudgetUnavailable {
    pub reason_code: String,
    pub domain: BudgetDomainDto,
    pub detail: String,
}

impl BudgetUnavailable {
    pub fn new(
        domain: BudgetDomain,
        reason_code: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            reason_code: reason_code.into(),
            domain: domain.into(),
            detail: detail.into(),
        }
    }

    pub fn domain_kind(&self) -> BudgetDomain {
        self.domain.into()
    }
}

impl fmt::Display for BudgetUnavailable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "budget probe unavailable for {} ({}): {}",
            self.domain_kind().as_key(),
            self.reason_code,
            self.detail
        )
    }
}

impl std::error::Error for BudgetUnavailable {}

/// Explicit byte-denominated reserve and estimate-margin policy per [`BudgetDomain`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MarginPolicy {
    /// Additional operational reserve bytes to retain if the probed snapshot did not already apply
    /// one.
    pub reserve_bytes: u64,
    /// Multiplicative estimate margin in basis points (`10_000` bps = 100%). Applied with integer
    /// ceiling rounding only when the candidate's evidence basis is an estimate.
    pub estimate_margin_bps: u32,
}

impl MarginPolicy {
    pub const ZERO: Self = Self {
        reserve_bytes: 0,
        estimate_margin_bps: 0,
    };

    pub const fn new(reserve_bytes: u64, estimate_margin_bps: u32) -> Self {
        Self {
            reserve_bytes,
            estimate_margin_bps,
        }
    }

    /// Widen `peak_bytes` by `estimate_margin_bps` when `is_estimate` is true, using exact integer
    /// ceiling arithmetic (`ceil(peak * bps / 10_000)`).
    pub fn apply_to_peak(&self, peak_bytes: u64, is_estimate: bool) -> u64 {
        if !is_estimate || self.estimate_margin_bps == 0 {
            return peak_bytes;
        }
        let numerator = u128::from(peak_bytes).saturating_mul(u128::from(self.estimate_margin_bps));
        let surcharge = numerator.div_ceil(10_000);
        peak_bytes.saturating_add(u64::try_from(surcharge).unwrap_or(u64::MAX))
    }
}

/// Backend-neutral live budget and reclamation interface (`ADM-1`, `ADM-8`).
///
/// Implemented by MLX unified-memory and Candle CUDA/host probes in `sceneworks-worker`, and by
/// deterministic in-memory mocks in non-inference unit tests.
pub trait BackendBudget {
    /// Stable backend identifier (e.g. `"mlx"`, `"candle"`).
    fn backend_id(&self) -> &'static str;

    /// Probe live capacity and cache residency state for `phase` (`Plan` or `Run`) on `route_id`.
    fn probe(
        &self,
        phase: AdmissionPhase,
        route_id: &str,
    ) -> Result<MemoryBudgetSnapshot, BudgetUnavailable>;

    /// Reclaimable bytes currently held by this worker for `route_id` or an evictable resident
    /// cache entry.
    fn reclaimable(&self, route_id: &str) -> u64;

    /// Operational reserve and estimate-margin policy for `domain`.
    fn margins(&self, domain: BudgetDomain) -> MarginPolicy;

    /// Attempt to evict cached state to reclaim at least `target_bytes`, returning bytes reclaimed.
    /// Default implementation is a no-op returning `Ok(0)` for read-only probes.
    fn evict_to_reclaim(&self, _target_bytes: u64) -> Result<u64, BudgetUnavailable> {
        Ok(0)
    }
}
