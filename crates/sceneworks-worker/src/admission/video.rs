//! Unified video admission decisions through [`AdmissionPipeline`](sceneworks_core::admission::AdmissionPipeline) (`SW-7054` / `APP-4`).
//!
//! Covers:
//! - Video Plan-phase preflights (`vram_gate/video.rs`, `mlx_fit_gate/video.rs`): Mochi (MLX &
//!   Candle), Wan measured & weights-floor, SCAIL-2, and MiniMax-H3.
//! - Video Run-phase & Veda sparse workspace admission (`video_admission.rs`).
//! - Video host-RAM admission (`admit_video_host_bytes`, `admit_h3_host_bytes`).
//! - SCAIL-2 plural-reference dual-domain admission (`video_admission/scail2.rs`).
//!
//! Pure analytical/contract pricers remain in `video_admission` and `fit_gate`; every admit/refuse
//! decision and typed [`AdmissionRefusal`](sceneworks_core::admission::AdmissionRefusal) flows through [`AdmissionPipeline`](sceneworks_core::admission::AdmissionPipeline) with the canonical
//! [`route_admission_profile`](sceneworks_core::admission::route_admission_profile) (`ADM-1`, `ADM-2`, `ADM-4`, `ADM-7`, `ADM-8`).

use gen_core::{MemoryCacheState, MemoryStrategy};
use sceneworks_core::admission::{
    AdmissionDecision, AdmissionPhase, AdmissionRouteFamily, BudgetDomain, BudgetUnavailable,
    ComputedMinimum, DomainBudget, EvidenceBasis, LegacyRefusalVerdict, MarginPolicy,
    MemoryBudgetSnapshot, MinimumJobKind, MinimumLookupContext, MinimumProvider,
    MinimumReserveRule, MinimumResolution, PreGuardRefusalEligibility, RefusalRuleContext,
    RefusalRuleProvider, VideoMinimumProvider, VideoMinimumQuery,
};
use sceneworks_core::contracts::{JobType, JsonObject};
use sceneworks_core::memory_anchor::{packaged_memory_anchors, AnchorBackend, MemoryAnchorStore};
use sceneworks_core::memory_calibration::{Ltx25Decoder, Ltx25TransformerVariant};

use super::budget::{candle_vram_reserve_bytes, gib_to_bytes_rounded, mlx_unified_reserve_bytes};
use super::image::SnapshotBackendBudget;
use super::{admit_dual_domain_bytes, admit_single_stage_bytes, gib_pair_to_exact_bytes};

/// Admit a single-domain GiB-priced video Plan check (Mochi MLX/Candle, Wan measured/weights-floor,
/// SCAIL-2 fail-closed, MiniMax-H3 fixture) through [`AdmissionPipeline`](sceneworks_core::admission::AdmissionPipeline).
#[allow(clippy::too_many_arguments)]
pub fn admit_video_plan_gib(
    family: AdmissionRouteFamily,
    route_id: &str,
    backend: &'static str,
    tier: &str,
    stage_id: &str,
    domain: BudgetDomain,
    needed_gb: Option<f64>,
    available_gb: Option<f64>,
    evidence_basis: EvidenceBasis,
) -> AdmissionDecision {
    let (needed_bytes, probe) = match (needed_gb, available_gb) {
        (Some(needed), Some(avail)) => {
            let (need_b, avail_b) = gib_pair_to_exact_bytes(needed, avail);
            (
                Some(need_b),
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, avail_b, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
            )
        }
        (Some(needed), None) => (
            Some(gib_to_bytes_rounded(needed)),
            Err(BudgetUnavailable::new(
                domain,
                "video_budget_unavailable",
                format!("{route_id} {backend} memory budget is unavailable"),
            )),
        ),
        (None, Some(avail)) => {
            let avail_b = gib_to_bytes_rounded(avail);
            (
                None,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, avail_b, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
            )
        }
        (None, None) => (
            None,
            Err(BudgetUnavailable::new(
                domain,
                "video_budget_unavailable",
                format!("{route_id} {backend} memory budget is unavailable"),
            )),
        ),
    };
    let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
    admit_single_stage_bytes(
        family,
        AdmissionPhase::Plan,
        route_id,
        backend,
        tier,
        stage_id,
        domain,
        needed_bytes,
        evidence_basis,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Admit a fail-closed video host-RAM requirement (`admit_video_host_bytes`,
/// `admit_h3_host_bytes`) through [`AdmissionPipeline`](sceneworks_core::admission::AdmissionPipeline) (`AdmissionRouteFamily::VideoFailClosed`,
/// `BudgetDomain::HostRam`).
pub fn admit_video_host_ram(
    route_id: &str,
    stage_id: &str,
    needed_bytes: u64,
    available_bytes: Option<u64>,
) -> AdmissionDecision {
    let probe = match available_bytes {
        Some(available) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::HostRam, available, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        None => Err(BudgetUnavailable::new(
            BudgetDomain::HostRam,
            "host_ram_probe_unavailable",
            format!("{route_id} host RAM could not be verified"),
        )),
    };
    let budget = SnapshotBackendBudget::single("candle", probe, 0, MarginPolicy::ZERO);
    admit_single_stage_bytes(
        AdmissionRouteFamily::VideoFailClosed,
        AdmissionPhase::Plan,
        route_id,
        "candle",
        "host",
        stage_id,
        BudgetDomain::HostRam,
        Some(needed_bytes),
        EvidenceBasis::Floor,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Admit a MiniMax-H3 Veda sparse workspace Run-phase check through [`AdmissionPipeline`](sceneworks_core::admission::AdmissionPipeline)
/// (`AdmissionRouteFamily::VideoFailClosed`).
pub fn admit_veda_workspace_bytes(
    backend: &'static str,
    domain: BudgetDomain,
    route_id: &str,
    needed_bytes: u64,
    available_bytes: Option<u64>,
) -> AdmissionDecision {
    let probe = match available_bytes {
        Some(available) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(domain, available, 0, 0, 0),
            MemoryCacheState::Warm,
        )),
        None => Err(BudgetUnavailable::new(
            domain,
            "veda_budget_unavailable",
            "Veda admission could not read the live device/unified memory budget",
        )),
    };
    let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
    admit_single_stage_bytes(
        AdmissionRouteFamily::VideoFailClosed,
        AdmissionPhase::Run,
        route_id,
        backend,
        "sparse",
        "veda_workspace",
        domain,
        Some(needed_bytes),
        EvidenceBasis::Floor,
        MemoryStrategy::StagedResidency,
        &budget,
    )
}

/// Admit SCAIL-2 plural-reference dual-domain (accelerator + physical host RAM) demand through
/// [`AdmissionPipeline`](sceneworks_core::admission::AdmissionPipeline) (`AdmissionRouteFamily::VideoScail2Plural`).
///
/// Both domains fail closed on unavailable probes (`ADM-8`) and are checked independently without
/// merging pools (`E2` / `MEM-3`).
pub fn admit_video_scail2_plural(
    backend: &'static str,
    device_domain: BudgetDomain,
    route_id: &str,
    accelerator_needed_bytes: u64,
    host_needed_bytes: u64,
    accelerator_available_bytes: Option<u64>,
    host_available_bytes: Option<u64>,
) -> AdmissionDecision {
    let Some(accel) = accelerator_available_bytes else {
        let budget = SnapshotBackendBudget::single(
            backend,
            Err(BudgetUnavailable::new(
                device_domain,
                "scail2_plural_accelerator_unavailable",
                format!(
                    "SCAIL-2 plural fit requires {accelerator_needed_bytes} accelerator bytes; available capacity could not be verified"
                ),
            )),
            0,
            MarginPolicy::ZERO,
        );
        return admit_single_stage_bytes(
            AdmissionRouteFamily::VideoScail2Plural,
            AdmissionPhase::Run,
            route_id,
            backend,
            "plural",
            "scail2_plural_accelerator",
            device_domain,
            Some(accelerator_needed_bytes),
            EvidenceBasis::Measured,
            MemoryStrategy::Resident,
            &budget,
        );
    };
    let Some(host) = host_available_bytes else {
        let budget = SnapshotBackendBudget::single(
            backend,
            Err(BudgetUnavailable::new(
                BudgetDomain::HostRam,
                "scail2_plural_host_unavailable",
                format!(
                    "SCAIL-2 plural fit requires {host_needed_bytes} physical host bytes; available capacity could not be verified"
                ),
            )),
            0,
            MarginPolicy::ZERO,
        );
        return admit_single_stage_bytes(
            AdmissionRouteFamily::VideoScail2Plural,
            AdmissionPhase::Run,
            route_id,
            backend,
            "plural",
            "scail2_plural_host",
            BudgetDomain::HostRam,
            Some(host_needed_bytes),
            EvidenceBasis::Measured,
            MemoryStrategy::Resident,
            &budget,
        );
    };
    let snapshot = MemoryBudgetSnapshot::single_domain(
        DomainBudget::new(device_domain, accel, 0, 0, 0),
        MemoryCacheState::Warm,
    )
    .with_domain(DomainBudget::new(BudgetDomain::HostRam, host, 0, 0, 0));
    let budget = SnapshotBackendBudget::single(backend, Ok(snapshot), 0, MarginPolicy::ZERO);
    admit_dual_domain_bytes(
        AdmissionRouteFamily::VideoScail2Plural,
        AdmissionPhase::Run,
        route_id,
        backend,
        "plural",
        "scail2_plural_fit",
        device_domain,
        accelerator_needed_bytes,
        host_needed_bytes,
        EvidenceBasis::Measured,
        &budget,
    )
}

/// Record a Run-phase video admission decision (admit or fail-closed refusal) through
/// [`AdmissionPipeline`](sceneworks_core::admission::AdmissionPipeline) so video Run refusals are typed [`AdmissionRefusal`](sceneworks_core::admission::AdmissionRefusal)s (`ADM-1`, `ADM-4`).
#[allow(clippy::too_many_arguments)]
pub fn admit_video_run_decision(
    family: AdmissionRouteFamily,
    route_id: &str,
    backend: &'static str,
    tier: &str,
    domain: BudgetDomain,
    needed_bytes: Option<u64>,
    available_bytes: Option<u64>,
    evidence_basis: EvidenceBasis,
    strategy: MemoryStrategy,
) -> AdmissionDecision {
    let probe = match available_bytes {
        Some(avail) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(domain, avail, 0, 0, 0),
            MemoryCacheState::Warm,
        )),
        None => Err(BudgetUnavailable::new(
            domain,
            "video_run_budget_unavailable",
            format!("{route_id} live {backend} memory budget is unavailable"),
        )),
    };
    let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
    admit_single_stage_bytes(
        family,
        AdmissionPhase::Run,
        route_id,
        backend,
        tier,
        "video_run",
        domain,
        needed_bytes,
        evidence_basis,
        strategy,
        &budget,
    )
}

// ---------------------------------------------------------------------------------------------
// Pre-guard refusal-rule providers & D4 minimum-coverage helpers (SW-7420 / MMA-4)
// ---------------------------------------------------------------------------------------------

/// Deferred-to-lane refusal-rule provider for all video jobs (`SW-7420` / `MMA-4`, `D8`,
/// `D12`, `E3`).
///
/// Every video lane's legacy refusal rule reads on-disk weights (Mochi, Candle Wan, VACE-Fun,
/// ComfyUI Wan) or the loaded generator + post-load snapshot (Wan, LTX, H3, SCAIL-2),
/// or has no memory refusal at all (video upscale). Pre-guard therefore emits a claim-time warning
/// below the minimum and defers refusal to today's exact decision point.
pub struct VideoDeferredRefusalRuleProvider;

impl RefusalRuleProvider for VideoDeferredRefusalRuleProvider {
    fn lane_id(&self) -> &'static str {
        "video_deferred"
    }

    fn eligibility(
        &self,
        job_type: &JobType,
        _payload: &JsonObject,
    ) -> Option<PreGuardRefusalEligibility> {
        if !matches!(
            job_type,
            JobType::VideoGenerate
                | JobType::VideoExtend
                | JobType::VideoBridge
                | JobType::VideoUpscale
        ) {
            return None;
        }
        Some(PreGuardRefusalEligibility::DeferredToLane)
    }

    fn evaluate_refusal(&self, _ctx: &RefusalRuleContext<'_>) -> LegacyRefusalVerdict {
        LegacyRefusalVerdict::Allow
    }
}

/// Resolve a video cell's [`ComputedMinimum`] directly from `store` for pre-load D4 checks
/// (`SW-7420`, `D4`, `E5`). Returns `None` when no anchor-backed minimum exists.
#[allow(clippy::too_many_arguments)]
pub fn compute_video_minimum_from_store(
    store: Option<&MemoryAnchorStore>,
    model_id: &str,
    backend: &'static str,
    tier: &str,
    width: u32,
    height: u32,
    frames: u32,
    mode: &str,
    transformer_variant: Option<Ltx25TransformerVariant>,
    decoder: Option<Ltx25Decoder>,
    overlay_bytes: u64,
    exact_replay_pinned: bool,
) -> Option<ComputedMinimum> {
    let store = store?;
    let (anchor_backend, domain) = if backend == "mlx" {
        (AnchorBackend::Mlx, BudgetDomain::UnifiedMemory)
    } else {
        (AnchorBackend::Candle, BudgetDomain::DeviceVram)
    };
    let query = VideoMinimumQuery {
        model_id,
        backend: anchor_backend,
        tier,
        width,
        height,
        frames,
        mode,
        transformer_variant,
        decoder,
        overlay_bytes,
    };
    let resolved = sceneworks_core::admission::resolve_video_minimum_from_store(store, &query)?;
    Some(ComputedMinimum {
        job_kind: MinimumJobKind::Video,
        model_id: model_id.to_owned(),
        tier: tier.to_owned(),
        backend: backend.to_owned(),
        domain,
        minimum_bytes: resolved.minimum_bytes,
        basis: resolved.basis,
        source_anchor_id: Some(resolved.source_anchor_id),
        reserve_rule: MinimumReserveRule::BackendDefault,
        exact_replay_pinned,
        unpriced_overlay: false,

        optimized_strategy: MemoryStrategy::Resident,
        optimized_parameters: gen_core::MemoryStrategyParameters::default(),
    })
}

/// Resolve a video request's [`ComputedMinimum`] from the packaged anchor store (`SW-7420`, `D4`).
#[cfg_attr(not(native_lane), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub fn compute_video_minimum_for_request(
    model_id: &str,
    backend: &'static str,
    tier: &str,
    width: u32,
    height: u32,
    frames: u32,
    mode: &str,
    transformer_variant: Option<Ltx25TransformerVariant>,
    decoder: Option<Ltx25Decoder>,
    overlay_bytes: u64,
    exact_replay_pinned: bool,
) -> Option<ComputedMinimum> {
    compute_video_minimum_from_store(
        packaged_memory_anchors(),
        model_id,
        backend,
        tier,
        width,
        height,
        frames,
        mode,
        transformer_variant,
        decoder,
        overlay_bytes,
        exact_replay_pinned,
    )
}

/// Resolve a video job payload's [`ComputedMinimum`] from the packaged anchor store (`SW-7420`).
#[cfg_attr(
    any(target_os = "macos", not(feature = "backend-candle")),
    allow(dead_code)
)]
pub fn compute_video_minimum_for_payload(
    job_type: &JobType,
    payload: &JsonObject,
    backend: &'static str,
) -> Option<ComputedMinimum> {
    let ctx = MinimumLookupContext::new(job_type, payload, backend, packaged_memory_anchors());
    match VideoMinimumProvider.compute_minimum(&ctx)? {
        MinimumResolution::Resolved(min) => Some(min),
        MinimumResolution::None { .. } => None,
    }
}

/// Whether `budget` covers `minimum` on the Candle/CUDA lane (`SW-7420`, `D4`, `E5`).
///
/// Only anchor-backed minimums (`Measured` / `AnchorDerived`) supersede legacy pre-load refusals:
/// a pre-campaign `Floor` never suppresses an
/// over-envelope refusal, and exact-replay-pinned requests (`E5`) keep today's refusal behavior.
/// Live budget applies SW-F352's dedicated-VRAM allocator slack (`candle_vram_reserve_bytes`)
/// consistently with pre-guard admission.
#[cfg_attr(
    any(target_os = "macos", not(feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn video_minimum_covers_candle_budget(
    minimum: Option<&ComputedMinimum>,
    budget: Option<crate::fit_gate::VramBudget>,
) -> bool {
    let (Some(min), Some(budget)) = (minimum, budget) else {
        return false;
    };
    if min.basis == EvidenceBasis::Floor || min.exact_replay_pinned {
        return false;
    }
    let reserve_bytes = min
        .reserve_rule
        .resolve_reserve_bytes(candle_vram_reserve_bytes());
    let live_budget_bytes = gib_to_bytes_rounded(budget.free_gb).saturating_sub(reserve_bytes);
    live_budget_bytes >= min.minimum_bytes
}

/// Whether `budget` covers `minimum` on the MLX unified-memory lane (`SW-7420`, `D4`, `E5`).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn video_minimum_covers_mlx_budget(
    minimum: Option<&ComputedMinimum>,
    budget: Option<crate::mlx_fit_gate::MlxMemoryBudget>,
) -> bool {
    let (Some(min), Some(budget)) = (minimum, budget) else {
        return false;
    };
    if min.basis == EvidenceBasis::Floor || min.exact_replay_pinned {
        return false;
    }
    let default_reserve = mlx_unified_reserve_bytes(budget.total_gb);
    let reserve_bytes = min.reserve_rule.resolve_reserve_bytes(default_reserve);
    let live_budget_bytes = gib_to_bytes_rounded(budget.total_gb).saturating_sub(reserve_bytes);
    live_budget_bytes >= min.minimum_bytes
}
