//! Unified audio admission decisions through [`AdmissionPipeline`] (`SW-7054` / `APP-4`).
//!
//! Covers:
//! - YuE music generation (`yue_admission.rs`) — stage-peak pricing + CUDA evict-to-reclaim credit.
//! - YuE2 music generation (`yue2_admission.rs`) — discrete `DeviceVram` + `HostRam` separate-domain
//!   checks on CUDA, `UnifiedMemory` on Metal, `HostRam` on CPU, plus lease deduction and
//!   evict-to-reclaim credit.
//! - YuE2 cover transcription & replay (`yue2_admission.rs`) — fail-closed host-pool admission.

use gen_core::{MemoryCacheState, MemoryPhase, MemoryStrategy, MemoryStrategyParameters};
use sceneworks_core::admission::{
    route_admission_profile, strategy_rung_key, AdmissionDecision, AdmissionPhase,
    AdmissionPipeline, AdmissionRefusal, AdmissionRequest, AdmissionRouteFamily, AdmittedPlan,
    BudgetDomain, BudgetUnavailable, CandidateFeature, DomainBudget, EvidenceBasis,
    EvidenceCoverage, MarginPolicy, MemoryBudgetSnapshot, PricingPlan, RouteFailurePolicy,
};

use super::budget::gib_to_bytes_rounded;
use super::image::SnapshotBackendBudget;
use super::{admit_dual_domain_bytes, admit_single_stage_bytes, gib_pair_to_exact_bytes};

/// Outcome of YuE / YuE2 stage admission, distinguishing direct fit from evict-to-reclaim fit.
#[derive(Clone, Debug)]
pub enum AudioPlanDecision {
    Admit(AdmittedPlan),
    AdmitAfterEvict(AdmittedPlan),
    Refuse(AdmissionRefusal),
}

/// Budget input for YuE music generation admission.
#[derive(Clone, Copy, Debug)]
pub enum YueBudgetInput {
    UnifiedWorkingSet {
        gb: f64,
    },
    DedicatedVram {
        free_gb: f64,
        total_gb: f64,
        reclaimable_gb: f64,
    },
}

/// Admit a YuE music generation request through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::AudioYueAndYue2`), preserving stage-peak pricing and CUDA
/// evict-to-reclaim credit (`ADM-1`, `ADM-7`, `ADM-8`).
pub fn admit_yue_plan(
    route_id: &str,
    tier: &str,
    stage_id: &str,
    floor_gb: f64,
    dedicated_reserve_gb: f64,
    budget: Option<YueBudgetInput>,
) -> AudioPlanDecision {
    let Some(budget) = budget else {
        let probe = SnapshotBackendBudget::single(
            "candle",
            Err(BudgetUnavailable::new(
                BudgetDomain::DeviceVram,
                "yue_budget_unavailable",
                "YuE memory budget is unavailable",
            )),
            0,
            MarginPolicy::ZERO,
        );
        return match admit_single_stage_bytes(
            AdmissionRouteFamily::AudioYueAndYue2,
            AdmissionPhase::Plan,
            route_id,
            "candle",
            tier,
            stage_id,
            BudgetDomain::DeviceVram,
            Some(gib_to_bytes_rounded(floor_gb)),
            EvidenceBasis::Floor,
            MemoryStrategy::StagedResidency,
            &probe,
        ) {
            AdmissionDecision::Admit(plan) => AudioPlanDecision::Admit(plan),
            AdmissionDecision::Refuse(refusal) => AudioPlanDecision::Refuse(refusal),
            AdmissionDecision::NotRouted { .. } => unreachable!("candidate is routed"),
        };
    };

    match budget {
        YueBudgetInput::UnifiedWorkingSet { gb } => {
            let (need_b, avail_b) = gib_pair_to_exact_bytes(floor_gb, gb);
            let snapshot = MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(BudgetDomain::UnifiedMemory, avail_b, 0, 0, 0),
                MemoryCacheState::Cold,
            );
            let probe = SnapshotBackendBudget::single("mlx", Ok(snapshot), 0, MarginPolicy::ZERO);
            match admit_single_stage_bytes(
                AdmissionRouteFamily::AudioYueAndYue2,
                AdmissionPhase::Plan,
                route_id,
                "mlx",
                tier,
                stage_id,
                BudgetDomain::UnifiedMemory,
                Some(need_b),
                EvidenceBasis::Floor,
                MemoryStrategy::StagedResidency,
                &probe,
            ) {
                AdmissionDecision::Admit(plan) => AudioPlanDecision::Admit(plan),
                AdmissionDecision::Refuse(refusal) => AudioPlanDecision::Refuse(refusal),
                AdmissionDecision::NotRouted { .. } => unreachable!("candidate is routed"),
            }
        }
        YueBudgetInput::DedicatedVram {
            free_gb,
            total_gb,
            reclaimable_gb,
        } => {
            let needed_gb = floor_gb + dedicated_reserve_gb;
            let (need_b, free_b) = gib_pair_to_exact_bytes(needed_gb, free_gb);
            let raw_snapshot = MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(BudgetDomain::DeviceVram, free_b, 0, 0, 0),
                MemoryCacheState::Cold,
            );
            let raw_probe =
                SnapshotBackendBudget::single("candle", Ok(raw_snapshot), 0, MarginPolicy::ZERO);
            let raw_decision = admit_single_stage_bytes(
                AdmissionRouteFamily::AudioYueAndYue2,
                AdmissionPhase::Plan,
                route_id,
                "candle",
                tier,
                stage_id,
                BudgetDomain::DeviceVram,
                Some(need_b),
                EvidenceBasis::Floor,
                MemoryStrategy::StagedResidency,
                &raw_probe,
            );
            if let AdmissionDecision::Admit(plan) = raw_decision {
                return AudioPlanDecision::Admit(plan);
            }

            if reclaimable_gb > 0.0 {
                let reclaimed_gb = crate::fit_gate::with_reclaimable(
                    crate::fit_gate::VramBudget { free_gb, total_gb },
                    reclaimable_gb,
                )
                .free_gb;
                let (need_r, reclaimed_b) = gib_pair_to_exact_bytes(needed_gb, reclaimed_gb);
                let reclaimed_snapshot = MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(BudgetDomain::DeviceVram, reclaimed_b, 0, 0, 0),
                    MemoryCacheState::Warm,
                );
                let reclaimed_probe = SnapshotBackendBudget::single(
                    "candle",
                    Ok(reclaimed_snapshot),
                    gib_to_bytes_rounded(reclaimable_gb),
                    MarginPolicy::ZERO,
                );
                if let AdmissionDecision::Admit(plan) = admit_single_stage_bytes(
                    AdmissionRouteFamily::AudioYueAndYue2,
                    AdmissionPhase::Plan,
                    route_id,
                    "candle",
                    tier,
                    stage_id,
                    BudgetDomain::DeviceVram,
                    Some(need_r),
                    EvidenceBasis::Floor,
                    MemoryStrategy::StagedResidency,
                    &reclaimed_probe,
                ) {
                    return AudioPlanDecision::AdmitAfterEvict(plan);
                }
            }

            match raw_decision {
                AdmissionDecision::Refuse(refusal) => AudioPlanDecision::Refuse(refusal),
                AdmissionDecision::Admit(_) | AdmissionDecision::NotRouted { .. } => {
                    unreachable!("raw decision already handled")
                }
            }
        }
    }
}

/// Admit a single YuE2 stage across its physical memory domain(s) through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::AudioYueAndYue2`), strictly separating `DeviceVram` and `HostRam` on
/// CUDA (`MEM-3` / `E2`).
#[allow(clippy::too_many_arguments)]
pub fn admit_yue2_stage_bytes(
    route_id: &str,
    backend: &'static str,
    tier: &str,
    stage_id: &str,
    device_domain: BudgetDomain,
    device_needed_bytes: u64,
    host_needed_bytes: u64,
    device_available_bytes: Option<u64>,
    host_available_bytes: Option<u64>,
) -> AdmissionDecision {
    if device_domain == BudgetDomain::UnifiedMemory {
        let total_needed = device_needed_bytes.saturating_add(host_needed_bytes);
        let probe = match device_available_bytes {
            Some(avail) => Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(BudgetDomain::UnifiedMemory, avail, 0, 0, 0),
                MemoryCacheState::Cold,
            )),
            None => Err(BudgetUnavailable::new(
                BudgetDomain::UnifiedMemory,
                "yue2_unified_budget_unavailable",
                "YuE2 unified memory budget is unavailable",
            )),
        };
        let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
        return admit_single_stage_bytes(
            AdmissionRouteFamily::AudioYueAndYue2,
            AdmissionPhase::Plan,
            route_id,
            backend,
            tier,
            stage_id,
            BudgetDomain::UnifiedMemory,
            Some(total_needed),
            EvidenceBasis::Floor,
            MemoryStrategy::Resident,
            &budget,
        );
    }

    if device_domain == BudgetDomain::HostRam {
        let total_needed = device_needed_bytes.saturating_add(host_needed_bytes);
        let probe = match host_available_bytes {
            Some(avail) => Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(BudgetDomain::HostRam, avail, 0, 0, 0),
                MemoryCacheState::Cold,
            )),
            None => Err(BudgetUnavailable::new(
                BudgetDomain::HostRam,
                "yue2_host_budget_unavailable",
                "YuE2 host memory budget is unavailable",
            )),
        };
        let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
        return admit_single_stage_bytes(
            AdmissionRouteFamily::AudioYueAndYue2,
            AdmissionPhase::Plan,
            route_id,
            backend,
            tier,
            stage_id,
            BudgetDomain::HostRam,
            Some(total_needed),
            EvidenceBasis::Floor,
            MemoryStrategy::Resident,
            &budget,
        );
    }

    // Discrete CUDA: DeviceVram and HostRam are checked as separate domains.
    let probe = match (device_available_bytes, host_available_bytes) {
        (Some(dev), Some(host)) => Ok(MemoryBudgetSnapshot::discrete_and_host(
            DomainBudget::new(BudgetDomain::DeviceVram, dev, 0, 0, 0),
            DomainBudget::new(BudgetDomain::HostRam, host, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        (Some(dev), None) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, dev, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        (None, Some(host)) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::HostRam, host, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        (None, None) => Err(BudgetUnavailable::new(
            BudgetDomain::DeviceVram,
            "yue2_device_budget_unavailable",
            "YuE2 CUDA VRAM budget is unavailable",
        )),
    };
    let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
    admit_dual_domain_bytes(
        AdmissionRouteFamily::AudioYueAndYue2,
        AdmissionPhase::Plan,
        route_id,
        backend,
        tier,
        stage_id,
        BudgetDomain::DeviceVram,
        device_needed_bytes,
        host_needed_bytes,
        EvidenceBasis::Floor,
        &budget,
    )
}

/// Admit YuE2 cover transcription or persisted-artifact replay through [`AdmissionPipeline`].
///
/// Transcription always fails closed when host/unified memory cannot be read (`ADM-8`).
pub fn admit_yue2_transcription(
    route_id: &str,
    stage_id: &str,
    domain: BudgetDomain,
    needed_bytes: u64,
    available_bytes: Option<u64>,
) -> AdmissionDecision {
    let profile = route_admission_profile(AdmissionRouteFamily::AudioYueAndYue2);
    let probe = match available_bytes {
        Some(avail) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(domain, avail, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        None => Err(BudgetUnavailable::new(
            domain,
            "yue2_transcription_budget_unavailable",
            format!("yue2: host memory budget is unavailable for {stage_id}"),
        )),
    };
    let budget = SnapshotBackendBudget::single("candle", probe, 0, MarginPolicy::ZERO);
    let plan = PricingPlan::single_stage(
        stage_id,
        MemoryPhase::Denoise,
        domain,
        needed_bytes,
        EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
        EvidenceBasis::Floor,
    );
    let candidate = CandidateFeature::equivalent(
        None,
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        plan,
        strategy_rung_key(MemoryStrategy::Resident),
    );
    let mut request = AdmissionRequest::new(route_id, "candle", "f32", domain, vec![candidate])
        .with_profile(&profile)
        .with_failure_policy(RouteFailurePolicy::fail_closed_new_recipe());
    request.host_ram_probe_unavailable =
        Some(sceneworks_core::admission::FailurePosture::RefuseOnProbeUnavailable);
    let decision = AdmissionPipeline::admit_plan(&request, &budget);
    if let AdmissionDecision::Admit(ref admitted) = decision {
        super::record_admitted_memory_context(admitted);
    }
    decision
}
