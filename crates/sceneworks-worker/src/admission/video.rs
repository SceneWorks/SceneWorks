//! Unified video admission decisions through [`AdmissionPipeline`] (`SW-7054` / `APP-4`).
//!
//! Covers:
//! - Video Plan-phase preflights (`vram_gate/video.rs`, `mlx_fit_gate/video.rs`): Mochi (MLX &
//!   Candle), SVD, Wan measured & weights-floor, SCAIL-2, and MiniMax-H3.
//! - Video Run-phase & Veda sparse workspace admission (`video_admission.rs`).
//! - Video host-RAM admission (`admit_video_host_bytes`, `admit_h3_host_bytes`).
//! - SCAIL-2 plural-reference dual-domain admission (`video_admission/scail2.rs`).
//!
//! Pure analytical/contract pricers remain in `video_admission` and `fit_gate`; every admit/refuse
//! decision and typed [`AdmissionRefusal`] flows through [`AdmissionPipeline`] with the canonical
//! [`route_admission_profile`] (`ADM-1`, `ADM-2`, `ADM-4`, `ADM-7`, `ADM-8`).

use gen_core::{MemoryCacheState, MemoryStrategy};
use sceneworks_core::admission::{
    AdmissionDecision, AdmissionPhase, AdmissionRouteFamily, BudgetDomain, BudgetUnavailable,
    DomainBudget, EvidenceBasis, MarginPolicy, MemoryBudgetSnapshot,
};

use super::budget::gib_to_bytes_rounded;
use super::image::SnapshotBackendBudget;
use super::{admit_dual_domain_bytes, admit_single_stage_bytes, gib_pair_to_exact_bytes};

/// Admit a single-domain GiB-priced video Plan check (Mochi MLX/Candle, Wan measured/weights-floor,
/// SCAIL-2 fail-closed, MiniMax-H3 fixture) through [`AdmissionPipeline`].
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

/// Admit Candle SVD's hardware-class physical VRAM boundary through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::VideoStandard`).
pub fn admit_video_svd_plan(
    route_id: &str,
    frames: u32,
    decode_chunk_size: u32,
    steps: u32,
    width: u32,
    height: u32,
    total_vram_gb: Option<f64>,
) -> AdmissionDecision {
    let Some(total_gb) = total_vram_gb else {
        let budget = SnapshotBackendBudget::single(
            "candle",
            Err(BudgetUnavailable::new(
                BudgetDomain::DeviceVram,
                "vram_probe_unavailable",
                "CUDA VRAM total is unavailable for SVD admission",
            )),
            0,
            MarginPolicy::ZERO,
        );
        return admit_single_stage_bytes(
            AdmissionRouteFamily::VideoStandard,
            AdmissionPhase::Plan,
            route_id,
            "candle",
            "fp16",
            "svd_hardware_envelope",
            BudgetDomain::DeviceVram,
            Some(gib_to_bytes_rounded(
                crate::fit_gate::SVD_VALIDATED_PROFILE_MIN_VRAM_GB,
            )),
            EvidenceBasis::Measured,
            MemoryStrategy::Resident,
            &budget,
        );
    };

    let total_bytes = gib_to_bytes_rounded(total_gb);
    let exceeds = crate::fit_gate::svd_profile_needs_larger_card(
        frames,
        decode_chunk_size,
        steps,
        width,
        height,
        total_gb,
    );
    let required_bytes = if exceeds {
        gib_to_bytes_rounded(crate::fit_gate::SVD_VALIDATED_PROFILE_MIN_VRAM_GB)
            .max(total_bytes.saturating_add(1))
    } else {
        total_bytes
    };
    let snapshot = MemoryBudgetSnapshot::single_domain(
        DomainBudget::new(BudgetDomain::DeviceVram, total_bytes, 0, 0, 0),
        MemoryCacheState::Cold,
    );
    let budget = SnapshotBackendBudget::single("candle", Ok(snapshot), 0, MarginPolicy::ZERO);
    admit_single_stage_bytes(
        AdmissionRouteFamily::VideoStandard,
        AdmissionPhase::Plan,
        route_id,
        "candle",
        "fp16",
        "svd_hardware_envelope",
        BudgetDomain::DeviceVram,
        Some(required_bytes),
        EvidenceBasis::Measured,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Admit a fail-closed video host-RAM requirement (`admit_video_host_bytes`,
/// `admit_h3_host_bytes`) through [`AdmissionPipeline`] (`AdmissionRouteFamily::VideoFailClosed`,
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

/// Admit a MiniMax-H3 Veda sparse workspace Run-phase check through [`AdmissionPipeline`]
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
/// [`AdmissionPipeline`] (`AdmissionRouteFamily::VideoScail2Plural`).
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
/// [`AdmissionPipeline`] so video Run refusals are typed [`AdmissionRefusal`]s (`ADM-1`, `ADM-4`).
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
