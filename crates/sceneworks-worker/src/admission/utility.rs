//! Unified utility, restore, depth, VQA/interleave, vector, DLSS 5, describer, and RefMod
//! admission decisions through [`AdmissionPipeline`] (`SW-7054` / `APP-4`).
//!
//! Covers:
//! - SenseNova-U1 direct (`sensenova_jobs.rs`, `AdmissionRouteFamily::SenseNovaDirect`, preserving
//!   MLX admits-unpriced vs Candle refuses-unpriced).
//! - Iris-3B Restoration (`iris_restore.rs`, `AdmissionRouteFamily::IrisRestoration`).
//! - Iris-3B Monocular Depth (`depth_jobs.rs`, `AdmissionRouteFamily::IrisDepth`).
//! - DLSS 5 (`dlss5_jobs.rs`, `AdmissionRouteFamily::Dlss5`).
//! - StarVector (`vector_admission.rs`, `AdmissionRouteFamily::VectorStarVector`).
//! - Dataset Batch Describe on every tiered describer (`batch_describe_jobs.rs`,
//!   `AdmissionRouteFamily::DatasetBatchDescribeQwen38`), labelled per describer.
//! - RefMod Create & Batch (`refmod_engine.rs`, `AdmissionRouteFamily::RefModExtractAndBatch`,
//!   separating discrete `DeviceVram` and `HostRam`).

use gen_core::{MemoryCacheState, MemoryStrategy};
use sceneworks_core::admission::{
    AdmissionDecision, AdmissionPhase, AdmissionRefusal, AdmissionRouteFamily, BudgetDomain,
    BudgetUnavailable, ComputedMinimum, DomainBudget, EvidenceBasis, ExactReplayPin, MarginPolicy,
    MemoryBudgetSnapshot, MemoryWarningPhase,
};

use sceneworks_core::dataset_batch_describe::{
    TieredDescriber, QWEN38_27B_DESCRIBER_MODEL_ID, QWEN4_35B_A3B_DESCRIBER_MODEL_ID,
};

use super::budget::gib_to_bytes_rounded;
use super::image::{apply_image_minimum_policy, MinimumAwareAdmission, SnapshotBackendBudget};
use super::{admit_dual_domain_bytes, admit_single_stage_bytes, gib_pair_to_exact_bytes};

/// Admit SenseNova-U1 direct (Edit / VQA / Interleave) through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::SenseNovaDirect`).
///
/// Preserves the divergent backend posture (`ADM-2`, `ADM-7`):
/// - MLX admits unpriced AND probe-unavailable.
/// - Candle refuses unpriced (`RefuseUnpriced`), and admits probe-unavailable
///   (`AdmitOnProbeUnavailable`).
pub fn admit_sensenova_direct(
    backend: &'static str,
    tier: &str,
    predicted_peak_gb: Option<f64>,
    available_gb: Option<f64>,
) -> AdmissionDecision {
    let domain = if backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let (needed_bytes, evidence_basis, probe) = match (predicted_peak_gb, available_gb) {
        (Some(needed), Some(avail)) => {
            // SenseNova uses strict `needed > avail` comparison.
            let avail_b = gib_to_bytes_rounded(avail);
            let mut need_b = gib_to_bytes_rounded(needed);
            if needed > avail {
                if need_b <= avail_b {
                    need_b = avail_b.saturating_add(1);
                }
            } else if need_b > avail_b {
                need_b = avail_b;
            }
            (
                Some(need_b),
                EvidenceBasis::Measured,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, avail_b, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
            )
        }
        (Some(needed), None) => (
            Some(gib_to_bytes_rounded(needed)),
            EvidenceBasis::Measured,
            Err(BudgetUnavailable::new(
                domain,
                "sensenova_budget_unavailable",
                format!("SenseNova-U1 {backend} memory budget is unavailable"),
            )),
        ),
        (None, Some(avail)) => (
            None,
            EvidenceBasis::Unpriced,
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(domain, gib_to_bytes_rounded(avail), 0, 0, 0),
                MemoryCacheState::Cold,
            )),
        ),
        (None, None) => (
            None,
            EvidenceBasis::Unpriced,
            // Supply a non-failing placeholder snapshot so Candle's `RefuseUnpriced` fires even
            // when live VRAM is unreadable, while MLX's `AdmitUnpriced` admits cleanly.
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(domain, u64::MAX, 0, 0, 0),
                MemoryCacheState::Cold,
            )),
        ),
    };
    let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
    admit_single_stage_bytes(
        AdmissionRouteFamily::SenseNovaDirect,
        AdmissionPhase::Plan,
        "sensenova_u1",
        backend,
        tier,
        "sensenova_direct",
        domain,
        needed_bytes,
        evidence_basis,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Admit Iris-3B Restoration through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::IrisRestoration`, admits probe-unavailable).
pub fn admit_iris_restoration(
    backend: &'static str,
    needed_gb: f64,
    reserve_gb: f64,
    total_gb: Option<f64>,
) -> AdmissionDecision {
    let domain = if backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let total_needed = needed_gb + reserve_gb;
    let (need_b, probe) = match total_gb {
        Some(avail) => {
            let (need_b, avail_b) = gib_pair_to_exact_bytes(total_needed, avail);
            (
                need_b,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, avail_b, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
            )
        }
        None => (
            gib_to_bytes_rounded(total_needed),
            Err(BudgetUnavailable::new(
                domain,
                "iris_restoration_budget_unavailable",
                format!("Iris restoration {backend} total memory is unavailable"),
            )),
        ),
    };
    let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
    admit_single_stage_bytes(
        AdmissionRouteFamily::IrisRestoration,
        AdmissionPhase::Plan,
        "iris_3b_restore",
        backend,
        "fp16",
        "iris_restoration",
        domain,
        Some(need_b),
        EvidenceBasis::Floor,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Admit Iris-3B Monocular Depth through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::IrisDepth`, fail-closed on unavailable budget).
pub fn admit_iris_depth(
    backend: &'static str,
    needed_gb: f64,
    available_gb: Option<f64>,
) -> AdmissionDecision {
    let domain = if backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let (need_b, probe) = match available_gb {
        Some(avail) => {
            let avail_b = gib_to_bytes_rounded(avail);
            let mut need_b = gib_to_bytes_rounded(needed_gb);
            if needed_gb > avail {
                if need_b <= avail_b {
                    need_b = avail_b.saturating_add(1);
                }
            } else if need_b > avail_b {
                need_b = avail_b;
            }
            (
                need_b,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, avail_b, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
            )
        }
        None => (
            gib_to_bytes_rounded(needed_gb),
            Err(BudgetUnavailable::new(
                domain,
                "iris_depth_budget_unavailable",
                "the GPU memory budget is unavailable; refusing an unbounded depth run",
            )),
        ),
    };
    let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
    admit_single_stage_bytes(
        AdmissionRouteFamily::IrisDepth,
        AdmissionPhase::Plan,
        "iris_3b_depth",
        backend,
        "fp16",
        "iris_depth",
        domain,
        Some(need_b),
        EvidenceBasis::Measured,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Admit DLSS 5 pre-flight VRAM through [`AdmissionPipeline`] (`AdmissionRouteFamily::Dlss5`,
/// admits probe-unavailable).
pub fn admit_dlss5(needed_gb: f64, free_vram_gb: Option<f64>) -> AdmissionDecision {
    let (need_b, probe) = match free_vram_gb {
        Some(free) => {
            let free_b = gib_to_bytes_rounded(free);
            let mut need_b = gib_to_bytes_rounded(needed_gb);
            if free < needed_gb {
                if need_b <= free_b {
                    need_b = free_b.saturating_add(1);
                }
            } else if need_b > free_b {
                need_b = free_b;
            }
            (
                need_b,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(BudgetDomain::DeviceVram, free_b, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
            )
        }
        None => (
            gib_to_bytes_rounded(needed_gb),
            Err(BudgetUnavailable::new(
                BudgetDomain::DeviceVram,
                "dlss5_budget_unavailable",
                "CUDA VRAM reading unavailable for DLSS 5",
            )),
        ),
    };
    let budget = SnapshotBackendBudget::single("candle", probe, 0, MarginPolicy::ZERO);
    admit_single_stage_bytes(
        AdmissionRouteFamily::Dlss5,
        AdmissionPhase::Plan,
        "dlss5",
        "candle",
        "native",
        "dlss5_vram",
        BudgetDomain::DeviceVram,
        Some(need_b),
        EvidenceBasis::Floor,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Admit StarVector static device-memory floor through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::VectorStarVector`, fail-closed on unavailable device memory).
pub fn admit_starvector_memory(
    model_id: &str,
    backend: &'static str,
    required_bytes: u64,
    available_bytes: Option<u64>,
) -> AdmissionDecision {
    let domain = if backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let probe = match available_bytes {
        Some(avail) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(domain, avail, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        None => Err(BudgetUnavailable::new(
            domain,
            "vector_device_memory_unavailable",
            format!("{model_id} {backend} device memory metadata is unavailable"),
        )),
    };
    let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
    admit_single_stage_bytes(
        AdmissionRouteFamily::VectorStarVector,
        AdmissionPhase::Plan,
        model_id,
        backend,
        "static_floor",
        "starvector_device_floor",
        domain,
        Some(required_bytes),
        EvidenceBasis::Floor,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Build a typed contract/device-class [`AdmissionRefusal`] for StarVector structural rejections
/// via `AdmissionRefusal::invalid_plan` so every vector refusal flows through the typed refusal
/// type (`ADM-4`).
pub fn starvector_contract_refusal(
    model_id: &str,
    domain: BudgetDomain,
    reason_code: &'static str,
    message: String,
) -> AdmissionRefusal {
    AdmissionRefusal::invalid_plan(model_id, AdmissionPhase::Plan, domain, message)
        .with_reason_code(reason_code)
}

/// The labels a tiered describer's admission records: its route id, its load stage (a refusal's
/// `binding_phase`), and the reason code and detail of an unavailable budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriberAdmissionLabels {
    pub route_id: &'static str,
    pub stage_id: &'static str,
    pub budget_unavailable_code: &'static str,
    pub budget_unavailable_detail: &'static str,
}

/// The admission labels of `describer`. A describer without its own row is labelled by its catalog
/// id.
pub fn describer_admission_labels(describer: &TieredDescriber) -> DescriberAdmissionLabels {
    match describer.model_id {
        QWEN38_27B_DESCRIBER_MODEL_ID => DescriberAdmissionLabels {
            route_id: "qwen38_27b_describer",
            stage_id: "qwen38_describer_load",
            budget_unavailable_code: "qwen38_budget_unavailable",
            budget_unavailable_detail: "Qwen3.8 describer memory budget is unavailable",
        },
        QWEN4_35B_A3B_DESCRIBER_MODEL_ID => DescriberAdmissionLabels {
            route_id: "qwen4_35b_a3b_describer",
            stage_id: "qwen4_describer_load",
            budget_unavailable_code: "qwen4_budget_unavailable",
            budget_unavailable_detail: "Qwen4 describer memory budget is unavailable",
        },
        model_id => DescriberAdmissionLabels {
            route_id: model_id,
            stage_id: "tiered_describer_load",
            budget_unavailable_code: "tiered_describer_budget_unavailable",
            budget_unavailable_detail: "Tiered describer memory budget is unavailable",
        },
    }
}

/// Admit Dataset Batch Describe on a tiered describer through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::DatasetBatchDescribeQwen38`, admits unpriced and probe-unavailable),
/// recorded under the describer's own [labels](describer_admission_labels).
pub fn admit_tiered_describer(
    backend: &'static str,
    describer: &TieredDescriber,
    tier: &str,
    needed_gb: Option<f64>,
    available_gb: Option<f64>,
) -> AdmissionDecision {
    let labels = describer_admission_labels(describer);
    let domain = if backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let (needed_bytes, evidence_basis, probe) = match (needed_gb, available_gb) {
        (Some(needed), Some(avail)) => {
            let (need_b, avail_b) = gib_pair_to_exact_bytes(needed, avail);
            (
                Some(need_b),
                EvidenceBasis::Floor,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, avail_b, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
            )
        }
        (Some(needed), None) => (
            Some(gib_to_bytes_rounded(needed)),
            EvidenceBasis::Floor,
            Err(BudgetUnavailable::new(
                domain,
                labels.budget_unavailable_code,
                labels.budget_unavailable_detail,
            )),
        ),
        (None, Some(avail)) => (
            None,
            EvidenceBasis::Unpriced,
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(domain, gib_to_bytes_rounded(avail), 0, 0, 0),
                MemoryCacheState::Cold,
            )),
        ),
        (None, None) => (
            None,
            EvidenceBasis::Unpriced,
            Err(BudgetUnavailable::new(
                domain,
                labels.budget_unavailable_code,
                labels.budget_unavailable_detail,
            )),
        ),
    };
    let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
    admit_single_stage_bytes(
        AdmissionRouteFamily::DatasetBatchDescribeQwen38,
        AdmissionPhase::Plan,
        labels.route_id,
        backend,
        tier,
        labels.stage_id,
        domain,
        needed_bytes,
        evidence_basis,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Admit RefMod device-pool demand through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::RefModExtractAndBatch`, fail-closed on unavailable device budget).
pub fn admit_refmod_device(
    backend: &'static str,
    needed_bytes: u64,
    available_gb: Option<f64>,
) -> AdmissionDecision {
    let domain = if backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let (need_b, probe) = match available_gb {
        Some(avail_gb) => {
            let needed_gb = needed_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let avail_b = gib_to_bytes_rounded(avail_gb);
            let mut need_b = needed_bytes;
            if needed_gb > avail_gb {
                if need_b <= avail_b {
                    need_b = avail_b.saturating_add(1);
                }
            } else if need_b > avail_b {
                need_b = avail_b;
            }
            (
                need_b,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, avail_b, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
            )
        }
        None => (
            needed_bytes,
            Err(BudgetUnavailable::new(
                domain,
                "refmod_gpu_budget_unavailable",
                "the GPU memory budget is unavailable; refusing an unbounded RefMod extraction",
            )),
        ),
    };
    let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
    admit_single_stage_bytes(
        AdmissionRouteFamily::RefModExtractAndBatch,
        AdmissionPhase::Plan,
        "minimax_h3_refmod",
        backend,
        "fp16",
        "refmod_device_encode",
        domain,
        Some(need_b),
        EvidenceBasis::Floor,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Admit RefMod host-RAM demand through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::RefModExtractAndBatch`, `BudgetDomain::HostRam`, fail-closed on
/// unavailable host RAM when `needed_bytes > 0`).
pub fn admit_refmod_host(needed_bytes: u64, available_bytes: Option<u64>) -> AdmissionDecision {
    if needed_bytes == 0 {
        return AdmissionDecision::NotRouted {
            route_id: "minimax_h3_refmod".to_owned(),
            reason: "zero_host_bytes".to_owned(),
        };
    }
    let probe = match available_bytes {
        Some(avail) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::HostRam, avail, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        None => Err(BudgetUnavailable::new(
            BudgetDomain::HostRam,
            "refmod_host_ram_unavailable",
            "host memory budget is unavailable; refusing an unbounded RefMod extraction",
        )),
    };
    let budget = SnapshotBackendBudget::single("candle", probe, 0, MarginPolicy::ZERO);
    admit_single_stage_bytes(
        AdmissionRouteFamily::RefModExtractAndBatch,
        AdmissionPhase::Plan,
        "minimax_h3_refmod",
        "candle",
        "host",
        "refmod_host_decode",
        BudgetDomain::HostRam,
        Some(needed_bytes),
        EvidenceBasis::Floor,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Admit one RefMod extraction across both host and device pools through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::RefModExtractAndBatch`, separating `DeviceVram` and `HostRam` on
/// discrete GPUs and combining into `UnifiedMemory` on Apple Silicon).
pub fn admit_refmod_extraction(
    device_needed_bytes: u64,
    host_needed_bytes: u64,
    unified_memory: bool,
    available_gb: Option<f64>,
    host_available_bytes: Option<u64>,
) -> AdmissionDecision {
    if unified_memory {
        return admit_refmod_device(
            "mlx",
            device_needed_bytes.saturating_add(host_needed_bytes),
            available_gb,
        );
    }
    // Check host first to preserve exact ordering when host RAM fails before device VRAM.
    if host_needed_bytes > 0 {
        let host_decision = admit_refmod_host(host_needed_bytes, host_available_bytes);
        if host_decision.refusal().is_some() {
            return host_decision;
        }
    }
    let Some(avail_gb) = available_gb else {
        return admit_refmod_device("candle", device_needed_bytes, None);
    };
    let needed_gb = device_needed_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let avail_b = gib_to_bytes_rounded(avail_gb);
    let mut dev_need_b = device_needed_bytes;
    if needed_gb > avail_gb {
        if dev_need_b <= avail_b {
            dev_need_b = avail_b.saturating_add(1);
        }
    } else if dev_need_b > avail_b {
        dev_need_b = avail_b;
    }
    let snapshot = if let Some(host_avail) = host_available_bytes {
        MemoryBudgetSnapshot::discrete_and_host(
            DomainBudget::new(BudgetDomain::DeviceVram, avail_b, 0, 0, 0),
            DomainBudget::new(BudgetDomain::HostRam, host_avail, 0, 0, 0),
            MemoryCacheState::Cold,
        )
    } else {
        MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, avail_b, 0, 0, 0),
            MemoryCacheState::Cold,
        )
    };
    let budget = SnapshotBackendBudget::single("candle", Ok(snapshot), 0, MarginPolicy::ZERO);
    admit_dual_domain_bytes(
        AdmissionRouteFamily::RefModExtractAndBatch,
        AdmissionPhase::Plan,
        "minimax_h3_refmod",
        "candle",
        "fp16",
        "refmod_extract",
        BudgetDomain::DeviceVram,
        dev_need_b,
        host_needed_bytes,
        EvidenceBasis::Floor,
        &budget,
    )
}

// ---------------------------------------------------------------------------------------------
// SW-7419 (MMA-3): Minimum-aware bridges for utility-hosted image route families
// (SenseNova, Iris Restoration, Iris Depth, DLSS 5, StarVector)
// ---------------------------------------------------------------------------------------------

/// Minimum-aware SenseNova-U1 direct admission (`SenseNovaDirect`, `D4`, `D8`, `E5`, `E6`).
#[allow(clippy::too_many_arguments)]
pub fn admit_sensenova_direct_with_minimum(
    backend: &'static str,
    tier: &str,
    predicted_peak_gb: Option<f64>,
    available_gb: Option<f64>,
    live_budget_bytes: Option<u64>,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> MinimumAwareAdmission {
    let domain = if backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let legacy = admit_sensenova_direct(backend, tier, predicted_peak_gb, available_gb);
    let effective_live_bytes = live_budget_bytes.or_else(|| {
        available_gb.map(|avail| {
            let raw = gib_to_bytes_rounded(avail);
            if backend == "mlx" {
                let default_reserve = super::budget::mlx_unified_reserve_bytes(avail);
                let reserve = minimum.map_or(default_reserve, |m| {
                    m.reserve_rule.resolve_reserve_bytes(default_reserve)
                });
                raw.saturating_sub(reserve)
            } else {
                raw
            }
        })
    });
    apply_image_minimum_policy(
        legacy,
        "sensenova_u1",
        backend,
        tier,
        domain,
        AdmissionPhase::Plan,
        MemoryWarningPhase::Claim,
        MemoryCacheState::Cold,
        minimum,
        effective_live_bytes,
        exact_replay,
        None,
        true,
        None,
    )
}

/// Minimum-aware Iris-3B Restoration admission (`IrisRestoration`, `D4`, `D8`, `E5`, `E6`).
#[allow(clippy::too_many_arguments)]
pub fn admit_iris_restoration_with_minimum(
    backend: &'static str,
    needed_gb: f64,
    reserve_gb: f64,
    total_gb: Option<f64>,
    live_budget_bytes: Option<u64>,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> MinimumAwareAdmission {
    let domain = if backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let legacy = admit_iris_restoration(backend, needed_gb, reserve_gb, total_gb);
    let effective_live_bytes = live_budget_bytes.or_else(|| {
        total_gb.map(|total| {
            let total_b = gib_to_bytes_rounded(total);
            let default_reserve = gib_to_bytes_rounded(reserve_gb);
            let reserve = minimum.map_or(default_reserve, |m| {
                m.reserve_rule.resolve_reserve_bytes(default_reserve)
            });
            total_b.saturating_sub(reserve)
        })
    });
    apply_image_minimum_policy(
        legacy,
        "iris_3b_restore",
        backend,
        "fp16",
        domain,
        AdmissionPhase::Plan,
        MemoryWarningPhase::Claim,
        MemoryCacheState::Cold,
        minimum,
        effective_live_bytes,
        exact_replay,
        None,
        true,
        None,
    )
}

/// Minimum-aware Iris-3B Monocular Depth admission (`IrisDepth`, `D4`, `D8`, `E5`, `E6`, preserving
/// fail-closed on unavailable budget probe per `E10`).
pub fn admit_iris_depth_with_minimum(
    backend: &'static str,
    needed_gb: f64,
    available_gb: Option<f64>,
    live_budget_bytes: Option<u64>,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> MinimumAwareAdmission {
    let domain = if backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let legacy = admit_iris_depth(backend, needed_gb, available_gb);
    let effective_live_bytes = live_budget_bytes.or_else(|| available_gb.map(gib_to_bytes_rounded));
    apply_image_minimum_policy(
        legacy,
        "iris_3b_depth",
        backend,
        "fp16",
        domain,
        AdmissionPhase::Plan,
        MemoryWarningPhase::Claim,
        MemoryCacheState::Cold,
        minimum,
        effective_live_bytes,
        exact_replay,
        None,
        true,
        None,
    )
}

/// Minimum-aware DLSS 5 pre-flight VRAM admission (`Dlss5`, `D4`, `D8`, `E5`, `E6`).
pub fn admit_dlss5_with_minimum(
    needed_gb: f64,
    free_vram_gb: Option<f64>,
    live_budget_bytes: Option<u64>,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> MinimumAwareAdmission {
    let legacy = admit_dlss5(needed_gb, free_vram_gb);
    let effective_live_bytes = live_budget_bytes.or_else(|| free_vram_gb.map(gib_to_bytes_rounded));
    apply_image_minimum_policy(
        legacy,
        "dlss5",
        "candle",
        "native",
        BudgetDomain::DeviceVram,
        AdmissionPhase::Plan,
        MemoryWarningPhase::Claim,
        MemoryCacheState::Cold,
        minimum,
        effective_live_bytes,
        exact_replay,
        None,
        true,
        None,
    )
}

/// Minimum-aware StarVector static device-memory admission (`VectorStarVector`, `D4`, `D8`, `E5`,
/// `E6`, preserving fail-closed on unavailable device memory and structural contract checks).
pub fn admit_starvector_memory_with_minimum(
    model_id: &str,
    backend: &'static str,
    required_bytes: u64,
    available_bytes: Option<u64>,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> MinimumAwareAdmission {
    let domain = if backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let legacy = admit_starvector_memory(model_id, backend, required_bytes, available_bytes);
    apply_image_minimum_policy(
        legacy,
        model_id,
        backend,
        "static_floor",
        domain,
        AdmissionPhase::Plan,
        MemoryWarningPhase::Claim,
        MemoryCacheState::Cold,
        minimum,
        available_bytes,
        exact_replay,
        None,
        true,
        None,
    )
}
