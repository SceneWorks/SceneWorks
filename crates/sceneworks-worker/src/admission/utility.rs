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
    AdmissionDecision, AdmissionPhase, AdmissionRefusal, AdmissionRouteFamily, AdmittedPlan,
    BudgetDomain, BudgetUnavailable, DomainBudget, EvidenceBasis, LegacyRefusalVerdict,
    MarginPolicy, MemoryBudgetSnapshot, MemoryWarning, MemoryWarningPhase, MinimumLookupContext,
    MinimumRegistry, MinimumResolution, PreGuardRefusalEligibility, RefusalRuleContext,
    RefusalRuleProvider,
};
use sceneworks_core::contracts::{JobSnapshot, JobType, JsonObject};

use sceneworks_core::dataset_batch_describe::{
    TieredDescriber, QWEN38_27B_DESCRIBER_MODEL_ID, QWEN4_35B_A3B_DESCRIBER_MODEL_ID,
};

use super::budget::gib_to_bytes_rounded;
use super::image::SnapshotBackendBudget;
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
// SW-7423 (MMA-7): RefMod pre-guard deferral + SAM3 / DatasetUpscale / ModelConvert routing
// ---------------------------------------------------------------------------------------------

/// Deferred-to-lane refusal-rule provider for RefMod extraction (`SW-7423`, `D12`, `E3`).
///
/// RefMod's legacy refusal rule (`refmod_engine::{price_extraction,admit_price}`) reads VAE
/// `config.json`, safetensors headers, and user media files on disk, so it cannot evaluate from
/// catalog data alone before the source guard. Below-minimum requests emit a warning at claim and
/// keep today's refusal exactly where it runs today.
pub struct RefModDeferredRefusalRuleProvider;

impl RefusalRuleProvider for RefModDeferredRefusalRuleProvider {
    fn lane_id(&self) -> &'static str {
        "refmod_deferred"
    }

    fn eligibility(
        &self,
        job_type: &JobType,
        _payload: &JsonObject,
    ) -> Option<PreGuardRefusalEligibility> {
        matches!(job_type, JobType::RefModCreate | JobType::RefModBatchCreate)
            .then_some(PreGuardRefusalEligibility::DeferredToLane)
    }

    fn evaluate_refusal(&self, _ctx: &RefusalRuleContext<'_>) -> LegacyRefusalVerdict {
        LegacyRefusalVerdict::Allow
    }
}

/// Deferred-to-lane refusal-rule provider for SAM3 segmentation, dataset upscale, and model
/// convert (`SW-7423`, `D8`, `D9 a`, `E3`, `E5`).
///
/// None of these lanes had a memory refusal today, so pre-guard NEVER refuses them: below-minimum
/// requests carry a [`MemoryWarning`] and continue to run.
pub struct UtilityMinimumDeferredRefusalRuleProvider;

impl RefusalRuleProvider for UtilityMinimumDeferredRefusalRuleProvider {
    fn lane_id(&self) -> &'static str {
        "utility_minimum_deferred"
    }

    fn eligibility(
        &self,
        job_type: &JobType,
        _payload: &JsonObject,
    ) -> Option<PreGuardRefusalEligibility> {
        matches!(
            job_type,
            JobType::ImageSegment
                | JobType::DatasetSubjectMask
                | JobType::DatasetUpscale
                | JobType::ModelConvert
        )
        .then_some(PreGuardRefusalEligibility::DeferredToLane)
    }

    fn evaluate_refusal(&self, _ctx: &RefusalRuleContext<'_>) -> LegacyRefusalVerdict {
        LegacyRefusalVerdict::Allow
    }
}

/// Outcome of routing a no-legacy-refusal model utility (SAM3, dataset upscale, model convert)
/// through [`AdmissionPipeline`] (`SW-7423`, `D8`, `E5`).
///
/// Never refuses (zero new refusals): admits cleanly at or above the minimum (or when the probe is
/// unavailable), and admits with a [`MemoryWarning`] below the minimum.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum UtilityMinimumOutcome {
    Admit(AdmittedPlan),
    AdmitWithWarning {
        refusal: AdmissionRefusal,
        warning: MemoryWarning,
    },
}

impl UtilityMinimumOutcome {
    #[cfg(test)]
    pub fn warning(&self) -> Option<&MemoryWarning> {
        match self {
            Self::Admit(_) => None,
            Self::AdmitWithWarning { warning, .. } => Some(warning),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn admit_utility_with_minimum(
    family: AdmissionRouteFamily,
    route_id: &str,
    backend: &'static str,
    tier: &str,
    stage_id: &str,
    domain: BudgetDomain,
    minimum_bytes: u64,
    basis: EvidenceBasis,
    available_bytes: Option<u64>,
) -> UtilityMinimumOutcome {
    let probe = match available_bytes {
        Some(avail) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(domain, avail, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        None => Err(BudgetUnavailable::new(
            domain,
            "utility_minimum_budget_unavailable",
            format!("{route_id} {backend} memory budget is unavailable"),
        )),
    };
    let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
    match admit_single_stage_bytes(
        family,
        AdmissionPhase::Plan,
        route_id,
        backend,
        tier,
        stage_id,
        domain,
        Some(minimum_bytes),
        basis,
        MemoryStrategy::Resident,
        &budget,
    ) {
        AdmissionDecision::Admit(plan) => UtilityMinimumOutcome::Admit(plan),
        AdmissionDecision::Refuse(refusal) => {
            let budget_bytes = available_bytes.unwrap_or(0);
            crate::memory_guard::record_active_job_memory_context(
                Some(minimum_bytes),
                (budget_bytes > 0).then_some(budget_bytes),
            );
            let warning = MemoryWarning::below_minimum(
                Some(route_id.to_owned()),
                Some(tier.to_owned()),
                Some(backend.to_owned()),
                domain,
                minimum_bytes,
                basis,
                budget_bytes,
                MemoryWarningPhase::Run,
            );
            UtilityMinimumOutcome::AdmitWithWarning { refusal, warning }
        }
        AdmissionDecision::NotRouted { .. } => unreachable!("utility minimum candidate is routed"),
    }
}

/// Route SAM3 segmentation (`image_segment`, `dataset_subject_mask`) through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::Sam3Segmentation`, `SW-7423` / `MMA-7`, `E5`). Never newly refuses.
pub fn admit_sam3_segmentation(
    backend: &'static str,
    tier: &str,
    minimum_bytes: u64,
    basis: EvidenceBasis,
    available_bytes: Option<u64>,
) -> UtilityMinimumOutcome {
    let domain = if backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    admit_utility_with_minimum(
        AdmissionRouteFamily::Sam3Segmentation,
        "sam3_person_segment",
        backend,
        tier,
        "sam3_segment",
        domain,
        minimum_bytes,
        basis,
        available_bytes,
    )
}

/// Route Real-ESRGAN dataset upscaling (`dataset_upscale`) through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::DatasetUpscale`, `SW-7423` / `MMA-7`, `E5`). Never newly refuses.
pub fn admit_dataset_upscale(
    backend: &'static str,
    factor: u8,
    minimum_bytes: u64,
    basis: EvidenceBasis,
    available_bytes: Option<u64>,
) -> UtilityMinimumOutcome {
    let domain = if backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let tier = if factor == 4 { "x4" } else { "x2" };
    admit_utility_with_minimum(
        AdmissionRouteFamily::DatasetUpscale,
        "real_esrgan",
        backend,
        tier,
        "dataset_upscale",
        domain,
        minimum_bytes,
        basis,
        available_bytes,
    )
}

/// Route model conversion (`model_convert`) on host memory through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::ModelConvert`, `BudgetDomain::HostRam`, `SW-7423` / `MMA-7`, `D9 a`,
/// `E5`). Never newly refuses.
pub fn admit_model_convert(
    model_id: &str,
    backend: &'static str,
    tier: &str,
    minimum_bytes: u64,
    basis: EvidenceBasis,
    available_host_bytes: Option<u64>,
) -> UtilityMinimumOutcome {
    admit_utility_with_minimum(
        AdmissionRouteFamily::ModelConvert,
        model_id,
        backend,
        tier,
        "model_convert_host",
        BudgetDomain::HostRam,
        minimum_bytes,
        basis,
        available_host_bytes,
    )
}

/// Handler-side SAM3 minimum-memory admission check (`SW-7423`, `E5`, `E6`).
///
/// Routes through [`admit_sam3_segmentation`] against the live non-evicting budget snapshot,
/// records active memory context on the MLX guard, and logs a warning if below minimum without
/// refusing.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) async fn check_sam3_segmentation_admission(
    settings: &crate::Settings,
    job: &JobSnapshot,
) -> Option<UtilityMinimumOutcome> {
    let backend_str = crate::portable_runtime_backend(settings);
    let backend: &'static str = if backend_str == "mlx" {
        "mlx"
    } else {
        "candle"
    };
    let store = sceneworks_core::memory_anchor::packaged_memory_anchors();
    let registry = MinimumRegistry::default_providers();
    let ctx = MinimumLookupContext::new(&job.job_type, &job.payload, backend, store);
    let MinimumResolution::Resolved(minimum) = registry.compute(&ctx) else {
        return None;
    };
    let available = if backend == "mlx" {
        super::budget::probe_mlx_pre_guard_live_snapshot()
            .await
            .ok()
            .and_then(|s| {
                s.domain(BudgetDomain::UnifiedMemory)
                    .map(DomainBudget::effective_bytes)
            })
    } else {
        super::budget::probe_candle_pre_guard_snapshot(&settings.gpu_id)
            .await
            .ok()
            .and_then(|s| {
                s.domain(BudgetDomain::DeviceVram)
                    .map(DomainBudget::effective_bytes)
            })
    };
    let outcome = admit_sam3_segmentation(
        backend,
        &minimum.tier,
        minimum.minimum_bytes,
        minimum.basis,
        available,
    );
    if let UtilityMinimumOutcome::AdmitWithWarning { ref warning, .. } = outcome {
        tracing::warn!(
            job_id = %job.id,
            model = %minimum.model_id,
            tier = %minimum.tier,
            minimum_bytes = minimum.minimum_bytes,
            budget_bytes = warning.budget_bytes,
            "SAM3 segmentation admitted below minimum with warning (E5)"
        );
    }
    Some(outcome)
}

/// Handler-side dataset upscale minimum-memory admission check (`SW-7423`, `E5`).
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) async fn check_dataset_upscale_admission(
    settings: &crate::Settings,
    job: &JobSnapshot,
    factor: u8,
) -> Option<UtilityMinimumOutcome> {
    let backend_str = crate::portable_runtime_backend(settings);
    let backend: &'static str = if backend_str == "mlx" {
        "mlx"
    } else {
        "candle"
    };
    let store = sceneworks_core::memory_anchor::packaged_memory_anchors();
    let registry = MinimumRegistry::default_providers();
    let ctx = MinimumLookupContext::new(&job.job_type, &job.payload, backend, store);
    let MinimumResolution::Resolved(minimum) = registry.compute(&ctx) else {
        return None;
    };
    let available = if backend == "mlx" {
        super::budget::probe_mlx_pre_guard_live_snapshot()
            .await
            .ok()
            .and_then(|s| {
                s.domain(BudgetDomain::UnifiedMemory)
                    .map(DomainBudget::effective_bytes)
            })
    } else {
        super::budget::probe_candle_pre_guard_snapshot(&settings.gpu_id)
            .await
            .ok()
            .and_then(|s| {
                s.domain(BudgetDomain::DeviceVram)
                    .map(DomainBudget::effective_bytes)
            })
    };
    let outcome = admit_dataset_upscale(
        backend,
        factor,
        minimum.minimum_bytes,
        minimum.basis,
        available,
    );
    if let UtilityMinimumOutcome::AdmitWithWarning { ref warning, .. } = outcome {
        tracing::warn!(
            job_id = %job.id,
            model = %minimum.model_id,
            tier = %minimum.tier,
            minimum_bytes = minimum.minimum_bytes,
            budget_bytes = warning.budget_bytes,
            "dataset upscale admitted below minimum with warning (E5)"
        );
    }
    Some(outcome)
}

/// Handler-side model convert host-memory admission check (`SW-7423`, `D9 a`, `E5`).
pub(crate) async fn check_model_convert_admission(
    settings: &crate::Settings,
    job: &JobSnapshot,
) -> Option<UtilityMinimumOutcome> {
    let backend_str = crate::portable_runtime_backend(settings);
    let backend: &'static str = if backend_str == "mlx" {
        "mlx"
    } else {
        "candle"
    };
    let store = sceneworks_core::memory_anchor::packaged_memory_anchors();
    let registry = MinimumRegistry::default_providers();
    let ctx = MinimumLookupContext::new(&job.job_type, &job.payload, backend, store);
    let MinimumResolution::Resolved(minimum) = registry.compute(&ctx) else {
        return None;
    };
    let available_host = super::budget::probe_host_ram_pre_guard_snapshot()
        .await
        .ok()
        .and_then(|s| {
            s.domain(BudgetDomain::HostRam)
                .map(DomainBudget::effective_bytes)
        });
    let outcome = admit_model_convert(
        &minimum.model_id,
        backend,
        &minimum.tier,
        minimum.minimum_bytes,
        minimum.basis,
        available_host,
    );
    if let UtilityMinimumOutcome::AdmitWithWarning { ref warning, .. } = outcome {
        tracing::warn!(
            job_id = %job.id,
            model = %minimum.model_id,
            tier = %minimum.tier,
            minimum_bytes = minimum.minimum_bytes,
            budget_bytes = warning.budget_bytes,
            "model convert admitted below host-memory minimum with warning (D9 a / E5)"
        );
    }
    Some(outcome)
}
