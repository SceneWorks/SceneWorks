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
    find_llm_vlm_manifest_entry, llm_vlm_catalog_floor_gb, llm_vlm_catalog_floor_gb_from_entry,
    resolve_llm_vlm_target, route_admission_profile, strategy_rung_key, AdmissionDecision,
    AdmissionPhase, AdmissionPipeline, AdmissionRefusal, AdmissionRequest, AdmissionRouteFamily,
    AdmittedPlan, BudgetDomain, BudgetUnavailable, CandidateFeature, ComputedMinimum, DomainBudget,
    EvidenceBasis, EvidenceCoverage, ExactReplayPin, LegacyRefusalVerdict, MarginPolicy,
    MemoryBudgetSnapshot, MemoryWarning, MemoryWarningPhase, MinimumLookupContext, MinimumRegistry,
    MinimumResolution, PreGuardRefusalEligibility, PricingPlan, RefusalRuleContext,
    RefusalRuleProvider,
};
use sceneworks_core::contracts::{JobSnapshot, JobType, JsonObject};
use sceneworks_core::dataset_batch_describe::{
    tiered_describer, TieredDescriber, GEMMA4_26B_A4B_DESCRIBER_MODEL_ID,
    GEMMA4_31B_DESCRIBER_MODEL_ID, QWEN38_27B_DESCRIBER_MODEL_ID, QWEN4_35B_A3B_DESCRIBER_MODEL_ID,
};
use sceneworks_core::loop_utility;
use serde_json::Value;

use super::budget::{bytes_to_gib, gib_to_bytes_rounded};
use super::image::{apply_image_minimum_policy, MinimumAwareAdmission, SnapshotBackendBudget};
use super::{
    admit_dual_domain_bytes, admit_single_stage_bytes, gib_pair_to_exact_bytes,
    record_admitted_memory_context, with_refusal_message,
};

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
        GEMMA4_31B_DESCRIBER_MODEL_ID => DescriberAdmissionLabels {
            route_id: "gemma4_31b_describer",
            stage_id: "gemma4_31b_describer_load",
            budget_unavailable_code: "gemma4_31b_budget_unavailable",
            budget_unavailable_detail: "Gemma 4 31B describer memory budget is unavailable",
        },
        GEMMA4_26B_A4B_DESCRIBER_MODEL_ID => DescriberAdmissionLabels {
            route_id: "gemma4_26b_a4b_describer",
            stage_id: "gemma4_26b_a4b_describer_load",
            budget_unavailable_code: "gemma4_26b_a4b_budget_unavailable",
            budget_unavailable_detail: "Gemma 4 26B-A4B describer memory budget is unavailable",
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

/// Admit SenseNova-Loop-9B through [`AdmissionPipeline`] (`SW-7421` / `MMA-5`).
///
/// Moves Loop's memory admission inside `AdmissionPipeline` under the same `legacy_ordinary()`
/// posture (`AdmitUnpriced`, `AdmitOnProbeUnavailable`) while preserving the exact
/// `fit_gate::exceeds_budget` boundary (`ADM-7`, `E10`).
pub fn admit_loop_utility(
    backend: &'static str,
    tier: &str,
    needed_gb: Option<f64>,
    available_gb: Option<f64>,
) -> AdmissionDecision {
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
                "sensenova_loop_budget_unavailable",
                "SenseNova-Loop-9B memory budget is unavailable",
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
                "sensenova_loop_budget_unavailable",
                "SenseNova-Loop-9B memory budget is unavailable",
            )),
        ),
    };
    let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
    admit_single_stage_bytes(
        AdmissionRouteFamily::DatasetBatchDescribeQwen38,
        AdmissionPhase::Plan,
        "sensenova_loop_9b",
        backend,
        tier,
        "sensenova_loop_load",
        domain,
        needed_bytes,
        evidence_basis,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Extra headroom reserved above the optimized minimum before enabling an optional resident
/// speculative block draft or MTP head (`E11`: speed optimizations that raise peak memory are
/// engaged in the resident composition and left out of the optimized composition).
pub const LLM_RESIDENT_SPECULATIVE_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024;

/// Canonical feature id stamped in `memoryStrategy.selectedFeatureId` for the LLM/VLM resident
/// composition (with optional speculative block draft / dense KV).
pub const LLM_RESIDENT_COMPOSITION_FEATURE_ID: &str = "llm_resident_composition";

/// Canonical feature id stamped in `memoryStrategy.selectedFeatureId` for the LLM/VLM optimized
/// composition (draft-free, compressed KV when qualified, bounded attention where supported).
pub const LLM_OPTIMIZED_COMPOSITION_FEATURE_ID: &str = "llm_optimized_composition";

/// Equivalent memory optimizations selected for an LLM / VLM run (`SW-7421` / `MMA-5`, `E5`, `E6`,
/// `E11`, `SW-7428` / `OPT-1`, `SW-7432` / `OPT-5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LlmVlmComposition {
    /// True when admission selected the cell's optimized composition (budget at minimum or below
    /// minimum with warning).
    pub optimized: bool,
    /// Whether an optional speculative block draft may ride the load (`false` in optimized
    /// composition — `E11`).
    pub allow_block_draft: bool,
    /// Whether an optional companion MTP head (e.g. Loop's `mtp.safetensors`) may ride the load.
    pub allow_mtp_head: bool,
    /// Whether batched speculative decoding (`B > 1` with proposer, `SW-7432` / `OPT-5`) is
    /// admitted as a droppable speed rung (`true` in resident composition, `false` in optimized
    /// composition so batch size drops cleanly to `1`).
    pub allow_batched_speculation: bool,
    /// Decoder-layer residency strategy (`SW-7428` / `OPT-1`): [`LayerResidency::Resident`] when
    /// the resident anchor fits, [`LayerResidency::Sequential`] when admission selects the
    /// optimized composition.
    pub layer_residency: gen_core::core_llm::LayerResidency,
    /// KV cache compression policy requested of `core_llm`: `Qualified` in the optimized
    /// composition unless the request explicitly set `kvCompression: "off"`.
    pub kv_compression: gen_core::core_llm::KvCompressionPolicy,
}

impl LlmVlmComposition {
    pub const fn resident(default_kv: gen_core::core_llm::KvCompressionPolicy) -> Self {
        Self {
            optimized: false,
            allow_block_draft: true,
            allow_mtp_head: true,
            allow_batched_speculation: true,
            layer_residency: gen_core::core_llm::LayerResidency::Resident,
            kv_compression: default_kv,
        }
    }

    pub const fn optimized(explicit_kv_off: bool) -> Self {
        Self {
            optimized: true,
            allow_block_draft: false,
            allow_mtp_head: false,
            allow_batched_speculation: false,
            layer_residency: gen_core::core_llm::LayerResidency::Sequential,
            kv_compression: if explicit_kv_off {
                gen_core::core_llm::KvCompressionPolicy::Off
            } else {
                gen_core::core_llm::KvCompressionPolicy::Qualified
            },
        }
    }
}

/// Look up the measured resident anchor peak bytes for `minimum`'s LLM/VLM model quant from
/// `store`, if both a minimum and a resident anchor exist (`SW-7428` / `OPT-1`).
///
/// When a model quant records both a resident anchor and an optimized anchor, returning the
/// resident anchor's measured peak lets [`select_llm_vlm_admission`] select
/// [`LayerResidency::Sequential`] for budgets between the optimized and resident anchors while
/// keeping [`LayerResidency::Resident`] whenever the resident anchor fits.
pub fn llm_vlm_resident_peak_bytes(
    minimum: Option<&ComputedMinimum>,
    store: Option<&sceneworks_core::memory_anchor::MemoryAnchorStore>,
) -> Option<u64> {
    let min = minimum?;
    let store = store?;
    let anchor_backend = match min.backend.as_str() {
        "mlx" => sceneworks_core::memory_anchor::AnchorBackend::Mlx,
        "candle" => sceneworks_core::memory_anchor::AnchorBackend::Candle,
        _ => return None,
    };
    let key = sceneworks_core::memory_anchor::ModelQuantKey::llm_vlm(
        &min.model_id,
        anchor_backend,
        &min.tier,
    );
    store
        .llm_vlm_anchors_for_model_quant(&key)
        .resident
        .map(|anchor| anchor.peak_bytes)
}

/// Apply decoder-layer residency (`SW-7428` / `OPT-1`) to a `core_llm::LoadSpec`.
///
/// Selects [`LayerResidency::Sequential`] when admission chose sequential residency AND the load
/// is a safetensors snapshot without an external LoRA adapter (both `mlx-llm` and `candle-llm`
/// refuse `Sequential` on `.gguf` files and LoRA-adapted loads). Keeps
/// [`LayerResidency::Resident`] whenever the resident anchor fits or sequential streaming is
/// unsupported by the source.
pub fn apply_llm_layer_residency(
    spec: gen_core::core_llm::LoadSpec,
    layer_residency: gen_core::core_llm::LayerResidency,
) -> gen_core::core_llm::LoadSpec {
    let is_gguf = spec
        .source_path()
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
    let effective = if layer_residency.is_sequential() && spec.adapter.is_none() && !is_gguf {
        gen_core::core_llm::LayerResidency::Sequential
    } else {
        gen_core::core_llm::LayerResidency::Resident
    };
    spec.with_layer_residency(effective)
}

/// Outcome of minimum-aware LLM / VLM admission through [`AdmissionPipeline`] (`SW-7421` / `MMA-5`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LlmVlmAdmitted {
    /// Admitted plan stamped via [`sceneworks_core::admission::stamp_memory_decision`] (`ADM-5`).
    pub plan: AdmittedPlan,
    /// Concrete composition knobs applied by the lane's engine loader/request builder (`E6`).
    pub composition: LlmVlmComposition,
    /// Out-of-memory warning when live budget is below minimum on a non-refusing lane (`D8`, `E5`).
    pub warning: Option<MemoryWarning>,
}

/// Inputs to [`select_llm_vlm_admission`], keeping the minimum-aware LLM / VLM ladder pure,
/// cfg-free, and weights-free (`D4`, `D8`, `E5`, `E6`, `AC2`).
pub struct LlmVlmAdmissionInputs<'a> {
    pub route_id: &'a str,
    pub stage_id: &'a str,
    pub backend: &'static str,
    pub tier: &'a str,
    pub minimum: Option<&'a ComputedMinimum>,
    /// Optional measured resident peak bytes (strictly above `minimum.minimum_bytes`). When `None`
    /// and `implements_optimization` is true, defaults to
    /// `minimum_bytes + LLM_RESIDENT_SPECULATIVE_HEADROOM_BYTES`.
    pub resident_peak_bytes: Option<u64>,
    /// Effective live budget bytes (already adjusted for `minimum.reserve_rule`).
    pub live_budget_bytes: Option<u64>,
    /// Whether the engine implements equivalent memory optimizations (true for `core_llm` models
    /// and SenseNova-U1; false for JoyCaption whose single composition is already optimized).
    pub implements_optimization: bool,
    pub default_kv_compression: gen_core::core_llm::KvCompressionPolicy,
    pub explicit_kv_off: bool,
    /// Exact legacy refusal when today's refusal rule refuses this request; `None` for lanes with
    /// no memory refusal today or when today's rule admits.
    pub legacy_refusal: Option<AdmissionRefusal>,
    pub warning_phase: MemoryWarningPhase,
}

/// Evaluate minimum-aware LLM / VLM admission through [`AdmissionPipeline`] (`SW-7421` / `MMA-5`).
///
/// Enforces:
/// - **D4 / E5:** At or above `minimum`, NEVER refuses for memory. Selects the resident composition
///   when live budget covers `resident_peak_bytes`, and falls through to the optimized composition
///   (`BoundedAttention` / `llm_optimized_composition`) when live budget covers only `minimum`.
/// - **D8 / E5:** Below `minimum`, refuses ONLY when `legacy_refusal` is `Some`; otherwise admits
///   in the optimized composition with a [`MemoryWarning`].
/// - **D3:** When no minimum exists, abstains on minimum and honors `legacy_refusal` if any.
#[allow(clippy::result_large_err)]
pub fn select_llm_vlm_admission(
    inputs: LlmVlmAdmissionInputs<'_>,
) -> Result<LlmVlmAdmitted, AdmissionRefusal> {
    let domain = if inputs.backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let profile = route_admission_profile(AdmissionRouteFamily::DatasetBatchDescribeQwen38);
    let optimized_strategy = if inputs.implements_optimization {
        MemoryStrategy::BoundedAttention
    } else {
        MemoryStrategy::Resident
    };

    let build_candidate = |feature_id: &'static str,
                           strategy: MemoryStrategy,
                           bytes: Option<u64>,
                           basis: EvidenceBasis| {
        let pricing = match bytes {
            Some(b) => PricingPlan::single_stage(
                inputs.stage_id,
                gen_core::MemoryPhase::Denoise,
                domain,
                b,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                basis,
            ),
            None => PricingPlan::unpriced(
                inputs.stage_id,
                gen_core::MemoryPhase::Denoise,
                domain,
                basis,
            ),
        };
        CandidateFeature::equivalent(
            Some(feature_id.to_owned()),
            strategy,
            gen_core::MemoryStrategyParameters::default(),
            pricing,
            strategy_rung_key(strategy),
        )
    };

    if let (Some(min), Some(budget_bytes)) = (inputs.minimum, inputs.live_budget_bytes) {
        if budget_bytes >= min.minimum_bytes {
            // D4 / E5: live budget covers the minimum -> NEVER refuse for memory.
            let mut candidates = Vec::with_capacity(2);
            if inputs.implements_optimization {
                let resident_bytes = inputs
                    .resident_peak_bytes
                    .filter(|&r| r > min.minimum_bytes)
                    .unwrap_or_else(|| {
                        min.minimum_bytes
                            .saturating_add(LLM_RESIDENT_SPECULATIVE_HEADROOM_BYTES)
                    });
                candidates.push(build_candidate(
                    LLM_RESIDENT_COMPOSITION_FEATURE_ID,
                    MemoryStrategy::Resident,
                    Some(resident_bytes),
                    min.basis,
                ));
            }
            candidates.push(build_candidate(
                LLM_OPTIMIZED_COMPOSITION_FEATURE_ID,
                optimized_strategy,
                Some(min.minimum_bytes),
                min.basis,
            ));
            let snapshot = MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(domain, budget_bytes, 0, 0, 0),
                MemoryCacheState::Cold,
            );
            let budget =
                SnapshotBackendBudget::single(inputs.backend, Ok(snapshot), 0, MarginPolicy::ZERO);
            let request = AdmissionRequest::new(
                inputs.route_id,
                inputs.backend,
                inputs.tier,
                domain,
                candidates,
            )
            .with_profile(&profile);
            let decision = AdmissionPipeline::admit_plan(&request, &budget);
            let AdmissionDecision::Admit(mut plan) = decision else {
                unreachable!(
                    "budget_bytes ({budget_bytes}) >= minimum_bytes ({}) must always admit",
                    min.minimum_bytes
                );
            };
            plan.minimum_bytes = Some(min.minimum_bytes);
            plan.minimum_basis = Some(min.basis);
            let selected_optimized = plan.selected_feature_id.as_deref()
                == Some(LLM_OPTIMIZED_COMPOSITION_FEATURE_ID)
                || !inputs.implements_optimization;
            let mut composition = if selected_optimized {
                LlmVlmComposition::optimized(inputs.explicit_kv_off)
            } else {
                LlmVlmComposition::resident(inputs.default_kv_compression)
            };
            if !inputs.implements_optimization {
                composition.layer_residency = gen_core::core_llm::LayerResidency::Resident;
            }
            record_admitted_memory_context(&plan);
            return Ok(LlmVlmAdmitted {
                plan,
                composition,
                warning: None,
            });
        }

        // Below minimum (D8 + E5): refuse ONLY where today's refusal rule refuses.
        if let Some(refusal) = inputs.legacy_refusal {
            return Err(refusal.with_minimum_context(
                min.model_id.clone(),
                min.tier.clone(),
                min.backend.clone(),
                min.minimum_bytes,
                budget_bytes,
                min.basis,
            ));
        }

        // Otherwise run in the optimized composition with the out-of-memory warning.
        let opt_candidate = build_candidate(
            LLM_OPTIMIZED_COMPOSITION_FEATURE_ID,
            optimized_strategy,
            Some(min.minimum_bytes),
            min.basis,
        );
        // Evaluate through AdmissionPipeline at the minimum envelope, then stamp the true live
        // budget snapshot and minimum provenance.
        let admit_snapshot = MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(domain, min.minimum_bytes, 0, 0, 0),
            MemoryCacheState::Cold,
        );
        let budget = SnapshotBackendBudget::single(
            inputs.backend,
            Ok(admit_snapshot),
            0,
            MarginPolicy::ZERO,
        );
        let request = AdmissionRequest::new(
            inputs.route_id,
            inputs.backend,
            inputs.tier,
            domain,
            vec![opt_candidate],
        )
        .with_profile(&profile);
        let AdmissionDecision::Admit(mut plan) = AdmissionPipeline::admit_plan(&request, &budget)
        else {
            unreachable!("D8 optimized-with-warning admission must always admit");
        };
        plan.minimum_bytes = Some(min.minimum_bytes);
        plan.minimum_basis = Some(min.basis);
        plan.budget_snapshot = Some(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(domain, budget_bytes, 0, 0, 0),
            MemoryCacheState::Cold,
        ));
        let warning = MemoryWarning::below_minimum(
            Some(min.model_id.clone()),
            Some(min.tier.clone()),
            Some(min.backend.clone()),
            domain,
            min.minimum_bytes,
            min.basis,
            budget_bytes,
            inputs.warning_phase,
        );
        record_admitted_memory_context(&plan);
        let mut composition = LlmVlmComposition::optimized(inputs.explicit_kv_off);
        if !inputs.implements_optimization {
            composition.layer_residency = gen_core::core_llm::LayerResidency::Resident;
        }
        return Ok(LlmVlmAdmitted {
            plan,
            composition,
            warning: Some(warning),
        });
    }

    // D3: no minimum or unavailable live budget -> honor legacy refusal if any, else admit default.
    if let Some(refusal) = inputs.legacy_refusal {
        return Err(refusal);
    }
    let default_candidate = build_candidate(
        if inputs.implements_optimization {
            LLM_RESIDENT_COMPOSITION_FEATURE_ID
        } else {
            LLM_OPTIMIZED_COMPOSITION_FEATURE_ID
        },
        MemoryStrategy::Resident,
        None,
        inputs.minimum.map_or(EvidenceBasis::Unpriced, |m| m.basis),
    );
    let probe = match inputs.live_budget_bytes {
        Some(avail) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(domain, avail, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        None => Err(BudgetUnavailable::new(
            domain,
            "llm_vlm_budget_unavailable",
            "LLM/VLM memory budget is unavailable",
        )),
    };
    let budget = SnapshotBackendBudget::single(inputs.backend, probe, 0, MarginPolicy::ZERO);
    let request = AdmissionRequest::new(
        inputs.route_id,
        inputs.backend,
        inputs.tier,
        domain,
        vec![default_candidate],
    )
    .with_profile(&profile);
    let AdmissionDecision::Admit(mut plan) = AdmissionPipeline::admit_plan(&request, &budget)
    else {
        unreachable!("legacy_ordinary posture admits unpriced/probe-unavailable LLM/VLM jobs");
    };
    plan.minimum_bytes = inputs.minimum.map(|m| m.minimum_bytes);
    plan.minimum_basis = inputs.minimum.map(|m| m.basis);
    record_admitted_memory_context(&plan);
    Ok(LlmVlmAdmitted {
        plan,
        composition: LlmVlmComposition::resident(inputs.default_kv_compression),
        warning: None,
    })
}

/// Pure, cfg-free classification of an LLM / VLM job's catalog-only pre-guard refusal rule
/// (`SW-7421` / `MMA-5`, `E3`, `D8`, `E10`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LlmVlmCatalogRefusalKind {
    TieredDescriber(&'static TieredDescriber, &'static str),
    Loop(&'static str),
    SenseNova,
}

fn classify_llm_vlm_catalog_refusal(
    job_type: &JobType,
    payload: &JsonObject,
) -> Option<LlmVlmCatalogRefusalKind> {
    fn trimmed(value: Option<&Value>) -> Option<&str> {
        value
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }
    fn variant_opt(payload: &JsonObject) -> Option<Option<&str>> {
        match payload.get("variant") {
            None | Some(Value::Null) => Some(None),
            Some(Value::String(s)) => Some(Some(s.as_str())),
            Some(_) => None,
        }
    }

    match job_type {
        JobType::DatasetBatchDescribe => {
            if payload.get("measureOnly").and_then(Value::as_bool) == Some(true) {
                return None;
            }
            let model = trimmed(payload.get("model"))
                .unwrap_or(sceneworks_core::dataset_batch_describe::VISION_CAPTIONER_REPO);
            if let Some(describer) = tiered_describer(Some(model)) {
                let tier = describer.resolve_tier(variant_opt(payload)?).ok()?;
                return Some(LlmVlmCatalogRefusalKind::TieredDescriber(describer, tier));
            }
            if model == loop_utility::MODEL_REPO {
                let tier = loop_utility::tier(trimmed(payload.get("variant"))).ok()?;
                return Some(LlmVlmCatalogRefusalKind::Loop(tier));
            }
            None
        }
        JobType::PromptRefine => {
            let task = sceneworks_core::request_validation::utility_validation::prompt_refine_task(
                payload.get("task").and_then(Value::as_str),
            );
            if task == "minimax_h3_image_expand" {
                return None;
            }
            let model = trimmed(payload.get("model"))?;
            if matches!(task, "image_describe" | "image_caption") {
                if let Some(describer) =
                    tiered_describer(Some(model)).filter(|d| d.floor_checked_from_image)
                {
                    let tier = describer.resolve_tier(variant_opt(payload)?).ok()?;
                    return Some(LlmVlmCatalogRefusalKind::TieredDescriber(describer, tier));
                }
            }
            if model == loop_utility::MODEL_REPO {
                let tier = loop_utility::tier(trimmed(payload.get("variant"))).ok()?;
                return Some(LlmVlmCatalogRefusalKind::Loop(tier));
            }
            None
        }
        JobType::TrainingCaption => {
            if payload.get("mode").and_then(Value::as_str) == Some("triggerOnly") {
                return None;
            }
            let captioner = payload.get("captioner").and_then(Value::as_str);
            let model = trimmed(payload.get("modelNameOrPath"));
            if captioner == Some(loop_utility::CAPTIONER) && model == Some(loop_utility::MODEL_REPO)
            {
                let tier = loop_utility::tier(trimmed(payload.get("variant"))).ok()?;
                return Some(LlmVlmCatalogRefusalKind::Loop(tier));
            }
            None
        }
        JobType::ImageVqa | JobType::ImageInterleave => Some(LlmVlmCatalogRefusalKind::SenseNova),
        _ => None,
    }
}

/// Format the established user-facing refusal message for a tiered describer (`ADM-4`, `SW-F394`).
pub(crate) fn format_tiered_describer_refusal(
    describer: &TieredDescriber,
    tier: &str,
    needed_gb: f64,
    available_gb: f64,
) -> String {
    let advice = if describer.tiers.first() == Some(&tier) {
        "It is the smallest tier, so choose another describer."
    } else {
        "Choose a smaller tier."
    };
    format!(
        "The {tier} tier of the {} needs {needed_gb:.1} GB of memory, but this worker has {available_gb:.1} GB for it. {advice}",
        describer.display_name()
    )
}

/// Format the established user-facing refusal message for SenseNova-Loop-9B (`ADM-4`).
pub(crate) fn format_loop_refusal(tier: &str, needed_gb: f64, available_gb: f64) -> String {
    format!(
        "{} {tier} needs {needed_gb:.1} GB of memory, but this worker has {available_gb:.1} GB available. Select a smaller installed tier.",
        loop_utility::MODEL_NAME
    )
}

/// Per-GPU Candle BF16 TP=2 floor (GiB) when `(job_type, payload, backend)` is a Candle BF16
/// tiered-describer request that supports tensor parallelism (`SW-7363` / Codex PR #3665 P1
/// `#4891474655`), or `None` otherwise.
///
/// Shares [`TieredDescriber::candle_bf16_tp2_per_gpu_gb`] with
/// `batch_describe_jobs::resolve_bf16_tp2_plan` so pre-guard topology checks stay in lockstep with
/// the describer's TP=2 resolver.
pub(crate) fn candle_bf16_tp2_per_gpu_floor_gb(
    job_type: &JobType,
    payload: &JsonObject,
    backend: &str,
) -> Option<f64> {
    if backend != "candle" {
        return None;
    }
    match classify_llm_vlm_catalog_refusal(job_type, payload)? {
        LlmVlmCatalogRefusalKind::TieredDescriber(describer, "bf16") => {
            describer.candle_bf16_tp2_per_gpu_gb()
        }
        _ => None,
    }
}

/// Today's-refusal-rule provider for all LLM and vision-language lanes (`SW-7421` / `MMA-5`,
/// `E3`, `D8`, `E10`).
///
/// - **CatalogOnly** (refuses before the source guard ONLY when today's catalog rule refuses):
///   - Tiered describers (`Qwen3.8-27B` and `Qwen4-35B-A3B` batch describe; `Qwen4-35B-A3B`
///     "Prompt from image").
///   - SenseNova-Loop-9B (`DatasetBatchDescribe`, `PromptRefine`, `TrainingCaption`).
///   - SenseNova-U1 (`ImageVqa`, `ImageInterleave`).
/// - **DeferredToLane** (no memory refusal today -> NEVER refuses, runs with `MemoryWarning`):
///   - `Rewrite`, `FilmPlan`, `Qwen3.8` "Prompt from image", MiniMax-H3 prompt expander,
///     `VisionCaptioner`, `JoyCaption`, `Anubis` prompt refine, `MagicPrompt`, `QwenImageRewrite`.
pub struct LlmVlmRefusalRuleProvider;

impl RefusalRuleProvider for LlmVlmRefusalRuleProvider {
    fn lane_id(&self) -> &'static str {
        "llm_vlm"
    }

    fn eligibility(
        &self,
        job_type: &JobType,
        payload: &JsonObject,
    ) -> Option<PreGuardRefusalEligibility> {
        if !matches!(
            job_type,
            JobType::DatasetBatchDescribe
                | JobType::PromptRefine
                | JobType::TrainingCaption
                | JobType::ImageVqa
                | JobType::ImageInterleave
        ) {
            return None;
        }
        if classify_llm_vlm_catalog_refusal(job_type, payload).is_some() {
            Some(PreGuardRefusalEligibility::CatalogOnly)
        } else {
            Some(PreGuardRefusalEligibility::DeferredToLane)
        }
    }

    fn evaluate_refusal(&self, ctx: &RefusalRuleContext<'_>) -> LegacyRefusalVerdict {
        let Some(kind) = classify_llm_vlm_catalog_refusal(ctx.job_type, ctx.payload) else {
            return LegacyRefusalVerdict::Allow;
        };
        let backend: &'static str = if ctx.minimum.backend == "mlx" {
            "mlx"
        } else {
            "candle"
        };
        match kind {
            LlmVlmCatalogRefusalKind::TieredDescriber(describer, tier) => {
                let needed_gb =
                    llm_vlm_catalog_floor_gb(ctx.payload, describer.model_id, backend, tier);
                let available_gb = ctx.total_capacity_bytes.map(bytes_to_gib);
                // SW-7363 / Codex PR #3665 P1 (#4891474655): Candle BF16 tiered describers with a
                // measured TP=2 per-GPU floor (Qwen3.8-27B @ 30 GiB, Qwen4-35B-A3B @ 40 GiB) can
                // run across two GPUs via `batch_describe_jobs::resolve_candle_bf16_tp2_admission`
                // even when a single card cannot hold the single-GPU BF16 floor. When 2+ eligible
                // GPUs are present and their per-card capacity covers `per_gpu_gb`, defer to the
                // TP=2 resolver instead of refusing pre-guard on the single-GPU floor.
                if backend == "candle"
                    && tier == "bf16"
                    && ctx.visible_devices >= 2
                    && describer
                        .candle_bf16_tp2_per_gpu_gb()
                        .is_some_and(|per_gpu_gb| {
                            available_gb.is_some_and(|avail| avail >= per_gpu_gb)
                        })
                {
                    return LegacyRefusalVerdict::Allow;
                }
                let decision = with_refusal_message(
                    admit_tiered_describer(backend, describer, tier, needed_gb, available_gb),
                    |_| {
                        format_tiered_describer_refusal(
                            describer,
                            tier,
                            needed_gb.unwrap_or(0.0),
                            available_gb.unwrap_or(0.0),
                        )
                    },
                );
                match decision {
                    AdmissionDecision::Refuse(refusal) => LegacyRefusalVerdict::Refuse(refusal),
                    _ => LegacyRefusalVerdict::Allow,
                }
            }
            LlmVlmCatalogRefusalKind::Loop(tier) => {
                let needed_gb = find_llm_vlm_manifest_entry(ctx.payload, loop_utility::MODEL_ID)
                    .and_then(|entry| entry.get(backend))
                    .and_then(|block| block.get("minMemoryGbByTier"))
                    .and_then(|tiers| tiers.get(tier))
                    .and_then(Value::as_f64);
                let available_gb = ctx.total_capacity_bytes.map(bytes_to_gib);
                let decision = with_refusal_message(
                    admit_loop_utility(backend, tier, needed_gb, available_gb),
                    |_| {
                        format_loop_refusal(
                            tier,
                            needed_gb.unwrap_or(0.0),
                            available_gb.unwrap_or(0.0),
                        )
                    },
                );
                match decision {
                    AdmissionDecision::Refuse(refusal) => LegacyRefusalVerdict::Refuse(refusal),
                    _ => LegacyRefusalVerdict::Allow,
                }
            }
            LlmVlmCatalogRefusalKind::SenseNova => {
                let target = resolve_llm_vlm_target(ctx.job_type, ctx.payload, backend);
                let model_id = target
                    .as_ref()
                    .map_or(ctx.minimum.model_id.as_str(), |t| t.model_id.as_str());
                let tier = target
                    .as_ref()
                    .map_or(ctx.minimum.tier.as_str(), |t| t.tier.as_str());
                let entry = find_llm_vlm_manifest_entry(ctx.payload, model_id);
                let (predicted_peak_gb, available_gb) = if backend == "mlx" {
                    let peak = entry.and_then(|e| e.get("mlx")).and_then(|block| {
                        block
                            .get("vramGbByTier")
                            .and_then(|tiers| tiers.get(tier))
                            .and_then(Value::as_f64)
                            .or_else(|| block.get("minMemoryGb").and_then(Value::as_f64))
                    });
                    (peak, ctx.total_capacity_bytes.map(bytes_to_gib))
                } else {
                    let peak =
                        entry.and_then(|e| llm_vlm_catalog_floor_gb_from_entry(e, "candle", tier));
                    // Candle SenseNova's legacy rule compares `vramGbByTier + HEADROOM_GB` against
                    // raw free VRAM (without double-subtracting `reserve_bytes`).
                    let raw_free_bytes = ctx.live_budget_bytes.map(|live| {
                        live.saturating_add(ctx.reserve_bytes)
                            .min(ctx.total_capacity_bytes.unwrap_or(u64::MAX))
                    });
                    (peak, raw_free_bytes.map(bytes_to_gib))
                };
                let decision = with_refusal_message(
                    admit_sensenova_direct(backend, tier, predicted_peak_gb, available_gb),
                    |_| {
                        if backend == "mlx" {
                            format!(
                                "SenseNova-U1 {tier} needs {:.1} GB of unified memory including headroom, but this Mac has {:.1} GB",
                                predicted_peak_gb.unwrap_or(0.0),
                                available_gb.unwrap_or(0.0)
                            )
                        } else {
                            match predicted_peak_gb {
                                None => format!(
                                    "SenseNova-U1 has no Candle memory declaration for its resolved {tier} tier"
                                ),
                                Some(peak) => format!(
                                    "SenseNova-U1 {tier} needs {peak:.1} GB of free VRAM including headroom, but only {:.1} GB is available",
                                    available_gb.unwrap_or(peak)
                                ),
                            }
                        }
                    },
                );
                match decision {
                    AdmissionDecision::Refuse(refusal) => LegacyRefusalVerdict::Refuse(refusal),
                    _ => LegacyRefusalVerdict::Allow,
                }
            }
        }
    }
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

/// Admit Kandinsky ImageSR 2.0 through [`AdmissionPipeline`] (`SW-7281`, admits probe-unavailable).
pub fn admit_kandinsky_imagesr(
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
                "kandinsky_imagesr_budget_unavailable",
                format!("Kandinsky ImageSR 2.0 {backend} total memory is unavailable"),
            )),
        ),
    };
    let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
    admit_single_stage_bytes(
        AdmissionRouteFamily::IrisRestoration,
        AdmissionPhase::Plan,
        sceneworks_core::kandinsky_imagesr::KANDINSKY_IMAGESR_MODEL_ID,
        backend,
        "bf16",
        "kandinsky_imagesr",
        domain,
        Some(need_b),
        EvidenceBasis::Floor,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Minimum-aware Kandinsky ImageSR 2.0 admission (`SW-7281`).
#[allow(clippy::too_many_arguments)]
pub fn admit_kandinsky_imagesr_with_minimum(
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
    let legacy = admit_kandinsky_imagesr(backend, needed_gb, reserve_gb, total_gb);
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
        sceneworks_core::kandinsky_imagesr::KANDINSKY_IMAGESR_MODEL_ID,
        backend,
        "bf16",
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
