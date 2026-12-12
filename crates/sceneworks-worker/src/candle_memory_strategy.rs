//! Candle image-provider adoption of the shared request-scoped memory selector.
//!
//! Static capability declarations never authorize an optimized request at a MEASURED grade. Exact
//! authoritative records from the packaged evidence bundle are the only measured optimized
//! candidates. Since sc-18097 (epic 18093 R1b, the candle mirror of sc-18096) every other
//! implemented optimized rung of a CERTIFIED artifact additionally carries a synthesized
//! ESTIMATE candidate — priced per rung through the image derivation law from the cell's measured
//! memory anchor where one exists (sc-22664, epic 22657 E4), else from the raw manifest
//! `vramGbByTier`/`sequentialPeakGb` rows, never a promised unmeasured saving — graded by the
//! shared selector behind the candle estimate margin
//! (`crate::ladder_margin_policy::CANDLE_RECAPTURE_SPREAD`; CUDA OOM is a recoverable `Err`, so the
//! margin is looser than MLX's). The ladder's operational reserve is charged ONCE, against the
//! selector budget (`crate::vram_gate::ladder_reserve_gb`: the measured idle baseline plus a named
//! margin), and never inside a candidate's peak. Any eligible measured candidate at the same rung
//! supersedes the estimate, so measured-current admission is byte-for-byte unchanged; an
//! UNCERTIFIED artifact gets no floors at all (the manifest rows describe the certified bytes,
//! not an imported checkpoint) and keeps its resident-estimate-only behavior.

#[cfg(test)]
use crate::memory_route_registry::SD35_REQUEST_EVIDENCE_REVISION;
pub(crate) use crate::memory_route_registry::{
    KOLORS_REQUEST_EVIDENCE_REVISION, PULID_FLUX_REQUEST_EVIDENCE_REVISION,
    SDXL_REQUEST_EVIDENCE_REVISION,
};
#[path = "candle_memory_strategy/receipts.rs"]
mod receipts;
pub(crate) use receipts::*;

#[path = "candle_memory_strategy/estimates.rs"]
mod estimates;
pub(crate) use estimates::*;

#[path = "candle_memory_strategy/evidence.rs"]
mod evidence;
pub(crate) use evidence::*;

#[path = "candle_memory_strategy/selection.rs"]
mod selection;
pub(crate) use selection::*;

use gen_core::{
    GenerationMemory, LoadSpec, MemoryBackend, MemoryCacheState, MemoryConformanceState,
    MemoryEvidence, MemoryEvidenceDimensions, MemoryEvidenceKey, MemoryGeometry, MemoryMode,
    MemoryNumericTier, MemoryParityContract, MemoryParityResult, MemoryRunContext, MemorySelection,
    MemoryStrategy, Precision, Quant,
};
use sceneworks_core::memory_anchor::sdxl_cuda_memory_endpoints::SdxlCudaMemoryEndpoints;
use sceneworks_core::memory_calibration::{
    Backend as CalibrationBackend, CalibrationBinding, EvidenceQuery, EvidenceVerdict,
    Geometry as CalibrationGeometry, LoadShapeKey, QualityResult, RequiredNullable, StrategyRung,
};
use serde_json::{Map as JsonObject, Value};
use sha2::Digest;

use crate::memory_strategy::{Budget, Candidate, RequestScope, Selection};
use crate::vram_gate::VramBudget;
use crate::{WorkerError, WorkerResult};

const BYTES_PER_GIB: f64 = crate::fit_gate::BYTES_PER_GIB;
const CHROMA_ADAPTER_OVERLAY_PREFIX: &str = "chroma.adapters.ordered-additive.sha256:";
const IDEOGRAM_ADAPTER_OVERLAY_PREFIX: &str = "ideogram.adapters.ordered-additive.sha256:";
const IDEOGRAM_TURBO_ADAPTER_PREFIX: &str = "ideogram.turbo-time.sha256:";
const IDEOGRAM_PID_PREFIX: &str = "ideogram.pid.flux2.sha256:";
const IDEOGRAM_PHYSICAL_RECEIPT_PREFIX: &str = "ideogram.physical.sha256:";
const SANA_PHYSICAL_RECEIPT_PREFIX: &str = "sana.candle.dense.physical.sha256:";
const SD35_PHYSICAL_RECEIPT_PREFIX: &str = "sd3.5.candle.physical.sha256:";
const SD35_ADAPTER_RECEIPT_PREFIX: &str = "sd3.5.adapters.ordered-additive.sha256:";

const KOLORS_PHYSICAL_RECEIPT_PREFIX: &str = "kolors.physical.sha256:";
const KOLORS_ADAPTER_RECEIPT_PREFIX: &str = "kolors.adapters.ordered.sha256:";
const KOLORS_IP_RECEIPT_PREFIX: &str = "kolors.ip.sha256:";
const KOLORS_CONTROL_RECEIPT_PREFIX: &str = "kolors.control.sha256:";
const KOLORS_PID_RECEIPT_PREFIX: &str = "kolors.pid.sdxl.sha256:";
const SDXL_OVERLAY_RECEIPT_DOMAIN: &str = "sdxl-candle-overlay-assembly-v1";
const SDXL_OVERLAY_RECEIPT_PREFIX: &str = "sdxl.overlay.ordered.sha256:";

/// The output pixel count the manifest's candle rows were MEASURED at: `candle.vramMeasuredPixels`,
/// or the rows' documented 1024x1024 when the block states none (every shipped candle block
/// states it; the fallback is the geometry the rows have always been read as).
pub(crate) const MANIFEST_ROW_DEFAULT_MEASURED_PIXELS: u64 = 1_048_576;

/// Build a contract-validated optimized [`CandleMemoryEvaluation`] when the Candle bespoke or
/// shared ladder has no fitting candidate of its own, yet the live VRAM budget covers the cell's
/// [`crate::admission::ComputedMinimum`] (`SW-7419` / `MMA-3`, `D4`, `E5`, `E6`).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn minimum_override_candle_evaluation(
    contract: &gen_core::MemoryProviderContract,
    tier_key: &str,
    request_mode: &str,
    overlay: Option<&str>,
    geometry: MemoryGeometry,
    has_reference: bool,
    use_pid: bool,
    has_phases: bool,
    budget: Option<VramBudget>,
    reserve_gb: f64,
    cache_state: MemoryCacheState,
    minimum: &crate::admission::ComputedMinimum,
    evidence_revision: &str,
) -> CandleMemoryEvaluation {
    let tier = MemoryNumericTier {
        precision: Precision::Bf16,
        quant: match tier_key {
            "q4" => Some(Quant::Q4),
            "q8" => Some(Quant::Q8),
            _ => None,
        },
        component_precision_floors: &[],
    };
    let anchor_selection = MemorySelection {
        strategy: minimum.optimized_strategy,
        parameters: minimum.optimized_parameters,
        tier,
    };
    let (selection, memory) = if contract.validate_selection(&anchor_selection).is_ok() {
        (
            anchor_selection,
            contract.generation_memory(&anchor_selection),
        )
    } else {
        let mut chosen: Option<(MemorySelection, Option<GenerationMemory>)> = None;
        for strategy in MemoryStrategy::ALL.into_iter().rev() {
            if !matches!(
                contract.capability(strategy).map(|cap| &cap.support),
                Some(gen_core::MemoryStrategySupport::Implemented)
            ) {
                continue;
            }
            let engaged = contract.engaged_composition(strategy);
            if let Some(params) = estimates::estimate_floor_parameters(contract, &engaged) {
                let candidate = MemorySelection {
                    strategy,
                    parameters: params,
                    tier,
                };
                if contract.validate_selection(&candidate).is_ok() {
                    chosen = Some((candidate, contract.generation_memory(&candidate)));
                    break;
                }
            }
        }
        chosen.unwrap_or_else(|| {
            let mem = (minimum.optimized_strategy != MemoryStrategy::Resident).then(|| {
                crate::admission::image::generation_memory_for_strategy(
                    minimum.optimized_strategy,
                    minimum.optimized_parameters,
                )
            });
            (anchor_selection, mem)
        })
    };
    let (calibration_abi, calibration_fingerprint) = contract
        .calibration
        .as_ref()
        .map_or((0, String::new()), |c| (c.abi, c.fingerprint.clone()));
    let mode = crate::memory_strategy::memory_mode_from_mode_key(request_mode);
    let predicted_peak_gb = minimum.minimum_bytes as f64 / BYTES_PER_GIB;
    let (total_bytes, committed_bytes, available_gb) = match budget {
        Some(b) => {
            let total_b = crate::admission::budget::gib_to_bytes_rounded(b.total_gb);
            let free_b = crate::admission::budget::gib_to_bytes_rounded(b.free_gb).min(total_b);
            (
                total_b,
                total_b.saturating_sub(free_b),
                (b.free_gb - reserve_gb).max(0.0),
            )
        }
        None => (0, 0, 0.0),
    };
    let reserve_bytes = crate::admission::budget::gib_to_bytes_rounded(reserve_gb);
    let optimization_authority = if !selection.strategy.is_optimized() {
        gen_core::MemoryOptimizationAuthority::Resident
    } else if minimum.basis == crate::admission::EvidenceBasis::Measured {
        gen_core::MemoryOptimizationAuthority::Calibrated
    } else {
        gen_core::MemoryOptimizationAuthority::Estimated
    };
    let basis = if minimum.basis == crate::admission::EvidenceBasis::Measured {
        crate::memory_strategy::CandidateBasis::Measured
    } else {
        crate::memory_strategy::CandidateBasis::EstimateAnchorDerived {
            lane: crate::memory_strategy::AnchorDerivationLane::Image,
        }
    };
    CandleMemoryEvaluation {
        ideogram46_receipt: None,
        memory,
        context: MemoryRunContext {
            selection,
            optimization_authority,
            calibration_abi,
            calibration_fingerprint,
            load_shape: contract.load_shape,
            mode,
            has_reference,
            use_pid,
            has_phases,
            geometry,
            reference_resources: None,
            overlay: overlay.map(str::to_owned),
            budget: gen_core::MemoryBudget {
                total_bytes,
                committed_bytes,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: reserve_bytes,
            },
            predicted_peak_bytes: minimum.minimum_bytes,
            cache_state,
            evidence_revision: minimum
                .source_anchor_id
                .clone()
                .unwrap_or_else(|| evidence_revision.to_owned()),
            low_res_start: None,
        },
        predicted_peak_gb,
        measured_endpoint_peak_bytes: None,
        warm_staged: None,
        basis,
        phase_peaks: None,
        admitted: AdmittedBudget {
            needed_gb: predicted_peak_gb,
            available_gb,
            reserve_gb,
        },
        prefix_kv_cache: None,
        peak_includes_reserve: false,
        admitted_peak_bytes: minimum.minimum_bytes,
        equivalent_candidates: Vec::new(),
    }
}

pub(crate) struct CandleMemoryEvaluation {
    pub memory: Option<GenerationMemory>,
    pub ideogram46_receipt: Option<String>,
    pub context: MemoryRunContext,
    pub predicted_peak_gb: f64,
    /// A literal endpoint's observed whole-run peak. Admission uncertainty and reserve are
    /// reported separately; an intermediate derived configuration carries no measured claim.
    pub measured_endpoint_peak_bytes: Option<u64>,
    /// The exact lower-peak staged candidate for a receipt-priced provider. A warm cache entry may
    /// already have been loaded under `Sequential` even when this request's least-cost cold
    /// selection is Resident. In that case the cache policy requires the tighter loaded shape; this
    /// pre-admitted sibling lets the caller preserve that shape without inventing a post-load rung.
    pub warm_staged: Option<CandleWarmStagedEvaluation>,
    /// What priced the selected candidate (sc-22664, E7): a measured record, an anchor
    /// derivation, or a floor.
    pub basis: crate::memory_strategy::CandidateBasis,
    /// The selected rung's three derived phase peaks (before the runtime overlay charge) when the
    /// law priced it; `None` for a measured record, the resident live estimate, or an unscaled
    /// row. `predicted_peak_gb` is their max plus the overlay — the number the selector graded.
    pub phase_peaks: Option<sceneworks_core::memory_anchor::AnchorDerivedPhases>,
    /// The selector's own admission figures, so telemetry agrees with the selector by
    /// construction rather than by re-derivation.
    pub admitted: AdmittedBudget,
    /// What the admission decided about the provider's prefix KV cache (epic 25899): `None` for
    /// every provider that prices none. A `Cached` plan is already written onto [`Self::memory`]
    /// and counted in `context.predicted_peak_bytes` / [`Self::predicted_peak_gb`].
    pub prefix_kv_cache: Option<crate::execution_planner::PrefixKvCachePlan>,
    /// True when the selected candidate's peak already embeds the structural pad (`HEADROOM_GB`)
    /// under `ReserveCharge::ExceptPadCarrying` (manifest-padded Resident or `EstimateFloor`),
    /// so the shared `AdmissionPipeline` must not subtract `reserve_gb` a second time (`ADM-7`).
    pub peak_includes_reserve: bool,
    /// Exact allowance-charged demand (`raw + policy allowance`) graded by the shared selector for
    /// the primary selected candidate, carried into `AdmissionPipeline` so Plan/Run admission
    /// preserves the selector's uncertainty headroom without a parallel formula.
    pub admitted_peak_bytes: u64,
    /// Additional structurally admissible `FeatureClass::Equivalent` rungs priced by the Candle
    /// ladder for this exact request (excluding the primary `context.selection`).
    pub equivalent_candidates: Vec<crate::admission::image::CandleEquivalentCandidate>,
}

/// The admission figures of one selected candle strategy (sc-22664).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AdmittedBudget {
    /// The admitted peak (raw peak plus the policy allowance), GiB.
    pub needed_gb: f64,
    /// The selector's effective budget: free minus the reserve, GiB.
    pub available_gb: f64,
    /// The operational reserve charged once against the budget (`vram_gate::ladder_reserve_gb`).
    pub reserve_gb: f64,
}

pub(crate) struct CandleWarmStagedEvaluation {
    pub memory: GenerationMemory,
    pub context: MemoryRunContext,
}

struct RequestModeBinding {
    mode: MemoryMode,
    /// Catalog/matrix axis used to find the entry-specific calibration binding.
    calibration_key: String,
    /// Typed gen-core key used by the exact request scope (`MemoryMode::as_key`).
    scope_key: String,
}

/// One synthesized estimate candidate of the candle ladder (sc-22664): the rung, its evidence
/// row, the basis that priced it, and — where the law priced it — the three derived phase peaks
/// the admission telemetry reports (E7).
#[derive(Clone, Debug)]
pub(crate) struct EstimateCandidate {
    pub selection: MemorySelection,
    pub evidence: MemoryEvidence,
    pub basis: crate::memory_strategy::CandidateBasis,
    /// The derived conditioning / denoise / decode peaks BEFORE the runtime overlay charge, when
    /// the candidate was priced through `MemoryAnchor::derive_phase_peaks` (from a measured anchor
    /// or from the manifest row as a pseudo-anchor). `None` for an unscaled row and for the
    /// resident clamp.
    pub phase_peaks: Option<sceneworks_core::memory_anchor::AnchorDerivedPhases>,
}

/// The anchor store and architecture facts the candle ladder prices from (sc-22664).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CandleLadderAnchors<'a> {
    pub store: Option<&'a sceneworks_core::memory_anchor::MemoryAnchorStore>,
    /// The facts the law scales its residues by. From the contract in production
    /// ([`architecture_facts_from_contract`], the one worker-edge seam shared with the MLX and
    /// video lanes, which translates the contract's own `architecture_facts` block axis by axis
    /// since sc-22667); a fixture may state the model's facts directly.
    ///
    /// [`architecture_facts_from_contract`]: crate::video_admission::architecture_facts_from_contract
    pub facts: sceneworks_core::memory_anchor::ArchitectureFacts,
}

#[cfg(test)]
mod tests;
