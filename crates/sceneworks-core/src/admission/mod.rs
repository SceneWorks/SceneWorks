//! Pure, cfg-free memory admission pipeline core (`SW-7052` / `APP-4`).
//!
//! Covers `ADM-1..8`, `MEM-3`, `MEM-4`, `DEC-8`, `OPT-6`, `OPT-8`, and `B4` (§6.12):
//! - Byte-denominated budget vocabulary and mockable [`BackendBudget`] trait (`budget`).
//! - Explicit per-`(backend × evidence basis)` per-route [`FailurePosture`] (`posture`).
//! - Multi-phase, multi-stream, alias-deduplicated [`PricingPlan`] built on
//!   [`gen_core::RequestLiveSetPlan`] (`pricing`).
//! - Equivalent-only feature selection guard (`MEM-4` / `DEC-8`) and exact-replay rung lock
//!   (`OPT-6`) (`features`).
//! - Typed [`AdmissionRefusal`] formatted once (`ADM-4`) and canonical [`stamp_memory_decision`]
//!   (`ADM-5` / `OPT-8`) (`decision`).
//! - Two-phase [`AdmissionPipeline`] (`Plan` before load, `Run` in-cache recheck) (`pipeline`).
//!
//! Deliberately carries zero `#[cfg(target_os = ...)]` or backend-feature gates and zero OS
//! version/build checks so every platform and CI lane compiles and verifies the exact same code.

mod budget;
mod decision;
mod features;
pub mod h3_continuity;
pub mod ltx_continuity;
pub mod ltx_guides;
mod minimum;
mod pipeline;
mod posture;
mod pricing;
pub mod video_windows;

pub use budget::{
    BackendBudget, BudgetDomain, BudgetDomainDto, BudgetUnavailable, DomainBudget, EvictionCredit,
    MarginPolicy, MemoryBudgetSnapshot,
};
pub use decision::{
    memory_decision_rung, stamp_memory_decision, stamp_memory_strategy_rung,
    stamp_memory_strategy_rung_with_minimum, AdmissionDecision, AdmissionRefusal, AdmissionRequest,
    AdmittedPlan, MemoryWarning, MemoryWarningPhase, MEMORY_STRATEGY_KEY,
};
pub use features::{
    discover_equivalent_candidates, parse_strategy_rung_key, strategy_rung_key, CandidateFeature,
    DiscoveredEquivalentCandidates, ExactReplayPin,
};
pub use minimum::{
    canonical_anchor_model_for_family, compute_image_cell_minimum,
    compute_image_cell_minimum_with_manifest, compute_training_resident_peak_bytes,
    declared_activation_gb_per_megapixel, declared_image_activation_overlay_bytes,
    declared_staged_area_floor_bytes, evaluate_pre_guard_minimum, evaluate_pre_guard_with_minimum,
    evaluate_submit_capacity_minimum, evaluate_submit_capacity_with_minimum,
    extract_imported_checkpoint_family, extract_imported_checkpoint_weight_bytes,
    extract_llm_vlm_scale_request, extract_payload_overlay_bytes, find_llm_vlm_manifest_entry,
    is_imported_checkpoint_transformer_only, llm_vlm_catalog_floor_gb,
    llm_vlm_catalog_floor_gb_from_entry, measured_sequential_peak_gb,
    payload_has_exact_replay_memory_pin, resolve_llm_vlm_target,
    resolve_resident_video_peak_from_store, resolve_video_minimum_from_store,
    resolve_video_minimum_from_store_with_manifest, yue2_anchor_mode, AudioMinimumProvider,
    ComputedMinimum, HostCapacity, ImageCellMinimumRequest, ImageMinimumProvider,
    IrisTrainingMinimumProvider, LegacyRefusalVerdict, LlmVlmMinimumProvider, LlmVlmTarget,
    MinimumJobKind, MinimumLookupContext, MinimumProvider, MinimumRegistry, MinimumReserveRule,
    MinimumResolution, OtherModelMinimumProvider, PreGuardDecision, PreGuardRefusalEligibility,
    RefusalRuleContext, RefusalRuleProvider, ResolvedVideoAnchorMinimum, SubmitCapacityDecision,
    TrainingMinimumProvider, VideoMinimumProvider, VideoMinimumQuery,
    DECLARED_ACTIVATION_FLOOR_PIXELS,
};
pub use pipeline::AdmissionPipeline;
pub use posture::{
    route_admission_profile, AdmissionPhase, AdmissionRouteFamily, EvaluationOrder, EvidenceBasis,
    EvidenceCoverage, FailurePosture, RouteAdmissionProfile, RouteFailurePolicy,
};
pub use pricing::{PricedPlan, PricingError, PricingOutcome, PricingPlan};

#[cfg(test)]
mod decision_diff_tests;
#[cfg(test)]
mod tests;
