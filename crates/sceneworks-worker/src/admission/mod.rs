//! Worker-side integration for the pure, cfg-free memory admission pipeline (`SW-7052` / `APP-4`).
//!
//! Routes real image generation jobs through two-phase admission (`Plan` before load, `Run`
//! against live worker-local cache/budget state immediately before execution) so execution
//! consumes precisely the admitted plan.

pub mod budget;
pub mod image;

pub use sceneworks_core::admission::{
    memory_decision_rung, parse_strategy_rung_key, route_admission_profile, stamp_memory_decision,
    strategy_rung_key, AdmissionDecision, AdmissionPhase, AdmissionPipeline, AdmissionRefusal,
    AdmissionRequest, AdmissionRouteFamily, AdmittedPlan, BackendBudget, BudgetDomain,
    BudgetUnavailable, CandidateFeature, DomainBudget, EvaluationOrder, EvictionCredit,
    EvidenceBasis, EvidenceCoverage, ExactReplayPin, FailurePosture, MarginPolicy,
    MemoryBudgetSnapshot, PricedPlan, PricingError, PricingOutcome, PricingPlan,
    RouteAdmissionProfile, RouteFailurePolicy, MEMORY_STRATEGY_KEY,
};

#[cfg(test)]
mod tests;
