//! Unified training admission decisions (worker & API submit-time) through [`AdmissionPipeline`]
//! (`SW-7054` / `APP-4`).
//!
//! Covers:
//! - Worker-side Iris-3B training floor admission (`AdmissionRouteFamily::TrainingIrisWorker`).
//! - API submit-time Iris-3B training preflight (`AdmissionRouteFamily::TrainingIrisApiSubmit`),
//!   replacing bare `Option<String>` (`iris_plan_memory_error`) with typed [`AdmissionDecision`] /
//!   [`AdmissionRefusal`] (`ADM-1`, `ADM-4`, `ADM-8`).

use sceneworks_core::admission::{AdmissionDecision, AdmissionRouteFamily};
use sceneworks_core::training::TrainingConfig;

pub use sceneworks_core::iris_training::{admit_iris_training_api, admit_iris_training_floor};

/// Worker-side Iris-3B training admission through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::TrainingIrisWorker`).
pub fn admit_iris_training_worker(
    lane: &'static str,
    base_model: &str,
    config: &TrainingConfig,
    devices: u64,
    capacity_gib: Option<f64>,
) -> AdmissionDecision {
    sceneworks_core::iris_training::iris_plan_memory_decision(
        AdmissionRouteFamily::TrainingIrisWorker,
        lane,
        base_model,
        config,
        devices,
        capacity_gib,
    )
}
