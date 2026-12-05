//! Unified training admission decisions (worker & API submit-time) through [`AdmissionPipeline`]
//! (`SW-7054` / `APP-4`).
//!
//! Covers:
//! - Worker-side Iris-3B training floor admission (`AdmissionRouteFamily::TrainingIrisWorker`).
//! - API submit-time Iris-3B training preflight (`AdmissionRouteFamily::TrainingIrisApiSubmit`),
//!   replacing bare `Option<String>` (`iris_plan_memory_error`) with typed [`AdmissionDecision`] /
//!   [`AdmissionRefusal`] (`ADM-1`, `ADM-4`, `ADM-8`).

use gen_core::{MemoryCacheState, MemoryStrategy};
use sceneworks_core::admission::{
    AdmissionDecision, AdmissionPhase, AdmissionRouteFamily, BudgetDomain, BudgetUnavailable,
    DomainBudget, EvidenceBasis, MarginPolicy, MemoryBudgetSnapshot,
};
use sceneworks_core::training::TrainingConfig;

use super::budget::gib_to_bytes_rounded;
use super::image::SnapshotBackendBudget;
use super::{admit_single_stage_bytes, with_refusal_message};

/// Evaluate a single Iris training floor row against a probed capacity (GiB) through
/// [`AdmissionPipeline`] using `family` (`TrainingIrisWorker` or `TrainingIrisApiSubmit`).
///
/// Preserves the exact Iris floor math (`usable = capacity_gib - reserve`, `usable + 0.05 < floor`)
/// and fail-closed posture on missing floor rows or unreadable host capacity (`ADM-7`, `ADM-8`).
#[allow(clippy::too_many_arguments)]
pub fn admit_iris_training_floor(
    family: AdmissionRouteFamily,
    lane: &'static str,
    route_id: &str,
    stage_id: &str,
    floor_gib: Option<u32>,
    capacity_gib: Option<f64>,
    reserve_gib: f64,
    missing_row_message: impl FnOnce() -> String,
    unavailable_budget_message: impl FnOnce() -> String,
    shortfall_message: impl FnOnce(f64, f64, f64) -> String,
) -> AdmissionDecision {
    let domain = if lane == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let (needed_bytes, probe) = match (floor_gib, capacity_gib) {
        (Some(floor), Some(capacity)) => {
            let usable = capacity - reserve_gib;
            let reserve_bytes = gib_to_bytes_rounded(reserve_gib);
            let total_bytes = gib_to_bytes_rounded(capacity);
            let avail_bytes = total_bytes.saturating_sub(reserve_bytes);
            let mut need_bytes = gib_to_bytes_rounded(f64::from(floor));
            // Match `iris_training::under_floor`: `(usable + 0.05 < floor_gib)`.
            let under = usable + 0.05 < f64::from(floor);
            if under {
                if need_bytes <= avail_bytes {
                    need_bytes = avail_bytes.saturating_add(1);
                }
            } else if need_bytes > avail_bytes {
                need_bytes = avail_bytes;
            }
            (
                Some(need_bytes),
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, total_bytes, 0, 0, reserve_bytes),
                    MemoryCacheState::Cold,
                )),
            )
        }
        (Some(floor), None) => (
            Some(gib_to_bytes_rounded(f64::from(floor))),
            Err(BudgetUnavailable::new(
                domain,
                "iris_training_capacity_unavailable",
                format!("Iris training capacity could not be read on {lane}"),
            )),
        ),
        (None, Some(capacity)) => {
            let reserve_bytes = gib_to_bytes_rounded(reserve_gib);
            let total_bytes = gib_to_bytes_rounded(capacity);
            (
                None,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, total_bytes, 0, 0, reserve_bytes),
                    MemoryCacheState::Cold,
                )),
            )
        }
        (None, None) => (
            None,
            Err(BudgetUnavailable::new(
                domain,
                "iris_training_capacity_unavailable",
                format!("Iris training capacity could not be read on {lane}"),
            )),
        ),
    };
    let budget = SnapshotBackendBudget::single(lane, probe, 0, MarginPolicy::ZERO);
    let decision = admit_single_stage_bytes(
        family,
        AdmissionPhase::Plan,
        route_id,
        lane,
        "iris_floor",
        stage_id,
        domain,
        needed_bytes,
        if floor_gib.is_some() {
            EvidenceBasis::Floor
        } else {
            EvidenceBasis::Unpriced
        },
        MemoryStrategy::Resident,
        &budget,
    );
    with_refusal_message(decision, |refusal| {
        if floor_gib.is_none() {
            missing_row_message()
        } else if refusal.reason_code == "budget_probe_unavailable" {
            unavailable_budget_message()
        } else {
            let capacity = capacity_gib.unwrap_or(0.0);
            let usable = capacity - reserve_gib;
            shortfall_message(capacity, usable, reserve_gib)
        }
    })
}

/// Worker-side Iris-3B training admission through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::TrainingIrisWorker`).
pub fn admit_iris_training_worker(
    lane: &'static str,
    base_model: &str,
    config: &TrainingConfig,
    devices: u64,
    capacity_gib: Option<f64>,
) -> AdmissionDecision {
    crate::iris_training::iris_plan_memory_decision(
        AdmissionRouteFamily::TrainingIrisWorker,
        lane,
        base_model,
        config,
        devices,
        capacity_gib,
    )
}

/// API submit-time Iris-3B training admission through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::TrainingIrisApiSubmit`).
///
/// On co-located macOS (`mlx`), evaluates against the local Mac's unified memory and returns a
/// typed [`AdmissionDecision::Refuse`] when undersized or missing a floor row. Off-macOS
/// (`candle`), defers device-VRAM enforcement to the worker that claims the job (returning
/// `AdmissionDecision::Admit` under `TrainingIrisApiSubmit`'s `candle` posture).
pub fn admit_iris_training_api(base_model: &str, config: &TrainingConfig) -> AdmissionDecision {
    #[cfg(target_os = "macos")]
    {
        let capacity = crate::admission::budget::probe_mlx_total_unified_gib().ok();
        crate::iris_training::iris_plan_memory_decision(
            AdmissionRouteFamily::TrainingIrisApiSubmit,
            "mlx",
            base_model,
            config,
            1,
            capacity,
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (base_model, config);
        // Off-Mac API defers VRAM admission to the worker that claims the job (`TrainingIrisApiSubmit`
        // candle posture: `AdmitOnProbeUnavailable`).
        let probe = SnapshotBackendBudget::single(
            "candle",
            Err(BudgetUnavailable::new(
                BudgetDomain::DeviceVram,
                "api_remote_worker_deferred",
                "off-Mac API defers Candle VRAM admission to the claiming worker",
            )),
            0,
            MarginPolicy::ZERO,
        );
        admit_single_stage_bytes(
            AdmissionRouteFamily::TrainingIrisApiSubmit,
            AdmissionPhase::Plan,
            base_model,
            "candle",
            "iris_floor",
            "iris_training_api_submit",
            BudgetDomain::DeviceVram,
            None,
            EvidenceBasis::Unpriced,
            MemoryStrategy::Resident,
            &probe,
        )
    }
}
