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
    DomainBudget, EvidenceBasis, LegacyRefusalVerdict, MarginPolicy, MemoryBudgetSnapshot,
    PreGuardRefusalEligibility, RefusalRuleContext, RefusalRuleProvider,
};
use sceneworks_core::contracts::{JobType, JsonObject};
use sceneworks_core::training::iris::is_iris_training_kernel;
use sceneworks_core::training::TrainingConfig;
use serde::Deserialize;
use serde_json::Value;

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

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct IrisPlanTargetSubset {
    kernel: String,
    base_model: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct IrisPlanSubset {
    target: IrisPlanTargetSubset,
    config: TrainingConfig,
}

fn parse_iris_plan_subset(payload: &JsonObject) -> Option<IrisPlanSubset> {
    if payload
        .get("dryRun")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return None;
    }
    let plan: IrisPlanSubset = serde_json::from_value(payload.get("plan")?.clone()).ok()?;
    is_iris_training_kernel(&plan.target.kernel).then_some(plan)
}

/// Today's-refusal-rule provider for Iris-3B training (`SW-7417`, `E3`, `E10`).
///
/// Iris training's legacy refusal rule reads only catalog data (`IRIS_MEMORY_FLOORS_GIB`,
/// `ranks_per_device`, REPA teacher, activation checkpointing, and host capacity), so it is
/// classified [`PreGuardRefusalEligibility::CatalogOnly`] and evaluates directly before the
/// source guard, downloader, and evictor.
pub struct IrisTrainingRefusalRuleProvider;

impl RefusalRuleProvider for IrisTrainingRefusalRuleProvider {
    fn lane_id(&self) -> &'static str {
        "training_iris"
    }

    fn eligibility(
        &self,
        job_type: &JobType,
        payload: &JsonObject,
    ) -> Option<PreGuardRefusalEligibility> {
        if !matches!(job_type, JobType::LoraTrain) {
            return None;
        }
        parse_iris_plan_subset(payload).map(|_| PreGuardRefusalEligibility::CatalogOnly)
    }

    fn evaluate_refusal(&self, ctx: &RefusalRuleContext<'_>) -> LegacyRefusalVerdict {
        let Some(plan) = parse_iris_plan_subset(ctx.payload) else {
            return LegacyRefusalVerdict::Allow;
        };
        let lane = if ctx.minimum.backend == "mlx" {
            "mlx"
        } else {
            "candle"
        };
        let capacity_gib = ctx.total_capacity_bytes.map(super::budget::bytes_to_gib);
        match admit_iris_training_worker(
            lane,
            &plan.target.base_model,
            &plan.config,
            ctx.visible_devices,
            capacity_gib,
        ) {
            AdmissionDecision::Refuse(refusal) => LegacyRefusalVerdict::Refuse(refusal),
            AdmissionDecision::Admit(_) | AdmissionDecision::NotRouted { .. } => {
                LegacyRefusalVerdict::Allow
            }
        }
    }
}

/// Deferred-to-lane refusal-rule provider for image jobs (`SW-7417`, `D8`, `D12`, `E3`).
///
/// Candle and MLX image refusal rules read installed tiers / model files / loaded provider
/// contracts, so pre-guard never refuses them early: below-minimum requests emit a job warning
/// and continue to today's decision point unchanged.
pub struct ImageDeferredRefusalRuleProvider;

impl RefusalRuleProvider for ImageDeferredRefusalRuleProvider {
    fn lane_id(&self) -> &'static str {
        "image_deferred"
    }

    fn eligibility(
        &self,
        job_type: &JobType,
        _payload: &JsonObject,
    ) -> Option<PreGuardRefusalEligibility> {
        matches!(
            job_type,
            JobType::ImageGenerate
                | JobType::ImageEdit
                | JobType::ImageDetail
                | JobType::ImageUpscale
                | JobType::ImageDepth
                | JobType::ImageDlss5
                | JobType::VectorGenerate
        )
        .then_some(PreGuardRefusalEligibility::DeferredToLane)
    }

    fn evaluate_refusal(&self, _ctx: &RefusalRuleContext<'_>) -> LegacyRefusalVerdict {
        LegacyRefusalVerdict::Allow
    }
}
