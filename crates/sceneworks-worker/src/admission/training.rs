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

/// Deferred-to-lane refusal-rule provider for non-Iris training jobs (`SW-7422` / `MMA-6`,
/// `D8`, `E3`).
///
/// Non-Iris LoRA training (every trainable family), non-Iris full fine-tune, and ControlNet
/// training (`JobType::ControlTraining`) have no legacy memory refusal today. Under `D8`, a
/// below-minimum request on these lanes emits a job memory warning and runs in the optimized
/// composition — it is never newly refused.
pub struct TrainingDeferredRefusalRuleProvider;

impl RefusalRuleProvider for TrainingDeferredRefusalRuleProvider {
    fn lane_id(&self) -> &'static str {
        "training_deferred"
    }

    fn eligibility(
        &self,
        job_type: &JobType,
        payload: &JsonObject,
    ) -> Option<PreGuardRefusalEligibility> {
        match job_type {
            JobType::ControlTraining => Some(PreGuardRefusalEligibility::DeferredToLane),
            JobType::LoraTrain => {
                if parse_iris_plan_subset(payload).is_some() {
                    None
                } else {
                    Some(PreGuardRefusalEligibility::DeferredToLane)
                }
            }
            _ => None,
        }
    }

    fn evaluate_refusal(&self, _ctx: &RefusalRuleContext<'_>) -> LegacyRefusalVerdict {
        LegacyRefusalVerdict::Allow
    }
}

/// Composition selected by training admission (`SW-7422` / `MMA-6`, `E5`, `E6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainingCompositionSelection {
    /// Live budget covers the resident peak (or no tighter composition is needed): keep the
    /// submitted training config as-is.
    Resident,
    /// Live budget covers only the optimized composition (or is below minimum running with the
    /// warning): engage the engine's equivalent training memory savings (`gradient_checkpointing`
    /// or Iris full `activation_checkpointing`, plus cached latents/text embeddings).
    Optimized,
}

/// Pre-guard training admission outcome threaded from the worker pre-guard check into training
/// execution (`SW-7422` / `MMA-6`, `D4`, `E5`, `E6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingExecutionAdmission {
    /// Composition selected from the claiming worker's live budget, `ComputedMinimum`, and scaled
    /// resident peak when available (`E5`, `E6`).
    pub composition: TrainingCompositionSelection,
    /// `true` when the claiming worker's live budget covered a resolved minimum (`Fits`),
    /// activating `D4` ("at or above the minimum, no memory refusal at any phase").
    pub admitted_at_minimum: bool,
}

impl Default for TrainingExecutionAdmission {
    fn default() -> Self {
        Self {
            composition: TrainingCompositionSelection::Resident,
            admitted_at_minimum: false,
        }
    }
}

/// Derive [`TrainingExecutionAdmission`] from the claiming worker's pre-guard [`PreGuardDecision`]
/// and optional scaled resident peak (`SW-7422` / `MMA-6`, `D4`, `E5`, `E6`).
pub fn training_execution_admission_from_pre_guard(
    decision: &sceneworks_core::admission::PreGuardDecision,
    resident_peak_bytes: Option<u64>,
) -> TrainingExecutionAdmission {
    match decision {
        sceneworks_core::admission::PreGuardDecision::Fits {
            minimum,
            live_budget_bytes,
        } => TrainingExecutionAdmission {
            composition: select_training_composition(
                minimum,
                resident_peak_bytes,
                *live_budget_bytes,
            ),
            admitted_at_minimum: true,
        },
        sceneworks_core::admission::PreGuardDecision::Warn { minimum, warning } => {
            TrainingExecutionAdmission {
                composition: select_training_composition(
                    minimum,
                    resident_peak_bytes,
                    warning.budget_bytes,
                ),
                admitted_at_minimum: false,
            }
        }
        sceneworks_core::admission::PreGuardDecision::Abstain { .. }
        | sceneworks_core::admission::PreGuardDecision::Refuse { .. } => {
            TrainingExecutionAdmission::default()
        }
    }
}

/// Choose between the resident and optimized training compositions for a given live budget (`E5`,
/// `E6`).
pub fn select_training_composition(
    minimum: &sceneworks_core::admission::ComputedMinimum,
    resident_peak_bytes: Option<u64>,
    live_budget_bytes: u64,
) -> TrainingCompositionSelection {
    if live_budget_bytes < minimum.minimum_bytes {
        return TrainingCompositionSelection::Optimized;
    }
    match resident_peak_bytes {
        Some(resident) if live_budget_bytes < resident => TrainingCompositionSelection::Optimized,
        Some(_) => TrainingCompositionSelection::Resident,
        None => {
            // When no resident anchor peak is recorded, an anchor-backed minimum (e.g. an
            // optimized anchor without a paired resident anchor) or a live budget right at the
            // minimum cannot prove the resident composition fits, so select Optimized (`E5`, `E6`).
            if minimum.source_anchor_id.is_some()
                || matches!(
                    minimum.basis,
                    EvidenceBasis::Measured | EvidenceBasis::AnchorDerived
                )
                || live_budget_bytes <= minimum.minimum_bytes
            {
                TrainingCompositionSelection::Optimized
            } else {
                TrainingCompositionSelection::Resident
            }
        }
    }
}

/// Engage the engine's equivalent memory optimizations on `config` when training admission
/// selects [`TrainingCompositionSelection::Optimized`] (`SW-7422` / `MMA-6`, `E6`).
///
/// Returns `true` when any field on `config` was updated:
/// - Non-Iris LoRA, full fine-tune, and ControlNet: enables `gradient_checkpointing`,
///   `cache_latents`, and `cache_text_embeddings`.
/// - Iris Depth / Restoration (`iris_3b_depth`, `iris_3b_restore`): enables
///   `gradient_checkpointing` on lanes that implement it (`iris_gradient_checkpointing_lanes`).
/// - Iris Generation (`iris_3b`): never sets `gradient_checkpointing` (the trainer refuses the
///   shared toggle); for full runs, sets `model_options["iris"]["activation_checkpointing"] =
///   "full"` when currently unset, `"none"`, or `"selective_layer"`, and clears any stale
///   `ac_selective_every` key.
pub fn apply_optimized_training_composition(
    config: &mut gen_core::TrainingConfig,
    plan: &sceneworks_core::training::TrainingPlan,
    lane: &str,
) -> bool {
    use sceneworks_core::training::iris::{
        iris_gradient_checkpointing_lanes, is_iris_training_kernel, IrisObjective,
    };

    if is_iris_training_kernel(&plan.target.kernel) {
        let Some(objective) = IrisObjective::from_base_model(&plan.target.base_model) else {
            return false;
        };
        match objective {
            IrisObjective::Generation => {
                if !config.full_finetune {
                    return false;
                }
                let iris = config
                    .model_options
                    .entry("iris".to_owned())
                    .or_insert_with(|| serde_json::json!({}));
                let Some(iris_obj) = iris.as_object_mut() else {
                    return false;
                };
                let current = iris_obj
                    .get("activation_checkpointing")
                    .and_then(Value::as_str);
                if matches!(current, None | Some("none" | "selective_layer")) {
                    iris_obj.insert("activation_checkpointing".to_owned(), Value::from("full"));
                    iris_obj.remove("ac_selective_every");
                    return true;
                }
                false
            }
            IrisObjective::Depth | IrisObjective::Restoration => {
                if iris_gradient_checkpointing_lanes(objective).contains(&lane)
                    && !config.gradient_checkpointing
                {
                    config.gradient_checkpointing = true;
                    return true;
                }
                false
            }
        }
    } else {
        let mut changed = false;
        if !config.gradient_checkpointing {
            config.gradient_checkpointing = true;
            changed = true;
        }
        if !config.cache_latents {
            config.cache_latents = true;
            changed = true;
        }
        if !config.cache_text_embeddings {
            config.cache_text_embeddings = true;
            changed = true;
        }
        changed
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

#[cfg(test)]
mod tests {
    use super::*;
    use sceneworks_core::admission::{
        evaluate_pre_guard_minimum, ComputedMinimum, MinimumJobKind, MinimumLookupContext,
        MinimumRegistry, MinimumReserveRule, PreGuardDecision,
    };
    use sceneworks_core::memory_anchor::load_memory_anchors;
    use sceneworks_core::training::{
        builtin_training_targets, TrainingPlan, TrainingPlanDataset, TrainingPlanOutput,
        TrainingPlanTarget, TrainingProvenance,
    };
    use serde_json::json;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn training_payload(
        kernel: &str,
        base_model: &str,
        resolution: u32,
        advanced: Value,
    ) -> JsonObject {
        json!({
            "dryRun": false,
            "plan": {
                "target": {
                    "kernel": kernel,
                    "baseModel": base_model
                },
                "config": {
                    "rank": 16,
                    "alpha": 16,
                    "learningRate": 0.0001,
                    "steps": 100,
                    "batchSize": 1,
                    "gradientAccumulation": 1,
                    "resolution": resolution,
                    "saveEvery": 50,
                    "seed": 42,
                    "optimizer": "adamw",
                    "advanced": advanced
                }
            }
        })
        .as_object()
        .cloned()
        .unwrap()
    }

    #[test]
    fn training_deferred_provider_classifies_non_iris_lora_full_and_controlnet() {
        let provider = TrainingDeferredRefusalRuleProvider;
        let lora = training_payload(
            "z_image_lora",
            "z_image_turbo",
            512,
            json!({ "networkType": "lora" }),
        );
        let full = training_payload("sdxl_lora", "sdxl", 1024, json!({ "networkType": "full" }));
        let control = training_payload("krea_control", "krea_2_raw", 1024, json!({}));
        let iris = training_payload(
            sceneworks_core::training::iris::IRIS_TRAINING_KERNEL,
            "iris_3b",
            512,
            json!({ "networkType": "full" }),
        );

        assert_eq!(
            provider.eligibility(&JobType::LoraTrain, &lora),
            Some(PreGuardRefusalEligibility::DeferredToLane)
        );
        assert_eq!(
            provider.eligibility(&JobType::LoraTrain, &full),
            Some(PreGuardRefusalEligibility::DeferredToLane)
        );
        assert_eq!(
            provider.eligibility(&JobType::ControlTraining, &control),
            Some(PreGuardRefusalEligibility::DeferredToLane)
        );
        assert_eq!(provider.eligibility(&JobType::LoraTrain, &iris), None);
    }

    #[test]
    fn ac2_iris_anchor_exceeding_budget_warns_when_table_admits_and_refuses_when_table_refuses() {
        // Anchor says iris_3b full@512 on Candle needs 86 GiB (raw peak).
        // Old table (`CANDLE_FULL_512`) has a 79 GiB floor (admits an 82 GiB card, refuses a 76 GiB card).
        let store = load_memory_anchors(
            &json!({
                "schemaVersion": 1,
                "anchors": [],
                "trainingAnchors": [
                    {
                        "id": "train:iris_3b:candle:full:opt",
                        "modelId": "iris_3b",
                        "kernel": "iris_train",
                        "backend": "candle",
                        "mode": "full",
                        "anchorRole": "optimized",
                        "gradientCheckpointing": false,
                        "anchorWidth": 512,
                        "anchorHeight": 512,
                        "anchorBatchSize": 1,
                        "peakBytes": 86 * GIB,
                        "activationBytesAtAnchor": 8 * GIB,
                        "repaTeacherBytes": 4 * GIB
                    }
                ]
            })
            .to_string(),
        )
        .expect("store parses");

        let registry = MinimumRegistry::default_providers();
        let iris_provider = IrisTrainingRefusalRuleProvider;
        let deferred_provider = TrainingDeferredRefusalRuleProvider;
        let providers: [&dyn RefusalRuleProvider; 2] = [&iris_provider, &deferred_provider];

        let payload = training_payload(
            sceneworks_core::training::iris::IRIS_TRAINING_KERNEL,
            "iris_3b",
            512,
            json!({ "networkType": "full" }),
        );
        let ctx = MinimumLookupContext::new(&JobType::LoraTrain, &payload, "candle", Some(&store));
        let reserve = crate::admission::budget::candle_vram_reserve_bytes();

        // 82 GiB card: usable 80 GiB < 86 GiB anchor, but 82 GiB >= 79 GiB table => MUST WARN, NOT REFUSE!
        let card_82 = SnapshotBackendBudget::single(
            "candle",
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::from_total_and_free(
                    BudgetDomain::DeviceVram,
                    82 * GIB,
                    82 * GIB,
                    0,
                    reserve,
                ),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        );
        match evaluate_pre_guard_minimum(&ctx, &registry, &providers, &card_82) {
            PreGuardDecision::Warn { minimum, warning } => {
                assert_eq!(minimum.minimum_bytes, 86 * GIB);
                assert_eq!(minimum.basis, EvidenceBasis::Measured);
                assert_eq!(warning.minimum_bytes, 86 * GIB);
                assert_eq!(warning.basis, EvidenceBasis::Measured);
            }
            other => {
                panic!("expected Warn when anchor exceeds budget but table admits, got {other:?}")
            }
        }

        // 76 GiB card: usable 74 GiB < 86 GiB anchor AND 76 GiB < 79 GiB table => MUST REFUSE!
        let card_76 = SnapshotBackendBudget::single(
            "candle",
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::from_total_and_free(
                    BudgetDomain::DeviceVram,
                    76 * GIB,
                    76 * GIB,
                    0,
                    reserve,
                ),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        );
        match evaluate_pre_guard_minimum(&ctx, &registry, &providers, &card_76) {
            PreGuardDecision::Refuse { refusal, .. } => {
                assert_eq!(refusal.model.as_deref(), Some("iris_3b"));
                assert_eq!(refusal.tier.as_deref(), Some("full"));
                assert_eq!(refusal.backend.as_deref(), Some("candle"));
                assert_eq!(refusal.basis, Some(EvidenceBasis::Measured));
            }
            other => panic!("expected Refuse when old table refuses, got {other:?}"),
        }

        // With 2 ranks sharing 1 device + REPA enabled: old table = (79 + 4) * 2 = 166 GiB.
        // A 160 GiB card refuses before source guard; with 2 visible devices (1 rank/device),
        // old table = 79 + 4 = 83 GiB, while anchor = 86 + 4 = 90 GiB => warns on an 88 GiB card!
        let multi_rank_repa = training_payload(
            sceneworks_core::training::iris::IRIS_TRAINING_KERNEL,
            "iris_3b",
            512,
            json!({
                "networkType": "full",
                "iris": {
                    "repa": { "weight": 0.5 },
                    "dist": { "strategy": "ddp", "world": { "world_size": 2, "share_device": true } }
                }
            }),
        );
        let ctx_1dev = MinimumLookupContext::new(
            &JobType::LoraTrain,
            &multi_rank_repa,
            "candle",
            Some(&store),
        )
        .with_visible_devices(1);
        let card_160 = SnapshotBackendBudget::single(
            "candle",
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::from_total_and_free(
                    BudgetDomain::DeviceVram,
                    160 * GIB,
                    160 * GIB,
                    0,
                    reserve,
                ),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        );
        assert!(
            matches!(
                evaluate_pre_guard_minimum(&ctx_1dev, &registry, &providers, &card_160),
                PreGuardDecision::Refuse { .. }
            ),
            "2 ranks sharing 1 device + REPA (166 GiB table floor) must refuse on 160 GiB card"
        );

        let ctx_2dev = MinimumLookupContext::new(
            &JobType::LoraTrain,
            &multi_rank_repa,
            "candle",
            Some(&store),
        )
        .with_visible_devices(2);
        let card_88 = SnapshotBackendBudget::single(
            "candle",
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::from_total_and_free(
                    BudgetDomain::DeviceVram,
                    88 * GIB,
                    88 * GIB,
                    0,
                    reserve,
                ),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        );
        assert!(
            matches!(
                evaluate_pre_guard_minimum(&ctx_2dev, &registry, &providers, &card_88),
                PreGuardDecision::Warn { .. }
            ),
            "2 ranks across 2 devices + REPA (83 GiB table <= 88 GiB, 90 GiB anchor > 86 GiB usable) must warn, not refuse"
        );
    }

    #[test]
    fn e6_apply_optimized_training_composition_enables_engine_savings_per_lane() {
        let targets = builtin_training_targets();
        let make_plan = |target_id: &str| -> TrainingPlan {
            let target = targets
                .targets
                .iter()
                .find(|t| t.id == target_id)
                .unwrap_or_else(|| panic!("missing target {target_id}"));
            let mut config = target.defaults.clone();
            config
                .advanced
                .insert("gradientCheckpointing".to_owned(), json!(false));
            TrainingPlan {
                schema_version: 1,
                plan_version: 1,
                job_id: "job-1".to_owned(),
                target: TrainingPlanTarget {
                    target_id: target.id.clone(),
                    kernel: target.kernel.clone(),
                    family: target.family.clone(),
                    modality: target.modality.clone(),
                    output_kind: target.output_kind.clone(),
                    base_model: target.base_model.clone(),
                    base_model_repo: target.base_model_repo.clone(),
                    base_model_path: "/tmp/base".to_owned(),
                    extra: Default::default(),
                },
                dataset: TrainingPlanDataset {
                    dataset_id: "ds-1".to_owned(),
                    dataset_version: 1,
                    root_path: "/tmp/ds".to_owned(),
                    items: Vec::new(),
                    extra: Default::default(),
                },
                config,
                output: TrainingPlanOutput {
                    lora_id: "lora-1".to_owned(),
                    output_dir: "/tmp/out".to_owned(),
                    file_name: "out.safetensors".to_owned(),
                    format: "safetensors".to_owned(),
                    trigger_words: Vec::new(),
                    extra: Default::default(),
                },
                provenance: TrainingProvenance {
                    dataset_id: "ds-1".to_owned(),
                    dataset_version: 1,
                    target_id: target.id.clone(),
                    base_model: target.base_model.clone(),
                    base_model_repo: target.base_model_repo.clone(),
                    preset_id: None,
                    preset_version: None,
                    preset_name: None,
                    preset_config_snapshot: None,
                    config_snapshot: Default::default(),
                    output_lora_id: "lora-1".to_owned(),
                    source_job_id: "job-1".to_owned(),
                    created_at: "2026-12-06T00:00:00Z".to_owned(),
                    extra: Default::default(),
                },
                extra: Default::default(),
            }
        };

        // 1. Non-Iris LoRA (sdxl) and ControlNet (krea_2_control): enables gradient_checkpointing
        //    + cache_latents + cache_text_embeddings.
        for target_id in ["sdxl_lora", "krea_2_control"] {
            let plan = make_plan(target_id);
            let mut cfg = gen_core::TrainingConfig {
                gradient_checkpointing: false,
                cache_latents: false,
                cache_text_embeddings: false,
                ..Default::default()
            };
            assert!(apply_optimized_training_composition(
                &mut cfg, &plan, "candle"
            ));
            assert!(cfg.gradient_checkpointing);
            assert!(cfg.cache_latents);
            assert!(cfg.cache_text_embeddings);
        }

        // 2. Iris Generation full fine-tune: enables iris.activation_checkpointing = "full" and
        //    NEVER flips gradient_checkpointing (which the trainer refuses).
        let iris_gen_plan = make_plan("iris_3b_generation");
        let mut iris_gen_cfg = gen_core::TrainingConfig {
            full_finetune: true,
            gradient_checkpointing: false,
            model_options: json!({ "iris": { "activation_checkpointing": "none" } })
                .as_object()
                .cloned()
                .unwrap(),
            ..Default::default()
        };
        assert!(apply_optimized_training_composition(
            &mut iris_gen_cfg,
            &iris_gen_plan,
            "mlx"
        ));
        assert!(!iris_gen_cfg.gradient_checkpointing);
        assert_eq!(
            iris_gen_cfg.model_options["iris"]["activation_checkpointing"],
            json!("full")
        );

        // 2b. Upgrading Iris Generation `selective_layer` + `ac_selective_every: 2` -> `full`
        //     must remove stale `ac_selective_every` so trainer/curricula validation never rejects
        //     the upgraded config.
        let mut iris_selective_cfg = gen_core::TrainingConfig {
            full_finetune: true,
            gradient_checkpointing: false,
            model_options: json!({
                "iris": {
                    "activation_checkpointing": "selective_layer",
                    "ac_selective_every": 2
                }
            })
            .as_object()
            .cloned()
            .unwrap(),
            ..Default::default()
        };
        assert!(apply_optimized_training_composition(
            &mut iris_selective_cfg,
            &iris_gen_plan,
            "candle"
        ));
        assert!(!iris_selective_cfg.gradient_checkpointing);
        let upgraded_iris = iris_selective_cfg.model_options["iris"]
            .as_object()
            .expect("iris options object");
        assert_eq!(
            upgraded_iris.get("activation_checkpointing"),
            Some(&json!("full"))
        );
        assert!(
            !upgraded_iris.contains_key("ac_selective_every"),
            "ac_selective_every must be removed when upgrading activation_checkpointing to full"
        );
        let iris_target = sceneworks_core::training::iris::iris_generation_target();
        let mut validated_cfg = iris_target.defaults.clone();
        validated_cfg
            .advanced
            .insert("networkType".to_owned(), json!("full"));
        validated_cfg.advanced.insert(
            "iris".to_owned(),
            iris_selective_cfg.model_options["iris"].clone(),
        );
        sceneworks_core::training::iris::validate_iris_training_config(
            &iris_target,
            &validated_cfg,
        )
        .expect("upgraded Iris config without ac_selective_every must pass curricula validation");

        // 3. Iris Depth and Restoration: enables gradient_checkpointing on supported lanes.
        for target_id in ["iris_3b_depth", "iris_3b_restore"] {
            let plan = make_plan(target_id);
            let mut cfg = gen_core::TrainingConfig {
                full_finetune: true,
                gradient_checkpointing: false,
                ..Default::default()
            };
            assert!(apply_optimized_training_composition(&mut cfg, &plan, "mlx"));
            assert!(cfg.gradient_checkpointing);
        }

        // 4. Selection boundary checks:
        //    (a) minimum <= live_budget < resident_peak -> Optimized (no warning);
        //    (b) live_budget >= resident_peak -> Resident;
        //    (c) resident_peak == None with optimized anchor -> Optimized.
        let min = ComputedMinimum {
            job_kind: MinimumJobKind::Training,
            model_id: "sdxl".to_owned(),
            tier: "adapter".to_owned(),
            backend: "mlx".to_owned(),
            domain: BudgetDomain::UnifiedMemory,
            minimum_bytes: 16 * GIB,
            basis: EvidenceBasis::Measured,
            source_anchor_id: Some("a".to_owned()),
            reserve_rule: MinimumReserveRule::BackendDefault,
            exact_replay_pinned: false,
            unpriced_overlay: false,

            optimized_strategy: MemoryStrategy::Resident,
            optimized_parameters: gen_core::MemoryStrategyParameters::default(),
        };
        assert_eq!(
            select_training_composition(&min, Some(24 * GIB), 16 * GIB - 1),
            TrainingCompositionSelection::Optimized
        );
        assert_eq!(
            select_training_composition(&min, Some(24 * GIB), 20 * GIB),
            TrainingCompositionSelection::Optimized
        );
        assert_eq!(
            select_training_composition(&min, Some(24 * GIB), 24 * GIB),
            TrainingCompositionSelection::Resident
        );
        assert_eq!(
            select_training_composition(&min, None, 20 * GIB),
            TrainingCompositionSelection::Optimized,
            "unknown resident peak with optimized anchor must select Optimized"
        );
        assert_eq!(
            select_training_composition(&min, None, 64 * GIB),
            TrainingCompositionSelection::Optimized,
            "unknown resident peak with optimized anchor must select Optimized even with extra headroom"
        );
        let floor_min = ComputedMinimum {
            basis: EvidenceBasis::Floor,
            source_anchor_id: None,
            ..min.clone()
        };
        assert_eq!(
            select_training_composition(&floor_min, None, 24 * GIB),
            TrainingCompositionSelection::Resident,
            "floor-only minimum strictly below live budget keeps Resident"
        );
        assert_eq!(
            select_training_composition(&floor_min, None, 16 * GIB),
            TrainingCompositionSelection::Optimized,
            "live budget at/below floor selects Optimized"
        );
    }

    #[test]
    fn e5_pre_guard_training_admission_selects_composition_without_relying_on_warning() {
        let store = load_memory_anchors(
            &json!({
                "schemaVersion": 1,
                "anchors": [],
                "trainingAnchors": [
                    {
                        "id": "train:sdxl:candle:adapter:opt",
                        "modelId": "sdxl",
                        "kernel": "sdxl_lora",
                        "backend": "candle",
                        "mode": "adapter",
                        "anchorRole": "optimized",
                        "gradientCheckpointing": true,
                        "anchorWidth": 1024,
                        "anchorHeight": 1024,
                        "anchorBatchSize": 1,
                        "anchorRank": 16,
                        "peakBytes": 16 * GIB,
                        "activationBytesAtAnchor": 2 * GIB
                    },
                    {
                        "id": "train:sdxl:candle:adapter:res",
                        "modelId": "sdxl",
                        "kernel": "sdxl_lora",
                        "backend": "candle",
                        "mode": "adapter",
                        "anchorRole": "resident",
                        "gradientCheckpointing": false,
                        "anchorWidth": 1024,
                        "anchorHeight": 1024,
                        "anchorBatchSize": 1,
                        "anchorRank": 16,
                        "peakBytes": 24 * GIB,
                        "activationBytesAtAnchor": 6 * GIB
                    },
                    {
                        "id": "train:z_image_turbo:candle:adapter:opt",
                        "modelId": "z_image_turbo",
                        "kernel": "z_image_lora",
                        "backend": "candle",
                        "mode": "adapter",
                        "anchorRole": "optimized",
                        "gradientCheckpointing": true,
                        "anchorWidth": 512,
                        "anchorHeight": 512,
                        "anchorBatchSize": 1,
                        "anchorRank": 16,
                        "peakBytes": 14 * GIB,
                        "activationBytesAtAnchor": 2 * GIB
                    }
                ]
            })
            .to_string(),
        )
        .expect("store parses");

        let registry = MinimumRegistry::default_providers();
        let deferred = TrainingDeferredRefusalRuleProvider;
        let providers: [&dyn RefusalRuleProvider; 1] = [&deferred];
        let sdxl_payload =
            training_payload("sdxl_lora", "sdxl", 1024, json!({ "networkType": "lora" }));
        let sdxl_ctx =
            MinimumLookupContext::new(&JobType::LoraTrain, &sdxl_payload, "candle", Some(&store));
        let sdxl_resident = crate::admission::compute_training_resident_peak_bytes(&sdxl_ctx);
        assert_eq!(sdxl_resident, Some(24 * GIB));

        // (a) minimum (16 GiB) <= live_budget (20 GiB) < resident_peak (24 GiB) => Fits (no warning)
        //     AND selects Optimized composition.
        let budget_20 = SnapshotBackendBudget::single(
            "candle",
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::from_total_and_free(
                    BudgetDomain::DeviceVram,
                    20 * GIB,
                    20 * GIB,
                    0,
                    0,
                ),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        );
        let decision_20 = evaluate_pre_guard_minimum(&sdxl_ctx, &registry, &providers, &budget_20);
        assert!(
            matches!(decision_20, PreGuardDecision::Fits { .. }),
            "20 GiB >= 16 GiB minimum must Fit with no warning, got {decision_20:?}"
        );
        let admission_20 = training_execution_admission_from_pre_guard(&decision_20, sdxl_resident);
        assert_eq!(
            admission_20,
            TrainingExecutionAdmission {
                composition: TrainingCompositionSelection::Optimized,
                admitted_at_minimum: true,
            }
        );

        // (b) live_budget (28 GiB) >= resident_peak (24 GiB) => Fits AND selects Resident
        //     (independent of any stale Submit-phase warning on the job record).
        let budget_28 = SnapshotBackendBudget::single(
            "candle",
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::from_total_and_free(
                    BudgetDomain::DeviceVram,
                    28 * GIB,
                    28 * GIB,
                    0,
                    0,
                ),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        );
        let decision_28 = evaluate_pre_guard_minimum(&sdxl_ctx, &registry, &providers, &budget_28);
        assert!(matches!(decision_28, PreGuardDecision::Fits { .. }));
        let admission_28 = training_execution_admission_from_pre_guard(&decision_28, sdxl_resident);
        assert_eq!(
            admission_28,
            TrainingExecutionAdmission {
                composition: TrainingCompositionSelection::Resident,
                admitted_at_minimum: true,
            }
        );

        // (c) resident_peak == None with only an optimized anchor recorded => Optimized.
        let z_payload = training_payload(
            "z_image_lora",
            "z_image_turbo",
            512,
            json!({ "networkType": "lora" }),
        );
        let z_ctx =
            MinimumLookupContext::new(&JobType::LoraTrain, &z_payload, "candle", Some(&store));
        let z_resident = crate::admission::compute_training_resident_peak_bytes(&z_ctx);
        assert_eq!(z_resident, None);
        let z_decision = evaluate_pre_guard_minimum(&z_ctx, &registry, &providers, &budget_28);
        assert!(matches!(z_decision, PreGuardDecision::Fits { .. }));
        let z_admission = training_execution_admission_from_pre_guard(&z_decision, z_resident);
        assert_eq!(
            z_admission,
            TrainingExecutionAdmission {
                composition: TrainingCompositionSelection::Optimized,
                admitted_at_minimum: true,
            }
        );
    }
}
