//! Backend-neutral Iris-3B training paths, data-walk reports, and API/worker floor admission
//! shared between `sceneworks-rust-api` and `sceneworks-worker`.

use std::path::{Path, PathBuf};

use gen_core::{MemoryCacheState, MemoryPhase, MemoryStrategy, MemoryStrategyParameters};
use gen_core_iris::train::{DataWalk, CANONICAL_CHUNKS};
use serde::Serialize;

use crate::admission::{
    route_admission_profile, AdmissionDecision, AdmissionPhase, AdmissionPipeline,
    AdmissionRefusal, AdmissionRequest, AdmissionRouteFamily, BackendBudget, BudgetDomain,
    BudgetUnavailable, CandidateFeature, DomainBudget, EvidenceBasis, EvidenceCoverage,
    MarginPolicy, MemoryBudgetSnapshot, PricingPlan,
};
use crate::training::iris::floors::IrisMemoryFloor;
use crate::training::iris::{
    curricula, iris_gradient_checkpointing_lanes, iris_gradient_checkpointing_refusal,
    iris_objective_memory_floor, iris_objective_shape, IrisObjective, IRIS_OPTIONS_KEY,
    IRIS_TRAINING_KERNEL,
};
use crate::training::TrainingConfig;

pub const OS_APP_RESERVE_GB: f64 = 4.0;
const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;
#[cfg(target_os = "macos")]
const MLX_MEMORY_CAP_ENV: &str = "SCENEWORKS_MLX_MEMORY_CAP_GB";

const GENERATION_ADVICE: &str = "lower the training resolution, train a LoRA/LoKr adapter instead \
                                 of a full fine-tune, run fewer ranks on one device, or run on a \
                                 machine with more memory.";
const TASK_ADVICE: &str = "lower the batch size or the training size, train a LoRA/LoKr where the \
                           objective offers one, or run on a machine with more memory.";
const TASK_NO_ROW: &str =
    " Lower the batch size or the training size (raise gradient accumulation \
                           to keep the global batch), or train a LoRA/LoKr where the objective \
                           offers one.";

pub fn iris_checkpoint_root(output_dir: &Path, file_name: &str) -> PathBuf {
    gen_core_iris::train::checkpoint_root(output_dir, file_name)
}

pub fn iris_run_checkpoint_dirs(output_dir: &Path, file_name: &str) -> [PathBuf; 2] {
    [
        iris_checkpoint_root(output_dir, file_name),
        gen_core_iris::train::lineage::prior_checkpoint_root(output_dir, file_name),
    ]
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct IrisDataWalkReport {
    pub items: usize,
    pub covered: usize,
    pub unused_items: usize,
    pub batch_size: usize,
    pub chunks: usize,
    pub warning: Option<String>,
}

pub fn iris_data_walk_report(items: usize, batch_size: usize) -> Option<IrisDataWalkReport> {
    let walk = DataWalk::new(items, batch_size).ok()?;
    Some(IrisDataWalkReport {
        items: walk.items,
        covered: walk.covered,
        unused_items: walk.unused_items(),
        batch_size: walk.batch_size,
        chunks: CANONICAL_CHUNKS,
        warning: walk.unused_tail_warning(),
    })
}

fn gib_to_bytes_rounded(gib: f64) -> u64 {
    if !gib.is_finite() || gib <= 0.0 {
        return 0;
    }
    (gib * BYTES_PER_GIB).round().clamp(0.0, u64::MAX as f64) as u64
}

#[cfg(target_os = "macos")]
fn parse_memory_cap(raw: Option<&str>) -> Option<f64> {
    let raw = raw?.trim();
    if raw.is_empty() {
        return None;
    }
    raw.parse::<f64>()
        .ok()
        .filter(|value| value.is_finite() && *value > 0.0)
}

#[cfg(target_os = "macos")]
fn total_unified_memory_bytes() -> Option<u64> {
    static PHYSICAL_MEMORY_BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if let Some(bytes) = PHYSICAL_MEMORY_BYTES.get() {
        return Some(*bytes);
    }
    static PROBE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _probe = PROBE.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(bytes) = PHYSICAL_MEMORY_BYTES.get() {
        return Some(*bytes);
    }
    let output = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let bytes = String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse::<u64>()
        .ok()?;
    let _ = PHYSICAL_MEMORY_BYTES.set(bytes);
    Some(bytes)
}

#[cfg(target_os = "macos")]
pub fn probe_macos_unified_memory_gib() -> Option<f64> {
    if let Some(cap) = parse_memory_cap(std::env::var(MLX_MEMORY_CAP_ENV).ok().as_deref()) {
        return Some(cap);
    }
    total_unified_memory_bytes().map(|bytes| bytes as f64 / BYTES_PER_GIB)
}

struct SnapshotBudget {
    lane: &'static str,
    probe: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
}

impl BackendBudget for SnapshotBudget {
    fn backend_id(&self) -> &'static str {
        self.lane
    }

    fn probe(
        &self,
        _phase: AdmissionPhase,
        _route_id: &str,
    ) -> Result<MemoryBudgetSnapshot, BudgetUnavailable> {
        self.probe.clone()
    }

    fn reclaimable(&self, _route_id: &str) -> u64 {
        0
    }

    fn margins(&self, _domain: BudgetDomain) -> MarginPolicy {
        MarginPolicy::ZERO
    }
}

fn device_noun(lane: &str) -> &'static str {
    if lane == "mlx" {
        "Mac GPU"
    } else {
        "GPU"
    }
}

fn capacity_noun(lane: &str) -> &'static str {
    if lane == "mlx" {
        "unified memory"
    } else {
        "GPU memory (VRAM)"
    }
}

fn run_shape(network_type: &str, resolution: u32) -> String {
    let artifact = if network_type.trim().eq_ignore_ascii_case("full") {
        "a full fine-tune"
    } else {
        "an adapter (LoRA/LoKr) run"
    };
    format!("{artifact} at {resolution}px")
}

fn under_floor(lane: &str, floor_gib: u32, capacity_gib: f64) -> Option<(f64, f64)> {
    let reserve = if lane == "mlx" {
        OS_APP_RESERVE_GB
    } else {
        0.0
    };
    let usable = capacity_gib - reserve;
    (usable + 0.05 < f64::from(floor_gib)).then_some((usable, reserve))
}

fn activation_checkpointing_hint(
    lane: &str,
    config: &TrainingConfig,
    devices: u64,
    capacity_gib: Option<f64>,
    options: &crate::resolved_options::TrainingExecutionOptions,
) -> Option<String> {
    let full = options.common.network_type.eq_ignore_ascii_case("full");
    if !full || options.iris.full_activation_checkpointing {
        return None;
    }
    let mut checkpointed = config.clone();
    let options = checkpointed
        .advanced
        .entry(IRIS_OPTIONS_KEY.to_owned())
        .or_insert_with(|| serde_json::json!({}));
    options
        .as_object_mut()?
        .insert("activation_checkpointing".to_owned(), "full".into());
    let floor = curricula::iris_run_memory_floor(lane, &checkpointed, devices)?;
    under_floor(lane, floor.gib, capacity_gib?)
        .is_none()
        .then(|| {
            format!(
                "With activation checkpointing (Memory → Activation checkpointing = full or \
                 selective_op) the same run needs {} GiB ({}) and fits this machine, at the cost \
                 of slower steps.",
                floor.gib,
                floor.provenance.describe()
            )
        })
}

fn task_checkpointing_hint(
    objective: IrisObjective,
    lane: &str,
    config: &TrainingConfig,
    capacity_gib: Option<f64>,
) -> Option<String> {
    let checkpointing = crate::resolved_options::TrainingExecutionOptions::for_config(
        config,
        IRIS_TRAINING_KERNEL,
        objective.base_model(),
    )
    .map(|options| options.common.gradient_checkpointing)
    .unwrap_or(false);
    if checkpointing || !iris_gradient_checkpointing_lanes(objective).contains(&lane) {
        return None;
    }
    let mut checkpointed = config.clone();
    checkpointed
        .advanced
        .insert("gradientCheckpointing".to_owned(), true.into());
    let floor = iris_objective_memory_floor(objective, lane, &checkpointed)?;
    under_floor(lane, floor.gib, capacity_gib?)
        .is_none()
        .then(|| {
            format!(
                "With gradient checkpointing on (Training Studio → Gradient checkpointing) the \
                 same run needs {} GiB ({}) and fits this machine, at the cost of slower steps.",
                floor.gib,
                floor.provenance.describe()
            )
        })
}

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
    let budget = SnapshotBudget { lane, probe };
    let profile = route_admission_profile(family);
    let pricing_plan = match needed_bytes {
        Some(bytes) => PricingPlan::single_stage(
            stage_id,
            MemoryPhase::Denoise,
            domain,
            bytes,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            if floor_gib.is_some() {
                EvidenceBasis::Floor
            } else {
                EvidenceBasis::Unpriced
            },
        ),
        None => PricingPlan::unpriced(
            stage_id,
            MemoryPhase::Denoise,
            domain,
            if floor_gib.is_some() {
                EvidenceBasis::Floor
            } else {
                EvidenceBasis::Unpriced
            },
        ),
    };
    let candidate = CandidateFeature::equivalent(
        None,
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        pricing_plan,
        "resident",
    );
    let request = AdmissionRequest::new(route_id, lane, "iris_floor", domain, vec![candidate])
        .with_profile(&profile);
    let decision = AdmissionPipeline::admit_plan(&request, &budget);
    match decision {
        AdmissionDecision::Refuse(refusal) => {
            let message = if floor_gib.is_none() {
                missing_row_message()
            } else if refusal.reason_code == "budget_probe_unavailable" {
                unavailable_budget_message()
            } else {
                let capacity = capacity_gib.unwrap_or(0.0);
                let usable = capacity - reserve_gib;
                shortfall_message(capacity, usable, reserve_gib)
            };
            AdmissionDecision::Refuse(refusal.with_message(message))
        }
        other => other,
    }
}

#[allow(clippy::too_many_arguments)]
fn memory_decision_for_floor(
    family: AdmissionRouteFamily,
    lane: &str,
    route_id: &str,
    floor: Option<IrisMemoryFloor>,
    shape: &str,
    capacity_gib: Option<f64>,
    no_row_advice: &str,
    advice: &str,
) -> AdmissionDecision {
    let lane_static: &'static str = if lane == "mlx" { "mlx" } else { "candle" };
    let noun = capacity_noun(lane_static);
    let reserve = if lane_static == "mlx" {
        OS_APP_RESERVE_GB
    } else {
        0.0
    };
    let floor_gib = floor.map(|f| f.gib);
    let provenance = floor.map(|f| f.provenance.describe());
    admit_iris_training_floor(
        family,
        lane_static,
        route_id,
        "iris_training_floor",
        floor_gib,
        capacity_gib,
        reserve,
        || {
            format!(
                "Iris 3B training declares no memory floor for {shape} on the {lane} lane, so it is \
                 refused rather than admitted without a bound.{no_row_advice}"
            )
        },
        || {
            let gib = floor_gib.unwrap_or(0);
            let prov = provenance.unwrap_or_default();
            format!(
                "Iris 3B training needs at least {gib} GiB of {noun} for {shape} ({prov}), but \
                 this machine's {noun} could not be read, so the run is refused rather than \
                 admitted without a bound."
            )
        },
        |capacity, usable, reserve| {
            let gib = floor_gib.unwrap_or(0);
            let prov = provenance.unwrap_or_default();
            let reserve_note = if reserve > 0.0 {
                format!(
                    " ({:.1} GiB once the {} GiB macOS/app reserve is held out)",
                    usable.max(0.0),
                    reserve.round() as i64
                )
            } else {
                String::new()
            };
            format!(
                "Iris 3B training needs at least {gib} GiB of {noun} for {shape} ({prov}), but \
                 this machine has {capacity:.1} GiB{reserve_note}. To run it: {advice}"
            )
        },
    )
}

/// Typed [`AdmissionDecision`] for any Iris training objective, evaluated through
/// [`AdmissionPipeline`] under `family` (`TrainingIrisWorker` or `TrainingIrisApiSubmit`).
///
/// Under `SW-7422` (`MMA-6`, `E10`), this remains strictly today's Iris refusal rule backed by
/// `IRIS_MEMORY_FLOORS_GIB` / `DEPTH_FLOORS_GIB` / `RESTORE_FLOORS_GIB` (including
/// `ranks_per_device` and the REPA teacher). Minimum-memory admission reads training anchor rows
/// first; measuring a model never changes what this refusal rule refuses.
pub fn iris_plan_memory_decision(
    family: AdmissionRouteFamily,
    lane: &str,
    base_model: &str,
    config: &TrainingConfig,
    devices: u64,
    capacity_gib: Option<f64>,
) -> AdmissionDecision {
    let domain = if lane == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let Some(objective) = IrisObjective::from_base_model(base_model) else {
        return AdmissionDecision::NotRouted {
            route_id: base_model.to_owned(),
            reason: "non_iris_training_base_model".to_owned(),
        };
    };
    if let Some(refusal) =
        crate::training::iris::iris_optimizer_offload_refusal(objective, lane, config)
    {
        return AdmissionDecision::Refuse(AdmissionRefusal::invalid_plan(
            base_model,
            AdmissionPhase::Plan,
            domain,
            refusal,
        ));
    }
    if objective == IrisObjective::Generation {
        let options = match crate::resolved_options::TrainingExecutionOptions::for_config(
            config,
            IRIS_TRAINING_KERNEL,
            base_model,
        ) {
            Ok(options) => options,
            Err(message) => {
                return AdmissionDecision::Refuse(AdmissionRefusal::invalid_plan(
                    base_model,
                    AdmissionPhase::Plan,
                    domain,
                    message,
                ));
            }
        };
        let world = options.iris.dist_topology.world_size;
        let ranks = curricula::ranks_per_device(world, devices);
        let network_type = options.common.network_type.as_str();
        let floor = curricula::iris_run_memory_floor(lane, config, devices);
        let repa = options.iris.repa_enabled();
        let mut shape = run_shape(network_type, config.resolution);
        if repa {
            shape.push_str(" with REPA (+ the DINOv2 teacher)");
        }
        if ranks > 1 {
            shape.push_str(&format!(
                " × {ranks} ranks sharing one {}",
                device_noun(lane)
            ));
        }
        let advice =
            match activation_checkpointing_hint(lane, config, devices, capacity_gib, &options) {
                Some(hint) => format!("{hint} Otherwise: {GENERATION_ADVICE}"),
                None => GENERATION_ADVICE.to_owned(),
            };
        return memory_decision_for_floor(
            family,
            lane,
            base_model,
            floor,
            &shape,
            capacity_gib,
            "",
            &advice,
        );
    }
    if let Some(refusal) = iris_gradient_checkpointing_refusal(objective, lane, config) {
        return AdmissionDecision::Refuse(AdmissionRefusal::invalid_plan(
            base_model,
            AdmissionPhase::Plan,
            domain,
            refusal,
        ));
    }
    let advice = match task_checkpointing_hint(objective, lane, config, capacity_gib) {
        Some(hint) => format!("{hint} Otherwise: {TASK_ADVICE}"),
        None => TASK_ADVICE.to_owned(),
    };
    memory_decision_for_floor(
        family,
        lane,
        base_model,
        iris_objective_memory_floor(objective, lane, config),
        &iris_objective_shape(objective, config),
        capacity_gib,
        TASK_NO_ROW,
        &advice,
    )
}

/// API submit-time Iris-3B training admission through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::TrainingIrisApiSubmit`).
pub fn admit_iris_training_api(base_model: &str, config: &TrainingConfig) -> AdmissionDecision {
    #[cfg(target_os = "macos")]
    {
        let capacity = probe_macos_unified_memory_gib();
        iris_plan_memory_decision(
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
        let _ = config;
        let budget = SnapshotBudget {
            lane: "candle",
            probe: Err(BudgetUnavailable::new(
                BudgetDomain::DeviceVram,
                "api_remote_worker_deferred",
                "off-Mac API defers Candle VRAM admission to the claiming worker",
            )),
        };
        let profile = route_admission_profile(AdmissionRouteFamily::TrainingIrisApiSubmit);
        let pricing_plan = PricingPlan::unpriced(
            "iris_training_api_submit",
            MemoryPhase::Denoise,
            BudgetDomain::DeviceVram,
            EvidenceBasis::Unpriced,
        );
        let candidate = CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            pricing_plan,
            "resident",
        );
        let request = AdmissionRequest::new(
            base_model,
            "candle",
            "iris_floor",
            BudgetDomain::DeviceVram,
            vec![candidate],
        )
        .with_profile(&profile);
        AdmissionPipeline::admit_plan(&request, &budget)
    }
}
