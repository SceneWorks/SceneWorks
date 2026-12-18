//! Real image-job Plan and Run admission bridge (`SW-7052` / `APP-4`).
//!
//! The core types and `admit_image_plan` / `admit_image_run` functions are completely cfg-free so
//! every platform and CI lane compiles and exercises them. Thin lane-specific adapters bridge the
//! MLX (`mlx_fit_gate`) and Candle (`vram_gate` / `candle_memory_strategy`) image streams into the
//! exact same [`AdmissionPipeline`] without adding unapproved refusals (`ADM-7`).

use std::collections::BTreeMap;

use gen_core::{
    GenerationMemory, MemoryCacheState, MemoryOptimizationAuthority, MemoryPhase, MemoryRunContext,
    MemoryStrategy, MemoryStrategyParameters,
};
use sceneworks_core::admission::{
    compute_image_cell_minimum, extract_imported_checkpoint_family,
    extract_imported_checkpoint_weight_bytes, is_imported_checkpoint_transformer_only,
    strategy_rung_key, AdmissionDecision, AdmissionPhase, AdmissionPipeline, AdmissionRefusal,
    AdmissionRequest, AdmittedPlan, BackendBudget, BudgetDomain, BudgetUnavailable,
    CandidateFeature, ComputedMinimum, DomainBudget, EvidenceBasis, EvidenceCoverage,
    ExactReplayPin, ImageCellMinimumRequest, MarginPolicy, MemoryBudgetSnapshot, MemoryWarning,
    MemoryWarningPhase, MinimumResolution, PricingPlan, RouteFailurePolicy,
};

use crate::{JsonObject, WorkerError, WorkerResult};

/// Deterministic [`BackendBudget`] backed by explicit `Plan` and `Run` probe results.
///
/// Used both by live worker probes (wrapping a captured MLX/Candle snapshot) and by non-inference
/// unit tests exercising Plan → Run transitions, warm/cold cache states, and `BudgetUnavailable`
/// handling.
#[derive(Clone, Debug)]
pub struct SnapshotBackendBudget {
    backend: &'static str,
    plan_probe: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
    run_probe: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
    reclaimable_bytes: u64,
    margin_policy: MarginPolicy,
}

impl SnapshotBackendBudget {
    pub fn single(
        backend: &'static str,
        probe: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
        reclaimable_bytes: u64,
        margin_policy: MarginPolicy,
    ) -> Self {
        Self {
            backend,
            plan_probe: probe.clone(),
            run_probe: probe,
            reclaimable_bytes,
            margin_policy,
        }
    }

    pub fn plan_then_run(
        backend: &'static str,
        plan_probe: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
        run_probe: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
        reclaimable_bytes: u64,
        margin_policy: MarginPolicy,
    ) -> Self {
        Self {
            backend,
            plan_probe,
            run_probe,
            reclaimable_bytes,
            margin_policy,
        }
    }
}

impl BackendBudget for SnapshotBackendBudget {
    fn backend_id(&self) -> &'static str {
        self.backend
    }

    fn probe(
        &self,
        phase: AdmissionPhase,
        _route_id: &str,
    ) -> Result<MemoryBudgetSnapshot, BudgetUnavailable> {
        match phase {
            AdmissionPhase::Plan => self.plan_probe.clone(),
            AdmissionPhase::Run => self.run_probe.clone(),
        }
    }

    fn reclaimable(&self, _route_id: &str) -> u64 {
        self.reclaimable_bytes
    }

    fn margins(&self, _domain: BudgetDomain) -> MarginPolicy {
        self.margin_policy
    }
}

/// Pure, backend-neutral input for admitting an image job plan at `Plan` or `Run` phase.
#[derive(Clone, Debug)]
pub struct ImagePlanAdmissionInput {
    pub route_id: String,
    pub backend: String,
    pub tier: String,
    pub domain: BudgetDomain,
    pub strategy: MemoryStrategy,
    pub parameters: MemoryStrategyParameters,
    /// Priced whole-request peak bytes, or `None` for a legacy unpriced ordinary route.
    pub predicted_peak_bytes: Option<u64>,
    pub evidence_basis: EvidenceBasis,
    pub evidence_coverage: EvidenceCoverage,
    pub is_new_recipe: bool,
    pub recipe_id: Option<String>,
    pub exact_replay: Option<ExactReplayPin>,
    pub failure_policy: RouteFailurePolicy,
    pub tried_tiers: Vec<String>,
    pub suggestions: Vec<String>,
    /// Optional additional `FeatureClass::Equivalent` fallback candidates evaluated only on fresh
    /// generations if the primary candidate does not fit (never used when `exact_replay` is set).
    pub fallback_candidates: Vec<CandidateFeature>,
}

impl ImagePlanAdmissionInput {
    pub fn into_admission_request(&self) -> AdmissionRequest {
        let mut pricing_plan = match self.predicted_peak_bytes {
            Some(peak_bytes) => PricingPlan::single_stage(
                "image_request",
                MemoryPhase::Denoise,
                self.domain,
                peak_bytes,
                self.evidence_coverage,
                self.evidence_basis,
            ),
            None => PricingPlan::unpriced(
                "image_request",
                MemoryPhase::Denoise,
                self.domain,
                self.evidence_basis,
            ),
        };
        if self.is_new_recipe {
            pricing_plan = pricing_plan
                .with_new_recipe(self.recipe_id.as_deref().unwrap_or("unpriced_image_recipe"));
        }

        let primary = CandidateFeature::equivalent(
            None,
            self.strategy,
            self.parameters,
            pricing_plan,
            strategy_rung_key(self.strategy),
        );
        let mut candidates = Vec::with_capacity(1 + self.fallback_candidates.len());
        candidates.push(primary);
        candidates.extend(self.fallback_candidates.iter().cloned());

        let mut request = AdmissionRequest::new(
            self.route_id.clone(),
            self.backend.clone(),
            self.tier.clone(),
            self.domain,
            candidates,
        )
        .with_failure_policy(self.failure_policy.clone())
        .with_tried_tiers(self.tried_tiers.clone())
        .with_suggestions(self.suggestions.clone());
        if let Some(pin) = &self.exact_replay {
            request = request.with_exact_replay(pin.clone());
        }
        request
    }
}

/// Map `gen_core::MemoryOptimizationAuthority` to the core admission [`EvidenceBasis`].
pub const fn evidence_basis_from_authority(
    authority: MemoryOptimizationAuthority,
) -> EvidenceBasis {
    match authority {
        MemoryOptimizationAuthority::Calibrated => EvidenceBasis::Measured,
        MemoryOptimizationAuthority::Estimated => EvidenceBasis::AnchorDerived,
        MemoryOptimizationAuthority::Resident => EvidenceBasis::Floor,
    }
}

/// Extract an `OPT-6` exact-replay rung lock from a typed
/// [`sceneworks_core::resolved_options::RouteMemoryStrategy`] bound at request resolution.
///
/// Preserves unrecognized or legacy rung strings verbatim via [`ExactReplayPin::from_rung`] so
/// `AdmissionPipeline` fails closed with typed `ReplayUnavailable` instead of silently disabling
/// the lock, and preserves optional `selected_feature_id` stamped by `stamp_memory_decision`.
pub fn exact_replay_pin_from_memory_strategy(
    strategy: Option<&sceneworks_core::resolved_options::RouteMemoryStrategy>,
) -> Option<ExactReplayPin> {
    strategy.and_then(sceneworks_core::resolved_options::RouteMemoryStrategy::exact_replay_pin)
}

fn refusal_to_worker_error(refusal: AdmissionRefusal) -> WorkerError {
    if let Some(replay) = &refusal.replay_unavailable {
        tracing::warn!(
            event = "image_admission_replay_unavailable",
            reason = %replay.reason,
            field = %replay.field,
            detail = %refusal.message,
            "exact replay memory rung unavailable"
        );
    }
    super::refusal_to_worker_error(refusal)
}

pub(crate) fn generation_memory_for_strategy(
    strategy: MemoryStrategy,
    parameters: MemoryStrategyParameters,
) -> GenerationMemory {
    let mut memory = GenerationMemory::default();
    match strategy {
        MemoryStrategy::Resident => {}
        MemoryStrategy::StagedResidency => {
            memory.stage_residency = true;
        }
        MemoryStrategy::BoundedDecode => {
            memory.stage_residency = parameters.stage_residency.unwrap_or(true);
            memory.tile_vae_decode = true;
            memory.decode_tile_edge = parameters.decode_tile_edge;
            memory.decode_overlap = parameters.decode_overlap;
        }
        MemoryStrategy::BoundedAttention => {
            memory.stage_residency = parameters.stage_residency.unwrap_or(true);
            memory.tile_vae_decode = true;
            memory.decode_tile_edge = parameters.decode_tile_edge;
            memory.decode_overlap = parameters.decode_overlap;
            memory.chunk_attention = true;
            memory.attention_chunk_size = parameters.attention_chunk_size;
        }
        MemoryStrategy::BoundedTransformerResidency => {
            memory.stage_residency = parameters.stage_residency.unwrap_or(true);
            memory.tile_vae_decode = true;
            memory.decode_tile_edge = parameters.decode_tile_edge;
            memory.decode_overlap = parameters.decode_overlap;
            memory.chunk_attention = true;
            memory.attention_chunk_size = parameters.attention_chunk_size;
            memory.stream_transformer_blocks = true;
            memory.transformer_window_size = parameters.transformer_window_size;
        }
    }
    memory
}

/// Run `Plan`-phase admission before loading weights.
pub fn admit_image_plan(
    input: &ImagePlanAdmissionInput,
    budget: &dyn BackendBudget,
) -> WorkerResult<AdmittedPlan> {
    let request = input.into_admission_request();
    match AdmissionPipeline::admit_plan(&request, budget) {
        AdmissionDecision::Admit(admitted) => {
            super::record_admitted_memory_context(&admitted);
            tracing::info!(
                event = "image_admission_plan_admitted",
                route = %admitted.route_id,
                backend = %admitted.backend,
                tier = %admitted.tier,
                rung = admitted.rung_key(),
                basis = admitted.evidence_basis.as_key(),
                binding_domain = admitted.binding_domain.as_key(),
                binding_stage = %admitted.binding_stage_id,
                priced_peak_bytes = admitted.priced_peak_bytes,
                unpriced_legacy = admitted.unpriced_legacy_admitted,
                plan_digest = %admitted.plan_digest,
                "image job plan admitted before load"
            );
            Ok(admitted)
        }
        AdmissionDecision::Refuse(refusal) => Err(refusal_to_worker_error(refusal)),
        AdmissionDecision::NotRouted { route_id, reason } => Err(refusal_to_worker_error(
            AdmissionRefusal::invalid_plan(
                &route_id,
                AdmissionPhase::Plan,
                input.domain,
                reason.clone(),
            )
            .with_message(reason),
        )),
    }
}

/// Run `Run`-phase admission immediately before execution against live worker-local cache and
/// budget state.
pub fn admit_image_run(
    plan_admitted: &AdmittedPlan,
    input: &ImagePlanAdmissionInput,
    budget: &dyn BackendBudget,
) -> WorkerResult<AdmittedPlan> {
    let request = input.into_admission_request();
    match AdmissionPipeline::admit_run(plan_admitted, &request, budget) {
        AdmissionDecision::Admit(admitted) => {
            super::record_admitted_memory_context(&admitted);
            tracing::info!(
                event = "image_admission_run_admitted",
                route = %admitted.route_id,
                backend = %admitted.backend,
                tier = %admitted.tier,
                rung = admitted.rung_key(),
                basis = admitted.evidence_basis.as_key(),
                binding_domain = admitted.binding_domain.as_key(),
                binding_stage = %admitted.binding_stage_id,
                priced_peak_bytes = admitted.priced_peak_bytes,
                reselected_at_run = admitted.reselected_at_run,
                plan_digest = %admitted.plan_digest,
                plan_phase_digest = %plan_admitted.plan_digest,
                "image job plan rechecked and admitted for execution"
            );
            Ok(admitted)
        }
        AdmissionDecision::Refuse(refusal) => Err(refusal_to_worker_error(refusal)),
        AdmissionDecision::NotRouted { route_id, reason } => Err(refusal_to_worker_error(
            AdmissionRefusal::invalid_plan(
                &route_id,
                AdmissionPhase::Run,
                input.domain,
                reason.clone(),
            )
            .with_message(reason),
        )),
    }
}

/// Result of minimum-aware image route admission (`SW-7419` / `MMA-3`, `D4`, `D8`, `E5`, `E6`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MinimumAwareAdmission {
    pub decision: AdmissionDecision,
    pub warning: Option<MemoryWarning>,
}

pub(crate) fn declared_activation_gb_per_megapixel(manifest: &JsonObject) -> Option<f64> {
    manifest
        .get("candle")
        .and_then(|candle| candle.get("imageActivationGbPerMegapixel"))
        .and_then(serde_json::Value::as_f64)
        .filter(|gb| gb.is_finite() && *gb > 0.0)
}

/// The raw measured sequential row, or the conservative Q8 row for an unmeasured NVFP4 tier.
pub(crate) fn measured_sequential_peak_gb(manifest: &JsonObject, tier: &str) -> Option<f64> {
    let rows = manifest.get("candle")?.get("sequentialPeakGb")?;
    let measured = |key: &str| rows.get(key).and_then(crate::payload::json_f64);
    measured(tier).or_else(|| (tier == "nvfp4").then(|| measured("q8")).flatten())
}

/// Preserve the measured staged working set plus the declared pixel activation overlay until a
/// fully optimized endpoint establishes the saving of deeper compositions. An existing manifest
/// row supplies the working-set floor when no staged measurement is retained. Headroom is charged
/// by the selector or minimum gate.
pub(crate) fn declared_staged_area_floor_bytes(
    store: Option<&sceneworks_core::memory_anchor::MemoryAnchorStore>,
    model_id: &str,
    manifest: &JsonObject,
    tier: &str,
    overlay_bytes: u64,
) -> Option<u64> {
    use sceneworks_core::memory_anchor::{AnchorBackend, ModelQuantKey};
    declared_activation_gb_per_megapixel(manifest)?;
    let anchors = store.map(|store| {
        store.anchors_for_model_quant(&ModelQuantKey::image(model_id, AnchorBackend::Candle, tier))
    });
    if anchors
        .as_ref()
        .is_some_and(|pair| pair.optimized.is_some())
    {
        return None;
    }
    let measured = anchors
        .and_then(|pair| pair.interim_source)
        .filter(|row| row.measured_regime.staged)
        .map(|row| row.measured_peak_bytes());
    measured
        .or_else(|| {
            measured_sequential_peak_gb(manifest, tier)
                .map(crate::admission::budget::gib_to_bytes_rounded)
        })
        .map(|bytes| bytes.saturating_add(overlay_bytes))
}

/// Compute the catalog-only minimum for an image route cell from the packaged anchor store with
/// zero model-file reads (`SW-7419` / `MMA-3`, `E1`, `E2`, `D5`, `E7`).
#[allow(clippy::too_many_arguments)]
pub fn image_cell_minimum_for_manifest(
    model_id: &str,
    manifest_entry: &JsonObject,
    backend: &str,
    tier: &str,
    width: u32,
    height: u32,
    batch: u32,
    reference_count: u32,
    overlay_bytes: u64,
    mode: &str,
    exact_replay_pinned: bool,
) -> Option<ComputedMinimum> {
    let store = sceneworks_core::memory_anchor::packaged_memory_anchors()?;
    let mut wrapper = JsonObject::new();
    wrapper.insert(
        "modelManifestEntry".to_owned(),
        serde_json::Value::Object(manifest_entry.clone()),
    );
    let imported_family = extract_imported_checkpoint_family(&wrapper);
    let imported_weight_bytes = extract_imported_checkpoint_weight_bytes(&wrapper);
    let imported_transformer_only = is_imported_checkpoint_transformer_only(&wrapper);
    match compute_image_cell_minimum(
        &ImageCellMinimumRequest {
            model_id,
            imported_family: imported_family.as_deref(),
            imported_weight_bytes,
            imported_transformer_only,
            backend,
            tier,
            width,
            height,
            batch,
            reference_count,
            overlay_bytes,
            mode,
            exact_replay_pinned,
            unpriced_overlay: false,
        },
        store,
    ) {
        MinimumResolution::Resolved(mut min) => {
            if backend == "candle" {
                if let Some(floor) = declared_staged_area_floor_bytes(
                    Some(store),
                    model_id,
                    manifest_entry,
                    tier,
                    overlay_bytes,
                ) {
                    if floor > min.minimum_bytes {
                        min.minimum_bytes = floor;
                        min.basis = EvidenceBasis::Floor;
                        min.source_anchor_id = None;
                    }
                    min.reserve_rule = sceneworks_core::admission::MinimumReserveRule::AtLeastBytes(
                        crate::admission::budget::gib_to_bytes_rounded(
                            crate::fit_gate::dedicated_vram_reserve().gb,
                        ),
                    );
                }
            }
            Some(min)
        }
        MinimumResolution::None { .. } => None,
    }
}

fn enrich_refusal_with_minimum(
    refusal: AdmissionRefusal,
    minimum: &ComputedMinimum,
    live_budget_bytes: u64,
) -> AdmissionRefusal {
    refusal.with_minimum_context(
        minimum.model_id.clone(),
        minimum.tier.clone(),
        minimum.backend.clone(),
        minimum.minimum_bytes,
        live_budget_bytes,
        minimum.basis,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_optimized_minimum_admitted_plan(
    route_id: &str,
    backend: &str,
    tier: &str,
    phase: AdmissionPhase,
    minimum: &ComputedMinimum,
    live_budget_bytes: u64,
    cache_state: MemoryCacheState,
    strategy: MemoryStrategy,
    parameters: MemoryStrategyParameters,
    reselected_at_run: bool,
) -> AdmittedPlan {
    let mut domain_peaks = BTreeMap::new();
    domain_peaks.insert(minimum.domain, minimum.minimum_bytes);
    let plan_digest = AdmittedPlan::compute_plan_digest(
        route_id,
        backend,
        tier,
        strategy,
        &parameters,
        None,
        minimum.basis,
        &domain_peaks,
        false,
    );
    AdmittedPlan {
        route_id: route_id.to_owned(),
        backend: backend.to_owned(),
        phase,
        tier: tier.to_owned(),
        strategy,
        parameters,
        selected_feature_id: None,
        parameter_summary: format!("{parameters:?}"),
        evidence_basis: minimum.basis,
        binding_domain: minimum.domain,
        binding_stage_id: "minimum_optimized_composition".to_owned(),
        priced_peak_bytes: minimum.minimum_bytes,
        domain_peaks,
        budget_snapshot: Some(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(minimum.domain, live_budget_bytes, 0, 0, 0),
            cache_state,
        )),
        unpriced_legacy_admitted: false,
        reselected_at_run,
        skipped_non_equivalent: Vec::new(),
        plan_digest,
        minimum_bytes: Some(minimum.minimum_bytes),
        minimum_basis: Some(minimum.basis),
    }
}

fn request_lora_size_bytes(lora: &serde_json::Value) -> Option<u64> {
    lora.get("sizeBytes")
        .or_else(|| lora.get("fileSizeBytes"))
        .or_else(|| lora.pointer("/source/sizeBytes"))
        .and_then(serde_json::Value::as_u64)
        .filter(|&b| b > 0)
}

/// Compute request LoRA/overlay bytes for cell-minimum sizing (`SW-7419`).
///
/// Mirrors `sceneworks_core::admission::minimum::extract_image_overlay_bytes` (checking
/// `sizeBytes`, `fileSizeBytes`, and `/source/sizeBytes` on each `request.loras` entry). When all
/// requested LoRAs carry request-level sizes, returns their sum with zero extra disk reads; when
/// any entry omits its size (for example, a mixed stack combining catalog-sized and legacy unsized
/// adapters), resolves missing adapters from `LoadSpec`'s prepared file pins (falling back to
/// `safetensors_path_bytes`) so unsized adapters are never dropped.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn request_overlay_bytes_for_minimum(
    loras: &[serde_json::Value],
    spec: Option<&gen_core::LoadSpec>,
) -> u64 {
    let mut from_request: u64 = 0;
    let mut missing_request_size = false;
    for lora in loras {
        if let Some(size) = request_lora_size_bytes(lora) {
            from_request = from_request.saturating_add(size);
        } else {
            missing_request_size = true;
        }
    }
    if !loras.is_empty() && !missing_request_size {
        return from_request;
    }
    let Some(spec) = spec else {
        return from_request;
    };
    let adapter_bytes = |adapter: &gen_core::AdapterSpec| -> u64 {
        if let Ok(Some(pin)) = spec.prepared_file_pin_for(&adapter.path) {
            pin.target_fingerprint().size
        } else {
            gen_core::safetensors_path_bytes(&adapter.path)
        }
    };
    let mut from_spec: u64 = 0;
    for adapter in &spec.adapters {
        from_spec = from_spec.saturating_add(adapter_bytes(adapter));
    }
    if loras.len() == spec.adapters.len() {
        let mut merged: u64 = 0;
        for (lora, adapter) in loras.iter().zip(&spec.adapters) {
            let size = request_lora_size_bytes(lora).unwrap_or_else(|| adapter_bytes(adapter));
            merged = merged.saturating_add(size);
        }
        return merged.max(from_spec);
    }
    from_spec.max(from_request)
}

/// Emit a below-minimum `Run`-phase [`MemoryWarning`] when a completed MLX request evaluation ran
/// on a standard-reserve live budget strictly below `minimum.minimum_bytes` (`SW-7419`, `D8`, `E5`).
#[cfg(target_os = "macos")]
pub(crate) fn below_minimum_warning_for_mlx_evaluation(
    evaluation: &crate::mlx_fit_gate::MlxRequestEvaluation,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> Option<MemoryWarning> {
    if exact_replay.is_some() {
        return None;
    }
    let min =
        minimum.filter(|m| !m.exact_replay_pinned && m.domain == BudgetDomain::UnifiedMemory)?;
    let live_budget_bytes = mlx_minimum_live_budget_bytes(evaluation.context.budget, Some(min));
    if live_budget_bytes < min.minimum_bytes {
        Some(MemoryWarning::below_minimum(
            Some(min.model_id.clone()),
            Some(min.tier.clone()),
            Some(min.backend.clone()),
            min.domain,
            min.minimum_bytes,
            min.basis,
            live_budget_bytes,
            MemoryWarningPhase::Run,
        ))
    } else {
        None
    }
}

/// Emit a below-minimum [`MemoryWarning`] for a Candle lane whose live device-VRAM budget is
/// strictly below `minimum.minimum_bytes` yet today's rule admitted (`SW-7419`, `D8`, `E5`).
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn below_minimum_warning_for_candle_budget(
    live_budget_bytes: Option<u64>,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
    phase: MemoryWarningPhase,
) -> Option<MemoryWarning> {
    if exact_replay.is_some() {
        return None;
    }
    let min = minimum.filter(|m| !m.exact_replay_pinned && m.domain == BudgetDomain::DeviceVram)?;
    let avail = live_budget_bytes?;
    if avail < min.minimum_bytes {
        Some(MemoryWarning::below_minimum(
            Some(min.model_id.clone()),
            Some(min.tier.clone()),
            Some(min.backend.clone()),
            min.domain,
            min.minimum_bytes,
            min.basis,
            avail,
            phase,
        ))
    } else {
        None
    }
}

/// Strategy depth rank for comparing how aggressive an optimization composition is.
/// Deeper strategies engage strictly more memory optimizations than shallower ones.
const fn strategy_depth_rank(strategy: MemoryStrategy) -> u8 {
    match strategy {
        MemoryStrategy::Resident => 0,
        MemoryStrategy::StagedResidency => 1,
        MemoryStrategy::BoundedDecode => 2,
        MemoryStrategy::BoundedAttention => 3,
        MemoryStrategy::BoundedTransformerResidency => 4,
    }
}

/// Resolve the MLX unified live budget for minimum-memory comparisons using the standard
/// `mlx_unified_reserve_bytes` resolved through `minimum.reserve_rule`, aligning the MLX
/// `Evidence` path (whose `budget.reserved_headroom_bytes` holds `foreign_reserve_bytes`)
/// with `mlx_fit_gate/request.rs`, API submit, and the pre-guard (`SW-7419`).
fn mlx_minimum_live_budget_bytes(
    budget: gen_core::MemoryBudget,
    minimum: Option<&ComputedMinimum>,
) -> u64 {
    let total_gb = budget.total_bytes as f64 / crate::fit_gate::BYTES_PER_GIB;
    let standard_reserve_bytes = super::budget::mlx_unified_reserve_bytes(total_gb);
    let mut std_budget = budget;
    std_budget.reserved_headroom_bytes = minimum.map_or(standard_reserve_bytes, |m| {
        m.reserve_rule.resolve_reserve_bytes(standard_reserve_bytes)
    });
    std_budget.effective_bytes()
}

/// Apply the MMA-3 minimum-memory admission rule (`D4`, `D8`, `E5`, `E6`, `E10`) on top of an
/// image route family's legacy [`AdmissionDecision`].
///
/// - Exact-replay pins (`exact_replay.is_some()`), absent minimums (`D3`), unavailable live budget
///   probes (`E10`), and domain mismatches (e.g. `HostRam` vs `DeviceVram`, `MEM-3`) leave the
///   legacy decision completely unchanged with no warning.
/// - At or above the minimum (`live_budget_bytes >= min.minimum_bytes`, `D4`):
///   - Legacy `Admit(plan)` keeps the lane's cheapest fitting composition and stamps
///     `minimum_bytes` / `minimum_basis` with no warning.
///   - Legacy `Refuse(refusal)` with `reason_code == "insufficient_memory"` is overridden with an
///     `Admit` at the cell's optimized composition (`E6`), with no warning. Non-memory structural
///     refusals (`replay_unavailable`, `geometry_envelope_exceeded`, `unpriced_recipe`,
///     `invalid_pricing_plan`, `budget_probe_unavailable`) are never overridden.
/// - Strictly below the minimum (`live_budget_bytes < min.minimum_bytes`, `D8`, `E5`):
///   - Legacy `Admit(plan)` is NEVER refused: it runs in the optimized composition (when
///     `engage_optimized_below_minimum` is true and the optimized strategy is deeper than `plan`),
///     stamps `minimum_bytes` / `minimum_basis`, and emits a [`MemoryWarning`].
///   - Legacy `Refuse(refusal)` keeps today's refusal enriched with minimum context.
#[allow(clippy::too_many_arguments)]
pub fn apply_image_minimum_policy(
    legacy: AdmissionDecision,
    route_id: &str,
    backend: &str,
    tier: &str,
    domain: BudgetDomain,
    phase: AdmissionPhase,
    warning_phase: MemoryWarningPhase,
    cache_state: MemoryCacheState,
    minimum: Option<&ComputedMinimum>,
    live_budget_bytes: Option<u64>,
    exact_replay: Option<&ExactReplayPin>,
    optimized_override: Option<(MemoryStrategy, MemoryStrategyParameters)>,
    engage_optimized_below_minimum: bool,
    plan_strategy_for_reselect: Option<(MemoryStrategy, MemoryStrategyParameters)>,
) -> MinimumAwareAdmission {
    if exact_replay.is_some() {
        return MinimumAwareAdmission {
            decision: legacy,
            warning: None,
        };
    }
    let Some(min) = minimum else {
        return MinimumAwareAdmission {
            decision: legacy,
            warning: None,
        };
    };
    if min.exact_replay_pinned || min.domain != domain {
        return MinimumAwareAdmission {
            decision: legacy,
            warning: None,
        };
    }
    let Some(live_budget_bytes) = live_budget_bytes else {
        return MinimumAwareAdmission {
            decision: legacy,
            warning: None,
        };
    };
    let (opt_strategy, opt_parameters) =
        optimized_override.unwrap_or((min.optimized_strategy, min.optimized_parameters));

    if live_budget_bytes >= min.minimum_bytes {
        match legacy {
            AdmissionDecision::Admit(mut plan) => {
                plan.minimum_bytes = Some(min.minimum_bytes);
                plan.minimum_basis = Some(min.basis);
                MinimumAwareAdmission {
                    decision: AdmissionDecision::Admit(plan),
                    warning: None,
                }
            }
            AdmissionDecision::Refuse(refusal)
                if refusal.reason_code == "insufficient_memory"
                    && refusal.replay_unavailable.is_none() =>
            {
                let reselected_at_run = phase == AdmissionPhase::Run
                    && plan_strategy_for_reselect
                        .is_some_and(|(s, p)| s != opt_strategy || p != opt_parameters);
                let admitted = build_optimized_minimum_admitted_plan(
                    route_id,
                    backend,
                    tier,
                    phase,
                    min,
                    live_budget_bytes,
                    cache_state,
                    opt_strategy,
                    opt_parameters,
                    reselected_at_run,
                );
                super::record_admitted_memory_context(&admitted);
                tracing::info!(
                    event = "image_admission_minimum_override_admitted",
                    route = %admitted.route_id,
                    backend = %admitted.backend,
                    tier = %admitted.tier,
                    phase = phase.as_key(),
                    rung = admitted.rung_key(),
                    minimum_bytes = min.minimum_bytes,
                    live_budget_bytes,
                    basis = min.basis.as_key(),
                    "live budget covers cell minimum; admitting optimized composition instead of refusing (D4)"
                );
                MinimumAwareAdmission {
                    decision: AdmissionDecision::Admit(admitted),
                    warning: None,
                }
            }
            other => MinimumAwareAdmission {
                decision: other,
                warning: None,
            },
        }
    } else {
        // Strictly below minimum (D8 + E5).
        match legacy {
            AdmissionDecision::Admit(mut plan) => {
                plan.minimum_bytes = Some(min.minimum_bytes);
                plan.minimum_basis = Some(min.basis);
                if engage_optimized_below_minimum
                    && strategy_depth_rank(plan.strategy) < strategy_depth_rank(opt_strategy)
                {
                    plan.strategy = opt_strategy;
                    plan.parameters = opt_parameters;
                    plan.parameter_summary = format!("{opt_parameters:?}");
                    if phase == AdmissionPhase::Run
                        && plan_strategy_for_reselect
                            .is_some_and(|(s, p)| s != opt_strategy || p != opt_parameters)
                    {
                        plan.reselected_at_run = true;
                    }
                    plan.plan_digest = AdmittedPlan::compute_plan_digest(
                        &plan.route_id,
                        &plan.backend,
                        &plan.tier,
                        plan.strategy,
                        &plan.parameters,
                        plan.selected_feature_id.as_deref(),
                        plan.evidence_basis,
                        &plan.domain_peaks,
                        plan.unpriced_legacy_admitted,
                    );
                }
                let warning = MemoryWarning::below_minimum(
                    Some(min.model_id.clone()),
                    Some(min.tier.clone()),
                    Some(min.backend.clone()),
                    min.domain,
                    min.minimum_bytes,
                    min.basis,
                    live_budget_bytes,
                    warning_phase,
                );
                tracing::warn!(
                    event = "image_admission_below_minimum_warning",
                    route = %plan.route_id,
                    backend = %plan.backend,
                    tier = %plan.tier,
                    phase = warning_phase.as_key(),
                    rung = plan.rung_key(),
                    minimum_bytes = min.minimum_bytes,
                    live_budget_bytes,
                    basis = min.basis.as_key(),
                    "live budget is below cell minimum, but legacy rule admits; proceeding with warning (D8/E5)"
                );
                MinimumAwareAdmission {
                    decision: AdmissionDecision::Admit(plan),
                    warning: Some(warning),
                }
            }
            AdmissionDecision::Refuse(refusal) => MinimumAwareAdmission {
                decision: AdmissionDecision::Refuse(enrich_refusal_with_minimum(
                    refusal,
                    min,
                    live_budget_bytes,
                )),
                warning: None,
            },
            other => MinimumAwareAdmission {
                decision: other,
                warning: None,
            },
        }
    }
}

/// Execution payload returned by the MLX Plan-phase minimum-aware admission bridge.
#[derive(Debug)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) struct AdmittedMlxImagePlan {
    pub(crate) evaluation: crate::mlx_fit_gate::MlxRequestEvaluation,
    pub(crate) admitted_plan: AdmittedPlan,
    pub(crate) warning: Option<MemoryWarning>,
}

/// Execution payload returned by the MLX Run-phase admission bridge so generation consumes
/// precisely the admitted plan.
#[derive(Debug)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) struct AdmittedMlxImageRun {
    pub(crate) evaluation: crate::mlx_fit_gate::MlxRequestEvaluation,
    pub(crate) admitted_plan: AdmittedPlan,
    pub(crate) warning: Option<MemoryWarning>,
}

/// Build the MLX [`ImagePlanAdmissionInput`] and [`SnapshotBackendBudget`] from an
/// [`MlxRequestEvaluation`].
///
/// `mlx_fit_gate` has already applied `ladder_margin_policy` (via
/// `memory_strategy::candidate_admitted_peak_bytes`, stored on `evaluation.admitted_peak_bytes`
/// and each equivalent candidate's `admitted_peak_bytes`) and resolved foreign reserve into
/// `evaluation.context.budget`, so `MarginPolicy::ZERO` is used here to avoid double-charging the
/// estimate margin or reserve (`ADM-7`) while preserving the shared selector's exact allowance on
/// every primary and fallback rung.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn mlx_admission_input_and_budget(
    engine_id: &str,
    tier: &str,
    evaluation: &crate::mlx_fit_gate::MlxRequestEvaluation,
    cache_state: MemoryCacheState,
    exact_replay: Option<&ExactReplayPin>,
) -> (ImagePlanAdmissionInput, SnapshotBackendBudget) {
    let ctx = &evaluation.context;
    let domain_budget = DomainBudget::from_gen_core(BudgetDomain::UnifiedMemory, ctx.budget);
    let snapshot = MemoryBudgetSnapshot::single_domain(domain_budget, cache_state);
    let budget = SnapshotBackendBudget::single(
        "mlx",
        Ok(snapshot),
        ctx.budget.reclaimable_bytes,
        MarginPolicy::ZERO,
    );
    let fallback_candidates = evaluation
        .equivalent_candidates
        .iter()
        .filter(|cand| {
            !(cand.selection.strategy == ctx.selection.strategy
                && cand.selection.parameters == ctx.selection.parameters)
        })
        .map(|cand| {
            // Preserve the shared selector's allowance-charged demand (`admitted_peak_bytes`) and
            // each candidate's own captured foreign reserve (`reserved_headroom_bytes`) via
            // `with_reserve_bytes_override` so both smaller and larger per-candidate reserves match
            // `mlx_fit_gate/request.rs::select_request_with_budget_using_bundle` symmetrically.
            let admitted_bytes = if cand.admitted_peak_bytes > 0 {
                cand.admitted_peak_bytes
            } else {
                cand.predicted_peak_bytes
            };
            CandidateFeature::equivalent(
                None,
                cand.selection.strategy,
                cand.selection.parameters,
                PricingPlan::single_stage(
                    "image_request",
                    MemoryPhase::Denoise,
                    BudgetDomain::UnifiedMemory,
                    admitted_bytes,
                    EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                    evidence_basis_from_authority(cand.optimization_authority),
                ),
                strategy_rung_key(cand.selection.strategy),
            )
            .with_reserve_bytes_override(cand.reserved_headroom_bytes)
        })
        .collect();
    let primary_admitted_bytes = if evaluation.admitted_peak_bytes > 0 {
        evaluation.admitted_peak_bytes
    } else {
        ctx.predicted_peak_bytes
    };
    let input = ImagePlanAdmissionInput {
        route_id: engine_id.to_owned(),
        backend: "mlx".to_owned(),
        tier: tier.to_owned(),
        domain: BudgetDomain::UnifiedMemory,
        strategy: ctx.selection.strategy,
        parameters: ctx.selection.parameters,
        predicted_peak_bytes: Some(primary_admitted_bytes),
        evidence_basis: evidence_basis_from_authority(ctx.optimization_authority),
        evidence_coverage: EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
        is_new_recipe: false,
        recipe_id: None,
        exact_replay: exact_replay.cloned(),
        failure_policy: RouteFailurePolicy::legacy_ordinary(),
        tried_tiers: vec![tier.to_owned()],
        suggestions: Vec::new(),
        fallback_candidates,
    };
    (input, budget)
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn sync_mlx_evaluation_from_admitted_plan(
    evaluation: &mut crate::mlx_fit_gate::MlxRequestEvaluation,
    admitted_plan: &AdmittedPlan,
    cache_state: MemoryCacheState,
) {
    evaluation.context.cache_state = cache_state;
    if evaluation.context.selection.strategy == admitted_plan.strategy
        && evaluation.context.selection.parameters == admitted_plan.parameters
    {
        return;
    }

    let matched = evaluation
        .equivalent_candidates
        .iter()
        .find(|cand| {
            cand.selection.strategy == admitted_plan.strategy
                && cand.selection.parameters == admitted_plan.parameters
        })
        .or_else(|| {
            evaluation
                .equivalent_candidates
                .iter()
                .find(|cand| cand.selection.strategy == admitted_plan.strategy)
        })
        .cloned();

    if let Some(cand) = matched {
        evaluation.memory = cand.memory;
        evaluation.context.selection = cand.selection;
        evaluation.context.optimization_authority = cand.optimization_authority;
        evaluation.context.calibration_abi = cand.calibration_abi;
        evaluation.context.calibration_fingerprint = cand.calibration_fingerprint;
        evaluation.context.predicted_peak_bytes = cand.predicted_peak_bytes;
        evaluation.admitted_peak_bytes = cand.admitted_peak_bytes;
        evaluation.context.evidence_revision = cand.evidence_revision;
        evaluation.context.budget.reserved_headroom_bytes = cand.reserved_headroom_bytes;
        evaluation.process_limit_bytes = cand.process_limit_bytes;
        evaluation.prefix_kv_cache = None;
    } else {
        evaluation.memory =
            generation_memory_for_strategy(admitted_plan.strategy, admitted_plan.parameters);
        evaluation.context.selection.strategy = admitted_plan.strategy;
        evaluation.context.selection.parameters = admitted_plan.parameters;
        evaluation.context.predicted_peak_bytes = admitted_plan.priced_peak_bytes;
        evaluation.admitted_peak_bytes = admitted_plan.priced_peak_bytes;
        evaluation.prefix_kv_cache = None;
    }
}

/// Route MLX image pre-load (`Plan`) admission through [`AdmissionPipeline::admit_plan`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn admit_mlx_image_plan(
    engine_id: &str,
    tier: &str,
    evaluation: &crate::mlx_fit_gate::MlxRequestEvaluation,
    exact_replay: Option<&ExactReplayPin>,
) -> WorkerResult<AdmittedPlan> {
    let (input, budget) = mlx_admission_input_and_budget(
        engine_id,
        tier,
        evaluation,
        MemoryCacheState::Cold,
        exact_replay,
    );
    admit_image_plan(&input, &budget)
}

/// Minimum-aware MLX image pre-load (`Plan`) admission (`SW-7419` / `MMA-3`, `D4`, `D8`, `E5`,
/// `E6`).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn admit_mlx_image_plan_with_minimum(
    engine_id: &str,
    tier: &str,
    mut evaluation: crate::mlx_fit_gate::MlxRequestEvaluation,
    exact_replay: Option<&ExactReplayPin>,
    minimum: Option<&ComputedMinimum>,
) -> WorkerResult<AdmittedMlxImagePlan> {
    let (input, budget) = mlx_admission_input_and_budget(
        engine_id,
        tier,
        &evaluation,
        MemoryCacheState::Cold,
        exact_replay,
    );
    let request = input.into_admission_request();
    let legacy = AdmissionPipeline::admit_plan(&request, &budget);
    let live_budget_bytes = Some(mlx_minimum_live_budget_bytes(
        evaluation.context.budget,
        minimum,
    ));
    let resolved = apply_image_minimum_policy(
        legacy,
        engine_id,
        "mlx",
        tier,
        BudgetDomain::UnifiedMemory,
        AdmissionPhase::Plan,
        MemoryWarningPhase::Claim,
        MemoryCacheState::Cold,
        minimum,
        live_budget_bytes,
        exact_replay,
        None,
        true,
        None,
    );
    let admitted_plan = match resolved.decision {
        AdmissionDecision::Admit(admitted) => {
            super::record_admitted_memory_context(&admitted);
            admitted
        }
        AdmissionDecision::Refuse(refusal) => return Err(refusal_to_worker_error(refusal)),
        AdmissionDecision::NotRouted { route_id, reason } => {
            return Err(refusal_to_worker_error(
                AdmissionRefusal::invalid_plan(
                    &route_id,
                    AdmissionPhase::Plan,
                    BudgetDomain::UnifiedMemory,
                    reason.clone(),
                )
                .with_message(reason),
            ));
        }
    };
    sync_mlx_evaluation_from_admitted_plan(&mut evaluation, &admitted_plan, MemoryCacheState::Cold);
    Ok(AdmittedMlxImagePlan {
        evaluation,
        admitted_plan,
        warning: resolved.warning,
    })
}

/// Route MLX image in-cache (`Run`) admission through [`AdmissionPipeline::admit_run`], returning
/// precisely the admitted execution controls and plan.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn admit_mlx_image_run(
    plan_admitted: &AdmittedPlan,
    engine_id: &str,
    tier: &str,
    evaluation: crate::mlx_fit_gate::MlxRequestEvaluation,
    cache_state: MemoryCacheState,
    exact_replay: Option<&ExactReplayPin>,
) -> WorkerResult<AdmittedMlxImageRun> {
    admit_mlx_image_run_with_minimum(
        plan_admitted,
        engine_id,
        tier,
        evaluation,
        cache_state,
        exact_replay,
        None,
    )
}

/// Minimum-aware MLX image in-cache (`Run`) admission (`SW-7419` / `MMA-3`, `D4`, `D8`, `E5`,
/// `E6`).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn admit_mlx_image_run_with_minimum(
    plan_admitted: &AdmittedPlan,
    engine_id: &str,
    tier: &str,
    mut evaluation: crate::mlx_fit_gate::MlxRequestEvaluation,
    cache_state: MemoryCacheState,
    exact_replay: Option<&ExactReplayPin>,
    minimum: Option<&ComputedMinimum>,
) -> WorkerResult<AdmittedMlxImageRun> {
    let (input, budget) =
        mlx_admission_input_and_budget(engine_id, tier, &evaluation, cache_state, exact_replay);
    let request = input.into_admission_request();
    let legacy = AdmissionPipeline::admit_run(plan_admitted, &request, &budget);
    let live_budget_bytes = Some(mlx_minimum_live_budget_bytes(
        evaluation.context.budget,
        minimum,
    ));
    let resolved = apply_image_minimum_policy(
        legacy,
        engine_id,
        "mlx",
        tier,
        BudgetDomain::UnifiedMemory,
        AdmissionPhase::Run,
        MemoryWarningPhase::Run,
        cache_state,
        minimum,
        live_budget_bytes,
        exact_replay,
        None,
        true,
        Some((plan_admitted.strategy, plan_admitted.parameters)),
    );
    let admitted_plan = match resolved.decision {
        AdmissionDecision::Admit(admitted) => {
            super::record_admitted_memory_context(&admitted);
            admitted
        }
        AdmissionDecision::Refuse(refusal) => return Err(refusal_to_worker_error(refusal)),
        AdmissionDecision::NotRouted { route_id, reason } => {
            return Err(refusal_to_worker_error(
                AdmissionRefusal::invalid_plan(
                    &route_id,
                    AdmissionPhase::Run,
                    BudgetDomain::UnifiedMemory,
                    reason.clone(),
                )
                .with_message(reason),
            ));
        }
    };
    sync_mlx_evaluation_from_admitted_plan(&mut evaluation, &admitted_plan, cache_state);
    Ok(AdmittedMlxImageRun {
        evaluation,
        admitted_plan,
        warning: resolved.warning,
    })
}

/// One contract-validated `FeatureClass::Equivalent` Candle rung alternative that `Plan` (for
/// exact-replay rung locking) or `Run` (for fresh-generation tightening reselection) may admit and
/// synchronize verbatim into execution controls.
#[derive(Clone, Debug)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) struct CandleEquivalentCandidate {
    pub(crate) strategy: MemoryStrategy,
    pub(crate) parameters: MemoryStrategyParameters,
    pub(crate) generation_memory: Option<GenerationMemory>,
    pub(crate) context: Option<MemoryRunContext>,
    pub(crate) predicted_peak_gb: f64,
    /// Exact allowance-charged demand (`raw + policy allowance`) graded by the shared selector for
    /// this candidate (or raw floor bytes for legacy manifest rows that have no selector margin).
    pub(crate) admitted_peak_bytes: u64,
    pub(crate) evidence_basis: EvidenceBasis,
    pub(crate) peak_includes_reserve: bool,
    pub(crate) use_sequential: bool,
}

/// Execution payload returned by the Candle `Plan` / `Run` admission bridge so execution consumes
/// precisely the admitted plan (`E1` / `ADM-1`).
#[derive(Clone, Debug)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) struct AdmittedCandleImageExecution {
    pub(crate) admitted_plan: AdmittedPlan,
    pub(crate) generation_memory: Option<GenerationMemory>,
    pub(crate) context: Option<MemoryRunContext>,
    pub(crate) use_sequential: bool,
    pub(crate) predicted_peak_gb: Option<f64>,
    pub(crate) admitted_peak_bytes: Option<u64>,
    pub(crate) peak_includes_reserve: bool,
    pub(crate) warning: Option<MemoryWarning>,
}

/// Live Candle `Run`-phase VRAM budget derived inside the cache closure from a fresh device probe
/// plus the currently loaded generator's owned/retained VRAM credit.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) struct ResolvedCandleRunBudget {
    pub(crate) raw_budget: Option<crate::fit_gate::VramBudget>,
    pub(crate) credited_budget: Option<crate::fit_gate::VramBudget>,
    pub(crate) reclaimable_gb: f64,
    pub(crate) reserve_gb: f64,
}

/// Resolve the live Candle `Run`-phase VRAM budget from a fresh device probe inside the cache
/// closure (`vram_gate::live_capped_budget_fresh_blocking`), crediting only this loaded
/// generator's owned/reclaimable VRAM so external tightening between `Plan` and `Run` is detected
/// while preserving `ADM-7` parity on cold/warm runs and when the probe is unavailable (`None`).
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn resolve_candle_run_vram_budget(
    live_raw_budget: Option<crate::fit_gate::VramBudget>,
    cache_state: MemoryCacheState,
    provider_resident_bytes: u64,
    retained_weight_bytes: Option<u64>,
    prior_reclaimable_gb: f64,
    plan_reserve_gb: f64,
) -> ResolvedCandleRunBudget {
    let provider_resident_gb = provider_resident_bytes as f64 / crate::fit_gate::BYTES_PER_GIB;
    let retained_gb = retained_weight_bytes.unwrap_or(0) as f64 / crate::fit_gate::BYTES_PER_GIB;
    let self_credit_gb = match cache_state {
        // On a Cold load this generator has not executed yet, so only weights actually allocated
        // during load (measured CUDA delta or retained warm census) may be credited back — never
        // unallocated activation headroom from `note_loaded_peak`.
        MemoryCacheState::Cold => provider_resident_gb.max(retained_gb),
        // On a Warm hit cudarc's caching pool may also hold reusable pages from prior renders up
        // to the pre-job reclaimable high-water mark.
        MemoryCacheState::Warm => provider_resident_gb
            .max(retained_gb)
            .max(prior_reclaimable_gb.max(0.0)),
    };
    let reclaimable_gb = live_raw_budget.map_or(0.0, |live| {
        ((live.free_gb + self_credit_gb.max(0.0)).min(live.total_gb) - live.free_gb).max(0.0)
    });
    let credited_budget =
        live_raw_budget.map(|live| crate::fit_gate::with_reclaimable(live, reclaimable_gb));
    let reserve_gb = if live_raw_budget.is_some() {
        plan_reserve_gb.max(0.0)
    } else {
        0.0
    };
    ResolvedCandleRunBudget {
        raw_budget: live_raw_budget,
        credited_budget,
        reclaimable_gb,
        reserve_gb,
    }
}

/// Inputs describing a Candle image job's resolved plan and live VRAM budget state.
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) struct CandleImageAdmissionParams<'a> {
    pub(crate) engine_id: &'a str,
    pub(crate) tier: &'a str,
    pub(crate) use_sequential: bool,
    pub(crate) generation_memory: Option<GenerationMemory>,
    pub(crate) context: Option<&'a MemoryRunContext>,
    /// Priced peak GiB (either from `adapted_peak_gb` or legacy `needed`/`incurred_peak`).
    pub(crate) predicted_peak_gb: Option<f64>,
    /// Exact allowance-charged demand (`raw + policy allowance`) graded by the shared selector for
    /// the primary candidate, when priced through `candle_memory_strategy` or `KreaTurboFit`.
    /// When `None`, `context.predicted_peak_bytes` or `predicted_peak_gb` is used directly.
    pub(crate) admitted_peak_bytes: Option<u64>,
    /// True when `predicted_peak_gb` already includes the structural pad (`HEADROOM_GB`) and was
    /// graded against the unreserved pool (`ReserveCharge::ExceptPadCarrying`), so reserve must not
    /// be subtracted a second time (`ADM-7`).
    pub(crate) peak_includes_reserve: bool,
    pub(crate) raw_budget: Option<crate::fit_gate::VramBudget>,
    pub(crate) credited_budget: Option<crate::fit_gate::VramBudget>,
    pub(crate) reclaimable_gb: f64,
    pub(crate) reserve_gb: f64,
    pub(crate) cache_state: MemoryCacheState,
    pub(crate) exact_replay: Option<&'a ExactReplayPin>,
    /// Additional contract-validated `FeatureClass::Equivalent` rungs available for fresh-run
    /// tightening reselection (`E1`/`MEM-4`) and exact-replay rung locking (`OPT-6`).
    pub(crate) equivalent_candidates: &'a [CandleEquivalentCandidate],
}

#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
fn gb_to_bytes(gb: f64) -> u64 {
    if !gb.is_finite() || gb <= 0.0 {
        return 0;
    }
    (gb * crate::fit_gate::BYTES_PER_GIB)
        .round()
        .clamp(0.0, u64::MAX as f64) as u64
}

#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
fn candle_primary_strategy_and_params(
    params: &CandleImageAdmissionParams<'_>,
) -> (MemoryStrategy, MemoryStrategyParameters) {
    let strategy = params
        .context
        .map(|ctx| ctx.selection.strategy)
        .unwrap_or_else(|| {
            if params
                .generation_memory
                .is_some_and(|m| m.stream_transformer_blocks)
            {
                MemoryStrategy::BoundedTransformerResidency
            } else if params.generation_memory.is_some_and(|m| m.chunk_attention) {
                MemoryStrategy::BoundedAttention
            } else if params.generation_memory.is_some_and(|m| m.tile_vae_decode) {
                MemoryStrategy::BoundedDecode
            } else if params.use_sequential
                || params.generation_memory.is_some_and(|m| m.stage_residency)
            {
                MemoryStrategy::StagedResidency
            } else {
                MemoryStrategy::Resident
            }
        });
    let parameters = params
        .context
        .map(|ctx| ctx.selection.parameters)
        .unwrap_or_default();
    (strategy, parameters)
}

#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
fn candle_admission_input_and_budget(
    params: &CandleImageAdmissionParams<'_>,
) -> (ImagePlanAdmissionInput, SnapshotBackendBudget) {
    let (strategy, parameters) = candle_primary_strategy_and_params(params);

    let (predicted_peak_bytes, evidence_basis, evidence_coverage) =
        if let Some(ctx) = params.context {
            (
                Some(
                    params
                        .admitted_peak_bytes
                        .filter(|v| *v > 0)
                        .unwrap_or(ctx.predicted_peak_bytes),
                ),
                evidence_basis_from_authority(ctx.optimization_authority),
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            )
        } else if let Some(admitted_bytes) = params.admitted_peak_bytes.filter(|v| *v > 0) {
            (
                Some(admitted_bytes),
                EvidenceBasis::Floor,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            )
        } else if let Some(peak_gb) = params
            .predicted_peak_gb
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            (
                Some(gb_to_bytes(peak_gb)),
                EvidenceBasis::Floor,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            )
        } else {
            (
                None,
                EvidenceBasis::Unpriced,
                EvidenceCoverage::Unclassified,
            )
        };

    let full_reserve_bytes = gb_to_bytes(params.reserve_gb);
    let reserve_bytes = if params.peak_includes_reserve {
        0
    } else {
        full_reserve_bytes
    };
    let probe = match (params.raw_budget, params.credited_budget) {
        (Some(_), Some(budget)) => {
            let total_bytes = gb_to_bytes(budget.total_gb);
            let free_bytes = gb_to_bytes(budget.free_gb).min(total_bytes);
            let committed_bytes = total_bytes.saturating_sub(free_bytes);
            let domain_budget = DomainBudget::new(
                BudgetDomain::DeviceVram,
                total_bytes,
                committed_bytes,
                0,
                reserve_bytes,
            );
            Ok(MemoryBudgetSnapshot::single_domain(
                domain_budget,
                params.cache_state,
            ))
        }
        _ => Err(BudgetUnavailable::new(
            BudgetDomain::DeviceVram,
            "vram_probe_unavailable",
            "live Candle/CUDA VRAM budget probe returned no reading",
        )),
    };

    let fallback_candidates = params
        .equivalent_candidates
        .iter()
        .filter(|cand| !(cand.strategy == strategy && cand.parameters == parameters))
        .map(|cand| {
            // Preserve the shared selector's allowance-charged demand (`admitted_peak_bytes`) and
            // per-candidate pad-carrying reserve semantics (`ReserveCharge::ExceptPadCarrying`)
            // via `with_reserve_bytes_override` so mixed pad-carrying vs reserve-free candidates
            // grade symmetrically in both directions without distorting reported peak bytes.
            let demand_bytes = if cand.admitted_peak_bytes > 0 {
                cand.admitted_peak_bytes
            } else {
                cand.context
                    .as_ref()
                    .map(|ctx| ctx.predicted_peak_bytes)
                    .unwrap_or_else(|| gb_to_bytes(cand.predicted_peak_gb))
            };
            let candidate_reserve_bytes = if cand.peak_includes_reserve {
                0
            } else {
                full_reserve_bytes
            };
            CandidateFeature::equivalent(
                None,
                cand.strategy,
                cand.parameters,
                PricingPlan::single_stage(
                    "image_request",
                    MemoryPhase::Denoise,
                    BudgetDomain::DeviceVram,
                    demand_bytes,
                    EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                    cand.evidence_basis,
                ),
                strategy_rung_key(cand.strategy),
            )
            .with_reserve_bytes_override(candidate_reserve_bytes)
        })
        .collect();

    let budget = SnapshotBackendBudget::single(
        "candle",
        probe,
        gb_to_bytes(params.reclaimable_gb),
        MarginPolicy::ZERO,
    );
    let input = ImagePlanAdmissionInput {
        route_id: params.engine_id.to_owned(),
        backend: "candle".to_owned(),
        tier: params.tier.to_owned(),
        domain: BudgetDomain::DeviceVram,
        strategy,
        parameters,
        predicted_peak_bytes,
        evidence_basis,
        evidence_coverage,
        is_new_recipe: false,
        recipe_id: None,
        exact_replay: params.exact_replay.cloned(),
        failure_policy: RouteFailurePolicy::legacy_ordinary(),
        tried_tiers: vec![params.tier.to_owned()],
        suggestions: Vec::new(),
        fallback_candidates,
    };
    (input, budget)
}

#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
fn sync_candle_execution_from_admitted_plan(
    params: &CandleImageAdmissionParams<'_>,
    admitted_plan: AdmittedPlan,
    warning: Option<MemoryWarning>,
) -> AdmittedCandleImageExecution {
    let (primary_strategy, primary_parameters) = candle_primary_strategy_and_params(params);
    if admitted_plan.strategy == primary_strategy && admitted_plan.parameters == primary_parameters
    {
        let mut context = params.context.cloned();
        if let Some(ctx) = context.as_mut() {
            ctx.cache_state = params.cache_state;
        }
        return AdmittedCandleImageExecution {
            admitted_plan,
            generation_memory: params.generation_memory,
            context,
            use_sequential: params.use_sequential,
            predicted_peak_gb: params.predicted_peak_gb,
            admitted_peak_bytes: params.admitted_peak_bytes,
            peak_includes_reserve: params.peak_includes_reserve,
            warning,
        };
    }

    let matched = params
        .equivalent_candidates
        .iter()
        .find(|cand| {
            cand.strategy == admitted_plan.strategy && cand.parameters == admitted_plan.parameters
        })
        .or_else(|| {
            params
                .equivalent_candidates
                .iter()
                .find(|cand| cand.strategy == admitted_plan.strategy)
        });

    if let Some(cand) = matched {
        let mut context = cand.context.clone();
        if let Some(ctx) = context.as_mut() {
            ctx.cache_state = params.cache_state;
        }
        AdmittedCandleImageExecution {
            admitted_plan,
            generation_memory: cand.generation_memory,
            context,
            use_sequential: cand.use_sequential,
            predicted_peak_gb: Some(cand.predicted_peak_gb),
            admitted_peak_bytes: (cand.admitted_peak_bytes > 0).then_some(cand.admitted_peak_bytes),
            peak_includes_reserve: cand.peak_includes_reserve,
            warning,
        }
    } else {
        let derived_memory = if admitted_plan.strategy == MemoryStrategy::Resident {
            None
        } else {
            Some(generation_memory_for_strategy(
                admitted_plan.strategy,
                admitted_plan.parameters,
            ))
        };
        let mut context = params.context.cloned();
        if let Some(ctx) = context.as_mut() {
            ctx.selection.strategy = admitted_plan.strategy;
            ctx.selection.parameters = admitted_plan.parameters;
            ctx.predicted_peak_bytes = admitted_plan.priced_peak_bytes;
            ctx.cache_state = params.cache_state;
        }
        let use_sequential = derived_memory.is_some_and(|m| m.stage_residency);
        let predicted_peak_gb = if admitted_plan.priced_peak_bytes > 0 {
            Some(admitted_plan.priced_peak_bytes as f64 / crate::fit_gate::BYTES_PER_GIB)
        } else {
            params.predicted_peak_gb
        };
        let admitted_peak_bytes =
            (admitted_plan.priced_peak_bytes > 0).then_some(admitted_plan.priced_peak_bytes);
        AdmittedCandleImageExecution {
            admitted_plan,
            generation_memory: derived_memory,
            context,
            use_sequential,
            predicted_peak_gb,
            admitted_peak_bytes,
            peak_includes_reserve: params.peak_includes_reserve,
            warning,
        }
    }
}

/// Request-specific memory-strategy constraints that minimum-memory overrides must honor
/// (`SW-7419`).
///
/// For example, Krea Turbo with any non-empty LoRA adapter stack disables block streaming
/// (`krea_streamed_blocks_adapter_evidence`) because the provider retains adapter residuals, and
/// Candle W4A8 likewise forbids block streaming (`refuse_w4a8_block_streaming`). When a request
/// forbids the strategy a cell's packaged optimized minimum relies on (such as
/// [`MemoryStrategy::BoundedTransformerResidency`]), that minimum cannot be used to override a
/// refusal or engage the forbidden composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) struct AllowedMemoryStrategies {
    pub(crate) allow_staged_residency: bool,
    pub(crate) allow_streamed_blocks: bool,
}

#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
impl AllowedMemoryStrategies {
    pub(crate) const ALL: Self = Self {
        allow_staged_residency: true,
        allow_streamed_blocks: true,
    };

    pub(crate) fn for_candle_image(sequential_capable: bool, allow_streamed_blocks: bool) -> Self {
        Self {
            allow_staged_residency: sequential_capable,
            allow_streamed_blocks,
        }
    }

    pub(crate) fn allows(self, strategy: MemoryStrategy) -> bool {
        match strategy {
            MemoryStrategy::Resident => true,
            MemoryStrategy::StagedResidency
            | MemoryStrategy::BoundedDecode
            | MemoryStrategy::BoundedAttention => true,
            MemoryStrategy::BoundedTransformerResidency => self.allow_streamed_blocks,
        }
    }

    /// Whether `minimum`'s optimized composition is executable for this request.
    pub(crate) fn allows_minimum(self, minimum: &ComputedMinimum) -> bool {
        self.allows(minimum.optimized_strategy)
    }
}

/// Filter a cell's [`ComputedMinimum`] to only those executable under `allowed` and eligible to
/// override a legacy refusal when the live VRAM budget covers `minimum.minimum_bytes` (`SW-7419`).
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn select_candle_minimum_override(
    cell_minimum: Option<&ComputedMinimum>,
    live_budget_bytes: Option<u64>,
    exact_replay_pinned: bool,
    allowed: AllowedMemoryStrategies,
) -> Option<&ComputedMinimum> {
    cell_minimum.filter(|min| {
        !exact_replay_pinned
            && !min.exact_replay_pinned
            && allowed.allows_minimum(min)
            && live_budget_bytes.is_some_and(|avail| avail >= min.minimum_bytes)
    })
}

/// Apply a `D4` / `E6` minimum-memory optimized composition override to a Candle image request's
/// mutable execution controls when the live VRAM budget covers `minimum` and `allowed` permits
/// `minimum.optimized_strategy` (`SW-7419` / `MMA-3`).
///
/// Returns `None` without mutating any output when `allowed` forbids `minimum.optimized_strategy`
/// (e.g., Krea Turbo with a LoRA stack or W4A8 forbidding `BoundedTransformerResidency`), so the
/// caller preserves its existing refusal. Otherwise returns `Some(use_sequential)`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn apply_candle_minimum_override(
    minimum: &ComputedMinimum,
    allowed: AllowedMemoryStrategies,
    generation_memory: &mut Option<GenerationMemory>,
    adapted_peak_gb: &mut Option<f64>,
    admitted_peak_bytes: &mut Option<u64>,
    peak_includes_reserve: &mut bool,
) -> Option<bool> {
    if !allowed.allows_minimum(minimum) {
        return None;
    }
    let mut mem =
        generation_memory_for_strategy(minimum.optimized_strategy, minimum.optimized_parameters);
    if !allowed.allow_staged_residency {
        mem.stage_residency = false;
    }
    if !allowed.allow_streamed_blocks {
        mem.stream_transformer_blocks = false;
        mem.transformer_window_size = None;
    }
    let use_sequential = mem.stage_residency;
    *generation_memory = if minimum.optimized_strategy == MemoryStrategy::Resident
        && !mem.stage_residency
        && !mem.tile_vae_decode
        && !mem.chunk_attention
        && !mem.stream_transformer_blocks
    {
        None
    } else {
        Some(mem)
    };
    *adapted_peak_gb = Some(minimum.minimum_bytes as f64 / crate::fit_gate::BYTES_PER_GIB);
    *admitted_peak_bytes = Some(minimum.minimum_bytes);
    *peak_includes_reserve = false;
    tracing::info!(
        event = "candle_image_minimum_override_admitted",
        model = %minimum.model_id,
        tier = %minimum.tier,
        strategy = ?minimum.optimized_strategy,
        use_sequential,
        minimum_bytes = minimum.minimum_bytes,
        basis = minimum.basis.as_key(),
        "live Candle VRAM budget covers cell minimum; selecting optimized composition instead of legacy refusal (D4)"
    );
    Some(use_sequential)
}

/// Compute the live effective Candle VRAM budget in bytes for comparing against a [`ComputedMinimum`].
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn candle_effective_live_budget_bytes(
    params: &CandleImageAdmissionParams<'_>,
    minimum: Option<&ComputedMinimum>,
) -> Option<u64> {
    let (_, credited) = (params.raw_budget?, params.credited_budget?);
    let free_bytes = gb_to_bytes(credited.free_gb).min(gb_to_bytes(credited.total_gb));
    let default_reserve = gb_to_bytes(params.reserve_gb);
    let effective_reserve = minimum.map_or(default_reserve, |m| {
        m.reserve_rule.resolve_reserve_bytes(default_reserve)
    });
    Some(free_bytes.saturating_sub(effective_reserve))
}

/// Route Candle image pre-load (`Plan`) admission through [`AdmissionPipeline::admit_plan`],
/// returning synchronized execution controls for the Plan-admitted rung.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn admit_candle_image_plan(
    params: &CandleImageAdmissionParams<'_>,
) -> WorkerResult<AdmittedCandleImageExecution> {
    admit_candle_image_plan_with_minimum(params, None)
}

/// Minimum-aware Candle image pre-load (`Plan`) admission (`SW-7419` / `MMA-3`, `D4`, `D8`, `E5`,
/// `E6`).
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn admit_candle_image_plan_with_minimum(
    params: &CandleImageAdmissionParams<'_>,
    minimum: Option<&ComputedMinimum>,
) -> WorkerResult<AdmittedCandleImageExecution> {
    let (input, budget) = candle_admission_input_and_budget(params);
    let request = input.into_admission_request();
    let legacy = AdmissionPipeline::admit_plan(&request, &budget);
    let live_budget_bytes = candle_effective_live_budget_bytes(params, minimum);
    let resolved = apply_image_minimum_policy(
        legacy,
        params.engine_id,
        "candle",
        params.tier,
        BudgetDomain::DeviceVram,
        AdmissionPhase::Plan,
        MemoryWarningPhase::Claim,
        params.cache_state,
        minimum,
        live_budget_bytes,
        params.exact_replay,
        None,
        true,
        None,
    );
    let admitted_plan = match resolved.decision {
        AdmissionDecision::Admit(admitted) => {
            super::record_admitted_memory_context(&admitted);
            admitted
        }
        AdmissionDecision::Refuse(refusal) => return Err(refusal_to_worker_error(refusal)),
        AdmissionDecision::NotRouted { route_id, reason } => {
            return Err(refusal_to_worker_error(
                AdmissionRefusal::invalid_plan(
                    &route_id,
                    AdmissionPhase::Plan,
                    BudgetDomain::DeviceVram,
                    reason.clone(),
                )
                .with_message(reason),
            ));
        }
    };
    Ok(sync_candle_execution_from_admitted_plan(
        params,
        admitted_plan,
        resolved.warning,
    ))
}

/// Route Candle image in-cache (`Run`) admission through [`AdmissionPipeline::admit_run`],
/// returning precisely the admitted execution controls and plan.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn admit_candle_image_run(
    plan_admitted: &AdmittedPlan,
    params: &CandleImageAdmissionParams<'_>,
) -> WorkerResult<AdmittedCandleImageExecution> {
    admit_candle_image_run_with_minimum(plan_admitted, params, None)
}

/// Minimum-aware Candle image in-cache (`Run`) admission (`SW-7419` / `MMA-3`, `D4`, `D8`, `E5`,
/// `E6`).
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn admit_candle_image_run_with_minimum(
    plan_admitted: &AdmittedPlan,
    params: &CandleImageAdmissionParams<'_>,
    minimum: Option<&ComputedMinimum>,
) -> WorkerResult<AdmittedCandleImageExecution> {
    let (input, budget) = candle_admission_input_and_budget(params);
    let request = input.into_admission_request();
    let legacy = AdmissionPipeline::admit_run(plan_admitted, &request, &budget);
    let live_budget_bytes = candle_effective_live_budget_bytes(params, minimum);
    let resolved = apply_image_minimum_policy(
        legacy,
        params.engine_id,
        "candle",
        params.tier,
        BudgetDomain::DeviceVram,
        AdmissionPhase::Run,
        MemoryWarningPhase::Run,
        params.cache_state,
        minimum,
        live_budget_bytes,
        params.exact_replay,
        None,
        true,
        Some((plan_admitted.strategy, plan_admitted.parameters)),
    );
    let admitted_plan = match resolved.decision {
        AdmissionDecision::Admit(admitted) => {
            super::record_admitted_memory_context(&admitted);
            admitted
        }
        AdmissionDecision::Refuse(refusal) => return Err(refusal_to_worker_error(refusal)),
        AdmissionDecision::NotRouted { route_id, reason } => {
            return Err(refusal_to_worker_error(
                AdmissionRefusal::invalid_plan(
                    &route_id,
                    AdmissionPhase::Run,
                    BudgetDomain::DeviceVram,
                    reason.clone(),
                )
                .with_message(reason),
            ));
        }
    };
    Ok(sync_candle_execution_from_admitted_plan(
        params,
        admitted_plan,
        resolved.warning,
    ))
}

/// Execution payloads returned by Candle `Plan` / `Run` admission when a Hires.fix request carries
/// both a refinement (or single) pass and an optional independently priced first pass.
#[derive(Clone, Debug)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) struct AdmittedCandleImagePasses {
    pub(crate) refinement: AdmittedCandleImageExecution,
    pub(crate) first_pass: Option<AdmittedCandleImageExecution>,
}

/// Admit a Candle image job's refinement (or single) pass and, when present, its independently
/// priced Hires.fix first pass at `Plan` phase before loading weights.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn admit_candle_image_plan_passes(
    refinement_params: &CandleImageAdmissionParams<'_>,
    first_pass_params: Option<&CandleImageAdmissionParams<'_>>,
) -> WorkerResult<AdmittedCandleImagePasses> {
    admit_candle_image_plan_passes_with_minimum(
        refinement_params,
        first_pass_params,
        None,
        None,
        AllowedMemoryStrategies::ALL,
    )
}

/// Minimum-aware multi-pass Candle `Plan` admission (`SW-7419` / `MMA-3`).
///
/// Filters each pass's [`ComputedMinimum`] through `allowed` so a request with restricted
/// compositions (such as Krea Turbo with LoRA adapters or W4A8 forbidding block streaming) cannot
/// override a refusal or upgrade into a disallowed composition.
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn admit_candle_image_plan_passes_with_minimum(
    refinement_params: &CandleImageAdmissionParams<'_>,
    first_pass_params: Option<&CandleImageAdmissionParams<'_>>,
    refinement_minimum: Option<&ComputedMinimum>,
    first_pass_minimum: Option<&ComputedMinimum>,
    allowed: AllowedMemoryStrategies,
) -> WorkerResult<AdmittedCandleImagePasses> {
    let refinement_minimum = refinement_minimum.filter(|min| allowed.allows_minimum(min));
    let first_pass_minimum = first_pass_minimum
        .or(refinement_minimum)
        .filter(|min| allowed.allows_minimum(min));
    let refinement = admit_candle_image_plan_with_minimum(refinement_params, refinement_minimum)?;
    let first_pass = match first_pass_params {
        Some(params) => Some(admit_candle_image_plan_with_minimum(
            params,
            first_pass_minimum,
        )?),
        None => None,
    };
    Ok(AdmittedCandleImagePasses {
        refinement,
        first_pass,
    })
}

/// Revalidate a Candle image job's refinement (or single) pass and, when present, its
/// independently priced Hires.fix first pass against the live `Run` VRAM budget via
/// [`admit_candle_image_run`].
///
/// Ensures Plan-to-Run tightening cannot admit a cheaper refinement rung while leaving an
/// independently selected first-pass rung stale and over-budget: both passes are revalidated and
/// synchronized, or either pass refuses cleanly before rendering begins.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn admit_candle_image_run_passes(
    refinement_plan: &AdmittedPlan,
    refinement_params: &CandleImageAdmissionParams<'_>,
    first_pass: Option<(&AdmittedPlan, &CandleImageAdmissionParams<'_>)>,
) -> WorkerResult<AdmittedCandleImagePasses> {
    admit_candle_image_run_passes_with_minimum(
        refinement_plan,
        refinement_params,
        first_pass,
        None,
        None,
        AllowedMemoryStrategies::ALL,
    )
}

/// Minimum-aware multi-pass Candle `Run` admission (`SW-7419` / `MMA-3`).
///
/// Filters each pass's [`ComputedMinimum`] through `allowed` to preserve request-specific
/// composition restrictions across Plan-to-Run revalidation.
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn admit_candle_image_run_passes_with_minimum(
    refinement_plan: &AdmittedPlan,
    refinement_params: &CandleImageAdmissionParams<'_>,
    first_pass: Option<(&AdmittedPlan, &CandleImageAdmissionParams<'_>)>,
    refinement_minimum: Option<&ComputedMinimum>,
    first_pass_minimum: Option<&ComputedMinimum>,
    allowed: AllowedMemoryStrategies,
) -> WorkerResult<AdmittedCandleImagePasses> {
    let refinement_minimum = refinement_minimum.filter(|min| allowed.allows_minimum(min));
    let first_pass_minimum = first_pass_minimum
        .or(refinement_minimum)
        .filter(|min| allowed.allows_minimum(min));
    let refinement = admit_candle_image_run_with_minimum(
        refinement_plan,
        refinement_params,
        refinement_minimum,
    )?;
    let first_pass = match first_pass {
        Some((plan, params)) => Some(admit_candle_image_run_with_minimum(
            plan,
            params,
            first_pass_minimum,
        )?),
        None => None,
    };
    Ok(AdmittedCandleImagePasses {
        refinement,
        first_pass,
    })
}

// ---------------------------------------------------------------------------------------------
// SW-7054: Remaining image routes (geometry envelope, MLX residency/bespoke, Candle bespoke
// shared-ladder & base/floor, conditioning overlay, Krea control FloorFirst, imported warm
// workspace / phase host RAM, MOSS-Image batch chunking, InstantID)
// ---------------------------------------------------------------------------------------------

/// Admit a request against the manifest's declared request-geometry envelope through
/// [`AdmissionPipeline::admit_geometry_envelope`].
pub fn admit_image_geometry_envelope(
    route_id: &str,
    manifest_entry: &JsonObject,
    width: u32,
    height: u32,
    reference_count: u32,
    batch: u32,
) -> AdmissionDecision {
    let domain = if cfg!(target_os = "macos") {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    AdmissionPipeline::admit_geometry_envelope(
        route_id,
        manifest_entry,
        width,
        height,
        reference_count,
        batch,
        domain,
    )
}

/// Evaluate MLX load-time residency policy (`Resident` -> `Sequential` -> `Refuse`) through
/// [`AdmissionPipeline`] (`AdmissionRouteFamily::MlxImageResidencyPolicy`).
///
/// Preserves the exact two-candidate peak order (`Resident`, then `StagedResidency` when
/// `sequential_capable`) and `AdmitUnpriced` / `AdmitOnProbeUnavailable` posture (`ADM-7`, `ADM-8`).
pub fn admit_mlx_residency_policy(
    route_id: &str,
    resident_needed_gb: Option<f64>,
    sequential_needed_gb: Option<f64>,
    sequential_capable: bool,
    available_total_gb: Option<f64>,
) -> AdmissionDecision {
    let profile = sceneworks_core::admission::route_admission_profile(
        sceneworks_core::admission::AdmissionRouteFamily::MlxImageResidencyPolicy,
    );
    let probe = match available_total_gb {
        Some(avail) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(
                BudgetDomain::UnifiedMemory,
                super::budget::gib_to_bytes_rounded(avail),
                0,
                0,
                0,
            ),
            MemoryCacheState::Cold,
        )),
        None => Err(BudgetUnavailable::new(
            BudgetDomain::UnifiedMemory,
            "mlx_unified_total_unavailable",
            "MLX unified memory total could not be read",
        )),
    };
    let mut candidates = Vec::with_capacity(2);
    let make_plan = |stage_id: &str, needed_gb: Option<f64>| match (needed_gb, available_total_gb) {
        (Some(needed), Some(avail)) => {
            let (need_b, _) = super::gib_pair_to_exact_bytes(needed, avail);
            PricingPlan::single_stage(
                stage_id,
                MemoryPhase::Denoise,
                BudgetDomain::UnifiedMemory,
                need_b,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                EvidenceBasis::Floor,
            )
        }
        (Some(needed), None) => PricingPlan::single_stage(
            stage_id,
            MemoryPhase::Denoise,
            BudgetDomain::UnifiedMemory,
            super::budget::gib_to_bytes_rounded(needed),
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Floor,
        ),
        (None, _) => PricingPlan::unpriced(
            stage_id,
            MemoryPhase::Denoise,
            BudgetDomain::UnifiedMemory,
            EvidenceBasis::Unpriced,
        ),
    };
    candidates.push(CandidateFeature::equivalent(
        None,
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        make_plan("mlx_residency_resident", resident_needed_gb),
        strategy_rung_key(MemoryStrategy::Resident),
    ));
    if sequential_capable {
        candidates.push(CandidateFeature::equivalent(
            None,
            MemoryStrategy::StagedResidency,
            MemoryStrategyParameters::default(),
            make_plan("mlx_residency_sequential", sequential_needed_gb),
            strategy_rung_key(MemoryStrategy::StagedResidency),
        ));
    }
    let request = AdmissionRequest::new(
        route_id,
        "mlx",
        "load_residency",
        BudgetDomain::UnifiedMemory,
        candidates,
    )
    .with_profile(&profile);
    let budget = SnapshotBackendBudget::single("mlx", probe, 0, MarginPolicy::ZERO);
    let decision = AdmissionPipeline::admit_plan(&request, &budget);
    if let AdmissionDecision::Admit(ref admitted) = decision {
        super::record_admitted_memory_context(admitted);
    }
    decision
}

/// Evaluate Candle bespoke base/catalog or uncataloged floor admission (`Resident` -> `Sequential`
/// -> `Refuse`) through [`AdmissionPipeline`] (`AdmissionRouteFamily::CandleBespokeBaseFloor`).
#[allow(clippy::too_many_arguments)]
pub fn admit_candle_base_load(
    route_id: &str,
    tier: &str,
    resident_needed_gb: Option<f64>,
    sequential_needed_gb: Option<f64>,
    sequential_capable: bool,
    free_vram_gb: Option<f64>,
    evidence_basis: EvidenceBasis,
) -> AdmissionDecision {
    let profile = sceneworks_core::admission::route_admission_profile(
        sceneworks_core::admission::AdmissionRouteFamily::CandleBespokeBaseFloor,
    );
    let probe = match free_vram_gb {
        Some(free) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(
                BudgetDomain::DeviceVram,
                super::budget::gib_to_bytes_rounded(free),
                0,
                0,
                0,
            ),
            MemoryCacheState::Cold,
        )),
        None => Err(BudgetUnavailable::new(
            BudgetDomain::DeviceVram,
            "vram_probe_unavailable",
            format!("{route_id} CUDA VRAM budget is unavailable"),
        )),
    };
    let make_plan = |stage_id: &str, needed_gb: Option<f64>| match (needed_gb, free_vram_gb) {
        (Some(needed), Some(free)) => {
            let (need_b, _) = super::gib_pair_to_exact_bytes(needed, free);
            PricingPlan::single_stage(
                stage_id,
                MemoryPhase::Denoise,
                BudgetDomain::DeviceVram,
                need_b,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                evidence_basis,
            )
        }
        (Some(needed), None) => PricingPlan::single_stage(
            stage_id,
            MemoryPhase::Denoise,
            BudgetDomain::DeviceVram,
            super::budget::gib_to_bytes_rounded(needed),
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            evidence_basis,
        ),
        (None, _) => PricingPlan::unpriced(
            stage_id,
            MemoryPhase::Denoise,
            BudgetDomain::DeviceVram,
            EvidenceBasis::Unpriced,
        ),
    };
    let mut candidates = Vec::with_capacity(2);
    candidates.push(CandidateFeature::equivalent(
        None,
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        make_plan("candle_base_resident", resident_needed_gb),
        strategy_rung_key(MemoryStrategy::Resident),
    ));
    if sequential_capable {
        candidates.push(CandidateFeature::equivalent(
            None,
            MemoryStrategy::StagedResidency,
            MemoryStrategyParameters::default(),
            make_plan("candle_base_sequential", sequential_needed_gb),
            strategy_rung_key(MemoryStrategy::StagedResidency),
        ));
    }
    let request = AdmissionRequest::new(
        route_id,
        "candle",
        tier,
        BudgetDomain::DeviceVram,
        candidates,
    )
    .with_profile(&profile);
    let budget = SnapshotBackendBudget::single("candle", probe, 0, MarginPolicy::ZERO);
    let decision = AdmissionPipeline::admit_plan(&request, &budget);
    if let AdmissionDecision::Admit(ref admitted) = decision {
        super::record_admitted_memory_context(admitted);
    }
    decision
}

/// Evaluate a Candle conditioning-overlay weights floor through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::CandleConditioningGate`).
pub fn admit_candle_conditioning_floor(
    route_id: &str,
    floor_gb: Option<f64>,
    free_vram_gb: Option<f64>,
) -> AdmissionDecision {
    let (needed_bytes, evidence_basis, probe) = match (floor_gb, free_vram_gb) {
        (Some(floor), Some(free)) => {
            let (need_b, avail_b) = super::gib_pair_to_exact_bytes(floor, free);
            (
                Some(need_b),
                EvidenceBasis::Floor,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(BudgetDomain::DeviceVram, avail_b, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
            )
        }
        (Some(floor), None) => (
            Some(super::budget::gib_to_bytes_rounded(floor)),
            EvidenceBasis::Floor,
            Err(BudgetUnavailable::new(
                BudgetDomain::DeviceVram,
                "vram_probe_unavailable",
                "CUDA VRAM budget unavailable for conditioning floor",
            )),
        ),
        (None, Some(free)) => (
            None,
            EvidenceBasis::Unpriced,
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(
                    BudgetDomain::DeviceVram,
                    super::budget::gib_to_bytes_rounded(free),
                    0,
                    0,
                    0,
                ),
                MemoryCacheState::Cold,
            )),
        ),
        (None, None) => (
            None,
            EvidenceBasis::Unpriced,
            Err(BudgetUnavailable::new(
                BudgetDomain::DeviceVram,
                "vram_probe_unavailable",
                "CUDA VRAM budget unavailable for conditioning floor",
            )),
        ),
    };
    let budget = SnapshotBackendBudget::single("candle", probe, 0, MarginPolicy::ZERO);
    super::admit_single_stage_bytes(
        sceneworks_core::admission::AdmissionRouteFamily::CandleConditioningGate,
        AdmissionPhase::Plan,
        route_id,
        "candle",
        "overlay_floor",
        "conditioning_weights_floor",
        BudgetDomain::DeviceVram,
        needed_bytes,
        evidence_basis,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Evaluate Candle Krea pose-ControlNet admission (`AdmissionRouteFamily::CandleKreaControl`),
/// explicitly asserting `EvaluationOrder::FloorFirst` (`ADM-7`) so the conditioning weights floor
/// always runs before the `krea_control_fit` ladder and `note_loaded_peak`.
pub fn admit_candle_krea_control_floor_first(
    route_id: &str,
    floor_gb: Option<f64>,
    ladder_peak_gb: Option<f64>,
    free_vram_gb: Option<f64>,
) -> AdmissionDecision {
    let profile = sceneworks_core::admission::route_admission_profile(
        sceneworks_core::admission::AdmissionRouteFamily::CandleKreaControl,
    );
    debug_assert_eq!(
        profile.evaluation_order,
        sceneworks_core::admission::EvaluationOrder::FloorFirst,
        "CandleKreaControl MUST preserve FloorFirst evaluation order per ADM-7"
    );
    // Step 1 (FloorFirst): check the conditioning weights floor before any ladder evaluation.
    let floor_decision = admit_candle_conditioning_floor(route_id, floor_gb, free_vram_gb);
    if floor_decision.refusal().is_some() {
        return floor_decision;
    }
    // Step 2: evaluate the measured/estimated Krea control ladder peak through AdmissionPipeline.
    let (needed_bytes, evidence_basis, probe) = match (ladder_peak_gb, free_vram_gb) {
        (Some(peak), Some(free)) => {
            let (need_b, avail_b) = super::gib_pair_to_exact_bytes(peak, free);
            (
                Some(need_b),
                EvidenceBasis::Measured,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(BudgetDomain::DeviceVram, avail_b, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
            )
        }
        (Some(peak), None) => (
            Some(super::budget::gib_to_bytes_rounded(peak)),
            EvidenceBasis::Measured,
            Err(BudgetUnavailable::new(
                BudgetDomain::DeviceVram,
                "vram_probe_unavailable",
                "CUDA VRAM budget unavailable for Krea control ladder",
            )),
        ),
        (None, Some(free)) => (
            None,
            EvidenceBasis::Unpriced,
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(
                    BudgetDomain::DeviceVram,
                    super::budget::gib_to_bytes_rounded(free),
                    0,
                    0,
                    0,
                ),
                MemoryCacheState::Cold,
            )),
        ),
        (None, None) => (
            None,
            EvidenceBasis::Unpriced,
            Err(BudgetUnavailable::new(
                BudgetDomain::DeviceVram,
                "vram_probe_unavailable",
                "CUDA VRAM budget unavailable for Krea control ladder",
            )),
        ),
    };
    let budget = SnapshotBackendBudget::single("candle", probe, 0, MarginPolicy::ZERO);
    super::admit_single_stage_bytes(
        sceneworks_core::admission::AdmissionRouteFamily::CandleKreaControl,
        AdmissionPhase::Plan,
        route_id,
        "candle",
        "krea_control",
        "krea_control_ladder",
        BudgetDomain::DeviceVram,
        needed_bytes,
        evidence_basis,
        MemoryStrategy::BoundedAttention,
        &budget,
    )
}

/// Admit imported/multiphase Candle warm workspace bytes against free VRAM through
/// [`AdmissionPipeline`] (`AdmissionRouteFamily::ImportedCheckpointWarmWorkspace`).
pub fn admit_imported_warm_workspace(
    route_id: &str,
    needed_bytes: u64,
    free_vram_gb: Option<f64>,
) -> AdmissionDecision {
    let needed_gib = needed_bytes as f64 / crate::fit_gate::BYTES_PER_GIB;
    let (need_b, probe) = match free_vram_gb {
        Some(free) => {
            let (need_b, avail_b) = super::gib_pair_to_exact_bytes(needed_gib, free);
            (
                need_b,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(BudgetDomain::DeviceVram, avail_b, 0, 0, 0),
                    MemoryCacheState::Warm,
                )),
            )
        }
        None => (
            needed_bytes,
            Err(BudgetUnavailable::new(
                BudgetDomain::DeviceVram,
                "vram_probe_unavailable",
                "CUDA VRAM budget unavailable for imported warm workspace",
            )),
        ),
    };
    let budget = SnapshotBackendBudget::single("candle", probe, 0, MarginPolicy::ZERO);
    super::admit_single_stage_bytes(
        sceneworks_core::admission::AdmissionRouteFamily::ImportedCheckpointWarmWorkspace,
        AdmissionPhase::Run,
        route_id,
        "candle",
        "warm",
        "imported_warm_workspace",
        BudgetDomain::DeviceVram,
        Some(need_b),
        EvidenceBasis::Floor,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Admit imported/multiphase Candle phase host RAM bytes through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::ImportedCheckpointWarmWorkspace`, `BudgetDomain::HostRam`).
pub fn admit_imported_phase_host_ram(
    route_id: &str,
    needed_bytes: u64,
    available_bytes: Option<u64>,
) -> AdmissionDecision {
    let probe = match available_bytes {
        Some(avail) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::HostRam, avail, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        None => Err(BudgetUnavailable::new(
            BudgetDomain::HostRam,
            "host_ram_probe_unavailable",
            "host RAM probe unavailable for multi-phase adapters",
        )),
    };
    let budget = SnapshotBackendBudget::single("candle", probe, 0, MarginPolicy::ZERO);
    super::admit_single_stage_bytes(
        sceneworks_core::admission::AdmissionRouteFamily::ImportedCheckpointWarmWorkspace,
        AdmissionPhase::Plan,
        route_id,
        "candle",
        "host",
        "imported_phase_host_ram",
        BudgetDomain::HostRam,
        Some(needed_bytes),
        EvidenceBasis::Floor,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Admit a MOSS-Image request (with exact cache-entry ownership credit) through
/// [`AdmissionPipeline`] (`AdmissionRouteFamily::MossImage`).
pub fn admit_moss_image(
    backend: &'static str,
    peak_bytes: u64,
    owned_bytes: u64,
    budget: gen_core::MemoryBudget,
) -> AdmissionDecision {
    let domain = if backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let resident = owned_bytes.min(budget.committed_bytes);
    let incremental = peak_bytes.saturating_sub(resident);
    let available = budget.effective_bytes();
    let snapshot = MemoryBudgetSnapshot::single_domain(
        DomainBudget::new(domain, available, 0, 0, 0),
        if resident > 0 {
            MemoryCacheState::Warm
        } else {
            MemoryCacheState::Cold
        },
    );
    let probe = SnapshotBackendBudget::single(backend, Ok(snapshot), resident, MarginPolicy::ZERO);
    let decision = super::admit_single_stage_bytes(
        sceneworks_core::admission::AdmissionRouteFamily::MossImage,
        AdmissionPhase::Run,
        "moss_image",
        backend,
        "moss",
        "moss_image_generation",
        domain,
        Some(incremental),
        EvidenceBasis::Floor,
        MemoryStrategy::Resident,
        &probe,
    );
    super::with_refusal_message(decision, |_| {
        format!(
            "MOSS-Image selected precision/context/batch needs {incremental} additional bytes; \
             {available} available after device headroom. Estimated total: {peak_bytes} bytes; \
             {resident} bytes of this cached model already credited. Reduce dimensions, image \
             count or context, select the smaller precision, or free device memory."
        )
    })
}

/// Choose the largest fitting MOSS-Image batch chunk (`1..=remaining`) using
/// [`admit_moss_image`] (`AdmissionPipeline`), returning the largest admitted count or the typed
/// single-image [`AdmissionRefusal`] if even 1 image does not fit.
pub fn select_moss_fitting_batch(
    backend: &'static str,
    peaks: &[u64],
    remaining: usize,
    owned_bytes: u64,
    budget: gen_core::MemoryBudget,
) -> Result<usize, Box<AdmissionRefusal>> {
    let limit = remaining.min(peaks.len());
    for images in (1..=limit).rev() {
        let decision = admit_moss_image(backend, peaks[images - 1], owned_bytes, budget);
        if decision.admitted().is_some() {
            return Ok(images);
        }
    }
    let single_peak = peaks.first().copied().unwrap_or(0);
    match admit_moss_image(backend, single_peak, owned_bytes, budget) {
        AdmissionDecision::Refuse(refusal) => Err(Box::new(refusal)),
        AdmissionDecision::Admit(_) | AdmissionDecision::NotRouted { .. } => {
            Err(Box::new(AdmissionRefusal::invalid_plan(
                "moss_image",
                AdmissionPhase::Run,
                if backend == "mlx" {
                    BudgetDomain::UnifiedMemory
                } else {
                    BudgetDomain::DeviceVram
                },
                "MOSS-Image batch admission received an empty peak schedule",
            )))
        }
    }
}

/// Admit InstantID (`AdmissionRouteFamily::InstantId`, MLX & Candle) through
/// [`AdmissionPipeline`].
///
/// Preserves `AdmitOnProbeUnavailable` when device memory cannot be read, while refusing
/// over-budget loads and missing calibration contracts.
pub fn admit_instantid(
    backend: &'static str,
    tier: &str,
    has_calibration: bool,
    predicted_peak_bytes: u64,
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
            "instantid_budget_unavailable",
            format!("InstantID {backend} memory budget is unavailable"),
        )),
    };
    let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
    let decision = super::admit_single_stage_bytes(
        sceneworks_core::admission::AdmissionRouteFamily::InstantId,
        AdmissionPhase::Plan,
        "instantid_realvisxl",
        backend,
        tier,
        "instantid_load",
        domain,
        has_calibration.then_some(predicted_peak_bytes),
        if has_calibration {
            EvidenceBasis::Floor
        } else {
            EvidenceBasis::Unpriced
        },
        MemoryStrategy::Resident,
        &budget,
    );
    if !has_calibration {
        super::with_refusal_message(decision, |_| {
            "InstantID memory contract declares no calibration identity".to_owned()
        })
    } else {
        decision
    }
}

/// Produce a typed [`AdmissionDecision::Refuse`] for Candle bespoke shared-ladder routes
/// (`AdmissionRouteFamily::CandleBespokeSharedLadder`, e.g. SDXL bespoke edit / IP-Adapter /
/// ControlNet / detail refine) when the shared ladder yields no fitting or exact strategy.
pub fn admit_candle_bespoke_shared_ladder(
    route_id: &str,
    tier: &str,
    needed_bytes: Option<u64>,
    available_bytes: Option<u64>,
    evidence_basis: EvidenceBasis,
) -> AdmissionDecision {
    let probe = match available_bytes {
        Some(avail) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, avail, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        None => Err(BudgetUnavailable::new(
            BudgetDomain::DeviceVram,
            "vram_probe_unavailable",
            format!("{route_id} CUDA VRAM budget is unavailable"),
        )),
    };
    let budget = SnapshotBackendBudget::single("candle", probe, 0, MarginPolicy::ZERO);
    super::admit_single_stage_bytes(
        sceneworks_core::admission::AdmissionRouteFamily::CandleBespokeSharedLadder,
        AdmissionPhase::Plan,
        route_id,
        "candle",
        tier,
        "candle_bespoke_shared_ladder",
        BudgetDomain::DeviceVram,
        needed_bytes,
        evidence_basis,
        MemoryStrategy::Resident,
        &budget,
    )
}

/// Produce a typed [`AdmissionDecision`] for MLX bespoke request/load routes
/// (`AdmissionRouteFamily::MlxBespokeEditAndControl`) via [`AdmissionPipeline`].
pub fn admit_mlx_bespoke_request(
    route_id: &str,
    tier: &str,
    needed_bytes: Option<u64>,
    available_bytes: Option<u64>,
    evidence_basis: EvidenceBasis,
) -> AdmissionDecision {
    let probe = match available_bytes {
        Some(avail) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, avail, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        None => Err(BudgetUnavailable::new(
            BudgetDomain::UnifiedMemory,
            "mlx_budget_unavailable",
            format!("{route_id} MLX unified memory budget is unavailable"),
        )),
    };
    let budget = SnapshotBackendBudget::single("mlx", probe, 0, MarginPolicy::ZERO);
    super::admit_single_stage_bytes(
        sceneworks_core::admission::AdmissionRouteFamily::MlxBespokeEditAndControl,
        AdmissionPhase::Run,
        route_id,
        "mlx",
        tier,
        "mlx_bespoke_request",
        BudgetDomain::UnifiedMemory,
        needed_bytes,
        evidence_basis,
        MemoryStrategy::Resident,
        &budget,
    )
}

// ---------------------------------------------------------------------------------------------
// SW-7419 (MMA-3): Minimum-aware wrappers for all remaining image route families
// ---------------------------------------------------------------------------------------------

/// Minimum-aware MLX load-time residency policy (`MlxImageResidencyPolicy`, `D4`, `D8`, `E5`, `E6`).
///
/// When `live_budget_bytes >= minimum.minimum_bytes` (`D4`), refuses are never issued even when
/// the legacy peak or weights floor refuses: the optimized residency composition (`Sequential`
/// when sequential-capable or optimized strategy stages, else `Resident`) is admitted with no
/// warning. Below the minimum (`D8`), refuses only when the legacy rule refuses and warns
/// otherwise.
#[allow(clippy::too_many_arguments)]
pub fn admit_mlx_residency_policy_with_minimum(
    route_id: &str,
    resident_needed_gb: Option<f64>,
    sequential_needed_gb: Option<f64>,
    sequential_capable: bool,
    available_total_gb: Option<f64>,
    live_budget_bytes: Option<u64>,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> MinimumAwareAdmission {
    let legacy = admit_mlx_residency_policy(
        route_id,
        resident_needed_gb,
        sequential_needed_gb,
        sequential_capable,
        available_total_gb,
    );
    let effective_live_bytes = live_budget_bytes.or_else(|| {
        available_total_gb.map(|total_gb| {
            let total = super::budget::gib_to_bytes_rounded(total_gb);
            let default_reserve = super::budget::mlx_unified_reserve_bytes(total_gb);
            let reserve = minimum.map_or(default_reserve, |m| {
                m.reserve_rule.resolve_reserve_bytes(default_reserve)
            });
            total.saturating_sub(reserve)
        })
    });
    let optimized_override = minimum.map(|m| {
        if sequential_capable && !m.optimized_strategy.is_optimized() {
            (
                MemoryStrategy::StagedResidency,
                MemoryStrategyParameters {
                    stage_residency: Some(true),
                    ..Default::default()
                },
            )
        } else {
            (m.optimized_strategy, m.optimized_parameters)
        }
    });
    apply_image_minimum_policy(
        legacy,
        route_id,
        "mlx",
        minimum.map_or("load_residency", |m| m.tier.as_str()),
        BudgetDomain::UnifiedMemory,
        AdmissionPhase::Plan,
        MemoryWarningPhase::Claim,
        MemoryCacheState::Cold,
        minimum,
        effective_live_bytes,
        exact_replay,
        optimized_override,
        true,
        None,
    )
}

/// Minimum-aware Candle bespoke base/catalog or uncataloged floor admission
/// (`CandleBespokeBaseFloor`, `D4`, `D8`, `E5`, `E6`).
#[allow(clippy::too_many_arguments)]
pub fn admit_candle_base_load_with_minimum(
    route_id: &str,
    tier: &str,
    resident_needed_gb: Option<f64>,
    sequential_needed_gb: Option<f64>,
    sequential_capable: bool,
    free_vram_gb: Option<f64>,
    live_budget_bytes: Option<u64>,
    evidence_basis: EvidenceBasis,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> MinimumAwareAdmission {
    let legacy = admit_candle_base_load(
        route_id,
        tier,
        resident_needed_gb,
        sequential_needed_gb,
        sequential_capable,
        free_vram_gb,
        evidence_basis,
    );
    let effective_live_bytes =
        live_budget_bytes.or_else(|| free_vram_gb.map(super::budget::gib_to_bytes_rounded));
    let optimized_override = minimum.map(|m| {
        if !sequential_capable && m.optimized_strategy == MemoryStrategy::StagedResidency {
            (
                MemoryStrategy::Resident,
                MemoryStrategyParameters::default(),
            )
        } else {
            (m.optimized_strategy, m.optimized_parameters)
        }
    });
    apply_image_minimum_policy(
        legacy,
        route_id,
        "candle",
        tier,
        BudgetDomain::DeviceVram,
        AdmissionPhase::Plan,
        MemoryWarningPhase::Claim,
        MemoryCacheState::Cold,
        minimum,
        effective_live_bytes,
        exact_replay,
        optimized_override,
        true,
        None,
    )
}

/// Minimum-aware Candle conditioning-overlay weights floor admission (`CandleConditioningGate`,
/// `D4`, `D8`, `E5`, `E6`).
pub fn admit_candle_conditioning_floor_with_minimum(
    route_id: &str,
    floor_gb: Option<f64>,
    free_vram_gb: Option<f64>,
    live_budget_bytes: Option<u64>,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> MinimumAwareAdmission {
    let legacy = admit_candle_conditioning_floor(route_id, floor_gb, free_vram_gb);
    let effective_live_bytes =
        live_budget_bytes.or_else(|| free_vram_gb.map(super::budget::gib_to_bytes_rounded));
    apply_image_minimum_policy(
        legacy,
        route_id,
        "candle",
        minimum.map_or("overlay_floor", |m| m.tier.as_str()),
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

/// Minimum-aware Candle Krea pose-ControlNet admission (`CandleKreaControl`, preserving
/// `EvaluationOrder::FloorFirst` per `ADM-7`, `D4`, `D8`, `E5`, `E6`).
#[allow(clippy::too_many_arguments)]
pub fn admit_candle_krea_control_floor_first_with_minimum(
    route_id: &str,
    floor_gb: Option<f64>,
    ladder_peak_gb: Option<f64>,
    free_vram_gb: Option<f64>,
    live_budget_bytes: Option<u64>,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> MinimumAwareAdmission {
    let legacy =
        admit_candle_krea_control_floor_first(route_id, floor_gb, ladder_peak_gb, free_vram_gb);
    let effective_live_bytes =
        live_budget_bytes.or_else(|| free_vram_gb.map(super::budget::gib_to_bytes_rounded));
    let optimized_override = Some((
        MemoryStrategy::BoundedAttention,
        MemoryStrategyParameters {
            stage_residency: Some(true),
            ..Default::default()
        },
    ));
    apply_image_minimum_policy(
        legacy,
        route_id,
        "candle",
        minimum.map_or("krea_control", |m| m.tier.as_str()),
        BudgetDomain::DeviceVram,
        AdmissionPhase::Plan,
        MemoryWarningPhase::Claim,
        MemoryCacheState::Cold,
        minimum,
        effective_live_bytes,
        exact_replay,
        optimized_override,
        true,
        None,
    )
}

/// Minimum-aware imported/multiphase Candle warm workspace admission
/// (`ImportedCheckpointWarmWorkspace`, `D4`, `D8`, `E5`, `E6`).
pub fn admit_imported_warm_workspace_with_minimum(
    route_id: &str,
    needed_bytes: u64,
    free_vram_gb: Option<f64>,
    live_budget_bytes: Option<u64>,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> MinimumAwareAdmission {
    let legacy = admit_imported_warm_workspace(route_id, needed_bytes, free_vram_gb);
    let effective_live_bytes =
        live_budget_bytes.or_else(|| free_vram_gb.map(super::budget::gib_to_bytes_rounded));
    apply_image_minimum_policy(
        legacy,
        route_id,
        "candle",
        minimum.map_or("warm", |m| m.tier.as_str()),
        BudgetDomain::DeviceVram,
        AdmissionPhase::Run,
        MemoryWarningPhase::Run,
        MemoryCacheState::Warm,
        minimum,
        effective_live_bytes,
        exact_replay,
        None,
        true,
        None,
    )
}

/// Minimum-aware imported/multiphase Candle host-RAM admission (`ImportedCheckpointWarmWorkspace`,
/// `BudgetDomain::HostRam`). Never merges device-VRAM minimums into the discrete host-RAM domain.
pub fn admit_imported_phase_host_ram_with_minimum(
    route_id: &str,
    needed_bytes: u64,
    available_bytes: Option<u64>,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> MinimumAwareAdmission {
    let legacy = admit_imported_phase_host_ram(route_id, needed_bytes, available_bytes);
    apply_image_minimum_policy(
        legacy,
        route_id,
        "candle",
        minimum.map_or("host", |m| m.tier.as_str()),
        BudgetDomain::HostRam,
        AdmissionPhase::Plan,
        MemoryWarningPhase::Claim,
        MemoryCacheState::Cold,
        minimum,
        available_bytes,
        exact_replay,
        None,
        false,
        None,
    )
}

/// Minimum-aware MOSS-Image admission (`MossImage`, `D4`, `D8`, `E5`, `E6`).
pub fn admit_moss_image_with_minimum(
    backend: &'static str,
    peak_bytes: u64,
    owned_bytes: u64,
    budget: gen_core::MemoryBudget,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> MinimumAwareAdmission {
    let domain = if backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let resident = owned_bytes.min(budget.committed_bytes);
    let live_budget_bytes = budget.effective_bytes().saturating_add(resident);
    let legacy = admit_moss_image(backend, peak_bytes, owned_bytes, budget);
    apply_image_minimum_policy(
        legacy,
        "moss_image",
        backend,
        minimum.map_or("moss", |m| m.tier.as_str()),
        domain,
        AdmissionPhase::Run,
        MemoryWarningPhase::Run,
        if resident > 0 {
            MemoryCacheState::Warm
        } else {
            MemoryCacheState::Cold
        },
        minimum,
        Some(live_budget_bytes),
        exact_replay,
        None,
        true,
        None,
    )
}

/// Minimum-aware MOSS-Image batch chooser (`MossImage`, `D4`, `D8`, `E5`, `E6`).
pub fn select_moss_fitting_batch_with_minimum(
    backend: &'static str,
    peaks: &[u64],
    remaining: usize,
    owned_bytes: u64,
    budget: gen_core::MemoryBudget,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> Result<(usize, Option<MemoryWarning>), Box<AdmissionRefusal>> {
    let limit = remaining.min(peaks.len());
    for images in (1..=limit).rev() {
        let legacy = admit_moss_image(backend, peaks[images - 1], owned_bytes, budget);
        if legacy.admitted().is_some() {
            let resolved = admit_moss_image_with_minimum(
                backend,
                peaks[images - 1],
                owned_bytes,
                budget,
                minimum,
                exact_replay,
            );
            return Ok((images, resolved.warning));
        }
    }
    let single_peak = peaks.first().copied().unwrap_or(0);
    let resolved = admit_moss_image_with_minimum(
        backend,
        single_peak,
        owned_bytes,
        budget,
        minimum,
        exact_replay,
    );
    match resolved.decision {
        AdmissionDecision::Admit(_) => Ok((1, resolved.warning)),
        AdmissionDecision::Refuse(refusal) => Err(Box::new(refusal)),
        AdmissionDecision::NotRouted { .. } => Err(Box::new(AdmissionRefusal::invalid_plan(
            "moss_image",
            AdmissionPhase::Run,
            if backend == "mlx" {
                BudgetDomain::UnifiedMemory
            } else {
                BudgetDomain::DeviceVram
            },
            "MOSS-Image batch admission received an empty peak schedule",
        ))),
    }
}

/// Minimum-aware InstantID admission (`InstantId`, MLX & Candle, `D4`, `D8`, `E5`, `E6`).
///
/// Missing calibration (`has_calibration == false`) is a structural contract error and is never
/// overridden by `minimum`.
#[allow(clippy::too_many_arguments)]
pub fn admit_instantid_with_minimum(
    backend: &'static str,
    tier: &str,
    has_calibration: bool,
    predicted_peak_bytes: u64,
    available_bytes: Option<u64>,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> MinimumAwareAdmission {
    let domain = if backend == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let legacy = admit_instantid(
        backend,
        tier,
        has_calibration,
        predicted_peak_bytes,
        available_bytes,
    );
    apply_image_minimum_policy(
        legacy,
        "instantid_realvisxl",
        backend,
        tier,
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

/// Minimum-aware Candle bespoke shared-ladder admission (`CandleBespokeSharedLadder`, `D4`, `D8`,
/// `E5`, `E6`).
#[allow(clippy::too_many_arguments)]
pub fn admit_candle_bespoke_shared_ladder_with_minimum(
    route_id: &str,
    tier: &str,
    needed_bytes: Option<u64>,
    available_bytes: Option<u64>,
    evidence_basis: EvidenceBasis,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> MinimumAwareAdmission {
    let legacy = admit_candle_bespoke_shared_ladder(
        route_id,
        tier,
        needed_bytes,
        available_bytes,
        evidence_basis,
    );
    apply_image_minimum_policy(
        legacy,
        route_id,
        "candle",
        tier,
        BudgetDomain::DeviceVram,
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

/// Minimum-aware MLX bespoke request/load admission (`MlxBespokeEditAndControl`, `D4`, `D8`, `E5`,
/// `E6`).
#[allow(clippy::too_many_arguments)]
pub fn admit_mlx_bespoke_request_with_minimum(
    route_id: &str,
    tier: &str,
    needed_bytes: Option<u64>,
    available_bytes: Option<u64>,
    evidence_basis: EvidenceBasis,
    minimum: Option<&ComputedMinimum>,
    exact_replay: Option<&ExactReplayPin>,
) -> MinimumAwareAdmission {
    let legacy = admit_mlx_bespoke_request(
        route_id,
        tier,
        needed_bytes,
        available_bytes,
        evidence_basis,
    );
    apply_image_minimum_policy(
        legacy,
        route_id,
        "mlx",
        tier,
        BudgetDomain::UnifiedMemory,
        AdmissionPhase::Run,
        MemoryWarningPhase::Run,
        MemoryCacheState::Cold,
        minimum,
        available_bytes,
        exact_replay,
        None,
        true,
        None,
    )
}
