//! Real image-job Plan and Run admission bridge (`SW-7052` / `APP-4`).
//!
//! The core types and `admit_image_plan` / `admit_image_run` functions are completely cfg-free so
//! every platform and CI lane compiles and exercises them. Thin lane-specific adapters bridge the
//! MLX (`mlx_fit_gate`) and Candle (`vram_gate` / `candle_memory_strategy`) image streams into the
//! exact same [`AdmissionPipeline`] without adding unapproved refusals (`ADM-7`).

use gen_core::{
    GenerationMemory, MemoryCacheState, MemoryOptimizationAuthority, MemoryPhase, MemoryRunContext,
    MemoryStrategy, MemoryStrategyParameters,
};
use sceneworks_core::admission::{
    strategy_rung_key, AdmissionDecision, AdmissionPhase, AdmissionPipeline, AdmissionRefusal,
    AdmissionRequest, AdmittedPlan, BackendBudget, BudgetDomain, BudgetUnavailable,
    CandidateFeature, DomainBudget, EvidenceBasis, EvidenceCoverage, ExactReplayPin, MarginPolicy,
    MemoryBudgetSnapshot, PricingPlan, RouteFailurePolicy,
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

fn generation_memory_for_strategy(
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

/// Execution payload returned by the MLX Run-phase admission bridge so generation consumes
/// precisely the admitted plan.
#[derive(Debug)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) struct AdmittedMlxImageRun {
    pub(crate) evaluation: crate::mlx_fit_gate::MlxRequestEvaluation,
    pub(crate) admitted_plan: AdmittedPlan,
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
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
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

/// Route MLX image in-cache (`Run`) admission through [`AdmissionPipeline::admit_run`], returning
/// precisely the admitted execution controls and plan.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn admit_mlx_image_run(
    plan_admitted: &AdmittedPlan,
    engine_id: &str,
    tier: &str,
    mut evaluation: crate::mlx_fit_gate::MlxRequestEvaluation,
    cache_state: MemoryCacheState,
    exact_replay: Option<&ExactReplayPin>,
) -> WorkerResult<AdmittedMlxImageRun> {
    let (input, budget) =
        mlx_admission_input_and_budget(engine_id, tier, &evaluation, cache_state, exact_replay);
    let admitted_plan = admit_image_run(plan_admitted, &input, &budget)?;
    sync_mlx_evaluation_from_admitted_plan(&mut evaluation, &admitted_plan, cache_state);
    Ok(AdmittedMlxImageRun {
        evaluation,
        admitted_plan,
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
        }
    }
}

/// Route Candle image pre-load (`Plan`) admission through [`AdmissionPipeline::admit_plan`],
/// returning synchronized execution controls for the Plan-admitted rung.
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn admit_candle_image_plan(
    params: &CandleImageAdmissionParams<'_>,
) -> WorkerResult<AdmittedCandleImageExecution> {
    let (input, budget) = candle_admission_input_and_budget(params);
    let admitted_plan = admit_image_plan(&input, &budget)?;
    Ok(sync_candle_execution_from_admitted_plan(
        params,
        admitted_plan,
    ))
}

/// Route Candle image in-cache (`Run`) admission through [`AdmissionPipeline::admit_run`],
/// returning precisely the admitted execution controls and plan.
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn admit_candle_image_run(
    plan_admitted: &AdmittedPlan,
    params: &CandleImageAdmissionParams<'_>,
) -> WorkerResult<AdmittedCandleImageExecution> {
    let (input, budget) = candle_admission_input_and_budget(params);
    let admitted_plan = admit_image_run(plan_admitted, &input, &budget)?;
    Ok(sync_candle_execution_from_admitted_plan(
        params,
        admitted_plan,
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
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn admit_candle_image_plan_passes(
    refinement_params: &CandleImageAdmissionParams<'_>,
    first_pass_params: Option<&CandleImageAdmissionParams<'_>>,
) -> WorkerResult<AdmittedCandleImagePasses> {
    let refinement = admit_candle_image_plan(refinement_params)?;
    let first_pass = match first_pass_params {
        Some(params) => Some(admit_candle_image_plan(params)?),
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
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn admit_candle_image_run_passes(
    refinement_plan: &AdmittedPlan,
    refinement_params: &CandleImageAdmissionParams<'_>,
    first_pass: Option<(&AdmittedPlan, &CandleImageAdmissionParams<'_>)>,
) -> WorkerResult<AdmittedCandleImagePasses> {
    let refinement = admit_candle_image_run(refinement_plan, refinement_params)?;
    let first_pass = match first_pass {
        Some((plan, params)) => Some(admit_candle_image_run(plan, params)?),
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
