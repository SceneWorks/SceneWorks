//! Real image-job Plan and Run admission bridge (`SW-7052` / `APP-4`).
//!
//! The core types and `admit_image_plan` / `admit_image_run` functions are completely cfg-free so
//! every platform and CI lane compiles and exercises them. Thin lane-specific adapters bridge the
//! MLX (`mlx_fit_gate`) and Candle (`vram_gate` / `candle_memory_strategy`) image streams into the
//! exact same [`AdmissionPipeline`] without adding unapproved refusals (`ADM-7`).

#[cfg(native_lane)]
use gen_core::MemoryCacheState;
use gen_core::{
    MemoryOptimizationAuthority, MemoryPhase, MemoryStrategy, MemoryStrategyParameters,
};
#[cfg(native_lane)]
use sceneworks_core::admission::DomainBudget;
use sceneworks_core::admission::{
    parse_strategy_rung_key, strategy_rung_key, AdmissionDecision, AdmissionPhase,
    AdmissionPipeline, AdmissionRequest, AdmittedPlan, BackendBudget, BudgetDomain,
    BudgetUnavailable, CandidateFeature, EvidenceBasis, EvidenceCoverage, ExactReplayPin,
    MarginPolicy, MemoryBudgetSnapshot, PricingPlan, RouteFailurePolicy,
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

/// Extract an `OPT-6` exact-replay rung lock from `advanced.memoryStrategy.rung` when the caller
/// pinned a canonical memory strategy rung.
pub fn exact_replay_pin_from_advanced(advanced: &JsonObject) -> Option<ExactReplayPin> {
    let rung = advanced
        .get(sceneworks_core::admission::MEMORY_STRATEGY_KEY)
        .and_then(|v| v.get("rung"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    let strategy = parse_strategy_rung_key(rung)?;
    Some(ExactReplayPin::for_strategy(strategy))
}

/// Run `Plan`-phase admission before loading weights.
pub fn admit_image_plan(
    input: &ImagePlanAdmissionInput,
    budget: &dyn BackendBudget,
) -> WorkerResult<AdmittedPlan> {
    let request = input.into_admission_request();
    match AdmissionPipeline::admit_plan(&request, budget) {
        AdmissionDecision::Admit(admitted) => {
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
        AdmissionDecision::Refuse(refusal) => Err(WorkerError::InvalidPayload(refusal.message)),
        AdmissionDecision::NotRouted { reason, .. } => Err(WorkerError::InvalidPayload(reason)),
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
        AdmissionDecision::Refuse(refusal) => Err(WorkerError::InvalidPayload(refusal.message)),
        AdmissionDecision::NotRouted { reason, .. } => Err(WorkerError::InvalidPayload(reason)),
    }
}

/// Execution payload returned by the MLX Run-phase admission bridge so generation consumes
/// precisely the admitted plan.
#[cfg(target_os = "macos")]
pub(crate) struct AdmittedMlxImageRun {
    pub(crate) evaluation: crate::mlx_fit_gate::MlxRequestEvaluation,
    pub(crate) admitted_plan: AdmittedPlan,
}

/// Build the MLX [`ImagePlanAdmissionInput`] and [`SnapshotBackendBudget`] from an
/// [`MlxRequestEvaluation`].
///
/// `mlx_fit_gate` has already applied `ladder_margin_policy` and resolved foreign reserve into
/// `evaluation.context.budget`, so `MarginPolicy::ZERO` is used here to avoid double-charging the
/// estimate margin or reserve (`ADM-7`).
#[cfg(target_os = "macos")]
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
    let input = ImagePlanAdmissionInput {
        route_id: engine_id.to_owned(),
        backend: "mlx".to_owned(),
        tier: tier.to_owned(),
        domain: BudgetDomain::UnifiedMemory,
        strategy: ctx.selection.strategy,
        parameters: ctx.selection.parameters,
        predicted_peak_bytes: Some(ctx.predicted_peak_bytes),
        evidence_basis: evidence_basis_from_authority(ctx.optimization_authority),
        evidence_coverage: EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
        is_new_recipe: false,
        recipe_id: None,
        exact_replay: exact_replay.cloned(),
        failure_policy: RouteFailurePolicy::legacy_ordinary(),
        tried_tiers: vec![tier.to_owned()],
        suggestions: Vec::new(),
        fallback_candidates: Vec::new(),
    };
    (input, budget)
}

/// Route MLX image pre-load (`Plan`) admission through [`AdmissionPipeline::admit_plan`].
#[cfg(target_os = "macos")]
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
#[cfg(target_os = "macos")]
pub(crate) fn admit_mlx_image_run(
    plan_admitted: &AdmittedPlan,
    engine_id: &str,
    tier: &str,
    evaluation: crate::mlx_fit_gate::MlxRequestEvaluation,
    cache_state: MemoryCacheState,
    exact_replay: Option<&ExactReplayPin>,
) -> WorkerResult<AdmittedMlxImageRun> {
    let (input, budget) =
        mlx_admission_input_and_budget(engine_id, tier, &evaluation, cache_state, exact_replay);
    let admitted_plan = admit_image_run(plan_admitted, &input, &budget)?;
    Ok(AdmittedMlxImageRun {
        evaluation,
        admitted_plan,
    })
}

/// Inputs describing a Candle image job's resolved plan and live VRAM budget state.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) struct CandleImageAdmissionParams<'a> {
    pub(crate) engine_id: &'a str,
    pub(crate) tier: &'a str,
    pub(crate) use_sequential: bool,
    pub(crate) generation_memory: Option<gen_core::GenerationMemory>,
    pub(crate) context: Option<&'a gen_core::MemoryRunContext>,
    /// Priced peak GiB (either from `adapted_peak_gb` or legacy `needed`/`incurred_peak`).
    pub(crate) predicted_peak_gb: Option<f64>,
    /// True when `predicted_peak_gb` already includes the structural pad (`HEADROOM_GB`) and was
    /// graded against the unreserved pool (`ReserveCharge::ExceptPadCarrying`), so reserve must not
    /// be subtracted a second time (`ADM-7`).
    pub(crate) peak_includes_reserve: bool,
    pub(crate) raw_budget: Option<crate::vram_gate::VramBudget>,
    pub(crate) credited_budget: Option<crate::vram_gate::VramBudget>,
    pub(crate) reclaimable_gb: f64,
    pub(crate) reserve_gb: f64,
    pub(crate) cache_state: MemoryCacheState,
    pub(crate) exact_replay: Option<&'a ExactReplayPin>,
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn gb_to_bytes(gb: f64) -> u64 {
    if !gb.is_finite() || gb <= 0.0 {
        return 0;
    }
    (gb * crate::fit_gate::BYTES_PER_GIB)
        .round()
        .clamp(0.0, u64::MAX as f64) as u64
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn candle_admission_input_and_budget(
    params: &CandleImageAdmissionParams<'_>,
) -> (ImagePlanAdmissionInput, SnapshotBackendBudget) {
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

    let (predicted_peak_bytes, evidence_basis, evidence_coverage) =
        if let Some(ctx) = params.context {
            (
                Some(ctx.predicted_peak_bytes),
                evidence_basis_from_authority(ctx.optimization_authority),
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

    let reserve_bytes = if params.peak_includes_reserve {
        0
    } else {
        gb_to_bytes(params.reserve_gb)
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
        fallback_candidates: Vec::new(),
    };
    (input, budget)
}

/// Route Candle image pre-load (`Plan`) admission through [`AdmissionPipeline::admit_plan`].
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn admit_candle_image_plan(
    params: &CandleImageAdmissionParams<'_>,
) -> WorkerResult<AdmittedPlan> {
    let (input, budget) = candle_admission_input_and_budget(params);
    admit_image_plan(&input, &budget)
}

/// Route Candle image in-cache (`Run`) admission through [`AdmissionPipeline::admit_run`],
/// returning precisely the admitted execution controls and plan.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn admit_candle_image_run(
    plan_admitted: &AdmittedPlan,
    params: &CandleImageAdmissionParams<'_>,
) -> WorkerResult<AdmittedPlan> {
    let (input, budget) = candle_admission_input_and_budget(params);
    admit_image_run(plan_admitted, &input, &budget)
}
