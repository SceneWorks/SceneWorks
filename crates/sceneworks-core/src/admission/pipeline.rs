use std::cmp::Reverse;
use std::collections::BTreeMap;

use gen_core::{
    DiscoveredEquivalentMeasure, FeatureRegistry, FeatureRouteStructure, MemoryProviderContract,
    MemoryStrategy, MemoryStrategyParameters,
};

use crate::contracts::JsonObject;
use crate::execution_receipt::ReplayUnavailable;

use super::{
    discover_equivalent_candidates, AdmissionDecision, AdmissionPhase, AdmissionRefusal,
    AdmissionRequest, AdmittedPlan, BackendBudget, BudgetDomain, CandidateFeature, EvidenceBasis,
    FailurePosture, MarginPolicy, MemoryBudgetSnapshot, PricingError, PricingOutcome, PricingPlan,
};

/// Two-phase memory admission pipeline (`E1`, `ADM-1..8`, `MEM-3`, `MEM-4`, `DEC-8`, `OPT-6`).
pub struct AdmissionPipeline;

enum CandidateFit {
    Fits(AdmittedPlan),
    ExceedsBudget {
        binding_phase: String,
        domain: BudgetDomain,
        needed_bytes: u64,
        available_bytes: u64,
        reserve_bytes: u64,
    },
    UnpricedRecipeRefusal(AdmissionRefusal),
    InvalidPlanRefusal(AdmissionRefusal),
}

impl AdmissionPipeline {
    /// Request-geometry envelope admission (`sc-24112`, `ADM-1`, `ADM-4`).
    ///
    /// Evaluates the manifest's optional `admissionGeometry` envelope (side, area, reference count,
    /// batch, and composite joint-token bound) and produces a typed [`AdmissionDecision`]:
    /// - [`AdmissionDecision::NotRouted`] when the manifest declares no complete envelope;
    /// - [`AdmissionDecision::Admit`] when the request fits inside the declared envelope;
    /// - [`AdmissionDecision::Refuse`] with a typed `geometry_envelope_exceeded` refusal when any
    ///   axis or the composite joint-token bound is exceeded.
    pub fn admit_geometry_envelope(
        route_id: &str,
        manifest_entry: &JsonObject,
        width: u32,
        height: u32,
        reference_count: u32,
        batch: u32,
        domain: BudgetDomain,
    ) -> AdmissionDecision {
        if crate::admission_geometry::AdmissionGeometry::from_manifest(manifest_entry).is_none() {
            return AdmissionDecision::NotRouted {
                route_id: route_id.to_owned(),
                reason: "model declares no request geometry envelope".to_owned(),
            };
        }
        if let Some(message) = crate::admission_geometry::refuse_over_envelope(
            route_id,
            manifest_entry,
            width,
            height,
            reference_count,
            batch,
        ) {
            return AdmissionDecision::Refuse(AdmissionRefusal::geometry_envelope(
                AdmissionPhase::Plan,
                domain,
                message,
            ));
        }
        let domain_peaks = BTreeMap::new();
        let parameters = MemoryStrategyParameters::default();
        let plan_digest = AdmittedPlan::compute_plan_digest(
            route_id,
            "geometry",
            "envelope",
            MemoryStrategy::Resident,
            &parameters,
            None,
            EvidenceBasis::Measured,
            &domain_peaks,
            false,
        );
        AdmissionDecision::Admit(AdmittedPlan {
            route_id: route_id.to_owned(),
            backend: "geometry".to_owned(),
            phase: AdmissionPhase::Plan,
            tier: "envelope".to_owned(),
            strategy: MemoryStrategy::Resident,
            parameters,
            selected_feature_id: None,
            parameter_summary: format!("{width}x{height} refs={reference_count} batch={batch}"),
            evidence_basis: EvidenceBasis::Measured,
            binding_domain: domain,
            binding_stage_id: "geometry_envelope".to_owned(),
            priced_peak_bytes: 0,
            domain_peaks,
            budget_snapshot: None,
            unpriced_legacy_admitted: false,
            reselected_at_run: false,
            skipped_non_equivalent: Vec::new(),
            plan_digest,
            minimum_bytes: None,
            minimum_basis: None,
        })
    }

    /// Phase 1 (`Plan`): price and admit a request plan before loading model weights.
    pub fn admit_plan(
        request: &AdmissionRequest,
        budget_provider: &dyn BackendBudget,
    ) -> AdmissionDecision {
        if request.candidates.is_empty() {
            if request.allow_not_routed {
                return AdmissionDecision::NotRouted {
                    route_id: request.route_id.clone(),
                    reason: "route supplied no admission candidates".to_owned(),
                };
            }
            return AdmissionDecision::Refuse(AdmissionRefusal::invalid_plan(
                &request.route_id,
                AdmissionPhase::Plan,
                request.default_domain,
                "no admission candidates supplied",
            ));
        }

        let baseline_basis = request.baseline_evidence_basis();
        let snapshot = match budget_provider.probe(AdmissionPhase::Plan, &request.route_id) {
            Ok(snapshot) => snapshot,
            Err(unavailable) => {
                return Self::handle_probe_unavailable(
                    request,
                    AdmissionPhase::Plan,
                    baseline_basis,
                    unavailable,
                );
            }
        };

        Self::evaluate_candidates(
            request,
            AdmissionPhase::Plan,
            &snapshot,
            budget_provider,
            false,
        )
    }

    /// Generic `PAT-2` Plan admission backed by [`FeatureRegistry`] (`SW-7055`, `PAT-2`, `MEM-4`,
    /// `DEC-8`, `AP3`).
    ///
    /// Discovers all applicable `FeatureClass::Equivalent` shared-layer measures for `route` via
    /// [`discover_equivalent_candidates`] with ZERO hard-coded rung lists, excludes `Recipe` and
    /// `Diagnostic` specs unconditionally, keeps `baseline` inert when it already fits (`AP3`),
    /// and otherwise selects the minimal sufficient equivalent adjustment in least-cost rung order
    /// (`(strategy, Reverse(priced_peak_bytes), feature_id)`).
    #[allow(clippy::too_many_arguments)]
    pub fn admit_plan_with_registry<F>(
        base_request: &AdmissionRequest,
        registry: &FeatureRegistry,
        route: &FeatureRouteStructure,
        baseline: CandidateFeature,
        contract: Option<&MemoryProviderContract>,
        budget_provider: &dyn BackendBudget,
        build_measure_candidate: F,
    ) -> AdmissionDecision
    where
        F: FnMut(
            &DiscoveredEquivalentMeasure,
        ) -> Option<(PricingPlan, MemoryStrategyParameters, String)>,
    {
        let discovered = discover_equivalent_candidates(
            registry,
            route,
            baseline,
            contract,
            build_measure_candidate,
        );
        let mut request = base_request.clone();
        request.candidates = discovered.candidates;
        request.skipped_non_equivalent = Self::merge_skipped(
            &base_request.skipped_non_equivalent,
            &discovered.skipped_non_equivalent,
        );
        Self::admit_plan_ranked(&request, budget_provider)
    }

    fn admit_plan_ranked(
        request: &AdmissionRequest,
        budget_provider: &dyn BackendBudget,
    ) -> AdmissionDecision {
        // Exact replay pins one explicit rung/feature and uses standard exact-replay evaluation.
        if request.exact_replay.is_some() || request.candidates.len() <= 1 {
            return Self::admit_plan(request, budget_provider);
        }

        let baseline_basis = request.baseline_evidence_basis();
        let snapshot = match budget_provider.probe(AdmissionPhase::Plan, &request.route_id) {
            Ok(snapshot) => snapshot,
            Err(unavailable) => {
                return Self::handle_probe_unavailable(
                    request,
                    AdmissionPhase::Plan,
                    baseline_basis,
                    unavailable,
                );
            }
        };

        let skipped_non_equivalent = Self::collect_skipped_non_equivalent(request);
        let eligible: Vec<&CandidateFeature> = request
            .candidates
            .iter()
            .filter(|c| c.is_admission_eligible())
            .collect();
        if eligible.is_empty() {
            return AdmissionDecision::Refuse(AdmissionRefusal::invalid_plan(
                &request.route_id,
                AdmissionPhase::Plan,
                request.default_domain,
                "no FeatureClass::Equivalent candidates available (Recipe/Diagnostic/quant-changing candidates excluded per MEM-4/DEC-8)",
            ));
        }

        let mut best_shortfall: Option<(String, BudgetDomain, u64, u64, u64)> = None;
        let mut first_unpriced_refusal: Option<AdmissionRefusal> = None;
        let mut first_invalid_refusal: Option<AdmissionRefusal> = None;
        let mut tried_labels: Vec<String> = Vec::with_capacity(eligible.len());

        // AP3 inertness: evaluate baseline first; if baseline fits, activate no extra measure.
        let baseline = eligible[0];
        tried_labels.push(baseline.label());
        match Self::evaluate_one_candidate(
            request,
            baseline,
            AdmissionPhase::Plan,
            &snapshot,
            budget_provider,
            skipped_non_equivalent.clone(),
            false,
        ) {
            CandidateFit::Fits(admitted) => return AdmissionDecision::Admit(admitted),
            CandidateFit::ExceedsBudget {
                binding_phase,
                domain,
                needed_bytes,
                available_bytes,
                reserve_bytes,
            } => {
                best_shortfall = Some((
                    binding_phase,
                    domain,
                    needed_bytes,
                    available_bytes,
                    reserve_bytes,
                ));
            }
            CandidateFit::UnpricedRecipeRefusal(refusal) => {
                first_unpriced_refusal = Some(refusal);
            }
            CandidateFit::InvalidPlanRefusal(refusal) => {
                first_invalid_refusal = Some(refusal);
            }
        }

        // Price every discovered equivalent measure and select the minimal sufficient intervention
        // in least-cost rung order (`(strategy, Reverse(priced_peak_bytes), feature_id)`).
        let mut fitting_measures: Vec<AdmittedPlan> = Vec::new();
        for &candidate in &eligible[1..] {
            tried_labels.push(candidate.label());
            match Self::evaluate_one_candidate(
                request,
                candidate,
                AdmissionPhase::Plan,
                &snapshot,
                budget_provider,
                skipped_non_equivalent.clone(),
                false,
            ) {
                CandidateFit::Fits(admitted) => fitting_measures.push(admitted),
                CandidateFit::ExceedsBudget {
                    binding_phase,
                    domain,
                    needed_bytes,
                    available_bytes,
                    reserve_bytes,
                } => {
                    let replace = match &best_shortfall {
                        None => true,
                        Some((_, _, prev_needed, _, _)) => needed_bytes < *prev_needed,
                    };
                    if replace {
                        best_shortfall = Some((
                            binding_phase,
                            domain,
                            needed_bytes,
                            available_bytes,
                            reserve_bytes,
                        ));
                    }
                }
                CandidateFit::UnpricedRecipeRefusal(refusal) => {
                    if first_unpriced_refusal.is_none() {
                        first_unpriced_refusal = Some(refusal);
                    }
                }
                CandidateFit::InvalidPlanRefusal(refusal) => {
                    if first_invalid_refusal.is_none() {
                        first_invalid_refusal = Some(refusal);
                    }
                }
            }
        }

        if !fitting_measures.is_empty() {
            fitting_measures.sort_by_key(|plan| {
                (
                    plan.strategy,
                    Reverse(plan.priced_peak_bytes),
                    plan.selected_feature_id.clone().unwrap_or_default(),
                )
            });
            return AdmissionDecision::Admit(fitting_measures.remove(0));
        }

        if let Some(refusal) = first_unpriced_refusal {
            return AdmissionDecision::Refuse(refusal);
        }
        if let Some((binding_phase, domain, needed_bytes, available_bytes, reserve_bytes)) =
            best_shortfall
        {
            let tried = Self::resolve_tried_tiers(&request.tried_tiers, &tried_labels);
            return AdmissionDecision::Refuse(AdmissionRefusal::insufficient_memory(
                &request.route_id,
                &request.tier,
                AdmissionPhase::Plan,
                binding_phase,
                domain,
                needed_bytes,
                available_bytes,
                reserve_bytes,
                tried,
                request.suggestions.clone(),
            ));
        }
        if let Some(refusal) = first_invalid_refusal {
            return AdmissionDecision::Refuse(refusal);
        }

        AdmissionDecision::Refuse(AdmissionRefusal::invalid_plan(
            &request.route_id,
            AdmissionPhase::Plan,
            request.default_domain,
            "unable to admit any equivalent candidate",
        ))
    }

    /// Phase 2 (`Run`): recheck a `Plan`-admitted plan against live worker-local cache and budget
    /// state immediately before execution.
    ///
    /// - If the `Plan`-admitted candidate still fits the live `Run` budget snapshot (accounting for
    ///   warm/cold residency and reclaimable memory), returns the exact admitted plan with
    ///   `phase = AdmissionPhase::Run`, `reselected_at_run = false`, and an unchanged `plan_digest`.
    /// - If the `Plan`-admitted candidate no longer fits:
    ///   - Exact replay (`request.exact_replay.is_some()`): refuses with typed `ReplayUnavailable`
    ///     (`OPT-6`, never silently changes rung).
    ///   - Fresh generation: attempts to reselect a fitting `FeatureClass::Equivalent` candidate
    ///     (`MEM-4`/`DEC-8`), revalidating and re-pricing against the live `Run` snapshot before
    ///     admitting with `reselected_at_run = true`, or refusing with `AdmissionPhase::Run` if no
    ///     equivalent candidate fits.
    pub fn admit_run(
        plan_admitted: &AdmittedPlan,
        request: &AdmissionRequest,
        budget_provider: &dyn BackendBudget,
    ) -> AdmissionDecision {
        let snapshot = match budget_provider.probe(AdmissionPhase::Run, &request.route_id) {
            Ok(snapshot) => snapshot,
            Err(unavailable) => {
                let posture = if unavailable.domain_kind() == BudgetDomain::HostRam {
                    request.host_ram_probe_unavailable.unwrap_or_else(|| {
                        request.failure_policy.probe_unavailable_posture(
                            &request.backend,
                            plan_admitted.evidence_basis,
                        )
                    })
                } else {
                    request
                        .failure_policy
                        .probe_unavailable_posture(&request.backend, plan_admitted.evidence_basis)
                };
                return match posture {
                    FailurePosture::AdmitOnProbeUnavailable => {
                        if let Some(candidate) = request.candidates.iter().find(|candidate| {
                            candidate.is_admission_eligible()
                                && plan_admitted.matches_candidate(candidate)
                        }) {
                            if let Some(refusal) = Self::pricing_refusal_without_budget(
                                request,
                                candidate,
                                AdmissionPhase::Run,
                            ) {
                                return AdmissionDecision::Refuse(refusal);
                            }
                        }
                        let mut carried = plan_admitted.clone();
                        carried.phase = AdmissionPhase::Run;
                        carried.budget_snapshot = None;
                        if !carried.unpriced_legacy_admitted {
                            carried.unpriced_legacy_admitted = true;
                            carried.plan_digest = AdmittedPlan::compute_plan_digest(
                                &carried.route_id,
                                &carried.backend,
                                &carried.tier,
                                carried.strategy,
                                &carried.parameters,
                                carried.selected_feature_id.as_deref(),
                                carried.evidence_basis,
                                &carried.domain_peaks,
                                carried.unpriced_legacy_admitted,
                            );
                        }
                        carried.reselected_at_run = false;
                        AdmissionDecision::Admit(carried)
                    }
                    _ => AdmissionDecision::Refuse(AdmissionRefusal::probe_unavailable(
                        &request.route_id,
                        AdmissionPhase::Run,
                        unavailable.domain_kind(),
                        request.tried_tiers.clone(),
                        request.suggestions.clone(),
                        unavailable.to_string(),
                    )),
                };
            }
        };

        let skipped_non_equivalent = Self::collect_skipped_non_equivalent(request);

        // First recheck precisely the Plan-admitted candidate against live Run state.
        if let Some(plan_candidate) = request
            .candidates
            .iter()
            .find(|c| c.is_admission_eligible() && plan_admitted.matches_candidate(c))
        {
            if let Some(pin) = &request.exact_replay {
                if !pin.matches_candidate(plan_candidate) {
                    return AdmissionDecision::Refuse(AdmissionRefusal::replay_unavailable(
                        &request.route_id,
                        AdmissionPhase::Run,
                        &plan_admitted.binding_stage_id,
                        plan_admitted.binding_domain,
                        plan_admitted.priced_peak_bytes,
                        snapshot
                            .domain(plan_admitted.binding_domain)
                            .map_or(0, |d| d.effective_bytes()),
                        snapshot
                            .domain(plan_admitted.binding_domain)
                            .map_or(0, |d| d.reserve_bytes),
                        request.tried_tiers.clone(),
                        ReplayUnavailable::new(
                            "quality_rung_unavailable",
                            "advanced.memoryStrategy.rung",
                        ),
                        format!(
                            "plan-admitted rung '{}' does not match exact replay pin '{}'",
                            plan_admitted.rung_key(),
                            pin.pinned_rung
                        ),
                    ));
                }
            }

            match Self::evaluate_one_candidate(
                request,
                plan_candidate,
                AdmissionPhase::Run,
                &snapshot,
                budget_provider,
                skipped_non_equivalent.clone(),
                false,
            ) {
                CandidateFit::Fits(admitted) => return AdmissionDecision::Admit(admitted),
                CandidateFit::UnpricedRecipeRefusal(refusal)
                | CandidateFit::InvalidPlanRefusal(refusal) => {
                    return AdmissionDecision::Refuse(refusal);
                }
                CandidateFit::ExceedsBudget {
                    binding_phase,
                    domain,
                    needed_bytes,
                    available_bytes,
                    reserve_bytes,
                } => {
                    if let Some(pin) = &request.exact_replay {
                        return AdmissionDecision::Refuse(AdmissionRefusal::replay_unavailable(
                            &request.route_id,
                            AdmissionPhase::Run,
                            binding_phase,
                            domain,
                            needed_bytes,
                            available_bytes,
                            reserve_bytes,
                            request.tried_tiers.clone(),
                            ReplayUnavailable::new(
                                "quality_rung_unavailable",
                                "advanced.memoryStrategy.rung",
                            ),
                            format!(
                                "pinned rung '{}' requires {needed_bytes} B in {} but live Run budget has only {available_bytes} B available",
                                pin.pinned_rung,
                                domain.as_key()
                            ),
                        ));
                    }
                    // Fresh generation: fall through to reselect a fitting equivalent candidate
                    // and re-price/revalidate against the live Run snapshot.
                }
            }
        } else if plan_admitted.unpriced_legacy_admitted
            && request.exact_replay.is_none()
            && request.candidates.is_empty()
        {
            let mut carried = plan_admitted.clone();
            carried.phase = AdmissionPhase::Run;
            carried.budget_snapshot = Some(snapshot);
            carried.reselected_at_run = false;
            return AdmissionDecision::Admit(carried);
        }

        // Fresh generation reselection (or exact-replay lookup when Plan candidate was absent).
        Self::evaluate_candidates(
            request,
            AdmissionPhase::Run,
            &snapshot,
            budget_provider,
            true,
        )
    }

    fn collect_skipped_non_equivalent(request: &AdmissionRequest) -> Vec<String> {
        let from_candidates: Vec<String> = request
            .candidates
            .iter()
            .filter(|c| !c.is_admission_eligible())
            .map(CandidateFeature::label)
            .collect();
        Self::merge_skipped(&request.skipped_non_equivalent, &from_candidates)
    }

    fn merge_skipped(existing: &[String], additional: &[String]) -> Vec<String> {
        let mut merged = Vec::with_capacity(existing.len() + additional.len());
        merged.extend(existing.iter().cloned());
        merged.extend(additional.iter().cloned());
        merged.sort_unstable();
        merged.dedup();
        merged
    }

    fn resolve_tried_tiers(request_tried: &[String], candidate_labels: &[String]) -> Vec<String> {
        if request_tried.is_empty() {
            candidate_labels.to_vec()
        } else {
            request_tried.to_vec()
        }
    }

    fn handle_probe_unavailable(
        request: &AdmissionRequest,
        phase: AdmissionPhase,
        baseline_basis: super::EvidenceBasis,
        unavailable: super::BudgetUnavailable,
    ) -> AdmissionDecision {
        let posture = if unavailable.domain_kind() == BudgetDomain::HostRam {
            request.host_ram_probe_unavailable.unwrap_or_else(|| {
                request
                    .failure_policy
                    .probe_unavailable_posture(&request.backend, baseline_basis)
            })
        } else {
            request
                .failure_policy
                .probe_unavailable_posture(&request.backend, baseline_basis)
        };
        if posture == FailurePosture::AdmitOnProbeUnavailable {
            let skipped_non_equivalent = Self::collect_skipped_non_equivalent(request);
            let eligible = if let Some(pin) = &request.exact_replay {
                request
                    .candidates
                    .iter()
                    .find(|c| c.is_admission_eligible() && pin.matches_candidate(c))
            } else {
                request
                    .candidates
                    .iter()
                    .find(|c| c.is_admission_eligible())
            };
            let Some(candidate) = eligible else {
                if let Some(pin) = &request.exact_replay {
                    return AdmissionDecision::Refuse(AdmissionRefusal::replay_unavailable(
                        &request.route_id,
                        phase,
                        phase.as_key(),
                        unavailable.domain_kind(),
                        0,
                        0,
                        0,
                        request.tried_tiers.clone(),
                        ReplayUnavailable::new(
                            "quality_rung_unavailable",
                            "advanced.memoryStrategy.rung",
                        ),
                        format!(
                            "pinned rung '{}' is not available on this host",
                            pin.pinned_rung
                        ),
                    ));
                }
                return AdmissionDecision::Refuse(AdmissionRefusal::invalid_plan(
                    &request.route_id,
                    phase,
                    unavailable.domain_kind(),
                    "no equivalent admission candidates available",
                ));
            };
            if let Some(refusal) = Self::pricing_refusal_without_budget(request, candidate, phase) {
                return AdmissionDecision::Refuse(refusal);
            }
            let domain_peaks = BTreeMap::new();
            let plan_digest = AdmittedPlan::compute_plan_digest(
                &request.route_id,
                &request.backend,
                &request.tier,
                candidate.strategy,
                &candidate.parameters,
                candidate.feature_id.as_deref(),
                candidate.pricing_plan.evidence_basis,
                &domain_peaks,
                true,
            );
            return AdmissionDecision::Admit(AdmittedPlan {
                route_id: request.route_id.clone(),
                backend: request.backend.clone(),
                phase,
                tier: request.tier.clone(),
                strategy: candidate.strategy,
                parameters: candidate.parameters,
                selected_feature_id: candidate.feature_id.clone(),
                parameter_summary: candidate.parameter_summary.clone(),
                evidence_basis: candidate.pricing_plan.evidence_basis,
                binding_domain: request.default_domain,
                binding_stage_id: phase.as_key().to_owned(),
                priced_peak_bytes: 0,
                domain_peaks,
                budget_snapshot: None,
                unpriced_legacy_admitted: true,
                reselected_at_run: false,
                skipped_non_equivalent,
                plan_digest,
                minimum_bytes: None,
                minimum_basis: None,
            });
        }

        AdmissionDecision::Refuse(AdmissionRefusal::probe_unavailable(
            &request.route_id,
            phase,
            unavailable.domain_kind(),
            request.tried_tiers.clone(),
            request.suggestions.clone(),
            unavailable.to_string(),
        ))
    }

    fn evaluate_candidates(
        request: &AdmissionRequest,
        phase: AdmissionPhase,
        snapshot: &MemoryBudgetSnapshot,
        budget_provider: &dyn BackendBudget,
        reselected_at_run: bool,
    ) -> AdmissionDecision {
        let skipped_non_equivalent = Self::collect_skipped_non_equivalent(request);

        // OPT-6: exact replay pins the recorded rung and never substitutes another rung.
        if let Some(pin) = &request.exact_replay {
            let matching = request
                .candidates
                .iter()
                .find(|c| c.is_admission_eligible() && pin.matches_candidate(c));
            let Some(candidate) = matching else {
                let avail = snapshot
                    .domain(request.default_domain)
                    .map_or(0, |d| d.effective_bytes());
                let reserve = snapshot
                    .domain(request.default_domain)
                    .map_or(0, |d| d.reserve_bytes);
                return AdmissionDecision::Refuse(AdmissionRefusal::replay_unavailable(
                    &request.route_id,
                    phase,
                    phase.as_key(),
                    request.default_domain,
                    0,
                    avail,
                    reserve,
                    request.tried_tiers.clone(),
                    ReplayUnavailable::new(
                        "quality_rung_unavailable",
                        "advanced.memoryStrategy.rung",
                    ),
                    format!(
                        "pinned rung '{}' is not available among equivalent candidates",
                        pin.pinned_rung
                    ),
                ));
            };
            return match Self::evaluate_one_candidate(
                request,
                candidate,
                phase,
                snapshot,
                budget_provider,
                skipped_non_equivalent,
                false,
            ) {
                CandidateFit::Fits(admitted) => AdmissionDecision::Admit(admitted),
                CandidateFit::ExceedsBudget {
                    binding_phase,
                    domain,
                    needed_bytes,
                    available_bytes,
                    reserve_bytes,
                } => AdmissionDecision::Refuse(AdmissionRefusal::replay_unavailable(
                    &request.route_id,
                    phase,
                    binding_phase,
                    domain,
                    needed_bytes,
                    available_bytes,
                    reserve_bytes,
                    request.tried_tiers.clone(),
                    ReplayUnavailable::new(
                        "quality_rung_unavailable",
                        "advanced.memoryStrategy.rung",
                    ),
                    format!(
                        "pinned rung '{}' requires {needed_bytes} B in {} but only {available_bytes} B is available",
                        pin.pinned_rung,
                        domain.as_key()
                    ),
                )),
                CandidateFit::UnpricedRecipeRefusal(refusal)
                | CandidateFit::InvalidPlanRefusal(refusal) => AdmissionDecision::Refuse(refusal),
            };
        }

        // Fresh generation: consider ONLY FeatureClass::Equivalent candidates that do not alter
        // quantization tier (MEM-4 / DEC-8).
        let eligible: Vec<&CandidateFeature> = request
            .candidates
            .iter()
            .filter(|c| c.is_admission_eligible())
            .collect();
        if eligible.is_empty() {
            return AdmissionDecision::Refuse(AdmissionRefusal::invalid_plan(
                &request.route_id,
                phase,
                request.default_domain,
                "no FeatureClass::Equivalent candidates available (Recipe/Diagnostic/quant-changing candidates excluded per MEM-4/DEC-8)",
            ));
        }

        let mut best_shortfall: Option<(String, BudgetDomain, u64, u64, u64)> = None;
        let mut first_unpriced_refusal: Option<AdmissionRefusal> = None;
        let mut first_invalid_refusal: Option<AdmissionRefusal> = None;
        let mut tried_labels: Vec<String> = Vec::with_capacity(eligible.len());

        for candidate in eligible {
            tried_labels.push(candidate.label());
            match Self::evaluate_one_candidate(
                request,
                candidate,
                phase,
                snapshot,
                budget_provider,
                skipped_non_equivalent.clone(),
                reselected_at_run,
            ) {
                CandidateFit::Fits(admitted) => return AdmissionDecision::Admit(admitted),
                CandidateFit::ExceedsBudget {
                    binding_phase,
                    domain,
                    needed_bytes,
                    available_bytes,
                    reserve_bytes,
                } => {
                    let replace = match &best_shortfall {
                        None => true,
                        Some((_, _, prev_needed, _, _)) => needed_bytes < *prev_needed,
                    };
                    if replace {
                        best_shortfall = Some((
                            binding_phase,
                            domain,
                            needed_bytes,
                            available_bytes,
                            reserve_bytes,
                        ));
                    }
                }
                CandidateFit::UnpricedRecipeRefusal(refusal) => {
                    if first_unpriced_refusal.is_none() {
                        first_unpriced_refusal = Some(refusal);
                    }
                }
                CandidateFit::InvalidPlanRefusal(refusal) => {
                    if first_invalid_refusal.is_none() {
                        first_invalid_refusal = Some(refusal);
                    }
                }
            }
        }

        if let Some(refusal) = first_unpriced_refusal {
            return AdmissionDecision::Refuse(refusal);
        }
        if let Some((binding_phase, domain, needed_bytes, available_bytes, reserve_bytes)) =
            best_shortfall
        {
            let tried = Self::resolve_tried_tiers(&request.tried_tiers, &tried_labels);
            return AdmissionDecision::Refuse(AdmissionRefusal::insufficient_memory(
                &request.route_id,
                &request.tier,
                phase,
                binding_phase,
                domain,
                needed_bytes,
                available_bytes,
                reserve_bytes,
                tried,
                request.suggestions.clone(),
            ));
        }
        if let Some(refusal) = first_invalid_refusal {
            return AdmissionDecision::Refuse(refusal);
        }

        AdmissionDecision::Refuse(AdmissionRefusal::invalid_plan(
            &request.route_id,
            phase,
            request.default_domain,
            "unable to admit any candidate",
        ))
    }

    /// A missing live budget may admit an otherwise valid plan under the route's existing
    /// posture. The pricing evidence and live-set structure are independent of that probe.
    fn pricing_refusal_without_budget(
        request: &AdmissionRequest,
        candidate: &CandidateFeature,
        phase: AdmissionPhase,
    ) -> Option<AdmissionRefusal> {
        candidate
            .pricing_plan
            .price(
                &request.route_id,
                &request.backend,
                request.default_domain,
                &request.failure_policy,
                |_| MarginPolicy::ZERO,
            )
            .err()
            .map(|error| Self::pricing_refusal(request, phase, error))
    }

    fn pricing_refusal(
        request: &AdmissionRequest,
        phase: AdmissionPhase,
        error: PricingError,
    ) -> AdmissionRefusal {
        match error {
            PricingError::UnpricedRecipe {
                domain,
                stage_id,
                reason,
                ..
            } => AdmissionRefusal::unpriced_recipe(
                phase,
                stage_id,
                domain,
                request.tried_tiers.clone(),
                request.suggestions.clone(),
                reason,
            ),
            PricingError::InvalidPlan { detail, .. } => AdmissionRefusal::invalid_plan(
                &request.route_id,
                phase,
                request.default_domain,
                detail,
            ),
        }
    }

    fn evaluate_one_candidate(
        request: &AdmissionRequest,
        candidate: &CandidateFeature,
        phase: AdmissionPhase,
        snapshot: &MemoryBudgetSnapshot,
        budget_provider: &dyn BackendBudget,
        skipped_non_equivalent: Vec<String>,
        reselected_at_run: bool,
    ) -> CandidateFit {
        let priced = match candidate.pricing_plan.price(
            &request.route_id,
            &request.backend,
            request.default_domain,
            &request.failure_policy,
            |domain| budget_provider.margins(domain),
        ) {
            Ok(outcome) => outcome,
            Err(error @ PricingError::UnpricedRecipe { .. }) => {
                return CandidateFit::UnpricedRecipeRefusal(Self::pricing_refusal(
                    request, phase, error,
                ));
            }
            Err(error @ PricingError::InvalidPlan { .. }) => {
                return CandidateFit::InvalidPlanRefusal(Self::pricing_refusal(
                    request, phase, error,
                ));
            }
        };

        match priced {
            PricingOutcome::UnpricedAdmitted {
                domain,
                stage_id,
                evidence_basis,
            } => {
                let domain_peaks = BTreeMap::new();
                let plan_digest = AdmittedPlan::compute_plan_digest(
                    &request.route_id,
                    &request.backend,
                    &request.tier,
                    candidate.strategy,
                    &candidate.parameters,
                    candidate.feature_id.as_deref(),
                    evidence_basis,
                    &domain_peaks,
                    true,
                );
                CandidateFit::Fits(AdmittedPlan {
                    route_id: request.route_id.clone(),
                    backend: request.backend.clone(),
                    phase,
                    tier: request.tier.clone(),
                    strategy: candidate.strategy,
                    parameters: candidate.parameters,
                    selected_feature_id: candidate.feature_id.clone(),
                    parameter_summary: candidate.parameter_summary.clone(),
                    evidence_basis,
                    binding_domain: domain,
                    binding_stage_id: stage_id,
                    priced_peak_bytes: 0,
                    domain_peaks,
                    budget_snapshot: Some(snapshot.clone()),
                    unpriced_legacy_admitted: true,
                    reselected_at_run,
                    skipped_non_equivalent,
                    plan_digest,
                    minimum_bytes: None,
                    minimum_basis: None,
                })
            }
            PricingOutcome::Priced(plan) => {
                // Verify EVERY domain in the priced plan independently against its matching budget
                // domain in `snapshot` (MEM-3: HostRam, DeviceVram, UnifiedMemory stay strictly
                // separate).
                for (&domain, &required_bytes) in &plan.effective_required_by_domain {
                    if required_bytes == 0 {
                        continue;
                    }
                    let Some(domain_budget) = snapshot.domain(domain) else {
                        let posture = if domain == BudgetDomain::HostRam {
                            request.host_ram_probe_unavailable.unwrap_or_else(|| {
                                request.failure_policy.probe_unavailable_posture(
                                    &request.backend,
                                    plan.evidence_basis,
                                )
                            })
                        } else {
                            request
                                .failure_policy
                                .probe_unavailable_posture(&request.backend, plan.evidence_basis)
                        };
                        if posture == FailurePosture::AdmitOnProbeUnavailable {
                            continue;
                        }
                        return CandidateFit::InvalidPlanRefusal(
                            AdmissionRefusal::probe_unavailable(
                                &request.route_id,
                                phase,
                                domain,
                                request.tried_tiers.clone(),
                                request.suggestions.clone(),
                                format!(
                                    "snapshot omitted budget for required domain {}",
                                    domain.as_key()
                                ),
                            ),
                        );
                    };

                    let margin = budget_provider.margins(domain);
                    let effective_budget = if domain == request.default_domain {
                        if let Some(override_reserve) = candidate.reserve_bytes_override {
                            domain_budget.with_reserve_bytes(override_reserve)
                        } else if domain_budget.reserve_bytes == 0 && margin.reserve_bytes > 0 {
                            domain_budget.with_reserve_bytes(margin.reserve_bytes)
                        } else {
                            *domain_budget
                        }
                    } else if domain_budget.reserve_bytes == 0 && margin.reserve_bytes > 0 {
                        domain_budget.with_reserve_bytes(margin.reserve_bytes)
                    } else {
                        *domain_budget
                    };

                    if !effective_budget.fits(required_bytes) {
                        let binding_phase = plan
                            .domain_peaks
                            .get(&domain)
                            .map(|p| p.dominant_stage_id.clone())
                            .unwrap_or_else(|| plan.binding_stage_id.clone());
                        return CandidateFit::ExceedsBudget {
                            binding_phase,
                            domain,
                            needed_bytes: required_bytes,
                            available_bytes: effective_budget.effective_bytes(),
                            reserve_bytes: effective_budget.reserve_bytes,
                        };
                    }
                }

                let mut admitted_snapshot = snapshot.clone();
                if let Some(override_reserve) = candidate.reserve_bytes_override {
                    if let Some(domain_budget) =
                        admitted_snapshot.domains.get_mut(&request.default_domain)
                    {
                        *domain_budget = domain_budget.with_reserve_bytes(override_reserve);
                    }
                }

                let plan_digest = AdmittedPlan::compute_plan_digest(
                    &request.route_id,
                    &request.backend,
                    &request.tier,
                    candidate.strategy,
                    &candidate.parameters,
                    candidate.feature_id.as_deref(),
                    plan.evidence_basis,
                    &plan.effective_required_by_domain,
                    false,
                );
                CandidateFit::Fits(AdmittedPlan {
                    route_id: request.route_id.clone(),
                    backend: request.backend.clone(),
                    phase,
                    tier: request.tier.clone(),
                    strategy: candidate.strategy,
                    parameters: candidate.parameters,
                    selected_feature_id: candidate.feature_id.clone(),
                    parameter_summary: candidate.parameter_summary.clone(),
                    evidence_basis: plan.evidence_basis,
                    binding_domain: plan.binding_domain,
                    binding_stage_id: plan.binding_stage_id,
                    priced_peak_bytes: plan.binding_peak_bytes,
                    domain_peaks: plan.effective_required_by_domain,
                    budget_snapshot: Some(admitted_snapshot),
                    unpriced_legacy_admitted: false,
                    reselected_at_run,
                    skipped_non_equivalent,
                    plan_digest,
                    minimum_bytes: None,
                    minimum_basis: None,
                })
            }
        }
    }
}
