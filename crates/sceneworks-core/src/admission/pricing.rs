use std::collections::BTreeMap;

use gen_core::{
    EvidencePeakBasis, MemoryPhase, PhaseOperationLiveSet, PricedDomainPeak, RequestLiveSetPlan,
};

use super::{
    BudgetDomain, EvidenceBasis, EvidenceCoverage, FailurePosture, MarginPolicy, RouteFailurePolicy,
};

/// Plan-level live-set memory pricing specification (`MEM-3`, §6.12).
///
/// Delegates live-set summation, concurrent stream summation (never maxed), alias deduplication,
/// transition workspace validation, and separate domain accounting directly to
/// [`gen_core::RequestLiveSetPlan`] so SceneWorks and inference share a single pricing engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PricingPlan {
    pub live_set: RequestLiveSetPlan,
    pub evidence_basis: EvidenceBasis,
    /// True when this plan introduces a new recipe (such as `low_res_start` on unqualified
    /// whole-request evidence) that must refuse fail-closed when evidence is unpriced/unclassified
    /// (§6.12).
    pub is_new_recipe: bool,
    pub recipe_id: Option<String>,
    /// Optional explicit route-level coverage classification; when set to
    /// [`EvidenceCoverage::Unclassified`], triggers the unpriced-evidence posture check even if
    /// individual operations omit `evidence_peak`.
    pub evidence_coverage: Option<EvidenceCoverage>,
}

/// Priced multi-domain live-set peaks returned by [`PricingPlan::price`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PricedPlan {
    pub domain_peaks: BTreeMap<BudgetDomain, PricedDomainPeak>,
    pub effective_required_by_domain: BTreeMap<BudgetDomain, u64>,
    pub binding_domain: BudgetDomain,
    pub binding_stage_id: String,
    pub binding_peak_bytes: u64,
    pub evidence_basis: EvidenceBasis,
}

/// Result of pricing a [`PricingPlan`] under a route's [`RouteFailurePolicy`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PricingOutcome {
    Priced(PricedPlan),
    /// Unpriced or unclassified evidence on an ordinary route whose `(backend, basis)` posture is
    /// [`FailurePosture::AdmitUnpriced`].
    UnpricedAdmitted {
        domain: BudgetDomain,
        stage_id: String,
        evidence_basis: EvidenceBasis,
    },
}

/// Typed failure when pricing a [`PricingPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PricingError {
    UnpricedRecipe {
        route_id: String,
        recipe_id: Option<String>,
        domain: BudgetDomain,
        stage_id: String,
        basis: EvidenceBasis,
        reason: String,
    },
    InvalidPlan {
        route_id: String,
        detail: String,
    },
}

impl PricingPlan {
    pub fn from_live_set(live_set: RequestLiveSetPlan, evidence_basis: EvidenceBasis) -> Self {
        Self {
            live_set,
            evidence_basis,
            is_new_recipe: false,
            recipe_id: None,
            evidence_coverage: None,
        }
    }

    /// Construct a single-stage plan backed by an explicit aggregate evidence peak and coverage.
    pub fn single_stage(
        operation_id: impl Into<String>,
        phase: MemoryPhase,
        domain: BudgetDomain,
        peak_bytes: u64,
        coverage: EvidenceCoverage,
        evidence_basis: EvidenceBasis,
    ) -> Self {
        let op = PhaseOperationLiveSet {
            operation_id: operation_id.into(),
            phase,
            pass_index: 0,
            phase_index: 0,
            stream_geometries: Vec::new(),
            resident_weights: Vec::new(),
            resident_overlays: Vec::new(),
            concurrent_stream_activations: Vec::new(),
            joint_workspaces: Vec::new(),
            retained_state: Vec::new(),
            evidence_peak: Some((domain, peak_bytes, coverage.to_gen_core_basis())),
        };
        Self {
            live_set: RequestLiveSetPlan {
                operations: vec![op],
                transitions: Vec::new(),
            },
            evidence_basis,
            is_new_recipe: false,
            recipe_id: None,
            evidence_coverage: Some(coverage),
        }
    }

    /// Construct an explicitly unpriced plan (for legacy unmeasured routes or unpriced-recipe tests).
    pub fn unpriced(
        operation_id: impl Into<String>,
        phase: MemoryPhase,
        domain: BudgetDomain,
        evidence_basis: EvidenceBasis,
    ) -> Self {
        Self::single_stage(
            operation_id,
            phase,
            domain,
            0,
            EvidenceCoverage::Unclassified,
            evidence_basis,
        )
    }

    pub fn with_new_recipe(mut self, recipe_id: impl Into<String>) -> Self {
        self.is_new_recipe = true;
        self.recipe_id = Some(recipe_id.into());
        self
    }

    pub fn with_evidence_coverage(mut self, coverage: EvidenceCoverage) -> Self {
        self.evidence_coverage = Some(coverage);
        self
    }

    fn has_unclassified_evidence(
        &self,
        default_domain: BudgetDomain,
    ) -> Option<(BudgetDomain, String)> {
        if matches!(self.evidence_coverage, Some(EvidenceCoverage::Unclassified)) {
            let first_op = self.live_set.operations.first();
            let domain = first_op
                .and_then(|op| op.evidence_peak.map(|(d, _, _)| d))
                .unwrap_or(default_domain);
            let stage_id = first_op
                .map(|op| op.operation_id.clone())
                .unwrap_or_else(|| "plan".to_owned());
            return Some((domain, stage_id));
        }
        for op in &self.live_set.operations {
            if let Some((domain, _, EvidencePeakBasis::Ambiguous)) = op.evidence_peak {
                return Some((domain, op.operation_id.clone()));
            }
        }
        None
    }

    /// Price all domains represented in this plan, applying `margins_for_domain` to estimate-backed
    /// peaks while enforcing [`RouteFailurePolicy`] and §6.12 new-recipe fail-closed rules.
    pub fn price(
        &self,
        route_id: &str,
        backend: &str,
        default_domain: BudgetDomain,
        policy: &RouteFailurePolicy,
        margins_for_domain: impl Fn(BudgetDomain) -> MarginPolicy,
    ) -> Result<PricingOutcome, PricingError> {
        let unclassified = self.has_unclassified_evidence(default_domain);
        if self.evidence_basis.is_unpriced_or_unknown() || unclassified.is_some() {
            let (domain, stage_id) =
                unclassified.unwrap_or((default_domain, self.first_stage_id()));
            let posture = policy.unpriced_posture(backend, self.evidence_basis);
            if self.is_new_recipe || posture == FailurePosture::RefuseUnpriced {
                let recipe_label = self.recipe_id.as_deref().unwrap_or("recipe");
                return Err(PricingError::UnpricedRecipe {
                    route_id: route_id.to_owned(),
                    recipe_id: self.recipe_id.clone(),
                    domain,
                    stage_id,
                    basis: self.evidence_basis,
                    reason: format!(
                        "{route_id}: refusing {recipe_label} before load because evidence basis '{}' is unclassified/unpriced for backend '{backend}'",
                        self.evidence_basis.as_key()
                    ),
                });
            }
            return Ok(PricingOutcome::UnpricedAdmitted {
                domain,
                stage_id,
                evidence_basis: self.evidence_basis,
            });
        }

        let domain_peaks =
            self.live_set
                .price_all_domains()
                .map_err(|err| PricingError::InvalidPlan {
                    route_id: route_id.to_owned(),
                    detail: err.to_string(),
                })?;

        let is_estimate = self.evidence_basis.is_estimate();
        let mut effective_required_by_domain = BTreeMap::new();
        let mut binding_domain = default_domain;
        let mut binding_stage_id = self.first_stage_id();
        let mut binding_peak_bytes = 0_u64;

        for (&domain, peak) in &domain_peaks {
            let margin = margins_for_domain(domain);
            let required = margin.apply_to_peak(peak.request_peak_bytes, is_estimate);
            effective_required_by_domain.insert(domain, required);
            if required >= binding_peak_bytes {
                binding_peak_bytes = required;
                binding_domain = domain;
                binding_stage_id = peak.dominant_stage_id.clone();
            }
        }

        if effective_required_by_domain.is_empty() {
            effective_required_by_domain.insert(default_domain, 0);
        }

        Ok(PricingOutcome::Priced(PricedPlan {
            domain_peaks,
            effective_required_by_domain,
            binding_domain,
            binding_stage_id,
            binding_peak_bytes,
            evidence_basis: self.evidence_basis,
        }))
    }

    fn first_stage_id(&self) -> String {
        self.live_set
            .operations
            .first()
            .map(|op| op.operation_id.clone())
            .unwrap_or_else(|| "plan".to_owned())
    }
}
