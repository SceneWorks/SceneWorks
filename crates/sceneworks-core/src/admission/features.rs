use gen_core::{
    discover_equivalent_feature_measures, DiscoveredEquivalentMeasure, FeatureClass,
    FeatureRegistry, FeatureRouteStructure, MemoryProviderContract, MemoryStrategy,
    MemoryStrategyParameters, MemoryStrategySupport,
};

use super::PricingPlan;

/// Canonical rung key shared across admission receipts, option carriers, and exact replay (`OPT-6`,
/// `ADM-5`, `OPT-8`).
pub const fn strategy_rung_key(strategy: MemoryStrategy) -> &'static str {
    match strategy {
        MemoryStrategy::Resident => "resident",
        MemoryStrategy::StagedResidency => "staged_residency",
        MemoryStrategy::BoundedDecode => "bounded_decode",
        MemoryStrategy::BoundedAttention => "bounded_attention",
        MemoryStrategy::BoundedTransformerResidency => "bounded_transformer_residency",
    }
}

/// Parse a canonical rung key back into [`MemoryStrategy`].
pub fn parse_strategy_rung_key(key: &str) -> Option<MemoryStrategy> {
    match key.trim() {
        "resident" | "Resident" => Some(MemoryStrategy::Resident),
        "staged_residency" | "StagedResidency" => Some(MemoryStrategy::StagedResidency),
        "bounded_decode" | "BoundedDecode" => Some(MemoryStrategy::BoundedDecode),
        "bounded_attention" | "BoundedAttention" => Some(MemoryStrategy::BoundedAttention),
        "bounded_transformer_residency" | "BoundedTransformerResidency" => {
            Some(MemoryStrategy::BoundedTransformerResidency)
        }
        _ => None,
    }
}

/// One candidate execution configuration offered to the admission pipeline (`MEM-4`, `DEC-8`).
///
/// Admission may only select candidates where:
/// - `feature_class == FeatureClass::Equivalent` (never `Recipe` or `Diagnostic`), and
/// - `alters_quantization_tier == false` (admission never silently changes precision/quant tier).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateFeature {
    /// `None` for the baseline rung with no extra feature; `Some(id)` for a discovered
    /// `FeatureClass::Equivalent` measure.
    pub feature_id: Option<String>,
    pub feature_class: FeatureClass,
    pub strategy: MemoryStrategy,
    pub parameters: MemoryStrategyParameters,
    /// Guard flag ensuring admission can never pick a candidate that alters quantization tier.
    pub alters_quantization_tier: bool,
    pub pricing_plan: PricingPlan,
    pub parameter_summary: String,
    /// Optional per-candidate operational reserve override (in bytes) for the request's default
    /// domain. Preserves candidate-specific reserve semantics when equivalent candidates carry
    /// different reserves (for example MLX Evidence records with differing captured foreign
    /// reserves, or Candle pad-carrying vs reserve-free rungs) without distorting reported peak
    /// bytes.
    pub reserve_bytes_override: Option<u64>,
}

impl CandidateFeature {
    /// Construct a standard `FeatureClass::Equivalent` rung candidate.
    pub fn equivalent(
        feature_id: Option<String>,
        strategy: MemoryStrategy,
        parameters: MemoryStrategyParameters,
        pricing_plan: PricingPlan,
        parameter_summary: impl Into<String>,
    ) -> Self {
        Self {
            feature_id,
            feature_class: FeatureClass::Equivalent,
            strategy,
            parameters,
            alters_quantization_tier: false,
            pricing_plan,
            parameter_summary: parameter_summary.into(),
            reserve_bytes_override: None,
        }
    }

    /// Override the default-domain reserve bytes used when grading this candidate.
    pub fn with_reserve_bytes_override(mut self, reserve_bytes: u64) -> Self {
        self.reserve_bytes_override = Some(reserve_bytes);
        self
    }

    /// Whether this candidate is eligible for admission selection under `MEM-4` / `DEC-8`.
    pub const fn is_admission_eligible(&self) -> bool {
        matches!(self.feature_class, FeatureClass::Equivalent) && !self.alters_quantization_tier
    }

    pub fn label(&self) -> String {
        self.feature_id
            .clone()
            .unwrap_or_else(|| strategy_rung_key(self.strategy).to_owned())
    }
}

/// Exact-replay rung lock (`OPT-6`).
///
/// When present, admission MUST execute precisely the recorded rung (and optional pinned feature
/// id) and never silently select another rung or equivalent feature. If the pinned rung is
/// unavailable or does not fit live memory, admission returns a typed `ReplayUnavailable` refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactReplayPin {
    pub pinned_rung: String,
    pub pinned_feature_id: Option<String>,
}

impl ExactReplayPin {
    pub fn for_strategy(strategy: MemoryStrategy) -> Self {
        Self {
            pinned_rung: strategy_rung_key(strategy).to_owned(),
            pinned_feature_id: None,
        }
    }

    pub fn from_rung(rung: impl Into<String>) -> Self {
        Self {
            pinned_rung: rung.into(),
            pinned_feature_id: None,
        }
    }

    pub fn with_feature_id(mut self, feature_id: impl Into<String>) -> Self {
        self.pinned_feature_id = Some(feature_id.into());
        self
    }

    pub fn matches_candidate(&self, candidate: &CandidateFeature) -> bool {
        let rung_matches = match parse_strategy_rung_key(&self.pinned_rung) {
            Some(expected_strategy) => candidate.strategy == expected_strategy,
            None => strategy_rung_key(candidate.strategy) == self.pinned_rung.trim(),
        };
        if !rung_matches {
            return false;
        }
        match &self.pinned_feature_id {
            Some(expected_feature) => {
                candidate.feature_id.as_deref() == Some(expected_feature.as_str())
            }
            None => true,
        }
    }
}

/// Output of generic [`FeatureRegistry`]-driven equivalent-rung discovery (`PAT-2`, `MEM-4`,
/// `DEC-8`, `SW-7055`).
///
/// Built purely from registered `FeatureClass::Equivalent` specs declaring an
/// [`gen_core::EquivalentMemoryMeasureSpec`] — zero hard-coded rung lists or feature IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredEquivalentCandidates {
    /// Baseline candidate first (preserving `AP3` inertness when baseline fits), followed by
    /// applicable, contract-permitted `FeatureClass::Equivalent` measure candidates.
    pub candidates: Vec<CandidateFeature>,
    /// Raw equivalent measures discovered via [`gen_core::discover_equivalent_feature_measures`].
    pub discovered_measures: Vec<DiscoveredEquivalentMeasure>,
    /// Sorted list of non-equivalent (`Recipe` / `Diagnostic`) feature IDs excluded unconditionally
    /// per `MEM-4` / `DEC-8`.
    pub skipped_non_equivalent: Vec<String>,
}

/// Discover and construct admission [`CandidateFeature`]s generically from a [`FeatureRegistry`]
/// for `route` (`PAT-2`, `MEM-4`, `DEC-8`).
///
/// - Calls [`gen_core::discover_equivalent_feature_measures`] so registering a new
///   `FeatureClass::Equivalent` spec with an [`gen_core::EquivalentMemoryMeasureSpec`] is picked up
///   across every eligible route with ZERO route-table or admission edits.
/// - Never invokes `build_measure_candidate` for `FeatureClass::Recipe` or
///   `FeatureClass::Diagnostic` specs (`MEM-4` / `DEC-8`).
/// - When `contract` is `Some(...)`, admits only measures whose bridged [`MemoryStrategy`] rung is
///   [`MemoryStrategySupport::Implemented`] on `contract`.
pub fn discover_equivalent_candidates<F>(
    registry: &FeatureRegistry,
    route: &FeatureRouteStructure,
    baseline: CandidateFeature,
    contract: Option<&MemoryProviderContract>,
    mut build_measure_candidate: F,
) -> DiscoveredEquivalentCandidates
where
    F: FnMut(
        &DiscoveredEquivalentMeasure,
    ) -> Option<(PricingPlan, MemoryStrategyParameters, String)>,
{
    let mut skipped_non_equivalent: Vec<String> = registry
        .specs()
        .iter()
        .filter(|spec| spec.class() != FeatureClass::Equivalent)
        .map(|spec| spec.id().to_owned())
        .collect();
    skipped_non_equivalent.sort_unstable();
    skipped_non_equivalent.dedup();

    let discovered_measures = discover_equivalent_feature_measures(registry, route);

    let mut candidates = Vec::with_capacity(1 + discovered_measures.len());
    candidates.push(baseline);

    for entry in &discovered_measures {
        if let Some(provider_contract) = contract {
            let implemented = provider_contract
                .capability(entry.measure.strategy)
                .is_some_and(|cap| cap.support == MemoryStrategySupport::Implemented);
            if !implemented {
                continue;
            }
        }
        let Some((pricing_plan, parameters, parameter_summary)) = build_measure_candidate(entry)
        else {
            continue;
        };
        candidates.push(CandidateFeature::equivalent(
            Some(entry.feature_id.to_owned()),
            entry.measure.strategy,
            parameters,
            pricing_plan,
            parameter_summary,
        ));
    }

    DiscoveredEquivalentCandidates {
        candidates,
        discovered_measures,
        skipped_non_equivalent,
    }
}
