use gen_core::{FeatureClass, MemoryStrategy, MemoryStrategyParameters};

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
        }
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
