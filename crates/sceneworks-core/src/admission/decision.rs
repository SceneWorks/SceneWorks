use std::collections::BTreeMap;

use gen_core::{MemoryStrategy, MemoryStrategyParameters};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::contracts::JsonObject;
use crate::execution_receipt::ReplayUnavailable;

use super::{
    strategy_rung_key, AdmissionPhase, BudgetDomain, BudgetDomainDto, CandidateFeature,
    EvidenceBasis, ExactReplayPin, FailurePosture, MemoryBudgetSnapshot, RouteAdmissionProfile,
    RouteFailurePolicy,
};

/// Canonical `advanced` key stamped by [`stamp_memory_decision`] (`ADM-5`, `OPT-8`).
pub const MEMORY_STRATEGY_KEY: &str = "memoryStrategy";

/// Input to [`super::AdmissionPipeline::admit_plan`] and [`super::AdmissionPipeline::admit_run`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmissionRequest {
    pub route_id: String,
    pub backend: String,
    pub tier: String,
    pub default_domain: BudgetDomain,
    pub tried_tiers: Vec<String>,
    pub suggestions: Vec<String>,
    pub failure_policy: RouteFailurePolicy,
    /// Optional explicit posture when a discrete-GPU request requires [`BudgetDomain::HostRam`]
    /// and the live snapshot omits that domain (`E2`, `ADM-8`). Populated automatically by
    /// [`Self::with_profile`].
    pub host_ram_probe_unavailable: Option<FailurePosture>,
    pub exact_replay: Option<ExactReplayPin>,
    pub candidates: Vec<CandidateFeature>,
    /// Non-equivalent (`Recipe` / `Diagnostic`) features already excluded during generic registry
    /// discovery (`PAT-2`, `MEM-4`, `DEC-8`).
    pub skipped_non_equivalent: Vec<String>,
    /// When true and `candidates` is empty, return [`AdmissionDecision::NotRouted`] instead of
    /// refusing.
    pub allow_not_routed: bool,
}

impl AdmissionRequest {
    pub fn new(
        route_id: impl Into<String>,
        backend: impl Into<String>,
        tier: impl Into<String>,
        default_domain: BudgetDomain,
        candidates: Vec<CandidateFeature>,
    ) -> Self {
        Self {
            route_id: route_id.into(),
            backend: backend.into(),
            tier: tier.into(),
            default_domain,
            tried_tiers: Vec::new(),
            suggestions: Vec::new(),
            failure_policy: RouteFailurePolicy::legacy_ordinary(),
            host_ram_probe_unavailable: None,
            exact_replay: None,
            candidates,
            skipped_non_equivalent: Vec::new(),
            allow_not_routed: false,
        }
    }

    pub fn with_failure_policy(mut self, policy: RouteFailurePolicy) -> Self {
        self.failure_policy = policy;
        self
    }

    /// Apply a declarative [`RouteAdmissionProfile`] (`ADM-2`, `ADM-8`), binding both the
    /// per-`(backend × evidence basis)` [`RouteFailurePolicy`] and, when the profile separates
    /// discrete device and host domains, its explicit `host_ram_probe_unavailable` posture.
    pub fn with_profile(mut self, profile: &RouteAdmissionProfile) -> Self {
        self.failure_policy = profile.failure_policy.clone();
        self.host_ram_probe_unavailable = profile
            .separates_host_and_device
            .then_some(profile.host_ram_probe_unavailable);
        self
    }

    pub fn with_exact_replay(mut self, pin: ExactReplayPin) -> Self {
        self.exact_replay = Some(pin);
        self
    }

    pub fn with_tried_tiers(mut self, tiers: Vec<String>) -> Self {
        self.tried_tiers = tiers;
        self
    }

    pub fn with_suggestions(mut self, suggestions: Vec<String>) -> Self {
        self.suggestions = suggestions;
        self
    }

    pub fn with_skipped_non_equivalent(mut self, skipped: Vec<String>) -> Self {
        self.skipped_non_equivalent = skipped;
        self
    }

    pub fn baseline_evidence_basis(&self) -> EvidenceBasis {
        self.candidates
            .iter()
            .find(|c| c.is_admission_eligible())
            .map(|c| c.pricing_plan.evidence_basis)
            .unwrap_or(EvidenceBasis::Unknown)
    }
}

/// Phase at which a below-minimum memory warning was produced (`SW-7417`, `E4`, `E5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryWarningPhase {
    Submit,
    Claim,
    Run,
}

impl MemoryWarningPhase {
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Submit => "submit",
            Self::Claim => "claim",
            Self::Run => "run",
        }
    }
}

/// Below-minimum memory warning persisted on the job record outside `payload` (`SW-7417`, `D8`,
/// `E4`, `E5`).
///
/// Emitted when a request's computed minimum exceeds host capacity (at `submit`) or live budget
/// (at `claim` / `run`) on a request that today's admission still runs. Never strips with
/// `payload`, and never changes request identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryWarning {
    pub minimum_bytes: u64,
    pub basis: EvidenceBasis,
    /// Host capacity (at `submit`) or live budget (at `claim` / `run`) compared against
    /// `minimum_bytes`.
    pub budget_bytes: u64,
    pub domain: BudgetDomainDto,
    pub phase: MemoryWarningPhase,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
    pub message: String,
}

impl MemoryWarning {
    /// Construct a formatted below-minimum memory warning (`E5`).
    ///
    /// States that the job may run out of memory; on unified-memory / MLX hosts, also notes that
    /// it may slow the machine before the memory guard stops it.
    #[allow(clippy::too_many_arguments)]
    pub fn below_minimum(
        model: Option<String>,
        tier: Option<String>,
        backend: Option<String>,
        domain: BudgetDomain,
        minimum_bytes: u64,
        basis: EvidenceBasis,
        budget_bytes: u64,
        phase: MemoryWarningPhase,
    ) -> Self {
        let min_gib = minimum_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let budget_gib = budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let budget_label = match phase {
            MemoryWarningPhase::Submit => "capacity",
            MemoryWarningPhase::Claim | MemoryWarningPhase::Run => "available memory",
        };
        let subject = match (model.as_deref(), tier.as_deref()) {
            (Some(m), Some(t)) if !m.is_empty() && !t.is_empty() => format!("{m} ({t})"),
            (Some(m), _) if !m.is_empty() => m.to_owned(),
            _ => "This job".to_owned(),
        };
        let is_mac_unified = domain == BudgetDomain::UnifiedMemory
            || backend
                .as_deref()
                .is_some_and(|b| b.eq_ignore_ascii_case("mlx"));
        let message = if is_mac_unified {
            format!(
                "{subject} needs at least {min_gib:.1} GiB ({}), above this Mac's {budget_label} \
                 of {budget_gib:.1} GiB. It may run out of memory and slow the machine before the \
                 memory guard stops it.",
                basis.as_key(),
            )
        } else {
            format!(
                "{subject} needs at least {min_gib:.1} GiB ({}), above the {budget_label} of \
                 {budget_gib:.1} GiB. It may run out of memory.",
                basis.as_key(),
            )
        };
        Self {
            minimum_bytes,
            basis,
            budget_bytes,
            domain: domain.into(),
            phase,
            backend,
            model,
            tier,
            message,
        }
    }

    pub fn domain_kind(&self) -> BudgetDomain {
        self.domain.into()
    }
}

/// Typed admission refusal (`ADM-4`).
///
/// The human-readable `message` is formatted **once** at construction and carried verbatim through
/// API/worker surfaces.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AdmissionRefusal {
    pub binding_phase: String,
    pub admission_phase: AdmissionPhase,
    pub domain: BudgetDomainDto,
    pub needed_bytes: u64,
    pub available_bytes: u64,
    pub reserve_bytes: u64,
    pub tried_tiers: Vec<String>,
    pub suggestions: Vec<String>,
    pub reason_code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_unavailable: Option<ReplayUnavailable>,
    /// Optional structured minimum-memory refusal identity (`SW-7417`, `E3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<EvidenceBasis>,
}

impl AdmissionRefusal {
    /// Synthesize actionable, domain-aware typed suggestions when a caller did not supply
    /// route-specific suggestions (`ADM-4`, `OPT-8`, `AC1`).
    pub fn default_insufficient_memory_suggestions(
        domain: BudgetDomain,
        tier: &str,
    ) -> Vec<String> {
        let mut suggestions = Vec::new();
        let lower_tier = tier.trim().to_ascii_lowercase();
        let already_smallest_quant = matches!(
            lower_tier.as_str(),
            "q4" | "nvfp4" | "w4a8" | "int4" | "4bit"
        );
        match domain {
            BudgetDomain::DeviceVram | BudgetDomain::UnifiedMemory => {
                if !already_smallest_quant {
                    suggestions.push(
                        "Choose a smaller quantization tier (for example q4 or q8)".to_owned(),
                    );
                }
                suggestions.push(
                    "Lower output resolution, batch size, or frame count/duration".to_owned(),
                );
                suggestions.push("Reduce reference images or control overlays".to_owned());
                suggestions.push(
                    "Close other GPU-heavy apps or wait for cached models to evict".to_owned(),
                );
            }
            BudgetDomain::HostRam => {
                suggestions
                    .push("Close other memory-heavy applications to free host RAM".to_owned());
                suggestions.push(
                    "Lower output resolution, frame count/duration, or batch size".to_owned(),
                );
                if !already_smallest_quant {
                    suggestions.push("Choose a smaller quantization tier".to_owned());
                }
            }
        }
        suggestions
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insufficient_memory(
        route_id: &str,
        tier: &str,
        admission_phase: AdmissionPhase,
        binding_phase: impl Into<String>,
        domain: BudgetDomain,
        needed_bytes: u64,
        available_bytes: u64,
        reserve_bytes: u64,
        tried_tiers: Vec<String>,
        suggestions: Vec<String>,
    ) -> Self {
        let binding_phase = binding_phase.into();
        let suggestions = if suggestions.is_empty() {
            Self::default_insufficient_memory_suggestions(domain, tier)
        } else {
            suggestions
        };
        let message = Self::format_insufficient_message(
            route_id,
            tier,
            admission_phase,
            &binding_phase,
            domain,
            needed_bytes,
            available_bytes,
            reserve_bytes,
            &suggestions,
        );
        Self {
            binding_phase,
            admission_phase,
            domain: domain.into(),
            needed_bytes,
            available_bytes,
            reserve_bytes,
            tried_tiers,
            suggestions,
            reason_code: "insufficient_memory".to_owned(),
            message,
            replay_unavailable: None,
            model: None,
            tier: None,
            backend: None,
            minimum_bytes: None,
            budget_bytes: None,
            basis: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn unpriced_recipe(
        admission_phase: AdmissionPhase,
        binding_phase: impl Into<String>,
        domain: BudgetDomain,
        tried_tiers: Vec<String>,
        suggestions: Vec<String>,
        message: impl Into<String>,
    ) -> Self {
        let suggestions = if suggestions.is_empty() {
            vec!["Use a calibrated model or tier, or disable the unpriced recipe option".to_owned()]
        } else {
            suggestions
        };
        Self {
            binding_phase: binding_phase.into(),
            admission_phase,
            domain: domain.into(),
            needed_bytes: 0,
            available_bytes: 0,
            reserve_bytes: 0,
            tried_tiers,
            suggestions,
            reason_code: "unpriced_recipe".to_owned(),
            message: message.into(),
            replay_unavailable: None,
            model: None,
            tier: None,
            backend: None,
            minimum_bytes: None,
            budget_bytes: None,
            basis: None,
        }
    }

    pub fn probe_unavailable(
        route_id: &str,
        admission_phase: AdmissionPhase,
        domain: BudgetDomain,
        tried_tiers: Vec<String>,
        suggestions: Vec<String>,
        detail: impl Into<String>,
    ) -> Self {
        let detail = detail.into();
        let suggestions = if suggestions.is_empty() {
            vec![format!(
                "Verify {} telemetry is reachable on this host and retry",
                domain.as_key()
            )]
        } else {
            suggestions
        };
        let message = format!(
            "{route_id}: {} admission refused because {} budget probe is unavailable: {detail}",
            admission_phase.as_key(),
            domain.as_key(),
        );
        Self {
            binding_phase: admission_phase.as_key().to_owned(),
            admission_phase,
            domain: domain.into(),
            needed_bytes: 0,
            available_bytes: 0,
            reserve_bytes: 0,
            tried_tiers,
            suggestions,
            reason_code: "budget_probe_unavailable".to_owned(),
            message,
            replay_unavailable: None,
            model: None,
            tier: None,
            backend: None,
            minimum_bytes: None,
            budget_bytes: None,
            basis: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn replay_unavailable(
        route_id: &str,
        admission_phase: AdmissionPhase,
        binding_phase: impl Into<String>,
        domain: BudgetDomain,
        needed_bytes: u64,
        available_bytes: u64,
        reserve_bytes: u64,
        tried_tiers: Vec<String>,
        replay: ReplayUnavailable,
        detail: impl Into<String>,
    ) -> Self {
        let detail = detail.into();
        let message = format!(
            "{route_id}: exact replay unavailable ({} on {}): {detail}",
            replay.reason, replay.field
        );
        Self {
            binding_phase: binding_phase.into(),
            admission_phase,
            domain: domain.into(),
            needed_bytes,
            available_bytes,
            reserve_bytes,
            tried_tiers,
            suggestions: vec![
                "Use Regenerate (fresh generation) instead of Exact Replay so current admission can choose a fitting rung".to_owned(),
            ],
            reason_code: "replay_unavailable".to_owned(),
            message,
            replay_unavailable: Some(replay),
            model: None,
            tier: None,
            backend: None,
            minimum_bytes: None,
            budget_bytes: None,
            basis: None,
        }
    }

    pub fn invalid_plan(
        route_id: &str,
        admission_phase: AdmissionPhase,
        domain: BudgetDomain,
        detail: impl Into<String>,
    ) -> Self {
        let detail = detail.into();
        let message = format!(
            "{route_id}: {} admission failed due to invalid pricing plan: {detail}",
            admission_phase.as_key()
        );
        Self {
            binding_phase: admission_phase.as_key().to_owned(),
            admission_phase,
            domain: domain.into(),
            needed_bytes: 0,
            available_bytes: 0,
            reserve_bytes: 0,
            tried_tiers: Vec::new(),
            suggestions: Vec::new(),
            reason_code: "invalid_pricing_plan".to_owned(),
            message,
            replay_unavailable: None,
            model: None,
            tier: None,
            backend: None,
            minimum_bytes: None,
            budget_bytes: None,
            basis: None,
        }
    }

    pub fn geometry_envelope(
        admission_phase: AdmissionPhase,
        domain: BudgetDomain,
        message: impl Into<String>,
    ) -> Self {
        Self {
            binding_phase: "geometry_envelope".to_owned(),
            admission_phase,
            domain: domain.into(),
            needed_bytes: 0,
            available_bytes: 0,
            reserve_bytes: 0,
            tried_tiers: Vec::new(),
            suggestions: vec![
                "Lower width/height, reduce reference images, or reduce batch size to stay within the model's declared geometry envelope".to_owned(),
            ],
            reason_code: "geometry_envelope_exceeded".to_owned(),
            message: message.into(),
            replay_unavailable: None,
            model: None,
            tier: None,
            backend: None,
            minimum_bytes: None,
            budget_bytes: None,
            basis: None,
        }
    }

    /// Preserve a route-specific user-facing message on a pipeline-produced [`AdmissionRefusal`]
    /// while keeping all structured byte, domain, and phase fields intact (`ADM-4`).
    pub fn with_message(mut self, message: impl Into<String>) -> Self {
        self.message = message.into();
        self
    }

    /// Preserve a route-specific typed reason code on a pipeline-produced [`AdmissionRefusal`].
    pub fn with_reason_code(mut self, reason_code: impl Into<String>) -> Self {
        self.reason_code = reason_code.into();
        self
    }

    /// Attach structured minimum-memory identity (`SW-7417`, `E3`) naming model, tier, backend,
    /// minimum, budget and basis.
    pub fn with_minimum_context(
        mut self,
        model: impl Into<String>,
        tier: impl Into<String>,
        backend: impl Into<String>,
        minimum_bytes: u64,
        budget_bytes: u64,
        basis: EvidenceBasis,
    ) -> Self {
        self.model = Some(model.into());
        self.tier = Some(tier.into());
        self.backend = Some(backend.into());
        self.minimum_bytes = Some(minimum_bytes);
        self.budget_bytes = Some(budget_bytes);
        self.basis = Some(basis);
        self
    }

    #[allow(clippy::too_many_arguments)]
    fn format_insufficient_message(
        route_id: &str,
        tier: &str,
        admission_phase: AdmissionPhase,
        binding_phase: &str,
        domain: BudgetDomain,
        needed_bytes: u64,
        available_bytes: u64,
        reserve_bytes: u64,
        suggestions: &[String],
    ) -> String {
        let needed_gib = needed_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let avail_gib = available_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let reserve_gib = reserve_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let base = format!(
            "{route_id} ({tier}) refused at {} admission in {binding_phase} ({}): needs {needed_bytes} B ({needed_gib:.2} GiB) but only {available_bytes} B ({avail_gib:.2} GiB) is available after {reserve_bytes} B ({reserve_gib:.2} GiB) reserve",
            admission_phase.as_key(),
            domain.as_key(),
        );
        if suggestions.is_empty() {
            base
        } else {
            format!("{base}. Suggestions: {}", suggestions.join("; "))
        }
    }

    pub fn domain_kind(&self) -> BudgetDomain {
        self.domain.into()
    }
}

/// Complete admitted plan carried from `Plan` admission to `Run` admission and verbatim into
/// execution (`E1`, `ADM-1`, `ADM-5`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedPlan {
    pub route_id: String,
    pub backend: String,
    pub phase: AdmissionPhase,
    pub tier: String,
    pub strategy: MemoryStrategy,
    pub parameters: MemoryStrategyParameters,
    pub selected_feature_id: Option<String>,
    pub parameter_summary: String,
    pub evidence_basis: EvidenceBasis,
    pub binding_domain: BudgetDomain,
    pub binding_stage_id: String,
    pub priced_peak_bytes: u64,
    pub domain_peaks: BTreeMap<BudgetDomain, u64>,
    pub budget_snapshot: Option<MemoryBudgetSnapshot>,
    pub unpriced_legacy_admitted: bool,
    pub reselected_at_run: bool,
    pub skipped_non_equivalent: Vec<String>,
    pub plan_digest: String,
    /// Optional computed cell minimum and basis stamped alongside the selected composition (`E5`).
    pub minimum_bytes: Option<u64>,
    pub minimum_basis: Option<EvidenceBasis>,
}

impl AdmittedPlan {
    /// Deterministic SHA-256 fingerprint of the execution-governing plan identity.
    ///
    /// If `Run` admission validates the `Plan`-admitted plan without reselecting, its `plan_digest`
    /// is identical to the `Plan` phase's digest, proving execution receives precisely the
    /// admitted plan.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_plan_digest(
        route_id: &str,
        backend: &str,
        tier: &str,
        strategy: MemoryStrategy,
        parameters: &MemoryStrategyParameters,
        selected_feature_id: Option<&str>,
        evidence_basis: EvidenceBasis,
        domain_peaks: &BTreeMap<BudgetDomain, u64>,
        unpriced_legacy_admitted: bool,
    ) -> String {
        let mut hasher = Sha256::new();
        hasher.update(route_id.as_bytes());
        hasher.update([0]);
        hasher.update(backend.as_bytes());
        hasher.update([0]);
        hasher.update(tier.as_bytes());
        hasher.update([0]);
        hasher.update(strategy_rung_key(strategy).as_bytes());
        hasher.update([0]);
        hasher.update(format!("{parameters:?}").as_bytes());
        hasher.update([0]);
        if let Some(feature_id) = selected_feature_id {
            hasher.update(feature_id.as_bytes());
        }
        hasher.update([0]);
        hasher.update(evidence_basis.as_key().as_bytes());
        hasher.update([0]);
        hasher.update([u8::from(unpriced_legacy_admitted)]);
        for (domain, bytes) in domain_peaks {
            hasher.update(domain.as_key().as_bytes());
            hasher.update(bytes.to_le_bytes());
        }
        crate::hashing::hex(&hasher.finalize())
    }

    pub fn rung_key(&self) -> &'static str {
        strategy_rung_key(self.strategy)
    }

    /// Whether `candidate` represents the exact same execution choice as this admitted plan.
    pub fn matches_candidate(&self, candidate: &CandidateFeature) -> bool {
        candidate.strategy == self.strategy
            && candidate.parameters == self.parameters
            && candidate.feature_id == self.selected_feature_id
    }
}

/// Top-level admission pipeline outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmissionDecision {
    Admit(AdmittedPlan),
    Refuse(AdmissionRefusal),
    NotRouted { route_id: String, reason: String },
}

impl AdmissionDecision {
    pub fn admitted(&self) -> Option<&AdmittedPlan> {
        match self {
            Self::Admit(plan) => Some(plan),
            _ => None,
        }
    }

    pub fn refusal(&self) -> Option<&AdmissionRefusal> {
        match self {
            Self::Refuse(refusal) => Some(refusal),
            _ => None,
        }
    }

    pub fn into_result(self) -> Result<AdmittedPlan, Box<AdmissionRefusal>> {
        match self {
            Self::Admit(plan) => Ok(plan),
            Self::Refuse(refusal) => Err(Box::new(refusal)),
            Self::NotRouted { route_id, reason } => Err(Box::new(AdmissionRefusal::invalid_plan(
                &route_id,
                AdmissionPhase::Plan,
                BudgetDomain::UnifiedMemory,
                reason,
            ))),
        }
    }
}

/// Canonical memory-decision receipt stamper (`ADM-5`, `OPT-8`).
///
/// Writes `advanced.memoryStrategy` as a structured JSON object whose `"rung"` field preserves full
/// compatibility with `sceneworks_options`, `resolved_options::RouteMemoryStrategy`, and
/// `execution_receipt` exact-replay validation.
pub fn stamp_memory_decision(advanced: &mut JsonObject, admitted: &AdmittedPlan) {
    let mut obj = JsonObject::new();
    obj.insert(
        "rung".to_owned(),
        Value::String(admitted.rung_key().to_owned()),
    );
    obj.insert(
        "phase".to_owned(),
        Value::String(admitted.phase.as_key().to_owned()),
    );
    obj.insert(
        "backend".to_owned(),
        Value::String(admitted.backend.clone()),
    );
    obj.insert("tier".to_owned(), Value::String(admitted.tier.clone()));
    obj.insert(
        "evidenceBasis".to_owned(),
        Value::String(admitted.evidence_basis.as_key().to_owned()),
    );
    obj.insert(
        "bindingDomain".to_owned(),
        Value::String(admitted.binding_domain.as_key().to_owned()),
    );
    obj.insert(
        "bindingStage".to_owned(),
        Value::String(admitted.binding_stage_id.clone()),
    );
    obj.insert(
        "pricedPeakBytes".to_owned(),
        json!(admitted.priced_peak_bytes),
    );
    obj.insert(
        "planDigest".to_owned(),
        Value::String(admitted.plan_digest.clone()),
    );
    if let Some(feature_id) = &admitted.selected_feature_id {
        obj.insert(
            "selectedFeatureId".to_owned(),
            Value::String(feature_id.clone()),
        );
    }
    if admitted.reselected_at_run {
        obj.insert("reselectedAtRun".to_owned(), Value::Bool(true));
    }
    if admitted.unpriced_legacy_admitted {
        obj.insert("unpricedLegacyAdmitted".to_owned(), Value::Bool(true));
    }
    if let Some(minimum_bytes) = admitted.minimum_bytes {
        obj.insert("minimumBytes".to_owned(), json!(minimum_bytes));
    }
    if let Some(minimum_basis) = admitted.minimum_basis {
        obj.insert(
            "minimumBasis".to_owned(),
            Value::String(minimum_basis.as_key().to_owned()),
        );
    }
    write_memory_strategy_value(advanced, Value::Object(obj));
}

/// Stamp a route-selected [`MemoryStrategy`] rung into `advanced.memoryStrategy` (or
/// `rawAdapterSettings.memoryStrategy`) through the single canonical stamp writer (`ADM-5`,
/// `OPT-8`).
///
/// Writes the canonical object shape `{ "rung": "<snake_case>", ... }` compatible with
/// `sceneworks_options`, `resolved_options::RouteMemoryStrategy`, [`memory_decision_rung`], and
/// `execution_receipt` exact-replay validation.
pub fn stamp_memory_strategy_rung(
    target: &mut JsonObject,
    strategy: MemoryStrategy,
    backend: &str,
    tier: Option<&str>,
    predicted_peak_bytes: Option<u64>,
) {
    stamp_memory_strategy_rung_with_minimum(
        target,
        strategy,
        backend,
        tier,
        predicted_peak_bytes,
        None,
        None,
    );
}

/// Stamp a route-selected [`MemoryStrategy`] rung together with the computed minimum and evidence
/// basis into `advanced.memoryStrategy` (or `rawAdapterSettings.memoryStrategy`) through the
/// single canonical stamp writer (`ADM-5`, `OPT-8`, `E5`, `SW-7420`).
pub fn stamp_memory_strategy_rung_with_minimum(
    target: &mut JsonObject,
    strategy: MemoryStrategy,
    backend: &str,
    tier: Option<&str>,
    predicted_peak_bytes: Option<u64>,
    minimum_bytes: Option<u64>,
    minimum_basis: Option<EvidenceBasis>,
) {
    let mut obj = JsonObject::new();
    obj.insert(
        "rung".to_owned(),
        Value::String(strategy_rung_key(strategy).to_owned()),
    );
    obj.insert("backend".to_owned(), Value::String(backend.to_owned()));
    if let Some(tier) = tier.map(str::trim).filter(|t| !t.is_empty()) {
        obj.insert("tier".to_owned(), Value::String(tier.to_owned()));
    }
    if let Some(peak) = predicted_peak_bytes {
        obj.insert("pricedPeakBytes".to_owned(), json!(peak));
    }
    if let Some(minimum_bytes) = minimum_bytes {
        obj.insert("minimumBytes".to_owned(), json!(minimum_bytes));
    }
    if let Some(minimum_basis) = minimum_basis {
        obj.insert(
            "minimumBasis".to_owned(),
            Value::String(minimum_basis.as_key().to_owned()),
        );
    }
    write_memory_strategy_value(target, Value::Object(obj));
}

/// Single physical write site for [`MEMORY_STRATEGY_KEY`] (`"memoryStrategy"`) across the entire
/// workspace (`ADM-5`, `OPT-8`).
fn write_memory_strategy_value(target: &mut JsonObject, value: Value) {
    target.insert(MEMORY_STRATEGY_KEY.to_owned(), value);
}

/// Read the canonical `rung` stamped inside a receipt/settings object through the typed
/// [`crate::resolved_options::RouteOptionFacts`] projection (accepting both the canonical object
/// form `{ "rung": "..." }` and legacy string spellings without reading raw `advanced` maps at
/// execution time).
pub fn memory_decision_rung(stamped: &JsonObject) -> Option<String> {
    let mut envelope = JsonObject::new();
    envelope.insert("advanced".to_owned(), Value::Object(stamped.clone()));
    let strategy = match crate::resolved_options::RouteOptionFacts::from_payload_syntax(&envelope)
        .memory_strategy
    {
        crate::resolved_options::RouteField::Valid(strategy) => strategy,
        _ => return None,
    };
    let raw = strategy
        .rung
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    Some(
        super::parse_strategy_rung_key(raw)
            .map(|parsed| strategy_rung_key(parsed).to_owned())
            .unwrap_or_else(|| raw.to_owned()),
    )
}
