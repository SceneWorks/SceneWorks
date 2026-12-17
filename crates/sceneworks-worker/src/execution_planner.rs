//! Request-scoped execution planning (sc-18317, epic 18304 P2).
//!
//! Two decisions live here, both backend-neutral and both pure:
//!
//! 1. **Warm-hit execution-policy switching.** The generator cache is single-resident and keyed by
//!    `generator_cache::LoadIdentity`, which deliberately excludes residency and materialization
//!    policy (sc-18305): changing a policy must not force the same weights to reload. That split left
//!    an obligation this module discharges — a warm hit whose request asks for a *different*
//!    [`ExecutionPolicy`] than the resident generator was loaded under used to be served under the
//!    cold-load policy with nothing but a `tracing::warn`, so no caller could tell a granted switch
//!    from a silently substituted one. [`decide_warm_policy`] turns that into a real, fail-closed
//!    decision, [`WarmPolicyProposal`] carries it to the request-scoped planner that can act on it,
//!    and the planner floors the memory ladder's candidate set so a granted switch actually changes
//!    what runs. `WarmPolicyProposal::requires_staged_residency` is the seam the planner reads.
//!
//! 2. **Typed execution-domain selection.** gen-core carries [`GraphEvalCadence`] / [`FfnChunk`] /
//!    [`CfgBatching`] / [`PrefixKvCacheMode`] on [`GenerationMemory`], declared per provider through
//!    `Capabilities::execution` and refused fail-closed at `Capabilities::validate_request`.
//!    [`select_execution_domains`] chooses values ONLY from what a provider declares, so the worker
//!    can never trip that refusal. The prefix KV cache (epic 25899) is the one domain chosen from the
//!    memory budget: the lane's admission prices it ([`prefix_kv_cache_surcharge_bytes`]) and adds
//!    it rung-for-rung ([`plan_prefix_kv_cache`]): the shed admission picks the rung exactly as it
//!    did before the cache existed, and the cache is taken only when that SAME rung also fits with
//!    it, so the cache never changes which rung a request runs on. `PreparedMemoryExecution::apply_to_request`
//!    merges ladder settings non-destructively while preserving the execution-domain selection.
//!
//! ## Why the warm decision is shaped by memory monotonicity rather than by a cost model
//!
//! gen-core's residency driver (`gen_core::residency`) is already request-scoped: the same loaded
//! generator serves both unstaged and staged requests, evicting and rebuilding its warm component
//! pair when the request's shape differs (`Residency::ensure_warm_locked` drops the pair whenever
//! `pair.streamable != streamable`, and `run_request_scoped` runs text before heavy without
//! overlapping their lifetimes when `stage_residency` is set). A policy switch therefore costs
//! *component* re-materialization inside the loaded generator, never a new generator and never a
//! cache miss — so there is no reload-versus-free tradeoff for this module to price, and inference
//! exposes no transition-cost query for one either (`mlx-gen/src/residency.rs` is a 116-line adapter
//! whose only cost statement is a unit test's allocator-flush count).
//!
//! What a switch does change is the request's PEAK, and admission was proved against the resident
//! generator's loaded shape. Staged residency and deferred materialization only ever LOWER the peak,
//! so honoring a request that asks for *more* of either stays inside the admitted envelope. The
//! reverse — a staged load asked to run fully resident — would execute above what admission proved,
//! so it is served as loaded. That asymmetry, not a cost model, is the decision.
//!
//! ## Why a grant needs TWO signals, and why neither is enough alone
//!
//! `gen_core::Residency::resident(text, heavy)` has no reload loaders (`rebuildable == false`), and
//! any request that asks it to stage or re-materialize returns
//! `Error::Unsupported("resident-only component source cannot stage or rematerialize components …")`.
//! Granting such a switch would fail the job with a capability error part-way through generation, so
//! the switch must be refused before the provider is asked. Two independent things can put an
//! instance in that state, and they need separate questions:
//!
//! - The SOURCE is a single file. [`SourceReopenability`], read off the [`LoadSpec`]. This is the
//!   "single-file interlock" the story names — treat imported checkpoints as stream-ineligible, fail
//!   closed, never assume — and it is deliberately conservative: a prepared pin does NOT lift it,
//!   because at the pinned revision `mlx-gen-sdxl`'s fused-LDM Resident load obtains a valid pin and
//!   then discards it along with any means of using it.
//! - The INSTANCE declares rung 1 unimplemented, or publishes no contract at all. That is
//!   [`StagingAttestation`], read off the loaded generator's own `MemoryProviderContract`.
//!
//! A grant requires both to admit it, and each refusal names its own cause so the event never blames
//! the source for a declaration decision or the reverse.
//!
//! Neither signal is a substitute for the other, and — verified, not assumed — the attestation cannot
//! see the sdxl case: that instance declares rung 1 `Implemented` and passes `validate_selection`. The
//! source proxy is what stops it. `StagingAttestation`'s docs record that gap and name the upstream
//! fix; do not "simplify" this to one signal on the strength of the contract looking authoritative.
//!
//! ## Why a grant is a proposal until the selection confirms it
//!
//! The cache seam knows a switch is safe and performable. It does NOT know whether honoring it changes
//! anything, because per-request staging is not chosen by this policy at all — it is chosen by the
//! memory ladder in [`crate::mlx_fit_gate`], which picks the first fitting candidate in
//! resident → staged → bounded-decode → … order. A policy the ladder never reads cannot move a
//! request, and the first version of this module emitted `rematerialized` from the seam while the
//! request went on to run fully resident.
//!
//! So the grant is threaded into the planner as a request-scoped FLOOR on the candidate set: when a
//! grant asks for more staging than the load chose, only candidates that engage
//! `MemoryStrategy::StagedResidency` are offered to the selector. The selector applies the same budget
//! and margins it always does, so a floored selection that comes back `Selected` has passed exactly
//! the same fit check — monotonicity is preserved by construction rather than asserted. The event is
//! then emitted by [`WarmPolicyProposal::settle_with_selection`] from the outcome the selector
//! actually produced, so `rematerialized` means the selection moved and nothing else.

use gen_core::{
    CfgBatching, CfgBatchingDomain, ExecutionSurface, ExecutionValueDomain, FfnChunk,
    GenerationMemory, GraphEvalCadence, LoadShape, LoadSpec, OffloadPolicy, PrefixKvCacheMode,
    WeightsSource,
};

use crate::generator_cache::ExecutionPolicy;

/// Whether the LOADED generator's own contract declares staged residency implemented.
///
/// A per-instance signal — the contract is built from the spec the generator was actually loaded with
/// — and it catches a provider that declares rung 1 `Missing` or publishes no contract at all. Both
/// absent cases are `NotImplemented`, so it is fail-closed in its own right.
///
/// **What it CANNOT detect, verified against the pinned revision.** Rebuildability is a property of
/// the `gen_core::Residency` the provider CONSTRUCTED, and no published surface reports it. At
/// 717f43b5 exactly one production site builds the non-rebuildable `Residency::resident`:
/// `mlx-gen-sdxl`'s `load_from_ldm_file` under `OffloadPolicy::Resident`, which reads through a
/// perfectly valid file pin and then drops it, installing error-returning loaders. That instance
/// nonetheless reports `staged_residency_availability() == Selectable` from its static descriptor,
/// declares rung 1 `Implemented` through this contract (its builder derives only `load_shape` and
/// rung 4 from the spec), and passes `validate_selection` — rung 1 declares no prerequisite, and
/// `MemoryStrategyPrerequisite` has no variant that could express "this load retained reload
/// loaders". The failure surfaces only inside `generate`, from `Residency::ensure_rebuildable`, as
/// `Error::Unsupported`.
///
/// So this attestation is necessary but NOT sufficient, and it is deliberately not the thing standing
/// between a grant and that crash. [`SourceReopenability`] is, and it is conservative for exactly the
/// shape that triggers it. Closing the gap properly is an upstream change (sdxl declaring rung 1
/// `Missing` for `File` + `Resident`, mirroring what it already does for rung 4, or retaining the pin
/// and using `from_policy_with_resident`); until then the worker must not trust the declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StagingAttestation {
    Implemented,
    NotImplemented,
}

impl StagingAttestation {
    /// Read the attestation off the loaded generator's contract.
    pub(crate) fn of_contract(contract: Option<&gen_core::MemoryProviderContract>) -> Self {
        let implemented = contract
            .and_then(|contract| contract.capability(gen_core::MemoryStrategy::StagedResidency))
            .is_some_and(|capability| {
                matches!(
                    capability.support,
                    gen_core::MemoryStrategySupport::Implemented
                )
            });
        if implemented {
            Self::Implemented
        } else {
            Self::NotImplemented
        }
    }

    pub(crate) fn of_generator(generator: &dyn gen_core::Generator) -> Self {
        Self::of_contract(generator.memory_strategy_contract())
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Implemented => "staging_implemented",
            Self::NotImplemented => "staging_not_implemented",
        }
    }
}

/// Whether the weights behind a resident generator can be re-opened for component
/// re-materialization.
///
/// Derived from the [`LoadSpec`] the generator was loaded from, never from the engine id: one engine
/// serves both a snapshot directory and an imported single file.
///
/// **A single-file base source is classified NOT re-openable even when it carries a valid prepared
/// pin, and that is deliberate rather than an oversight.** A pin proves the FILE can be re-read under
/// a stable identity; it does not prove the PROVIDER retained loaders that would use it. At the pinned
/// revision the one provider that accepts a `WeightsSource::File` base under
/// `OffloadPolicy::Resident` -- `mlx-gen-sdxl`'s fused-LDM path -- obtains exactly such a pin, reads
/// through it once, drops it, and installs `Residency::resident`'s error-returning loaders. Trusting
/// the pin there would hand that instance a staging request and fail the job mid-generation with
/// `Error::Unsupported`, because nothing between here and the tensor code refuses it (see
/// [`StagingAttestation`] for why the contract does not).
///
/// So this is the conservative half of the interlock and the half that actually holds the line: `Dir`
/// re-opens, every `File` does not. It costs a grant on some future single-file provider that does
/// retain its loaders, which is the right way round -- a missed optimization, never a failed render.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SourceReopenability {
    /// A snapshot directory. Every provider that takes one retains reload loaders at the pinned
    /// revision.
    Reopenable,
    /// Any single-file / imported base source, pinned or not. The one provider that loads this shape
    /// resident holds it resident-only and cannot rebuild a component it drops.
    SingleFileNotReopenable,
}

impl SourceReopenability {
    /// Classify the base weights source of `spec`.
    ///
    /// Only `spec.weights` is consulted: it is the component the residency driver stages and
    /// re-materializes. A companion overlay (control, adapter, external text encoder) that happens to
    /// be a bare file does not make the base transformer un-reopenable, and treating it as if it did
    /// would refuse staging for every LoRA request against a snapshot directory.
    pub(crate) fn of_spec(spec: &LoadSpec) -> Self {
        match &spec.weights {
            WeightsSource::Dir(_) => Self::Reopenable,
            // Prepared or not. See the type docs: a pin proves the file re-reads, not that the
            // provider kept a loader to re-read it with, and the one provider taking this shape under
            // Resident does not.
            WeightsSource::File(_) => Self::SingleFileNotReopenable,
        }
    }

    pub(crate) const fn is_reopenable(self) -> bool {
        matches!(self, Self::Reopenable)
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Reopenable => "reopenable",
            Self::SingleFileNotReopenable => "single_file_not_reopenable",
        }
    }
}

/// What the worker decided about a warm hit whose requested policy differs from the loaded one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WarmPolicyDecision {
    /// The requested and loaded policies are identical. No decision, no event.
    Unchanged,
    /// The resident generator keeps running under its loaded policy. The request's own intent is
    /// recorded but not executed.
    ServedAsIs(ServedAsIsReason),
    /// The requested policy is granted: the provider re-materializes components for this request
    /// inside the already-loaded generator. No new generator is constructed and the cache entry is
    /// untouched.
    Rematerialized,
    /// A switch the resident source cannot perform. Refused explicitly and served under the loaded
    /// policy — never sent to the provider, which would answer `Error::Unsupported` mid-generation.
    RefusedSwitch(RefusalReason),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) enum ServedAsIsReason {
    /// Only `gen_core::LoadShapeDeclarationResult` differs. That is a declaration-authority marker,
    /// not an execution shape, so nothing about the run changes.
    DeclarationAuthorityOnly,
    /// The request asks to run less staged / more resident than the load chose. Admission was proved
    /// against the loaded shape and the requested shape peaks above it.
    LoadedPolicyBoundsThePeak,
    /// The LOADED generator's own contract does not implement staged residency, so `Sequential` is
    /// advisory-only for this instance and granting the switch would change nothing it honors. Read
    /// from the instance's `MemoryProviderContract`, not from the engine's static descriptor bit —
    /// see [`StagingAttestation`].
    LoadedContractDoesNotImplementStaging,
    /// The grant survived the decision but the request-scoped ladder had no candidate that engages
    /// staged residency, so honoring it would have changed nothing about the selection.
    NoStagedCandidateForThisRequest,
    /// The ladder's staged candidate did not fit this request's budget, so the baseline selection
    /// stands. Not a refusal: the fit check is the same one every selection passes.
    StagedCandidateDidNotFit,
    /// The grant survived and a staged candidate existed, but the selection it produced is the one the
    /// baseline had already chosen — the request was ALREADY going to stage.
    SelectionAlreadyStaged,
    /// This route assembles its provider request without a request-scoped `GenerationMemory`, so it
    /// has no seam through which a policy switch could take effect.
    RouteHasNoRequestScopedMemory,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RefusalReason {
    /// The resident weights are a bare single-file/imported source. Staging or deferred
    /// materialization would return `Error::Unsupported` from the provider.
    SourceNotReopenable,
    /// The switch tightens ONLY `LoadShape`, and the worker has no seam that executes that axis
    /// per-request.
    ///
    /// `OffloadPolicy` reaches the provider through the memory ladder's `stage_residency` selection,
    /// which is what [`WarmPolicyProposal::requires_staged_residency`] floors. `LoadShape` has no such
    /// request-scoped selector: it is fixed at load time and the ladder has no rung that toggles it. So
    /// granting a load-shape-only switch would report a re-materialization while the deferred half
    /// executed nowhere. Refused with this reason until an execution seam for the axis exists, rather
    /// than reported as a half-performed switch.
    NoExecutionSeamForLoadShapeAlone,
}

impl WarmPolicyDecision {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Unchanged => "unchanged",
            Self::ServedAsIs(_) => "served_as_is",
            Self::Rematerialized => "rematerialized",
            Self::RefusedSwitch(_) => "refused_switch",
        }
    }

    pub(crate) const fn reason(self) -> &'static str {
        match self {
            Self::Unchanged => "policies_match",
            Self::ServedAsIs(ServedAsIsReason::DeclarationAuthorityOnly) => {
                "declaration_authority_only"
            }
            Self::ServedAsIs(ServedAsIsReason::LoadedPolicyBoundsThePeak) => {
                "loaded_policy_bounds_the_peak"
            }
            Self::ServedAsIs(ServedAsIsReason::LoadedContractDoesNotImplementStaging) => {
                "loaded_contract_does_not_implement_staging"
            }
            Self::ServedAsIs(ServedAsIsReason::NoStagedCandidateForThisRequest) => {
                "no_staged_candidate_for_this_request"
            }
            Self::ServedAsIs(ServedAsIsReason::StagedCandidateDidNotFit) => {
                "staged_candidate_did_not_fit"
            }
            Self::ServedAsIs(ServedAsIsReason::SelectionAlreadyStaged) => {
                "selection_already_staged"
            }
            Self::ServedAsIs(ServedAsIsReason::RouteHasNoRequestScopedMemory) => {
                "route_has_no_request_scoped_memory"
            }
            Self::Rematerialized => "components_rematerialized_in_place",
            Self::RefusedSwitch(RefusalReason::SourceNotReopenable) => "source_not_reopenable",
            Self::RefusedSwitch(RefusalReason::NoExecutionSeamForLoadShapeAlone) => {
                "no_execution_seam_for_load_shape_alone"
            }
        }
    }

    /// Whether the request may execute under its own requested policy.
    pub(crate) const fn grants_requested_policy(self) -> bool {
        matches!(self, Self::Rematerialized)
    }
}

/// Rank a policy by how tightly it bounds peak memory. Higher is cheaper at peak.
///
/// `Sequential` releases whole components between phases; `DeferredMaterialization` re-opens
/// transformer blocks instead of holding a bulk resident stack. Both are reductions and they compose,
/// so this sum is an honest partial order for "is the requested shape inside the admitted envelope".
/// It deliberately does not rank the two levers against each other: a sideways trade proves nothing.
const fn peak_containment_rank(policy: ExecutionPolicy) -> u8 {
    let staged = match policy.offload_policy {
        OffloadPolicy::Sequential => 1,
        OffloadPolicy::Resident => 0,
    };
    let deferred = match policy.load_shape {
        LoadShape::DeferredMaterialization => 1,
        LoadShape::EagerMaterialization => 0,
    };
    staged + deferred
}

/// Whether two policies differ in anything the provider actually executes.
///
/// `load_shape_declaration_result` is excluded on purpose: it records who decided the shape, not what
/// runs.
fn differs_in_execution(loaded: ExecutionPolicy, requested: ExecutionPolicy) -> bool {
    loaded.offload_policy != requested.offload_policy || loaded.load_shape != requested.load_shape
}

/// Decide what a warm hit does with a requested policy that differs from the loaded one.
///
/// A `Rematerialized` result here is a PROPOSAL, not a fact: it says the switch is safe and the
/// instance can perform it. Only the request-scoped selection can confirm that honoring it actually
/// changes what runs, which is why the event is emitted by
/// [`WarmPolicyProposal::settle`] and not here. Pure.
///
/// Both `reopenability` (a property of the SOURCE) and `attestation` (a property of the loaded
/// INSTANCE) must admit the switch. They answer different questions and either one alone is
/// insufficient — see the doc comments on both types.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn decide_warm_policy(
    loaded: ExecutionPolicy,
    requested: ExecutionPolicy,
    reopenability: SourceReopenability,
    attestation: StagingAttestation,
) -> WarmPolicyDecision {
    if loaded == requested {
        return WarmPolicyDecision::Unchanged;
    }
    if !differs_in_execution(loaded, requested) {
        return WarmPolicyDecision::ServedAsIs(ServedAsIsReason::DeclarationAuthorityOnly);
    }
    if peak_containment_rank(requested) <= peak_containment_rank(loaded) {
        return WarmPolicyDecision::ServedAsIs(ServedAsIsReason::LoadedPolicyBoundsThePeak);
    }
    // From here the request asks for a strictly tighter shape than the load chose, which is inside
    // the admitted envelope.
    //
    // First: is there a seam that EXECUTES the tightening it asks for? Only the `OffloadPolicy` half
    // has one (the ladder's staged-residency selection). A switch that tightens `LoadShape` alone has
    // nowhere to take effect, so granting it would report a re-materialization that never happened.
    if requested.offload_policy == loaded.offload_policy {
        return WarmPolicyDecision::RefusedSwitch(RefusalReason::NoExecutionSeamForLoadShapeAlone);
    }
    // Then: can the resident instance deliver it? Answered before the provider is asked rather than by
    // letting the provider refuse mid-generation.
    if !reopenability.is_reopenable() {
        return WarmPolicyDecision::RefusedSwitch(RefusalReason::SourceNotReopenable);
    }
    if attestation == StagingAttestation::NotImplemented {
        // The source can reopen but THIS instance's contract cannot stage — the sdxl-loaded-Resident
        // shape. Reporting it as a source refusal would blame the wrong thing, so it is a truthful
        // served-as-is and the grant dies here.
        return WarmPolicyDecision::ServedAsIs(
            ServedAsIsReason::LoadedContractDoesNotImplementStaging,
        );
    }
    WarmPolicyDecision::Rematerialized
}

/// A warm-hit policy decision travelling from the cache seam to the request-scoped planner that can
/// act on it.
///
/// This type exists because a grant is only half a fact at the cache seam. The seam knows the switch
/// is SAFE (monotone at peak) and PERFORMABLE (source re-openable, instance attests staging); it does
/// not know whether honoring it changes anything, because per-request staging is chosen by the memory
/// ladder from the candidate set, not by this policy. Emitting `rematerialized` at the seam therefore
/// claimed a re-materialization that the ladder might never perform.
///
/// So the seam produces a proposal and the consumer settles it exactly once:
///
/// - [`Self::settle_with_selection`] — the MLX request planner, which floored the candidate set with
///   the grant and can say whether the selection actually moved.
/// - [`Self::decline`] — a route with no request-scoped `GenerationMemory` seam, which downgrades a
///   grant to a truthful served-as-is rather than reporting a switch it cannot perform.
///
/// Marked `#[must_use]` so a consumer that neither settles nor declines is a compiler warning rather
/// than a silently dropped observation.
#[must_use = "a warm-policy proposal must be settled or declined, or the decision goes unreported"]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) struct WarmPolicyProposal {
    engine_id: &'static str,
    decision: WarmPolicyDecision,
    loaded: ExecutionPolicy,
    requested: ExecutionPolicy,
    reopenability: SourceReopenability,
    attestation: StagingAttestation,
    /// Whether settling this copy emits the event.
    ///
    /// A multi-item job evaluates one request per image and every one of them must be floored by the
    /// grant — the decision is about the resident generator, so it holds for the whole job. But the
    /// EVENT describes one cache access, so only the first copy reports. Separating the two is what
    /// lets `WarmPolicyOnce` silence the duplicates without also silencing the optimization.
    report: bool,
}

/// One-shot holder for a multi-item job's warm-policy proposal.
///
/// A job renders N images by calling the request planner once per seed or pose, and the proposal is
/// `Copy`, so a naive lane settles it N times and emits N identical events for ONE warm hit. The
/// decision is a property of the cache access, not of the item, so it must be settled exactly once.
///
/// [`Self::take`] yields the same decision to EVERY item — a grant floors the ladder for the whole job,
/// because it is a fact about the resident generator rather than about one image — but only the first
/// copy reports. Rationing the decision itself would have been the wrong fix: items 2..N would have
/// silently lost the staging the request asked for and run at the higher peak the switch existed to
/// avoid.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) struct WarmPolicyOnce {
    engine_id: &'static str,
    /// The reporting copy, until it is handed out.
    proposal: Option<WarmPolicyProposal>,
    /// The silent copy handed to every later item.
    silenced: Option<WarmPolicyProposal>,
}

impl WarmPolicyOnce {
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn new(proposal: WarmPolicyProposal) -> Self {
        Self {
            engine_id: proposal.engine_id,
            proposal: Some(proposal),
            silenced: None,
        }
    }

    /// The decision, reporting on the first call and silent on every call after it.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn take(&mut self) -> WarmPolicyProposal {
        match self.proposal.take() {
            Some(proposal) => {
                // Keep the decision for later items; drop only its right to log again.
                self.silenced = Some(proposal.silenced());
                proposal
            }
            None => self
                .silenced
                .unwrap_or_else(|| WarmPolicyProposal::inert(self.engine_id).silenced()),
        }
    }
}

/// What the request-scoped selection did with a granted proposal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) enum GrantOutcome {
    /// The grant changed the selection: the request now engages staged residency where the baseline
    /// candidate set would have run it resident. This is the only outcome that reports
    /// `rematerialized`.
    SelectionMovedToStaged,
    /// No candidate in this request's ladder engages staged residency.
    NoStagedCandidate,
    /// A staged candidate existed but did not fit the budget, so the baseline selection stands.
    StagedCandidateDidNotFit,
    /// The baseline selection already engaged staged residency, so the floor was a no-op — the request
    /// was going to stage anyway.
    AlreadyStaged,
}

impl WarmPolicyProposal {
    /// The proposal for one warm (or cold) access.
    pub(crate) fn new(
        engine_id: &'static str,
        decision: WarmPolicyDecision,
        loaded: ExecutionPolicy,
        requested: ExecutionPolicy,
        reopenability: SourceReopenability,
        attestation: StagingAttestation,
    ) -> Self {
        Self {
            engine_id,
            decision,
            loaded,
            requested,
            reopenability,
            attestation,
            report: true,
        }
    }

    /// The same decision, settling silently. See the `report` field.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    fn silenced(self) -> Self {
        Self {
            report: false,
            ..self
        }
    }

    /// A proposal with nothing to decide, for a route or test seam whose execution policy never
    /// varies from the loaded one. Settling it is silent.
    #[cfg_attr(not(native_lane), allow(dead_code))]
    pub(crate) fn inert(engine_id: &'static str) -> Self {
        let policy = ExecutionPolicy {
            offload_policy: OffloadPolicy::Resident,
            load_shape: LoadShape::EagerMaterialization,
            load_shape_declaration_result: gen_core::LoadShapeDeclarationResult::NotEvaluated,
        };
        Self::new(
            engine_id,
            WarmPolicyDecision::Unchanged,
            policy,
            policy,
            SourceReopenability::Reopenable,
            StagingAttestation::Implemented,
        )
    }

    /// The policy this request executes under. For a granted proposal this is the tighter requested
    /// policy; otherwise the loaded one.
    ///
    /// This is an EXECUTION intent, never an admission input: admission reads the separate
    /// `loaded_policy` slot the cache seam passes alongside this proposal, because that names the shape
    /// the resident weights are actually in.
    #[cfg(test)]
    pub(crate) fn effective_policy(self) -> ExecutionPolicy {
        if self.decision.grants_requested_policy() {
            self.requested
        } else {
            self.loaded
        }
    }

    /// Whether the request-scoped ladder must be floored to candidates that engage staged residency.
    ///
    /// Equivalent to "this proposal was granted": [`decide_warm_policy`] refuses a switch that does not
    /// move the `OffloadPolicy` axis (`NoExecutionSeamForLoadShapeAlone`), precisely because the floor
    /// is the only seam a grant executes through. The policy comparison is kept as a debug assertion so
    /// the two cannot drift apart silently.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn requires_staged_residency(self) -> bool {
        let granted = self.decision.grants_requested_policy();
        debug_assert!(
            !granted
                || (self.requested.offload_policy == OffloadPolicy::Sequential
                    && self.loaded.offload_policy == OffloadPolicy::Resident),
            "a granted proposal must move the staging axis: {self:?}"
        );
        granted
    }

    /// Settle a proposal against what the request-scoped selection actually did.
    ///
    /// `outcome` is ignored for a non-granted proposal: its decision was already final at the seam.
    #[cfg_attr(not(native_lane), allow(dead_code))]
    pub(crate) fn settle_with_selection(self, outcome: GrantOutcome) {
        let decision = if self.decision.grants_requested_policy() {
            match outcome {
                GrantOutcome::SelectionMovedToStaged => WarmPolicyDecision::Rematerialized,
                GrantOutcome::NoStagedCandidate => WarmPolicyDecision::ServedAsIs(
                    ServedAsIsReason::NoStagedCandidateForThisRequest,
                ),
                GrantOutcome::StagedCandidateDidNotFit => {
                    WarmPolicyDecision::ServedAsIs(ServedAsIsReason::StagedCandidateDidNotFit)
                }
                GrantOutcome::AlreadyStaged => {
                    WarmPolicyDecision::ServedAsIs(ServedAsIsReason::SelectionAlreadyStaged)
                }
            }
        } else {
            self.decision
        };
        self.log(decision);
    }

    /// Settle a proposal on a route that has no request-scoped memory seam to honor it through.
    pub(crate) fn decline(self, reason: ServedAsIsReason) {
        let decision = if self.decision.grants_requested_policy() {
            WarmPolicyDecision::ServedAsIs(reason)
        } else {
            self.decision
        };
        self.log(decision);
    }

    fn log(self, decision: WarmPolicyDecision) {
        if !self.report {
            return;
        }
        log_warm_policy_decision(
            self.engine_id,
            decision,
            self.loaded,
            self.requested,
            self.reopenability,
            self.attestation,
        );
    }

    #[cfg(test)]
    pub(crate) fn decision(self) -> WarmPolicyDecision {
        self.decision
    }

    #[cfg(test)]
    pub(crate) fn reports(self) -> bool {
        self.report
    }
}

/// Emit the single documented warm-policy decision event (`docs/observability.md`).
///
/// Private: every caller goes through [`WarmPolicyProposal::settle_with_selection`] or
/// [`WarmPolicyProposal::decline`], so a `rematerialized` event cannot be emitted without a selection
/// that actually moved. `Unchanged` is silent — the overwhelmingly common warm hit must not log once
/// per request.
fn log_warm_policy_decision(
    engine_id: &str,
    decision: WarmPolicyDecision,
    loaded: ExecutionPolicy,
    requested: ExecutionPolicy,
    reopenability: SourceReopenability,
    attestation: StagingAttestation,
) {
    if matches!(decision, WarmPolicyDecision::Unchanged) {
        return;
    }
    // A refusal is the only outcome an operator may need to act on — an imported checkpoint that can
    // never receive the memory ladder. Granted and bounded outcomes are routine planning.
    if matches!(decision, WarmPolicyDecision::RefusedSwitch(_)) {
        tracing::warn!(
            event = "generator_cache_warm_policy_decision",
            engine = engine_id,
            decision = decision.label(),
            reason = decision.reason(),
            source = reopenability.label(),
            staging = attestation.label(),
            loadedOffloadPolicy = ?loaded.offload_policy,
            loadedLoadShape = ?loaded.load_shape,
            loadedLoadShapeDeclarationResult = ?loaded.load_shape_declaration_result,
            requestedOffloadPolicy = ?requested.offload_policy,
            requestedLoadShape = ?requested.load_shape,
            requestedLoadShapeDeclarationResult = ?requested.load_shape_declaration_result,
            "refused a warm execution-policy switch the resident source cannot perform"
        );
    } else {
        tracing::info!(
            event = "generator_cache_warm_policy_decision",
            engine = engine_id,
            decision = decision.label(),
            reason = decision.reason(),
            source = reopenability.label(),
            staging = attestation.label(),
            loadedOffloadPolicy = ?loaded.offload_policy,
            loadedLoadShape = ?loaded.load_shape,
            loadedLoadShapeDeclarationResult = ?loaded.load_shape_declaration_result,
            requestedOffloadPolicy = ?requested.offload_policy,
            requestedLoadShape = ?requested.load_shape,
            requestedLoadShapeDeclarationResult = ?requested.load_shape_declaration_result,
            "decided a warm execution-policy switch"
        );
    }
}

/// The typed execution-domain values one request selects. Every field is `None` unless a provider's
/// own declaration pins exactly one legal value — or, for the prefix KV cache, unless the memory
/// admission priced the cache and admitted the request at the cached demand
/// ([`plan_prefix_kv_cache`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExecutionDomainSelection {
    pub(crate) graph_eval_cadence: Option<GraphEvalCadence>,
    pub(crate) ffn_chunk: Option<FfnChunk>,
    pub(crate) cfg_batching: Option<CfgBatching>,
    /// The fourth domain (epic 25899): `Some(Cached)` ONLY when the request's memory admission
    /// priced the provider's cache surcharge and admitted the request with it
    /// ([`PrefixKvCachePlan`]). Never chosen from the declaration alone — a provider that declares
    /// `Cached` still runs prefill unless something paid for the cache — and never `Some(Prefill)`
    /// either, because the unset field already IS the prefill path (`PrefixKvCacheMode`'s docs), so
    /// writing it would only manufacture a memory block that changes nothing.
    pub(crate) prefix_kv_cache: Option<PrefixKvCacheMode>,
}

impl ExecutionDomainSelection {
    pub(crate) const fn is_empty(&self) -> bool {
        self.graph_eval_cadence.is_none()
            && self.ffn_chunk.is_none()
            && self.cfg_batching.is_none()
            && self.prefix_kv_cache.is_none()
    }

    /// Write the selection onto a request's memory block. A field left `None` is untouched, so a value
    /// some other layer already chose is never replaced with "unset".
    pub(crate) fn apply(self, memory: &mut GenerationMemory) {
        if let Some(cadence) = self.graph_eval_cadence {
            memory.graph_eval_cadence = Some(cadence);
        }
        if let Some(chunk) = self.ffn_chunk {
            memory.ffn_chunk = Some(chunk);
        }
        if let Some(mode) = self.cfg_batching {
            memory.cfg_batching = Some(mode);
        }
        if let Some(mode) = self.prefix_kv_cache {
            memory.prefix_kv_cache = Some(mode);
        }
    }
}

/// The single legal value of a numeric domain, or `None` when the domain is unsupported or leaves a
/// choice open.
///
/// `ExecutionValueDomain::AtLeast` is an open half-line: every value in it is *declared*, but nothing
/// in it is *measured*, and both a wider graph-evaluation cadence and a larger FFN chunk trade peak
/// memory for speed. The memory corpus carries no cadence or chunk axis at all — neither
/// `docs/generated/memory-calibration-evidence.json` nor the manifest `calibrations[].parameters`
/// blocks it derives from name one, and `mlx_fit_gate::parse_evidence_parameters` rejects any
/// parameter key outside the five ladder knobs — so there is no admitted grid point to pick and the
/// honest selection is the provider's own default, `None`. A multi-member `Candidates` list is the
/// same situation with a finite grid.
///
/// A `Candidates` list with exactly one member is different: it IS the grid, it has one point, and
/// selecting it is what the provider would have done itself.
fn single_declared_value(domain: &ExecutionValueDomain) -> Option<u32> {
    match domain {
        ExecutionValueDomain::Candidates(candidates) if candidates.len() == 1 => {
            candidates.first().copied()
        }
        ExecutionValueDomain::Unsupported
        | ExecutionValueDomain::AtLeast(_)
        | ExecutionValueDomain::Candidates(_) => None,
    }
}

/// Select typed execution-domain values for one request from what the provider declares.
///
/// Fail-closed by construction: every returned value satisfies `domain.accepts(..)`, so
/// `Capabilities::validate_request` — which refuses an undeclared or out-of-domain selection with
/// `Error::Unsupported` — can never fire on a plan this function produced. An undeclared or unmeasured
/// domain yields `None`, which every provider resolves to its own historical constant, so a request
/// that selects nothing renders byte-for-byte as it did before sc-18317.
///
/// The prefix KV cache is never selected HERE: its choice turns on the request's memory budget,
/// which a declaration cannot see. [`plan_request_execution_domains`] takes it from the admission
/// ([`PrefixKvCachePlan`]) instead.
pub(crate) fn select_execution_domains(surface: &ExecutionSurface) -> ExecutionDomainSelection {
    ExecutionDomainSelection {
        graph_eval_cadence: single_declared_value(&surface.graph_eval_cadence_blocks)
            .and_then(|blocks| GraphEvalCadence::new(blocks).ok()),
        ffn_chunk: single_declared_value(&surface.ffn_chunk_rows)
            .and_then(|rows| FfnChunk::new(rows).ok()),
        cfg_batching: match &surface.cfg_batching {
            CfgBatchingDomain::Modes(modes) if modes.len() == 1 => modes.first().copied(),
            CfgBatchingDomain::Unsupported | CfgBatchingDomain::Modes(_) => None,
        },
        prefix_kv_cache: None,
    }
}

/// Plan the typed execution domains onto one already-assembled provider request.
///
/// Called from `memory_strategy::generate_with_scope`, the one seam every image/video generation on
/// either backend passes through. Deliberately a no-op when `request.memory` is `None`: an absent
/// memory block already means "every request-scoped knob is the provider's own default", which is
/// exactly what an unset domain means, so manufacturing a block to carry a value equal to the default
/// would change the `memory.is_some()` signal a provider may read as "the caller opted into
/// request-scoped adaptation" while changing nothing about the render.
///
/// The prefix-KV-cache field is READ here rather than chosen: the memory admission writes
/// `Some(Cached)` onto the block it hands the lane only when it admitted the cached demand
/// ([`plan_prefix_kv_cache`]), and `PreparedMemoryExecution::apply_to_request` merges ladder controls
/// non-destructively so caller execution domains stay intact. A value the provider's declaration
/// does not accept is DROPPED (the request runs prefill, which holds less than the admitted cached
/// demand) rather than forwarded into the provider's refusal — the same fail-closed-to-default rule
/// as every other domain here.
pub(crate) fn plan_request_execution_domains(
    generator: &dyn gen_core::Generator,
    request: &mut gen_core::GenerationRequest,
) -> ExecutionDomainSelection {
    let Some(memory) = request.memory.as_mut() else {
        return ExecutionDomainSelection::default();
    };
    let surface = &generator.descriptor().capabilities.execution;
    let mut selection = select_execution_domains(surface);
    selection.prefix_kv_cache = match memory.prefix_kv_cache {
        Some(mode) if surface.prefix_kv_cache.accepts(mode) => Some(mode),
        Some(mode) => {
            tracing::warn!(
                event = "prefix_kv_cache_selection_dropped",
                engine = generator.descriptor().id,
                selected = mode.label(),
                domain = %surface.prefix_kv_cache.describe(),
                "dropped a prefix-KV-cache selection the provider does not declare; running prefill"
            );
            memory.prefix_kv_cache = None;
            None
        }
        None => None,
    };
    selection.apply(memory);
    selection
}

/// What one request's memory admission decided about the provider's prefix KV cache (epic 25899).
///
/// `priced_bytes` is the provider's own surcharge for this request — its pricing function over the
/// request's geometry, reference count and prompt branches — and `mode` is the path the admission
/// selected with it: [`PrefixKvCacheMode::Cached`] when the rung the shed admission chose also fits
/// at the cached demand (`shed + priced_bytes`), [`PrefixKvCacheMode::Prefill`] when it fits only
/// shed. Recorded beside what the render REPORTS it ran, which may differ: the engine sheds a
/// cached selection whose real prefix exceeds the priced bound (`PrefixKvCacheReport::overflow`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) struct PrefixKvCachePlan {
    pub(crate) mode: PrefixKvCacheMode,
    pub(crate) priced_bytes: u64,
}

impl PrefixKvCachePlan {
    /// The demand the admitted candidate was graded at on top of its shed peak: the surcharge for a
    /// cached selection, nothing for a shed one. This is what a lane adds to the
    /// `MemoryRunContext::predicted_peak_bytes` it hands the provider, so the context states the
    /// demand the admission actually approved.
    #[cfg_attr(not(native_lane), allow(dead_code))]
    pub(crate) const fn admitted_surcharge_bytes(self) -> u64 {
        match self.mode {
            PrefixKvCacheMode::Cached => self.priced_bytes,
            PrefixKvCacheMode::Prefill => 0,
        }
    }

    /// Write an admitted cached selection onto the memory block the lane hands the provider. A shed
    /// selection writes nothing: the unset field is the prefill path.
    #[cfg_attr(not(native_lane), allow(dead_code))]
    pub(crate) fn write_onto(self, memory: &mut GenerationMemory) {
        if self.mode.is_cached() {
            memory.prefix_kv_cache = Some(PrefixKvCacheMode::Cached);
        }
    }
}

/// Add the prefix KV cache to an admitted memory rung, rung-for-rung (epic 25899).
///
/// The cache must never change WHICH rung a request runs on: a lower rung (MLX bounded decode, a
/// numerically different tiled decode; Candle staged residency, per-request reloads) changes the
/// request's output path, and the cache is a speed-up, not a reason to take one. So the lane runs its
/// ladder exactly as it did before the cache existed and hands that result in as `shed`; this
/// function then asks `cached_on_the_same_rung(&shed, priced_bytes)` whether the SAME rung — same
/// tier, residency and decode policy — also fits with `priced_bytes` added to its peak, under the
/// same budget, margins and reserve charge the ladder applies. `admitted` says whether a ladder
/// result admits the request.
///
/// * the shed rung also fits cached → `(cached result, Some(Cached))`;
/// * it fits only shed → `(shed, Some(Prefill))` — the same rung, admitted, NOT refused;
/// * the shed ladder refuses → `(shed, None)`: refused exactly as before the cache existed (a
///   surcharge only ever raises demand, so there is nothing to try).
///
/// `surcharge = None` (a provider with no cache, or no pricing function for it) returns the shed
/// result untouched and reports no plan.
///
/// On a ladder that IS a plain budget comparison the three outcomes are
/// `PrefixKvCacheMode::select`'s (`plan_prefix_kv_cache_agrees_with_gen_core_select_on_a_plain_budget`);
/// `select` itself is not called per candidate because it compares raw bytes with
/// `MemoryBudget::fits`, which knows nothing of the per-candidate estimate margins and reserve
/// charge the selector applies.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn plan_prefix_kv_cache<T>(
    surcharge_bytes: Option<u64>,
    shed: T,
    admitted: impl Fn(&T) -> bool,
    cached_on_the_same_rung: impl FnOnce(&T, u64) -> Option<T>,
) -> (T, Option<PrefixKvCachePlan>) {
    let Some(priced_bytes) = surcharge_bytes else {
        return (shed, None);
    };
    if !admitted(&shed) {
        return (shed, None);
    }
    match cached_on_the_same_rung(&shed, priced_bytes) {
        Some(cached) => (
            cached,
            Some(PrefixKvCachePlan {
                mode: PrefixKvCacheMode::Cached,
                priced_bytes,
            }),
        ),
        None => (
            shed,
            Some(PrefixKvCachePlan {
                mode: PrefixKvCacheMode::Prefill,
                priced_bytes,
            }),
        ),
    }
}

/// The surcharge one request's prefix KV cache is priced at, from the LINKED provider's own pricing
/// function — or `None` for every provider that has no cache, which leaves its admission untouched.
///
/// `tier_quant` is the tier being LOADED (the admission's `MemoryNumericTier::quant`): on MLX the
/// packed tiers compute in f32, so their cache is twice the bf16 tier's. On Candle the width follows
/// the build's production device, not the tier (`candle-gen-qwen-image-2-1`'s
/// `prefix_kv_cache_demand_bytes`). `negative_branch` is a non-empty negative prompt under a CFG
/// scale above 1.0 — the request evaluates a second prompt branch, which keeps its own cache.
///
/// Gated on the provider's declaration as well as its id, so a provider that stops declaring
/// `Cached` stops being priced for it.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn prefix_kv_cache_surcharge_bytes(
    engine_id: &str,
    surface: &ExecutionSurface,
    tier_quant: Option<gen_core::Quant>,
    width: u32,
    height: u32,
    reference_count: u32,
    negative_branch: bool,
) -> Option<u64> {
    if !sceneworks_core::jobs_store::is_qwen_image_2_1_model(engine_id)
        || !surface.prefix_kv_cache.accepts(PrefixKvCacheMode::Cached)
    {
        return None;
    }
    crate::inference_runtime::qwen_image_2_1_prefix_kv_cache_demand_bytes(
        tier_quant,
        width,
        height,
        reference_count,
        negative_branch,
    )
}

/// Whether a request evaluates the true-CFG NEGATIVE prompt branch, the input the prefix-KV-cache
/// pricing doubles on: a non-empty negative prompt AND a CFG scale (true-CFG or guidance) above
/// 1.0. Either alone runs one branch.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn evaluates_negative_branch(
    negative_prompt: &str,
    true_cfg: Option<f32>,
    guidance: Option<f32>,
) -> bool {
    !negative_prompt.trim().is_empty() && true_cfg.or(guidance).is_some_and(|scale| scale > 1.0)
}

/// The job-record shape of one render's prefix-KV-cache outcome (`docs/observability.md`): what
/// the admission SELECTED and priced, and what the render REPORTS it ran. Keys are camelCase JSON
/// for the asset provenance and the job result.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn prefix_kv_cache_record(
    plan: Option<PrefixKvCachePlan>,
    report: Option<&gen_core::PrefixKvCacheReport>,
) -> Option<serde_json::Value> {
    if plan.is_none() && report.is_none() {
        return None;
    }
    Some(serde_json::json!({
        "selected": plan.map(|plan| plan.mode.label()),
        "pricedBytes": plan.map(|plan| plan.priced_bytes),
        "path": report.map(|report| report.path.label()),
        "cacheBytes": report.map(|report| report.cache_bytes),
        "overflow": report.and_then(|report| report.overflow).map(|overflow| serde_json::json!({
            "actualBytes": overflow.actual_bytes,
            "pricedBytes": overflow.priced_bytes,
        })),
    }))
}

/// Source-derived transient working-buffer bytes for Perturbed-Attention Guidance (SW-7180).
///
/// Active PAG runs a sequential perturbed-attention DiT forward on the same prompt conditioning
/// (reusing any prefix KV cache read-only) during steps inside `[start, stop)`. While active
/// (`scale > 0.0` and `active_steps(steps) > 0`), the extra live working set during denoise
/// consists of:
/// 1. Retained conditional velocity + PAG combine scratch (`v_cond`, `v_pert`, `v_cond - v_pert`)
///    over `ceil(width / 16) * ceil(height / 16)` patch tokens at 128 latent channels × f32 width
///    (`3 * 128 * 4` bytes/token), plus
/// 2. Perturbed self-attention target-V slice/concat working buffers (`2 * 4096 * 4` bytes/token,
///    upper-bounded across the 3072..4096 hidden widths of the six PAG-capable families).
///
/// When `pag` is `None`, `scale <= 0.0`, or `active_steps(steps) == 0`, returns strictly `0` so
/// every non-PAG request, static memory-matrix cell, and calibration anchor is unchanged.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn pag_workspace_bytes(
    width: u32,
    height: u32,
    batch: u32,
    steps: u32,
    capability: Option<&gen_core::PagCapability>,
    pag: Option<&gen_core::PagConfig>,
) -> u64 {
    pag_workspace_bytes_for_prefix(width, height, batch, steps, steps, capability, pag)
}

/// Price the same buffers when denoise executes only a prefix of the resolved schedule.
pub(crate) fn pag_workspace_bytes_for_prefix(
    width: u32,
    height: u32,
    batch: u32,
    executed_steps: u32,
    schedule_steps: u32,
    capability: Option<&gen_core::PagCapability>,
    pag: Option<&gen_core::PagConfig>,
) -> u64 {
    let Some(pag) = pag else {
        return 0;
    };
    if !pag.scale.is_finite() || pag.scale <= 0.0 || executed_steps == 0 {
        return 0;
    }
    let resolved = match capability {
        Some(cap) => match cap.resolve(Some(pag)) {
            Ok(resolved) => resolved,
            Err(_) => return 0,
        },
        None => {
            if pag.validate().is_err() {
                return 0;
            }
            let layers = match &pag.layers {
                Some(layers) if layers.is_empty() => return 0,
                Some(layers) => layers.clone(),
                None => vec![0],
            };
            gen_core::PagResolved {
                scale: pag.scale,
                adaptive_scale: pag.adaptive_scale.unwrap_or(0.0),
                layers,
                start: pag.start.unwrap_or(0.0),
                stop: pag.stop.unwrap_or(1.0),
            }
        }
    };
    if resolved.active_steps_for_prefix(executed_steps, schedule_steps) == 0 {
        return 0;
    }
    let tokens =
        u64::from(width.max(1).div_ceil(16)).saturating_mul(u64::from(height.max(1).div_ceil(16)));
    let batch = u64::from(batch.max(1));
    const VELOCITY_COMBINE_BYTES_PER_TOKEN: u64 = 3 * 128 * 4;
    const PERTURBED_ATTN_V_BYTES_PER_TOKEN: u64 = 2 * 4096 * 4;
    batch
        .saturating_mul(tokens)
        .saturating_mul(VELOCITY_COMBINE_BYTES_PER_TOKEN + PERTURBED_ATTN_V_BYTES_PER_TOKEN)
}

/// Computes the maximum PAG workspace across a base pass and an optional hires-fix refinement pass.
///
/// Both passes receive the same PAG configuration, and a narrow `[start, stop)` window may intersect
/// the base step grid without intersecting a shorter refinement step grid (or vice versa). Taking
/// the maximum across the executed passes guarantees admission never underprices PAG workspace when
/// PAG executes in only one of the two passes.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn hires_pag_workspace_bytes(
    base_width: u32,
    base_height: u32,
    base_steps: u32,
    hires: Option<(u32, u32, u32)>,
    batch: u32,
    capability: Option<&gen_core::PagCapability>,
    pag: Option<&gen_core::PagConfig>,
) -> u64 {
    let base = pag_workspace_bytes(base_width, base_height, batch, base_steps, capability, pag);
    match hires {
        Some((hires_width, hires_height, hires_steps)) => base.max(pag_workspace_bytes(
            hires_width,
            hires_height,
            batch,
            hires_steps,
            capability,
            pag,
        )),
        None => base,
    }
}

/// The NAG bytes an image request adds above its route's NAG-off peak, priced BEFORE the provider
/// is loaded (SW-7523).
///
/// Every image lane admits and reserves its memory before the generator exists, so the loaded
/// provider's own [`gen_core::Generator::request_nag_workspace_bytes`] is unavailable here. This is
/// the one image path that falls back to the engine's shared default,
/// [`gen_core::nag_request_workspace_bytes`], evaluated against the route's DECLARED
/// [`gen_core::NagCapability`] (the registry entry's `nag`, projected from the provider's own
/// capability export; see [`declared_nag_workspace_bytes`]). The result is added exactly once to
/// the NAG-off request workspace the lane admits (`pag_workspace_bytes` and its siblings). Missing
/// or invalid geometry, or a capability the shared policy refuses, fails closed (`u64::MAX`) rather
/// than pricing zero.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn request_nag_workspace_bytes(
    request: &sceneworks_core::image_request::ImageRequest,
    width: u32,
    height: u32,
    batch: u32,
) -> u64 {
    let Some(bound) = request
        .resolved_advanced
        .as_ref()
        .and_then(|options| options.nag.as_ref())
    else {
        return 0;
    };
    let Ok(config) = bound.value.to_policy_config() else {
        return u64::MAX;
    };
    if !config.is_active() {
        return 0;
    }
    let Some(capability) = declared_request_nag_capability(request) else {
        return u64::MAX;
    };
    let references = request_reference_image_count(request);
    match declared_nag_workspace_bytes(capability, config, width, height, batch, references) {
        Ok(bytes) => bytes.unwrap_or(0),
        Err(_) => u64::MAX,
    }
}

/// The reference images `request` carries, which a conditioned image lane forwards to the engine
/// beside the target (SW-7523 review): the ordered `referenceAssetIds` as authored (a lane sends
/// every entry it is given), plus the singular `referenceAssetId` and the `sourceAssetId` when they
/// name an image not already in that list.
///
/// The count reads the request, never its mode: a no-pose `character_image` carrying identity
/// references packs the same reference rows as the equivalent `edit_image`, and pricing it as zero
/// under-reserved every NAG request outside Image Edit. Each lane forwards a subset of this set (the
/// Qwen-Edit lane forwards exactly one of the three carriers), so it bounds the forwarded rows from
/// above. The mask is not a reference image and is not counted.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn request_reference_image_count(
    request: &sceneworks_core::image_request::ImageRequest,
) -> u64 {
    fn nonblank(id: &str) -> Option<&str> {
        Some(id.trim()).filter(|id| !id.is_empty())
    }
    let mut ids: Vec<&str> = request
        .reference_asset_ids
        .iter()
        .filter_map(|id| nonblank(id))
        .collect();
    let singular = [
        request.reference_asset_id.as_deref(),
        request.source_asset_id.as_deref(),
    ];
    for id in singular.into_iter().flatten().filter_map(nonblank) {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids.len() as u64
}

/// The selected model's DECLARED NAG capability (SW-7523): the registry entry's `nag`, projected
/// from the provider's capability export, falling back to the builtin spec. `None` when the model
/// declares none.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn declared_request_nag_capability(
    request: &sceneworks_core::image_request::ImageRequest,
) -> Option<gen_core::NagCapability> {
    sceneworks_core::options::nag::capability_from_entry(&request.model_manifest_entry)
        .ok()
        .flatten()
        .or_else(|| {
            sceneworks_core::registry::builtin_model_spec(&request.model).and_then(|spec| spec.nag)
        })
}

/// [`gen_core::nag_request_workspace_bytes`] for a request the caller has not built yet, priced
/// against a route's declared `capability`: the generator-unavailable fallback (SW-7523).
///
/// The caller has already validated the request's guidance against the capability (the options
/// validation and `ImageRequest::resolved_nag_with_capability`), so the synthetic pricing request
/// states CFG off through the capability's default rather than re-deriving the request's guidance.
/// Caption rows take the engine's declared caps; `reference_images` canvas-sized references are
/// packed beside the target and, because several providers carry their references inside the
/// negative prefix and only the loaded provider knows exactly how many, the negative is bounded by
/// the text cap plus those reference rows. An invalid or undeclared workspace is refused.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn declared_nag_workspace_bytes(
    capability: gen_core::NagCapability,
    config: gen_core::NagConfig,
    width: u32,
    height: u32,
    count: u32,
    reference_images: u64,
) -> gen_core::Result<Option<u64>> {
    let Some(workspace) = capability
        .workspace
        .filter(|workspace| workspace.is_valid())
    else {
        return Err(gen_core::Error::Unsupported(
            "NAG route memory dimensions are unavailable".to_owned(),
        ));
    };
    let mut pricing = capability;
    pricing.default_guidance = pricing.cfg_off_guidance;
    let capabilities = gen_core::Capabilities {
        nag: Some(pricing),
        ..Default::default()
    };
    // Every caller is an image lane, which renders a single still. A route whose capability also
    // declares video rows (an image product riding a video engine route, whose lane sends the engine
    // `frames: Some(1)`) is priced at that one frame; the shared pricing refuses an
    // unset clip length on a video-declaring route rather than guessing it.
    let frames = capability.video.is_some().then_some(1);
    let mut request = gen_core::GenerationRequest {
        width,
        height,
        count: count.max(1),
        frames,
        ..Default::default()
    };
    request.features.nag = Some(config);
    let reference_tokens = workspace
        .frame_target_rows(width, height)
        .saturating_mul(reference_images);
    let mut shape = gen_core::NagRequestShape::of(&request).with_reference_tokens(reference_tokens);
    if reference_tokens > 0 {
        shape = shape.with_negative_tokens(
            u64::from(workspace.max_text_tokens).saturating_add(reference_tokens),
        );
    }
    gen_core::nag_request_workspace_bytes(&capabilities, &request, shape)
}

/// The two passes run serially, so reserve the larger guided working set.
pub(crate) fn request_hires_nag_workspace_bytes(
    request: &sceneworks_core::image_request::ImageRequest,
    width: u32,
    height: u32,
    hires: Option<(u32, u32)>,
    batch: u32,
) -> u64 {
    let base = request_nag_workspace_bytes(request, width, height, batch);
    hires.map_or(base, |(w, h)| {
        base.max(request_nag_workspace_bytes(request, w, h, batch))
    })
}

/// Convenience wrapper computing [`pag_workspace_bytes`] directly from an [`ImageRequest`].
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn request_pag_workspace_bytes(
    request: &sceneworks_core::image_request::ImageRequest,
    width: u32,
    height: u32,
    batch: u32,
    steps: u32,
    capability: Option<&gen_core::PagCapability>,
) -> u64 {
    request_hires_pag_workspace_bytes(request, width, height, steps, None, batch, capability)
}

/// Convenience wrapper computing [`hires_pag_workspace_bytes`] directly from an [`ImageRequest`].
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn request_hires_pag_workspace_bytes(
    request: &sceneworks_core::image_request::ImageRequest,
    base_width: u32,
    base_height: u32,
    base_steps: u32,
    hires: Option<(u32, u32, u32)>,
    batch: u32,
    capability: Option<&gen_core::PagCapability>,
) -> u64 {
    let pag = match capability {
        Some(cap) => request
            .resolved_pag_with_capability(Some(cap))
            .ok()
            .flatten(),
        None => request.resolved_pag().ok().flatten(),
    };
    let fallback_cap = capability.cloned().or_else(|| {
        sceneworks_core::options::pag::capability_from_entry(&request.model_manifest_entry)
            .ok()
            .flatten()
    });
    hires_pag_workspace_bytes(
        base_width,
        base_height,
        base_steps,
        hires,
        batch,
        fallback_cap.as_ref(),
        pag.as_ref(),
    )
    .saturating_add(request_hires_nag_workspace_bytes(
        request,
        base_width,
        base_height,
        hires.map(|(w, h, _)| (w, h)),
        batch,
    ))
}

/// Canonical FLUX.1 architecture parameters for `low_res_start` transition qualification (`SW-6942`).
pub(crate) const FLUX1_LATENT_CHANNELS: u32 = 16;
pub(crate) const FLUX1_VAE_SPATIAL_SCALE: u32 = 8;
pub(crate) const FLUX1_PATCH_SIZE: u32 = 2;
pub(crate) const FLUX1_HEAD_DIM: u32 = 128;

/// Architecture and latent-space parameters for an `ENG-2` route that admits `low_res_start`
/// (`SW-6942`, `SW-6945`, `SW-6946`, `SW-6947`, `SW-6948`).
#[cfg_attr(not(native_lane), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Eng2LowResArchitectureParams {
    pub(crate) latent_channels: u32,
    pub(crate) vae_spatial_scale: u32,
    pub(crate) patch_size: u32,
    pub(crate) requires_multiple: u32,
    pub(crate) min_dim: u32,
    pub(crate) max_text_tokens: u32,
    pub(crate) head_dim: u32,
}

/// Resolve the `ENG-2` latent-space and attention-context parameters for `route_id` when the route
/// admits `low_res_start` (`SW-6942`, `SW-6948`).
///
/// Returns `None` for non-`ENG-2` routes and for `ENG-2` conditioned-only / `ENG-5` sibling routes
/// (`flux1_dev_control`, `pulid_flux`, `qwen_image_edit`, `qwen_image_control`, `z_image_control`,
/// `z_image_turbo_control`, `sana_sprint_1600m`, `boogu_image_turbo`, `boogu_image_edit`).
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn eng2_low_res_architecture_params(
    route_id: &str,
) -> Option<Eng2LowResArchitectureParams> {
    match route_id {
        "flux1_schnell" | "flux_schnell" => Some(Eng2LowResArchitectureParams {
            latent_channels: FLUX1_LATENT_CHANNELS,
            vae_spatial_scale: FLUX1_VAE_SPATIAL_SCALE,
            patch_size: FLUX1_PATCH_SIZE,
            requires_multiple: 16,
            min_dim: 256,
            max_text_tokens: 256,
            head_dim: FLUX1_HEAD_DIM,
        }),
        "flux1_dev" | "flux_dev" => Some(Eng2LowResArchitectureParams {
            latent_channels: FLUX1_LATENT_CHANNELS,
            vae_spatial_scale: FLUX1_VAE_SPATIAL_SCALE,
            patch_size: FLUX1_PATCH_SIZE,
            requires_multiple: 16,
            min_dim: 256,
            max_text_tokens: 512,
            head_dim: FLUX1_HEAD_DIM,
        }),
        "flux2_dev"
        | "flux2_klein_4b"
        | "flux2_klein_9b"
        | "flux2_klein_9b_kv"
        | "flux2_klein_9b_true_v2" => Some(Eng2LowResArchitectureParams {
            latent_channels: 32,
            vae_spatial_scale: 8,
            patch_size: 2,
            requires_multiple: 16,
            min_dim: 256,
            max_text_tokens: 512,
            head_dim: 128,
        }),
        "chroma1_hd" | "chroma1_base" | "chroma1_flash" | "anima" | "anima_base"
        | "anima_aesthetic" | "anima_turbo" | "krea_2_turbo" | "qwen_image" | "z_image"
        | "z_image_turbo" | "z_image_edit" => Some(Eng2LowResArchitectureParams {
            latent_channels: 16,
            vae_spatial_scale: 8,
            patch_size: 2,
            requires_multiple: 16,
            min_dim: 256,
            max_text_tokens: 512,
            head_dim: 128,
        }),
        "qwen_image_2_1" | "qwen_image_2_1_turbo" => Some(Eng2LowResArchitectureParams {
            latent_channels: 64,
            vae_spatial_scale: 16,
            patch_size: 1,
            requires_multiple: 32,
            min_dim: 256,
            max_text_tokens: 512,
            head_dim: 128,
        }),
        "sd3_5_large" | "sd3_5_large_turbo" | "sd3_5_medium" => {
            Some(Eng2LowResArchitectureParams {
                latent_channels: 16,
                vae_spatial_scale: 8,
                patch_size: 2,
                requires_multiple: 16,
                min_dim: 256,
                max_text_tokens: 333,
                head_dim: 64,
            })
        }
        "sana_1600m" => Some(Eng2LowResArchitectureParams {
            latent_channels: 32,
            vae_spatial_scale: 32,
            patch_size: 1,
            requires_multiple: 32,
            min_dim: 256,
            max_text_tokens: 300,
            head_dim: 70,
        }),
        "kolors" | "sdxl" | "realvisxl" | "illustrious_xl_v1" | "illustrious_xl_v2" => {
            Some(Eng2LowResArchitectureParams {
                latent_channels: 4,
                vae_spatial_scale: 8,
                patch_size: 2,
                requires_multiple: 16,
                min_dim: 256,
                max_text_tokens: 77,
                head_dim: 64,
            })
        }
        _ => None,
    }
}

/// Qualify the conservative byte bound for an `ENG-2` (`flux1_*`, `flux2_*`, `chroma1_*`, `lens*`,
/// `anima*`, `sd3_5_*`, `sana_1600m`, `boogu_image`, `qwen_image`, `qwen_image_2_1*`, `z_image*`,
/// curated `kolors`, curated `sdxl`) `low_res_start` transition (`§6.12`, `B4`, `SW-6942`, `SW-6948`).
///
/// Covers:
/// 1. Small-grid forward (`0..K` at `(low_w, low_h)`) proven bounded by `ordinary_t2i_peak_bytes`.
/// 2. Read-only endpoint evaluation workspace at `sigma_K` proven bounded by `ordinary_t2i_peak_bytes`.
/// 3. Solver snapshot / boundary handoff buffers (`2 * reduced_latent_fp32_bytes`).
/// 4. Retained phase-1 conditioning/positional context (`img_ids` + RoPE cos/sin embeddings).
/// 5. Six-buffer fp32 transition workspace ceiling (`2 * reduced_f32 + 4 * full_f32`).
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn qualify_first_cohort_low_res_transition_bound(
    route_id: &str,
    ordinary_t2i_peak_bytes: u64,
    evidence_basis: gen_core::EvidencePeakBasis,
    plan: &gen_core::ResolvedLowResStartPlan,
    batch: u32,
) -> crate::WorkerResult<gen_core::LowResTransitionCoverageTrace> {
    let params = eng2_low_res_architecture_params(route_id).ok_or_else(|| {
        crate::WorkerError::InvalidPayload(format!(
            "{route_id}: low_res_start transition pricing is only qualified for ENG-2 routes"
        ))
    })?;
    gen_core::qualify_flux1_low_res_transition_bound(
        ordinary_t2i_peak_bytes,
        evidence_basis,
        plan,
        batch.max(1),
        params.latent_channels,
        params.vae_spatial_scale,
        params.patch_size,
        params.max_text_tokens,
        params.head_dim,
    )
    .map_err(|error| crate::WorkerError::InvalidPayload(error.to_string()))
}

/// Evaluate worker admission for an optional `low_res_start` plan against `budget` and `posture`
/// (`ADM-3`, `B4`, `§6.12`, `SW-6942`, `SW-6948`).
///
/// - When `low_res_plan` is `None`, ordinary T2I admission is completely unchanged.
/// - When `posture` is `LowResTransitionPricingPosture::UnqualifiedRealEvidence`, opted-in
///   `low_res_start` is refused fail-closed with a typed `WorkerError::InvalidPayload` before
///   loading weights, while ordinary T2I (`low_res_plan: None`) continues to admit unchanged.
/// - Under `LowResTransitionPricingPosture::ConditionalSixBufferIncrement`, the SC-15823 Candle
///   `flux1_dev` q4 `1024x1024` T2I fixture (`17,651,074,970 B` ordinary peak) admits at exact
///   equality `17,655,793,562 B` (`+4,718,592 B` 6-buffer ceiling) and refuses one byte below at
///   `17,655,793,561 B`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn evaluate_worker_low_res_transition_admission(
    route_id: &str,
    ordinary_t2i_peak_bytes: u64,
    evidence_basis: gen_core::EvidencePeakBasis,
    budget: gen_core::MemoryBudget,
    low_res_plan: Option<&gen_core::ResolvedLowResStartPlan>,
    batch: u32,
    posture: &gen_core::LowResTransitionPricingPosture,
) -> Result<gen_core::LowResTransitionAdmissionReceipt, gen_core::LowResTransitionAdmissionRefusal>
{
    let (latent_channels, vae_spatial_scale) = eng2_low_res_architecture_params(route_id)
        .map_or((FLUX1_LATENT_CHANNELS, FLUX1_VAE_SPATIAL_SCALE), |p| {
            (p.latent_channels, p.vae_spatial_scale)
        });
    gen_core::evaluate_low_res_transition_admission(
        route_id,
        ordinary_t2i_peak_bytes,
        evidence_basis,
        budget,
        low_res_plan,
        batch.max(1),
        latent_channels,
        vae_spatial_scale,
        posture,
    )
}

/// Compute the conservative incremental transition workspace bytes above the ordinary full-grid
/// peak for an active `low_res_start` request on an `ENG-2` route (`SW-6942`, `SW-6948`).
///
/// Returns `Ok(0)` when `low_res_start` is `None`, so disabled / non-participating requests
/// preserve their exact existing admission bytes.
#[cfg(test)]
pub(crate) fn low_res_start_workspace_bytes(
    route_id: &str,
    width: u32,
    height: u32,
    batch: u32,
    executed_steps: u32,
    low_res_start: Option<&gen_core::LowResStartSpec>,
) -> crate::WorkerResult<u64> {
    low_res_start_workspace_bytes_with_source(
        route_id,
        None,
        width,
        height,
        batch,
        executed_steps,
        low_res_start,
    )
}

/// Compute the conservative incremental transition + M3 initial codec workspace bytes above the
/// ordinary full-grid peak for an active `low_res_start` request on an `ENG-2` route (`SW-6942`,
/// `SW-6946`, `SW-6948`, `§6.13`).
///
/// When `source_dimensions` is `Some((source_width, source_height))` (plain single-source img2img),
/// charges the M3 initial codec buffers (`raw_source_rgb8_bytes + fitted_phase0_input_f32_bytes +
/// retained_clean_init_latent_bytes`) in addition to the qualified transition bound.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn low_res_start_workspace_bytes_with_source(
    route_id: &str,
    source_dimensions: Option<(u32, u32)>,
    width: u32,
    height: u32,
    batch: u32,
    executed_steps: u32,
    low_res_start: Option<&gen_core::LowResStartSpec>,
) -> crate::WorkerResult<u64> {
    let Some(spec) = low_res_start else {
        return Ok(0);
    };
    let params = eng2_low_res_architecture_params(route_id).ok_or_else(|| {
        crate::WorkerError::InvalidPayload(format!(
            "{route_id}: low_res_start transition pricing is only qualified for ENG-2 routes"
        ))
    })?;
    let resolved = spec
        .resolve_geometry(
            route_id,
            width,
            height,
            executed_steps.max(2) as usize,
            params.vae_spatial_scale,
            params.patch_size,
            params.requires_multiple,
            params.min_dim,
        )
        .map_err(|error| crate::WorkerError::InvalidPayload(format!("{route_id}: {error}")))?;
    let trace = qualify_first_cohort_low_res_transition_bound(
        route_id,
        0,
        gen_core::EvidencePeakBasis::WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES,
        &resolved,
        batch.max(1),
    )?;
    let transition_delta = trace
        .total_incremental_bytes_above_ordinary()
        .map_err(|error| crate::WorkerError::InvalidPayload(format!("{route_id}: {error}")))?;
    let Some((src_w, src_h)) = source_dimensions else {
        return Ok(transition_delta);
    };
    let raw_source_rgb8_bytes = u64::from(src_w)
        .saturating_mul(u64::from(src_h))
        .saturating_mul(3);
    let fitted_phase0_input_f32_bytes = u64::from(resolved.low_width)
        .saturating_mul(u64::from(resolved.low_height))
        .saturating_mul(3 * 4);
    let retained_clean_init_latent_bytes = trace.six_buffer_ceiling.reduced_latent_fp32_bytes;
    let init_codec_bytes = raw_source_rgb8_bytes
        .saturating_add(fitted_phase0_input_f32_bytes)
        .saturating_add(retained_clean_init_latent_bytes);
    Ok(transition_delta.saturating_add(init_codec_bytes))
}

/// Host peak of the RGB Lanczos stretch used by the Krea Hires.fix handoff.
#[cfg_attr(not(native_lane), allow(dead_code))]
fn krea_hires_pixel_workspace_bytes(
    (base_width, base_height): (u32, u32),
    (target_width, target_height): (u32, u32),
) -> u64 {
    let rgb = (u64::from(base_width) * u64::from(base_height))
        .saturating_add(u64::from(target_width) * u64::from(target_height))
        .saturating_mul(3);
    if (base_width, base_height) == (target_width, target_height) {
        return rgb;
    }
    // image::imageops::resize retains its vertical RGBA32F image during the horizontal pass.
    let vertical = (u64::from(base_width) * u64::from(target_height)).saturating_mul(16);
    let coefficients = u64::from(base_width.max(base_height)).saturating_mul(4);
    rgb.saturating_add(vertical).saturating_add(coefficients)
}

/// CUDA builds the normalized reference on the host before creating its tensor on device.
#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
pub(crate) fn krea_hires_host_workspace_bytes(base: (u32, u32), target: (u32, u32)) -> u64 {
    let target_rgb = (u64::from(target.0) * u64::from(target.1)).saturating_mul(3);
    // The fitted RGB8 source, HWC float staging and normalized CHW float staging are live here.
    krea_hires_pixel_workspace_bytes(base, target).max(target_rgb.saturating_mul(1 + 4 + 4))
}

/// Model-visible CUDA workspace above the loaded Krea assets. Source weights and external
/// allocator headroom are priced by the imported checkpoint admission.
#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
pub(crate) struct KreaHiresCudaWorkspace {
    pub(crate) forward_bytes: u64,
    pub(crate) decode_bytes: u64,
    pub(crate) encode_bytes: u64,
}

#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
pub(crate) fn krea_hires_cuda_workspace(
    (width, height): (u32, u32),
    executed_steps: usize,
    hidden: u64,
    intermediate: u64,
    heads: u64,
    attention_scores_limit: u64,
) -> KreaHiresCudaWorkspace {
    let width = u64::from(width);
    let height = u64::from(height);
    let pixels = width.saturating_mul(height);
    let latent_pixels = (width / 8).saturating_mul(height / 8);
    let f32_bytes = 4_u64;
    let score_pair = |rows: u64, cols: u64| {
        let score_elements = rows.saturating_mul(cols);
        // Candle chunks by query rows and keeps one row even if that row is over the budget.
        let chunk = score_elements.min(attention_scores_limit.max(cols));
        chunk.saturating_mul(2 * f32_bytes)
    };

    // Qwen VAE retains the input and normalized residual, im2col's 3x3 window, and the
    // matmul result and its laid-out NCHW copy. The 96-channel full-resolution encoder
    // residual dominates the smaller 192/384-channel spatial levels.
    let convolution =
        |area: u64, channels: u64| area.saturating_mul(channels * (9 + 5) * f32_bytes);
    // MidAttention keeps the residual, norm, QKV, contiguous Q/K/V and transposed K,
    // plus chunk outputs and their concatenation, before project/add.
    let mid_feature_bytes = latent_pixels.saturating_mul(384 * (1 + 1 + 3 + 3 + 1 + 2) * f32_bytes);
    let mid_peak = mid_feature_bytes.saturating_add(score_pair(latent_pixels, latent_pixels));
    let encode_bytes = convolution(pixels, 96).max(mid_peak);
    // The last decoder upsample opens a 192→96 full-grid convolution. The unchanged native
    // policy tiles the tail at 512 above a 1536-pixel edge; the global middle still sees all pixels.
    let tiled = width.max(height) > 1536;
    let tail_pixels = if tiled {
        width.min(512).saturating_mul(height.min(512))
    } else {
        pixels
    };
    let tail = convolution(tail_pixels, 192).saturating_add(mid_feature_bytes);
    // The tile blender can retain previous/new RGB + weight accumulators and their sums.
    let blend = if tiled {
        pixels.saturating_mul(3 * (3 + 1) * f32_bytes)
    } else {
        0
    };
    let decode_bytes = mid_peak.max(tail.saturating_add(blend));

    let forward_bytes = if executed_steps == 0 {
        0
    } else {
        // Gated attention holds the stream and residuals, rotated Q/K, GQA-expanded K/V,
        // and contiguous/result layouts. FFN holds gate, up, their product and a down projection.
        // Use FP32 for the explicit work tensors, including cast/materialization paths.
        let tokens = (width / 16)
            .saturating_mul(height / 16)
            .saturating_add(1024);
        let context = tokens.saturating_mul(hidden).saturating_mul(f32_bytes);
        let attention = context
            .saturating_mul(1 + 2 + 3 + 3 + 3)
            .saturating_add(score_pair(tokens, heads.saturating_mul(tokens)));
        let mlp = context.saturating_mul(1 + 2 + 1).saturating_add(
            tokens
                .saturating_mul(intermediate)
                .saturating_mul(3 * f32_bytes),
        );
        attention.max(mlp)
    };
    KreaHiresCudaWorkspace {
        forward_bytes,
        decode_bytes,
        encode_bytes,
    }
}

/// Complete pass-scoped [`gen_core::RequestLiveSetPlan`] pricing result for an `ENG-2` two-pass
/// Hires.fix request (`ADM-3`, `§6.6`, `§6.13`, `§6.14`, `SW-6948`).
#[cfg_attr(not(native_lane), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Eng2HiresFixLiveSetPricing {
    pub(crate) route_id: String,
    pub(crate) domain: gen_core::MemoryBudgetDomain,
    pub(crate) pass0_width: u32,
    pub(crate) pass0_height: u32,
    pub(crate) pass1_width: u32,
    pub(crate) pass1_height: u32,
    pub(crate) pass0_reference_count: u32,
    pub(crate) pass1_reference_count: u32,
    pub(crate) pass0_low_res_active: bool,
    pub(crate) pass1_low_res_active: bool,
    pub(crate) pass0_enhance_active: bool,
    pub(crate) pass1_enhance_active: bool,
    pub(crate) pass0_use_pid: bool,
    pub(crate) pass1_use_pid: bool,
    pub(crate) pass0_peak_bytes: u64,
    pub(crate) transition_peak_bytes: u64,
    pub(crate) pass1_peak_bytes: u64,
    pub(crate) request_live_set_plan: gen_core::RequestLiveSetPlan,
    pub(crate) priced_domain_peak: gen_core::PricedDomainPeak,
}

impl Eng2HiresFixLiveSetPricing {
    /// Compute the incremental workspace bytes above the baseline single-pass Pass-1 estimate
    /// across Pass 0 (multi-reference conditioning + optional `low_res_start`), the Pass 0 -> Pass 1
    /// `PixelRoundTrip` transition, and Pass 1 (refinement + optional prompt enhancement) (`SW-6948`).
    #[cfg_attr(not(native_lane), allow(dead_code))]
    pub(crate) fn incremental_workspace_bytes_over_pass1_baseline(
        &self,
        enhance_workspace_bytes: u64,
        pass0_low_res_workspace_bytes: u64,
    ) -> u64 {
        debug_assert!(!self.route_id.is_empty());
        debug_assert_eq!(self.priced_domain_peak.domain, self.domain);
        debug_assert!(self.pass0_width > 0 && self.pass0_height > 0);
        debug_assert!(self.pass1_width > 0 && self.pass1_height > 0);
        debug_assert_eq!(self.pass1_reference_count, 1);
        debug_assert!(!self.pass1_low_res_active);
        debug_assert!(!self.pass0_enhance_active);
        debug_assert!(!self.pass1_use_pid);
        debug_assert!(!self.request_live_set_plan.operations.is_empty());
        let _ = (
            self.pass0_reference_count,
            self.pass0_low_res_active,
            self.pass0_use_pid,
        );
        let domain_peak = self
            .priced_domain_peak
            .request_peak_bytes
            .max(self.pass0_peak_bytes)
            .max(self.transition_peak_bytes)
            .max(self.pass1_peak_bytes);
        let pass1_baseline = self
            .pass1_peak_bytes
            .saturating_sub(if self.pass1_enhance_active {
                enhance_workspace_bytes
            } else {
                0
            });
        domain_peak
            .saturating_sub(pass1_baseline)
            .max(pass0_low_res_workspace_bytes)
    }
}

/// Build and price the pass-scoped [`gen_core::RequestLiveSetPlan`] for an `ENG-2` two-pass
/// Hires.fix request (`ADM-3`, `§6.6`, `§6.13`, `§6.14`, `SW-6948`).
///
/// Models:
/// - **Pass 0 (`pass_index: 0`)**: base geometry `(base_width, base_height)`, unenhanced prompt
///   (`pass0_enhance_active = false`), original conditioning (`pass0_reference_canvases`), optional
///   `low_res_start` (phase 0 at `(low_width, low_height)` -> `LatentSpatialTransition` 6-buffer
///   ceiling -> phase 1 at `(base_width, base_height)`), and intermediate RGB VAE decode at
///   `(base_width, base_height)`.
/// - **Pass 0 -> Pass 1 transition (`TransitionMechanismKind::PixelRoundTrip`)**: intermediate RGB
///   decode output (`base_width * base_height * 3`) + host/device pixel stretch to
///   `(hires_width * hires_height * 3)`.
/// - **Pass 1 (`pass_index: 1`)**: target geometry `(hires_width, hires_height)`, single replacement
///   reference (`reference_count = 1`, `reference_canvases = vec![(hires_width, hires_height)]`),
///   final-pass prompt enhancement (`pass1_enhance_active = enhance_active`), `low_res_start = None`,
///   and final decode (`use_pid = false` on refinement decode).
/// - Takes the domain max across Pass 0, the `PixelRoundTrip` transition, and Pass 1.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn price_eng2_hires_fix_request_live_set_plan(
    route_id: &str,
    domain: gen_core::MemoryBudgetDomain,
    base_width: u32,
    base_height: u32,
    base_steps: u32,
    hires_width: u32,
    hires_height: u32,
    hires_steps: u32,
    batch: u32,
    pass0_reference_canvases: &[(u32, u32)],
    low_res_start: Option<&gen_core::LowResStartSpec>,
    enhance_active: bool,
    pass0_use_pid: bool,
    resident_conditioning_weights_bytes: u64,
    resident_transformer_weights_bytes: u64,
    resident_vae_weights_bytes: u64,
    per_reference_encode_workspace_bytes: u64,
    enhance_workspace_bytes: u64,
    base_forward_workspace_bytes: u64,
    hires_forward_workspace_bytes: u64,
    base_decode_workspace_bytes: u64,
    hires_decode_workspace_bytes: u64,
) -> crate::WorkerResult<Eng2HiresFixLiveSetPricing> {
    use gen_core::{
        MemoryPhase, PhaseOperationLiveSet, PricedAllocation, RequestLiveSetPlan,
        StreamPhaseGeometry, TransitionMechanismKind, TransitionOperationLiveSet,
    };

    let batch = batch.max(1);
    let krea_turbo = route_id == "krea_2_turbo";
    let params = if krea_turbo {
        Eng2LowResArchitectureParams {
            latent_channels: 16,
            vae_spatial_scale: 8,
            patch_size: 2,
            requires_multiple: 16,
            min_dim: 256,
            max_text_tokens: 1024,
            head_dim: 128,
        }
    } else {
        eng2_low_res_architecture_params(route_id).unwrap_or(Eng2LowResArchitectureParams {
            latent_channels: FLUX1_LATENT_CHANNELS,
            vae_spatial_scale: FLUX1_VAE_SPATIAL_SCALE,
            patch_size: FLUX1_PATCH_SIZE,
            requires_multiple: 16,
            min_dim: 256,
            max_text_tokens: 512,
            head_dim: FLUX1_HEAD_DIM,
        })
    };

    let resolved_low_res = match low_res_start {
        Some(spec) => Some(
            spec.resolve_geometry(
                route_id,
                base_width,
                base_height,
                base_steps.max(2) as usize,
                params.vae_spatial_scale,
                params.patch_size,
                params.requires_multiple,
                params.min_dim,
            )
            .map_err(|error| crate::WorkerError::InvalidPayload(format!("{route_id}: {error}")))?,
        ),
        None => None,
    };

    let pass0_reference_count = u32::try_from(pass0_reference_canvases.len()).unwrap_or(u32::MAX);
    let pass0_ref_rgb_bytes: u64 = pass0_reference_canvases
        .iter()
        .map(|&(w, h)| u64::from(w).saturating_mul(u64::from(h)).saturating_mul(3))
        .fold(0_u64, u64::saturating_add);
    let pass0_ref_encode_workspace = u64::from(pass0_reference_count)
        .saturating_mul(per_reference_encode_workspace_bytes)
        .saturating_add(pass0_ref_rgb_bytes);

    let mut pass0_full_geom = StreamPhaseGeometry::image("image", base_width, base_height, batch);
    pass0_full_geom.reference_count = pass0_reference_count;
    pass0_full_geom.reference_canvases = pass0_reference_canvases.to_vec();

    let base_rgb_bytes = u64::from(base_width)
        .saturating_mul(u64::from(base_height))
        .saturating_mul(3)
        .saturating_mul(u64::from(batch));
    let hires_rgb_bytes = u64::from(hires_width)
        .saturating_mul(u64::from(hires_height))
        .saturating_mul(3)
        .saturating_mul(u64::from(batch));

    let base_latent_fp32_bytes = u64::from(batch)
        .saturating_mul(u64::from(params.latent_channels))
        .saturating_mul(u64::from(base_width / params.vae_spatial_scale))
        .saturating_mul(u64::from(base_height / params.vae_spatial_scale))
        .saturating_mul(4);
    let hires_latent_fp32_bytes = u64::from(batch)
        .saturating_mul(u64::from(params.latent_channels))
        .saturating_mul(u64::from(hires_width / params.vae_spatial_scale))
        .saturating_mul(u64::from(hires_height / params.vae_spatial_scale))
        .saturating_mul(4);

    let mut operations = Vec::new();
    let mut transitions = Vec::new();

    // Pass 0 conditioning (base prompt unenhanced!).
    let mut pass0_cond_activations = vec![PricedAllocation::new(
        "pass0_prompt_encode_workspace",
        domain,
        1_048_576,
    )];
    if pass0_ref_encode_workspace > 0 {
        pass0_cond_activations.push(PricedAllocation::new(
            "pass0_reference_encode_workspace",
            domain,
            pass0_ref_encode_workspace,
        ));
    }
    if let Some(low_res) = &resolved_low_res {
        if let Some(&(src_w, src_h)) = pass0_reference_canvases.first() {
            let fitted_phase0_f32 = u64::from(low_res.low_width)
                .saturating_mul(u64::from(low_res.low_height))
                .saturating_mul(3 * 4);
            let raw_src_rgb8 = u64::from(src_w)
                .saturating_mul(u64::from(src_h))
                .saturating_mul(3);
            pass0_cond_activations.push(PricedAllocation::new(
                "pass0_m3_initial_codec_workspace",
                domain,
                raw_src_rgb8.saturating_add(fitted_phase0_f32),
            ));
        }
    }
    operations.push(PhaseOperationLiveSet {
        operation_id: "pass0_conditioning".into(),
        phase: MemoryPhase::Conditioning,
        pass_index: 0,
        phase_index: 0,
        stream_geometries: vec![pass0_full_geom.clone()],
        resident_weights: vec![PricedAllocation::new(
            "pass0_conditioning_weights",
            domain,
            resident_conditioning_weights_bytes,
        )],
        resident_overlays: Vec::new(),
        concurrent_stream_activations: pass0_cond_activations,
        joint_workspaces: Vec::new(),
        retained_state: vec![PricedAllocation::new(
            "pass0_prompt_embeddings",
            domain,
            65_536,
        )],
        evidence_peak: None,
    });

    // Pass 0 denoise (single-phase or two-phase with low_res_start on pass 0 only).
    if let Some(low_res) = &resolved_low_res {
        let trace = qualify_first_cohort_low_res_transition_bound(
            route_id,
            0,
            gen_core::EvidencePeakBasis::WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES,
            low_res,
            batch,
        )?;
        let mut pass0_low_geom =
            StreamPhaseGeometry::image("image", low_res.low_width, low_res.low_height, batch);
        pass0_low_geom.reference_count = pass0_reference_count;
        pass0_low_geom.reference_canvases = pass0_reference_canvases.to_vec();

        let low_area = u64::from(low_res.low_width).saturating_mul(u64::from(low_res.low_height));
        let full_area =
            u64::from(low_res.full_width).saturating_mul(u64::from(low_res.full_height));
        let phase0_forward_workspace = base_forward_workspace_bytes
            .saturating_mul(low_area)
            .checked_div(full_area.max(1))
            .unwrap_or(base_forward_workspace_bytes)
            .max(1);

        operations.push(PhaseOperationLiveSet {
            operation_id: "pass0_denoise_phase0".into(),
            phase: MemoryPhase::Denoise,
            pass_index: 0,
            phase_index: 0,
            stream_geometries: vec![pass0_low_geom],
            resident_weights: vec![PricedAllocation::new(
                "transformer",
                domain,
                resident_transformer_weights_bytes,
            )],
            resident_overlays: Vec::new(),
            concurrent_stream_activations: vec![PricedAllocation::new(
                "pass0_phase0_forward_workspace",
                domain,
                phase0_forward_workspace,
            )],
            joint_workspaces: Vec::new(),
            retained_state: vec![
                PricedAllocation::new("pass0_prompt_embeddings", domain, 65_536),
                PricedAllocation::new(
                    "pass0_phase0_latent",
                    domain,
                    trace.six_buffer_ceiling.reduced_latent_fp32_bytes,
                ),
            ],
            evidence_peak: None,
        });

        operations.push(PhaseOperationLiveSet {
            operation_id: "pass0_denoise_phase1".into(),
            phase: MemoryPhase::Denoise,
            pass_index: 0,
            phase_index: 1,
            stream_geometries: vec![pass0_full_geom.clone()],
            resident_weights: vec![PricedAllocation::new(
                "transformer",
                domain,
                resident_transformer_weights_bytes,
            )],
            resident_overlays: Vec::new(),
            concurrent_stream_activations: vec![PricedAllocation::new(
                "pass0_phase1_forward_workspace",
                domain,
                base_forward_workspace_bytes,
            )],
            joint_workspaces: Vec::new(),
            retained_state: vec![
                PricedAllocation::new("pass0_prompt_embeddings", domain, 65_536),
                PricedAllocation::new(
                    "pass0_retained_phase1_context",
                    domain,
                    trace.retained_phase1_context_bytes,
                ),
                PricedAllocation::new("pass0_phase1_latent", domain, base_latent_fp32_bytes),
            ],
            evidence_peak: None,
        });

        transitions.push(TransitionOperationLiveSet {
            transition_id: "pass0_node_k_low_res_transition".into(),
            from_operation_id: "pass0_denoise_phase0".into(),
            to_operation_id: "pass0_denoise_phase1".into(),
            mechanism: TransitionMechanismKind::LatentSpatialTransition,
            resident_weights: vec![PricedAllocation::new(
                "transformer",
                domain,
                resident_transformer_weights_bytes,
            )],
            resident_overlays: Vec::new(),
            transition_workspaces: vec![PricedAllocation::new(
                "pass0_six_buffer_fp32_transition_workspace",
                domain,
                trace.six_buffer_ceiling.total_six_buffer_ceiling_bytes,
            )],
            live_handoff_buffers: vec![
                PricedAllocation::new("pass0_prompt_embeddings", domain, 65_536),
                PricedAllocation::new(
                    "pass0_solver_snapshot_handoff",
                    domain,
                    trace.solver_snapshot_handoff_bytes,
                ),
                PricedAllocation::new(
                    "pass0_retained_phase1_context",
                    domain,
                    trace.retained_phase1_context_bytes,
                ),
            ],
        });
    } else {
        operations.push(PhaseOperationLiveSet {
            operation_id: "pass0_denoise".into(),
            phase: MemoryPhase::Denoise,
            pass_index: 0,
            phase_index: 0,
            stream_geometries: vec![pass0_full_geom.clone()],
            resident_weights: vec![PricedAllocation::new(
                "transformer",
                domain,
                resident_transformer_weights_bytes,
            )],
            resident_overlays: Vec::new(),
            concurrent_stream_activations: vec![PricedAllocation::new(
                "pass0_forward_workspace",
                domain,
                base_forward_workspace_bytes,
            )],
            joint_workspaces: Vec::new(),
            retained_state: vec![
                PricedAllocation::new("pass0_prompt_embeddings", domain, 65_536),
                PricedAllocation::new("pass0_latent", domain, base_latent_fp32_bytes),
            ],
            evidence_peak: None,
        });
    }

    // Pass 0 intermediate RGB decode.
    operations.push(PhaseOperationLiveSet {
        operation_id: "pass0_decode_rgb".into(),
        phase: MemoryPhase::Decode,
        pass_index: 0,
        phase_index: 0,
        stream_geometries: vec![pass0_full_geom],
        resident_weights: vec![PricedAllocation::new(
            "vae_decoder",
            domain,
            resident_vae_weights_bytes,
        )],
        resident_overlays: Vec::new(),
        concurrent_stream_activations: vec![PricedAllocation::new(
            "pass0_decode_workspace",
            domain,
            base_decode_workspace_bytes,
        )],
        joint_workspaces: Vec::new(),
        retained_state: vec![PricedAllocation::new(
            "pass0_decoded_rgb_output",
            domain,
            base_rgb_bytes,
        )],
        evidence_peak: None,
    });

    // Pass 1 geometry: single replacement reference stretched to `(hires_width, hires_height)`.
    let mut pass1_geom = StreamPhaseGeometry::image("image", hires_width, hires_height, batch);
    pass1_geom.reference_count = 1;
    pass1_geom.reference_canvases = vec![(hires_width, hires_height)];

    // Krea moves the decoded RGB image through the host before uploading the refinement
    // reference. Price that host allocation once on unified memory and separately on CUDA.
    let krea_discrete_device = krea_turbo && domain == gen_core::MemoryBudgetDomain::DeviceVram;
    let pixel_resize_bytes = if krea_discrete_device {
        0
    } else if krea_turbo {
        krea_hires_pixel_workspace_bytes((base_width, base_height), (hires_width, hires_height))
            .saturating_mul(u64::from(batch))
            .saturating_sub(hires_rgb_bytes)
    } else {
        base_rgb_bytes.saturating_add(hires_rgb_bytes)
    };
    let pixel_handoff_bytes = if krea_discrete_device {
        0
    } else {
        hires_rgb_bytes
    };
    // Pass 0 -> Pass 1 transition: LearnedComponentTransition (intermediate RGB decode + pixel stretch to hires).
    transitions.push(TransitionOperationLiveSet {
        transition_id: "pass0_to_pass1_pixel_round_trip".into(),
        from_operation_id: "pass0_decode_rgb".into(),
        to_operation_id: "pass1_conditioning_and_ref_encode".into(),
        mechanism: TransitionMechanismKind::LearnedComponentTransition {
            learned_component_workspace_bytes: base_decode_workspace_bytes.max(1),
        },
        resident_weights: vec![PricedAllocation::new(
            "vae_codec",
            domain,
            resident_vae_weights_bytes,
        )],
        resident_overlays: Vec::new(),
        transition_workspaces: vec![
            PricedAllocation::new(
                "pass0_intermediate_vae_decode_workspace",
                domain,
                base_decode_workspace_bytes.max(1),
            ),
            PricedAllocation::new("pixel_resize_stretch_workspace", domain, pixel_resize_bytes),
        ],
        live_handoff_buffers: vec![PricedAllocation::new(
            "stretched_hires_reference_rgb8",
            domain,
            pixel_handoff_bytes,
        )],
    });

    // Krea stages a fitted reference through float HWC and CHW buffers before its VAE encode.
    // On discrete CUDA only the uploaded FP32 tensor is a device allocation. MLX shares both
    // host float vectors and the copied array with the accelerator's memory pool.
    let per_reference_encode_workspace_bytes =
        per_reference_encode_workspace_bytes.saturating_add(if krea_turbo {
            let copies = if krea_discrete_device { 1 } else { 3 };
            hires_rgb_bytes.saturating_mul(4 * copies)
        } else {
            0
        });
    // Pass 1 conditioning & replacement reference encode (final-pass prompt enhancement runs here only).
    let mut pass1_cond_activations = vec![
        PricedAllocation::new("pass1_prompt_encode_workspace", domain, 1_048_576),
        PricedAllocation::new(
            "pass1_replacement_reference_encode_workspace",
            domain,
            per_reference_encode_workspace_bytes.saturating_add(hires_rgb_bytes),
        ),
    ];
    if enhance_active && enhance_workspace_bytes > 0 {
        pass1_cond_activations.push(PricedAllocation::new(
            "pass1_prompt_enhancement_workspace",
            domain,
            enhance_workspace_bytes,
        ));
    }
    operations.push(PhaseOperationLiveSet {
        operation_id: "pass1_conditioning_and_ref_encode".into(),
        phase: MemoryPhase::Conditioning,
        pass_index: 1,
        phase_index: 0,
        stream_geometries: vec![pass1_geom.clone()],
        resident_weights: vec![PricedAllocation::new(
            "pass1_conditioning_weights",
            domain,
            resident_conditioning_weights_bytes,
        )],
        resident_overlays: Vec::new(),
        concurrent_stream_activations: pass1_cond_activations,
        joint_workspaces: Vec::new(),
        retained_state: vec![
            PricedAllocation::new("pass1_prompt_embeddings", domain, 65_536),
            PricedAllocation::new(
                "pass1_encoded_reference_latent",
                domain,
                hires_latent_fp32_bytes,
            ),
        ],
        evidence_peak: None,
    });

    // Pass 1 denoise at `(hires_width, hires_height)` with `low_res_start = None` and `reference_count = 1`.
    if !krea_turbo || hires_steps > 0 {
        operations.push(PhaseOperationLiveSet {
            operation_id: "pass1_denoise".into(),
            phase: MemoryPhase::Denoise,
            pass_index: 1,
            phase_index: 0,
            stream_geometries: vec![pass1_geom.clone()],
            resident_weights: vec![PricedAllocation::new(
                "transformer",
                domain,
                resident_transformer_weights_bytes,
            )],
            resident_overlays: Vec::new(),
            concurrent_stream_activations: vec![PricedAllocation::new(
                "pass1_forward_workspace",
                domain,
                hires_forward_workspace_bytes,
            )],
            joint_workspaces: Vec::new(),
            retained_state: vec![
                PricedAllocation::new("pass1_prompt_embeddings", domain, 65_536),
                PricedAllocation::new("pass1_latent", domain, hires_latent_fp32_bytes),
            ],
            evidence_peak: None,
        });
    }

    // Pass 1 final decode at `(hires_width, hires_height)` (refinement always decodes with `use_pid = false`).
    operations.push(PhaseOperationLiveSet {
        operation_id: "pass1_decode".into(),
        phase: MemoryPhase::Decode,
        pass_index: 1,
        phase_index: 0,
        stream_geometries: vec![pass1_geom],
        resident_weights: vec![PricedAllocation::new(
            "vae_decoder",
            domain,
            resident_vae_weights_bytes,
        )],
        resident_overlays: Vec::new(),
        concurrent_stream_activations: vec![PricedAllocation::new(
            "pass1_decode_workspace",
            domain,
            hires_decode_workspace_bytes,
        )],
        joint_workspaces: Vec::new(),
        retained_state: vec![PricedAllocation::new(
            "pass1_decoded_rgb_output",
            domain,
            hires_rgb_bytes,
        )],
        evidence_peak: None,
    });

    let request_live_set_plan = RequestLiveSetPlan {
        operations,
        transitions,
    };
    let priced_domain_peak = request_live_set_plan
        .price_domain(domain)
        .map_err(|error| crate::WorkerError::InvalidPayload(format!("{route_id}: {error}")))?;

    let mut pass0_peak_bytes = 0_u64;
    let mut pass1_peak_bytes = 0_u64;
    for op in &request_live_set_plan.operations {
        let peak = op
            .operation_peak_bytes(domain)
            .map_err(|error| crate::WorkerError::InvalidPayload(format!("{route_id}: {error}")))?;
        if op.pass_index == 0 {
            pass0_peak_bytes = pass0_peak_bytes.max(peak);
        } else {
            pass1_peak_bytes = pass1_peak_bytes.max(peak);
        }
    }
    if let Some(low_res_tr) = request_live_set_plan
        .transitions
        .iter()
        .find(|tr| tr.transition_id == "pass0_node_k_low_res_transition")
    {
        let tr_peak = low_res_tr
            .transition_peak_bytes(domain)
            .map_err(|error| crate::WorkerError::InvalidPayload(format!("{route_id}: {error}")))?;
        pass0_peak_bytes = pass0_peak_bytes.max(tr_peak);
    }
    let transition_peak_bytes = request_live_set_plan
        .transitions
        .iter()
        .find(|tr| tr.transition_id == "pass0_to_pass1_pixel_round_trip")
        .map(|tr| tr.transition_peak_bytes(domain))
        .transpose()
        .map_err(|error| crate::WorkerError::InvalidPayload(format!("{route_id}: {error}")))?
        .unwrap_or(0);

    Ok(Eng2HiresFixLiveSetPricing {
        route_id: route_id.to_owned(),
        domain,
        pass0_width: base_width,
        pass0_height: base_height,
        pass1_width: hires_width,
        pass1_height: hires_height,
        pass0_reference_count,
        pass1_reference_count: 1,
        pass0_low_res_active: resolved_low_res.is_some(),
        pass1_low_res_active: false,
        pass0_enhance_active: false,
        pass1_enhance_active: enhance_active,
        pass0_use_pid,
        pass1_use_pid: false,
        pass0_peak_bytes,
        transition_peak_bytes,
        pass1_peak_bytes,
        request_live_set_plan,
        priced_domain_peak,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::{LoadShapeDeclarationResult, PrefixKvCacheDomain};
    use std::num::NonZeroU32;

    fn policy(offload: OffloadPolicy, shape: LoadShape) -> ExecutionPolicy {
        ExecutionPolicy {
            offload_policy: offload,
            load_shape: shape,
            load_shape_declaration_result: LoadShapeDeclarationResult::NotEvaluated,
        }
    }

    /// The policy a decision executes under — the accessor's rule, exercised directly.
    fn effective_policy(
        loaded: ExecutionPolicy,
        requested: ExecutionPolicy,
        decision: WarmPolicyDecision,
    ) -> ExecutionPolicy {
        if decision.grants_requested_policy() {
            requested
        } else {
            loaded
        }
    }

    fn resident_eager() -> ExecutionPolicy {
        policy(OffloadPolicy::Resident, LoadShape::EagerMaterialization)
    }

    fn staged_deferred() -> ExecutionPolicy {
        policy(
            OffloadPolicy::Sequential,
            LoadShape::DeferredMaterialization,
        )
    }

    #[test]
    fn identical_policies_are_unchanged_and_silent() {
        assert_eq!(
            decide_warm_policy(
                resident_eager(),
                resident_eager(),
                SourceReopenability::Reopenable,
                StagingAttestation::Implemented,
            ),
            WarmPolicyDecision::Unchanged
        );
    }

    #[test]
    fn a_declaration_only_difference_changes_no_execution() {
        let mut requested = resident_eager();
        requested.load_shape_declaration_result = LoadShapeDeclarationResult::Refused;
        let decision = decide_warm_policy(
            resident_eager(),
            requested,
            SourceReopenability::Reopenable,
            StagingAttestation::Implemented,
        );
        assert_eq!(
            decision,
            WarmPolicyDecision::ServedAsIs(ServedAsIsReason::DeclarationAuthorityOnly)
        );
        assert!(!decision.grants_requested_policy());
        assert_eq!(
            effective_policy(resident_eager(), requested, decision),
            resident_eager(),
            "a declaration marker must not become the executed policy"
        );
    }

    #[test]
    fn a_tighter_request_on_a_reopenable_source_is_granted_without_a_reload() {
        let decision = decide_warm_policy(
            resident_eager(),
            staged_deferred(),
            SourceReopenability::Reopenable,
            StagingAttestation::Implemented,
        );
        assert_eq!(decision, WarmPolicyDecision::Rematerialized);
        assert!(decision.grants_requested_policy());
        assert_eq!(
            effective_policy(resident_eager(), staged_deferred(), decision),
            staged_deferred()
        );
    }

    #[test]
    fn a_looser_request_is_served_under_the_admitted_loaded_policy() {
        // The memory-safety direction: admission was proved against the staged/deferred load, and
        // running fully resident would peak above it.
        let decision = decide_warm_policy(
            staged_deferred(),
            resident_eager(),
            SourceReopenability::Reopenable,
            StagingAttestation::Implemented,
        );
        assert_eq!(
            decision,
            WarmPolicyDecision::ServedAsIs(ServedAsIsReason::LoadedPolicyBoundsThePeak)
        );
        assert_eq!(
            effective_policy(staged_deferred(), resident_eager(), decision),
            staged_deferred()
        );
    }

    #[test]
    fn a_sideways_switch_that_trades_one_lever_for_the_other_is_not_granted() {
        // Equal containment rank, different levers. Nothing proves the swap stays under the admitted
        // peak, so the loaded shape wins.
        let loaded = policy(OffloadPolicy::Sequential, LoadShape::EagerMaterialization);
        let requested = policy(OffloadPolicy::Resident, LoadShape::DeferredMaterialization);
        assert_eq!(
            decide_warm_policy(
                loaded,
                requested,
                SourceReopenability::Reopenable,
                StagingAttestation::Implemented,
            ),
            WarmPolicyDecision::ServedAsIs(ServedAsIsReason::LoadedPolicyBoundsThePeak)
        );
    }

    #[test]
    fn a_non_reopenable_source_refuses_every_tighter_switch() {
        // Only switches that MOVE THE STAGING AXIS reach the source question; a load-shape-only
        // switch is refused earlier, for having no execution seam at all (see the test below).
        for requested in [
            staged_deferred(),
            policy(OffloadPolicy::Sequential, LoadShape::EagerMaterialization),
        ] {
            let decision = decide_warm_policy(
                resident_eager(),
                requested,
                SourceReopenability::SingleFileNotReopenable,
                StagingAttestation::Implemented,
            );
            assert_eq!(
                decision,
                WarmPolicyDecision::RefusedSwitch(RefusalReason::SourceNotReopenable),
                "requested {requested:?} against an imported single file"
            );
            assert!(!decision.grants_requested_policy());
            assert_eq!(
                effective_policy(resident_eager(), requested, decision),
                resident_eager()
            );
        }
    }

    #[test]
    fn a_non_reopenable_source_still_reports_a_looser_request_as_bounded_not_refused() {
        // The refusal must name the real obstacle. A looser request is declined because admission
        // bounds it, and it would be declined on a snapshot directory too.
        assert_eq!(
            decide_warm_policy(
                staged_deferred(),
                resident_eager(),
                SourceReopenability::SingleFileNotReopenable,
                StagingAttestation::Implemented,
            ),
            WarmPolicyDecision::ServedAsIs(ServedAsIsReason::LoadedPolicyBoundsThePeak)
        );
    }

    /// MINOR 2 (review cycle 2): a switch that tightens ONLY `LoadShape` is REFUSED, not reported as a
    /// served-as-is or a re-materialization.
    ///
    /// `OffloadPolicy` reaches the provider through the ladder's staged-residency selection, which the
    /// grant floors. `LoadShape` has no request-scoped selector at all, so granting such a switch would
    /// claim a re-materialization whose deferred half executed nowhere. Refusing names the real
    /// situation. Mutation sentinel: delete the guard in `decide_warm_policy` and this goes red.
    #[test]
    fn a_load_shape_only_switch_is_refused_for_having_no_execution_seam() {
        for (loaded, requested) in [
            (
                resident_eager(),
                policy(OffloadPolicy::Resident, LoadShape::DeferredMaterialization),
            ),
            (
                policy(OffloadPolicy::Sequential, LoadShape::EagerMaterialization),
                staged_deferred(),
            ),
        ] {
            // Both fail-closed signals admit it, so nothing else can be the cause of the refusal.
            let decision = decide_warm_policy(
                loaded,
                requested,
                SourceReopenability::Reopenable,
                StagingAttestation::Implemented,
            );
            assert_eq!(
                decision,
                WarmPolicyDecision::RefusedSwitch(RefusalReason::NoExecutionSeamForLoadShapeAlone),
                "load-shape-only {loaded:?} -> {requested:?} must be refused, never half-granted"
            );
            assert!(!decision.grants_requested_policy());
            assert_eq!(
                effective_policy(loaded, requested, decision),
                loaded,
                "a refused switch executes under the loaded policy"
            );
            assert_eq!(decision.reason(), "no_execution_seam_for_load_shape_alone");
        }
    }

    /// Every granted proposal moves the staging axis, so the ladder floor is the seam it executes
    /// through. This is the invariant `requires_staged_residency`'s debug assertion encodes.
    #[test]
    fn a_grant_always_requires_the_staged_residency_floor() {
        let decision = decide_warm_policy(
            resident_eager(),
            staged_deferred(),
            SourceReopenability::Reopenable,
            StagingAttestation::Implemented,
        );
        let proposal = WarmPolicyProposal::new(
            "fixture",
            decision,
            resident_eager(),
            staged_deferred(),
            SourceReopenability::Reopenable,
            StagingAttestation::Implemented,
        );
        assert!(proposal.requires_staged_residency());
        assert!(!WarmPolicyProposal::inert("fixture").requires_staged_residency());
    }

    /// The one-shot holder rations a `Copy` proposal across a multi-item job: the real decision goes to
    /// the first evaluation, every later item gets an inert one, so N images settle ONE decision.
    #[test]
    fn the_one_shot_holder_yields_the_real_proposal_exactly_once() {
        let granted = decide_warm_policy(
            resident_eager(),
            staged_deferred(),
            SourceReopenability::Reopenable,
            StagingAttestation::Implemented,
        );
        let mut once = WarmPolicyOnce::new(WarmPolicyProposal::new(
            "fixture",
            granted,
            resident_eager(),
            staged_deferred(),
            SourceReopenability::Reopenable,
            StagingAttestation::Implemented,
        ));
        let first = once.take();
        assert_eq!(first.decision(), granted);
        assert!(first.requires_staged_residency());
        assert!(first.reports());
        for item in 1..4 {
            let later = once.take();
            assert_eq!(
                later.decision(),
                granted,
                "item {item} must keep the grant: it is a fact about the resident generator, and \
                 dropping it would run later items at the peak the switch exists to avoid"
            );
            assert!(
                later.requires_staged_residency(),
                "item {item} must still be floored to staged candidates"
            );
            assert!(
                !later.reports(),
                "item {item} must not re-emit the one cache access's decision"
            );
        }
    }

    #[test]
    fn a_loaded_instance_whose_contract_omits_staging_is_not_offered_a_no_op_switch() {
        let decision = decide_warm_policy(
            resident_eager(),
            policy(OffloadPolicy::Sequential, LoadShape::EagerMaterialization),
            SourceReopenability::Reopenable,
            StagingAttestation::NotImplemented,
        );
        assert_eq!(
            decision,
            WarmPolicyDecision::ServedAsIs(ServedAsIsReason::LoadedContractDoesNotImplementStaging)
        );
    }

    #[test]
    fn a_staging_instance_grants_a_deferred_shape() {
        let decision = decide_warm_policy(
            resident_eager(),
            staged_deferred(),
            SourceReopenability::Reopenable,
            StagingAttestation::Implemented,
        );
        assert_eq!(decision, WarmPolicyDecision::Rematerialized);
    }

    #[test]
    fn every_outcome_reports_a_distinct_stable_reason() {
        // EXHAUSTIVE over both reason enums. The `match` below has no wildcard, so adding a variant
        // without listing it here is a compile error rather than a silently untested outcome — which is
        // what let five variants added across review cycles go unenumerated.
        fn served_as_is_variants() -> [ServedAsIsReason; 7] {
            let all = [
                ServedAsIsReason::DeclarationAuthorityOnly,
                ServedAsIsReason::LoadedPolicyBoundsThePeak,
                ServedAsIsReason::LoadedContractDoesNotImplementStaging,
                ServedAsIsReason::NoStagedCandidateForThisRequest,
                ServedAsIsReason::StagedCandidateDidNotFit,
                ServedAsIsReason::SelectionAlreadyStaged,
                ServedAsIsReason::RouteHasNoRequestScopedMemory,
            ];
            for reason in all {
                // Exhaustiveness anchor: extend `all` (and the array length) when a variant is added.
                match reason {
                    ServedAsIsReason::DeclarationAuthorityOnly
                    | ServedAsIsReason::LoadedPolicyBoundsThePeak
                    | ServedAsIsReason::LoadedContractDoesNotImplementStaging
                    | ServedAsIsReason::NoStagedCandidateForThisRequest
                    | ServedAsIsReason::StagedCandidateDidNotFit
                    | ServedAsIsReason::SelectionAlreadyStaged
                    | ServedAsIsReason::RouteHasNoRequestScopedMemory => {}
                }
            }
            all
        }
        fn refusal_variants() -> [RefusalReason; 2] {
            let all = [
                RefusalReason::SourceNotReopenable,
                RefusalReason::NoExecutionSeamForLoadShapeAlone,
            ];
            for reason in all {
                match reason {
                    RefusalReason::SourceNotReopenable
                    | RefusalReason::NoExecutionSeamForLoadShapeAlone => {}
                }
            }
            all
        }

        let mut all = vec![
            WarmPolicyDecision::Unchanged,
            WarmPolicyDecision::Rematerialized,
        ];
        all.extend(served_as_is_variants().map(WarmPolicyDecision::ServedAsIs));
        all.extend(refusal_variants().map(WarmPolicyDecision::RefusedSwitch));
        assert_eq!(
            all.len(),
            11,
            "every decision outcome must be enumerated here"
        );

        let reasons: std::collections::BTreeSet<&str> =
            all.iter().map(|decision| decision.reason()).collect();
        assert_eq!(
            reasons.len(),
            all.len(),
            "reasons must be 1:1 with outcomes"
        );
        assert_eq!(
            all.iter()
                .filter(|decision| decision.grants_requested_policy())
                .count(),
            1,
            "exactly one outcome may execute the requested policy"
        );
        for decision in &all {
            assert!(!decision.label().is_empty() && !decision.reason().is_empty());
            // The reason is a stable log token: snake_case, no whitespace, so a log filter written
            // against it keeps working.
            let reason = decision.reason();
            assert!(
                reason.chars().all(|c| c.is_ascii_lowercase() || c == '_'),
                "{reason:?} is not a stable snake_case token"
            );
        }
        // Labels partition the outcomes into the three the docs describe.
        let labels: std::collections::BTreeSet<&str> =
            all.iter().map(|decision| decision.label()).collect();
        assert_eq!(
            labels,
            [
                "rematerialized",
                "refused_switch",
                "served_as_is",
                "unchanged"
            ]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
        );
    }

    #[test]
    fn every_single_file_base_source_is_conservatively_not_reopenable() {
        let dir = tempfile::tempdir().expect("weights tempdir");
        assert_eq!(
            SourceReopenability::of_spec(&LoadSpec::new(WeightsSource::Dir(
                dir.path().to_path_buf()
            ))),
            SourceReopenability::Reopenable
        );
        let file = dir.path().join("model.safetensors");
        std::fs::write(&file, b"imported checkpoint bytes").expect("write single file");
        assert_eq!(
            SourceReopenability::of_spec(&LoadSpec::new(WeightsSource::File(file.clone()))),
            SourceReopenability::SingleFileNotReopenable,
            "an unprepared imported checkpoint cannot prove it reopens"
        );
        // A prepared pin does NOT lift the classification, and that is the load-bearing case: at the
        // pinned revision `mlx-gen-sdxl`'s fused-LDM Resident load obtains exactly such a pin, reads
        // through it once, drops it, and installs `Residency::resident`'s error-returning loaders. Its
        // contract still declares rung 1 implemented, so this proxy is the only thing between a grant
        // and an `Error::Unsupported` part-way through generation.
        let mut prepared = LoadSpec::new(WeightsSource::File(file.clone()));
        prepared
            .prepare_with_file_pins([
                gen_core::PinnedWeightsFile::pin(&file).expect("pin the single file")
            ])
            .expect("install the prepared pin");
        assert_eq!(
            SourceReopenability::of_spec(&prepared),
            SourceReopenability::SingleFileNotReopenable,
            "a pin proves the FILE re-reads, never that the provider kept a loader to use it"
        );
        assert_eq!(
            SourceReopenability::of_spec(&LoadSpec::new(WeightsSource::File(
                dir.path().join("absent.safetensors")
            ))),
            SourceReopenability::SingleFileNotReopenable
        );
    }

    #[test]
    fn an_inert_surface_selects_nothing_and_leaves_the_request_byte_identical() {
        let selection = select_execution_domains(&ExecutionSurface::default());
        assert_eq!(selection, ExecutionDomainSelection::default());
        assert!(selection.is_empty());
        let mut memory = GenerationMemory::default();
        selection.apply(&mut memory);
        assert_eq!(memory, GenerationMemory::default());
    }

    #[test]
    fn an_open_half_line_declaration_is_declared_but_unmeasured_so_nothing_is_selected() {
        let surface = ExecutionSurface {
            graph_eval_cadence_blocks: ExecutionValueDomain::ANY_POSITIVE,
            ffn_chunk_rows: ExecutionValueDomain::AtLeast(
                NonZeroU32::new(512).expect("nonzero floor"),
            ),
            cfg_batching: CfgBatchingDomain::Unsupported,
            prefix_kv_cache: PrefixKvCacheDomain::Unsupported,
        };
        assert_eq!(
            select_execution_domains(&surface),
            ExecutionDomainSelection::default(),
            "AtLeast declares a half-line; the corpus measures no point on it"
        );
    }

    #[test]
    fn a_multi_point_declaration_waits_for_evidence_that_does_not_exist_yet() {
        let surface = ExecutionSurface {
            graph_eval_cadence_blocks: ExecutionValueDomain::Candidates(vec![1, 2, 5, 10]),
            ffn_chunk_rows: ExecutionValueDomain::Candidates(vec![1024, 2048]),
            cfg_batching: CfgBatchingDomain::Modes(vec![
                CfgBatching::Batched,
                CfgBatching::Sequential,
            ]),
            prefix_kv_cache: PrefixKvCacheDomain::Unsupported,
        };
        assert_eq!(
            select_execution_domains(&surface),
            ExecutionDomainSelection::default()
        );
    }

    #[test]
    fn a_single_point_declaration_is_the_grid_and_is_selected() {
        let surface = ExecutionSurface {
            graph_eval_cadence_blocks: ExecutionValueDomain::Candidates(vec![4]),
            ffn_chunk_rows: ExecutionValueDomain::Candidates(vec![2048]),
            cfg_batching: CfgBatchingDomain::Modes(vec![CfgBatching::Batched]),
            prefix_kv_cache: PrefixKvCacheDomain::Unsupported,
        };
        let selection = select_execution_domains(&surface);
        assert_eq!(
            selection.graph_eval_cadence.map(GraphEvalCadence::blocks),
            Some(4)
        );
        assert_eq!(selection.ffn_chunk.map(FfnChunk::rows), Some(2048));
        assert_eq!(selection.cfg_batching, Some(CfgBatching::Batched));
        assert!(!selection.is_empty());
    }

    #[test]
    fn a_malformed_zero_candidate_is_dropped_rather_than_forwarded() {
        let surface = ExecutionSurface {
            graph_eval_cadence_blocks: ExecutionValueDomain::Candidates(vec![0]),
            ffn_chunk_rows: ExecutionValueDomain::Candidates(vec![0]),
            cfg_batching: CfgBatchingDomain::Unsupported,
            prefix_kv_cache: PrefixKvCacheDomain::Unsupported,
        };
        assert_eq!(
            select_execution_domains(&surface),
            ExecutionDomainSelection::default(),
            "zero is not a cadence or a chunk; the typed constructors refuse it"
        );
    }

    #[test]
    fn every_selected_value_passes_the_validation_that_would_otherwise_refuse_it() {
        // The property that keeps the worker off the provider's refusal path, over every declaration
        // shape gen-core can express — including a malformed zero candidate.
        for surface in [
            ExecutionSurface::default(),
            ExecutionSurface {
                graph_eval_cadence_blocks: ExecutionValueDomain::Candidates(vec![1]),
                ffn_chunk_rows: ExecutionValueDomain::Candidates(vec![1]),
                cfg_batching: CfgBatchingDomain::Modes(vec![CfgBatching::Sequential]),
                prefix_kv_cache: PrefixKvCacheDomain::Unsupported,
            },
            ExecutionSurface {
                graph_eval_cadence_blocks: ExecutionValueDomain::Candidates(vec![0]),
                ffn_chunk_rows: ExecutionValueDomain::Candidates(vec![0]),
                cfg_batching: CfgBatchingDomain::Unsupported,
                prefix_kv_cache: PrefixKvCacheDomain::Unsupported,
            },
            ExecutionSurface {
                graph_eval_cadence_blocks: ExecutionValueDomain::ANY_POSITIVE,
                ffn_chunk_rows: ExecutionValueDomain::Candidates(vec![64, 128]),
                cfg_batching: CfgBatchingDomain::Modes(vec![CfgBatching::Batched]),
                prefix_kv_cache: PrefixKvCacheDomain::Unsupported,
            },
        ] {
            let selection = select_execution_domains(&surface);
            let mut memory = GenerationMemory::default();
            selection.apply(&mut memory);
            surface
                .validate("planner_property", Some(&memory))
                .expect("a planned selection must pass the provider's own validation");
        }
    }

    #[test]
    fn a_selection_never_unsets_a_value_another_layer_already_chose() {
        let mut memory = GenerationMemory {
            cfg_batching: Some(CfgBatching::Batched),
            ..Default::default()
        };
        ExecutionDomainSelection::default().apply(&mut memory);
        assert_eq!(memory.cfg_batching, Some(CfgBatching::Batched));
    }

    #[test]
    fn peak_containment_orders_the_four_shapes() {
        assert_eq!(peak_containment_rank(resident_eager()), 0);
        assert_eq!(peak_containment_rank(staged_deferred()), 2);
        for middle in [
            policy(OffloadPolicy::Sequential, LoadShape::EagerMaterialization),
            policy(OffloadPolicy::Resident, LoadShape::DeferredMaterialization),
        ] {
            assert_eq!(peak_containment_rank(middle), 1);
        }
    }

    /// Epic 25899: on a ladder that IS a plain budget comparison, the rung-for-rung planner answers
    /// exactly what gen-core's `PrefixKvCacheMode::select` answers — cached when shed + cache fits,
    /// prefill when only the shed demand fits, refuse when neither — at every boundary, including
    /// the exact fits `MemoryBudget::fits` accepts.
    ///
    /// *Mutations that red this:* returning `Cached` without asking the same-rung check; reporting
    /// `Prefill` for a refused request; dropping the shed result on a prefill admission.
    #[test]
    fn plan_prefix_kv_cache_agrees_with_gen_core_select_on_a_plain_budget() {
        let shed = 1_000u64;
        let cache = 300u64;
        for total in [0, shed - 1, shed, shed + cache - 1, shed + cache, u64::MAX] {
            let budget = gen_core::MemoryBudget {
                total_bytes: total,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            };
            let (admitted, plan) = plan_prefix_kv_cache(
                Some(cache),
                budget.fits(shed).then_some(shed),
                Option::is_some,
                |shed, extra| {
                    let shed = shed.expect("only an admitted shed rung is re-graded");
                    budget.fits(shed + extra).then_some(Some(shed + extra))
                },
            );
            let expected = PrefixKvCacheMode::select(budget, shed, cache);
            assert_eq!(plan.map(|plan| plan.mode), expected, "total={total}");
            match expected {
                Some(PrefixKvCacheMode::Cached) => assert_eq!(admitted, Some(shed + cache)),
                Some(PrefixKvCacheMode::Prefill) => assert_eq!(admitted, Some(shed)),
                None => assert_eq!(admitted, None, "refused exactly as without the cache"),
            }
            if let Some(plan) = plan {
                assert_eq!(plan.priced_bytes, cache);
            }
        }
        // No pricing function: the shed result untouched, no same-rung check, no plan.
        let (admitted, plan) = plan_prefix_kv_cache(None, Some(shed), Option::is_some, |_, _| {
            panic!("a provider with no cache is never re-graded")
        });
        assert_eq!((admitted, plan), (Some(shed), None));
    }

    /// The rung rule: the cached check is asked about the shed admission's OWN rung, and never
    /// runs for a refused request.
    ///
    /// *Mutations that red this:* handing the check anything but the shed result; running it for a
    /// refused request; skipping it (an admitted shed rung then never becomes `Cached`).
    #[test]
    fn plan_prefix_kv_cache_re_grades_only_the_shed_admissions_own_rung() {
        let mut asked = Vec::new();
        let (result, plan) =
            plan_prefix_kv_cache(Some(7), Some("staged"), Option::is_some, |shed, extra| {
                asked.push((*shed, extra));
                Some(Some("staged+cache"))
            });
        assert_eq!(
            asked,
            vec![(Some("staged"), 7)],
            "the shed rung, at the surcharge"
        );
        assert_eq!(result, Some("staged+cache"));
        assert_eq!(plan.map(|plan| plan.mode), Some(PrefixKvCacheMode::Cached));

        let (result, plan) =
            plan_prefix_kv_cache(Some(7), Some("resident"), Option::is_some, |_, _| None);
        assert_eq!(result, Some("resident"), "the same rung, shed");
        assert_eq!(plan.map(|plan| plan.mode), Some(PrefixKvCacheMode::Prefill));

        let (result, plan) =
            plan_prefix_kv_cache(Some(7), None::<&str>, Option::is_some, |_, _| {
                panic!("a refused request is never re-graded")
            });
        assert_eq!((result, plan), (None, None));
    }

    /// Non-destructive `PreparedMemoryExecution::apply_to_request`: an admitted `Cached` selection
    /// survives a Resident execution (`execution.memory = None`) while `execution_domains` stay
    /// intact on existing `Some` blocks and absent numeric blocks remain `None`.
    #[test]
    fn prepared_memory_execution_apply_to_request_preserves_cache_without_manufacturing_other_domains(
    ) {
        let mut execution = gen_core::PreparedMemoryExecution::from_contract(
            &gen_core::MemoryProviderContract::compatibility_default(
                "test_provider",
                gen_core::MemoryBackendRealization::MlxMetal {
                    bounded_wired_residency: false,
                    lazy_or_mmap_materialization: true,
                    explicit_evaluation_and_synchronization: true,
                    cache_eviction: true,
                },
            ),
            &gen_core::MemoryRunContext {
                selection: gen_core::MemorySelection {
                    strategy: gen_core::MemoryStrategy::Resident,
                    parameters: Default::default(),
                    tier: gen_core::MemoryNumericTier {
                        precision: gen_core::Precision::Bf16,
                        quant: None,
                        component_precision_floors: &[],
                    },
                },
                optimization_authority: gen_core::MemoryOptimizationAuthority::Resident,
                calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
                calibration_fingerprint: String::new(),
                load_shape: gen_core::LoadShape::EagerMaterialization,
                mode: gen_core::MemoryMode::TextToImage,
                has_reference: false,
                use_pid: false,
                has_phases: false,
                geometry: gen_core::MemoryGeometry {
                    width: 1024,
                    height: 1024,
                    batch: 1,
                    frames: 1,
                    reference_count: 0,
                },
                reference_resources: None,
                overlay: None,
                budget: gen_core::MemoryBudget {
                    total_bytes: 16,
                    committed_bytes: 0,
                    reclaimable_bytes: 0,
                    reserved_headroom_bytes: 0,
                },
                predicted_peak_bytes: 8,
                cache_state: gen_core::MemoryCacheState::Cold,
                evidence_revision: "test".into(),
                low_res_start: None,
            },
        )
        .expect("resident execution prepares");
        execution.memory = None;

        let mut request = gen_core::GenerationRequest {
            memory: Some(GenerationMemory {
                prefix_kv_cache: Some(PrefixKvCacheMode::Cached),
                ..Default::default()
            }),
            ..Default::default()
        };
        execution.apply_to_request(&mut request);
        let memory = request.memory.expect("the cached selection needs a block");
        assert_eq!(memory.prefix_kv_cache, Some(PrefixKvCacheMode::Cached));
        assert_eq!(
            memory.cfg_batching, None,
            "a numeric domain is not invented onto a resident block"
        );

        let mut request = gen_core::GenerationRequest::default();
        execution.apply_to_request(&mut request);
        assert!(
            request.memory.is_none(),
            "no block is manufactured when neither ladder nor caller set one"
        );

        execution.memory = Some(GenerationMemory {
            stage_residency: true,
            ..Default::default()
        });
        let mut request = gen_core::GenerationRequest {
            memory: Some(GenerationMemory {
                cfg_batching: Some(CfgBatching::Batched),
                prefix_kv_cache: Some(PrefixKvCacheMode::Cached),
                ..Default::default()
            }),
            ..Default::default()
        };
        execution.apply_to_request(&mut request);
        let merged = request
            .memory
            .expect("staged execution preserves caller domains");
        assert!(merged.stage_residency);
        assert_eq!(merged.cfg_batching, Some(CfgBatching::Batched));
        assert_eq!(merged.prefix_kv_cache, Some(PrefixKvCacheMode::Cached));
    }

    /// The negative-branch input the cache pricing doubles on: a non-empty negative prompt AND a
    /// scale above 1.0, either axis.
    #[test]
    fn the_negative_branch_needs_both_a_negative_prompt_and_a_live_scale() {
        assert!(evaluates_negative_branch("blurry", Some(4.0), None));
        assert!(evaluates_negative_branch("blurry", None, Some(2.5)));
        assert!(!evaluates_negative_branch("blurry", Some(1.0), None));
        assert!(!evaluates_negative_branch("   ", Some(4.0), None));
        assert!(!evaluates_negative_branch("blurry", None, None));
    }

    /// Only the 2.1 ids are priced, only while the provider declares `Cached`, and on macOS the
    /// figure is the linked MLX provider's own derivation for the tier being loaded (q8/q4 compute
    /// in f32, so their cache is twice bf16's).
    #[test]
    fn prefix_kv_cache_surcharge_is_the_linked_providers_and_only_for_its_ids() {
        let declared = ExecutionSurface {
            prefix_kv_cache: PrefixKvCacheDomain::Modes(PrefixKvCacheMode::ALL.to_vec()),
            ..ExecutionSurface::default()
        };
        let price = |engine: &str, surface: &ExecutionSurface, quant| {
            prefix_kv_cache_surcharge_bytes(engine, surface, quant, 2048, 2048, 3, true)
        };
        assert_eq!(price("flux2_dev", &declared, None), None, "not a 2.1 id");
        assert_eq!(
            price("qwen_image_2_1_turbo", &ExecutionSurface::default(), None),
            None,
            "a provider that does not declare the cache is not priced for it"
        );
        #[cfg(target_os = "macos")]
        {
            use crate::inference_runtime::mlx::memory_helpers::qwen_image_2_1 as provider;
            for (quant, tier) in [
                (None, provider::quant::Tier::Bf16),
                (Some(gen_core::Quant::Q8), provider::quant::Tier::Q8),
                (Some(gen_core::Quant::Q4), provider::quant::Tier::Q4),
            ] {
                let expected = provider::memory_strategy::derived::prefix_kv_cache_demand_bytes(
                    tier, 2048, 2048, 3, true,
                );
                for engine in ["qwen_image_2_1", "qwen_image_2_1_turbo"] {
                    assert_eq!(price(engine, &declared, quant), Some(expected), "{engine}");
                }
            }
            assert!(
                price("qwen_image_2_1", &declared, Some(gen_core::Quant::Q8)).unwrap()
                    > price("qwen_image_2_1", &declared, None).unwrap(),
                "a packed tier computes in f32, so its cache costs more than bf16's"
            );
        }
    }

    /// The job-record shape (`docs/observability.md`): what was selected and priced, what ran,
    /// its bytes, and an overflow's two figures; nothing at all for a provider with no cache.
    #[test]
    fn prefix_kv_cache_record_carries_the_selection_the_path_and_the_overflow() {
        assert_eq!(prefix_kv_cache_record(None, None), None);
        let report = gen_core::PrefixKvCacheReport {
            path: PrefixKvCacheMode::Prefill,
            cache_bytes: 0,
            overflow: Some(gen_core::PrefixKvCacheOverflow {
                actual_bytes: 900,
                priced_bytes: 800,
            }),
        };
        let record = prefix_kv_cache_record(
            Some(PrefixKvCachePlan {
                mode: PrefixKvCacheMode::Cached,
                priced_bytes: 800,
            }),
            Some(&report),
        )
        .expect("recorded");
        assert_eq!(
            record,
            serde_json::json!({
                "selected": "cached",
                "pricedBytes": 800,
                "path": "prefill",
                "cacheBytes": 0,
                "overflow": { "actualBytes": 900, "pricedBytes": 800 },
            })
        );
    }
}

/// Corpus-replay acceptance for the execution planner (sc-18317).
///
/// Replays the requests the SHIPPED evidence already describes — the promoted calibration bundle and
/// the manifest's admitted/refused decode-quality rows — through the planner and asserts two things:
/// the selections are stable, and every one of them is inside the declared domain the provider would
/// validate. No measurement is taken and no GPU is touched: every input is a checked-in artifact or a
/// weights-free registry descriptor.
#[cfg(test)]
mod corpus_replay_tests {
    use super::*;
    use gen_core::PrefixKvCacheDomain;
    use sceneworks_core::memory_calibration::load_packaged_bundle;
    use serde_json::Value;

    /// The four execution-domain keys, in the spellings a calibration `parameters` block would use
    /// if the corpus ever grew one. `prefixKvCache` joined at epic 25899: the cache is priced from
    /// the provider's derived surcharge, never from a calibration parameter, so a measured record
    /// naming it would need the planner's pricing rule revisited first.
    const EXECUTION_DOMAIN_KEYS: [&str; 4] = [
        "graphEvalCadence",
        "ffnChunk",
        "cfgBatching",
        "prefixKvCache",
    ];

    fn shipped_manifest() -> Value {
        sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc")
            .expect("builtin.models.jsonc parses")
            .clone()
    }

    /// The premise the "unmeasured ⇒ leave unset" rule rests on: no shipped measurement describes an
    /// execution domain, on either side of the evidence system.
    ///
    /// Asserted as a SHAPE — "no row names one of these keys" — not as a population count, so a
    /// re-collection that widens or narrows a sweep does not disturb it. If a future capture DOES add
    /// one of these axes, this goes red with the exact key, which is the signal that
    /// [`single_declared_value`] may start honoring a measured grid point.
    #[test]
    fn no_shipped_measurement_names_an_execution_domain_axis() {
        // sc-22738: the packaged bundle no longer has a "stale" load state to step aside for —
        // currency is a re-capture signal for the probe tooling, not a load-time demotion — so
        // every shipped record is replayed unconditionally.
        let bundle = load_packaged_bundle().expect("the packaged bundle parses");
        for record in &bundle.records {
            for key in record.strategy.parameters.keys() {
                assert!(
                    !EXECUTION_DOMAIN_KEYS.contains(&key.as_str()),
                    "calibration record {} names execution-domain parameter {key:?}; the planner's \
                     unmeasured-domain rule must be revisited before this can ship",
                    record.id
                );
            }
        }

        let manifest = shipped_manifest();
        for model in manifest["models"].as_array().expect("manifest models") {
            let model_id = model["id"].as_str().unwrap_or("(unnamed)");
            for backend in ["mlx", "candle"] {
                let Some(calibrations) = model[backend]["calibrations"].as_array() else {
                    continue;
                };
                for calibration in calibrations {
                    let Some(parameters) = calibration["parameters"].as_object() else {
                        continue;
                    };
                    for key in parameters.keys() {
                        assert!(
                            !EXECUTION_DOMAIN_KEYS.contains(&key.as_str()),
                            "{model_id}/{backend} calibration names execution-domain parameter \
                             {key:?}"
                        );
                    }
                }
            }
        }
    }

    /// Every geometry the shipped decode-quality corpus admits or refuses, replayed as a request.
    ///
    /// The ladder parameters come from the row itself, so these are the exact request shapes P9
    /// measured. The planner must leave every one of them untouched (it owns only the three execution
    /// domains) and must not add a value the provider would refuse.
    fn decode_quality_request_memories() -> Vec<(String, GenerationMemory)> {
        let manifest = shipped_manifest();
        let mut out = Vec::new();
        for model in manifest["models"].as_array().expect("manifest models") {
            let model_id = model["id"].as_str().unwrap_or("(unnamed)").to_owned();
            for backend in ["mlx", "candle"] {
                let Some(implementations) =
                    model[backend]["memoryStrategyContract"]["implementations"].as_array()
                else {
                    continue;
                };
                for implementation in implementations {
                    let Some(policies) =
                        implementation["parameterRanges"]["decodeGeometryPolicies"].as_array()
                    else {
                        continue;
                    };
                    for policy in policies {
                        let kind = policy["disposition"]["kind"].as_str().unwrap_or_default();
                        // Both dispositions are replayed on purpose. A refused row is a request the
                        // ladder must NOT bound, and the planner must be just as inert on it.
                        let engages_decode = kind == "admitted";
                        out.push((
                            format!(
                                "{model_id}/{backend}/{kind}/{}x{}",
                                policy["geometry"]["width"], policy["geometry"]["height"]
                            ),
                            GenerationMemory {
                                stage_residency: false,
                                tile_vae_decode: engages_decode,
                                decode_tile_edge: engages_decode
                                    .then(|| policy["tileEdge"].as_u64())
                                    .flatten()
                                    .and_then(|edge| u32::try_from(edge).ok()),
                                decode_overlap: engages_decode
                                    .then(|| policy["overlap"].as_u64())
                                    .flatten()
                                    .and_then(|overlap| u32::try_from(overlap).ok()),
                                ..Default::default()
                            },
                        ));
                    }
                }
            }
        }
        out
    }

    #[test]
    fn the_shipped_decode_quality_corpus_yields_replayable_requests() {
        // Shape, not population: the corpus must be reachable at all, or the replay below is vacuous
        // and would pass for the wrong reason.
        assert!(
            !decode_quality_request_memories().is_empty(),
            "no decode-quality rows were reachable from the shipped manifest"
        );
    }

    /// The planner is idempotent and deterministic over every shipped request shape.
    ///
    /// Runs against every declaration shape gen-core can express rather than only the registry's, so
    /// the property holds on a host with no backend linked too.
    #[test]
    fn replayed_requests_get_stable_selections_that_never_disturb_the_ladder() {
        let surfaces = [
            ExecutionSurface::default(),
            ExecutionSurface {
                graph_eval_cadence_blocks: ExecutionValueDomain::ANY_POSITIVE,
                ffn_chunk_rows: ExecutionValueDomain::ANY_POSITIVE,
                cfg_batching: CfgBatchingDomain::Unsupported,
                prefix_kv_cache: PrefixKvCacheDomain::Unsupported,
            },
            ExecutionSurface {
                graph_eval_cadence_blocks: ExecutionValueDomain::Unsupported,
                ffn_chunk_rows: ExecutionValueDomain::Unsupported,
                cfg_batching: CfgBatchingDomain::Modes(vec![CfgBatching::Batched]),
                prefix_kv_cache: PrefixKvCacheDomain::Unsupported,
            },
            ExecutionSurface {
                graph_eval_cadence_blocks: ExecutionValueDomain::Candidates(vec![8]),
                ffn_chunk_rows: ExecutionValueDomain::Candidates(vec![2048]),
                cfg_batching: CfgBatchingDomain::Modes(vec![CfgBatching::Sequential]),
                prefix_kv_cache: PrefixKvCacheDomain::Unsupported,
            },
        ];
        for (label, baseline) in decode_quality_request_memories() {
            for surface in &surfaces {
                let selection = select_execution_domains(surface);
                assert_eq!(
                    selection,
                    select_execution_domains(surface),
                    "{label}: the selection must not depend on when it is asked"
                );

                let mut planned = baseline;
                selection.apply(&mut planned);
                let mut twice = planned;
                selection.apply(&mut twice);
                assert_eq!(
                    twice, planned,
                    "{label}: applying a plan twice must be inert"
                );

                assert_eq!(
                    (
                        planned.stage_residency,
                        planned.tile_vae_decode,
                        planned.chunk_attention,
                        planned.stream_transformer_blocks,
                        planned.decode_tile_edge,
                        planned.decode_overlap,
                        planned.attention_chunk_size,
                        planned.transformer_window_size,
                        planned.transformer_window_component,
                    ),
                    (
                        baseline.stage_residency,
                        baseline.tile_vae_decode,
                        baseline.chunk_attention,
                        baseline.stream_transformer_blocks,
                        baseline.decode_tile_edge,
                        baseline.decode_overlap,
                        baseline.attention_chunk_size,
                        baseline.transformer_window_size,
                        baseline.transformer_window_component,
                    ),
                    "{label}: the planner owns only the three execution domains"
                );

                surface
                    .validate(&label, Some(&planned))
                    .unwrap_or_else(|error| {
                        panic!("{label}: the provider would refuse the planned request: {error}")
                    });
            }
        }
    }

    /// Against the REGISTRY this host links: no shipped provider refuses what the planner selects for
    /// it, and the selection stays inside its declared domain.
    ///
    /// This is the test that proves the worker never triggers `Capabilities::validate_request`'s
    /// execution-domain refusal in production — the refusal path exists, is exercised upstream, and
    /// must remain unreachable from here.
    #[cfg(native_lane)]
    #[test]
    fn no_registered_provider_refuses_what_the_planner_selects_for_it() {
        let mut declaring = 0usize;
        let mut providers = 0usize;
        for registration in crate::inference_runtime::media().generators() {
            let descriptor = (registration.descriptor)();
            let surface = &descriptor.capabilities.execution;
            providers += 1;
            if !surface.is_inert() {
                declaring += 1;
                assert!(
                    surface.declaration_errors().is_empty(),
                    "{} publishes a malformed execution surface: {:?}",
                    descriptor.id,
                    surface.declaration_errors()
                );
            }
            let selection = select_execution_domains(surface);
            if let Some(cadence) = selection.graph_eval_cadence {
                assert!(
                    surface.graph_eval_cadence_blocks.accepts(cadence.blocks()),
                    "{}: selected cadence {} is outside {}",
                    descriptor.id,
                    cadence.blocks(),
                    surface.graph_eval_cadence_blocks.describe()
                );
            }
            if let Some(chunk) = selection.ffn_chunk {
                assert!(
                    surface.ffn_chunk_rows.accepts(chunk.rows()),
                    "{}: selected chunk {} is outside {}",
                    descriptor.id,
                    chunk.rows(),
                    surface.ffn_chunk_rows.describe()
                );
            }
            if let Some(mode) = selection.cfg_batching {
                assert!(
                    surface.cfg_batching.accepts(mode),
                    "{}: selected cfg_batching {} is outside {}",
                    descriptor.id,
                    mode.label(),
                    surface.cfg_batching.describe()
                );
            }
            // Replay every shipped decode-quality request shape through this provider's own
            // validation, so the planner's selection is graded by the code that would refuse it.
            for (label, baseline) in decode_quality_request_memories() {
                let mut planned = baseline;
                selection.apply(&mut planned);
                surface
                    .validate(descriptor.id, Some(&planned))
                    .unwrap_or_else(|error| {
                        panic!(
                            "{}/{label}: provider refusal reachable: {error}",
                            descriptor.id
                        )
                    });
            }
        }
        assert!(
            providers > 0,
            "the linked registry published no generators, so this replay proved nothing"
        );
        // Shape, not a pinned population: at least one shipped provider must declare an execution
        // surface, or the planner has nothing to select from and the assertions above are vacuous.
        assert!(
            declaring > 0,
            "no linked provider declares an execution surface; sc-18317's planner has no reachable \
             input on this backend"
        );
    }

    #[test]
    fn nag_workspace_prices_the_selected_geometry_batch_references_and_largest_pass() {
        let payload = serde_json::json!({"model":"fixture","prompt":"p","advanced":{"nag":{"negativePrompt":"negative"}},
            "modelManifestEntry":{"id":"fixture","nag":{"defaultGuidance":0,"cfgOffGuidance":0,"workspace":{
                "hiddenSize":16,"intermediateSize":32,"textEmbeddingWidth":8,"maxTextTokens":100,"maxEditTextTokens":200,
                "activationElementBytes":4,"imagePatchEdge":16}}}});
        let obj = payload.as_object().unwrap();
        let mut request =
            sceneworks_core::image_request::ImageRequest::from_resolved(obj, obj).unwrap();
        let base = request_nag_workspace_bytes(&request, 256, 256, 1);
        assert!(base > 0 && base < u64::MAX);
        assert_eq!(request_nag_workspace_bytes(&request, 256, 256, 2), base * 2);
        let high = request_nag_workspace_bytes(&request, 512, 512, 1);
        assert!(high > base);
        assert_eq!(
            request_hires_nag_workspace_bytes(&request, 256, 256, Some((512, 512)), 1),
            high
        );
        request.mode = "edit_image".into();
        request.source_asset_id = Some("source".into());
        let edit = request_nag_workspace_bytes(&request, 256, 256, 1);
        assert!(edit > base);
        request.reference_asset_ids = vec!["one".into(), "two".into()];
        assert!(request_nag_workspace_bytes(&request, 256, 256, 1) > edit);
        request.model_manifest_entry.remove("nag");
        assert_eq!(request_nag_workspace_bytes(&request, 256, 256, 1), u64::MAX);
        let mut bypass = payload;
        bypass["advanced"]["nag"] = serde_json::json!({"alpha":0});
        let obj = bypass.as_object().unwrap();
        let bypass = sceneworks_core::image_request::ImageRequest::from_resolved(obj, obj).unwrap();
        assert_eq!(request_nag_workspace_bytes(&bypass, 512, 512, 4), 0);
    }

    /// SW-7523 review: the NAG reservation prices the reference images a request CARRIES, whatever
    /// its mode. A no-pose `character_image` with identity references packs the same reference rows
    /// (and the same reference-bearing negative prefix) as the equivalent `edit_image`, so the two
    /// reserve the same bytes; it used to price zero references outside `edit_image`.
    #[test]
    fn nag_reservation_counts_carried_references_in_every_mode() {
        let request = |body: serde_json::Value| {
            let mut payload = serde_json::json!({"model":"fixture","prompt":"p",
                "advanced":{"nag":{"negativePrompt":"negative"}},
                "modelManifestEntry":{"id":"fixture","nag":{"defaultGuidance":1,"cfgOffGuidance":1,"workspace":{
                    "hiddenSize":16,"intermediateSize":32,"textEmbeddingWidth":8,"maxTextTokens":100,
                    "maxEditTextTokens":200,"activationElementBytes":4,"imagePatchEdge":16}}}});
            payload
                .as_object_mut()
                .unwrap()
                .extend(body.as_object().unwrap().clone());
            let obj = payload.as_object().unwrap();
            sceneworks_core::image_request::ImageRequest::from_resolved(obj, obj).unwrap()
        };
        let reserve = |body| request_nag_workspace_bytes(&request(body), 512, 512, 1);
        let text = reserve(serde_json::json!({"mode":"text_to_image"}));
        assert!(text > 0 && text < u64::MAX);

        // One reference: an edit's source, a character's singular identity, a one-entry list.
        let edit = reserve(serde_json::json!({"mode":"edit_image","sourceAssetId":"face"}));
        assert!(edit > text, "a carried reference adds its rows");
        for body in [
            serde_json::json!({"mode":"character_image","referenceAssetId":"face"}),
            serde_json::json!({"mode":"character_image","referenceAssetIds":["face"]}),
            serde_json::json!({"mode":"edit_image","referenceAssetIds":["face"]}),
        ] {
            assert_eq!(reserve(body.clone()), edit, "{body}");
        }

        // Several identity references reserve exactly what the same edit reference set does.
        let edit_many =
            reserve(serde_json::json!({"mode":"edit_image","referenceAssetIds":["a","b","c"]}));
        assert!(edit_many > edit);
        assert_eq!(
            reserve(
                serde_json::json!({"mode":"character_image","referenceAssetIds":["a","b","c"]})
            ),
            edit_many
        );
        // The Image Editor names its working image twice (leading the list and as the source):
        // one image, one set of rows. A distinct source adds its own.
        assert_eq!(
            reserve(serde_json::json!({"mode":"edit_image","sourceAssetId":"a",
                "referenceAssetIds":["a","b","c"]})),
            edit_many
        );
        assert!(
            reserve(serde_json::json!({"mode":"edit_image","sourceAssetId":"d",
                "referenceAssetIds":["a","b","c"]}))
                > edit_many
        );
        // The count is the request's, never its mode's: a reference-free request prices none.
        assert_eq!(reserve(serde_json::json!({"mode":"character_image"})), text);
        assert_eq!(
            request_reference_image_count(&request(serde_json::json!({"mode":"character_image",
                "referenceAssetIds":["a","b"],"referenceAssetId":"c","maskAssetId":"m"}))),
            3
        );
    }

    /// SW-7523: the pre-load image reservation (`request_hires_pag_workspace_bytes`, the figure the
    /// Candle admission adds above the NAG-off peak) charges the declared NAG workspace exactly once
    /// while NAG is active, priced by the engine's shared default, and nothing when it is inactive.
    #[test]
    fn image_reservation_charges_active_nag_once_and_inactive_nag_never() {
        let payload = |nag: serde_json::Value| {
            serde_json::json!({"model":"fixture","prompt":"p","advanced":{"nag":nag},
                "modelManifestEntry":{"id":"fixture","nag":{"defaultGuidance":3.5,"cfgOffGuidance":0,"workspace":{
                    "hiddenSize":64,"intermediateSize":128,"textEmbeddingWidth":32,"maxTextTokens":512,
                    "maxEditTextTokens":1024,"activationElementBytes":2,"imagePatchEdge":16}}}})
        };
        let request = |nag| {
            let value = payload(nag);
            let obj = value.as_object().unwrap();
            sceneworks_core::image_request::ImageRequest::from_resolved(obj, obj).unwrap()
        };
        let active = request(serde_json::json!({"negativePrompt":"blur","phi":4}));
        let inactive = request(serde_json::json!({"negativePrompt":"blur","phi":0}));
        let reserved_active =
            request_hires_pag_workspace_bytes(&active, 512, 512, 8, None, 1, None);
        let reserved_inactive =
            request_hires_pag_workspace_bytes(&inactive, 512, 512, 8, None, 1, None);
        assert_eq!(
            reserved_inactive, 0,
            "no PAG and no active NAG reserve nothing"
        );

        let workspace = gen_core::NagWorkspace {
            hidden_size: 64,
            intermediate_size: 128,
            text_embedding_width: 32,
            max_text_tokens: 512,
            max_edit_text_tokens: 1024,
            activation_element_bytes: 2,
            image_patch_edge: 16,
        };
        let capability = gen_core::NagCapability::new(0.0, 0.0).with_workspace(workspace);
        let expected = capability
            .incremental_workspace_bytes(512, 512, None, 1, 512, 512, 0)
            .expect("declared workspace prices a request");
        assert!(expected > 0);
        assert_eq!(reserved_active, expected);
        // The engine's shared default agrees with the worker's pre-load figure.
        let config = active
            .resolved_nag_with_capability(Some(&capability), Some(0.0))
            .expect("CFG-off NAG resolves")
            .expect("an active config");
        assert_eq!(
            declared_nag_workspace_bytes(capability, config.clone(), 512, 512, 1, 0).unwrap(),
            Some(expected)
        );
        // SW-7523 review: an image product riding a video engine route declares
        // video rows; its still lane renders one frame, so it prices one frame instead of being
        // refused for an unset clip length (which would fail every NAG still closed).
        let video = capability.with_video_rows(gen_core::NagVideoRows {
            frame_stride: 4,
            temporal_patch: 1,
            max_guided_frames: 0,
        });
        let one_frame = video
            .incremental_workspace_bytes(512, 512, Some(1), 1, 512, 512, 0)
            .expect("declared workspace prices a one-frame still");
        assert_eq!(
            declared_nag_workspace_bytes(video, config, 512, 512, 1, 0).unwrap(),
            Some(one_frame)
        );
    }

    #[test]
    fn pag_workspace_prices_the_executed_schedule_prefix() {
        let mut pag = gen_core::PagConfig {
            scale: 1.5,
            layers: Some(vec![2]),
            start: Some(0.9375),
            stop: Some(0.95),
            adaptive_scale: None,
        };
        let active = pag_workspace_bytes_for_prefix(512, 512, 1, 31, 32, None, Some(&pag));
        assert!(active > 0, "step 30/32 lies in the active range");
        assert_eq!(
            active,
            pag_workspace_bytes(512, 512, 1, 32, None, Some(&pag))
        );
        assert_eq!(pag_workspace_bytes(512, 512, 1, 31, None, Some(&pag)), 0);

        pag.start = Some(0.96);
        pag.stop = Some(1.0);
        assert_eq!(
            pag_workspace_bytes_for_prefix(512, 512, 1, 31, 32, None, Some(&pag)),
            0,
            "step 31/32 is outside the executed prefix"
        );
        assert!(pag_workspace_bytes(512, 512, 1, 31, None, Some(&pag)) > 0);
    }

    #[test]
    fn pag_workspace_bytes_is_zero_when_inert_and_scales_monotonically_when_active() {
        let cap = gen_core::PagCapability {
            num_blocks: 8,
            block_domain: std::borrow::Cow::Borrowed("joint_blocks"),
            default_layers: vec![2, 5],
            default_start: 0.05,
            default_stop: 0.85,
            recommended_scale: 1.5,
            max_scale: 10.0,
        };
        assert_eq!(pag_workspace_bytes(1024, 1024, 1, 28, Some(&cap), None), 0);

        let scale_zero = gen_core::PagConfig {
            scale: 0.0,
            layers: None,
            start: None,
            stop: None,
            adaptive_scale: None,
        };
        assert_eq!(
            pag_workspace_bytes(1024, 1024, 1, 28, Some(&cap), Some(&scale_zero)),
            0
        );

        // Window narrower than step grid -> active_steps == 0 -> 0 bytes
        let empty_window = gen_core::PagConfig {
            scale: 1.5,
            layers: Some(vec![2]),
            start: Some(0.90),
            stop: Some(0.95),
            adaptive_scale: None,
        };
        assert_eq!(
            pag_workspace_bytes(1024, 1024, 1, 4, Some(&cap), Some(&empty_window)),
            0
        );

        let active = gen_core::PagConfig {
            scale: 1.5,
            layers: Some(vec![2, 5]),
            start: Some(0.05),
            stop: Some(0.85),
            adaptive_scale: None,
        };
        let b512 = pag_workspace_bytes(512, 512, 1, 28, Some(&cap), Some(&active));
        let b1024 = pag_workspace_bytes(1024, 1024, 1, 28, Some(&cap), Some(&active));
        let b1024_batch2 = pag_workspace_bytes(1024, 1024, 2, 28, Some(&cap), Some(&active));
        assert!(b512 > 0);
        assert_eq!(b1024, b512 * 4);
        assert_eq!(b1024_batch2, b1024 * 2);

        // Hires-fix where PAG intersects the 28-step base pass ([0.90, 0.95)) but misses the
        // 4-step refinement grid must still reserve the base-pass PAG workspace rather than 0.
        assert_eq!(
            pag_workspace_bytes(1024, 1024, 1, 28, Some(&cap), Some(&empty_window)),
            b1024
        );
        assert_eq!(
            hires_pag_workspace_bytes(
                1024,
                1024,
                28,
                Some((1536, 1536, 4)),
                1,
                Some(&cap),
                Some(&empty_window),
            ),
            b1024
        );
        // When both passes execute PAG, the larger refinement geometry dominates.
        let b1536 = pag_workspace_bytes(1536, 1536, 1, 4, Some(&cap), Some(&active));
        assert!(b1536 > b1024);
        assert_eq!(
            hires_pag_workspace_bytes(
                1024,
                1024,
                28,
                Some((1536, 1536, 4)),
                1,
                Some(&cap),
                Some(&active),
            ),
            b1536
        );
    }

    #[test]
    fn sw_6942_b4_mem4_mem5_low_res_start_worker_admission_and_scope_lifecycle() {
        use gen_core::{
            AdmissionAdjustmentCandidate, EquivalentAdmissionRefusal, EvidencePeakBasis,
            FeatureClass, LowResStartSpec, LowResTransitionAdmissionRefusal,
            LowResTransitionPricingPosture, LowResTransitionSixBufferCeiling, MemoryBudget,
            MemoryPhase, MemoryStrategy, NoopPhaseObserver, RecordedPhaseLifecycleEvent,
            CANDLE_FLUX1_DEV_Q4_1024_CONDITIONAL_LOW_RES_PEAK_BYTES,
            CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
            FLUX1_LOW_RES_1024_SIX_BUFFER_CEILING_BYTES,
        };

        // 1. MEM-4: equivalent-only admission rejects TrajectoryApproximation (`low_res_start`),
        // Diagnostic, and quant-tier changes even when they would fit a smaller budget.
        let non_equivalent_low_res = AdmissionAdjustmentCandidate {
            id: "auto_enable_low_res_start".into(),
            feature_class: FeatureClass::Recipe,
            strategy: MemoryStrategy::Resident,
            changes_quantization_tier: false,
            alters_recipe_trajectory: true,
            incremental_peak_bytes: 1_000,
        };
        let non_equivalent_diagnostic = AdmissionAdjustmentCandidate {
            id: "auto_enable_diagnostic".into(),
            feature_class: FeatureClass::Diagnostic,
            strategy: MemoryStrategy::Resident,
            changes_quantization_tier: false,
            alters_recipe_trajectory: false,
            incremental_peak_bytes: 1_000,
        };
        let non_equivalent_quant = AdmissionAdjustmentCandidate {
            id: "auto_downtier_q4".into(),
            feature_class: FeatureClass::Equivalent,
            strategy: MemoryStrategy::Resident,
            changes_quantization_tier: true,
            alters_recipe_trajectory: false,
            incremental_peak_bytes: 1_000,
        };
        let equivalent_staged = AdmissionAdjustmentCandidate {
            id: "staged_residency".into(),
            feature_class: FeatureClass::Equivalent,
            strategy: MemoryStrategy::StagedResidency,
            changes_quantization_tier: false,
            alters_recipe_trajectory: false,
            incremental_peak_bytes: 10_000,
        };
        assert!(
            gen_core::validate_equivalent_admission_candidate(&non_equivalent_low_res).is_err()
        );
        assert!(
            gen_core::validate_equivalent_admission_candidate(&non_equivalent_diagnostic).is_err()
        );
        assert!(gen_core::validate_equivalent_admission_candidate(&non_equivalent_quant).is_err());
        assert!(gen_core::validate_equivalent_admission_candidate(&equivalent_staged).is_ok());

        let tight_budget = MemoryBudget {
            total_bytes: 5_000,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        };
        let candidates = [
            non_equivalent_low_res,
            non_equivalent_diagnostic,
            non_equivalent_quant,
            equivalent_staged,
        ];
        assert_eq!(
            gen_core::select_equivalent_only_admission(tight_budget, &candidates).unwrap_err(),
            EquivalentAdmissionRefusal::InsufficientEquivalentAdjustments {
                effective_budget_bytes: 5_000,
                lowest_equivalent_peak_bytes: Some(10_000),
                forbidden_candidates_skipped: vec![
                    "auto_enable_low_res_start".into(),
                    "auto_enable_diagnostic".into(),
                    "auto_downtier_q4".into(),
                ],
            }
        );

        let fitting_budget = MemoryBudget {
            total_bytes: 10_000,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        };
        let chosen =
            gen_core::select_equivalent_only_admission(fitting_budget, &candidates).unwrap();
        assert_eq!(chosen.id, "staged_residency");

        // 2. B4 (§6.12): Six-buffer fp32 transition workspace ceiling at 512x512 -> 1024x1024
        // (2 * 262,144 + 4 * 1,048,576 = 4,718,592 B) and exact-fit / one-byte-under witness on
        // the SC-15823 Candle flux1_dev q4 1024x1024 T2I fixture (17,651,074,970 B ordinary peak).
        let spec = LowResStartSpec::new(4, Some(0.5));
        let resolved = spec
            .resolve_geometry(
                "flux1_dev",
                1024,
                1024,
                8,
                FLUX1_VAE_SPATIAL_SCALE,
                FLUX1_PATCH_SIZE,
                16,
                256,
            )
            .unwrap();
        assert_eq!((resolved.low_width, resolved.low_height), (512, 512));
        assert_eq!((resolved.full_width, resolved.full_height), (1024, 1024));

        let six_buffer = LowResTransitionSixBufferCeiling::compute(
            &resolved,
            1,
            FLUX1_LATENT_CHANNELS,
            FLUX1_VAE_SPATIAL_SCALE,
        )
        .unwrap();
        assert_eq!(six_buffer.reduced_latent_fp32_bytes, 262_144);
        assert_eq!(six_buffer.full_latent_fp32_bytes, 1_048_576);
        assert_eq!(
            six_buffer.total_six_buffer_ceiling_bytes,
            FLUX1_LOW_RES_1024_SIX_BUFFER_CEILING_BYTES
        );
        assert_eq!(six_buffer.total_six_buffer_ceiling_bytes, 4_718_592);
        assert_eq!(
            CANDLE_FLUX1_DEV_Q4_1024_CONDITIONAL_LOW_RES_PEAK_BYTES,
            17_655_793_562
        );

        let basis = EvidencePeakBasis::WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES;
        let exact_receipt = evaluate_worker_low_res_transition_admission(
            "flux1_dev",
            CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
            basis,
            MemoryBudget {
                total_bytes: 17_655_793_562,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            Some(&resolved),
            1,
            &LowResTransitionPricingPosture::ConditionalSixBufferIncrement,
        )
        .expect("exact equality 17,655,793,562 B must admit");
        assert!(exact_receipt.low_res_active);
        assert_eq!(exact_receipt.transition_delta_bytes, 4_718_592);
        assert_eq!(exact_receipt.required_peak_bytes, 17_655_793_562);

        let one_byte_below = evaluate_worker_low_res_transition_admission(
            "flux1_dev",
            CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
            basis,
            MemoryBudget {
                total_bytes: 17_655_793_561,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            Some(&resolved),
            1,
            &LowResTransitionPricingPosture::ConditionalSixBufferIncrement,
        )
        .unwrap_err();
        assert_eq!(
            one_byte_below,
            LowResTransitionAdmissionRefusal::ExceedsEffectiveBudget {
                route_id: "flux1_dev".into(),
                required_peak_bytes: 17_655_793_562,
                effective_budget_bytes: 17_655_793_561,
                deficit_bytes: 1,
            }
        );

        // 3. B4 (§6.12) real-evidence fail-closed posture: when a cell only records an
        // unclassified whole-request high-water mark without a qualified bound, opted-in
        // `low_res_start` is refused with a typed reason before load while ordinary T2I
        // (`low_res_plan: None`) remains completely unchanged!
        let unqualified_refusal = evaluate_worker_low_res_transition_admission(
            "flux1_dev",
            CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
            basis,
            MemoryBudget {
                total_bytes: 24 * 1024 * 1024 * 1024,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            Some(&resolved),
            1,
            &LowResTransitionPricingPosture::UnqualifiedRealEvidence,
        )
        .unwrap_err();
        assert!(matches!(
            unqualified_refusal,
            LowResTransitionAdmissionRefusal::UnpricedTransitionIncrementsOnWholeRequestEvidence {
                ordinary_t2i_peak_bytes: 17_651_074_970,
                six_buffer_ceiling_bytes: 4_718_592,
                ..
            }
        ));

        let ordinary_unchanged = evaluate_worker_low_res_transition_admission(
            "flux1_dev",
            CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
            basis,
            MemoryBudget {
                total_bytes: CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            None,
            1,
            &LowResTransitionPricingPosture::UnqualifiedRealEvidence,
        )
        .expect("ordinary T2I must remain completely unchanged");
        assert!(!ordinary_unchanged.low_res_active);
        assert_eq!(ordinary_unchanged.transition_delta_bytes, 0);
        assert_eq!(
            ordinary_unchanged.required_peak_bytes,
            CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES
        );

        // 4. First-cohort (`flux1_schnell` and `flux1_dev`) conservative bound qualification:
        assert_eq!(
            low_res_start_workspace_bytes("flux1_dev", 1024, 1024, 1, 8, None).unwrap(),
            0
        );
        for route in ["flux1_schnell", "flux1_dev"] {
            let trace = qualify_first_cohort_low_res_transition_bound(
                route,
                CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
                basis,
                &resolved,
                1,
            )
            .unwrap();
            let delta = trace.total_incremental_bytes_above_ordinary().unwrap();
            assert!(delta > FLUX1_LOW_RES_1024_SIX_BUFFER_CEILING_BYTES);
            assert_eq!(
                low_res_start_workspace_bytes(route, 1024, 1024, 1, 8, Some(&spec)).unwrap(),
                delta
            );
            let bounded_peak = trace.total_bounded_peak_bytes().unwrap();
            let posture = LowResTransitionPricingPosture::QualifiedConservativeBound(trace);
            let admitted = evaluate_worker_low_res_transition_admission(
                route,
                CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
                basis,
                MemoryBudget {
                    total_bytes: bounded_peak,
                    committed_bytes: 0,
                    reclaimable_bytes: 0,
                    reserved_headroom_bytes: 0,
                },
                Some(&resolved),
                1,
                &posture,
            )
            .unwrap();
            assert_eq!(admitted.required_peak_bytes, bounded_peak);
            assert!(evaluate_worker_low_res_transition_admission(
                route,
                CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
                basis,
                MemoryBudget {
                    total_bytes: bounded_peak - 1,
                    committed_bytes: 0,
                    reclaimable_bytes: 0,
                    reserved_headroom_bytes: 0,
                },
                Some(&resolved),
                1,
                &posture,
            )
            .is_err());
        }

        // 5. MEM-5 per-phase `RenderPhaseIdentity` observer transitions:
        let descriptor = gen_core::ModelDescriptor {
            id: "flux1_dev",
            family: "flux1",
            backend: "test",
            modality: gen_core::Modality::Image,
            capabilities: gen_core::Capabilities {
                min_size: 256,
                max_size: 2048,
                ..Default::default()
            },
            denoiser_output_latent_space: Some(&gen_core::FLUX1_LATENT_SPACE),
            control_kinds: None,
            encoder_contract: None,
            required_components: &[],
        };
        let mut req = gen_core::GenerationRequest {
            prompt: "test".into(),
            width: 1024,
            height: 1024,
            count: 1,
            steps: Some(8),
            ..Default::default()
        };
        req.features.low_res_start = Some(spec);
        let plan = gen_core::RenderPlan::base_image(
            &descriptor,
            &req,
            gen_core::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 64,
                sampler: "euler",
                guidance: 3.5,
                sigmas: vec![1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.0],
                executed_steps: 8,
                capture_sigma: 0.0,
            },
        )
        .unwrap();
        let mut observer = NoopPhaseObserver;
        let events = gen_core::trace_planned_low_res_phase_lifecycle(
            &plan,
            &gen_core::CancelFlag::new(),
            &mut observer,
            Some(4096),
            Some((0, 1)),
            Some((512, 128)),
        )
        .unwrap();
        let entered_phases: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                RecordedPhaseLifecycleEvent::EnterRenderPhase {
                    phase,
                    pass_index,
                    phase_index,
                    geometry,
                } => Some((
                    *phase,
                    *pass_index,
                    *phase_index,
                    geometry.width,
                    geometry.height,
                )),
                _ => None,
            })
            .collect();
        assert_eq!(
            entered_phases,
            vec![
                (MemoryPhase::Conditioning, 0, 0, 1024, 1024),
                (MemoryPhase::Denoise, 0, 0, 512, 512),
                (MemoryPhase::Denoise, 0, 1, 1024, 1024),
                (MemoryPhase::Decode, 0, 0, 1024, 1024),
            ]
        );
    }

    #[test]
    fn krea_hires_cuda_prices_untiled_encode_and_omits_empty_forward() {
        let ordinary = krea_hires_cuda_workspace((1024, 1024), 3, 6144, 16_384, 48, 1_000_000_000);
        let refined = krea_hires_cuda_workspace((2048, 2048), 0, 6144, 16_384, 48, 1_000_000_000);
        assert!(ordinary.forward_bytes > 0);
        assert_eq!(refined.forward_bytes, 0);
        assert!(refined.encode_bytes >= 2048 * 2048 * 96 * 4);
        assert!(refined.encode_bytes > ordinary.encode_bytes);
        assert!(refined.decode_bytes > 2048 * 2048 * 3);
    }

    #[test]
    fn krea_hires_prices_the_fitted_reference_in_its_memory_domain() {
        use gen_core::MemoryBudgetDomain::{DeviceVram, UnifiedMemory};
        let base = (512, 768);
        let refine = (1024, 1536);
        let price = |domain| {
            price_eng2_hires_fix_request_live_set_plan(
                "krea_2_turbo",
                domain,
                base.0,
                base.1,
                2,
                refine.0,
                refine.1,
                0,
                1,
                &[],
                None,
                false,
                false,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            )
            .unwrap()
        };
        let device = price(DeviceVram);
        let unified = price(UnifiedMemory);
        let reference_pixels = u64::from(refine.0) * u64::from(refine.1);
        assert_eq!(
            krea_hires_host_workspace_bytes(base, refine),
            reference_pixels * 27
        );
        assert_eq!(
            (device.pass0_reference_count, device.pass1_reference_count),
            (0, 1)
        );
        assert_eq!((device.pass1_width, device.pass1_height), refine);
        assert!(device.pass1_peak_bytes > reference_pixels * 12);
        assert!(device
            .request_live_set_plan
            .operations
            .iter()
            .all(|operation| operation.operation_id != "pass1_denoise"));
        assert!(unified.pass1_peak_bytes >= device.pass1_peak_bytes + reference_pixels * 24);
        assert!(unified.transition_peak_bytes >= krea_hires_pixel_workspace_bytes(base, refine));
        assert!(device.transition_peak_bytes < unified.transition_peak_bytes);
    }

    #[test]
    fn sw_6948_eng2_hires_fix_and_low_res_start_pass_scoped_live_set_admission_pricing() {
        use gen_core::{LowResStartSpec, MemoryBudgetDomain};

        let spec = LowResStartSpec::new(3, Some(0.5));

        // 1. Every ENG-2 route that admits low_res_start resolves a positive workspace bound
        // using its actual latent-space parameters (channels, spatial compression, packed vs unpacked).
        for route in [
            "flux1_schnell",
            "flux1_dev",
            "flux2_dev",
            "flux2_klein_4b",
            "flux2_klein_9b",
            "flux2_klein_9b_kv",
            "flux2_klein_9b_true_v2",
            "chroma1_hd",
            "chroma1_base",
            "chroma1_flash",
            "anima",
            "anima_base",
            "anima_aesthetic",
            "anima_turbo",
            "krea_2_turbo",
            "sd3_5_large",
            "sd3_5_large_turbo",
            "sd3_5_medium",
            "sana_1600m",
            "qwen_image",
            "qwen_image_2_1",
            "qwen_image_2_1_turbo",
            "z_image",
            "z_image_turbo",
            "z_image_edit",
            "kolors",
            "sdxl",
            "realvisxl",
            "illustrious_xl_v1",
            "illustrious_xl_v2",
        ] {
            let delta = low_res_start_workspace_bytes(route, 1024, 1024, 1, 8, Some(&spec))
                .unwrap_or_else(|e| panic!("{route}: must price low_res_start: {e}"));
            assert!(delta > 0, "{route}: delta must be positive");
            let with_m3_source = low_res_start_workspace_bytes_with_source(
                route,
                Some((1200, 700)),
                1024,
                768,
                1,
                6,
                Some(&spec),
            )
            .unwrap_or_else(|e| panic!("{route}: M3 img2img low_res_start must price: {e}"));
            let t2i_non_square =
                low_res_start_workspace_bytes(route, 1024, 768, 1, 6, Some(&spec)).unwrap();
            assert!(
                with_m3_source > t2i_non_square,
                "{route}: M3 plain img2img initial codec workspace must increase priced bytes above T2I"
            );
        }

        assert_eq!(
            eng2_low_res_architecture_params("qwen_image_2_1"),
            Some(Eng2LowResArchitectureParams {
                latent_channels: 64,
                vae_spatial_scale: 16,
                patch_size: 1,
                requires_multiple: 32,
                min_dim: 256,
                max_text_tokens: 512,
                head_dim: 128,
            })
        );
        // Qwen-Image 2.1 requires a multiple of 32 (64-ch /16 unpacked latent space):
        // 1008 is divisible by 16 (accepted by 16-ch /8 packed routes) but not by 32.
        let odd_scale = LowResStartSpec::new(2, Some(0.5));
        assert!(
            low_res_start_workspace_bytes("flux1_dev", 1008, 1008, 1, 8, Some(&odd_scale)).is_ok()
        );
        assert!(
            low_res_start_workspace_bytes("qwen_image_2_1", 1008, 1008, 1, 8, Some(&odd_scale))
                .is_err(),
            "qwen_image_2_1 must enforce requires_multiple=32 (1008 is divisible by 16, not 32)"
        );

        // Verify architecture-specific latent space scaling:
        // FLUX.2 (32-ch at /8) has 2x the 6-buffer ceiling of FLUX.1 / SD3.5 (16-ch at /8),
        // while Kolors / SDXL (4-ch at /8) has 1/4 the 6-buffer ceiling of 16-ch at /8,
        // and SANA (32-ch at /32 DC-AE) has 1/8 the 6-buffer ceiling of 16-ch at /8.
        let flux2_delta =
            low_res_start_workspace_bytes("flux2_dev", 1024, 1024, 1, 8, Some(&spec)).unwrap();
        let flux1_delta =
            low_res_start_workspace_bytes("flux1_dev", 1024, 1024, 1, 8, Some(&spec)).unwrap();
        let sd35_delta =
            low_res_start_workspace_bytes("sd3_5_medium", 1024, 1024, 1, 8, Some(&spec)).unwrap();
        let sdxl_delta =
            low_res_start_workspace_bytes("sdxl", 1024, 1024, 1, 8, Some(&spec)).unwrap();
        let sana_delta =
            low_res_start_workspace_bytes("sana_1600m", 1024, 1024, 1, 8, Some(&spec)).unwrap();
        assert!(flux2_delta > flux1_delta);
        assert!(flux1_delta > sd35_delta);
        assert!(sd35_delta > sdxl_delta);
        assert!(sdxl_delta > sana_delta);

        // Excluded ENG-5 routes (sana_sprint_1600m, boogu_image_turbo) must refuse low_res_start transition pricing.
        for excluded in ["sana_sprint_1600m", "boogu_image_turbo"] {
            assert!(
                low_res_start_workspace_bytes(excluded, 1024, 1024, 1, 8, Some(&spec)).is_err(),
                "{excluded} must refuse low_res_start transition pricing"
            );
        }

        // 2. Two-pass Hires.fix RequestLiveSetPlan pricing across pass 0, PixelRoundTrip transition,
        // and pass 1 (with low_res_start on pass 0 only, prompt enhancement on pass 1 only, and
        // single replacement reference on pass 1).
        for domain in [
            MemoryBudgetDomain::UnifiedMemory,
            MemoryBudgetDomain::DeviceVram,
        ] {
            let hires_dominated = price_eng2_hires_fix_request_live_set_plan(
                "flux2_dev",
                domain,
                512,
                512,
                6,
                1536,
                1536,
                8,
                1,
                &[(512, 512)],
                Some(&spec),
                true,
                false,
                512 * 1024 * 1024,
                4096 * 1024 * 1024,
                256 * 1024 * 1024,
                32 * 1024 * 1024,
                128 * 1024 * 1024,
                256 * 1024 * 1024,
                1024 * 1024 * 1024,
                64 * 1024 * 1024,
                256 * 1024 * 1024,
            )
            .expect("two-pass Hires.fix RequestLiveSetPlan pricing succeeds");

            assert!(hires_dominated.pass0_low_res_active);
            assert!(!hires_dominated.pass1_low_res_active);
            assert!(!hires_dominated.pass0_enhance_active);
            assert!(hires_dominated.pass1_enhance_active);
            assert_eq!(hires_dominated.pass0_reference_count, 1);
            assert_eq!(hires_dominated.pass1_reference_count, 1);
            assert!(!hires_dominated.pass1_use_pid);
            assert!(hires_dominated.transition_peak_bytes > 0);
            assert!(hires_dominated.pass1_peak_bytes > hires_dominated.pass0_peak_bytes);
            assert_eq!(
                hires_dominated.priced_domain_peak.request_peak_bytes,
                hires_dominated
                    .pass0_peak_bytes
                    .max(hires_dominated.transition_peak_bytes)
                    .max(hires_dominated.pass1_peak_bytes)
            );
            assert_eq!(
                hires_dominated.priced_domain_peak.dominant_stage_id,
                "pass1_denoise"
            );
            let pass0_low_res_delta = low_res_start_workspace_bytes_with_source(
                "flux2_dev",
                Some((512, 512)),
                512,
                512,
                1,
                6,
                Some(&spec),
            )
            .unwrap();
            assert!(
                hires_dominated.incremental_workspace_bytes_over_pass1_baseline(
                    128 * 1024 * 1024,
                    pass0_low_res_delta,
                ) >= pass0_low_res_delta
            );

            // When Pass 0 carries heavy multi-reference conditioning (e.g. 4 large references on
            // qwen_image_edit) that Pass 1 replaces with the single stretched pass-0 output, Pass 0
            // can dominate Pass 1 and the domain max captures Pass 0's peak!
            let pass0_dominated = price_eng2_hires_fix_request_live_set_plan(
                "qwen_image_edit",
                domain,
                1024,
                1024,
                8,
                1280,
                1280,
                6,
                1,
                &[(1536, 1536), (1536, 1536), (1536, 1536), (1536, 1536)],
                None,
                false,
                false,
                2048 * 1024 * 1024,
                2048 * 1024 * 1024,
                256 * 1024 * 1024,
                512 * 1024 * 1024,
                0,
                256 * 1024 * 1024,
                320 * 1024 * 1024,
                64 * 1024 * 1024,
                96 * 1024 * 1024,
            )
            .expect("multi-ref pass-0 Hires.fix pricing succeeds");

            assert_eq!(pass0_dominated.pass0_reference_count, 4);
            assert_eq!(pass0_dominated.pass1_reference_count, 1);
            assert!(pass0_dominated.pass0_peak_bytes > pass0_dominated.pass1_peak_bytes);
            assert_eq!(
                pass0_dominated.priced_domain_peak.request_peak_bytes,
                pass0_dominated.pass0_peak_bytes
            );
            assert_eq!(
                pass0_dominated.priced_domain_peak.dominant_stage_id,
                "pass0_conditioning"
            );
            assert_eq!(
                pass0_dominated.incremental_workspace_bytes_over_pass1_baseline(0, 0),
                pass0_dominated
                    .pass0_peak_bytes
                    .saturating_sub(pass0_dominated.pass1_peak_bytes)
            );
        }
    }
}
