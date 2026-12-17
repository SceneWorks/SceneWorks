//! Worker-owned, backend-neutral memory-strategy selection (sc-15449).
//!
//! Providers own capabilities and lifecycle hooks. Evidence owns measured request cells. The worker
//! owns live-budget arithmetic and the normative strategy order. Optimized candidates are admitted
//! only through gen-core's canonical evidence validator.
//!
//! Measurement currency is not a selector input (sc-22738, Michael's standing rule: the runtime
//! always behaves as if the measurement were valid). Between sc-18095 and sc-22738 a fully-verified
//! measured cell whose provider closure had moved was graded "stale" and widened by the backend's
//! recapture spread; that made a shared-engine fix — which touches nearly every closure — silently
//! move what a live request got. Now a measured cell is graded at its measured peak under every
//! closure, and neither [`RequestScope`] nor [`Candidate`] can carry a digest to compare. The probe
//! tooling (`scripts/stale-lane-report.mjs`, `measure-memory-catalog.mjs`) owns "what to
//! re-capture". Structural verdicts (`Invalid`, `OutOfEnvelope`, `CompositionMismatch`,
//! unverified conformance) still exclude.
//!
//! Estimate-backed candidates admit the full ladder (sc-18096, epic 18093 R1): a caller may
//! submit synthesized candidates ([`CandidateBasis::EstimateFittedCurve`] /
//! [`CandidateBasis::EstimateFloor`]) for implemented-but-unmeasured rungs. They are graded at
//! their peak widened by the backend's ESTIMATE margin, every structural exclusion still applies,
//! and any eligible measured candidate at the same rung supersedes them — the normative
//! precedence is measured > estimate.

use std::collections::BTreeSet;

use gen_core::{
    MemoryBackend, MemoryCleanupSemantics, MemoryEvidence, MemoryEvidenceDimension,
    MemoryEvidenceVerdict, MemoryGeometry, MemoryMode, MemoryNumericTier, MemoryProviderContract,
    MemorySelection, MemoryStrategy, MemoryStrategySupport,
};
use sceneworks_core::memory_calibration::StrategyRung;

use crate::ladder_margin_policy::{admission_allowance, AdmissionSubject};

#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) mod ideogram46;

/// Provider-owned reference demand, resolved BEFORE derive/fit and recomputed on warm cache hits.
/// No-reference callers preserve the legacy zero surcharge without probing a provider or its files.
#[cfg(any(test, native_lane))]
pub(crate) fn reference_workspace_bytes(
    provider_id: &str,
    spec: &gen_core::LoadSpec,
    resources: Option<&gen_core::MemoryReferenceResourceFacts>,
) -> crate::WorkerResult<u64> {
    if resources.is_none() {
        return Ok(0);
    }
    reference_workspace_bytes_using(
        crate::inference_runtime::media(),
        provider_id,
        spec,
        resources,
    )
}

// The pure MLX selector also compiles in the no-backend worker and CPU tests.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn reference_workspace_bytes_using(
    registry: &gen_core::ProviderRegistry,
    provider_id: &str,
    spec: &gen_core::LoadSpec,
    resources: Option<&gen_core::MemoryReferenceResourceFacts>,
) -> crate::WorkerResult<u64> {
    let Some(resources) = resources else {
        return Ok(0);
    };
    registry
        .reference_workspace_bytes(provider_id, spec, Some(resources))
        .map_err(|error| crate::provider_error(error, |error| crate::WorkerError::InvalidPayload(format!(
            "{provider_id}: cannot price the owned reference workload before admission: {error}"
        ))))?
        .ok_or_else(|| crate::WorkerError::InvalidPayload(format!(
            "{provider_id}: this native provider has no reference-workspace pricer. Upgrade the worker or choose a model with reference-memory pricing; unpriced references cannot be admitted."
        )))
}

/// Bridge a calibration receipt's persisted materialization shape to the gen-core contract type.
/// The two enums are the same axis; `sceneworks-core` keeps its own spelling because it
/// deliberately has no gen-core dependency.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn load_shape_from_receipt(
    key: sceneworks_core::memory_calibration::LoadShapeKey,
) -> gen_core::LoadShape {
    match key {
        sceneworks_core::memory_calibration::LoadShapeKey::EagerMaterialization => {
            gen_core::LoadShape::EagerMaterialization
        }
        sceneworks_core::memory_calibration::LoadShapeKey::DeferredMaterialization => {
            gen_core::LoadShape::DeferredMaterialization
        }
    }
}

/// Bridge a calibration receipt's rung spelling to the gen-core strategy it names.
pub(crate) const fn strategy_from_rung(rung: StrategyRung) -> MemoryStrategy {
    match rung {
        StrategyRung::Resident => MemoryStrategy::Resident,
        StrategyRung::StagedResidency => MemoryStrategy::StagedResidency,
        StrategyRung::BoundedDecode => MemoryStrategy::BoundedDecode,
        StrategyRung::BoundedAttention => MemoryStrategy::BoundedAttention,
        StrategyRung::BoundedTransformerResidency => MemoryStrategy::BoundedTransformerResidency,
    }
}

/// Canonical label a calibration binding and an evidence receipt both spell a rung with.
pub(crate) const fn rung_key(rung: StrategyRung) -> &'static str {
    match rung {
        StrategyRung::Resident => "resident",
        StrategyRung::StagedResidency => "staged_residency",
        StrategyRung::BoundedDecode => "bounded_decode",
        StrategyRung::BoundedAttention => "bounded_attention",
        StrategyRung::BoundedTransformerResidency => "bounded_transformer_residency",
    }
}

/// Parse one canonical rung label, the inverse of [`rung_key`].
pub(crate) fn rung_from_key(value: &str) -> Option<StrategyRung> {
    StrategyRung::ALL
        .into_iter()
        .find(|rung| rung_key(*rung) == value)
}

/// The composition a selection engages when a binding publishes no cheaper verified one.
///
/// Read through [`MemoryStrategy::engages`] — the contract's own defeasible cost-order policy seam —
/// rather than restated here as an ordinal `<=`. Restating it would let the two drift silently, and
/// the drift decides which strategy parameters a binding is obliged to name.
pub(crate) fn default_engaged_composition(rung: StrategyRung) -> Vec<StrategyRung> {
    let selection = strategy_from_rung(rung);
    StrategyRung::ALL
        .into_iter()
        .filter(|candidate| selection.engages(strategy_from_rung(*candidate)))
        .collect()
}

/// Validate a binding's declared `engagedRungs`, returning the composition to validate against.
///
/// Absent, the shared cost-order default applies, which is byte-identical to the pre-sc-17728
/// cumulative behaviour. Declared, it is authoritative — that is how a provider which implements
/// rung 4 while declaring rungs 2 and 3 `Missing` publishes evidence for the composition it actually
/// ran. The declaration is still closed: it must be canonical and unique, it must contain `resident`
/// and the selected rung, and it can never engage a rung costlier than the one it selected.
pub(crate) fn engaged_composition(
    rung: StrategyRung,
    declared: Option<&[StrategyRung]>,
) -> Result<Vec<StrategyRung>, String> {
    let Some(declared) = declared else {
        return Ok(default_engaged_composition(rung));
    };
    let unique = declared.iter().copied().collect::<BTreeSet<_>>();
    let canonical = StrategyRung::ALL
        .into_iter()
        .filter(|candidate| unique.contains(candidate))
        .collect::<Vec<_>>();
    if unique.len() != declared.len() || canonical != declared {
        return Err("engagedRungs must be a unique set in canonical ladder order".to_owned());
    }
    if !unique.contains(&StrategyRung::Resident) || !unique.contains(&rung) {
        return Err(format!(
            "engagedRungs must contain resident and the selected rung {}",
            rung_key(rung)
        ));
    }
    if let Some(costlier) = declared.iter().find(|candidate| **candidate > rung) {
        return Err(format!(
            "engagedRungs cannot engage {}, which is costlier than the selected rung {}",
            rung_key(*costlier),
            rung_key(rung)
        ));
    }
    Ok(canonical)
}

/// Numeric strategy parameters an engaged composition must name, with their minimums.
///
/// A rung the composition does not engage owns no parameter, so naming one is an error rather than
/// harmless noise — the same rule gen-core's `validate_selected_parameters` applies to a runtime
/// selection, keyed on engagement rather than on the selected rung's ordinal.
pub(crate) fn required_numeric_parameters(engaged: &[StrategyRung]) -> Vec<(&'static str, u32)> {
    let mut required = Vec::new();
    if engaged.contains(&StrategyRung::BoundedDecode) {
        required.push(("decodeTileEdge", 1));
        required.push(("decodeOverlap", 0));
    }
    if engaged.contains(&StrategyRung::BoundedAttention) {
        required.push(("attentionChunkSize", 1));
    }
    if engaged.contains(&StrategyRung::BoundedTransformerResidency) {
        required.push(("transformerWindowSize", 1));
    }
    required
}

/// Typed [`MemoryMode`] for a canonical worker mode-key label, `as_key(from(key)) == key` for every
/// input, so evidence written before sc-16583 typed the field compares identically. Shared by the
/// MLX fit gate and the candle memory-strategy lane, which key evidence cells by the same labels.
pub(crate) fn memory_mode_from_mode_key(key: &str) -> MemoryMode {
    match key {
        "text_to_image" => MemoryMode::TextToImage,
        "image_to_image" => MemoryMode::ImageToImage,
        "edit" => MemoryMode::Edit,
        other => MemoryMode::Other(other.to_owned()),
    }
}

/// Preserve every resource-bearing admission through execution, including Resident: its reference
/// facts are a provider safety bound, not an optional optimization. Legacy resource-free Resident
/// contexts retain their established sentinel behavior.
#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
pub(crate) fn executable_context(
    engine_id: &str,
    context: gen_core::MemoryRunContext,
) -> Option<gen_core::MemoryRunContext> {
    (context.reference_resources.is_some()
        || context.selection.strategy.is_optimized()
        || matches!(
            engine_id,
            "ideogram_4"
                | "ideogram_4_turbo"
                | "sana_1600m"
                | "sana_sprint_1600m"
                | "sd3_5_large"
                | "sd3_5_large_turbo"
                | "sd3_5_medium"
        ))
    .then_some(context)
}

/// Execute one provider request through the adopted safety/lifecycle seam. A created scope receives
/// exactly one explicit terminal outcome; its Drop remains only a panic/unwind backstop.
///
/// This is also where the typed execution domains are planned onto the request (sc-18317): every
/// image and video generation on either backend passes through here, including the no-context early
/// return, so one call site covers the MLX fit gate, the candle memory strategy, and every bespoke
/// control/edit lane that assembles its own `GenerationRequest`.
pub fn generate_with_scope(
    generator: &dyn gen_core::Generator,
    request: &mut gen_core::GenerationRequest,
    context: Option<&gen_core::MemoryRunContext>,
    on_progress: &mut dyn FnMut(gen_core::Progress),
) -> gen_core::Result<gen_core::GenerationOutput> {
    run_with_scope(
        generator,
        request,
        context,
        None,
        on_progress,
        |generator, request, execution, on_progress| match execution {
            Some(execution) => generator
                .generate_with_memory_execution(request, Some(execution), None, on_progress)?
                .generation
                .output
                .ok_or_else(|| {
                    gen_core::Error::Unsupported(format!(
                        "{}: generation produced no output",
                        generator.descriptor().id
                    ))
                }),
            None => generator.generate(request, on_progress),
        },
    )
}

/// [`generate_with_scope`] through [`gen_core::Generator::generate_with_memory_execution`]
/// (`generate_with_report` when unconstrained) (sc-25681): the same handle lifecycle, returning the
/// render's non-fatal warnings with its output.
pub fn generate_with_scope_report(
    generator: &dyn gen_core::Generator,
    request: &mut gen_core::GenerationRequest,
    context: Option<&gen_core::MemoryRunContext>,
    on_progress: &mut dyn FnMut(gen_core::Progress),
) -> gen_core::Result<gen_core::GenerationReport> {
    run_with_scope(
        generator,
        request,
        context,
        None,
        on_progress,
        |generator, request, execution, on_progress| match execution {
            Some(execution) => Ok(generator
                .generate_with_memory_execution(request, Some(execution), None, on_progress)?
                .generation),
            None => generator.generate_with_report(request, on_progress),
        },
    )
}

/// Drive a pre-load FLUX.1 plan through the same admitted execution handle as ordinary generation.
/// The runner receives the immutable [`gen_core::PreparedMemoryExecution`], so its phase observer
/// stays bound to the real request lifecycle; this worker remains the single owner of
/// `apply_to_request` and terminal `finish`.
pub fn generate_with_scope_report_planned(
    generator: &dyn gen_core::Generator,
    request: &mut gen_core::GenerationRequest,
    plan: &gen_core::RenderPlan,
    context: Option<&gen_core::MemoryRunContext>,
    on_progress: &mut dyn FnMut(gen_core::Progress),
) -> gen_core::Result<gen_core::GenerationReport> {
    run_with_scope(
        generator,
        request,
        context,
        Some(plan),
        on_progress,
        |generator, request, execution, on_progress| {
            generator.generate_planned_with_memory_execution(
                request,
                plan,
                execution,
                None,
                on_progress,
            )
        },
    )
}

/// [`generate_with_scope_report_planned`] through
/// [`gen_core::Generator::generate_planned_with_execution`]: the same pre-load plan and admitted
/// execution handle, returning the provider's completed execution identity for this same attempt.
pub fn generate_with_scope_execution_report_planned(
    generator: &dyn gen_core::Generator,
    request: &mut gen_core::GenerationRequest,
    plan: &gen_core::RenderPlan,
    context: Option<&gen_core::MemoryRunContext>,
    on_progress: &mut dyn FnMut(gen_core::Progress),
) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
    run_with_scope(
        generator,
        request,
        context,
        Some(plan),
        on_progress,
        |generator, request, execution, on_progress| {
            generator.generate_planned_with_execution(request, plan, execution, None, on_progress)
        },
    )
}

/// Preserve the admitted execution handle while returning the provider's completed
/// execution identity with its generated output.
pub fn generate_with_scope_execution_report(
    generator: &dyn gen_core::Generator,
    request: &mut gen_core::GenerationRequest,
    context: Option<&gen_core::MemoryRunContext>,
    on_progress: &mut dyn FnMut(gen_core::Progress),
) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
    run_with_scope(
        generator,
        request,
        context,
        None,
        on_progress,
        |generator, request, execution, on_progress| match execution {
            Some(execution) => generator.generate_with_memory_execution(
                request,
                Some(execution),
                None,
                on_progress,
            ),
            None => generator.generate_with_execution_report(request, on_progress),
        },
    )
}

/// Bind the loaded policy and the memory controls applied by the provider's single execution
/// handle to the plan that supplied the admission geometry. Keep finish and poison handling
/// under the same owner as ordinary generation.
#[cfg(native_lane)]
pub(crate) fn generate_video_with_scope_execution_report(
    generator: &dyn gen_core::Generator,
    request: &mut gen_core::GenerationRequest,
    context: Option<&gen_core::MemoryRunContext>,
    plan: &gen_core::VideoRenderPlan,
    spec: &gen_core::LoadSpec,
    on_progress: &mut dyn FnMut(gen_core::Progress),
) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
    run_with_scope(
        generator,
        request,
        context,
        None,
        on_progress,
        |generator, request, execution, progress| {
            let bound = plan.bind_admission(spec, context, request)?;
            generator
                .generate_video_planned_with_execution(request, &bound, execution, None, progress)
        },
    )
}

/// Keep the physical-window memory policy active on the provider owner thread for the
/// continuous render. The provider windows entry validates its own scene semantics.
#[cfg(native_lane)]
pub(crate) fn generate_video_windows_with_scope(
    generator: &dyn gen_core::Generator,
    request: &mut gen_core::GenerationRequest,
    context: Option<&gen_core::MemoryRunContext>,
    native_workspace_bytes: u64,
    job: &gen_core::video_windows::VideoWindowRequest,
    sink: &mut dyn gen_core::video_windows::VideoWindowSink,
    on_progress: &mut dyn FnMut(gen_core::Progress),
) -> gen_core::Result<gen_core::video_windows::VideoWindowRun> {
    // Candle's window entry adds its actual device delta to the active context and
    // rechecks fit. Supply the admitted physical-window base once. MLX computes
    // the native base and workspace independently of this scoped context.
    let provider_context = context
        .filter(|_| native_workspace_bytes != 0)
        .map(|context| {
            let mut provider = context.clone();
            provider.predicted_peak_bytes = provider
                .predicted_peak_bytes
                .checked_sub(native_workspace_bytes)
                .ok_or_else(|| {
                    gen_core::Error::Msg("Window workspace exceeds the admitted video peak.".into())
                })?;
            Ok::<_, gen_core::Error>(provider)
        })
        .transpose()?;
    let mut protection = request
        .extensions
        .h3
        .as_mut()
        .and_then(|h3| h3.protection.take());
    let result = run_with_scope(
        generator,
        request,
        provider_context.as_ref().or(context),
        None,
        on_progress,
        |generator, request, _, progress| {
            if let Some(protection) = protection.take() {
                request.extensions.h3_mut().protection = Some(protection);
            }
            generator.generate_video_windows(request, job, sink, progress)
        },
    );
    if let Some(protection) = protection {
        request.extensions.h3_mut().protection = Some(protection);
    }
    result
}

fn run_with_scope<T>(
    generator: &dyn gen_core::Generator,
    request: &mut gen_core::GenerationRequest,
    context: Option<&gen_core::MemoryRunContext>,
    plan: Option<&gen_core::RenderPlan>,
    on_progress: &mut dyn FnMut(gen_core::Progress),
    run: impl FnOnce(
        &dyn gen_core::Generator,
        &mut gen_core::GenerationRequest,
        Option<&gen_core::PreparedMemoryExecution>,
        &mut dyn FnMut(gen_core::Progress),
    ) -> gen_core::Result<T>,
) -> gen_core::Result<T> {
    // A reference render may never take the legacy no-context shortcut: that would erase the
    // provider's pre-load bound and bypass its safety check and request lifecycle.
    let has_flux3_references = request
        .extensions
        .flux3
        .as_ref()
        .is_some_and(|ext| ext.reference_output.is_some())
        || (sceneworks_core::image_request::flux3::is_model(generator.descriptor().id)
            && !request.conditioning.is_empty());
    if has_flux3_references
        && context
            .and_then(|context| context.reference_resources.as_ref())
            .is_none()
    {
        return Err(gen_core::Error::Unsupported(
            "FLUX.3 reference rendering requires its admitted reference resource context"
                .to_owned(),
        ));
    }
    let execution_domains =
        crate::execution_planner::plan_request_execution_domains(generator, request);
    if !execution_domains.is_empty() {
        tracing::info!(
            event = "execution_domains_selected",
            engine = generator.descriptor().id,
            graphEvalCadenceBlocks = execution_domains
                .graph_eval_cadence
                .map(gen_core::GraphEvalCadence::blocks),
            ffnChunkRows = execution_domains.ffn_chunk.map(gen_core::FfnChunk::rows),
            cfgBatching = execution_domains
                .cfg_batching
                .map(gen_core::CfgBatching::label),
            prefixKvCache = execution_domains
                .prefix_kv_cache
                .map(gen_core::PrefixKvCacheMode::label),
            "selected typed execution domains from the provider's declaration"
        );
    }
    let Some(context) = context else {
        return run(generator, request, None, on_progress);
    };
    if plan.is_none() {
        if let gen_core::MemorySafetyDecision::Reject { reason } =
            generator.memory_strategy_safety_check(context)
        {
            return Err(gen_core::Error::Unsupported(reason));
        }
    }
    let mut handle = generator.prepare_memory_execution(request, context, plan)?;
    if context.selection.strategy.is_optimized() && handle.is_none() {
        return Err(gen_core::Error::Unsupported(format!(
            "{} accepted an optimized memory-strategy selection without preparing a memory execution handle",
            generator.descriptor().id
        )));
    }
    if let Some(handle_ref) = handle.as_mut() {
        if let Err(error) = handle_ref.apply_to_request(request) {
            let handle = handle.take().expect("handle present");
            if matches!(error, gen_core::Error::ProcessPoisoned(_)) {
                // The provider has declared this process unsafe. Even Drop may submit backend
                // work, so leave the handle to OS process retirement and keep its first error.
                std::mem::forget(handle);
                return Err(error);
            }
            let message = error.to_string();
            let finished = crate::finish_scope(handle, |handle| {
                handle.finish(gen_core::MemoryRunOutcome::Error { message })
            });
            // A poisoned finish outranks the configuration error it was cleaning up after.
            return crate::combine_provider_outcomes(Err(error), finished);
        }
    }
    let applied = request.memory.unwrap_or_default();
    let component = if applied.stream_transformer_blocks {
        match applied.transformer_window_component.unwrap_or_default() {
            gen_core::TransformerComponent::Dit => "Dit",
            gen_core::TransformerComponent::TextEncoder => "TextEncoder",
            gen_core::TransformerComponent::Both => "Both",
        }
    } else {
        "none"
    };
    tracing::info!(
        event = "generation_memory_policy_applied",
        engine = generator.descriptor().id,
        strategy = ?context.selection.strategy,
        scope_configured = handle.is_some(),
        stage_residency = applied.stage_residency,
        stream_transformer_blocks = applied.stream_transformer_blocks,
        tile_vae_decode = applied.tile_vae_decode,
        chunk_attention = applied.chunk_attention,
        window_size = applied.transformer_window_size,
        window_component = component,
        "Provider execution configuration completed; fields describe the actual request handed to generate, not a requested scenario label"
    );
    let result = run(
        generator,
        request,
        handle.as_ref().map(gen_core::MemoryRunHandle::execution),
        on_progress,
    );
    if matches!(result, Err(gen_core::Error::ProcessPoisoned(_))) {
        // No finish, teardown or backend destructor after the provider reports a fatal process
        // state. The worker records this exact failure and the supervisor replaces the process.
        std::mem::forget(handle.take());
        return result;
    }
    if let Some(handle) = handle.take() {
        let outcome = match &result {
            Ok(_) => gen_core::MemoryRunOutcome::Complete,
            Err(gen_core::Error::Canceled) => gen_core::MemoryRunOutcome::Canceled,
            Err(error) => gen_core::MemoryRunOutcome::Error {
                message: error.to_string(),
            },
        };
        // A poisoned finish outranks every earlier outcome (a completed or canceled run included)
        // and its handle is forgotten, never dropped.
        let finished = crate::finish_scope(handle, |handle| handle.finish(outcome));
        return crate::combine_provider_outcomes(result, finished);
    }
    result
}

/// Exact request identity that one evidence cell must cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestScope<'a> {
    pub resolved_route: &'a str,
    pub backend: &'a str,
    pub tier: MemoryNumericTier,
    pub mode: &'a str,
    pub overlay: Option<&'a str>,
    pub geometry: MemoryGeometry,
    // There is deliberately no closure-digest field here (sc-22738). The request scope used to
    // carry the provider's LIVE compile-closure digest so the selector could grade a measured
    // candidate as "stale" and widen it; that made a shared-engine fix silently move what a live
    // request got. Currency is now a re-capture signal for the probe tooling only, and this type
    // cannot express it.
}

/// What produced a candidate's peak number (sc-18096, epic 18093 R1).
///
/// A measured candidate is backed by a calibration record. An estimate candidate was synthesized
/// by the caller for an implemented-but-unmeasured rung; the two estimate variants exist because
/// the binding-phase constraint
/// ([`crate::ladder_margin_policy::ESTIMATE_ADMISSION_REQUIRES_MEASURED_BINDING_PHASE`]) governs
/// only candidates extrapolated from a measured cell, and because admission telemetry must name
/// which basis carried a selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandidateBasis {
    /// Backed by a measured calibration record.
    Measured,
    /// Synthesized estimate extrapolated from a measured cell's per-phase peaks (sc-18096). The
    /// caller must have already honored the binding-phase constraint before submitting it.
    EstimateFittedCurve,
    /// Synthesized estimate derived analytically from one measured memory anchor (sc-22507,
    /// epic 22505): activation terms linear in latent tokens, decode in voxels, bounded regimes
    /// substituted from declared rung parameters. Unlike [`Self::EstimateFittedCurve`] it is not
    /// hull-restricted — admitting a never-measured `(geometry, frames)` cell is its purpose —
    /// and like [`Self::EstimateFloor`] the per-cell binding-phase constraint does not apply:
    /// the anchor measured all three phases and the derivation prices each per phase.
    ///
    /// `lane` names WHICH derivation produced the peak, because the two price their own
    /// uncertainty differently and the allowance policy must know (sc-22663, epic 22657): the
    /// video law widens every phase by `ANCHOR_ALLOCATOR_ENVELOPE_MARGIN` inside the derivation;
    /// the image law widens nothing.
    EstimateAnchorDerived { lane: AnchorDerivationLane },
    /// The raw peak is a measured endpoint for this exact request coordinate, without a complete
    /// calibration/parity certification. Admission retains the normal estimate uncertainty;
    /// telemetry distinguishes the literal measurement from an analytically derived peak.
    EstimateMeasuredEndpoint,
    /// Synthesized estimate from the weights + headroom floor — no measured cell in its
    /// extrapolation basis, so the binding-phase constraint does not apply (see the scope
    /// sentence on the constraint's doc).
    EstimateFloor,
}

/// Which anchor derivation produced an [`CandidateBasis::EstimateAnchorDerived`] peak.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnchorDerivationLane {
    /// `sceneworks_core::memory_anchor::MemoryAnchor::derive_phase_peaks` through a lane entry
    /// point (`derive_image_phase_peaks` on candle, `derive_mlx_image_phase_peaks` on MLX): the
    /// one image law, which prices measured peaks, component bytes and architecture ratios and
    /// carries NO margin of its own.
    Image,
    /// `MemoryAnchor::derive_video_phase_peaks` (and the sibling+delta cell fall-through): each
    /// phase already widened by `ANCHOR_ALLOCATOR_ENVELOPE_MARGIN` inside the derivation.
    Video,
}

impl CandidateBasis {
    pub const fn is_estimate(self) -> bool {
        matches!(
            self,
            Self::EstimateFittedCurve
                | Self::EstimateAnchorDerived { .. }
                | Self::EstimateMeasuredEndpoint
                | Self::EstimateFloor
        )
    }

    /// Stable label for tracing/telemetry.
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::EstimateFittedCurve => "fitted_curve",
            Self::EstimateAnchorDerived { .. } => "anchor_derived",
            Self::EstimateMeasuredEndpoint => "measured_endpoint",
            Self::EstimateFloor => "floor",
        }
    }
}

/// A provider estimate submitted to the selector. Cost is intentionally absent: strategy order is
/// worker-owned and follows [`MemoryStrategy::ALL`].
#[derive(Clone, Copy, Debug)]
pub struct Candidate<'a> {
    pub selection: MemorySelection,
    pub evidence: &'a MemoryEvidence,
    /// Whether the peak is a measurement or a synthesized estimate (sc-18096). This lives on
    /// `Candidate` because `MemoryEvidence` is pinned gen-core.
    pub basis: CandidateBasis,
    /// The portion of `evidence.predicted_peak_bytes` that is a flat, phase-blind activation
    /// ALLOWANCE rather than counted weight bytes (sc-22508).
    ///
    /// Declared by whoever builds a weights+headroom floor, because only that site knows the split.
    /// It is the term
    /// [`crate::ladder_margin_policy::AdmissionTerm::AllocatorEnvelopeOverActivation`] is charged
    /// against — the whole reason the selector no longer multiplies a floor's counted weights by a
    /// percentage. `None` on every basis that does not decompose its peak.
    pub unmodeled_activation_bytes: Option<u64>,
}

impl Candidate<'_> {
    /// How this candidate's remaining uncertainty is named.
    fn admission_subject(&self, backend: MemoryBackend) -> AdmissionSubject {
        AdmissionSubject {
            backend,
            basis: self.basis,
            unmodeled_activation_bytes: self.unmodeled_activation_bytes,
        }
    }
}

const BYTES_PER_GIB: f64 = crate::fit_gate::BYTES_PER_GIB;

/// Evidence stores an integer byte ceiling. Admission converts that canonical value (after any
/// allowance widening, which happens in integer bytes) to GiB exactly once; callers cannot submit
/// a second floating-point estimate with a lower coefficient.
pub(crate) fn peak_bytes_to_gb(peak_bytes: u64) -> f64 {
    peak_bytes as f64 / BYTES_PER_GIB
}

/// How a non-excluded candidate passed [`candidate_exclusion`] (sc-18096): as measured evidence,
/// graded at its exact peak, or as a synthesized estimate behind the estimate allowance.
///
/// There is no third grade (sc-22738). Until this story a measured candidate whose provider
/// closure had moved since capture was graded as "stale" and widened by the recapture spread —
/// a runtime demotion keyed on measurement currency, which is exactly what a shared-engine fix
/// must never trigger. Measured is measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CandidateGrade {
    Measured,
    Estimate,
}

impl CandidateGrade {
    /// Normative precedence (sc-18096): measured > estimate.
    const fn precedence(self) -> u8 {
        match self {
            Self::Measured => 1,
            Self::Estimate => 0,
        }
    }
}

/// The ceiling one candidate is graded at: its canonical peak plus the ONE named per-term allowance
/// [`crate::ladder_margin_policy::admission_allowance`] prices for it (sc-22508).
///
/// Before sc-22508 this was `peak * (1 + backend_margin)` with the margin chosen from the backend
/// and the currency alone — one number stretched over every uncertainty any candidate could have.
/// Now the allowance names its uncertainty and is charged against the term that carries it, so a
/// floor's counted weights and an anchor derivation's already-priced coefficients are not padded
/// a second time.
///
/// The addition happens in integer bytes with a ceil inside the allowance, so the admitted ceiling
/// is never under the exact product and the GiB conversion stays a single downstream step.
pub(crate) fn admitted_peak_bytes(subject: AdmissionSubject, peak_bytes: u64) -> u64 {
    let allowance = admission_allowance(subject);
    peak_bytes.saturating_add(
        allowance.bytes(peak_bytes, subject.unmodeled_activation_bytes.unwrap_or(0)),
    )
}

/// The admitted ceiling of a weights+headroom FLOOR whose split is declared (sc-22508), exported
/// for the video lane's refusal-artifact guard so it compares against the same number
/// `select_strategy` graded the floor candidate at.
pub(crate) fn floor_admitted_peak_bytes(
    backend: MemoryBackend,
    peak_bytes: u64,
    unmodeled_activation_bytes: Option<u64>,
) -> u64 {
    admitted_peak_bytes(
        AdmissionSubject {
            backend,
            basis: CandidateBasis::EstimateFloor,
            unmodeled_activation_bytes,
        },
        peak_bytes,
    )
}

/// Whether `candidate` passes structural and evidence eligibility for `request` under `contract`
/// — the exact eligibility predicate used by [`select_strategy_with_allowance_credit`].
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn candidate_is_eligible(
    request: RequestScope<'_>,
    contract: &MemoryProviderContract,
    candidate: &Candidate<'_>,
) -> bool {
    candidate_exclusion(request, contract, candidate).is_ok()
}

/// Compute the exact allowance-charged peak bytes for `candidate` using the same per-term
/// allowance and optional resident-credit rule [`select_strategy_with_allowance_credit`] grades
/// every candidate against (including any `extra_bytes` surcharge such as prefix KV cache).
pub(crate) fn candidate_admitted_peak_bytes(
    backend_kind: MemoryBackend,
    candidate: &Candidate<'_>,
    resident_allowance_credit_bytes: u64,
    extra_bytes: u64,
) -> u64 {
    let subject = candidate.admission_subject(backend_kind);
    let allowance = crate::ladder_margin_policy::admission_allowance(subject);
    let peak = candidate
        .evidence
        .predicted_peak_bytes
        .saturating_add(extra_bytes);
    let allowance_peak = if candidate.selection.strategy == MemoryStrategy::Resident
        && candidate.basis.is_estimate()
    {
        peak.saturating_sub(resident_allowance_credit_bytes)
    } else {
        peak
    };
    peak.saturating_add(allowance.bytes(
        allowance_peak,
        subject.unmodeled_activation_bytes.unwrap_or(0),
    ))
}

/// Worker-owned live budget. Headroom is removed once from the live/reclaimable pool and once from
/// the physical ceiling; exact equality fits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Budget {
    pub available_gb: f64,
    pub reclaimable_gb: f64,
    pub total_gb: f64,
    pub reserved_headroom_gb: f64,
}

impl Budget {
    pub fn effective_gb(self) -> Option<f64> {
        if !self.available_gb.is_finite()
            || !self.reclaimable_gb.is_finite()
            || !self.total_gb.is_finite()
            || !self.reserved_headroom_gb.is_finite()
            || self.available_gb < 0.0
            || self.reclaimable_gb < 0.0
            || self.total_gb <= 0.0
            || self.reserved_headroom_gb < 0.0
        {
            return None;
        }
        Some(
            (self.available_gb + self.reclaimable_gb - self.reserved_headroom_gb)
                .max(0.0)
                .min((self.total_gb - self.reserved_headroom_gb).max(0.0)),
        )
    }

    /// The same pool with NO reserve subtracted: what a candidate whose peak already carries the
    /// reserve (see [`ReserveCharge::ExceptPadCarrying`]) is compared against.
    fn unreserved_gb(self) -> Option<f64> {
        Budget {
            reserved_headroom_gb: 0.0,
            ..self
        }
        .effective_gb()
    }
}

/// How a budget's `reserved_headroom_gb` is charged across one candidate set — THE rule for where
/// the operational reserve is paid, stated once (sc-22664, epic 22657 E4, review D1).
///
/// A reserve is paid exactly once per candidate, on one side of the comparison or the other:
///
/// * A candidate priced from a MEASURED DEVICE DELTA — a calibration record, or an anchor
///   derivation ([`CandidateBasis::EstimateAnchorDerived`]) — carries no reserve in its peak: the
///   retained candle anchors measure every phase as a delta above the process's pre-load
///   residency. Such a candidate compares against [`Budget::effective_gb`], the pool with the
///   reserve subtracted.
/// * A candidate priced from a MANIFEST ROW or a STRUCTURAL RECEIPT — the resident live estimate
///   (`vram_gate::predicted_peak_gb`, the row plus `HEADROOM_GB`), a manifest-row floor
///   ([`CandidateBasis::EstimateFloor`], the staged row plus `HEADROOM_GB`), a receipt-priced
///   family's weights-plus-headroom floor — already carries the structural pad INSIDE its peak,
///   exactly as it did before sc-22664. Subtracting the reserve from the pool as well would
///   charge it twice, so it compares against the UNRESERVED pool.
///
/// Every lane except the candle image ladder charges [`Self::EveryCandidate`]: their candidates
/// are uniform in what they carry. The candle ladder mixes both kinds in one selection and names
/// the pad-carrying ones through [`Self::ExceptPadCarrying`].
#[derive(Clone, Copy)]
pub enum ReserveCharge<'p> {
    /// Every candidate compares against [`Budget::effective_gb`]: the reserve subtracted once
    /// from the pool, never from a peak.
    EveryCandidate,
    /// The reserve is subtracted from the pool only for candidates the predicate does NOT name;
    /// a named candidate's peak already carries the structural pad and compares against the
    /// unreserved pool ([`Budget::unreserved_gb`]).
    ExceptPadCarrying(&'p dyn Fn(&Candidate<'_>) -> bool),
}

impl ReserveCharge<'_> {
    /// Whether `candidate`'s peak already carries the reserve, so the pool must not subtract it
    /// again.
    fn carried_in_peak(self, candidate: &Candidate<'_>) -> bool {
        match self {
            Self::EveryCandidate => false,
            Self::ExceptPadCarrying(pad_carrying) => pad_carrying(candidate),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Selection {
    Selected {
        selection: MemorySelection,
        needed_gb: f64,
        available_gb: f64,
    },
    Reject {
        needed_gb: f64,
        available_gb: f64,
    },
    Unverified {
        reason: MemoryEvidenceVerdict,
    },
}

fn verdict_priority(verdict: MemoryEvidenceVerdict) -> u8 {
    // Generic absence is least actionable. Concrete integrity, calibration, revision, and envelope
    // failures win deterministically regardless of candidate declaration order.
    match verdict {
        MemoryEvidenceVerdict::Satisfied => 0,
        MemoryEvidenceVerdict::Unverified => 1,
        MemoryEvidenceVerdict::Missing => 2,
        MemoryEvidenceVerdict::OutOfEnvelope => 3,
        MemoryEvidenceVerdict::Stale => 4,
        MemoryEvidenceVerdict::FingerprintMismatch => 5,
        MemoryEvidenceVerdict::CompositionMismatch => 6,
        MemoryEvidenceVerdict::Invalid => 7,
    }
}

fn accumulate_reason(
    current: &mut Option<MemoryEvidenceVerdict>,
    candidate: MemoryEvidenceVerdict,
) {
    let replace = match *current {
        Some(reason) => verdict_priority(candidate) > verdict_priority(reason),
        None => true,
    };
    if replace {
        *current = Some(candidate);
    }
}

fn specific_unverified_reason(evidence: &MemoryEvidence) -> MemoryEvidenceVerdict {
    let mut reason = None;
    for dimension in MemoryEvidenceDimension::ALL {
        let verdict = evidence.dimensions.verdict(dimension);
        if verdict != MemoryEvidenceVerdict::Satisfied {
            accumulate_reason(&mut reason, verdict);
        }
    }
    reason.unwrap_or(MemoryEvidenceVerdict::Unverified)
}

fn candidate_exclusion(
    request: RequestScope<'_>,
    contract: &MemoryProviderContract,
    candidate: &Candidate<'_>,
) -> Result<CandidateGrade, MemoryEvidenceVerdict> {
    if request.resolved_route != contract.provider_id
        || request.backend != contract.backend.backend_id()
        || candidate.evidence.key.resolved_route != request.resolved_route
        || candidate.evidence.key.resolved_route != contract.provider_id
        || candidate.evidence.key.backend.as_key() != contract.backend.backend_id()
        || candidate.selection.tier != request.tier
        || candidate.evidence.key.tier != request.tier
        || candidate.evidence.key.strategy != candidate.selection.strategy
        || candidate.evidence.key.parameters != candidate.selection.parameters
    {
        return Err(MemoryEvidenceVerdict::Invalid);
    }
    let key = &candidate.evidence.key;
    if key.backend.as_key() != request.backend
        || key.mode.as_key() != request.mode
        || key.overlay.as_deref() != request.overlay
        || key.geometry != request.geometry
    {
        return Err(MemoryEvidenceVerdict::OutOfEnvelope);
    }
    if contract.validate_selection(&candidate.selection).is_err() {
        return Err(MemoryEvidenceVerdict::Invalid);
    }
    if candidate.basis.is_estimate() {
        // sc-18096: worker-side eligibility wrap for estimate-scoped candidates. gen-core's
        // `optimized_eligibility` (pinned inference revision) hard-requires `Verified` conformance
        // and a `Passed` parity result for every optimized rung, which no synthesized estimate can
        // carry — and bumping the pin for this was explicitly ruled out. The predicate is still
        // consulted rather than re-implemented: its STRUCTURAL prefix (canonical engaged
        // composition ⇒ `Invalid`, contract composition agreement ⇒ `CompositionMismatch`) runs
        // before the conformance gate, so those verdicts exclude an estimate exactly as they
        // exclude a measured cell. The only accepted failure is the `Unverified` verdict the
        // conformance gate necessarily yields for a synthesized record; the calibration-identity
        // checks it short-circuits do not apply to a candidate with no calibration record behind
        // it.
        return match candidate.evidence.optimized_eligibility(contract) {
            Ok(()) | Err(MemoryEvidenceVerdict::Unverified) => Ok(CandidateGrade::Estimate),
            Err(reason) => Err(reason),
        };
    }
    if let Some(reason) = candidate
        .evidence
        .optimized_eligibility(contract)
        .err()
        .map(|reason| {
            if reason == MemoryEvidenceVerdict::Unverified
                && candidate.evidence.conformance != gen_core::MemoryConformanceState::Verified
            {
                specific_unverified_reason(candidate.evidence)
            } else {
                reason
            }
        })
    {
        return Err(reason);
    }
    // `evidence.inference_revision` is capture provenance and is deliberately not compared
    // (sc-17774), and since sc-22738 neither is any closure digest: a fully-verified measured cell
    // is graded at its measured peak whether or not the provider's code has moved since capture.
    Ok(CandidateGrade::Measured)
}

/// Select the first fitting candidate in the normative resident → staged → bounded-decode →
/// bounded-attention → bounded-transformer order, charging the budget's reserve against every
/// candidate ([`ReserveCharge::EveryCandidate`]).
pub fn select_strategy(
    request: RequestScope<'_>,
    contract: &MemoryProviderContract,
    budget: Option<Budget>,
    candidates: &[Candidate<'_>],
) -> Selection {
    select_strategy_charging(
        request,
        contract,
        budget,
        candidates,
        ReserveCharge::EveryCandidate,
    )
}

/// [`select_strategy`] with the reserve charged per [`ReserveCharge`]: the candle image ladder's
/// entry point, whose candidate set mixes pad-carrying rows with reserve-free derivations.
pub fn select_strategy_charging(
    request: RequestScope<'_>,
    contract: &MemoryProviderContract,
    budget: Option<Budget>,
    candidates: &[Candidate<'_>],
    reserve: ReserveCharge<'_>,
) -> Selection {
    select_strategy_with_allowance_credit(request, contract, budget, candidates, reserve, 0)
}

/// Grade whole-pipeline peaks while preserving the legacy resident allowance on the bytes
/// still to be allocated. The budget must already credit these provider-owned resident bytes.
/// Optimized and measured candidates retain their original allowance terms.
pub fn select_strategy_with_resident_credit(
    request: RequestScope<'_>,
    contract: &MemoryProviderContract,
    budget: Option<Budget>,
    candidates: &[Candidate<'_>],
    resident_allowance_credit_bytes: u64,
) -> Selection {
    select_strategy_with_allowance_credit(
        request,
        contract,
        budget,
        candidates,
        ReserveCharge::EveryCandidate,
        resident_allowance_credit_bytes,
    )
}

fn select_strategy_with_allowance_credit(
    request: RequestScope<'_>,
    contract: &MemoryProviderContract,
    budget: Option<Budget>,
    candidates: &[Candidate<'_>],
    reserve: ReserveCharge<'_>,
    resident_allowance_credit_bytes: u64,
) -> Selection {
    let conformance_errors = contract.conformance_errors();
    if !conformance_errors.is_empty()
        || contract.runtime.cancellation
            != MemoryCleanupSemantics::SynchronizeAndReleaseActivePhasesAndWindows
        || contract.runtime.error
            != MemoryCleanupSemantics::SynchronizeAndReleaseActivePhasesAndWindows
    {
        tracing::warn!(
            route = request.resolved_route,
            backend = request.backend,
            ?conformance_errors,
            runtime = ?contract.runtime,
            "memory-strategy provider contract is structurally invalid"
        );
        return Selection::Unverified {
            reason: MemoryEvidenceVerdict::Invalid,
        };
    }
    let (Some(reserved_gb), Some(unreserved_gb)) = (
        budget.and_then(Budget::effective_gb),
        budget.and_then(Budget::unreserved_gb),
    ) else {
        return Selection::Unverified {
            reason: MemoryEvidenceVerdict::Missing,
        };
    };
    // Evidence is an integer-byte ceiling. Canonicalize the effective budget to the same unit before
    // comparing, so a decimal GiB equality (for example 28.6 - 2.0 == 26.6) cannot miss by one byte
    // after the evidence ceiling conversion and spuriously select a deeper rung.
    let to_bytes = |gb: f64| (gb * BYTES_PER_GIB).ceil().clamp(0.0, u64::MAX as f64) as u64;
    // The pool one candidate is compared against, per the reserve rule (`ReserveCharge`): the
    // reserved pool unless its peak already carries the reserve.
    let pool_for = |candidate: &Candidate<'_>| {
        if reserve.carried_in_peak(candidate) {
            unreserved_gb
        } else {
            reserved_gb
        }
    };
    let backend_kind = contract.backend.backend_kind();
    // The deepest (smallest) admitted peak that did not fit, with the pool it was compared
    // against, so a `Reject` names both figures of the same comparison.
    let mut deepest: Option<(f64, f64)> = None;
    let mut first_unknown = None;
    for strategy in MemoryStrategy::ALL {
        let support = contract
            .capability(strategy)
            .map(|capability| &capability.support);
        if matches!(
            support,
            Some(MemoryStrategySupport::StructurallyNotApplicable { .. })
        ) {
            continue;
        }
        if !matches!(support, Some(MemoryStrategySupport::Implemented)) {
            continue;
        }
        let rung_candidates = candidates
            .iter()
            .filter(|candidate| candidate.selection.strategy == strategy)
            .collect::<Vec<_>>();
        if rung_candidates.is_empty() {
            accumulate_reason(&mut first_unknown, MemoryEvidenceVerdict::Missing);
            continue;
        }
        let mut eligible: Vec<(&Candidate<'_>, CandidateGrade, u64)> = Vec::new();
        let mut first_exclusion = None;
        for candidate in rung_candidates {
            match candidate_exclusion(request, contract, candidate) {
                Err(reason) => {
                    accumulate_reason(&mut first_exclusion, reason);
                    tracing::warn!(
                        route = request.resolved_route,
                        backend = request.backend,
                        ?strategy,
                        ?reason,
                        "memory-strategy candidate excluded"
                    );
                }
                Ok(grade) => {
                    // sc-22508: ONE per-term allowance, named by the policy from this candidate's
                    // basis, charged against the term that carries the uncertainty.
                    let subject = candidate.admission_subject(backend_kind);
                    let allowance = crate::ladder_margin_policy::admission_allowance(subject);
                    let admitted_peak_bytes = candidate_admitted_peak_bytes(
                        backend_kind,
                        candidate,
                        resident_allowance_credit_bytes,
                        0,
                    );
                    if grade == CandidateGrade::Estimate {
                        // sc-18096: record the estimate admission, which basis produced it, and
                        // both the raw and widened peaks, so a later OOM under this selection is
                        // attributable to a synthesized estimate rather than a measurement.
                        tracing::info!(
                            route = request.resolved_route,
                            backend = request.backend,
                            ?strategy,
                            basis = candidate.basis.as_key(),
                            raw_peak_bytes = candidate.evidence.predicted_peak_bytes,
                            widened_peak_bytes = admitted_peak_bytes,
                            allowance_term = allowance.term.as_key(),
                            allowance_fraction = allowance.fraction,
                            allowance_bytes = admitted_peak_bytes.saturating_sub(candidate.evidence.predicted_peak_bytes),
                            "estimate-backed memory-strategy candidate admitted with widened margin"
                        );
                    }
                    eligible.push((candidate, grade, admitted_peak_bytes));
                }
            }
        }
        // A measurement supersedes an estimate of the SAME execution. It cannot suppress
        // a distinct staged composition or smaller tile/window that the measurement never ran.
        let eligible = eligible
            .iter()
            .filter(|(candidate, grade, _)| {
                *grade == CandidateGrade::Measured
                    || !eligible.iter().any(|(measured, measured_grade, _)| {
                        *measured_grade == CandidateGrade::Measured
                            && {
                                let mut measured_bounds = measured.selection.parameters;
                                let mut estimated_bounds = candidate.selection.parameters;
                                // Explicit staging and a staging prerequisite execute identically.
                                // Composition below carries that fact; the override spelling does not.
                                measured_bounds.stage_residency = None;
                                estimated_bounds.stage_residency = None;
                                measured_bounds == estimated_bounds
                            }
                            && measured.evidence.key.engaged_composition
                                == candidate.evidence.key.engaged_composition
                    })
            })
            .copied()
            .collect::<Vec<_>>();
        if eligible.is_empty() {
            accumulate_reason(
                &mut first_unknown,
                first_exclusion.unwrap_or(MemoryEvidenceVerdict::Missing),
            );
            continue;
        }
        let parameter_preference = |candidate: &Candidate<'_>| {
            let parameters = candidate.selection.parameters;
            (
                parameters.decode_tile_edge.unwrap_or(0),
                parameters.attention_chunk_size.unwrap_or(0),
                parameters.transformer_window_size.unwrap_or(0),
                parameters.decode_overlap.unwrap_or(0),
            )
        };
        if let Some((candidate, grade, admitted_peak_bytes)) = eligible
            .iter()
            .filter(|(candidate, _, admitted_peak_bytes)| {
                *admitted_peak_bytes <= to_bytes(pool_for(candidate))
            })
            .max_by(
                |(left, left_grade, left_peak), (right, right_grade, right_peak)| {
                    let unstaged = |candidate: &Candidate<'_>| {
                        !contract.engages_selection(
                            &candidate.selection,
                            MemoryStrategy::StagedResidency,
                        )
                    };
                    unstaged(left)
                        .cmp(&unstaged(right))
                        .then_with(|| left_peak.cmp(right_peak))
                        // The normative precedence breaks peak ties between distinct keys too
                        // (measured > estimate); on an all-measured set this arm is always `Equal`,
                        // so pre-sc-18095 selection is byte-for-byte unchanged.
                        .then_with(|| left_grade.precedence().cmp(&right_grade.precedence()))
                        .then_with(|| parameter_preference(left).cmp(&parameter_preference(right)))
                },
            )
        {
            let needed_gb = peak_bytes_to_gb(*admitted_peak_bytes);
            let allowance = crate::ladder_margin_policy::admission_allowance(
                candidate.admission_subject(backend_kind),
            );
            if *grade == CandidateGrade::Estimate {
                tracing::warn!(
                    route = request.resolved_route,
                    backend = request.backend,
                    ?strategy,
                    basis = candidate.basis.as_key(),
                    raw_peak_bytes = candidate.evidence.predicted_peak_bytes,
                    widened_peak_bytes = *admitted_peak_bytes,
                    allowance_term = allowance.term.as_key(),
                    allowance_fraction = allowance.fraction,
                    allowance_bytes = (*admitted_peak_bytes).saturating_sub(candidate.evidence.predicted_peak_bytes),
                    "memory-strategy selection uses an estimate-backed candidate at the widened peak"
                );
            }
            return Selection::Selected {
                selection: candidate.selection,
                needed_gb,
                available_gb: pool_for(candidate),
            };
        }
        let minimum = eligible
            .iter()
            .map(|(candidate, _, admitted_peak_bytes)| {
                (peak_bytes_to_gb(*admitted_peak_bytes), pool_for(candidate))
            })
            .min_by(|left, right| left.0.total_cmp(&right.0))
            .expect("eligible rung is non-empty");
        deepest = Some(deepest.map_or(minimum, |current: (f64, f64)| {
            if minimum.0 < current.0 {
                minimum
            } else {
                current
            }
        }));
    }
    if let Some(reason) = first_unknown {
        Selection::Unverified { reason }
    } else {
        deepest.map_or(
            Selection::Unverified {
                reason: MemoryEvidenceVerdict::Missing,
            },
            |(needed_gb, available_gb)| Selection::Reject {
                needed_gb,
                available_gb,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ladder_margin_policy::CANDLE_RECAPTURE_SPREAD;
    use gen_core::{
        LoadShape, MemoryBackendRealization, MemoryBudget, MemoryCacheState,
        MemoryCalibrationIdentity, MemoryConformanceState, MemoryEvidenceDimensions,
        MemoryEvidenceKey, MemoryFormulaKind, MemoryLifecycleCapabilities, MemoryMode,
        MemoryParameterRanges, MemoryParityContract, MemoryParityResult, MemoryPhase,
        MemoryPrerequisiteScope, MemoryReferenceShape, MemoryRunContext, MemoryRunOutcome,
        MemoryStrategyCapability, MemoryStrategyParameters, MemoryStrategyPrerequisite,
        MemoryWindowMaterialization, Precision, Quant,
    };
    use std::sync::{Arc, Mutex};

    mod reference_pricing {
        use super::*;

        fn descriptor() -> gen_core::ModelDescriptor {
            gen_core::ModelDescriptor {
                id: "reference_pricing_test",
                family: "test",
                backend: "candle",
                modality: gen_core::Modality::Image,
                capabilities: gen_core::Capabilities {
                    min_size: 16,
                    max_size: 4096,
                    max_count: 1,
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &[],
                control_kinds: None,
            }
        }

        fn no_load(_: &gen_core::LoadSpec) -> gen_core::Result<Box<dyn gen_core::Generator>> {
            panic!("reference admission pricing must not load a generator")
        }

        fn provider_price(
            _: &gen_core::LoadSpec,
            facts: &gen_core::MemoryReferenceResourceFacts,
        ) -> gen_core::Result<u64> {
            if facts.conditioning_tokens != 16 || facts.prepared_canvases != [(64, 64)] {
                return Err(gen_core::Error::Unsupported(
                    "test provider received inconsistent reference facts".to_owned(),
                ));
            }
            Ok(8 * 1024 * 1024 * 1024)
        }

        fn registry(priced: bool) -> gen_core::ProviderRegistry {
            let builder = gen_core::ProviderRegistryBuilder::new().register_generator(
                gen_core::ModelRegistration {
                    descriptor,
                    load: no_load,
                    footprint: None,
                },
            );
            let builder = if priced {
                builder.register_reference_workspace(gen_core::ReferenceWorkspaceRegistration {
                    provider_id: "reference_pricing_test",
                    reference_workspace_bytes: provider_price,
                })
            } else {
                builder
            };
            builder.build().unwrap()
        }

        #[test]
        fn absent_facts_are_zero_without_provider_or_file_access() {
            let spec =
                gen_core::LoadSpec::new(gen_core::WeightsSource::Dir("must-not-be-opened".into()));
            assert_eq!(
                reference_workspace_bytes("not_registered", &spec, None).unwrap(),
                0
            );
            assert_eq!(
                reference_workspace_bytes_using(
                    &registry(true),
                    "reference_pricing_test",
                    &spec,
                    None
                )
                .unwrap(),
                0
            );
        }

        #[test]
        fn owned_facts_reach_the_pricer_and_unpriced_or_invalid_references_fail_closed() {
            let spec =
                gen_core::LoadSpec::new(gen_core::WeightsSource::Dir("must-not-be-opened".into()));
            let facts = gen_core::MemoryReferenceResourceFacts {
                conditioning_tokens: 16,
                prepared_canvases: vec![(64, 64)],
            };
            assert_eq!(
                reference_workspace_bytes_using(
                    &registry(true),
                    "reference_pricing_test",
                    &spec,
                    Some(&facts)
                )
                .unwrap(),
                8 * 1024 * 1024 * 1024
            );
            let error = reference_workspace_bytes_using(
                &registry(false),
                "reference_pricing_test",
                &spec,
                Some(&facts),
            )
            .unwrap_err();
            assert!(matches!(error, crate::WorkerError::InvalidPayload(_)));
            assert!(error.to_string().contains("no reference-workspace pricer"));
            let invalid = gen_core::MemoryReferenceResourceFacts {
                conditioning_tokens: 1,
                ..facts
            };
            assert!(reference_workspace_bytes_using(
                &registry(true),
                "reference_pricing_test",
                &spec,
                Some(&invalid)
            )
            .is_err());
        }
    }

    const FP: &str = "provider-formula-v1";
    const SW: &str = "sc-15449-contract-v1";
    const INF: &str = "0c85bc9ff9fe161227efebf396a83db5e967d9ad";

    fn tier() -> MemoryNumericTier {
        MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        }
    }

    fn contract() -> MemoryProviderContract {
        let mut contract = MemoryProviderContract::compatibility_default(
            "test",
            MemoryBackendRealization::CandleCuda {
                device_residency: true,
                host_backed_weights: true,
                host_to_device_block_materialization: true,
                // SC-16090 made this field required, deliberately: a default would be an opt-out that
                // reads as a declaration. This is a synthetic fixture (`provider_id: "test"`) with no
                // loader behind it, so the value is a choice about coverage rather than a claim — the
                // conforming one keeps the rest of this module reading as the steady state, and
                // `a_declared_host_conversion_remains_selectable` covers the compatibility arm.
                block_materialization: MemoryWindowMaterialization::DeviceFormatTransfer,
            },
        );
        contract.strategies = MemoryStrategy::ALL
            .into_iter()
            .map(|strategy| MemoryStrategyCapability {
                strategy,
                support: MemoryStrategySupport::Implemented,
                parameters: match strategy {
                    MemoryStrategy::BoundedDecode => MemoryParameterRanges {
                        decode_tile_edges: vec![512],
                        decode_overlaps: vec![128],
                        ..Default::default()
                    },
                    MemoryStrategy::BoundedAttention => MemoryParameterRanges {
                        attention_chunk_sizes: vec![1024],
                        ..Default::default()
                    },
                    MemoryStrategy::BoundedTransformerResidency => MemoryParameterRanges {
                        transformer_window_sizes: vec![1],
                        ..Default::default()
                    },
                    _ => Default::default(),
                },
            })
            .collect();
        contract.lifecycle = MemoryLifecycleCapabilities {
            phases: vec![
                MemoryPhase::Conditioning,
                MemoryPhase::Denoise,
                MemoryPhase::Decode,
            ],
            synchronized_phase_release: true,
            decode_tiling: true,
            attention_chunking: true,
            transformer_window_materialization: true,
        };
        // Rung 4's shared prerequisite is the independent load-time materialization shape, not
        // staged residency. This all-rungs fixture must therefore model a generator loaded through
        // the deferred path; provider-specific rung dependencies belong in
        // `additional_prerequisites`.
        contract.load_shape = LoadShape::DeferredMaterialization;
        contract.formula = MemoryFormulaKind::AssetBytesPlusHeadroom;
        contract.calibration = Some(MemoryCalibrationIdentity::new(
            FP,
            LoadShape::DeferredMaterialization,
        ));
        contract
    }

    fn params(strategy: MemoryStrategy) -> MemoryStrategyParameters {
        match strategy {
            MemoryStrategy::BoundedDecode => MemoryStrategyParameters {
                decode_tile_edge: Some(512),
                decode_overlap: Some(128),
                ..Default::default()
            },
            MemoryStrategy::BoundedAttention => MemoryStrategyParameters {
                attention_chunk_size: Some(1024),
                ..Default::default()
            },
            MemoryStrategy::BoundedTransformerResidency => MemoryStrategyParameters {
                transformer_window_size: Some(1),
                ..Default::default()
            },
            _ => Default::default(),
        }
    }

    fn evidence(strategy: MemoryStrategy) -> MemoryEvidence {
        MemoryEvidence {
            key: MemoryEvidenceKey {
                model_family: "test".into(),
                resolved_route: "test".into(),
                backend: gen_core::MemoryBackend::Candle,
                tier: tier(),
                load_shape: LoadShape::DeferredMaterialization,
                mode: MemoryMode::TextToImage,
                reference_shape: MemoryReferenceShape::None,
                overlay: None,
                geometry: MemoryGeometry {
                    width: 1024,
                    height: 1024,
                    batch: 1,
                    frames: 1,
                    reference_count: 0,
                },
                frames_per_second: None,
                strategy,
                engaged_composition: contract().engaged_composition(strategy),
                parameters: params(strategy),
            },
            conformance: MemoryConformanceState::Verified,
            dimensions: MemoryEvidenceDimensions::VERIFIED,
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
            calibration_fingerprint: FP.into(),
            sceneworks_revision: SW.into(),
            inference_revision: INF.into(),
            harness_version: "test-harness-v1".into(),
            predicted_peak_bytes: 1,
            observed_peak_bytes: Some(1),
            parity: MemoryParityContract::Exact,
            parity_result: MemoryParityResult::Passed,
        }
    }

    fn rekey_composition(evidence: &mut MemoryEvidence, contract: &MemoryProviderContract) {
        evidence.key.engaged_composition = contract.engaged_composition(evidence.key.strategy);
    }

    fn request() -> RequestScope<'static> {
        RequestScope {
            resolved_route: "test",
            backend: "candle",
            tier: tier(),
            mode: "text_to_image",
            overlay: None,
            geometry: MemoryGeometry {
                width: 1024,
                height: 1024,
                batch: 1,
                frames: 1,
                reference_count: 0,
            },
        }
    }

    /// `sceneworks-core`'s receipt layer deliberately has no gen-core dependency, so its
    /// calibration ABI is a separate constant that must move in lockstep with gen-core's on every
    /// inference pin bump. A skew silently downgrades every calibrated admission to the legacy
    /// path (receipts verified against one ABI, provider identities minted under the other).
    #[test]
    fn receipt_layer_calibration_abi_tracks_gen_core() {
        assert_eq!(
            sceneworks_core::memory_calibration::MEMORY_CALIBRATION_ABI,
            gen_core::MEMORY_CALIBRATION_ABI,
            "bump sceneworks_core::memory_calibration::MEMORY_CALIBRATION_ABI (and migrate the \
             receipt schema) together with the inference pin"
        );
    }

    /// sc-22664 review D1: the reserve is charged per candidate by `ReserveCharge`. A candidate
    /// the predicate names as pad-carrying compares against the UNRESERVED pool; every other
    /// candidate compares against the pool minus the reserve; `select_strategy` itself is
    /// `EveryCandidate`. A `Reject` names the pool of the deepest candidate it graded. MUTATION:
    /// `ReserveCharge::carried_in_peak` returning `false` for `ExceptPadCarrying` selects Staged in
    /// the second arm and reports 4.0 in the fourth — red.
    #[test]
    fn the_reserve_is_charged_per_candidate_and_a_pad_carrying_peak_pays_it_once() {
        // Resident and staged only, so a budget below both is a `Reject` (a deeper implemented
        // rung with no candidate would read as `Unverified { Missing }` instead).
        let mut provider = contract();
        for capability in &mut provider.strategies {
            if capability.strategy.is_optimized()
                && capability.strategy != MemoryStrategy::StagedResidency
            {
                capability.support = MemoryStrategySupport::Missing;
            }
        }
        let contract = || provider.clone();
        let mut resident = evidence(MemoryStrategy::Resident);
        rekey_composition(&mut resident, &provider);
        resident.predicted_peak_bytes = (10.0 * BYTES_PER_GIB) as u64;
        let mut staged = evidence(MemoryStrategy::StagedResidency);
        rekey_composition(&mut staged, &provider);
        staged.predicted_peak_bytes = (7.0 * BYTES_PER_GIB) as u64;
        let candidates = [
            Candidate {
                selection: MemorySelection {
                    strategy: MemoryStrategy::Resident,
                    parameters: params(MemoryStrategy::Resident),
                    tier: tier(),
                },
                evidence: &resident,
                basis: CandidateBasis::Measured,
                unmodeled_activation_bytes: None,
            },
            Candidate {
                selection: MemorySelection {
                    strategy: MemoryStrategy::StagedResidency,
                    parameters: params(MemoryStrategy::StagedResidency),
                    tier: tier(),
                },
                evidence: &staged,
                basis: CandidateBasis::Measured,
                unmodeled_activation_bytes: None,
            },
        ];
        let budget = |available_gb: f64| {
            Some(Budget {
                available_gb,
                reclaimable_gb: 0.0,
                total_gb: 96.0,
                reserved_headroom_gb: 2.0,
            })
        };
        let resident_is_padded =
            |candidate: &Candidate<'_>| candidate.selection.strategy == MemoryStrategy::Resident;
        let staged_is_padded = |candidate: &Candidate<'_>| {
            candidate.selection.strategy == MemoryStrategy::StagedResidency
        };

        // Uniform charge: 10.5 − 2.0 = 8.5 excludes the 10 GiB resident peak, admits staged.
        let uniform = select_strategy(request(), &contract(), budget(10.5), &candidates);
        let Selection::Selected {
            selection,
            available_gb,
            ..
        } = uniform
        else {
            panic!("{uniform:?}");
        };
        assert_eq!(selection.strategy, MemoryStrategy::StagedResidency);
        assert_eq!(available_gb, 8.5);

        // The resident peak carries its pad: it compares against 10.5 and fits, once.
        let charged = select_strategy_charging(
            request(),
            &contract(),
            budget(10.5),
            &candidates,
            ReserveCharge::ExceptPadCarrying(&resident_is_padded),
        );
        let Selection::Selected {
            selection,
            available_gb,
            needed_gb,
        } = charged
        else {
            panic!("{charged:?}");
        };
        assert_eq!(selection.strategy, MemoryStrategy::Resident);
        assert_eq!(available_gb, 10.5);
        assert_eq!(needed_gb, 10.0);

        // A reserve-free candidate under the same charge still pays the reserve: with the
        // resident excluded on the unreserved pool (10 > 9.5), staged is graded against
        // 9.5 − 2.0 = 7.5 and fits, reporting THAT pool.
        let mixed = select_strategy_charging(
            request(),
            &contract(),
            budget(9.5),
            &candidates,
            ReserveCharge::ExceptPadCarrying(&resident_is_padded),
        );
        assert!(
            matches!(
                mixed,
                Selection::Selected {
                    selection: MemorySelection {
                        strategy: MemoryStrategy::StagedResidency,
                        ..
                    },
                    available_gb: 7.5,
                    ..
                }
            ),
            "{mixed:?}"
        );

        // A reject names the deepest candidate's own pool: staged, pad-carrying here, was graded
        // against the unreserved 6.0, not 4.0.
        let rejected = select_strategy_charging(
            request(),
            &contract(),
            budget(6.0),
            &candidates,
            ReserveCharge::ExceptPadCarrying(&staged_is_padded),
        );
        assert_eq!(
            rejected,
            Selection::Reject {
                needed_gb: 7.0,
                available_gb: 6.0,
            }
        );
        assert_eq!(
            select_strategy(request(), &contract(), budget(6.0), &candidates),
            Selection::Reject {
                needed_gb: 7.0,
                available_gb: 4.0,
            }
        );
    }

    #[test]
    fn sceneworks_revision_is_provenance_and_does_not_exclude_a_candidate() {
        let mut source_only_change = evidence(MemoryStrategy::Resident);
        source_only_change.sceneworks_revision = "provenance-only-source-revision".into();
        let candidate = Candidate {
            selection: MemorySelection {
                strategy: MemoryStrategy::Resident,
                parameters: Default::default(),
                tier: tier(),
            },
            evidence: &source_only_change,
            basis: CandidateBasis::Measured,
            unmodeled_activation_bytes: None,
        };

        assert!(matches!(
            select_strategy(
                request(),
                &contract(),
                Some(Budget {
                    available_gb: 1.0,
                    reclaimable_gb: 0.0,
                    total_gb: 1.0,
                    reserved_headroom_gb: 0.0,
                }),
                &[candidate],
            ),
            Selection::Selected {
                selection: MemorySelection {
                    strategy: MemoryStrategy::Resident,
                    ..
                },
                ..
            }
        ));
    }

    #[test]
    fn decimal_gib_exact_equality_fits_after_byte_ceiling_canonicalization() {
        let mut exact = evidence(MemoryStrategy::Resident);
        exact.predicted_peak_bytes = (26.6 * BYTES_PER_GIB).ceil() as u64;
        let candidate = Candidate {
            selection: MemorySelection {
                strategy: MemoryStrategy::Resident,
                parameters: Default::default(),
                tier: tier(),
            },
            evidence: &exact,
            basis: CandidateBasis::Measured,
            unmodeled_activation_bytes: None,
        };

        assert!(matches!(
            select_strategy(
                request(),
                &contract(),
                Some(Budget {
                    available_gb: 28.6,
                    reclaimable_gb: 0.0,
                    total_gb: 96.0,
                    reserved_headroom_gb: 2.0,
                }),
                &[candidate],
            ),
            Selection::Selected {
                selection: MemorySelection {
                    strategy: MemoryStrategy::Resident,
                    ..
                },
                ..
            }
        ));
    }

    #[test]
    fn normative_order_ignores_caller_array_order_and_exact_boundary_fits() {
        let mut resident = evidence(MemoryStrategy::Resident);
        resident.predicted_peak_bytes = (24.0 * BYTES_PER_GIB) as u64;
        let mut staged = evidence(MemoryStrategy::StagedResidency);
        staged.predicted_peak_bytes = (16.0 * BYTES_PER_GIB) as u64;
        let candidates = [
            Candidate {
                selection: MemorySelection {
                    strategy: MemoryStrategy::StagedResidency,
                    parameters: params(MemoryStrategy::StagedResidency),
                    tier: tier(),
                },
                evidence: &staged,
                basis: CandidateBasis::Measured,
                unmodeled_activation_bytes: None,
            },
            Candidate {
                selection: MemorySelection {
                    strategy: MemoryStrategy::Resident,
                    parameters: params(MemoryStrategy::Resident),
                    tier: tier(),
                },
                evidence: &resident,
                basis: CandidateBasis::Measured,
                unmodeled_activation_bytes: None,
            },
        ];
        let mut provider = contract();
        for strategy in [
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ] {
            provider.capability(strategy);
            provider
                .strategies
                .iter_mut()
                .find(|capability| capability.strategy == strategy)
                .unwrap()
                .support = MemoryStrategySupport::Missing;
        }
        assert!(matches!(
            select_strategy(
                request(),
                &provider,
                Some(Budget {
                    available_gb: 16.0,
                    reclaimable_gb: 0.0,
                    total_gb: 24.0,
                    reserved_headroom_gb: 0.0,
                }),
                &candidates,
            ),
            Selection::Selected {
                selection: MemorySelection {
                    strategy: MemoryStrategy::StagedResidency,
                    ..
                },
                available_gb: 16.0,
                ..
            }
        ));
    }

    #[test]
    fn canonical_evidence_reason_is_preserved() {
        let mut staged = evidence(MemoryStrategy::StagedResidency);
        staged.predicted_peak_bytes = (8.0 * BYTES_PER_GIB) as u64;
        staged.observed_peak_bytes = None;
        let mut provider = contract();
        provider
            .strategies
            .iter_mut()
            .find(|capability| capability.strategy == MemoryStrategy::Resident)
            .unwrap()
            .support = MemoryStrategySupport::Missing;
        rekey_composition(&mut staged, &provider);
        let candidate = Candidate {
            selection: MemorySelection {
                strategy: MemoryStrategy::StagedResidency,
                parameters: Default::default(),
                tier: tier(),
            },
            evidence: &staged,
            basis: CandidateBasis::Measured,
            unmodeled_activation_bytes: None,
        };
        assert_eq!(
            select_strategy(
                request(),
                &provider,
                Some(Budget {
                    available_gb: 10.0,
                    reclaimable_gb: 0.0,
                    total_gb: 10.0,
                    reserved_headroom_gb: 0.0,
                }),
                &[candidate],
            ),
            Selection::Unverified {
                reason: MemoryEvidenceVerdict::Invalid,
            }
        );
    }

    #[test]
    fn generic_unverified_conformance_surfaces_the_specific_dimension_reason() {
        let mut staged = evidence(MemoryStrategy::StagedResidency);
        staged.conformance = MemoryConformanceState::ImplementedUnverified;
        staged.dimensions.static_implementation = MemoryEvidenceVerdict::Unverified;
        staged.dimensions.current_environment_verification = MemoryEvidenceVerdict::Stale;
        staged.parity_result = MemoryParityResult::NotRun;
        let provider = staged_only_provider();
        rekey_composition(&mut staged, &provider);
        let candidate = Candidate {
            selection: MemorySelection {
                strategy: MemoryStrategy::StagedResidency,
                parameters: Default::default(),
                tier: tier(),
            },
            evidence: &staged,
            basis: CandidateBasis::Measured,
            unmodeled_activation_bytes: None,
        };
        assert_eq!(
            select_strategy(
                request(),
                &provider,
                Some(Budget {
                    available_gb: 10.0,
                    reclaimable_gb: 0.0,
                    total_gb: 10.0,
                    reserved_headroom_gb: 0.0,
                }),
                &[candidate],
            ),
            Selection::Unverified {
                reason: MemoryEvidenceVerdict::Stale,
            }
        );
    }

    #[test]
    fn later_fingerprint_failure_outranks_earlier_generic_and_missing_dimensions() {
        let mut staged = evidence(MemoryStrategy::StagedResidency);
        staged.conformance = MemoryConformanceState::ImplementedUnverified;
        staged.dimensions.static_implementation = MemoryEvidenceVerdict::Unverified;
        staged.dimensions.declared_calibration = MemoryEvidenceVerdict::Missing;
        staged.dimensions.current_environment_verification =
            MemoryEvidenceVerdict::FingerprintMismatch;
        staged.parity_result = MemoryParityResult::NotRun;
        let provider = staged_only_provider();
        rekey_composition(&mut staged, &provider);
        let candidate = Candidate {
            selection: MemorySelection {
                strategy: MemoryStrategy::StagedResidency,
                parameters: Default::default(),
                tier: tier(),
            },
            evidence: &staged,
            basis: CandidateBasis::Measured,
            unmodeled_activation_bytes: None,
        };
        assert_eq!(
            select_strategy(
                request(),
                &provider,
                Some(Budget {
                    available_gb: 10.0,
                    reclaimable_gb: 0.0,
                    total_gb: 10.0,
                    reserved_headroom_gb: 0.0,
                }),
                &[candidate],
            ),
            Selection::Unverified {
                reason: MemoryEvidenceVerdict::FingerprintMismatch,
            }
        );
    }

    #[test]
    fn non_default_engagement_edge_makes_formerly_green_evidence_ineligible() {
        let captured = evidence(MemoryStrategy::BoundedDecode);
        let candidate = Candidate {
            selection: MemorySelection {
                strategy: MemoryStrategy::BoundedDecode,
                parameters: params(MemoryStrategy::BoundedDecode),
                tier: tier(),
            },
            evidence: &captured,
            basis: CandidateBasis::Measured,
            unmodeled_activation_bytes: None,
        };
        let mut changed_contract = contract();
        changed_contract.additional_prerequisites.push((
            MemoryStrategy::BoundedDecode,
            MemoryStrategyPrerequisite::Rung {
                rung: MemoryStrategy::StagedResidency,
                scope: MemoryPrerequisiteScope::EngagedInSameRequest,
            },
        ));

        assert_eq!(
            select_strategy(
                request(),
                &changed_contract,
                Some(Budget {
                    available_gb: 10.0,
                    reclaimable_gb: 0.0,
                    total_gb: 10.0,
                    reserved_headroom_gb: 0.0,
                }),
                &[candidate],
            ),
            Selection::Unverified {
                reason: MemoryEvidenceVerdict::CompositionMismatch,
            }
        );
    }

    #[test]
    fn exclusion_reason_aggregation_is_order_independent_and_prefers_specific_causes() {
        let aggregate = |reasons: &[MemoryEvidenceVerdict]| {
            let mut result = None;
            for reason in reasons {
                accumulate_reason(&mut result, *reason);
            }
            result
        };
        let forward = [
            MemoryEvidenceVerdict::Unverified,
            MemoryEvidenceVerdict::Missing,
            MemoryEvidenceVerdict::Stale,
        ];
        let reverse = [
            MemoryEvidenceVerdict::Stale,
            MemoryEvidenceVerdict::Missing,
            MemoryEvidenceVerdict::Unverified,
        ];
        assert_eq!(aggregate(&forward), Some(MemoryEvidenceVerdict::Stale));
        assert_eq!(aggregate(&reverse), aggregate(&forward));
    }

    #[test]
    fn excluded_cheaper_rung_does_not_block_a_verified_deeper_fit() {
        let mut excluded_staged = evidence(MemoryStrategy::StagedResidency);
        // sc-18095: a stale CLOSURE no longer excludes (it admits with a widened margin), so this
        // test's excluded cheaper rung is now structurally `Invalid` — its evidence key names the
        // wrong backend family. Leaving it written against staleness would have quietly stopped
        // exercising the excluded-rung path at all, exactly as the sc-17774 rewrite before it.
        excluded_staged.key.backend = gen_core::MemoryBackend::Mlx;
        let mut bounded_decode = evidence(MemoryStrategy::BoundedDecode);
        bounded_decode.predicted_peak_bytes = 8 * 1024 * 1024 * 1024;
        let mut provider = contract();
        for strategy in [
            MemoryStrategy::Resident,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ] {
            provider
                .strategies
                .iter_mut()
                .find(|capability| capability.strategy == strategy)
                .unwrap()
                .support = MemoryStrategySupport::Missing;
        }
        rekey_composition(&mut excluded_staged, &provider);
        rekey_composition(&mut bounded_decode, &provider);
        let candidates = [
            Candidate {
                selection: MemorySelection {
                    strategy: MemoryStrategy::StagedResidency,
                    parameters: Default::default(),
                    tier: tier(),
                },
                evidence: &excluded_staged,
                basis: CandidateBasis::Measured,
                unmodeled_activation_bytes: None,
            },
            Candidate {
                selection: MemorySelection {
                    strategy: MemoryStrategy::BoundedDecode,
                    parameters: params(MemoryStrategy::BoundedDecode),
                    tier: tier(),
                },
                evidence: &bounded_decode,
                basis: CandidateBasis::Measured,
                unmodeled_activation_bytes: None,
            },
        ];
        assert!(matches!(
            select_strategy(
                request(),
                &provider,
                Some(Budget {
                    available_gb: 8.0,
                    reclaimable_gb: 0.0,
                    total_gb: 8.0,
                    reserved_headroom_gb: 0.0,
                }),
                &candidates,
            ),
            Selection::Selected {
                selection: MemorySelection {
                    strategy: MemoryStrategy::BoundedDecode,
                    ..
                },
                needed_gb: 8.0,
                ..
            }
        ));
    }

    #[test]
    fn resident_baseline_remains_eligible_before_verified_optimized_rungs() {
        let mut resident = evidence(MemoryStrategy::Resident);
        resident.conformance = MemoryConformanceState::ImplementedUnverified;
        resident.predicted_peak_bytes = 20 * 1024 * 1024 * 1024;
        let mut staged = evidence(MemoryStrategy::StagedResidency);
        staged.predicted_peak_bytes = 8 * 1024 * 1024 * 1024;
        let candidates = [
            Candidate {
                selection: MemorySelection {
                    strategy: MemoryStrategy::Resident,
                    parameters: Default::default(),
                    tier: tier(),
                },
                evidence: &resident,
                basis: CandidateBasis::Measured,
                unmodeled_activation_bytes: None,
            },
            Candidate {
                selection: MemorySelection {
                    strategy: MemoryStrategy::StagedResidency,
                    parameters: Default::default(),
                    tier: tier(),
                },
                evidence: &staged,
                basis: CandidateBasis::Measured,
                unmodeled_activation_bytes: None,
            },
        ];
        let mut provider = contract();
        for strategy in [
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ] {
            provider
                .strategies
                .iter_mut()
                .find(|capability| capability.strategy == strategy)
                .unwrap()
                .support = MemoryStrategySupport::Missing;
        }
        let budget = |available_gb| {
            Some(Budget {
                available_gb,
                reclaimable_gb: 0.0,
                total_gb: available_gb,
                reserved_headroom_gb: 0.0,
            })
        };
        assert!(matches!(
            select_strategy(request(), &provider, budget(20.0), &candidates),
            Selection::Selected {
                selection: MemorySelection {
                    strategy: MemoryStrategy::Resident,
                    ..
                },
                ..
            }
        ));
        assert!(matches!(
            select_strategy(request(), &provider, budget(8.0), &candidates),
            Selection::Selected {
                selection: MemorySelection {
                    strategy: MemoryStrategy::StagedResidency,
                    ..
                },
                ..
            }
        ));
    }

    #[test]
    fn canonical_character_identity_evidence_is_selectable_but_aliases_are_not() {
        let mut staged = evidence(MemoryStrategy::StagedResidency);
        staged.key.mode = MemoryMode::Other("character_image".to_owned());
        staged.key.overlay = Some("identity".to_owned());
        staged.key.geometry.reference_count = 1;
        staged.predicted_peak_bytes = 8 * 1024 * 1024 * 1024;
        let provider = staged_only_provider();
        rekey_composition(&mut staged, &provider);
        let candidate = Candidate {
            selection: MemorySelection {
                strategy: MemoryStrategy::StagedResidency,
                parameters: Default::default(),
                tier: tier(),
            },
            evidence: &staged,
            basis: CandidateBasis::Measured,
            unmodeled_activation_bytes: None,
        };
        let mut scope = request();
        scope.mode = "character_image";
        scope.overlay = Some("identity");
        scope.geometry.reference_count = 1;
        let budget = Some(Budget {
            available_gb: 8.0,
            reclaimable_gb: 0.0,
            total_gb: 8.0,
            reserved_headroom_gb: 0.0,
        });

        assert!(matches!(
            select_strategy(scope, &provider, budget, &[candidate]),
            Selection::Selected {
                selection: MemorySelection {
                    strategy: MemoryStrategy::StagedResidency,
                    ..
                },
                ..
            }
        ));

        scope.overlay = Some("ip_adapter");
        assert_eq!(
            select_strategy(scope, &provider, budget, &[candidate]),
            Selection::Unverified {
                reason: MemoryEvidenceVerdict::OutOfEnvelope,
            }
        );
    }

    fn staged_only_provider() -> MemoryProviderContract {
        let mut provider = contract();
        for strategy in [
            MemoryStrategy::Resident,
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ] {
            provider
                .strategies
                .iter_mut()
                .find(|capability| capability.strategy == strategy)
                .unwrap()
                .support = MemoryStrategySupport::Missing;
        }
        provider
    }

    #[test]
    fn canonical_predicted_peak_bytes_are_the_only_admission_number() {
        let mut staged = evidence(MemoryStrategy::StagedResidency);
        let provider = staged_only_provider();
        rekey_composition(&mut staged, &provider);
        staged.predicted_peak_bytes = 8 * 1024 * 1024 * 1024 + 1;
        let selection = MemorySelection {
            strategy: MemoryStrategy::StagedResidency,
            parameters: Default::default(),
            tier: tier(),
        };
        let candidate = Candidate {
            selection,
            evidence: &staged,
            basis: CandidateBasis::Measured,
            unmodeled_activation_bytes: None,
        };
        let budget = Some(Budget {
            available_gb: 8.0,
            reclaimable_gb: 0.0,
            total_gb: 8.0,
            reserved_headroom_gb: 0.0,
        });
        assert!(matches!(
            select_strategy(request(), &provider, budget, &[candidate]),
            Selection::Reject { .. }
        ));

        staged.predicted_peak_bytes = 8 * 1024 * 1024 * 1024;
        assert!(matches!(
            select_strategy(
                request(),
                &provider,
                budget,
                &[Candidate {
                    selection,
                    evidence: &staged,
                    basis: CandidateBasis::Measured,
                    unmodeled_activation_bytes: None,
                }],
            ),
            Selection::Selected {
                needed_gb: 8.0,
                available_gb: 8.0,
                ..
            }
        ));
    }

    #[test]
    fn route_and_backend_identity_are_bound_across_request_contract_and_evidence() {
        let mut staged = evidence(MemoryStrategy::StagedResidency);
        let provider = staged_only_provider();
        rekey_composition(&mut staged, &provider);
        let candidate = Candidate {
            selection: MemorySelection {
                strategy: MemoryStrategy::StagedResidency,
                parameters: Default::default(),
                tier: tier(),
            },
            evidence: &staged,
            basis: CandidateBasis::Measured,
            unmodeled_activation_bytes: None,
        };
        let budget = Some(Budget {
            available_gb: 8.0,
            reclaimable_gb: 0.0,
            total_gb: 8.0,
            reserved_headroom_gb: 0.0,
        });
        let mut wrong_route = request();
        wrong_route.resolved_route = "other";
        assert_eq!(
            select_strategy(wrong_route, &provider, budget, &[candidate],),
            Selection::Unverified {
                reason: MemoryEvidenceVerdict::Invalid,
            }
        );

        let mut wrong_backend = staged.clone();
        wrong_backend.key.backend = gen_core::MemoryBackend::Mlx;
        assert_eq!(
            select_strategy(
                request(),
                &provider,
                budget,
                &[Candidate {
                    selection: candidate.selection,
                    evidence: &wrong_backend,
                    basis: CandidateBasis::Measured,
                    unmodeled_activation_bytes: None,
                }],
            ),
            Selection::Unverified {
                reason: MemoryEvidenceVerdict::Invalid,
            }
        );
    }

    #[test]
    fn within_rung_choice_is_fit_aware_and_declaration_order_invariant() {
        let mut high = evidence(MemoryStrategy::BoundedDecode);
        high.predicted_peak_bytes = 9 * 1024 * 1024 * 1024;
        high.key.parameters.decode_tile_edge = Some(768);
        let mut low = evidence(MemoryStrategy::BoundedDecode);
        low.predicted_peak_bytes = 7 * 1024 * 1024 * 1024;
        let mut provider = contract();
        for strategy in [
            MemoryStrategy::Resident,
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ] {
            provider
                .strategies
                .iter_mut()
                .find(|capability| capability.strategy == strategy)
                .unwrap()
                .support = MemoryStrategySupport::Missing;
        }
        provider
            .strategies
            .iter_mut()
            .find(|capability| capability.strategy == MemoryStrategy::BoundedDecode)
            .unwrap()
            .parameters
            .decode_tile_edges = vec![512, 768];
        rekey_composition(&mut high, &provider);
        rekey_composition(&mut low, &provider);
        let high_candidate = Candidate {
            selection: MemorySelection {
                strategy: MemoryStrategy::BoundedDecode,
                parameters: params(MemoryStrategy::BoundedDecode),
                tier: tier(),
            },
            evidence: &high,
            basis: CandidateBasis::Measured,
            unmodeled_activation_bytes: None,
        };
        let low_candidate = Candidate {
            evidence: &low,
            ..high_candidate
        };
        let mut high_selection = high_candidate.selection;
        high_selection.parameters.decode_tile_edge = Some(768);
        let high_candidate = Candidate {
            selection: high_selection,
            evidence: &high,
            basis: CandidateBasis::Measured,
            unmodeled_activation_bytes: None,
        };
        let budget = Some(Budget {
            available_gb: 8.0,
            reclaimable_gb: 0.0,
            total_gb: 8.0,
            reserved_headroom_gb: 0.0,
        });
        let forward = select_strategy(
            request(),
            &provider,
            budget,
            &[high_candidate, low_candidate],
        );
        let reverse = select_strategy(
            request(),
            &provider,
            budget,
            &[low_candidate, high_candidate],
        );
        assert_eq!(forward, reverse);
        assert!(matches!(
            forward,
            Selection::Selected { needed_gb: 7.0, .. }
        ));

        let mut tied_high = high.clone();
        tied_high.predicted_peak_bytes = 7 * 1024 * 1024 * 1024;
        let tied = select_strategy(
            request(),
            &provider,
            budget,
            &[
                low_candidate,
                Candidate {
                    selection: high_selection,
                    evidence: &tied_high,
                    basis: CandidateBasis::Measured,
                    unmodeled_activation_bytes: None,
                },
            ],
        );
        assert!(matches!(
            tied,
            Selection::Selected {
                selection: MemorySelection {
                    parameters: MemoryStrategyParameters {
                        decode_tile_edge: Some(768),
                        ..
                    },
                    ..
                },
                ..
            }
        ));

        let mut invalid = high.clone();
        invalid.key.backend = gen_core::MemoryBackend::Mlx;
        assert!(matches!(
            select_strategy(
                request(),
                &provider,
                budget,
                &[
                    Candidate {
                        evidence: &invalid,
                        ..high_candidate
                    },
                    low_candidate,
                ],
            ),
            Selection::Selected { needed_gb: 7.0, .. }
        ));
    }

    #[derive(Clone, Copy)]
    enum MockGenerate {
        Complete,
        Canceled,
        Error,
        ProcessPoisoned,
    }

    #[derive(Default)]
    struct LifecycleRecord {
        #[cfg(native_lane)]
        prepare_for_windows: Vec<(u64, bool)>,
        configure_calls: usize,
        finish_calls: Vec<MemoryRunOutcome>,
        drop_calls: usize,
        phase_events: Vec<(bool, MemoryPhase)>,
    }

    struct DropCounter(Arc<Mutex<LifecycleRecord>>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.lock().unwrap().drop_calls += 1;
        }
    }

    struct MockGenerator {
        descriptor: gen_core::ModelDescriptor,
        contract: MemoryProviderContract,
        record: Arc<Mutex<LifecycleRecord>>,
        generate: MockGenerate,
        configure_fails: bool,
        finish_poisons: bool,
    }

    impl MockGenerator {
        fn new(generate: MockGenerate, configure_fails: bool) -> Self {
            Self {
                descriptor: gen_core::ModelDescriptor {
                    id: "lifecycle_mock",
                    family: "test",
                    backend: "candle",
                    modality: gen_core::Modality::Image,
                    capabilities: Default::default(),
                    encoder_contract: None,
                    denoiser_output_latent_space: None,
                    required_components: &[],
                    control_kinds: None,
                },
                contract: contract(),
                record: Default::default(),
                generate,
                configure_fails,
                finish_poisons: false,
            }
        }
    }

    impl gen_core::Generator for MockGenerator {
        fn descriptor(&self) -> &gen_core::ModelDescriptor {
            &self.descriptor
        }

        fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
            Some(&self.contract)
        }

        fn prepare_memory_execution(
            &self,
            _request: &gen_core::GenerationRequest,
            context: &MemoryRunContext,
            _plan: Option<&gen_core::RenderPlan>,
        ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
            #[cfg(native_lane)]
            self.record.lock().unwrap().prepare_for_windows.push((
                context.predicted_peak_bytes,
                _request
                    .extensions
                    .h3
                    .as_ref()
                    .is_some_and(|h3| h3.protection.is_some()),
            ));
            let execution =
                gen_core::PreparedMemoryExecution::from_contract(&self.contract, context)?;
            let drop_counter = DropCounter(Arc::clone(&self.record));
            let apply_record = Arc::clone(&self.record);
            let finish_record = Arc::clone(&self.record);
            let configure_fails = self.configure_fails;
            let finish_poisons = self.finish_poisons;
            let guard = gen_core::FnExecutionGuard::with_hooks(
                "lifecycle_mock",
                move |_execution, _request| {
                    apply_record.lock().unwrap().configure_calls += 1;
                    if configure_fails {
                        Err(gen_core::Error::Unsupported("configure failed".into()))
                    } else {
                        Ok(())
                    }
                },
                move |outcome| {
                    let _keep = &drop_counter;
                    finish_record.lock().unwrap().finish_calls.push(outcome);
                    if finish_poisons {
                        return Err(gen_core::Error::ProcessPoisoned(
                            "finish device fault".into(),
                        ));
                    }
                    Ok(())
                },
            );
            Ok(Some(gen_core::MemoryRunHandle::new(execution, guard)))
        }

        fn validate(&self, _request: &gen_core::GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _request: &gen_core::GenerationRequest,
            _on_progress: &mut dyn FnMut(gen_core::Progress),
        ) -> gen_core::Result<gen_core::GenerationOutput> {
            match self.generate {
                MockGenerate::Complete => {
                    Ok(gen_core::GenerationOutput::Images(vec![Default::default()]))
                }
                MockGenerate::Canceled => Err(gen_core::Error::Canceled),
                MockGenerate::Error => Err(gen_core::Error::Unsupported("render failed".into())),
                MockGenerate::ProcessPoisoned => Err(gen_core::Error::ProcessPoisoned(
                    "first device fault".into(),
                )),
            }
        }

        #[cfg(native_lane)]
        fn generate_video_windows(
            &self,
            request: &gen_core::GenerationRequest,
            job: &gen_core::video_windows::VideoWindowRequest,
            _sink: &mut dyn gen_core::video_windows::VideoWindowSink,
            on_progress: &mut dyn FnMut(gen_core::Progress),
        ) -> gen_core::Result<gen_core::video_windows::VideoWindowRun> {
            use gen_core::video_windows::{VideoWindowRun, VideoWindowStatus};
            {
                let record = self.record.lock().unwrap();
                assert_eq!(record.configure_calls, 1);
                assert!(record.finish_calls.is_empty());
            }
            assert!(request.memory.unwrap().stage_residency);
            assert!(request.extensions.h3.as_ref().unwrap().protection.is_some());
            self.generate(request, on_progress)?;
            Ok(VideoWindowRun {
                status: VideoWindowStatus::Complete,
                window_count: 1,
                early_windows: 1,
                blend_steps: 2,
                reused_checkpoints: 0,
                written_checkpoints: 4,
                auxiliary_evaluations: 0,
                frames: job.total_frames as u64,
                sample_frames: 0,
            })
        }

        fn generate_planned_with_memory_execution(
            &self,
            request: &gen_core::GenerationRequest,
            _plan: &gen_core::RenderPlan,
            execution: Option<&gen_core::PreparedMemoryExecution>,
            observer: Option<&mut dyn gen_core::PhaseObserver>,
            on_progress: &mut dyn FnMut(gen_core::Progress),
        ) -> gen_core::Result<gen_core::GenerationReport> {
            let execution = execution.expect("planned path receives the admitted execution plan");
            let mut default_observer;
            let phase_observer: &mut dyn gen_core::PhaseObserver = match observer {
                Some(observer) => observer,
                None => {
                    default_observer = execution.observer();
                    &mut default_observer
                }
            };
            let identity = gen_core::render::RenderPhaseIdentity {
                pass: 0,
                phase: 0,
                geometry: execution.geometry,
            };
            phase_observer.on_enter_phase(MemoryPhase::Denoise, &identity)?;
            self.record
                .lock()
                .unwrap()
                .phase_events
                .push((true, MemoryPhase::Denoise));
            let output = self.generate(request, on_progress)?;
            phase_observer.on_leave_phase(MemoryPhase::Denoise)?;
            self.record
                .lock()
                .unwrap()
                .phase_events
                .push((false, MemoryPhase::Denoise));
            Ok(gen_core::GenerationReport::from_output(output))
        }
    }

    fn run_context() -> MemoryRunContext {
        MemoryRunContext {
            selection: MemorySelection {
                strategy: MemoryStrategy::StagedResidency,
                parameters: Default::default(),
                tier: tier(),
            },
            optimization_authority: gen_core::MemoryOptimizationAuthority::Calibrated,
            // sc-16590 hardened the handshake: with a calibration identity on the contract, the
            // context must match its abi, fingerprint, and load shape exactly or the provider
            // safety check rejects before generate.
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
            calibration_fingerprint: FP.to_owned(),
            load_shape: LoadShape::DeferredMaterialization,
            mode: MemoryMode::TextToImage,
            has_reference: false,
            use_pid: false,
            has_phases: false,
            geometry: MemoryGeometry {
                width: 1024,
                height: 1024,
                batch: 1,
                frames: 1,
                reference_count: 0,
            },
            reference_resources: None,
            overlay: None,
            budget: MemoryBudget {
                total_bytes: 16,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 8,
            cache_state: MemoryCacheState::Cold,
            evidence_revision: "test".into(),
            low_res_start: None,
        }
    }

    fn run_context_with_size(width: u32, height: u32) -> MemoryRunContext {
        let mut context = run_context();
        context.geometry.width = width;
        context.geometry.height = height;
        context
    }

    fn default_request_for_context(context: &MemoryRunContext) -> gen_core::GenerationRequest {
        gen_core::GenerationRequest {
            width: context.geometry.width,
            height: context.geometry.height,
            count: context.geometry.batch,
            ..Default::default()
        }
    }

    fn assert_single_terminal(
        generate: MockGenerate,
        configure_fails: bool,
        expected: MemoryRunOutcome,
    ) {
        let generator = MockGenerator::new(generate, configure_fails);
        let context = run_context();
        let mut request = default_request_for_context(&context);
        let mut progress = |_| {};
        let result = generate_with_scope(&generator, &mut request, Some(&context), &mut progress);
        if matches!(expected, MemoryRunOutcome::Complete) {
            assert!(result.is_ok());
        } else {
            assert!(result.is_err());
        }
        let record = generator.record.lock().unwrap();
        assert_eq!(record.configure_calls, 1);
        assert_eq!(record.finish_calls, vec![expected]);
        assert_eq!(
            record.drop_calls, 1,
            "healthy and ordinary failure handles are dropped"
        );
    }

    #[cfg(native_lane)]
    #[test]
    fn continuous_window_memory_scope_prepares_and_finishes_on_success_and_cancel() {
        use gen_core::h3_protection::{H3Protection, H3SceneAnchor, H3SceneFrame};
        use gen_core::video_windows::{
            VideoWindowBlend, VideoWindowChunk, VideoWindowRequest, VideoWindowSink,
        };

        struct UnusedSink;
        impl VideoWindowSink for UnusedSink {
            fn push(&mut self, _: VideoWindowChunk<'_>) -> gen_core::Result<()> {
                panic!("the lifecycle fixture never emits media")
            }
        }

        let job = VideoWindowRequest {
            total_frames: 124,
            window_frames: 124,
            overlap_frames: 22,
            handoff_step: 2,
            blend: VideoWindowBlend::Linear,
            blend_strength: 1.0,
            seed: 7,
            windows: Vec::new(),
            workspace: Default::default(),
            checkpoint_byte_limit: None,
            pause_after_window: None,
            pause_after_blend_step: None,
            require_resume_after_blend_step: None,
            preview_on_pause: false,
        };
        for (generate, expected) in [
            (MockGenerate::Complete, MemoryRunOutcome::Complete),
            (MockGenerate::Canceled, MemoryRunOutcome::Canceled),
        ] {
            let generator = MockGenerator::new(generate, false);
            let context = run_context();
            let mut request = default_request_for_context(&context);
            request.extensions.h3_mut().protection = Some(Box::new(H3Protection {
                front: Some(H3SceneAnchor {
                    frame: H3SceneFrame::Origin,
                    start_step: 2,
                }),
                ..Default::default()
            }));
            let result = generate_video_windows_with_scope(
                &generator,
                &mut request,
                Some(&context),
                3,
                &job,
                &mut UnusedSink,
                &mut |_| {},
            );
            match expected {
                MemoryRunOutcome::Complete => assert!(result.is_ok()),
                MemoryRunOutcome::Canceled => {
                    assert!(matches!(result, Err(gen_core::Error::Canceled)))
                }
                _ => unreachable!(),
            }
            let record = generator.record.lock().unwrap();
            assert_eq!(
                record.prepare_for_windows,
                [(context.predicted_peak_bytes - 3, false)]
            );
            assert_eq!(record.finish_calls, [expected]);
            assert_eq!(record.drop_calls, 1);
        }
    }

    #[test]
    fn planned_generation_borrows_the_real_scope_and_finishes_it_once() {
        let generator = MockGenerator::new(MockGenerate::Complete, false);
        let mut request = gen_core::GenerationRequest {
            prompt: "a fox".into(),
            width: 64,
            height: 64,
            count: 1,
            seed: Some(7),
            steps: Some(1),
            ..Default::default()
        };
        let plan = gen_core::RenderPlan::base_image(
            gen_core::Generator::descriptor(&generator),
            &request,
            gen_core::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 64,
                sampler: "euler",
                guidance: 3.5,
                sigmas: vec![1.0, 0.0],
                executed_steps: 1,
                capture_sigma: 0.0,
            },
        )
        .expect("weights-free plan");
        let report = generate_with_scope_report_planned(
            &generator,
            &mut request,
            &plan,
            Some(&run_context_with_size(64, 64)),
            &mut |_| {},
        )
        .expect("planned render completes");
        assert!(report.output.is_some());
        let record = generator.record.lock().unwrap();
        assert_eq!(record.configure_calls, 1);
        assert_eq!(
            record.phase_events,
            vec![(true, MemoryPhase::Denoise), (false, MemoryPhase::Denoise)]
        );
        assert_eq!(record.finish_calls, vec![MemoryRunOutcome::Complete]);
    }

    /// Codex P1 (round 5) on PR #3434: a poisoned `finish` outranks every earlier outcome — a
    /// completed, canceled or ordinarily failed run, or a configuration failure — and the handle is
    /// forgotten, never dropped (its destructor may submit more device work).
    #[test]
    fn a_poisoned_finish_outranks_every_outcome_and_forgets_the_scope() {
        for (generate, configure_fails, expected_finish) in [
            (MockGenerate::Complete, false, MemoryRunOutcome::Complete),
            (MockGenerate::Canceled, false, MemoryRunOutcome::Canceled),
            (
                MockGenerate::Error,
                false,
                MemoryRunOutcome::Error {
                    message: "unsupported: render failed".into(),
                },
            ),
            (
                MockGenerate::Complete,
                true,
                MemoryRunOutcome::Error {
                    message: "unsupported: configure failed".into(),
                },
            ),
        ] {
            let mut generator = MockGenerator::new(generate, configure_fails);
            generator.finish_poisons = true;
            let context = run_context();
            let mut request = default_request_for_context(&context);
            let error = generate_with_scope(&generator, &mut request, Some(&context), &mut |_| {})
                .expect_err("a poisoned finish fails the run");
            assert!(
                matches!(error, gen_core::Error::ProcessPoisoned(ref detail) if detail == "finish device fault"),
                "{error:?}"
            );
            let record = generator.record.lock().unwrap();
            assert_eq!(record.finish_calls, vec![expected_finish]);
            assert_eq!(record.drop_calls, 0, "a poisoned handle is forgotten");
        }
    }

    #[test]
    fn typed_provider_poison_abandons_scope_without_finish_or_backend_drop() {
        let generator = MockGenerator::new(MockGenerate::ProcessPoisoned, false);
        let mut request = gen_core::GenerationRequest {
            prompt: "a fox".into(),
            width: 64,
            height: 64,
            count: 1,
            seed: Some(7),
            steps: Some(1),
            ..Default::default()
        };
        let plan = gen_core::RenderPlan::base_image(
            gen_core::Generator::descriptor(&generator),
            &request,
            gen_core::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 64,
                sampler: "euler",
                guidance: 3.5,
                sigmas: vec![1.0, 0.0],
                executed_steps: 1,
                capture_sigma: 0.0,
            },
        )
        .expect("weights-free plan");
        let error = generate_with_scope_report_planned(
            &generator,
            &mut request,
            &plan,
            Some(&run_context_with_size(64, 64)),
            &mut |_| {},
        )
        .expect_err("fatal provider fault");
        assert!(
            matches!(error, gen_core::Error::ProcessPoisoned(ref detail) if detail == "first device fault")
        );
        let record = generator.record.lock().unwrap();
        assert_eq!(record.configure_calls, 1);
        assert!(
            record.finish_calls.is_empty(),
            "no post-fault finish may run"
        );
        assert_eq!(
            record.drop_calls, 0,
            "handle destructor may touch the device"
        );
    }

    /// A prefix-KV-cache provider that records what the ENGINE was handed and reports the path it
    /// ran from exactly that (the providers' `prefix_kv_cache_for`: unset ⇒ prefill).
    struct PrefixCacheRecordingGenerator {
        descriptor: gen_core::ModelDescriptor,
        contract: MemoryProviderContract,
        seen: Arc<Mutex<Option<Option<gen_core::PrefixKvCacheMode>>>>,
    }

    impl PrefixCacheRecordingGenerator {
        fn new(domain: gen_core::PrefixKvCacheDomain) -> Self {
            let mut capabilities = gen_core::Capabilities::default();
            capabilities.execution.prefix_kv_cache = domain;
            Self {
                descriptor: gen_core::ModelDescriptor {
                    id: "prefix_cache_mock",
                    family: "test",
                    backend: "mlx",
                    modality: gen_core::Modality::Image,
                    capabilities,
                    encoder_contract: None,
                    denoiser_output_latent_space: None,
                    required_components: &[],
                    control_kinds: None,
                },
                contract: contract(),
                seen: Default::default(),
            }
        }
    }

    impl gen_core::Generator for PrefixCacheRecordingGenerator {
        fn descriptor(&self) -> &gen_core::ModelDescriptor {
            &self.descriptor
        }

        fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
            Some(&self.contract)
        }

        fn prepare_memory_execution(
            &self,
            _request: &gen_core::GenerationRequest,
            context: &MemoryRunContext,
            _plan: Option<&gen_core::RenderPlan>,
        ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
            let mut execution =
                gen_core::PreparedMemoryExecution::from_contract(&self.contract, context)?;
            execution.memory = None;
            Ok(Some(gen_core::MemoryRunHandle::noop(execution)))
        }

        fn validate(&self, _request: &gen_core::GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _request: &gen_core::GenerationRequest,
            _on_progress: &mut dyn FnMut(gen_core::Progress),
        ) -> gen_core::Result<gen_core::GenerationOutput> {
            unreachable!("the lane calls generate_with_report")
        }

        fn generate_with_report(
            &self,
            request: &gen_core::GenerationRequest,
            _on_progress: &mut dyn FnMut(gen_core::Progress),
        ) -> gen_core::Result<gen_core::GenerationReport> {
            let selected = request.memory.and_then(|memory| memory.prefix_kv_cache);
            *self.seen.lock().unwrap() = Some(selected);
            let path = selected.unwrap_or(gen_core::PrefixKvCacheMode::Prefill);
            Ok(gen_core::GenerationReport {
                output: Some(gen_core::GenerationOutput::Images(vec![Default::default()])),
                artifacts: None,
                warnings: Vec::new(),
                prefix_kv_cache: Some(gen_core::PrefixKvCacheReport {
                    path,
                    cache_bytes: if path.is_cached() { 4096 } else { 0 },
                    overflow: None,
                }),
                pag: None,
                nag: None,
                low_res_start: None,
                chained_denoise: None,
                step_cache: None,
                adapter_apply_reports: Vec::new(),
                family_report: None,
            })
        }
    }

    /// Epic 25899 / ENG-13: `PreparedMemoryExecution::apply_to_request` merges ladder settings
    /// non-destructively (here with `execution.memory = None`, matching a Resident selection), so an
    /// admitted `Cached` selection survives and reaches the engine while unsupported modes are still
    /// dropped before execution.
    #[test]
    fn an_admitted_prefix_kv_cache_selection_survives_the_request_scope_and_is_recorded() {
        let cached_memory = Some(gen_core::GenerationMemory {
            prefix_kv_cache: Some(gen_core::PrefixKvCacheMode::Cached),
            ..Default::default()
        });
        let plan = crate::execution_planner::PrefixKvCachePlan {
            mode: gen_core::PrefixKvCacheMode::Cached,
            priced_bytes: 4096,
        };
        let mut resident_context = run_context();
        resident_context.selection.strategy = MemoryStrategy::Resident;
        resident_context.selection.parameters = Default::default();

        // A provider that declares the cache: the engine is handed `Cached` after apply_to_request.
        let generator =
            PrefixCacheRecordingGenerator::new(gen_core::PrefixKvCacheDomain::Modes(vec![
                gen_core::PrefixKvCacheMode::Cached,
                gen_core::PrefixKvCacheMode::Prefill,
            ]));
        let mut request = gen_core::GenerationRequest {
            memory: cached_memory,
            ..default_request_for_context(&resident_context)
        };
        let report = generate_with_scope_report(
            &generator,
            &mut request,
            Some(&resident_context),
            &mut |_| {},
        )
        .expect("the render completes");
        assert_eq!(
            *generator.seen.lock().unwrap(),
            Some(Some(gen_core::PrefixKvCacheMode::Cached)),
            "the engine must be handed the admitted selection after apply_to_request"
        );
        let record = crate::execution_planner::prefix_kv_cache_record(
            Some(plan),
            report.prefix_kv_cache.as_ref(),
        )
        .expect("a priced render is recorded");
        assert_eq!(record["selected"], "cached");
        assert_eq!(record["path"], "cached");
        assert_eq!(record["cacheBytes"], 4096);
        assert_eq!(record["pricedBytes"], 4096);
        assert!(record["overflow"].is_null());

        // A shed (prefill) admission writes nothing, and the engine runs its unset default.
        let mut request = default_request_for_context(&resident_context);
        let report = generate_with_scope_report(
            &generator,
            &mut request,
            Some(&resident_context),
            &mut |_| {},
        )
        .expect("the render completes");
        assert_eq!(*generator.seen.lock().unwrap(), Some(None));
        let record = crate::execution_planner::prefix_kv_cache_record(
            Some(crate::execution_planner::PrefixKvCachePlan {
                mode: gen_core::PrefixKvCacheMode::Prefill,
                ..plan
            }),
            report.prefix_kv_cache.as_ref(),
        )
        .expect("a priced render is recorded");
        assert_eq!(record["selected"], "prefill");
        assert_eq!(record["path"], "prefill");
        assert_eq!(record["cacheBytes"], 0);

        // A provider that does NOT declare the cache never receives a selection it would refuse.
        let undeclared =
            PrefixCacheRecordingGenerator::new(gen_core::PrefixKvCacheDomain::Unsupported);
        let mut request = gen_core::GenerationRequest {
            memory: cached_memory,
            ..default_request_for_context(&resident_context)
        };
        generate_with_scope_report(
            &undeclared,
            &mut request,
            Some(&resident_context),
            &mut |_| {},
        )
        .expect("the render completes");
        assert_eq!(*undeclared.seen.lock().unwrap(), Some(None));
    }

    #[test]
    fn lifecycle_finishes_exactly_once_on_success_cancel_error_and_configure_failure() {
        assert_single_terminal(MockGenerate::Complete, false, MemoryRunOutcome::Complete);
        assert_single_terminal(MockGenerate::Canceled, false, MemoryRunOutcome::Canceled);
        assert_single_terminal(
            MockGenerate::Error,
            false,
            MemoryRunOutcome::Error {
                message: "unsupported: render failed".into(),
            },
        );
        assert_single_terminal(
            MockGenerate::Complete,
            true,
            MemoryRunOutcome::Error {
                message: "unsupported: configure failed".into(),
            },
        );
    }

    /// Every parameter an engaged rung owns, for a selection at `strategy` on [`contract`].
    fn cumulative_params(strategy: MemoryStrategy) -> MemoryStrategyParameters {
        MemoryStrategyParameters {
            stage_residency: None,
            decode_tile_edge: strategy
                .engages(MemoryStrategy::BoundedDecode)
                .then_some(512),
            decode_overlap: strategy
                .engages(MemoryStrategy::BoundedDecode)
                .then_some(128),
            attention_chunk_size: strategy
                .engages(MemoryStrategy::BoundedAttention)
                .then_some(1024),
            transformer_window_size: strategy
                .engages(MemoryStrategy::BoundedTransformerResidency)
                .then_some(1),
            transformer_window_component: None,
        }
    }

    /// **SC-16090 — why rung 4's per-backend cost magnitude cannot change a LADDER selection.**
    ///
    /// SC-15791 measured rung 4 at ~26× more per denoise step on Candle than on MLX for the same rung,
    /// same model, same snapshot, and asked whether the ladder's cost order must therefore fork per
    /// backend. The answer is no, and this is the executable half of the reason: the selector consults
    /// the *order*, never a magnitude, and it stops at the cheapest **selectable** rung. So rung 4
    /// never wins over a cheaper rung that fits, and a multiplier on it cannot flip that comparison in
    /// either direction.
    ///
    /// Four arms over one candidate set whose peaks descend with the ladder:
    ///
    /// 1. A cheaper rung that fits **wins**, even though rung 4's peak is 5× smaller and would leave
    ///    far more headroom. A selector that preferred the smallest peak, or that weighed a declared
    ///    cost, would pick differently here.
    /// 2. Rung 4 is selected **only** once nothing cheaper fits.
    /// 3. One notch tighter and the outcome is `Reject` — no render at all.
    /// 4. And the honest caveat, because arm 3 is not the *only* way rung 4 gets reached: a cheaper
    ///    rung whose peak WOULD have fit but whose evidence is excluded does not stop the walk, so
    ///    rung 4 can be selected over a cheaper rung that physically fits (the pre-existing
    ///    `excluded_cheaper_rung_does_not_block_a_verified_deeper_fit` pins that path directly). It
    ///    does not rescue the argument's premise and it does not damage it either: the alternative is
    ///    then `Unverified`, which is still no render. What never happens is rung 4 beating a cheaper
    ///    rung that is *selectable*.
    ///
    /// The fix therefore belongs in the Candle realization
    /// (`gen_core::memory_strategy::MemoryWindowMaterialization`), where Krea now declares
    /// `DeviceFormatTransfer`, not in a forked cost order. **Scope warning:** this is a statement about
    /// the ladder only. One layer up, the Krea capability-downtier collapses "fits resident" and "fits
    /// only via rung 4" into the same `TierFit::Fits`, and there the magnitude genuinely does decide —
    /// sc-16104.
    #[test]
    fn the_cheapest_selectable_rung_wins_and_rung_four_never_beats_one_that_fits() {
        // Peaks in GiB, descending with the ladder: 40 / 30 / 20 / 10 / 2.
        let peaks = [40.0, 30.0, 20.0, 10.0, 2.0];
        let evidences = MemoryStrategy::ALL
            .into_iter()
            .zip(peaks)
            .map(|(strategy, gb)| {
                let mut record = evidence(strategy);
                record.key.parameters = cumulative_params(strategy);
                record.predicted_peak_bytes = (gb * BYTES_PER_GIB) as u64;
                record.observed_peak_bytes = Some(record.predicted_peak_bytes);
                record
            })
            .collect::<Vec<_>>();
        let candidates = MemoryStrategy::ALL
            .into_iter()
            .zip(&evidences)
            .map(|(strategy, record)| Candidate {
                selection: MemorySelection {
                    strategy,
                    parameters: cumulative_params(strategy),
                    tier: tier(),
                },
                evidence: record,
                basis: CandidateBasis::Measured,
                unmodeled_activation_bytes: None,
            })
            .collect::<Vec<_>>();
        let provider = contract();
        let select = |available_gb: f64| {
            select_strategy(
                request(),
                &provider,
                Some(Budget {
                    available_gb,
                    reclaimable_gb: 0.0,
                    total_gb: 48.0,
                    reserved_headroom_gb: 0.0,
                }),
                &candidates,
            )
        };

        // 1. Rungs 3 and 4 both fit at 12 GiB. The ORDER decides, not the peak: rung 3 wins even
        //    though rung 4 would leave 10 GiB more headroom.
        assert!(
            matches!(
                select(12.0),
                Selection::Selected {
                    selection: MemorySelection {
                        strategy: MemoryStrategy::BoundedAttention,
                        ..
                    },
                    ..
                }
            ),
            "the cheapest fitting rung must win over a deeper one with a smaller peak: {:?}",
            select(12.0)
        );

        // 2. Nothing cheaper fits at 3 GiB — now, and only now, rung 4 is selected.
        assert!(
            matches!(
                select(3.0),
                Selection::Selected {
                    selection: MemorySelection {
                        strategy: MemoryStrategy::BoundedTransformerResidency,
                        ..
                    },
                    ..
                }
            ),
            "rung 4 must be reachable once nothing cheaper fits: {:?}",
            select(3.0)
        );

        // 3. One notch tighter and there is no render. So rung 4's per-step cost is weighed against
        //    "cannot render" — never against a cheaper rung that was available.
        assert!(
            matches!(select(1.0), Selection::Reject { .. }),
            "below rung 4's peak the alternative is rejection, not a cheaper rung: {:?}",
            select(1.0)
        );

        // 4. The caveat, asserted rather than asserted-away: excluding a cheaper rung's evidence does
        //    NOT stop the walk, so rung 4 is reachable while rung 3's peak still fits. The alternative
        //    is `Unverified` — still no render — which is why the conclusion survives. The trigger is
        //    structural (`Invalid` here, via an evidence key naming the wrong backend family): as of
        //    sc-18095 a stale closure is no longer an exclusion at all — it admits the candidate at a
        //    widened peak — so only the structural verdicts still open this path.
        let mut invalid_attention = evidences[3].clone();
        invalid_attention.key.backend = gen_core::MemoryBackend::Mlx;
        let mut with_invalid = candidates.clone();
        with_invalid[3].evidence = &invalid_attention;
        let selection = select_strategy(
            request(),
            &provider,
            Some(Budget {
                available_gb: 12.0,
                reclaimable_gb: 0.0,
                total_gb: 48.0,
                reserved_headroom_gb: 0.0,
            }),
            &with_invalid,
        );
        assert!(
            matches!(
                selection,
                Selection::Selected {
                    selection: MemorySelection {
                        strategy: MemoryStrategy::BoundedTransformerResidency,
                        ..
                    },
                    ..
                }
            ),
            "an excluded cheaper rung does not stop the walk, so rung 4 IS reachable at 12 GiB where \
             rung 3's 10 GiB peak fits — the alternative there is Unverified, not a cheaper render: \
             {selection:?}"
        );
    }

    /// **SC-16090 — declaring a non-conforming window realization must not veto it.**
    ///
    /// The contract still lets a provider ship a rung-4 realization that converts formats per window,
    /// so long as it says what it converts and names the story removing it. Krea no longer needs that
    /// compatibility arm: its content-addressed sidecars make the steady-state realization a
    /// `DeviceFormatTransfer`. The generic arm remains a deliberate contract choice because within
    /// this ladder rung 4 is reached only when nothing cheaper fits, so refusing it would trade a slow
    /// render for no render.
    ///
    /// gen-core pins that such a contract is conformance-CLEAN. Nothing pinned that it is still
    /// SELECTED, and that half is this repo's: `select_strategy` bails to
    /// `Unverified { Invalid }` on any non-empty `conformance_errors`, so a later "tightening" of that
    /// rule into a veto would not fail a gen-core test — it would silently drop Krea's entire ladder to
    /// resident-only gating, on every candle job. This is the assertion that turns that red.
    ///
    /// The undeclared arm is asserted alongside it, so the test cannot pass by the rule being absent.
    #[test]
    fn a_declared_host_conversion_remains_selectable() {
        let converting = |owner_story: &str| MemoryBackendRealization::CandleCuda {
            device_residency: true,
            host_backed_weights: true,
            host_to_device_block_materialization: true,
            block_materialization: MemoryWindowMaterialization::HostFormatConversion {
                converts: "MLX affine packed triple -> GGML Q4_1 per projection, per window"
                    .to_owned(),
                owner_story: owner_story.to_owned(),
            },
        };
        let mut record = evidence(MemoryStrategy::BoundedTransformerResidency);
        record.key.parameters = cumulative_params(MemoryStrategy::BoundedTransformerResidency);
        record.predicted_peak_bytes = (2.0 * BYTES_PER_GIB) as u64;
        record.observed_peak_bytes = Some(record.predicted_peak_bytes);
        let candidates = [Candidate {
            selection: MemorySelection {
                strategy: MemoryStrategy::BoundedTransformerResidency,
                parameters: cumulative_params(MemoryStrategy::BoundedTransformerResidency),
                tier: tier(),
            },
            evidence: &record,
            basis: CandidateBasis::Measured,
            unmodeled_activation_bytes: None,
        }];
        let select = |provider: &MemoryProviderContract| {
            select_strategy(
                request(),
                provider,
                Some(Budget {
                    available_gb: 8.0,
                    reclaimable_gb: 0.0,
                    total_gb: 8.0,
                    reserved_headroom_gb: 0.0,
                }),
                &candidates,
            )
        };

        let mut declared = contract();
        declared.backend = converting("sc-fixture-remediation");
        assert!(
            matches!(
                select(&declared),
                Selection::Selected {
                    selection: MemorySelection {
                        strategy: MemoryStrategy::BoundedTransformerResidency,
                        ..
                    },
                    ..
                }
            ),
            "a declared per-window conversion must stay SELECTABLE — the rule refuses an undeclared \
             realization, never a slow one: {:?}",
            select(&declared)
        );

        // The other arm: undeclared is a contract-level error, and the severity is wider than rung 4
        // by design — the whole contract becomes uninterpretable, so the selector refuses everything.
        let mut undeclared = contract();
        undeclared.backend = converting("");
        assert!(
            matches!(
                select(&undeclared),
                Selection::Unverified {
                    reason: MemoryEvidenceVerdict::Invalid
                }
            ),
            "an UNDECLARED conversion must fail closed rather than select: {:?}",
            select(&undeclared)
        );
    }

    /// SC-15805 — the selector/validator contradiction, pinned closed on the contract shape that
    /// exposes it: rung 1 declared `Missing`.
    ///
    /// `select_strategy` runs every candidate through `contract.validate_selection`
    /// (see `candidate_exclusion`), so the two layers cannot return *different* selections — the
    /// disagreement surfaces instead as OVER-REFUSAL, the selector silently excluding rungs the
    /// provider implements and the request falling back to a more expensive rung or being rejected.
    /// This asserts the agreement AND the verdict each rung should get, so a graph that drops rung
    /// 4's edge or invents one on rung 2 turns it red.
    #[test]
    fn selector_and_validator_agree_rung_by_rung_when_rung_one_is_missing() {
        let mut provider = contract();
        // Candle Krea retains this realization-specific dependency even though rung 1 is no longer
        // the shared rung-4 prerequisite. Keep the selector/validator regression pinned to that
        // additive graph edge instead of recreating the obsolete global rule.
        provider.additional_prerequisites.push((
            MemoryStrategy::BoundedTransformerResidency,
            MemoryStrategyPrerequisite::Rung {
                rung: MemoryStrategy::StagedResidency,
                scope: MemoryPrerequisiteScope::EngagedInSameRequest,
            },
        ));
        provider
            .strategies
            .iter_mut()
            .find(|capability| capability.strategy == MemoryStrategy::StagedResidency)
            .expect("rung 1 capability")
            .support = MemoryStrategySupport::Missing;
        assert!(
            provider.conformance_errors().is_empty(),
            "a Missing rung 1 is a legal declaration: {:?}",
            provider.conformance_errors()
        );

        for probe in MemoryStrategy::ALL {
            // Only the probed rung fits the 8 GiB budget, so the selector's answer is exactly
            // "is this rung selectable on this contract".
            let evidences = MemoryStrategy::ALL
                .into_iter()
                .map(|strategy| {
                    let mut record = evidence(strategy);
                    record.key.parameters = cumulative_params(strategy);
                    record.predicted_peak_bytes = if strategy == probe {
                        1024 * 1024 * 1024
                    } else {
                        100 * 1024 * 1024 * 1024
                    };
                    record
                })
                .collect::<Vec<_>>();
            let candidates = MemoryStrategy::ALL
                .into_iter()
                .zip(&evidences)
                .map(|(strategy, record)| Candidate {
                    selection: MemorySelection {
                        strategy,
                        parameters: cumulative_params(strategy),
                        tier: tier(),
                    },
                    evidence: record,
                    basis: CandidateBasis::Measured,
                    unmodeled_activation_bytes: None,
                })
                .collect::<Vec<_>>();

            let probed = MemorySelection {
                strategy: probe,
                parameters: cumulative_params(probe),
                tier: tier(),
            };
            let validator_accepts = provider.validate_selection(&probed).is_ok();
            let selector_accepts = matches!(
                select_strategy(
                    request(),
                    &provider,
                    Some(Budget {
                        available_gb: 8.0,
                        reclaimable_gb: 0.0,
                        total_gb: 8.0,
                        reserved_headroom_gb: 0.0,
                    }),
                    &candidates,
                ),
                Selection::Selected { selection, .. } if selection.strategy == probe
            );

            let expected = match probe {
                // Rungs 2 and 3 bound scratch and depend on nothing — the case that was impossible
                // under the numeric-order walk.
                MemoryStrategy::Resident
                | MemoryStrategy::BoundedDecode
                | MemoryStrategy::BoundedAttention => true,
                // Rung 1 is Missing; this provider declares an additive rung-4 engagement
                // prerequisite on it.
                MemoryStrategy::StagedResidency | MemoryStrategy::BoundedTransformerResidency => {
                    false
                }
            };
            assert_eq!(
                validator_accepts, expected,
                "validate_selection verdict for {probe:?} under a Missing rung 1"
            );
            assert_eq!(
                selector_accepts, expected,
                "select_strategy verdict for {probe:?} under a Missing rung 1"
            );
        }
    }

    // ── sc-22738: the runtime never demotes measured evidence for closure currency ──

    /// sc-22738: a measured candidate is graded at its exact measured peak — the selector has no
    /// currency input at all (`RequestScope` and `Candidate` carry no closure digest), so there is
    /// no "stale" grade left to widen against. The exact-boundary fit is the sharp edge — if the
    /// selector widened a measured candidate by any margin, an 8 GiB peak would stop fitting an
    /// 8 GiB budget, and `needed_gb` would stop being the raw evidence ceiling. The structural
    /// guard `scripts/runtime-admission-currency.test.mjs` independently keeps
    /// `expected_closure_digest`/`closure_digest` out of `RequestScope`/`Candidate` so this
    /// invariant cannot regress silently.
    #[test]
    fn exact_measured_selection_is_byte_for_byte_unchanged_and_never_widened() {
        let mut staged = evidence(MemoryStrategy::StagedResidency);
        let provider = staged_only_provider();
        rekey_composition(&mut staged, &provider);
        staged.predicted_peak_bytes = 8 * 1024 * 1024 * 1024;
        let selection = MemorySelection {
            strategy: MemoryStrategy::StagedResidency,
            parameters: Default::default(),
            tier: tier(),
        };
        assert_eq!(
            select_strategy(
                request(),
                &provider,
                Some(Budget {
                    available_gb: 8.0,
                    reclaimable_gb: 0.0,
                    total_gb: 8.0,
                    reserved_headroom_gb: 0.0,
                }),
                &[Candidate {
                    selection,
                    evidence: &staged,
                    basis: CandidateBasis::Measured,
                    unmodeled_activation_bytes: None,
                }],
            ),
            Selection::Selected {
                selection,
                needed_gb: 8.0,
                available_gb: 8.0,
            }
        );
    }

    /// sc-22738: an ordinary measured candidate that also fails a structural check is still
    /// excluded with the structural verdict — a measured basis is not a bypass.
    /// `CompositionMismatch` and `Invalid` both still exclude.
    #[test]
    fn structural_exclusions_still_exclude_a_measured_candidate() {
        // CompositionMismatch: the contract grew an engagement edge the captured composition lacks.
        let captured = evidence(MemoryStrategy::BoundedDecode);
        let mut changed_contract = contract();
        changed_contract.additional_prerequisites.push((
            MemoryStrategy::BoundedDecode,
            MemoryStrategyPrerequisite::Rung {
                rung: MemoryStrategy::StagedResidency,
                scope: MemoryPrerequisiteScope::EngagedInSameRequest,
            },
        ));
        let budget = Some(Budget {
            available_gb: 10.0,
            reclaimable_gb: 0.0,
            total_gb: 10.0,
            reserved_headroom_gb: 0.0,
        });
        assert_eq!(
            select_strategy(
                request(),
                &changed_contract,
                budget,
                &[Candidate {
                    selection: MemorySelection {
                        strategy: MemoryStrategy::BoundedDecode,
                        parameters: params(MemoryStrategy::BoundedDecode),
                        tier: tier(),
                    },
                    evidence: &captured,
                    basis: CandidateBasis::Measured,
                    unmodeled_activation_bytes: None,
                }],
            ),
            Selection::Unverified {
                reason: MemoryEvidenceVerdict::CompositionMismatch,
            }
        );

        // Invalid: the evidence key names the wrong backend family.
        let provider = staged_only_provider();
        let mut wrong_backend = evidence(MemoryStrategy::StagedResidency);
        rekey_composition(&mut wrong_backend, &provider);
        wrong_backend.key.backend = gen_core::MemoryBackend::Mlx;
        assert_eq!(
            select_strategy(
                request(),
                &provider,
                budget,
                &[Candidate {
                    selection: MemorySelection {
                        strategy: MemoryStrategy::StagedResidency,
                        parameters: Default::default(),
                        tier: tier(),
                    },
                    evidence: &wrong_backend,
                    basis: CandidateBasis::Measured,
                    unmodeled_activation_bytes: None,
                }],
            ),
            Selection::Unverified {
                reason: MemoryEvidenceVerdict::Invalid,
            }
        );
    }

    // ── sc-18096: estimate-backed candidates admit the full ladder behind the estimate margin ──

    /// An estimate-basis candidate for one strategy: synthesized evidence, `ImplementedUnverified`
    /// conformance, no observed peak, parity not run — the shape the MLX gate fabricates.
    fn estimate_evidence(
        strategy: MemoryStrategy,
        contract: &MemoryProviderContract,
    ) -> MemoryEvidence {
        let mut record = evidence(strategy);
        record.conformance = MemoryConformanceState::ImplementedUnverified;
        record.observed_peak_bytes = None;
        record.parity_result = MemoryParityResult::NotRun;
        rekey_composition(&mut record, contract);
        record
    }

    /// sc-18096: an estimate-only cell is admitted at exactly the policy-widened peak. The
    /// expected value is recomputed from the POLICY constant, so a selector that stops widening
    /// estimates (or grades them with the narrower stale margin) turns this red.
    #[test]
    fn estimate_candidates_are_admitted_at_exactly_the_policy_widened_peak() {
        let raw_peak_bytes: u64 = 10 * 1024 * 1024 * 1024;
        let provider = staged_only_provider();
        let mut staged = estimate_evidence(MemoryStrategy::StagedResidency, &provider);
        staged.predicted_peak_bytes = raw_peak_bytes;
        let result = select_strategy(
            request(),
            &provider,
            Some(Budget {
                available_gb: 11.0,
                reclaimable_gb: 0.0,
                total_gb: 11.0,
                reserved_headroom_gb: 0.0,
            }),
            &[Candidate {
                selection: MemorySelection {
                    strategy: MemoryStrategy::StagedResidency,
                    parameters: Default::default(),
                    tier: tier(),
                },
                evidence: &staged,
                basis: CandidateBasis::EstimateFloor,
                unmodeled_activation_bytes: None,
            }],
        );
        let Selection::Selected { needed_gb, .. } = result else {
            panic!("an implemented rung's estimate candidate must be selectable: {result:?}");
        };
        let expected_widened_bytes =
            (raw_peak_bytes as f64 * (1.0 + CANDLE_RECAPTURE_SPREAD)).ceil();
        assert_eq!(needed_gb, expected_widened_bytes / BYTES_PER_GIB);
        // sc-22508 DELETED the claim that used to stand here — "the candle estimate margin is
        // strictly wider than the candle stale margin, so this equality pins the ESTIMATE margin
        // specifically". There is no longer an estimate margin distinct from a stale one: an
        // undeclared floor and a stale measurement now resolve to the SAME
        // `CANDLE_RECAPTURE_SPREAD`, and the equality above therefore discriminates nothing about
        // WHICH allowance was charged.
        //
        // Assert the term instead — that is the axis that still carries information. This
        // candidate declares no activation split, so the policy must charge it the whole-peak
        // recapture spread; a wiring that reached the activation-envelope arm without a declared
        // term would sail past the numeric equality above and fail here.
        assert_eq!(
            crate::ladder_margin_policy::admission_allowance(AdmissionSubject {
                backend: MemoryBackend::Candle,
                basis: CandidateBasis::EstimateFloor,
                unmodeled_activation_bytes: None,
            })
            .term
            .as_key(),
            "same_cell_recapture_spread"
        );
    }

    /// Mutation check demanded by the story: prove the estimate widening is APPLIED. This
    /// estimate's raw peak fits the budget exactly — a selector whose estimate margin is zeroed
    /// selects it, flipping this red. The real selector grades it at the widened peak, which
    /// overflows into `Reject`.
    #[test]
    fn zeroing_the_estimate_margin_would_flip_this_rejection_into_a_selection() {
        let raw_peak_bytes: u64 = 8 * 1024 * 1024 * 1024;
        let provider = staged_only_provider();
        let mut staged = estimate_evidence(MemoryStrategy::StagedResidency, &provider);
        staged.predicted_peak_bytes = raw_peak_bytes;
        let result = select_strategy(
            request(),
            &provider,
            Some(Budget {
                available_gb: 8.0,
                reclaimable_gb: 0.0,
                total_gb: 8.0,
                reserved_headroom_gb: 0.0,
            }),
            &[Candidate {
                selection: MemorySelection {
                    strategy: MemoryStrategy::StagedResidency,
                    parameters: Default::default(),
                    tier: tier(),
                },
                evidence: &staged,
                basis: CandidateBasis::EstimateFloor,
                unmodeled_activation_bytes: None,
            }],
        );
        let Selection::Reject { needed_gb, .. } = result else {
            panic!(
                "an estimate must be graded at its WIDENED peak; selecting at the raw peak means \
                 the estimate margin was not applied: {result:?}"
            );
        };
        assert!(
            needed_gb > 8.0,
            "the reported requirement must carry the widening: {needed_gb}"
        );
    }

    /// sc-18096 precedence (sc-22738: measured is measured, there is no currency grade left):
    /// any eligible measured candidate at a rung supersedes every estimate at that rung, in
    /// either declaration order, and the measured selection stays byte-for-byte unwidened while
    /// the estimate coexists.
    #[test]
    fn measured_candidates_supersede_estimates_at_the_same_rung() {
        let provider = staged_only_provider();
        let selection = MemorySelection {
            strategy: MemoryStrategy::StagedResidency,
            parameters: Default::default(),
            tier: tier(),
        };
        let mut measured = evidence(MemoryStrategy::StagedResidency);
        rekey_composition(&mut measured, &provider);
        measured.predicted_peak_bytes = 8 * 1024 * 1024 * 1024;
        // The estimate claims a SMALLER peak than the measurement — the dangerous direction on a
        // fatal-OOM lane. It must not win merely by fitting more comfortably.
        let mut estimate = estimate_evidence(MemoryStrategy::StagedResidency, &provider);
        estimate.predicted_peak_bytes = 4 * 1024 * 1024 * 1024;
        let measured_candidate = Candidate {
            selection,
            evidence: &measured,
            basis: CandidateBasis::Measured,
            unmodeled_activation_bytes: None,
        };
        let estimate_candidate = Candidate {
            selection,
            evidence: &estimate,
            basis: CandidateBasis::EstimateFloor,
            unmodeled_activation_bytes: None,
        };
        let budget = Some(Budget {
            available_gb: 10.0,
            reclaimable_gb: 0.0,
            total_gb: 10.0,
            reserved_headroom_gb: 0.0,
        });
        let forward = select_strategy(
            request(),
            &provider,
            budget,
            &[measured_candidate, estimate_candidate],
        );
        let reverse = select_strategy(
            request(),
            &provider,
            budget,
            &[estimate_candidate, measured_candidate],
        );
        assert_eq!(forward, reverse);
        assert!(
            matches!(forward, Selection::Selected { needed_gb: 8.0, .. }),
            "the CURRENT measurement must win at its raw, unwidened peak: {forward:?}"
        );

        // And where the measurement does not fit, the estimate must NOT rescue
        // the rung: a guess never overrules a measurement's refusal.
        let tight = Some(Budget {
            available_gb: 5.0,
            reclaimable_gb: 0.0,
            total_gb: 5.0,
            reserved_headroom_gb: 0.0,
        });
        assert!(
            matches!(
                select_strategy(
                    request(),
                    &provider,
                    tight,
                    &[estimate_candidate, measured_candidate],
                ),
                Selection::Reject { .. }
            ),
            "an estimate must not overrule the measured refusal at its own rung"
        );
    }

    /// sc-22508 AC: **a 60 GB anchor-derived peak admits at every rung it truly fits on a 128 GB
    /// budget.** Under the retired blanket policy that peak was graded at `60 * 1.5041 = 90.2 GB`,
    /// so the whole 90.2..128 band of hosts that genuinely fit the render refused it. The anchor
    /// derivation prices its own terms, so the selector now grades it AT its peak.
    ///
    /// The test walks the ladder rung by rung rather than checking one budget, because "admits at
    /// every rung it truly fits" is a claim about the whole ladder: each rung's derived peak must
    /// be admitted on a host that holds exactly that peak, and every rung deeper than the request
    /// must too.
    #[test]
    fn a_sixty_gb_anchor_derived_peak_admits_at_every_rung_it_fits_on_a_128_gb_host() {
        let provider = contract();
        // Rung peaks in GB, resident..bounded-transformer. The resident rung IS the AC's 60 GB.
        let peaks_gb = [60.0_f64, 48.0, 36.0, 24.0, 12.0];
        let evidences = MemoryStrategy::ALL
            .into_iter()
            .zip(peaks_gb)
            .map(|(strategy, gb)| {
                let mut record = estimate_evidence(strategy, &provider);
                record.key.parameters = cumulative_params(strategy);
                record.predicted_peak_bytes = (gb * BYTES_PER_GIB) as u64;
                record
            })
            .collect::<Vec<_>>();
        let candidates = MemoryStrategy::ALL
            .into_iter()
            .zip(&evidences)
            .map(|(strategy, record)| Candidate {
                selection: MemorySelection {
                    strategy,
                    parameters: cumulative_params(strategy),
                    tier: tier(),
                },
                evidence: record,
                basis: CandidateBasis::EstimateAnchorDerived {
                    lane: AnchorDerivationLane::Video,
                },
                unmodeled_activation_bytes: None,
            })
            .collect::<Vec<_>>();

        // A 128 GB host. `available_gb` is what a real budget leaves after the OS and other
        // residents; sweeping it across the ladder is what makes the claim "every rung it fits".
        for (index, strategy) in MemoryStrategy::ALL.into_iter().enumerate() {
            // Exactly the bytes this rung's derived peak needs, and not one byte more: the raw
            // peak IS the admitted ceiling, so equality must fit.
            let available_gb = peaks_gb[index];
            let selection = select_strategy(
                request(),
                &provider,
                Some(Budget {
                    available_gb,
                    reclaimable_gb: 0.0,
                    total_gb: 128.0,
                    reserved_headroom_gb: 0.0,
                }),
                &candidates,
            );
            match selection {
                Selection::Selected {
                    selection: chosen,
                    needed_gb,
                    ..
                } => {
                    assert_eq!(
                        chosen.strategy, strategy,
                        "a host holding exactly the {strategy:?} derived peak must select that \
                         rung, not a deeper one"
                    );
                    assert!(
                        (needed_gb - available_gb).abs() < 1e-9,
                        "the admitted need must be the derived peak itself ({available_gb}), not a \
                         widened one: {needed_gb}"
                    );
                }
                other => panic!("{strategy:?} at exactly its derived peak must admit: {other:?}"),
            }
        }

        // The retired blanket margin is the mutation this test exists to catch: grading the 60 GB
        // resident peak at `60 * 1.5041` would need 90.24 GB, so a 128 GB host with 60 GB free
        // would have dropped to a deeper rung. Pin that the band really is closed.
        let blanket_widened_gb = 60.0 * (1.0 + 0.5040734033902377);
        assert!(
            blanket_widened_gb > 60.0 && blanket_widened_gb < 128.0,
            "the retired margin really did sit inside the 128 GB host's band"
        );
        assert_eq!(
            admitted_peak_bytes(
                candidates[0].admission_subject(MemoryBackend::Mlx),
                evidences[0].predicted_peak_bytes,
            ),
            evidences[0].predicted_peak_bytes,
            "a video anchor-derived candidate is graded at its peak, with no selector allowance"
        );
        // The IMAGE lane's derivation widens nothing (sc-22663), so the same peak on the image
        // lane is graded at its peak plus the backend's same-cell recapture spread — strictly
        // above the raw peak and strictly below the retired blanket widening.
        let image_admitted = admitted_peak_bytes(
            AdmissionSubject {
                basis: CandidateBasis::EstimateAnchorDerived {
                    lane: AnchorDerivationLane::Image,
                },
                ..candidates[0].admission_subject(MemoryBackend::Mlx)
            },
            evidences[0].predicted_peak_bytes,
        );
        let raw = evidences[0].predicted_peak_bytes;
        assert_eq!(
            image_admitted,
            raw + (raw as f64 * crate::ladder_margin_policy::MLX_RECAPTURE_SPREAD).ceil() as u64
        );
        assert!(image_admitted > raw);
        assert!((image_admitted as f64) < raw as f64 * (1.0 + 0.5040734033902377));
    }

    /// Active working-set uncertainty scales with the complete peak, without cached bytes.
    #[test]
    fn mlx_floor_uncertainty_tracks_active_peak_without_cache() {
        let provider = contract();
        let headroom_bytes = (6.0 * BYTES_PER_GIB) as u64;
        let small = (10.0 * BYTES_PER_GIB) as u64 + headroom_bytes;
        let large = (100.0 * BYTES_PER_GIB) as u64 + headroom_bytes;

        let mut small_record = estimate_evidence(MemoryStrategy::Resident, &provider);
        small_record.predicted_peak_bytes = small;
        let mut large_record = estimate_evidence(MemoryStrategy::Resident, &provider);
        large_record.predicted_peak_bytes = large;

        fn floor_of<'a>(record: &'a MemoryEvidence, headroom_bytes: u64) -> Candidate<'a> {
            Candidate {
                selection: MemorySelection {
                    strategy: MemoryStrategy::Resident,
                    parameters: cumulative_params(MemoryStrategy::Resident),
                    tier: tier(),
                },
                evidence: record,
                basis: CandidateBasis::EstimateFloor,
                unmodeled_activation_bytes: Some(headroom_bytes),
            }
        }
        let subject = |candidate: &Candidate<'_>| candidate.admission_subject(MemoryBackend::Mlx);

        let small_candidate = floor_of(&small_record, headroom_bytes);
        let large_candidate = floor_of(&large_record, headroom_bytes);
        let small_allowance = admitted_peak_bytes(subject(&small_candidate), small) - small;
        let large_allowance = admitted_peak_bytes(subject(&large_candidate), large) - large;

        for (peak, allowance) in [(small, small_allowance), (large, large_allowance)] {
            assert_eq!(
                allowance,
                (peak as f64 * crate::ladder_margin_policy::MLX_RECAPTURE_SPREAD).ceil() as u64
            );
            assert!(allowance < peak / 5);
        }
        assert!(large_allowance > small_allowance);
    }

    /// sc-18096: a fully estimate-backed ladder walks down to rung 4 under pressure, exactly like
    /// the measured and stale ladders — the epic's capability claim at the selector seam.
    #[test]
    fn a_fully_estimate_backed_ladder_can_select_a_deep_rung() {
        let provider = contract();
        let peaks = [40.0, 30.0, 20.0, 10.0, 2.0];
        let evidences = MemoryStrategy::ALL
            .into_iter()
            .zip(peaks)
            .map(|(strategy, gb)| {
                let mut record = estimate_evidence(strategy, &provider);
                record.key.parameters = cumulative_params(strategy);
                record.predicted_peak_bytes = (gb * BYTES_PER_GIB) as u64;
                record
            })
            .collect::<Vec<_>>();
        let candidates = MemoryStrategy::ALL
            .into_iter()
            .zip(&evidences)
            .map(|(strategy, record)| Candidate {
                selection: MemorySelection {
                    strategy,
                    parameters: cumulative_params(strategy),
                    tier: tier(),
                },
                evidence: record,
                basis: CandidateBasis::EstimateFloor,
                unmodeled_activation_bytes: None,
            })
            .collect::<Vec<_>>();
        let selection = select_strategy(
            request(),
            &provider,
            Some(Budget {
                available_gb: 3.0,
                reclaimable_gb: 0.0,
                total_gb: 48.0,
                reserved_headroom_gb: 0.0,
            }),
            &candidates,
        );
        assert!(
            matches!(
                selection,
                Selection::Selected {
                    selection: MemorySelection {
                        strategy: MemoryStrategy::BoundedTransformerResidency,
                        ..
                    },
                    ..
                }
            ),
            "an estimate ladder must stay walkable down to rung 4: {selection:?}"
        );
    }

    /// sc-18096: the selector's tracing records the estimate admission, which BASIS produced it,
    /// and both the raw and widened peaks, so a later OOM under this selection is attributable to
    /// a synthesized estimate rather than a measurement.
    #[test]
    fn tracing_records_estimate_admission_with_its_basis_and_the_widened_peak() {
        use std::io::Write;

        // Concurrent subscriber-less tests also drive these callsites; without the floor their
        // first hit can cache `Interest::never` and silently empty this capture (see test_env).
        crate::test_env::install_tracing_interest_floor();

        #[derive(Clone, Default)]
        struct Capture(Arc<Mutex<Vec<u8>>>);
        impl Write for Capture {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let capture = Capture::default();
        let writer = capture.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::INFO)
            .with_writer(move || writer.clone())
            .with_ansi(false)
            .without_time()
            .finish();

        let raw_peak_bytes: u64 = 10 * 1024 * 1024 * 1024;
        let provider = staged_only_provider();
        let mut staged = estimate_evidence(MemoryStrategy::StagedResidency, &provider);
        staged.predicted_peak_bytes = raw_peak_bytes;
        let result = tracing::subscriber::with_default(subscriber, || {
            select_strategy(
                request(),
                &provider,
                Some(Budget {
                    available_gb: 11.0,
                    reclaimable_gb: 0.0,
                    total_gb: 11.0,
                    reserved_headroom_gb: 0.0,
                }),
                &[Candidate {
                    selection: MemorySelection {
                        strategy: MemoryStrategy::StagedResidency,
                        parameters: Default::default(),
                        tier: tier(),
                    },
                    evidence: &staged,
                    basis: CandidateBasis::EstimateFittedCurve,
                    unmodeled_activation_bytes: None,
                }],
            )
        });
        assert!(matches!(result, Selection::Selected { .. }), "{result:?}");
        let output = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
        let widened_peak_bytes =
            (raw_peak_bytes as f64 * (1.0 + CANDLE_RECAPTURE_SPREAD)).ceil() as u64;
        assert!(
            output
                .contains("estimate-backed memory-strategy candidate admitted with widened margin"),
            "estimate admission event missing from trace output: {output}"
        );
        assert!(
            output.contains("basis=\"fitted_curve\"") || output.contains("basis=fitted_curve"),
            "the admission event must name which basis produced the estimate: {output}"
        );
        assert!(
            output.contains(&format!("raw_peak_bytes={raw_peak_bytes}")),
            "raw peak missing from trace output: {output}"
        );
        assert!(
            output.contains(&format!("widened_peak_bytes={widened_peak_bytes}")),
            "widened peak missing from trace output: {output}"
        );
        assert!(
            output.contains("memory-strategy selection uses an estimate-backed candidate"),
            "estimate-selection event missing from trace output: {output}"
        );
    }
}
