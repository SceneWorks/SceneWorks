//! Pure `cfg`-free `ADM-7`, `PAT-2`, `ADM-4`, `ADM-5`, and `OPT-6`/`OPT-8` public-cell
//! decision-diff & centralized admission suite (`SW-7055` / `APP-4`).
//!
//! Deliberately carries zero `#[cfg(target_os = ...)]` or backend feature gates so Linux CI,
//! macOS, and Windows all verify every single cell and invariant identically.

use std::collections::BTreeMap;

use gen_core::feature::{
    ComposedRenderPlan, EquivalentMemoryMeasureSpec, FeatureClass, FeatureHookBinding,
    FeatureInapplicabilityCode, FeatureInapplicabilityReason, FeatureMemoryEffect,
    FeatureParameterDomain, FeatureParameterSchema, FeatureParameterSpec, FeatureParameters,
    FeatureRegistry, FeatureRelations, FeatureRouteStructure, FeatureSpec, HookPoint, HookTiming,
    Pass0ConditioningRequirement, TransitionResidency,
};
use gen_core::{
    BoundedAttentionFeature, BoundedDecodeFeature, HeadChunkedAttentionFeature,
    MemoryBackendRealization, MemoryCacheState, MemoryParameterRanges, MemoryPhase,
    MemoryProviderContract, MemoryStrategy, MemoryStrategyParameters, MemoryStrategySupport,
    Modality, PhaseOperationLiveSet, PricedAllocation, RenderStage, RequestLiveSetPlan,
    KL2D_16CH_TILING_LAW,
};
use serde_json::{json, Value};

use crate::admission::{
    discover_equivalent_candidates, memory_decision_rung, route_admission_profile,
    stamp_memory_decision, stamp_memory_strategy_rung, strategy_rung_key, AdmissionDecision,
    AdmissionPhase, AdmissionPipeline, AdmissionRequest, AdmissionRouteFamily, BackendBudget,
    BudgetDomain, BudgetUnavailable, CandidateFeature, DomainBudget, EvaluationOrder,
    EvictionCredit, EvidenceBasis, EvidenceCoverage, ExactReplayPin, FailurePosture, MarginPolicy,
    MemoryBudgetSnapshot, PricingPlan, MEMORY_STRATEGY_KEY,
};
use crate::contracts::JsonObject;
use crate::resolved_options::{RouteField, RouteMemoryStrategy, RouteOptionFacts};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

#[derive(Clone)]
struct PhaseAwareMockBudget {
    backend: &'static str,
    plan_probe: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
    run_probe: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
    reclaimable_bytes: u64,
    margins: BTreeMap<BudgetDomain, MarginPolicy>,
}

impl PhaseAwareMockBudget {
    fn uniform(
        backend: &'static str,
        snapshot: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
    ) -> Self {
        Self {
            backend,
            plan_probe: snapshot.clone(),
            run_probe: snapshot,
            reclaimable_bytes: 0,
            margins: BTreeMap::new(),
        }
    }

    fn plan_and_run(
        backend: &'static str,
        plan_probe: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
        run_probe: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
    ) -> Self {
        Self {
            backend,
            plan_probe,
            run_probe,
            reclaimable_bytes: 0,
            margins: BTreeMap::new(),
        }
    }
}

impl BackendBudget for PhaseAwareMockBudget {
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

    fn margins(&self, domain: BudgetDomain) -> MarginPolicy {
        self.margins
            .get(&domain)
            .copied()
            .unwrap_or(MarginPolicy::ZERO)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LegacyOutcome {
    Admit,
    Refuse,
}

#[derive(Clone, Copy, Debug)]
enum PublicCellKind {
    Spacious,
    ExactFit,
    OneByteUnder,
    TightLadder,
    UnpricedOrdinary,
    UnpricedNewRecipe,
    ProbeUnavailablePrimary,
    ProbeUnavailableHostRam,
    WarmEviction,
}

fn family_backends_and_domains(family: AdmissionRouteFamily) -> Vec<(&'static str, BudgetDomain)> {
    match family {
        AdmissionRouteFamily::MlxImageRequest
        | AdmissionRouteFamily::MlxImageResidencyPolicy
        | AdmissionRouteFamily::MlxBespokeEditAndControl => {
            vec![("mlx", BudgetDomain::UnifiedMemory)]
        }
        AdmissionRouteFamily::CandleImageMain
        | AdmissionRouteFamily::CandleBespokeSharedLadder
        | AdmissionRouteFamily::CandleBespokeBaseFloor
        | AdmissionRouteFamily::CandleConditioningGate
        | AdmissionRouteFamily::CandleKreaControl
        | AdmissionRouteFamily::Dlss5 => {
            vec![("candle", BudgetDomain::DeviceVram)]
        }
        AdmissionRouteFamily::ImportedCheckpointHires
        | AdmissionRouteFamily::ImportedCheckpointWarmWorkspace
        | AdmissionRouteFamily::MossImage
        | AdmissionRouteFamily::InstantId
        | AdmissionRouteFamily::SenseNovaDirect
        | AdmissionRouteFamily::VideoStandard
        | AdmissionRouteFamily::VideoFailClosed
        | AdmissionRouteFamily::VideoScail2Plural
        | AdmissionRouteFamily::AudioYueAndYue2
        | AdmissionRouteFamily::TrainingIrisWorker
        | AdmissionRouteFamily::TrainingIrisApiSubmit
        | AdmissionRouteFamily::IrisRestoration
        | AdmissionRouteFamily::IrisDepth
        | AdmissionRouteFamily::VectorStarVector
        | AdmissionRouteFamily::DatasetBatchDescribeQwen38
        | AdmissionRouteFamily::RefModExtractAndBatch
        | AdmissionRouteFamily::Sam3Segmentation
        | AdmissionRouteFamily::DatasetUpscale => vec![
            ("mlx", BudgetDomain::UnifiedMemory),
            ("candle", BudgetDomain::DeviceVram),
        ],
        AdmissionRouteFamily::ModelConvert => vec![
            ("mlx", BudgetDomain::HostRam),
            ("candle", BudgetDomain::HostRam),
        ],
    }
}

fn dual_domain_plan(
    stage_id: &str,
    device_domain: BudgetDomain,
    device_bytes: u64,
    host_bytes: u64,
    basis: EvidenceBasis,
) -> PricingPlan {
    let op = PhaseOperationLiveSet {
        operation_id: stage_id.to_owned(),
        phase: MemoryPhase::Denoise,
        pass_index: 0,
        phase_index: 0,
        stream_geometries: Vec::new(),
        resident_weights: vec![
            PricedAllocation::new("device_weights", device_domain, device_bytes),
            PricedAllocation::new("host_workspace", BudgetDomain::HostRam, host_bytes),
        ],
        resident_overlays: Vec::new(),
        concurrent_stream_activations: Vec::new(),
        joint_workspaces: Vec::new(),
        retained_state: Vec::new(),
        evidence_peak: None,
    };
    PricingPlan::from_live_set(
        RequestLiveSetPlan {
            operations: vec![op],
            transitions: Vec::new(),
        },
        basis,
    )
}

#[test]
fn adm7_public_cell_decision_diff_covers_all_28_families_with_zero_unapproved_new_refusals() {
    assert_eq!(
        AdmissionRouteFamily::ALL.len(),
        28,
        "public-cell decision-diff suite expects all 28 canonical AdmissionRouteFamily profiles"
    );

    let tiers = ["q4", "q8", "bf16"];
    let geometries = ["1024x1024", "1536x1024"];

    let mut total_cells = 0usize;
    let mut unapproved_new_refusals: Vec<String> = Vec::new();
    let mut legacy_admitted_count = 0usize;
    let mut legacy_refused_count = 0usize;

    for &family in AdmissionRouteFamily::ALL {
        let profile = route_admission_profile(family);
        for (backend, domain) in family_backends_and_domains(family) {
            let route_id = format!("{}_{backend}", family.as_key());
            for (tier_idx, tier) in tiers.iter().enumerate() {
                for (geo_idx, geo) in geometries.iter().enumerate() {
                    let peak_bytes = (6 + tier_idx as u64 * 2 + geo_idx as u64) * GIB;
                    let reserve_bytes = 2 * GIB;

                    let cells = [
                        PublicCellKind::Spacious,
                        PublicCellKind::ExactFit,
                        PublicCellKind::OneByteUnder,
                        PublicCellKind::TightLadder,
                        PublicCellKind::UnpricedOrdinary,
                        PublicCellKind::UnpricedNewRecipe,
                        PublicCellKind::ProbeUnavailablePrimary,
                        PublicCellKind::ProbeUnavailableHostRam,
                        PublicCellKind::WarmEviction,
                    ];

                    for cell in cells {
                        if matches!(cell, PublicCellKind::ProbeUnavailableHostRam)
                            && (!profile.separates_host_and_device
                                || domain != BudgetDomain::DeviceVram)
                        {
                            continue;
                        }

                        total_cells += 1;
                        let (request, budget, legacy_expected) = match cell {
                            PublicCellKind::Spacious => {
                                let cand = CandidateFeature::equivalent(
                                    None,
                                    MemoryStrategy::Resident,
                                    MemoryStrategyParameters::default(),
                                    PricingPlan::single_stage(
                                        format!("denoise_{geo}"),
                                        MemoryPhase::Denoise,
                                        domain,
                                        peak_bytes,
                                        EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                                        EvidenceBasis::Measured,
                                    ),
                                    "resident",
                                );
                                let req = AdmissionRequest::new(
                                    &route_id,
                                    backend,
                                    *tier,
                                    domain,
                                    vec![cand],
                                )
                                .with_profile(&profile);
                                let budget = PhaseAwareMockBudget::uniform(
                                    backend,
                                    Ok(MemoryBudgetSnapshot::single_domain(
                                        DomainBudget::new(
                                            domain,
                                            peak_bytes + reserve_bytes + 4 * GIB,
                                            0,
                                            0,
                                            reserve_bytes,
                                        ),
                                        MemoryCacheState::Cold,
                                    )),
                                );
                                (req, budget, LegacyOutcome::Admit)
                            }
                            PublicCellKind::ExactFit => {
                                // §6.12 / B4: exact equality fits (`needed == effective`).
                                let cand = CandidateFeature::equivalent(
                                    None,
                                    MemoryStrategy::Resident,
                                    MemoryStrategyParameters::default(),
                                    PricingPlan::single_stage(
                                        format!("denoise_{geo}"),
                                        MemoryPhase::Denoise,
                                        domain,
                                        peak_bytes,
                                        EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                                        EvidenceBasis::Measured,
                                    ),
                                    "resident",
                                );
                                let req = AdmissionRequest::new(
                                    &route_id,
                                    backend,
                                    *tier,
                                    domain,
                                    vec![cand],
                                )
                                .with_profile(&profile);
                                let budget = PhaseAwareMockBudget::uniform(
                                    backend,
                                    Ok(MemoryBudgetSnapshot::single_domain(
                                        DomainBudget::new(
                                            domain,
                                            peak_bytes + reserve_bytes,
                                            0,
                                            0,
                                            reserve_bytes,
                                        ),
                                        MemoryCacheState::Cold,
                                    )),
                                );
                                (req, budget, LegacyOutcome::Admit)
                            }
                            PublicCellKind::OneByteUnder => {
                                // §6.12 / B4: 1 byte over effective budget refuses cleanly.
                                let cand = CandidateFeature::equivalent(
                                    None,
                                    MemoryStrategy::Resident,
                                    MemoryStrategyParameters::default(),
                                    PricingPlan::single_stage(
                                        format!("denoise_{geo}"),
                                        MemoryPhase::Denoise,
                                        domain,
                                        peak_bytes + 1,
                                        EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                                        EvidenceBasis::Measured,
                                    ),
                                    "resident",
                                );
                                let req = AdmissionRequest::new(
                                    &route_id,
                                    backend,
                                    *tier,
                                    domain,
                                    vec![cand],
                                )
                                .with_profile(&profile);
                                let budget = PhaseAwareMockBudget::uniform(
                                    backend,
                                    Ok(MemoryBudgetSnapshot::single_domain(
                                        DomainBudget::new(
                                            domain,
                                            peak_bytes + reserve_bytes,
                                            0,
                                            0,
                                            reserve_bytes,
                                        ),
                                        MemoryCacheState::Cold,
                                    )),
                                );
                                (req, budget, LegacyOutcome::Refuse)
                            }
                            PublicCellKind::TightLadder => {
                                let resident = CandidateFeature::equivalent(
                                    None,
                                    MemoryStrategy::Resident,
                                    MemoryStrategyParameters::default(),
                                    PricingPlan::single_stage(
                                        format!("denoise_{geo}"),
                                        MemoryPhase::Denoise,
                                        domain,
                                        peak_bytes + 2 * GIB,
                                        EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                                        EvidenceBasis::Measured,
                                    ),
                                    "resident",
                                );
                                let staged = CandidateFeature::equivalent(
                                    None,
                                    MemoryStrategy::StagedResidency,
                                    MemoryStrategyParameters::default(),
                                    PricingPlan::single_stage(
                                        format!("denoise_{geo}"),
                                        MemoryPhase::Denoise,
                                        domain,
                                        peak_bytes,
                                        EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                                        EvidenceBasis::Measured,
                                    ),
                                    "staged_residency",
                                );
                                let req = AdmissionRequest::new(
                                    &route_id,
                                    backend,
                                    *tier,
                                    domain,
                                    vec![resident, staged],
                                )
                                .with_profile(&profile);
                                let budget = PhaseAwareMockBudget::uniform(
                                    backend,
                                    Ok(MemoryBudgetSnapshot::single_domain(
                                        DomainBudget::new(
                                            domain,
                                            peak_bytes + reserve_bytes,
                                            0,
                                            0,
                                            reserve_bytes,
                                        ),
                                        MemoryCacheState::Cold,
                                    )),
                                );
                                (req, budget, LegacyOutcome::Admit)
                            }
                            PublicCellKind::UnpricedOrdinary => {
                                let cand = CandidateFeature::equivalent(
                                    None,
                                    MemoryStrategy::Resident,
                                    MemoryStrategyParameters::default(),
                                    PricingPlan::unpriced(
                                        format!("denoise_{geo}"),
                                        MemoryPhase::Denoise,
                                        domain,
                                        EvidenceBasis::Unpriced,
                                    ),
                                    "resident",
                                );
                                let req = AdmissionRequest::new(
                                    &route_id,
                                    backend,
                                    *tier,
                                    domain,
                                    vec![cand],
                                )
                                .with_profile(&profile);
                                let budget = PhaseAwareMockBudget::uniform(
                                    backend,
                                    Ok(MemoryBudgetSnapshot::single_domain(
                                        DomainBudget::new(
                                            domain,
                                            peak_bytes + reserve_bytes,
                                            0,
                                            0,
                                            reserve_bytes,
                                        ),
                                        MemoryCacheState::Cold,
                                    )),
                                );
                                let expected = match profile
                                    .unpriced_posture(backend, EvidenceBasis::Unpriced)
                                {
                                    FailurePosture::AdmitUnpriced => LegacyOutcome::Admit,
                                    _ => LegacyOutcome::Refuse,
                                };
                                (req, budget, expected)
                            }
                            PublicCellKind::UnpricedNewRecipe => {
                                // §6.12: a new recipe with unclassified evidence ALWAYS refuses
                                // fail-closed regardless of the route's ordinary legacy posture.
                                let cand = CandidateFeature::equivalent(
                                    None,
                                    MemoryStrategy::Resident,
                                    MemoryStrategyParameters::default(),
                                    PricingPlan::unpriced(
                                        format!("low_res_start_{geo}"),
                                        MemoryPhase::Denoise,
                                        domain,
                                        EvidenceBasis::Unpriced,
                                    )
                                    .with_new_recipe("low_res_start"),
                                    "resident",
                                );
                                let req = AdmissionRequest::new(
                                    &route_id,
                                    backend,
                                    *tier,
                                    domain,
                                    vec![cand],
                                )
                                .with_profile(&profile);
                                let budget = PhaseAwareMockBudget::uniform(
                                    backend,
                                    Ok(MemoryBudgetSnapshot::single_domain(
                                        DomainBudget::new(
                                            domain,
                                            peak_bytes + reserve_bytes,
                                            0,
                                            0,
                                            reserve_bytes,
                                        ),
                                        MemoryCacheState::Cold,
                                    )),
                                );
                                (req, budget, LegacyOutcome::Refuse)
                            }
                            PublicCellKind::ProbeUnavailablePrimary => {
                                let cand = CandidateFeature::equivalent(
                                    None,
                                    MemoryStrategy::Resident,
                                    MemoryStrategyParameters::default(),
                                    PricingPlan::single_stage(
                                        format!("denoise_{geo}"),
                                        MemoryPhase::Denoise,
                                        domain,
                                        peak_bytes,
                                        EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                                        EvidenceBasis::Measured,
                                    ),
                                    "resident",
                                );
                                let req = AdmissionRequest::new(
                                    &route_id,
                                    backend,
                                    *tier,
                                    domain,
                                    vec![cand],
                                )
                                .with_profile(&profile);
                                let budget = PhaseAwareMockBudget::uniform(
                                    backend,
                                    Err(BudgetUnavailable::new(
                                        domain,
                                        "probe_unavailable",
                                        "live probe unavailable",
                                    )
                                    .with_source("cached_nvidia_smi_preflight")),
                                );
                                let expected = match profile.probe_unavailable_posture(
                                    backend,
                                    domain,
                                    EvidenceBasis::Measured,
                                ) {
                                    FailurePosture::AdmitOnProbeUnavailable => LegacyOutcome::Admit,
                                    _ => LegacyOutcome::Refuse,
                                };
                                (req, budget, expected)
                            }
                            PublicCellKind::ProbeUnavailableHostRam => {
                                let cand = CandidateFeature::equivalent(
                                    None,
                                    MemoryStrategy::Resident,
                                    MemoryStrategyParameters::default(),
                                    dual_domain_plan(
                                        &format!("dual_{geo}"),
                                        domain,
                                        peak_bytes,
                                        4 * GIB,
                                        EvidenceBasis::Measured,
                                    ),
                                    "resident",
                                );
                                let req = AdmissionRequest::new(
                                    &route_id,
                                    backend,
                                    *tier,
                                    domain,
                                    vec![cand],
                                )
                                .with_profile(&profile);
                                // Snapshot supplies DeviceVram only, omitting HostRam.
                                let budget = PhaseAwareMockBudget::uniform(
                                    backend,
                                    Ok(MemoryBudgetSnapshot::single_domain(
                                        DomainBudget::new(
                                            domain,
                                            peak_bytes + reserve_bytes,
                                            0,
                                            0,
                                            reserve_bytes,
                                        ),
                                        MemoryCacheState::Cold,
                                    )),
                                );
                                let expected = match profile.probe_unavailable_posture(
                                    backend,
                                    BudgetDomain::HostRam,
                                    EvidenceBasis::Measured,
                                ) {
                                    FailurePosture::AdmitOnProbeUnavailable => LegacyOutcome::Admit,
                                    _ => LegacyOutcome::Refuse,
                                };
                                (req, budget, expected)
                            }
                            PublicCellKind::WarmEviction => {
                                let cand = CandidateFeature::equivalent(
                                    None,
                                    MemoryStrategy::Resident,
                                    MemoryStrategyParameters::default(),
                                    PricingPlan::single_stage(
                                        format!("denoise_{geo}"),
                                        MemoryPhase::Denoise,
                                        domain,
                                        peak_bytes,
                                        EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                                        EvidenceBasis::Measured,
                                    ),
                                    "resident",
                                );
                                let req = AdmissionRequest::new(
                                    &route_id,
                                    backend,
                                    *tier,
                                    domain,
                                    vec![cand],
                                )
                                .with_profile(&profile);
                                // Total = peak + reserve + 4 GiB, committed = 8 GiB, reclaimable = 4 GiB
                                // -> effective = (peak + reserve + 4 - 8 + 4) - reserve = peak (exact fit via warm eviction).
                                let base_budget = DomainBudget::new(
                                    domain,
                                    peak_bytes + reserve_bytes + 4 * GIB,
                                    8 * GIB,
                                    0,
                                    reserve_bytes,
                                );
                                let credit = EvictionCredit::for_domain_budget(
                                    &base_budget,
                                    4 * GIB,
                                    0,
                                    "generator_cache",
                                );
                                let credited = base_budget.with_eviction_credit(&credit);
                                assert_eq!(credited.effective_bytes(), peak_bytes);
                                let budget = PhaseAwareMockBudget::uniform(
                                    backend,
                                    Ok(MemoryBudgetSnapshot::single_domain(
                                        credited,
                                        MemoryCacheState::Warm,
                                    )),
                                );
                                (req, budget, LegacyOutcome::Admit)
                            }
                        };

                        let decision = AdmissionPipeline::admit_plan(&request, &budget);
                        let actual = match &decision {
                            AdmissionDecision::Admit(_) => LegacyOutcome::Admit,
                            AdmissionDecision::Refuse(refusal) => {
                                // Every refusal MUST carry structured fields + actionable message.
                                assert!(
                                    !refusal.reason_code.is_empty() && !refusal.message.is_empty(),
                                    "refusal on {route_id}/{tier}/{geo}/{cell:?} must be typed"
                                );
                                if refusal.reason_code == "insufficient_memory" {
                                    assert!(
                                        !refusal.suggestions.is_empty(),
                                        "insufficient_memory refusal on {route_id}/{tier}/{geo}/{cell:?} must include actionable suggestions"
                                    );
                                    assert!(
                                        !refusal.tried_tiers.is_empty(),
                                        "insufficient_memory refusal on {route_id}/{tier}/{geo}/{cell:?} must record tried tiers/rungs"
                                    );
                                }
                                LegacyOutcome::Refuse
                            }
                            AdmissionDecision::NotRouted { .. } => {
                                panic!("routed cell unexpectedly returned NotRouted")
                            }
                        };

                        match legacy_expected {
                            LegacyOutcome::Admit => legacy_admitted_count += 1,
                            LegacyOutcome::Refuse => legacy_refused_count += 1,
                        }

                        if legacy_expected == LegacyOutcome::Admit
                            && actual == LegacyOutcome::Refuse
                        {
                            unapproved_new_refusals.push(format!(
                                "{route_id} tier={tier} geo={geo} cell={cell:?}: legacy=Admit actual={decision:?}"
                            ));
                        }
                        assert_eq!(
                            actual, legacy_expected,
                            "decision diff mismatch on {route_id} tier={tier} geo={geo} cell={cell:?}: {decision:?}"
                        );
                    }
                }
            }
        }
    }

    assert!(
        total_cells >= 2000,
        "expected comprehensive public-cell matrix across all 25 families, evaluated {total_cells} cells"
    );
    assert!(legacy_admitted_count > 0 && legacy_refused_count > 0);
    assert_eq!(
        unapproved_new_refusals.len(),
        0,
        "ADM-7 violation: unapproved newly refused cells detected:\n{}",
        unapproved_new_refusals.join("\n")
    );
}

#[test]
fn adm7_floor_vs_ladder_evaluation_order_is_explicit_and_deterministic() {
    let krea_control = route_admission_profile(AdmissionRouteFamily::CandleKreaControl);
    assert_eq!(krea_control.evaluation_order, EvaluationOrder::FloorFirst);

    for family in [
        AdmissionRouteFamily::CandleConditioningGate,
        AdmissionRouteFamily::CandleImageMain,
        AdmissionRouteFamily::MlxImageRequest,
        AdmissionRouteFamily::VideoStandard,
    ] {
        assert_eq!(
            route_admission_profile(family).evaluation_order,
            EvaluationOrder::LadderFirst,
            "{} must evaluate LadderFirst",
            family.as_key()
        );
    }

    // Verify FloorFirst vs LadderFirst ordering produces deterministic decisions when a route's
    // base floor exceeds budget while a ladder candidate would fit.
    let floor_candidate = CandidateFeature::equivalent(
        None,
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        PricingPlan::single_stage(
            "krea_control_floor",
            MemoryPhase::Denoise,
            BudgetDomain::DeviceVram,
            18 * GIB,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Floor,
        ),
        "floor",
    );
    let ladder_candidate = CandidateFeature::equivalent(
        None,
        MemoryStrategy::StagedResidency,
        MemoryStrategyParameters::default(),
        PricingPlan::single_stage(
            "krea_control_ladder",
            MemoryPhase::Denoise,
            BudgetDomain::DeviceVram,
            12 * GIB,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Measured,
        ),
        "staged_residency",
    );
    let tight_14gib = PhaseAwareMockBudget::uniform(
        "candle",
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, 14 * GIB, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
    );

    // FloorFirst route evaluates its floor gate first (single floor candidate refuses at 14 GiB).
    let floor_req = AdmissionRequest::new(
        "krea_control_candle",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        vec![floor_candidate.clone()],
    )
    .with_profile(&krea_control);
    let floor_decision = AdmissionPipeline::admit_plan(&floor_req, &tight_14gib);
    assert_eq!(
        floor_decision
            .refusal()
            .expect("FloorFirst refuses")
            .reason_code,
        "insufficient_memory"
    );

    // LadderFirst route evaluates ladder rungs and admits StagedResidency (12 GiB <= 14 GiB).
    let ladder_req = AdmissionRequest::new(
        "flux_control_candle",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        vec![floor_candidate, ladder_candidate],
    )
    .with_profile(&route_admission_profile(
        AdmissionRouteFamily::CandleConditioningGate,
    ));
    let ladder_decision = AdmissionPipeline::admit_plan(&ladder_req, &tight_14gib);
    assert_eq!(
        ladder_decision
            .admitted()
            .expect("LadderFirst admits")
            .strategy,
        MemoryStrategy::StagedResidency
    );
}

#[test]
fn adm1_adm8_probe_source_consolidation_yields_identical_decisions_across_sources() {
    let sources = [
        "cached_nvidia_smi_preflight",
        "fresh_blocking_nvidia_smi",
        "live_cuda_driver_mem_get_info",
    ];
    for (family, expect_refuse) in [
        (AdmissionRouteFamily::CandleImageMain, false),
        (AdmissionRouteFamily::VideoFailClosed, true),
        (AdmissionRouteFamily::MossImage, true),
        (AdmissionRouteFamily::InstantId, false),
    ] {
        let profile = route_admission_profile(family);
        let cand = CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            PricingPlan::single_stage(
                "denoise",
                MemoryPhase::Denoise,
                BudgetDomain::DeviceVram,
                12 * GIB,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                EvidenceBasis::Measured,
            ),
            "resident",
        );
        let req = AdmissionRequest::new(
            family.as_key(),
            "candle",
            "q8",
            BudgetDomain::DeviceVram,
            vec![cand],
        )
        .with_profile(&profile);

        for source in sources {
            let budget = PhaseAwareMockBudget::uniform(
                "candle",
                Err(BudgetUnavailable::new(
                    BudgetDomain::DeviceVram,
                    "vram_probe_unavailable",
                    "driver query failed",
                )
                .with_source(source)),
            );
            let decision = AdmissionPipeline::admit_plan(&req, &budget);
            assert_eq!(
                decision.refusal().is_some(),
                expect_refuse,
                "family {} under probe source {source} must respect its declared posture",
                family.as_key()
            );
            if let Some(refusal) = decision.refusal() {
                assert_eq!(refusal.reason_code, "budget_probe_unavailable");
                assert!(refusal.message.contains(source));
                assert!(!refusal.suggestions.is_empty());
            }
        }
    }
}

#[test]
fn e1_opt6_opt8_plan_run_exact_replay_and_regenerate_round_trip_for_image_and_video() {
    for (route_id, family, backend, domain) in [
        (
            "flux1_dev",
            AdmissionRouteFamily::MlxImageRequest,
            "mlx",
            BudgetDomain::UnifiedMemory,
        ),
        (
            "wan_2_2_ti2v_5b",
            AdmissionRouteFamily::VideoStandard,
            "candle",
            BudgetDomain::DeviceVram,
        ),
    ] {
        let profile = route_admission_profile(family);
        let resident = CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            PricingPlan::single_stage(
                "denoise",
                MemoryPhase::Denoise,
                domain,
                16 * GIB,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                EvidenceBasis::Measured,
            ),
            "resident",
        );
        let bounded = CandidateFeature::equivalent(
            Some("bounded_decode".to_owned()),
            MemoryStrategy::BoundedDecode,
            MemoryStrategyParameters::default(),
            PricingPlan::single_stage(
                "decode",
                MemoryPhase::Decode,
                domain,
                10 * GIB,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                EvidenceBasis::Measured,
            ),
            "bounded_decode",
        );
        let request = AdmissionRequest::new(
            route_id,
            backend,
            "q8",
            domain,
            vec![resident.clone(), bounded.clone()],
        )
        .with_profile(&profile);

        // 1. Plan admits Resident on spacious cold snapshot; Run warm recheck keeps identical digest.
        let plan_run_spacious = PhaseAwareMockBudget::plan_and_run(
            backend,
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(domain, 24 * GIB, 0, 0, 2 * GIB),
                MemoryCacheState::Cold,
            )),
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(domain, 24 * GIB, 4 * GIB, 4 * GIB, 2 * GIB),
                MemoryCacheState::Warm,
            )),
        );
        let plan_admitted = AdmissionPipeline::admit_plan(&request, &plan_run_spacious)
            .admitted()
            .cloned()
            .expect("Plan admits Resident");
        let run_admitted =
            AdmissionPipeline::admit_run(&plan_admitted, &request, &plan_run_spacious)
                .admitted()
                .cloned()
                .expect("Run warm recheck admits Resident");
        assert_eq!(run_admitted.phase, AdmissionPhase::Run);
        assert!(!run_admitted.reselected_at_run);
        assert_eq!(run_admitted.plan_digest, plan_admitted.plan_digest);

        // 2. Canonical stamp writer records stable advanced.memoryStrategy wire shape.
        let mut advanced = JsonObject::new();
        stamp_memory_decision(&mut advanced, &run_admitted);
        assert_eq!(memory_decision_rung(&advanced).as_deref(), Some("resident"));
        let mut payload = JsonObject::new();
        payload.insert("advanced".to_owned(), Value::Object(advanced.clone()));
        let facts = RouteOptionFacts::from_payload_syntax(&payload);
        assert_eq!(
            facts.memory_strategy,
            RouteField::Valid(RouteMemoryStrategy {
                rung: Some("resident".to_owned()),
                selected_feature_id: None,
                minimum_bytes: None,
            })
        );

        // 3. Tight Run budget on fresh generation reselects Equivalent rung (`reselected_at_run = true`).
        let tightened_run = PhaseAwareMockBudget::plan_and_run(
            backend,
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(domain, 24 * GIB, 0, 0, 2 * GIB),
                MemoryCacheState::Cold,
            )),
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(domain, 14 * GIB, 0, 0, 2 * GIB),
                MemoryCacheState::Warm,
            )),
        );
        let reselected = AdmissionPipeline::admit_run(&plan_admitted, &request, &tightened_run)
            .admitted()
            .cloned()
            .expect("fresh generation Run reselects fitting Equivalent rung");
        assert!(reselected.reselected_at_run);
        assert_eq!(reselected.strategy, MemoryStrategy::BoundedDecode);
        assert_eq!(
            reselected.selected_feature_id.as_deref(),
            Some("bounded_decode")
        );

        // 4. OPT-6 exact replay locks the stamped rung and fails closed with ReplayUnavailable when
        //    live Run memory cannot satisfy it (never silently substitutes bounded_decode).
        let replay_pin = ExactReplayPin::from_rung(
            memory_decision_rung(&advanced).expect("stamped rung present"),
        );
        let replay_request = request.clone().with_exact_replay(replay_pin);
        let replay_refusal =
            AdmissionPipeline::admit_run(&plan_admitted, &replay_request, &tightened_run)
                .refusal()
                .cloned()
                .expect("exact replay must refuse when stamped rung cannot fit");
        assert_eq!(replay_refusal.reason_code, "replay_unavailable");
        let replay = replay_refusal
            .replay_unavailable
            .expect("ReplayUnavailable payload present");
        assert_eq!(replay.reason, "quality_rung_unavailable");
        assert_eq!(replay.field, "advanced.memoryStrategy.rung");
        assert!(!replay_refusal.suggestions.is_empty());

        // 5. OPT-8 asset-based regenerate strips machine decisions (`advanced.memoryStrategy`),
        //    so current admission freely selects the fitting `bounded_decode` rung on the tight host.
        let mut regen_payload = payload.clone();
        sceneworks_options::upgrade::strip_machine_decisions(&mut regen_payload);
        let regen_advanced = regen_payload["advanced"]
            .as_object()
            .expect("advanced remains object");
        assert!(
            !regen_advanced.contains_key(MEMORY_STRATEGY_KEY),
            "regenerate must strip previous machine decision"
        );
        assert_eq!(memory_decision_rung(regen_advanced), None);
        let regen_admitted = AdmissionPipeline::admit_plan(
            &request,
            &PhaseAwareMockBudget::uniform(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, 14 * GIB, 0, 0, 2 * GIB),
                    MemoryCacheState::Cold,
                )),
            ),
        )
        .admitted()
        .cloned()
        .expect("regenerated request without replay pin selects fitting Equivalent rung");
        assert_eq!(regen_admitted.strategy, MemoryStrategy::BoundedDecode);
    }
}

#[test]
fn adm5_stamp_memory_strategy_rung_preserves_canonical_object_shape() {
    let mut raw_settings = JsonObject::new();
    stamp_memory_strategy_rung(
        &mut raw_settings,
        MemoryStrategy::BoundedTransformerResidency,
        "candle",
        Some("q4"),
        Some(11 * GIB),
    );
    assert_eq!(
        memory_decision_rung(&raw_settings).as_deref(),
        Some("bounded_transformer_residency")
    );
    assert_eq!(
        raw_settings[MEMORY_STRATEGY_KEY],
        json!({
            "rung": "bounded_transformer_residency",
            "backend": "candle",
            "tier": "q4",
            "pricedPeakBytes": 11 * GIB,
        })
    );
    let mut payload = JsonObject::new();
    payload.insert("advanced".to_owned(), Value::Object(raw_settings));
    let facts = RouteOptionFacts::from_payload_syntax(&payload);
    assert_eq!(
        facts.memory_strategy,
        RouteField::Valid(RouteMemoryStrategy {
            rung: Some("bounded_transformer_residency".to_owned()),
            selected_feature_id: None,
            minimum_bytes: None,
        })
    );
}

// -------------------------------------------------------------------------------------------------
// PAT-2: Generic shared-rung (`EquivalentMemoryMeasureSpec`) discovery, pricing & selection in
// `AdmissionPipeline` with ZERO hard-coded rung lists (`SW-7055`, `MEM-4`, `DEC-8`, `AP3`).
// -------------------------------------------------------------------------------------------------

struct SyntheticCoreSharedRung;

impl FeatureSpec for SyntheticCoreSharedRung {
    fn id(&self) -> &'static str {
        "synthetic_core_shared_rung"
    }

    fn version(&self) -> u32 {
        1
    }

    fn class(&self) -> FeatureClass {
        FeatureClass::Equivalent
    }

    fn parameter_schema(&self, _route: Option<&FeatureRouteStructure>) -> FeatureParameterSchema {
        FeatureParameterSchema {
            version: 1,
            parameters: vec![FeatureParameterSpec {
                name: "window_factor",
                required: true,
                domain: FeatureParameterDomain::IntegerRange {
                    min: 2,
                    max: 16,
                    default: Some(4),
                    allowed_values: None,
                },
                description: "Synthetic shared-layer window factor",
            }],
        }
    }

    fn relations(&self) -> FeatureRelations {
        FeatureRelations {
            requires_capabilities: vec!["attention_op"],
            ..Default::default()
        }
    }

    fn hook_bindings(&self) -> Vec<FeatureHookBinding> {
        vec![FeatureHookBinding {
            hook_point: HookPoint::AttentionBlock,
            stage: RenderStage::Denoise,
            timing: HookTiming::Observe,
            pass_scope: None,
            result_changing: false,
        }]
    }

    fn memory_effect(&self) -> FeatureMemoryEffect {
        FeatureMemoryEffect {
            extra_resident_weight_bytes: 0,
            transition_residency: TransitionResidency::None,
            introduces_denoise_phase_boundary: false,
            introduces_pass_boundary: false,
            retains_single_pass_schedule: true,
        }
    }

    fn equivalent_memory_measure(&self) -> Option<EquivalentMemoryMeasureSpec> {
        Some(EquivalentMemoryMeasureSpec {
            strategy: MemoryStrategy::BoundedAttention,
            shared_layer: "AttentionOp",
            quality_bound: "synthetic_bit_exact_window_equivalence",
            memory_reduction_law: "peak_attention_score_scaled_by_1_over_window_factor",
            reduces_activation_or_residency_peak: true,
        })
    }

    fn inapplicability_reasons(
        &self,
        route: &FeatureRouteStructure,
    ) -> Vec<FeatureInapplicabilityReason> {
        if route.supports_attention_op() {
            Vec::new()
        } else {
            vec![FeatureInapplicabilityReason {
                code: FeatureInapplicabilityCode::MissingBoundedAttentionSupport,
                message: format!("route '{}' lacks AttentionOp", route.route_id),
            }]
        }
    }

    fn rewrite_plan(
        &self,
        _route: &FeatureRouteStructure,
        _plan: &mut ComposedRenderPlan,
        _parameters: &FeatureParameters,
    ) -> gen_core::Result<()> {
        Ok(())
    }
}

struct SyntheticCoreRecipeAttempt;

impl FeatureSpec for SyntheticCoreRecipeAttempt {
    fn id(&self) -> &'static str {
        "synthetic_core_recipe_shortcut"
    }

    fn version(&self) -> u32 {
        1
    }

    fn class(&self) -> FeatureClass {
        FeatureClass::Recipe
    }

    fn parameter_schema(&self, _route: Option<&FeatureRouteStructure>) -> FeatureParameterSchema {
        FeatureParameterSchema {
            version: 1,
            parameters: Vec::new(),
        }
    }

    fn relations(&self) -> FeatureRelations {
        FeatureRelations::default()
    }

    fn hook_bindings(&self) -> Vec<FeatureHookBinding> {
        vec![FeatureHookBinding {
            hook_point: HookPoint::AttentionBlock,
            stage: RenderStage::Denoise,
            timing: HookTiming::Observe,
            pass_scope: None,
            result_changing: true,
        }]
    }

    fn memory_effect(&self) -> FeatureMemoryEffect {
        FeatureMemoryEffect {
            extra_resident_weight_bytes: 0,
            transition_residency: TransitionResidency::None,
            introduces_denoise_phase_boundary: false,
            introduces_pass_boundary: false,
            retains_single_pass_schedule: true,
        }
    }

    fn equivalent_memory_measure(&self) -> Option<EquivalentMemoryMeasureSpec> {
        // Deliberately advertises a measure on a Recipe spec to prove MEM-4 excludes it.
        Some(EquivalentMemoryMeasureSpec {
            strategy: MemoryStrategy::BoundedAttention,
            shared_layer: "AttentionOp",
            quality_bound: "invalid_recipe",
            memory_reduction_law: "cuts_memory_by_mutating_output",
            reduces_activation_or_residency_peak: true,
        })
    }

    fn inapplicability_reasons(
        &self,
        _route: &FeatureRouteStructure,
    ) -> Vec<FeatureInapplicabilityReason> {
        Vec::new()
    }

    fn rewrite_plan(
        &self,
        _route: &FeatureRouteStructure,
        _plan: &mut ComposedRenderPlan,
        _parameters: &FeatureParameters,
    ) -> gen_core::Result<()> {
        Ok(())
    }
}

struct SyntheticCoreDiagnosticAttempt;

impl FeatureSpec for SyntheticCoreDiagnosticAttempt {
    fn id(&self) -> &'static str {
        "synthetic_core_diagnostic_probe"
    }

    fn version(&self) -> u32 {
        1
    }

    fn class(&self) -> FeatureClass {
        FeatureClass::Diagnostic
    }

    fn parameter_schema(&self, _route: Option<&FeatureRouteStructure>) -> FeatureParameterSchema {
        FeatureParameterSchema {
            version: 1,
            parameters: Vec::new(),
        }
    }

    fn relations(&self) -> FeatureRelations {
        FeatureRelations::default()
    }

    fn hook_bindings(&self) -> Vec<FeatureHookBinding> {
        vec![FeatureHookBinding {
            hook_point: HookPoint::AttentionBlock,
            stage: RenderStage::Denoise,
            timing: HookTiming::Observe,
            pass_scope: None,
            result_changing: false,
        }]
    }

    fn memory_effect(&self) -> FeatureMemoryEffect {
        FeatureMemoryEffect {
            extra_resident_weight_bytes: 0,
            transition_residency: TransitionResidency::None,
            introduces_denoise_phase_boundary: false,
            introduces_pass_boundary: false,
            retains_single_pass_schedule: true,
        }
    }

    fn equivalent_memory_measure(&self) -> Option<EquivalentMemoryMeasureSpec> {
        Some(EquivalentMemoryMeasureSpec {
            strategy: MemoryStrategy::BoundedAttention,
            shared_layer: "AttentionOp",
            quality_bound: "diagnostic",
            memory_reduction_law: "none",
            reduces_activation_or_residency_peak: true,
        })
    }

    fn inapplicability_reasons(
        &self,
        _route: &FeatureRouteStructure,
    ) -> Vec<FeatureInapplicabilityReason> {
        Vec::new()
    }

    fn rewrite_plan(
        &self,
        _route: &FeatureRouteStructure,
        _plan: &mut ComposedRenderPlan,
        _parameters: &FeatureParameters,
    ) -> gen_core::Result<()> {
        Ok(())
    }
}

fn route_structure(
    route_id: &str,
    backend: &str,
    modality: Modality,
    multiphase: bool,
) -> FeatureRouteStructure {
    FeatureRouteStructure {
        route_id: route_id.to_owned(),
        family: "migrated_transformer_family".to_owned(),
        backend: backend.to_owned(),
        modality,
        is_diffusion_route: true,
        has_render_plan: true,
        has_packed_image_trajectory: modality == Modality::Image,
        supports_spatial_unpack_repack: modality == Modality::Image,
        supports_clean_estimate_renoise_transition: modality == Modality::Image,
        pass0_conditioning: Pass0ConditioningRequirement::NoiseStartSupported,
        supports_multiphase_denoise: multiphase,
        supports_produced_reference_multipass: multiphase,
        supports_expert_switching: false,
        supports_pag: true,
        supports_nag: false,
        supports_guidance: true,
        default_executed_steps: Some(20),
        pixel_stride: Some(16),
        token_width: Some(64),
        min_size: Some(256),
        tiling_law: Some(KL2D_16CH_TILING_LAW),
        supports_bounded_attention: true,
        streamable_block_count: Some(32),
        block_residency_windows: None,
        block_residency_unavailable_reason: None,
        block_residency_conditions: Vec::new(),
        conditioning_modules: Vec::new(),
    }
}

fn r3_implemented_contract(provider_id: &str) -> MemoryProviderContract {
    let mut contract = MemoryProviderContract::compatibility_default(
        provider_id,
        MemoryBackendRealization::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
    );
    contract.lifecycle.attention_chunking = true;
    let cap = contract
        .strategies
        .iter_mut()
        .find(|c| c.strategy == MemoryStrategy::BoundedAttention)
        .expect("compatibility_default declares BoundedAttention");
    cap.support = MemoryStrategySupport::Implemented;
    cap.parameters = MemoryParameterRanges {
        attention_chunk_sizes: vec![64 * 1024 * 1024],
        ..Default::default()
    };
    contract
}

#[test]
fn pat2_centralized_pipeline_discovers_prices_and_selects_new_shared_rung_across_routes() {
    let registry_forward = FeatureRegistry::with_specs(vec![
        Box::new(BoundedDecodeFeature),
        Box::new(BoundedAttentionFeature),
        Box::new(HeadChunkedAttentionFeature),
        Box::new(SyntheticCoreSharedRung),
        Box::new(SyntheticCoreRecipeAttempt),
        Box::new(SyntheticCoreDiagnosticAttempt),
    ])
    .expect("forward PAT-2 registry builds");

    let registry_reversed = FeatureRegistry::with_specs(vec![
        Box::new(SyntheticCoreDiagnosticAttempt),
        Box::new(SyntheticCoreRecipeAttempt),
        Box::new(SyntheticCoreSharedRung),
        Box::new(HeadChunkedAttentionFeature),
        Box::new(BoundedAttentionFeature),
        Box::new(BoundedDecodeFeature),
    ])
    .expect("reversed PAT-2 registry builds");

    let routes = [
        (
            "flux_image_migrated",
            "mlx",
            BudgetDomain::UnifiedMemory,
            AdmissionRouteFamily::MlxImageRequest,
            Modality::Image,
            false,
        ),
        (
            "wan_video_migrated",
            "candle",
            BudgetDomain::DeviceVram,
            AdmissionRouteFamily::VideoStandard,
            Modality::Video,
            false,
        ),
        (
            "krea_multiphase_migrated",
            "candle",
            BudgetDomain::DeviceVram,
            AdmissionRouteFamily::ImportedCheckpointWarmWorkspace,
            Modality::Image,
            true,
        ),
    ];

    let baseline_peak = 16 * GIB;
    let tight_budget_bytes = 10 * GIB;

    for (route_id, backend, domain, family, modality, multiphase) in routes {
        let route = route_structure(route_id, backend, modality, multiphase);
        let contract = r3_implemented_contract(route_id);
        let profile = route_admission_profile(family);
        let base_request = AdmissionRequest::new(route_id, backend, "bf16", domain, Vec::new())
            .with_profile(&profile);
        let baseline = CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            PricingPlan::single_stage(
                "denoise_baseline",
                MemoryPhase::Denoise,
                domain,
                baseline_peak,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                EvidenceBasis::Measured,
            ),
            "resident",
        );

        let measure_builder = |entry: &gen_core::DiscoveredEquivalentMeasure| {
            // MEM-4 / DEC-8: Recipe and Diagnostic specs MUST NEVER reach the pricer!
            assert_eq!(entry.feature_class, FeatureClass::Equivalent);
            assert_ne!(entry.feature_id, "synthetic_core_recipe_shortcut");
            assert_ne!(entry.feature_id, "synthetic_core_diagnostic_probe");

            let reduced_peak = match entry.feature_id {
                "bounded_attention" => baseline_peak - 2 * GIB, // 14 GiB
                "head_chunked_attention" => baseline_peak - 4 * GIB, // 12 GiB
                "synthetic_core_shared_rung" => baseline_peak - 6 * GIB - 512 * MIB, // 9.5 GiB
                _ => return None,
            };
            Some((
                PricingPlan::single_stage(
                    format!("denoise_{}", entry.feature_id),
                    MemoryPhase::Denoise,
                    domain,
                    reduced_peak,
                    EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                    EvidenceBasis::Measured,
                ),
                MemoryStrategyParameters::default(),
                format!("{} via {}", entry.feature_id, entry.measure.shared_layer),
            ))
        };

        // 1. Generic discovery finds `synthetic_core_shared_rung` and excludes Recipe/Diagnostic.
        let discovered = discover_equivalent_candidates(
            &registry_forward,
            &route,
            baseline.clone(),
            Some(&contract),
            measure_builder,
        );
        assert!(discovered
            .discovered_measures
            .iter()
            .any(|m| m.feature_id == "synthetic_core_shared_rung"));
        assert_eq!(
            discovered.skipped_non_equivalent,
            vec![
                "synthetic_core_diagnostic_probe".to_owned(),
                "synthetic_core_recipe_shortcut".to_owned(),
            ]
        );

        // 2. Centralized pipeline selects `synthetic_core_shared_rung` automatically across all
        //    eligible routes, independent of registry insertion order.
        let tight_budget = PhaseAwareMockBudget::uniform(
            backend,
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(domain, tight_budget_bytes, 0, 0, 0),
                MemoryCacheState::Cold,
            )),
        );
        let admitted_fwd = AdmissionPipeline::admit_plan_with_registry(
            &base_request,
            &registry_forward,
            &route,
            baseline.clone(),
            Some(&contract),
            &tight_budget,
            measure_builder,
        )
        .admitted()
        .cloned()
        .expect("centralized pipeline must select newly registered Equivalent shared rung");
        let admitted_rev = AdmissionPipeline::admit_plan_with_registry(
            &base_request,
            &registry_reversed,
            &route,
            baseline.clone(),
            Some(&contract),
            &tight_budget,
            measure_builder,
        )
        .admitted()
        .cloned()
        .expect("reversed registry must select identically");

        assert_eq!(admitted_fwd, admitted_rev);
        assert_eq!(
            admitted_fwd.selected_feature_id.as_deref(),
            Some("synthetic_core_shared_rung")
        );
        assert_eq!(admitted_fwd.strategy, MemoryStrategy::BoundedAttention);
        assert_eq!(
            admitted_fwd.priced_peak_bytes,
            baseline_peak - 6 * GIB - 512 * MIB
        );
        assert_eq!(
            admitted_fwd.skipped_non_equivalent,
            vec![
                "synthetic_core_diagnostic_probe".to_owned(),
                "synthetic_core_recipe_shortcut".to_owned(),
            ]
        );

        // Stamp records the selected rung + selectedFeatureId cleanly.
        let mut stamped = JsonObject::new();
        stamp_memory_decision(&mut stamped, &admitted_fwd);
        assert_eq!(
            memory_decision_rung(&stamped).as_deref(),
            Some(strategy_rung_key(MemoryStrategy::BoundedAttention))
        );
        assert_eq!(
            stamped[MEMORY_STRATEGY_KEY]["selectedFeatureId"],
            json!("synthetic_core_shared_rung")
        );

        // 3. Minimal sufficient intervention within the same rung: at 12.5 GiB, `head_chunked_attention`
        //    (12 GiB) is chosen over the heavier reduction `synthetic_core_shared_rung` (9.5 GiB).
        let medium_budget = PhaseAwareMockBudget::uniform(
            backend,
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(domain, 12 * GIB + 512 * MIB, 0, 0, 0),
                MemoryCacheState::Cold,
            )),
        );
        let admitted_minimal = AdmissionPipeline::admit_plan_with_registry(
            &base_request,
            &registry_forward,
            &route,
            baseline.clone(),
            Some(&contract),
            &medium_budget,
            measure_builder,
        )
        .admitted()
        .cloned()
        .expect("minimal sufficient measure admits");
        assert_eq!(
            admitted_minimal.selected_feature_id.as_deref(),
            Some("head_chunked_attention")
        );

        // 4. AP3 inertness: when baseline already fits, no measure is activated.
        let ample_budget = PhaseAwareMockBudget::uniform(
            backend,
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(domain, baseline_peak, 0, 0, 0),
                MemoryCacheState::Cold,
            )),
        );
        let admitted_base = AdmissionPipeline::admit_plan_with_registry(
            &base_request,
            &registry_forward,
            &route,
            baseline.clone(),
            Some(&contract),
            &ample_budget,
            measure_builder,
        )
        .admitted()
        .cloned()
        .expect("baseline fits");
        assert_eq!(admitted_base.selected_feature_id, None);
        assert_eq!(admitted_base.strategy, MemoryStrategy::Resident);

        // 5. Insufficient permitted Equivalent adjustments yield a typed AdmissionRefusal with
        //    binding phase, exact byte numbers, tried candidates, and useful suggestions.
        let impossible_budget = PhaseAwareMockBudget::uniform(
            backend,
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(domain, 8 * GIB, 0, 0, 0),
                MemoryCacheState::Cold,
            )),
        );
        let refusal = AdmissionPipeline::admit_plan_with_registry(
            &base_request,
            &registry_forward,
            &route,
            baseline.clone(),
            Some(&contract),
            &impossible_budget,
            measure_builder,
        )
        .refusal()
        .cloned()
        .expect("insufficient equivalent adjustments must refuse fail-closed");
        assert_eq!(refusal.reason_code, "insufficient_memory");
        assert_eq!(refusal.binding_phase, "denoise_synthetic_core_shared_rung");
        assert_eq!(refusal.needed_bytes, baseline_peak - 6 * GIB - 512 * MIB);
        assert_eq!(refusal.available_bytes, 8 * GIB);
        assert!(refusal
            .tried_tiers
            .iter()
            .any(|t| t == "synthetic_core_shared_rung"));
        assert!(
            !refusal.suggestions.is_empty(),
            "insufficient equivalent adjustments must yield useful typed suggestions"
        );
        assert!(
            refusal
                .suggestions
                .iter()
                .any(|s| s.contains("quantization tier")),
            "bf16 refusal should suggest a smaller quantization tier: {:?}",
            refusal.suggestions
        );
        assert!(refusal.message.contains("Suggestions:"));

        // 6. HOOK-4 structural flip: removing `supports_bounded_attention` drops all AttentionOp
        //    measures immediately without touching any route table.
        let mut non_attn_route = route.clone();
        non_attn_route.supports_bounded_attention = false;
        let flipped_refusal = AdmissionPipeline::admit_plan_with_registry(
            &base_request,
            &registry_forward,
            &non_attn_route,
            baseline,
            Some(&contract),
            &tight_budget,
            measure_builder,
        )
        .refusal()
        .cloned()
        .expect("removing AttentionOp precondition flips shared rungs off immediately");
        assert_eq!(flipped_refusal.reason_code, "insufficient_memory");
        assert!(!flipped_refusal
            .tried_tiers
            .iter()
            .any(|t| t == "synthetic_core_shared_rung"));
    }
}
