use std::sync::Mutex;

use gen_core::{
    FeatureClass, MemoryCacheState, MemoryPhase, MemoryStrategy, MemoryStrategyParameters,
    PhaseOperationLiveSet, PricedAllocation, RequestLiveSetPlan, StreamPhaseGeometry,
    TransitionMechanismKind, TransitionOperationLiveSet,
    CANDLE_FLUX1_DEV_Q4_1024_CONDITIONAL_LOW_RES_PEAK_BYTES,
    CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
};

use crate::contracts::JsonObject;
use crate::resolved_options::RouteOptionFacts;

use super::*;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

struct MockBackendBudget {
    backend: &'static str,
    plan_probe: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
    run_probe: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
    reclaimable_bytes: u64,
    margin_policy: MarginPolicy,
    probe_log: Mutex<Vec<(AdmissionPhase, String)>>,
}

impl MockBackendBudget {
    fn uniform(
        backend: &'static str,
        snapshot: MemoryBudgetSnapshot,
        margin_policy: MarginPolicy,
    ) -> Self {
        Self {
            backend,
            plan_probe: Ok(snapshot.clone()),
            run_probe: Ok(snapshot),
            reclaimable_bytes: 0,
            margin_policy,
            probe_log: Mutex::new(Vec::new()),
        }
    }

    fn plan_then_run(
        backend: &'static str,
        plan: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
        run: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
        margin_policy: MarginPolicy,
    ) -> Self {
        Self {
            backend,
            plan_probe: plan,
            run_probe: run,
            reclaimable_bytes: 0,
            margin_policy,
            probe_log: Mutex::new(Vec::new()),
        }
    }

    fn recorded_probes(&self) -> Vec<(AdmissionPhase, String)> {
        self.probe_log.lock().expect("probe log").clone()
    }
}

impl BackendBudget for MockBackendBudget {
    fn backend_id(&self) -> &'static str {
        self.backend
    }

    fn probe(
        &self,
        phase: AdmissionPhase,
        route_id: &str,
    ) -> Result<MemoryBudgetSnapshot, BudgetUnavailable> {
        self.probe_log
            .lock()
            .expect("probe log")
            .push((phase, route_id.to_owned()));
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

fn empty_op(id: &str, phase: MemoryPhase) -> PhaseOperationLiveSet {
    PhaseOperationLiveSet {
        operation_id: id.to_owned(),
        phase,
        pass_index: 0,
        phase_index: 0,
        stream_geometries: vec![StreamPhaseGeometry::image("main", 1024, 1024, 1)],
        resident_weights: Vec::new(),
        resident_overlays: Vec::new(),
        concurrent_stream_activations: Vec::new(),
        joint_workspaces: Vec::new(),
        retained_state: Vec::new(),
        evidence_peak: None,
    }
}

#[test]
fn mem3_concurrent_streams_sum_never_max() {
    let mut op = empty_op("joint_denoise", MemoryPhase::Denoise);
    op.resident_weights.push(PricedAllocation::new(
        "dit_weights",
        BudgetDomain::UnifiedMemory,
        4 * GIB,
    ));
    op.concurrent_stream_activations.push(PricedAllocation::new(
        "video_stream_act",
        BudgetDomain::UnifiedMemory,
        3 * GIB,
    ));
    op.concurrent_stream_activations.push(PricedAllocation::new(
        "audio_stream_act",
        BudgetDomain::UnifiedMemory,
        3 * GIB,
    ));
    let plan = PricingPlan::from_live_set(
        RequestLiveSetPlan {
            operations: vec![op],
            transitions: Vec::new(),
        },
        EvidenceBasis::Measured,
    );

    // Budget = 8 GiB effective: each stream alone + weights (7 GiB) would fit, but both together
    // need 4 + 3 + 3 = 10 GiB and MUST refuse.
    let budget = MockBackendBudget::uniform(
        "mlx",
        MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, 10 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        ),
        MarginPolicy::ZERO,
    );
    let request = AdmissionRequest::new(
        "av_route",
        "mlx",
        "q4",
        BudgetDomain::UnifiedMemory,
        vec![CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            plan,
            "resident",
        )],
    );

    let refusal = AdmissionPipeline::admit_plan(&request, &budget)
        .refusal()
        .cloned()
        .expect("concurrent streams summed (10 GiB) must refuse against 8 GiB effective");
    assert_eq!(refusal.reason_code, "insufficient_memory");
    assert_eq!(refusal.binding_phase, "joint_denoise");
    assert_eq!(refusal.domain_kind(), BudgetDomain::UnifiedMemory);
    assert_eq!(refusal.needed_bytes, 10 * GIB);
    assert_eq!(refusal.available_bytes, 8 * GIB);
    assert_eq!(refusal.reserve_bytes, 2 * GIB);
}

#[test]
fn mem3_transition_peak_above_either_steady_phase_binds() {
    let mut low_res = empty_op("pass0_low_res", MemoryPhase::Denoise);
    low_res.resident_weights.push(PricedAllocation::new(
        "dit",
        BudgetDomain::DeviceVram,
        6 * GIB,
    ));
    low_res
        .concurrent_stream_activations
        .push(PricedAllocation::new(
            "low_res_act",
            BudgetDomain::DeviceVram,
            GIB,
        ));

    let mut full_res = empty_op("pass1_full_res", MemoryPhase::Denoise);
    full_res.resident_weights.push(PricedAllocation::new(
        "dit",
        BudgetDomain::DeviceVram,
        6 * GIB,
    ));
    full_res
        .concurrent_stream_activations
        .push(PricedAllocation::new(
            "full_res_act",
            BudgetDomain::DeviceVram,
            2 * GIB,
        ));

    // Transition peaks at 6 + 3 + 1 = 10 GiB > max(7 GiB, 8 GiB).
    let transition = TransitionOperationLiveSet {
        transition_id: "transition_pixel_roundtrip".to_owned(),
        from_operation_id: "pass0_low_res".to_owned(),
        to_operation_id: "pass1_full_res".to_owned(),
        mechanism: TransitionMechanismKind::LearnedComponentTransition {
            learned_component_workspace_bytes: 2 * GIB,
        },
        resident_weights: vec![PricedAllocation::new(
            "dit",
            BudgetDomain::DeviceVram,
            6 * GIB,
        )],
        resident_overlays: Vec::new(),
        transition_workspaces: vec![PricedAllocation::new(
            "vae_roundtrip_workspace",
            BudgetDomain::DeviceVram,
            3 * GIB,
        )],
        live_handoff_buffers: vec![PricedAllocation::new(
            "handoff_buffers",
            BudgetDomain::DeviceVram,
            GIB,
        )],
    };

    let plan = PricingPlan::from_live_set(
        RequestLiveSetPlan {
            operations: vec![low_res, full_res],
            transitions: vec![transition],
        },
        EvidenceBasis::Measured,
    );

    // Effective budget = 9 GiB: exceeds both steady phases (7 and 8 GiB) but falls short of the
    // 10 GiB transition peak.
    let budget = MockBackendBudget::uniform(
        "candle",
        MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, 11 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        ),
        MarginPolicy::ZERO,
    );
    let request = AdmissionRequest::new(
        "flux1_dev",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        vec![CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            plan,
            "resident",
        )],
    );

    let refusal = AdmissionPipeline::admit_plan(&request, &budget)
        .refusal()
        .cloned()
        .expect("transition peak must bind admission");
    assert_eq!(refusal.binding_phase, "transition_pixel_roundtrip");
    assert_eq!(refusal.needed_bytes, 10 * GIB);
    assert_eq!(refusal.available_bytes, 9 * GIB);
}

#[test]
fn mem3_alias_deduplication_counts_shared_storage_once() {
    let mut op = empty_op("denoise", MemoryPhase::Denoise);
    op.resident_weights.push(
        PricedAllocation::new("shared_trunk_view_a", BudgetDomain::UnifiedMemory, 5 * GIB)
            .with_alias_group("shared_trunk"),
    );
    op.resident_weights.push(
        PricedAllocation::new("shared_trunk_view_b", BudgetDomain::UnifiedMemory, 5 * GIB)
            .with_alias_group("shared_trunk"),
    );
    op.concurrent_stream_activations.push(PricedAllocation::new(
        "act",
        BudgetDomain::UnifiedMemory,
        GIB,
    ));

    let plan = PricingPlan::from_live_set(
        RequestLiveSetPlan {
            operations: vec![op],
            transitions: Vec::new(),
        },
        EvidenceBasis::Measured,
    );
    let budget = MockBackendBudget::uniform(
        "mlx",
        MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, 8 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        ),
        MarginPolicy::ZERO,
    );
    let request = AdmissionRequest::new(
        "alias_route",
        "mlx",
        "q4",
        BudgetDomain::UnifiedMemory,
        vec![CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            plan,
            "resident",
        )],
    );

    let admitted = AdmissionPipeline::admit_plan(&request, &budget)
        .admitted()
        .cloned()
        .expect("aliased 5 GiB weight views + 1 GiB activation must total 6 GiB and fit 6 GiB");
    assert_eq!(admitted.priced_peak_bytes, 6 * GIB);
}

#[test]
fn mem3_learned_transition_requires_executing_workspace_above_latent_delta() {
    let op0 = empty_op("pass0", MemoryPhase::Denoise);
    let op1 = empty_op("pass1", MemoryPhase::Denoise);
    let underpriced_transition = TransitionOperationLiveSet {
        transition_id: "learned_upsample".to_owned(),
        from_operation_id: "pass0".to_owned(),
        to_operation_id: "pass1".to_owned(),
        mechanism: TransitionMechanismKind::LearnedComponentTransition {
            learned_component_workspace_bytes: 512 * MIB,
        },
        resident_weights: vec![PricedAllocation::new(
            "dit",
            BudgetDomain::DeviceVram,
            4 * GIB,
        )],
        resident_overlays: Vec::new(),
        // Only 128 MiB declared against a 512 MiB learned-component workspace floor -> invalid!
        transition_workspaces: vec![PricedAllocation::new(
            "latent_only_delta",
            BudgetDomain::DeviceVram,
            128 * MIB,
        )],
        live_handoff_buffers: vec![PricedAllocation::new(
            "handoff",
            BudgetDomain::DeviceVram,
            64 * MIB,
        )],
    };

    let plan = PricingPlan::from_live_set(
        RequestLiveSetPlan {
            operations: vec![op0, op1],
            transitions: vec![underpriced_transition],
        },
        EvidenceBasis::Measured,
    );
    let budget = MockBackendBudget::uniform(
        "candle",
        MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, 32 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        ),
        MarginPolicy::ZERO,
    );
    let request = AdmissionRequest::new(
        "learned_transition_route",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        vec![CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            plan,
            "resident",
        )],
    );

    let refusal = AdmissionPipeline::admit_plan(&request, &budget)
        .refusal()
        .cloned()
        .expect("learned transition without executing workspace must fail closed");
    assert_eq!(refusal.reason_code, "invalid_pricing_plan");
}

#[test]
fn mem3_joint_total_evidence_not_double_counted_and_matches_activation_peak_representation() {
    // 10 GiB weights + 2 GiB overlays + 3 GiB activations = 15 GiB total.
    let mut total_op = empty_op("denoise", MemoryPhase::Denoise);
    total_op.resident_weights.push(PricedAllocation::new(
        "weights",
        BudgetDomain::DeviceVram,
        10 * GIB,
    ));
    total_op.resident_overlays.push(PricedAllocation::new(
        "lora",
        BudgetDomain::DeviceVram,
        2 * GIB,
    ));
    total_op
        .concurrent_stream_activations
        .push(PricedAllocation::new(
            "act",
            BudgetDomain::DeviceVram,
            3 * GIB,
        ));
    total_op.evidence_peak = Some((
        BudgetDomain::DeviceVram,
        15 * GIB,
        EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES.to_gen_core_basis(),
    ));

    let mut act_op = empty_op("denoise", MemoryPhase::Denoise);
    act_op.resident_weights.push(PricedAllocation::new(
        "weights",
        BudgetDomain::DeviceVram,
        10 * GIB,
    ));
    act_op.resident_overlays.push(PricedAllocation::new(
        "lora",
        BudgetDomain::DeviceVram,
        2 * GIB,
    ));
    act_op.evidence_peak = Some((
        BudgetDomain::DeviceVram,
        3 * GIB,
        EvidenceCoverage::ActivationPeak {
            includes_resident_weights: false,
            includes_resident_overlays: false,
            includes_ordinary_latents: true,
            includes_concurrent_streams: true,
            includes_joint_workspace: true,
        }
        .to_gen_core_basis(),
    ));

    let total_plan = PricingPlan::from_live_set(
        RequestLiveSetPlan {
            operations: vec![total_op],
            transitions: Vec::new(),
        },
        EvidenceBasis::Measured,
    );
    let act_plan = PricingPlan::from_live_set(
        RequestLiveSetPlan {
            operations: vec![act_op],
            transitions: Vec::new(),
        },
        EvidenceBasis::Measured,
    );

    let policy = RouteFailurePolicy::legacy_ordinary();
    let total_priced = total_plan
        .price(
            "flux1_dev",
            "candle",
            BudgetDomain::DeviceVram,
            &policy,
            |_| MarginPolicy::ZERO,
        )
        .expect("total peak prices");
    let act_priced = act_plan
        .price(
            "flux1_dev",
            "candle",
            BudgetDomain::DeviceVram,
            &policy,
            |_| MarginPolicy::ZERO,
        )
        .expect("activation peak prices");

    match (total_priced, act_priced) {
        (PricingOutcome::Priced(t), PricingOutcome::Priced(a)) => {
            assert_eq!(t.binding_peak_bytes, 15 * GIB);
            assert_eq!(a.binding_peak_bytes, 15 * GIB);
            assert_eq!(t.binding_peak_bytes, a.binding_peak_bytes);
        }
        other => panic!("expected both plans to be priced identically, got {other:?}"),
    }
}

#[test]
fn mem3_separate_host_and_device_budget_domains_never_merge() {
    let mut op = empty_op("staged_denoise", MemoryPhase::Denoise);
    op.resident_weights.push(PricedAllocation::new(
        "gpu_window",
        BudgetDomain::DeviceVram,
        8 * GIB,
    ));
    op.resident_weights.push(PricedAllocation::new(
        "cpu_offloaded_weights",
        BudgetDomain::HostRam,
        24 * GIB,
    ));

    let plan = PricingPlan::from_live_set(
        RequestLiveSetPlan {
            operations: vec![op],
            transitions: Vec::new(),
        },
        EvidenceBasis::Measured,
    );

    // GPU has plenty of VRAM (20 GiB free), but HostRam only has 16 GiB effective (< 24 GiB).
    let snapshot = MemoryBudgetSnapshot::discrete_and_host(
        DomainBudget::new(BudgetDomain::DeviceVram, 24 * GIB, 2 * GIB, 0, 2 * GIB),
        DomainBudget::new(BudgetDomain::HostRam, 20 * GIB, 2 * GIB, 0, 2 * GIB),
        MemoryCacheState::Cold,
    );
    let budget = MockBackendBudget::uniform("candle", snapshot, MarginPolicy::ZERO);
    let request = AdmissionRequest::new(
        "offload_route",
        "candle",
        "bf16",
        BudgetDomain::DeviceVram,
        vec![CandidateFeature::equivalent(
            None,
            MemoryStrategy::StagedResidency,
            MemoryStrategyParameters::default(),
            plan,
            "staged_residency",
        )],
    );

    let refusal = AdmissionPipeline::admit_plan(&request, &budget)
        .refusal()
        .cloned()
        .expect("HostRam overflow must refuse even when DeviceVram has room");
    assert_eq!(refusal.domain_kind(), BudgetDomain::HostRam);
    assert_eq!(refusal.needed_bytes, 24 * GIB);
    assert_eq!(refusal.available_bytes, 16 * GIB);
}

#[test]
fn b4_section_6_12_whole_request_copied_basis_exact_fit_and_one_byte_under() {
    let copied_peak = CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES;
    let coverage = EvidenceCoverage::classify_phase_peaks(
        Some(copied_peak),
        Some(copied_peak),
        Some(copied_peak),
        copied_peak,
    );
    assert_eq!(coverage, EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES);
    assert!(coverage.is_whole_request_total());

    let required = CANDLE_FLUX1_DEV_Q4_1024_CONDITIONAL_LOW_RES_PEAK_BYTES;
    let plan = PricingPlan::single_stage(
        "low_res_conditional",
        MemoryPhase::Denoise,
        BudgetDomain::DeviceVram,
        required,
        coverage,
        EvidenceBasis::Measured,
    );
    let request = AdmissionRequest::new(
        "flux1_dev",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        vec![CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            plan,
            "resident",
        )],
    );

    // Exact fit admits.
    let exact_budget = MockBackendBudget::uniform(
        "candle",
        MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, required, 0, 0, 0),
            MemoryCacheState::Cold,
        ),
        MarginPolicy::ZERO,
    );
    let admitted = AdmissionPipeline::admit_plan(&request, &exact_budget)
        .admitted()
        .cloned()
        .expect("exact-fit boundary must admit");
    assert_eq!(admitted.priced_peak_bytes, required);

    // 1 byte under refuses.
    let one_byte_under = MockBackendBudget::uniform(
        "candle",
        MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, required - 1, 0, 0, 0),
            MemoryCacheState::Cold,
        ),
        MarginPolicy::ZERO,
    );
    let refusal = AdmissionPipeline::admit_plan(&request, &one_byte_under)
        .refusal()
        .cloned()
        .expect("1 byte under effective budget must refuse");
    assert_eq!(refusal.reason_code, "insufficient_memory");
    assert_eq!(refusal.needed_bytes, required);
    assert_eq!(refusal.available_bytes, required - 1);
}

#[test]
fn b4_unknown_evidence_retains_legacy_ordinary_posture_while_refusing_new_recipe() {
    let budget = MockBackendBudget::uniform(
        "candle",
        MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, 96 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        ),
        MarginPolicy::ZERO,
    );

    // Ordinary route with Unknown evidence retains legacy AdmitUnpriced posture (ADM-7).
    let ordinary_plan = PricingPlan::unpriced(
        "ordinary_denoise",
        MemoryPhase::Denoise,
        BudgetDomain::DeviceVram,
        EvidenceBasis::Unknown,
    );
    let ordinary_req = AdmissionRequest::new(
        "flux1_dev",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        vec![CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            ordinary_plan,
            "resident",
        )],
    )
    .with_failure_policy(RouteFailurePolicy::legacy_ordinary());

    let ordinary_admitted = AdmissionPipeline::admit_plan(&ordinary_req, &budget)
        .admitted()
        .cloned()
        .expect("ordinary route with unknown evidence must retain legacy fail-open admission");
    assert!(ordinary_admitted.unpriced_legacy_admitted);

    // New recipe on the same unclassified evidence refuses fail-closed with typed unpriced_recipe.
    let new_recipe_plan = PricingPlan::unpriced(
        "low_res_transition",
        MemoryPhase::Denoise,
        BudgetDomain::DeviceVram,
        EvidenceBasis::Unknown,
    )
    .with_new_recipe("low_res_start");
    let recipe_req = AdmissionRequest::new(
        "flux1_dev",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        vec![CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            new_recipe_plan,
            "resident",
        )],
    )
    .with_failure_policy(RouteFailurePolicy::legacy_ordinary());

    let refusal = AdmissionPipeline::admit_plan(&recipe_req, &budget)
        .refusal()
        .cloned()
        .expect("new recipe on unclassified evidence must refuse fail-closed");
    assert_eq!(refusal.reason_code, "unpriced_recipe");
    assert!(refusal.message.contains("low_res_start"));

    // Per-(backend × evidence basis) posture is route-specific, NOT a backend constant.
    let mixed_policy = RouteFailurePolicy::legacy_ordinary()
        .with_unpriced_posture(
            "mlx",
            EvidenceBasis::Unknown,
            FailurePosture::RefuseUnpriced,
        )
        .with_unpriced_posture(
            "candle",
            EvidenceBasis::Unknown,
            FailurePosture::AdmitUnpriced,
        );
    assert_eq!(
        mixed_policy.unpriced_posture("mlx", EvidenceBasis::Unknown),
        FailurePosture::RefuseUnpriced
    );
    assert_eq!(
        mixed_policy.unpriced_posture("candle", EvidenceBasis::Unknown),
        FailurePosture::AdmitUnpriced
    );
}

#[test]
fn mem4_dec8_selects_only_equivalent_features_never_recipe_diagnostic_or_quant_change() {
    let budget = MockBackendBudget::uniform(
        "mlx",
        MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, 12 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        ),
        MarginPolicy::ZERO,
    );

    let too_big_resident = CandidateFeature::equivalent(
        None,
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        PricingPlan::single_stage(
            "denoise",
            MemoryPhase::Denoise,
            BudgetDomain::UnifiedMemory,
            14 * GIB,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Measured,
        ),
        "resident",
    );
    // Recipe feature would fit (4 GiB) — MUST be skipped per MEM-4/DEC-8.
    let recipe_feature = CandidateFeature {
        feature_id: Some("low_res_start".to_owned()),
        feature_class: FeatureClass::Recipe,
        strategy: MemoryStrategy::StagedResidency,
        parameters: MemoryStrategyParameters::default(),
        alters_quantization_tier: false,
        pricing_plan: PricingPlan::single_stage(
            "denoise",
            MemoryPhase::Denoise,
            BudgetDomain::UnifiedMemory,
            4 * GIB,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Measured,
        ),
        parameter_summary: "recipe".to_owned(),
        reserve_bytes_override: None,
    };
    // Diagnostic feature would fit (3 GiB) — MUST be skipped.
    let diagnostic_feature = CandidateFeature {
        feature_id: Some("probe_trace".to_owned()),
        feature_class: FeatureClass::Diagnostic,
        strategy: MemoryStrategy::StagedResidency,
        parameters: MemoryStrategyParameters::default(),
        alters_quantization_tier: false,
        pricing_plan: PricingPlan::single_stage(
            "denoise",
            MemoryPhase::Denoise,
            BudgetDomain::UnifiedMemory,
            3 * GIB,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Measured,
        ),
        parameter_summary: "diagnostic".to_owned(),
        reserve_bytes_override: None,
    };
    // Quant-changing candidate would fit (5 GiB) — MUST be skipped.
    let quant_downgrade = CandidateFeature {
        feature_id: Some("silent_q4_downgrade".to_owned()),
        feature_class: FeatureClass::Equivalent,
        strategy: MemoryStrategy::StagedResidency,
        parameters: MemoryStrategyParameters::default(),
        alters_quantization_tier: true,
        pricing_plan: PricingPlan::single_stage(
            "denoise",
            MemoryPhase::Denoise,
            BudgetDomain::UnifiedMemory,
            5 * GIB,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Measured,
        ),
        parameter_summary: "quant_downgrade".to_owned(),
        reserve_bytes_override: None,
    };
    // Equivalent bounded-decode feature fits at 9 GiB <= 10 GiB effective — MUST be selected.
    let equivalent_tiled = CandidateFeature::equivalent(
        Some("tiled_vae_decode".to_owned()),
        MemoryStrategy::BoundedDecode,
        MemoryStrategyParameters {
            decode_tile_edge: Some(512),
            decode_overlap: Some(64),
            ..Default::default()
        },
        PricingPlan::single_stage(
            "decode",
            MemoryPhase::Decode,
            BudgetDomain::UnifiedMemory,
            9 * GIB,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Measured,
        ),
        "decode_tile_edge=512",
    );

    let request = AdmissionRequest::new(
        "qwen_image",
        "mlx",
        "q8",
        BudgetDomain::UnifiedMemory,
        vec![
            too_big_resident,
            recipe_feature,
            diagnostic_feature,
            quant_downgrade,
            equivalent_tiled,
        ],
    );

    let admitted = AdmissionPipeline::admit_plan(&request, &budget)
        .admitted()
        .cloned()
        .expect("equivalent tiled_vae_decode candidate must be selected");
    assert_eq!(admitted.strategy, MemoryStrategy::BoundedDecode);
    assert_eq!(
        admitted.selected_feature_id.as_deref(),
        Some("tiled_vae_decode")
    );
    assert_eq!(admitted.tier, "q8");
    assert_eq!(admitted.priced_peak_bytes, 9 * GIB);
    assert_eq!(
        admitted.skipped_non_equivalent,
        vec!["low_res_start", "probe_trace", "silent_q4_downgrade"]
    );
}

#[test]
fn opt6_exact_replay_pins_rung_and_refuses_with_replay_unavailable_when_missing_or_over_budget() {
    let resident = CandidateFeature::equivalent(
        None,
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        PricingPlan::single_stage(
            "denoise",
            MemoryPhase::Denoise,
            BudgetDomain::UnifiedMemory,
            12 * GIB,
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
            "denoise",
            MemoryPhase::Denoise,
            BudgetDomain::UnifiedMemory,
            8 * GIB,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Measured,
        ),
        "staged_residency",
    );

    // Budget is 10 GiB effective: staged fits, resident does NOT. Exact replay pins resident, so
    // admission MUST refuse with ReplayUnavailable rather than downgrading to staged!
    let budget = MockBackendBudget::uniform(
        "mlx",
        MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, 12 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        ),
        MarginPolicy::ZERO,
    );
    let request = AdmissionRequest::new(
        "flux1_dev",
        "mlx",
        "q4",
        BudgetDomain::UnifiedMemory,
        vec![resident, staged],
    )
    .with_exact_replay(ExactReplayPin::for_strategy(MemoryStrategy::Resident));

    let refusal = AdmissionPipeline::admit_plan(&request, &budget)
        .refusal()
        .cloned()
        .expect("exact replay must refuse instead of switching rung");
    assert_eq!(refusal.reason_code, "replay_unavailable");
    let replay = refusal
        .replay_unavailable
        .expect("typed ReplayUnavailable payload must be present");
    assert_eq!(replay.code, "replay_unavailable");
    assert_eq!(replay.reason, "quality_rung_unavailable");

    // Pinned rung absent from candidates also returns ReplayUnavailable.
    let missing_pin_req = request
        .clone()
        .with_exact_replay(ExactReplayPin::for_strategy(MemoryStrategy::BoundedDecode));
    let missing_refusal = AdmissionPipeline::admit_plan(&missing_pin_req, &budget)
        .refusal()
        .cloned()
        .expect("missing pinned rung must refuse with ReplayUnavailable");
    assert_eq!(missing_refusal.reason_code, "replay_unavailable");
    assert!(missing_refusal.replay_unavailable.is_some());
}

#[test]
fn adm8_probe_failure_returns_budget_unavailable_and_follows_route_posture() {
    let unavailable = BudgetUnavailable::new(
        BudgetDomain::DeviceVram,
        "nvidia_smi_unavailable",
        "no NVML/nvidia-smi device available",
    );
    let failing_budget = MockBackendBudget::plan_then_run(
        "candle",
        Err(unavailable.clone()),
        Err(unavailable),
        MarginPolicy::ZERO,
    );

    let candidate = CandidateFeature::equivalent(
        None,
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        PricingPlan::single_stage(
            "denoise",
            MemoryPhase::Denoise,
            BudgetDomain::DeviceVram,
            10 * GIB,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Measured,
        ),
        "resident",
    );

    // Fail-open route posture admits when probe is unavailable.
    let open_req = AdmissionRequest::new(
        "ordinary_route",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        vec![candidate.clone()],
    )
    .with_failure_policy(RouteFailurePolicy::legacy_ordinary());
    let admitted = AdmissionPipeline::admit_plan(&open_req, &failing_budget)
        .admitted()
        .cloned()
        .expect("AdmitOnProbeUnavailable must admit fail-open");
    assert!(admitted.unpriced_legacy_admitted);
    assert!(admitted.budget_snapshot.is_none());

    // Fail-closed route posture refuses with budget_probe_unavailable (NOT insufficient_memory).
    let closed_req = AdmissionRequest::new(
        "strict_route",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        vec![candidate],
    )
    .with_failure_policy(RouteFailurePolicy::fail_closed_new_recipe());
    let refusal = AdmissionPipeline::admit_plan(&closed_req, &failing_budget)
        .refusal()
        .cloned()
        .expect("RefuseOnProbeUnavailable must fail closed");
    assert_eq!(refusal.reason_code, "budget_probe_unavailable");
    assert_ne!(refusal.reason_code, "insufficient_memory");
}

#[test]
fn unavailable_probe_still_validates_recipe_and_route_pricing_evidence() {
    let unavailable = BudgetUnavailable::new(
        BudgetDomain::DeviceVram,
        "vram_probe_unavailable",
        "nvidia-smi timed out",
    );
    let failing_budget = MockBackendBudget::plan_then_run(
        "candle",
        Err(unavailable.clone()),
        Err(unavailable.clone()),
        MarginPolicy::ZERO,
    );
    let make_request = |pricing, policy| {
        AdmissionRequest::new(
            "test_route",
            "candle",
            "q4",
            BudgetDomain::DeviceVram,
            vec![CandidateFeature::equivalent(
                None,
                MemoryStrategy::Resident,
                MemoryStrategyParameters::default(),
                pricing,
                "resident",
            )],
        )
        .with_failure_policy(policy)
    };
    let ordinary = RouteFailurePolicy::legacy_ordinary();
    let unpriced = PricingPlan::unpriced(
        "denoise",
        MemoryPhase::Denoise,
        BudgetDomain::DeviceVram,
        EvidenceBasis::Unknown,
    );
    let legacy_request = make_request(unpriced.clone(), ordinary.clone());
    let admitted = AdmissionPipeline::admit_plan(&legacy_request, &failing_budget);
    assert!(admitted.admitted().unwrap().unpriced_legacy_admitted);
    assert!(admitted.admitted().unwrap().budget_snapshot.is_none());

    let recipe = make_request(
        unpriced.clone().with_new_recipe("low_res_start"),
        ordinary.clone(),
    );
    let evidence_required = make_request(
        unpriced,
        ordinary.clone().with_unpriced_posture(
            "candle",
            EvidenceBasis::Unknown,
            FailurePosture::RefuseUnpriced,
        ),
    );
    let plan_request = make_request(
        PricingPlan::single_stage(
            "denoise",
            MemoryPhase::Denoise,
            BudgetDomain::DeviceVram,
            10 * GIB,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Measured,
        ),
        ordinary,
    );
    let plan_then_unavailable = MockBackendBudget::plan_then_run(
        "candle",
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, 24 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        )),
        Err(unavailable),
        MarginPolicy::ZERO,
    );
    let previous = AdmissionPipeline::admit_plan(&plan_request, &plan_then_unavailable)
        .admitted()
        .cloned()
        .unwrap();
    for request in [recipe, evidence_required] {
        let plan = AdmissionPipeline::admit_plan(&request, &failing_budget);
        let refusal = plan
            .refusal()
            .expect("missing probe cannot admit unpriced evidence");
        assert_eq!(refusal.reason_code, "unpriced_recipe");
        assert_eq!(refusal.domain_kind(), BudgetDomain::DeviceVram);
        let run = AdmissionPipeline::admit_run(&previous, &request, &plan_then_unavailable);
        assert_eq!(run.refusal().unwrap().reason_code, "unpriced_recipe");
    }
}

#[test]
fn plan_to_run_rechecks_live_state_preserves_plan_when_valid_and_reprices_on_fresh_tightening() {
    let resident = CandidateFeature::equivalent(
        None,
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        PricingPlan::single_stage(
            "denoise",
            MemoryPhase::Denoise,
            BudgetDomain::UnifiedMemory,
            10 * GIB,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Measured,
        ),
        "resident",
    );
    let staged = CandidateFeature::equivalent(
        Some("staged_residency".to_owned()),
        MemoryStrategy::StagedResidency,
        MemoryStrategyParameters::default(),
        PricingPlan::single_stage(
            "denoise",
            MemoryPhase::Denoise,
            BudgetDomain::UnifiedMemory,
            6 * GIB,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Measured,
        ),
        "staged_residency",
    );
    let request = AdmissionRequest::new(
        "flux2_klein_9b",
        "mlx",
        "q4",
        BudgetDomain::UnifiedMemory,
        vec![resident, staged],
    );

    // Case 1: Plan admits Resident (10 GiB <= 14 GiB effective), Run warm hit still fits (10 GiB
    // committed is reclaimable/resident -> 14 GiB effective) -> identical plan_digest!
    let stable_budget = MockBackendBudget::plan_then_run(
        "mlx",
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, 16 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        )),
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(
                BudgetDomain::UnifiedMemory,
                16 * GIB,
                10 * GIB,
                10 * GIB,
                2 * GIB,
            ),
            MemoryCacheState::Warm,
        )),
        MarginPolicy::ZERO,
    );
    let plan_admitted = AdmissionPipeline::admit_plan(&request, &stable_budget)
        .admitted()
        .cloned()
        .expect("Plan admits Resident");
    assert_eq!(plan_admitted.phase, AdmissionPhase::Plan);
    assert_eq!(plan_admitted.strategy, MemoryStrategy::Resident);

    let run_admitted = AdmissionPipeline::admit_run(&plan_admitted, &request, &stable_budget)
        .admitted()
        .cloned()
        .expect("Run recheck preserves Plan-admitted Resident");
    assert_eq!(run_admitted.phase, AdmissionPhase::Run);
    assert_eq!(run_admitted.strategy, MemoryStrategy::Resident);
    assert!(!run_admitted.reselected_at_run);
    assert_eq!(run_admitted.plan_digest, plan_admitted.plan_digest);
    assert_eq!(
        stable_budget.recorded_probes(),
        vec![
            (AdmissionPhase::Plan, "flux2_klein_9b".to_owned()),
            (AdmissionPhase::Run, "flux2_klein_9b".to_owned()),
        ]
    );

    // Case 2: Memory tightens between Plan (14 GiB effective) and Run (8 GiB effective) on a fresh
    // generation -> Run reselects equivalent StagedResidency (6 GiB), revalidates and re-prices.
    let tightening_budget = MockBackendBudget::plan_then_run(
        "mlx",
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, 16 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        )),
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, 16 * GIB, 6 * GIB, 0, 2 * GIB),
            MemoryCacheState::Cold,
        )),
        MarginPolicy::ZERO,
    );
    let plan2 = AdmissionPipeline::admit_plan(&request, &tightening_budget)
        .admitted()
        .cloned()
        .expect("Plan admits Resident");
    let run2 = AdmissionPipeline::admit_run(&plan2, &request, &tightening_budget)
        .admitted()
        .cloned()
        .expect("Run reselects equivalent StagedResidency");
    assert_eq!(run2.phase, AdmissionPhase::Run);
    assert_eq!(run2.strategy, MemoryStrategy::StagedResidency);
    assert!(run2.reselected_at_run);
    assert_eq!(run2.priced_peak_bytes, 6 * GIB);
    assert_ne!(run2.plan_digest, plan2.plan_digest);

    // Case 3: Budget shrinks below ALL candidates (4 GiB effective) -> Run refuses.
    let exhausted_budget = MockBackendBudget::plan_then_run(
        "mlx",
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, 16 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        )),
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, 16 * GIB, 10 * GIB, 0, 2 * GIB),
            MemoryCacheState::Cold,
        )),
        MarginPolicy::ZERO,
    );
    let plan3 = AdmissionPipeline::admit_plan(&request, &exhausted_budget)
        .admitted()
        .cloned()
        .expect("Plan admits Resident");
    let run_refusal = AdmissionPipeline::admit_run(&plan3, &request, &exhausted_budget)
        .refusal()
        .cloned()
        .expect("Run must refuse when no equivalent candidate fits");
    assert_eq!(run_refusal.admission_phase, AdmissionPhase::Run);
    assert_eq!(run_refusal.reason_code, "insufficient_memory");
    assert_eq!(run_refusal.needed_bytes, 6 * GIB);
    assert_eq!(run_refusal.available_bytes, 4 * GIB);
}

#[test]
fn admission_requires_only_real_estimate_plus_reserve_never_whole_mac_memory() {
    // 128 GiB Mac with 118 GiB already committed by other apps (only 10 GiB free), 2 GiB reserve:
    // effective = 8 GiB. A 6 GiB job MUST be admitted (only needs 6 + 2 = 8 GiB free, NOT ~128 GiB).
    let budget = MockBackendBudget::uniform(
        "mlx",
        MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(
                BudgetDomain::UnifiedMemory,
                128 * GIB,
                118 * GIB,
                0,
                2 * GIB,
            ),
            MemoryCacheState::Cold,
        ),
        MarginPolicy::ZERO,
    );
    let request = AdmissionRequest::new(
        "z_image_turbo",
        "mlx",
        "q4",
        BudgetDomain::UnifiedMemory,
        vec![CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            PricingPlan::single_stage(
                "denoise",
                MemoryPhase::Denoise,
                BudgetDomain::UnifiedMemory,
                6 * GIB,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                EvidenceBasis::Measured,
            ),
            "resident",
        )],
    );

    let admitted = AdmissionPipeline::admit_plan(&request, &budget)
        .admitted()
        .cloned()
        .expect("6 GiB job with 10 GiB free and 2 GiB reserve on 128 GiB Mac must admit");
    assert_eq!(admitted.priced_peak_bytes, 6 * GIB);
}

#[test]
fn adm5_opt8_stamp_memory_decision_preserves_route_options_and_replay_contract() {
    let budget = MockBackendBudget::uniform(
        "mlx",
        MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, 32 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        ),
        MarginPolicy::ZERO,
    );
    let request = AdmissionRequest::new(
        "flux1_dev",
        "mlx",
        "q4",
        BudgetDomain::UnifiedMemory,
        vec![CandidateFeature::equivalent(
            Some("tiled_vae_decode".to_owned()),
            MemoryStrategy::BoundedDecode,
            MemoryStrategyParameters {
                decode_tile_edge: Some(512),
                decode_overlap: Some(64),
                ..Default::default()
            },
            PricingPlan::single_stage(
                "decode",
                MemoryPhase::Decode,
                BudgetDomain::UnifiedMemory,
                9 * GIB,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                EvidenceBasis::Measured,
            ),
            "decode_tile_edge=512",
        )],
    );
    let admitted = AdmissionPipeline::admit_plan(&request, &budget)
        .admitted()
        .cloned()
        .expect("plan admits");

    let mut advanced = JsonObject::new();
    stamp_memory_decision(&mut advanced, &admitted);
    assert_eq!(
        memory_decision_rung(&advanced).as_deref(),
        Some("bounded_decode")
    );

    // Must deserialize cleanly via RouteOptionFacts (the exact carrier sceneworks-options / worker
    // routing reads from saved payloads).
    let mut payload = JsonObject::new();
    payload.insert(
        "advanced".to_owned(),
        serde_json::Value::Object(advanced.clone()),
    );
    let facts = RouteOptionFacts::from_payload_syntax(&payload);
    assert_eq!(
        facts.memory_strategy,
        crate::resolved_options::RouteField::Valid(crate::resolved_options::RouteMemoryStrategy {
            rung: Some("bounded_decode".to_owned()),
            selected_feature_id: Some("tiled_vae_decode".to_owned()),
            minimum_bytes: None,
        })
    );
    let stamped = advanced[MEMORY_STRATEGY_KEY]
        .as_object()
        .expect("memoryStrategy must be a JSON object");
    assert_eq!(stamped["phase"], "plan");
    assert_eq!(stamped["backend"], "mlx");
    assert_eq!(stamped["tier"], "q4");
    assert_eq!(stamped["bindingDomain"], "unified_memory");
    assert_eq!(stamped["bindingStage"], "decode");
    assert_eq!(stamped["pricedPeakBytes"], 9 * GIB);
    assert_eq!(stamped["selectedFeatureId"], "tiled_vae_decode");
    assert_eq!(stamped["planDigest"], admitted.plan_digest);
}

#[test]
fn unclassified_evidence_refusal_reports_caller_default_domain_not_hardcoded_unified() {
    let op = empty_op("denoise", MemoryPhase::Denoise);
    let plan = PricingPlan::from_live_set(
        RequestLiveSetPlan {
            operations: vec![op],
            transitions: Vec::new(),
        },
        EvidenceBasis::Measured,
    )
    .with_evidence_coverage(EvidenceCoverage::Unclassified)
    .with_new_recipe("low_res_start");

    let err = plan
        .price(
            "flux1_dev",
            "candle",
            BudgetDomain::DeviceVram,
            &RouteFailurePolicy::legacy_ordinary(),
            |_| MarginPolicy::ZERO,
        )
        .expect_err("unclassified new recipe must fail closed");
    match err {
        PricingError::UnpricedRecipe {
            domain, stage_id, ..
        } => {
            assert_eq!(domain, BudgetDomain::DeviceVram);
            assert_eq!(stage_id, "denoise");
        }
        other => panic!("expected UnpricedRecipe on DeviceVram, got {other:?}"),
    }

    let budget = MockBackendBudget::uniform(
        "candle",
        MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, 24 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        ),
        MarginPolicy::ZERO,
    );
    let request = AdmissionRequest::new(
        "flux1_dev",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        vec![CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            plan,
            "resident",
        )],
    );
    let refusal = AdmissionPipeline::admit_plan(&request, &budget)
        .refusal()
        .cloned()
        .expect("pipeline must refuse unclassified new recipe");
    assert_eq!(refusal.reason_code, "unpriced_recipe");
    assert_eq!(refusal.domain_kind(), BudgetDomain::DeviceVram);
}

#[test]
fn admit_run_probe_unavailable_recomputes_plan_digest_when_unpriced_flag_flips() {
    let request = AdmissionRequest::new(
        "flux1_dev",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        vec![CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            PricingPlan::single_stage(
                "denoise",
                MemoryPhase::Denoise,
                BudgetDomain::DeviceVram,
                10 * GIB,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                EvidenceBasis::Measured,
            ),
            "resident",
        )],
    );
    let budget = MockBackendBudget::plan_then_run(
        "candle",
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, 24 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        )),
        Err(BudgetUnavailable::new(
            BudgetDomain::DeviceVram,
            "vram_probe_unavailable",
            "nvidia-smi timed out at Run",
        )),
        MarginPolicy::ZERO,
    );

    let plan_admitted = AdmissionPipeline::admit_plan(&request, &budget)
        .admitted()
        .cloned()
        .expect("Plan admits with live probe");
    assert!(!plan_admitted.unpriced_legacy_admitted);

    let run_admitted = AdmissionPipeline::admit_run(&plan_admitted, &request, &budget)
        .admitted()
        .cloned()
        .expect("ordinary Candle Run admits fail-open on BudgetUnavailable");
    assert!(run_admitted.unpriced_legacy_admitted);

    let expected_digest = AdmittedPlan::compute_plan_digest(
        &run_admitted.route_id,
        &run_admitted.backend,
        &run_admitted.tier,
        run_admitted.strategy,
        &run_admitted.parameters,
        run_admitted.selected_feature_id.as_deref(),
        run_admitted.evidence_basis,
        &run_admitted.domain_peaks,
        run_admitted.unpriced_legacy_admitted,
    );
    assert_eq!(run_admitted.plan_digest, expected_digest);
    assert_ne!(run_admitted.plan_digest, plan_admitted.plan_digest);
}

#[test]
fn admit_run_prices_new_candidates_against_live_snapshot_after_unpriced_plan() {
    let plan_request = AdmissionRequest::new(
        "flux1_dev",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        vec![CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            PricingPlan::single_stage(
                "denoise",
                MemoryPhase::Denoise,
                BudgetDomain::DeviceVram,
                16 * GIB,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                EvidenceBasis::Measured,
            ),
            "resident",
        )],
    );
    let budget = MockBackendBudget::plan_then_run(
        "candle",
        Err(BudgetUnavailable::new(
            BudgetDomain::DeviceVram,
            "vram_probe_unavailable",
            "probe unavailable at Plan",
        )),
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, 12 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        )),
        MarginPolicy::ZERO,
    );

    let plan_admitted = AdmissionPipeline::admit_plan(&plan_request, &budget)
        .admitted()
        .cloned()
        .expect("ordinary Plan admits fail-open on probe unavailable");
    assert!(plan_admitted.unpriced_legacy_admitted);

    // Run supplies a different candidate (StagedResidency at 14 GiB) that exceeds the live 10 GiB
    // effective Run snapshot: must refuse instead of carrying stale unpriced Plan admission.
    let too_big_run_request = AdmissionRequest::new(
        "flux1_dev",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        vec![CandidateFeature::equivalent(
            None,
            MemoryStrategy::StagedResidency,
            MemoryStrategyParameters::default(),
            PricingPlan::single_stage(
                "denoise",
                MemoryPhase::Denoise,
                BudgetDomain::DeviceVram,
                14 * GIB,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                EvidenceBasis::Measured,
            ),
            "staged_residency",
        )],
    );
    let refusal = AdmissionPipeline::admit_run(&plan_admitted, &too_big_run_request, &budget)
        .refusal()
        .cloned()
        .expect("Run must price non-empty candidates against live snapshot and refuse");
    assert_eq!(refusal.admission_phase, AdmissionPhase::Run);
    assert_eq!(refusal.reason_code, "insufficient_memory");
    assert_eq!(refusal.needed_bytes, 14 * GIB);
    assert_eq!(refusal.available_bytes, 10 * GIB);

    // When Run supplies a fitting candidate (8 GiB <= 10 GiB), Run prices and admits it cleanly.
    let fitting_run_request = AdmissionRequest::new(
        "flux1_dev",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        vec![CandidateFeature::equivalent(
            None,
            MemoryStrategy::StagedResidency,
            MemoryStrategyParameters::default(),
            PricingPlan::single_stage(
                "denoise",
                MemoryPhase::Denoise,
                BudgetDomain::DeviceVram,
                8 * GIB,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                EvidenceBasis::Measured,
            ),
            "staged_residency",
        )],
    );
    let run_admitted = AdmissionPipeline::admit_run(&plan_admitted, &fitting_run_request, &budget)
        .admitted()
        .cloned()
        .expect("fitting Run candidate must admit against live snapshot");
    assert_eq!(run_admitted.strategy, MemoryStrategy::StagedResidency);
    assert_eq!(run_admitted.priced_peak_bytes, 8 * GIB);
    assert!(!run_admitted.unpriced_legacy_admitted);
    assert!(run_admitted.reselected_at_run);
}

#[test]
fn sw7053_e2_domain_accounting_separates_host_device_unified_and_bounds_eviction_credit() {
    // DeviceVram and HostRam stay distinct in a discrete snapshot and never sum across domains.
    let device =
        DomainBudget::from_total_and_free(BudgetDomain::DeviceVram, 24 * GIB, 8 * GIB, 0, 2 * GIB);
    assert_eq!(device.committed_bytes, 16 * GIB);
    assert_eq!(device.free_bytes(), 8 * GIB);
    assert_eq!(device.effective_bytes(), 6 * GIB);

    let host = DomainBudget::from_total_and_free(BudgetDomain::HostRam, 64 * GIB, 48 * GIB, 0, 0);
    let snap =
        MemoryBudgetSnapshot::single_domain(device, MemoryCacheState::Warm).with_domain(host);
    assert_eq!(snap.domain(BudgetDomain::DeviceVram), Some(&device));
    assert_eq!(snap.domain(BudgetDomain::HostRam), Some(&host));
    assert_eq!(snap.domain(BudgetDomain::UnifiedMemory), None);

    // Cross-domain eviction credit (HostRam credit against DeviceVram) must be ignored.
    let host_credit = EvictionCredit::bounded(
        BudgetDomain::HostRam,
        12 * GIB,
        16 * GIB,
        0,
        0,
        "host_buffer_evict",
    );
    assert_eq!(device.with_eviction_credit(&host_credit), device);

    // Same-domain credit is bounded by committed bytes minus already-credited bytes and cap clipping.
    // Raw committed = 50 GiB, cap = 32 GiB => clipped = 18 GiB, retained = 20 GiB => 2 GiB credit.
    let clipped_credit = EvictionCredit::bounded(
        BudgetDomain::DeviceVram,
        20 * GIB,
        50 * GIB,
        0,
        18 * GIB,
        "retained_warm_weights",
    );
    assert_eq!(clipped_credit.reclaimable_bytes, 2 * GIB);

    // Already-credited provider_resident_bytes (10 GiB) cannot be double-counted from 60 GiB raw
    // committed when retained claim is 60 GiB => at most 50 GiB creditable.
    let non_double_counted = EvictionCredit::bounded(
        BudgetDomain::DeviceVram,
        60 * GIB,
        60 * GIB,
        10 * GIB,
        0,
        "retained_warm_weights",
    );
    assert_eq!(non_double_counted.reclaimable_bytes, 50 * GIB);

    // for_domain_budget cannot exceed committed_bytes even when candidate > total.
    let over_claim = EvictionCredit::for_domain_budget(&device, 40 * GIB, 4 * GIB, "pool");
    assert_eq!(over_claim.reclaimable_bytes, 12 * GIB);
    let credited = device.with_eviction_credit(&over_claim);
    assert_eq!(credited.reclaimable_bytes, 12 * GIB);
    assert_eq!(credited.effective_bytes(), 18 * GIB);
    // Applying a second credit cannot double-count past committed_bytes (16 GiB).
    let second = EvictionCredit::for_domain_budget(&credited, 10 * GIB, 0, "second");
    assert_eq!(second.reclaimable_bytes, 4 * GIB);
    assert_eq!(
        credited.with_eviction_credit(&second).reclaimable_bytes,
        16 * GIB
    );
}

#[test]
fn sw7053_adm8_budget_unavailable_preserves_source_and_never_masquerades_as_memory_refusal() {
    let err = BudgetUnavailable::new(
        BudgetDomain::DeviceVram,
        "vram_probe_unavailable",
        "nvidia-smi timed out",
    )
    .with_source("nvidia_smi:fresh_blocking");
    assert_eq!(err.domain_kind(), BudgetDomain::DeviceVram);
    assert_eq!(err.source.as_deref(), Some("nvidia_smi:fresh_blocking"));
    assert!(err.to_string().contains("via nvidia_smi:fresh_blocking"));

    let fail_closed_profile = AdmissionRouteFamily::MossImage.profile();
    let request = AdmissionRequest::new(
        "moss_image_sft",
        "candle",
        "bf16",
        BudgetDomain::DeviceVram,
        vec![CandidateFeature::equivalent(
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
        )],
    )
    .with_failure_policy(fail_closed_profile.failure_policy);

    let unavailable_budget =
        MockBackendBudget::plan_then_run("candle", Err(err.clone()), Err(err), MarginPolicy::ZERO);
    let refusal = AdmissionPipeline::admit_plan(&request, &unavailable_budget)
        .refusal()
        .cloned()
        .expect("MOSS-Image must fail closed when live probe returns BudgetUnavailable");
    assert_eq!(refusal.reason_code, "budget_probe_unavailable");
    assert_ne!(refusal.reason_code, "insufficient_memory");
    assert_eq!(refusal.domain_kind(), BudgetDomain::DeviceVram);
}

#[test]
fn sw7053_adm2_adm7_per_route_backend_basis_posture_matrix_and_evaluation_order() {
    // 1. Every route family has a unique key, round-trips through from_key, and produces a profile.
    let mut keys = std::collections::BTreeSet::new();
    for &family in AdmissionRouteFamily::ALL {
        let key = family.as_key();
        assert!(keys.insert(key), "duplicate route family key: {key}");
        assert_eq!(AdmissionRouteFamily::from_key(key), Some(family));
        let profile = route_admission_profile(family);
        assert_eq!(profile.family, family);
    }

    // 2. Same backend ("mlx") MUST have divergent postures across routes — NEVER a backend constant!
    let mlx_req = AdmissionRouteFamily::MlxImageRequest.profile();
    let mlx_residency = AdmissionRouteFamily::MlxImageResidencyPolicy.profile();
    let mlx_bespoke = AdmissionRouteFamily::MlxBespokeEditAndControl.profile();
    let sensenova = AdmissionRouteFamily::SenseNovaDirect.profile();
    let instantid = AdmissionRouteFamily::InstantId.profile();
    let moss = AdmissionRouteFamily::MossImage.profile();
    assert_eq!(
        mlx_req.probe_unavailable_posture(
            "mlx",
            BudgetDomain::UnifiedMemory,
            EvidenceBasis::Measured
        ),
        FailurePosture::RefuseOnProbeUnavailable
    );
    assert_eq!(
        mlx_residency.probe_unavailable_posture(
            "mlx",
            BudgetDomain::UnifiedMemory,
            EvidenceBasis::Floor
        ),
        FailurePosture::AdmitOnProbeUnavailable
    );
    assert_eq!(
        mlx_bespoke.probe_unavailable_posture(
            "mlx",
            BudgetDomain::UnifiedMemory,
            EvidenceBasis::Floor
        ),
        FailurePosture::AdmitOnProbeUnavailable
    );
    assert_eq!(
        sensenova.probe_unavailable_posture(
            "mlx",
            BudgetDomain::UnifiedMemory,
            EvidenceBasis::Unpriced
        ),
        FailurePosture::AdmitOnProbeUnavailable
    );
    assert_eq!(
        sensenova.unpriced_posture("mlx", EvidenceBasis::Unpriced),
        FailurePosture::AdmitUnpriced
    );
    assert_eq!(
        instantid.probe_unavailable_posture(
            "mlx",
            BudgetDomain::UnifiedMemory,
            EvidenceBasis::Measured
        ),
        FailurePosture::AdmitOnProbeUnavailable
    );
    assert_eq!(
        instantid.unpriced_posture("mlx", EvidenceBasis::Unpriced),
        FailurePosture::RefuseUnpriced
    );
    assert_eq!(
        moss.probe_unavailable_posture("mlx", BudgetDomain::UnifiedMemory, EvidenceBasis::Measured),
        FailurePosture::RefuseOnProbeUnavailable
    );

    // 3. Same backend ("candle") MUST have divergent postures across routes!
    let candle_main = AdmissionRouteFamily::CandleImageMain.profile();
    let candle_sdxl_bespoke = AdmissionRouteFamily::CandleBespokeSharedLadder.profile();
    let candle_cond = AdmissionRouteFamily::CandleConditioningGate.profile();
    let video_std = AdmissionRouteFamily::VideoStandard.profile();
    let video_fail_closed = AdmissionRouteFamily::VideoFailClosed.profile();
    let video_scail2_plural = AdmissionRouteFamily::VideoScail2Plural.profile();
    let hires = AdmissionRouteFamily::ImportedCheckpointHires.profile();
    let warm_ws = AdmissionRouteFamily::ImportedCheckpointWarmWorkspace.profile();

    assert_eq!(
        candle_main.probe_unavailable_posture(
            "candle",
            BudgetDomain::DeviceVram,
            EvidenceBasis::Measured
        ),
        FailurePosture::AdmitOnProbeUnavailable
    );
    assert_eq!(
        candle_cond.unpriced_posture("candle", EvidenceBasis::Unpriced),
        FailurePosture::AdmitUnpriced
    );
    assert_eq!(
        candle_sdxl_bespoke.unpriced_posture("candle", EvidenceBasis::Unpriced),
        FailurePosture::RefuseUnpriced
    );
    assert_eq!(
        candle_sdxl_bespoke.probe_unavailable_posture(
            "candle",
            BudgetDomain::DeviceVram,
            EvidenceBasis::Measured
        ),
        FailurePosture::AdmitOnProbeUnavailable
    );
    assert_eq!(
        video_std.probe_unavailable_posture(
            "candle",
            BudgetDomain::DeviceVram,
            EvidenceBasis::Measured
        ),
        FailurePosture::AdmitOnProbeUnavailable
    );
    assert_eq!(
        video_fail_closed.probe_unavailable_posture(
            "candle",
            BudgetDomain::DeviceVram,
            EvidenceBasis::Measured
        ),
        FailurePosture::RefuseOnProbeUnavailable
    );
    assert_eq!(
        video_scail2_plural.probe_unavailable_posture(
            "candle",
            BudgetDomain::DeviceVram,
            EvidenceBasis::Measured
        ),
        FailurePosture::RefuseOnProbeUnavailable
    );
    // Hires refuses unavailable DeviceVram probe, admits unavailable secondary HostRam probe.
    assert!(hires.separates_host_and_device);
    assert_eq!(
        hires.probe_unavailable_posture("candle", BudgetDomain::DeviceVram, EvidenceBasis::Floor),
        FailurePosture::RefuseOnProbeUnavailable
    );
    assert_eq!(
        hires.probe_unavailable_posture("candle", BudgetDomain::HostRam, EvidenceBasis::Floor),
        FailurePosture::AdmitOnProbeUnavailable
    );
    assert_eq!(
        warm_ws.probe_unavailable_posture("candle", BudgetDomain::DeviceVram, EvidenceBasis::Floor),
        FailurePosture::AdmitOnProbeUnavailable
    );

    // 4. Same route family diverges across backends (SenseNovaDirect & TrainingIrisApiSubmit).
    assert_eq!(
        sensenova.unpriced_posture("mlx", EvidenceBasis::Unpriced),
        FailurePosture::AdmitUnpriced
    );
    assert_eq!(
        sensenova.unpriced_posture("candle", EvidenceBasis::Unpriced),
        FailurePosture::RefuseUnpriced
    );
    let training_api = AdmissionRouteFamily::TrainingIrisApiSubmit.profile();
    assert_eq!(
        training_api.probe_unavailable_posture(
            "mlx",
            BudgetDomain::UnifiedMemory,
            EvidenceBasis::Floor
        ),
        FailurePosture::RefuseOnProbeUnavailable
    );
    assert_eq!(
        training_api.probe_unavailable_posture(
            "candle",
            BudgetDomain::DeviceVram,
            EvidenceBasis::Floor
        ),
        FailurePosture::AdmitOnProbeUnavailable
    );

    // 5. ADM-7 EvaluationOrder preservation: krea_control_candle is FloorFirst while standard
    //    Candle image/bespoke/conditioning routes are LadderFirst.
    assert_eq!(
        AdmissionRouteFamily::CandleKreaControl
            .profile()
            .evaluation_order,
        EvaluationOrder::FloorFirst
    );
    assert_eq!(candle_main.evaluation_order, EvaluationOrder::LadderFirst);
    assert_eq!(
        candle_sdxl_bespoke.evaluation_order,
        EvaluationOrder::LadderFirst
    );
    assert_eq!(candle_cond.evaluation_order, EvaluationOrder::LadderFirst);

    // 6. Remaining utility/media families match Phase 0 inventory.
    assert!(
        AdmissionRouteFamily::AudioYueAndYue2
            .profile()
            .separates_host_and_device
    );
    assert_eq!(
        AdmissionRouteFamily::RefModExtractAndBatch
            .profile()
            .unpriced_posture("candle", EvidenceBasis::Unpriced),
        FailurePosture::RefuseUnpriced
    );
    assert_eq!(
        AdmissionRouteFamily::RefModExtractAndBatch
            .profile()
            .probe_unavailable_posture("candle", BudgetDomain::DeviceVram, EvidenceBasis::Floor),
        FailurePosture::RefuseOnProbeUnavailable
    );
    assert_eq!(
        AdmissionRouteFamily::RefModExtractAndBatch
            .profile()
            .probe_unavailable_posture("candle", BudgetDomain::HostRam, EvidenceBasis::Floor),
        FailurePosture::RefuseOnProbeUnavailable
    );
    assert_eq!(
        AdmissionRouteFamily::IrisDepth
            .profile()
            .probe_unavailable_posture("mlx", BudgetDomain::UnifiedMemory, EvidenceBasis::Floor),
        FailurePosture::RefuseOnProbeUnavailable
    );
    assert_eq!(
        AdmissionRouteFamily::IrisRestoration
            .profile()
            .probe_unavailable_posture("mlx", BudgetDomain::UnifiedMemory, EvidenceBasis::Floor),
        FailurePosture::AdmitOnProbeUnavailable
    );
    assert_eq!(
        AdmissionRouteFamily::Dlss5
            .profile()
            .probe_unavailable_posture("candle", BudgetDomain::DeviceVram, EvidenceBasis::Floor),
        FailurePosture::AdmitOnProbeUnavailable
    );
    assert_eq!(
        AdmissionRouteFamily::VectorStarVector
            .profile()
            .probe_unavailable_posture("candle", BudgetDomain::DeviceVram, EvidenceBasis::Floor),
        FailurePosture::RefuseOnProbeUnavailable
    );
    assert_eq!(
        AdmissionRouteFamily::DatasetBatchDescribeQwen38
            .profile()
            .unpriced_posture("mlx", EvidenceBasis::Unpriced),
        FailurePosture::AdmitUnpriced
    );
}

#[test]
fn sw7054_geometry_envelope_flows_through_admission_pipeline() {
    let manifest = crate::builtin_manifests::builtin_manifest("builtin.models.jsonc")
        .expect("valid embedded model catalog");
    let models = manifest["models"].as_array().expect("models array");
    let empty_entry = serde_json::Map::new();
    let qwen_2_1 = models
        .iter()
        .find(|model| model["id"] == "qwen_image_2_1")
        .and_then(|model| model.as_object())
        .expect("qwen_image_2_1 entry");

    // Model with no envelope returns NotRouted.
    let not_routed = AdmissionPipeline::admit_geometry_envelope(
        "sdxl",
        &empty_entry,
        1024,
        1024,
        0,
        1,
        BudgetDomain::DeviceVram,
    );
    assert!(matches!(not_routed, AdmissionDecision::NotRouted { .. }));

    // Known enveloped model (qwen_image_2_1) within bounds admits.
    let admitted = AdmissionPipeline::admit_geometry_envelope(
        "qwen_image_2_1",
        qwen_2_1,
        2048,
        2048,
        10,
        1,
        BudgetDomain::UnifiedMemory,
    );
    assert!(admitted.admitted().is_some());

    // Known enveloped model exceeding bounds produces a typed AdmissionRefusal.
    let refused = AdmissionPipeline::admit_geometry_envelope(
        "qwen_image_2_1",
        qwen_2_1,
        3072,
        1024,
        0,
        1,
        BudgetDomain::DeviceVram,
    );
    let refusal = refused
        .refusal()
        .expect("over-envelope geometry must refuse");
    assert_eq!(refusal.reason_code, "geometry_envelope_exceeded");
    assert_eq!(refusal.domain_kind(), BudgetDomain::DeviceVram);
    assert!(!refusal.message.is_empty());
}

#[test]
fn sw7054_with_profile_honors_distinct_host_ram_probe_unavailable_posture() {
    let profile = route_admission_profile(AdmissionRouteFamily::VideoFailClosed);
    let mut op = empty_op("host_stage", MemoryPhase::Denoise);
    op.resident_weights.push(PricedAllocation::new(
        "host_weights",
        BudgetDomain::HostRam,
        8 * GIB,
    ));
    let plan = PricingPlan::from_live_set(
        RequestLiveSetPlan {
            operations: vec![op],
            transitions: Vec::new(),
        },
        EvidenceBasis::Floor,
    );
    let request = AdmissionRequest::new(
        "video_host_stage",
        "candle",
        "fp16",
        BudgetDomain::HostRam,
        vec![CandidateFeature::equivalent(
            None,
            MemoryStrategy::Resident,
            MemoryStrategyParameters::default(),
            plan,
            "resident",
        )],
    )
    .with_profile(&profile);

    // Snapshot has DeviceVram only — HostRam is unavailable.
    let snapshot = MemoryBudgetSnapshot::single_domain(
        DomainBudget::new(BudgetDomain::DeviceVram, 24 * GIB, 0, 0, 0),
        MemoryCacheState::Cold,
    );
    let budget = MockBackendBudget::uniform("candle", snapshot, MarginPolicy::ZERO);
    let decision = AdmissionPipeline::admit_plan(&request, &budget);
    let refusal = decision
        .refusal()
        .expect("VideoFailClosed must refuse when HostRam probe is unavailable");
    assert_eq!(refusal.reason_code, "budget_probe_unavailable");
    assert_eq!(refusal.domain_kind(), BudgetDomain::HostRam);
}

#[test]
fn candidate_reserve_bytes_override_applies_symmetrically_in_both_directions() {
    // 15 GiB total, 0 committed, primary snapshot reserve = 4 GiB -> 11 GiB default effective.
    let snapshot = MemoryBudgetSnapshot::single_domain(
        DomainBudget::new(BudgetDomain::UnifiedMemory, 15 * GIB, 0, 0, 4 * GIB),
        MemoryCacheState::Warm,
    );
    let budget = MockBackendBudget::uniform("mlx", snapshot, MarginPolicy::ZERO);

    let primary = CandidateFeature::equivalent(
        None,
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        PricingPlan::single_stage(
            "image_request",
            MemoryPhase::Denoise,
            BudgetDomain::UnifiedMemory,
            10 * GIB,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Measured,
        ),
        "resident",
    );
    // Smaller candidate reserve (1 GiB): 12 GiB <= (15 - 1 = 14 GiB) -> MUST admit.
    let smaller_reserve = CandidateFeature::equivalent(
        None,
        MemoryStrategy::StagedResidency,
        MemoryStrategyParameters::default(),
        PricingPlan::single_stage(
            "image_request",
            MemoryPhase::Denoise,
            BudgetDomain::UnifiedMemory,
            12 * GIB,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Measured,
        ),
        "staged_residency",
    )
    .with_reserve_bytes_override(GIB);
    // Larger candidate reserve (6 GiB): 10 GiB > (15 - 6 = 9 GiB) -> MUST refuse.
    let larger_reserve = CandidateFeature::equivalent(
        None,
        MemoryStrategy::BoundedDecode,
        MemoryStrategyParameters::default(),
        PricingPlan::single_stage(
            "image_request",
            MemoryPhase::Denoise,
            BudgetDomain::UnifiedMemory,
            10 * GIB,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::Measured,
        ),
        "bounded_decode",
    )
    .with_reserve_bytes_override(6 * GIB);

    let admit_req = AdmissionRequest::new(
        "flux1_dev",
        "mlx",
        "q4",
        BudgetDomain::UnifiedMemory,
        vec![primary.clone(), smaller_reserve, larger_reserve.clone()],
    )
    .with_exact_replay(ExactReplayPin::for_strategy(
        MemoryStrategy::StagedResidency,
    ));
    let admitted = AdmissionPipeline::admit_plan(&admit_req, &budget)
        .admitted()
        .expect("smaller candidate reserve (1 GiB) must admit 12 GiB against 15 GiB total")
        .clone();
    assert_eq!(admitted.strategy, MemoryStrategy::StagedResidency);
    assert_eq!(admitted.priced_peak_bytes, 12 * GIB);
    assert_eq!(
        admitted
            .budget_snapshot
            .as_ref()
            .and_then(|s| s.domain(BudgetDomain::UnifiedMemory))
            .map(|d| d.reserve_bytes),
        Some(GIB)
    );

    let refuse_req = AdmissionRequest::new(
        "flux1_dev",
        "mlx",
        "q4",
        BudgetDomain::UnifiedMemory,
        vec![primary, larger_reserve],
    )
    .with_exact_replay(ExactReplayPin::for_strategy(MemoryStrategy::BoundedDecode));
    let refusal = AdmissionPipeline::admit_plan(&refuse_req, &budget)
        .refusal()
        .expect("larger candidate reserve (6 GiB) must refuse 10 GiB against 15 GiB total")
        .clone();
    assert_eq!(refusal.reason_code, "replay_unavailable");
    assert_eq!(refusal.needed_bytes, 10 * GIB);
    assert_eq!(refusal.available_bytes, 9 * GIB);
    assert_eq!(refusal.reserve_bytes, 6 * GIB);
}
