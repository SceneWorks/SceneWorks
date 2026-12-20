//! Pure, cfg-free non-inference worker admission bridge tests (`SW-7052` / `APP-4`).
//!
//! Exercises the real worker image admission bridge (`admit_image_plan` → `admit_image_run`,
//! MLX `admit_mlx_image_plan` / `admit_mlx_image_run`, and Candle `admit_candle_image_plan` /
//! `admit_candle_image_run` / `resolve_candle_run_vram_budget`) with deterministic fixtures —
//! zero model weights, zero inference compute.

use gen_core::{
    GenerationMemory, LoadShape, MemoryBudget, MemoryCacheState, MemoryGeometry, MemoryMode,
    MemoryNumericTier, MemoryOptimizationAuthority, MemoryPhase, MemoryRunContext, MemorySelection,
    MemoryStrategy, MemoryStrategyParameters, Precision, Quant,
};
use serde_json::json;

use crate::{JsonObject, WorkerError};

use super::image::{
    admit_candle_image_plan, admit_candle_image_plan_passes, admit_candle_image_run,
    admit_candle_image_run_passes, admit_image_plan, admit_image_run, admit_mlx_image_plan,
    admit_mlx_image_run, exact_replay_pin_from_memory_strategy, resolve_candle_run_vram_budget,
    CandleEquivalentCandidate, CandleImageAdmissionParams, ImagePlanAdmissionInput,
    SnapshotBackendBudget,
};
use super::*;

const GIB: u64 = 1024 * 1024 * 1024;

fn sample_tier() -> MemoryNumericTier {
    MemoryNumericTier {
        precision: Precision::Bf16,
        quant: Some(Quant::Q4),
        component_precision_floors: &[],
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_run_context(
    strategy: MemoryStrategy,
    parameters: MemoryStrategyParameters,
    authority: MemoryOptimizationAuthority,
    total_bytes: u64,
    committed_bytes: u64,
    reserved_headroom_bytes: u64,
    predicted_peak_bytes: u64,
    cache_state: MemoryCacheState,
) -> MemoryRunContext {
    MemoryRunContext {
        selection: MemorySelection {
            strategy,
            parameters,
            tier: sample_tier(),
        },
        optimization_authority: authority,
        calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        calibration_fingerprint: "sw-7052-fixture".to_owned(),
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
            total_bytes,
            committed_bytes,
            reclaimable_bytes: 0,
            reserved_headroom_bytes,
        },
        predicted_peak_bytes,
        cache_state,
        evidence_revision: "sw-7052".to_owned(),
        low_res_start: None,
    }
}

fn assert_replay_unavailable_rung(err: WorkerError) {
    match err {
        WorkerError::ReplayUnavailable(reason) => {
            assert_eq!(reason.reason, "quality_rung_unavailable");
            assert_eq!(reason.field, "advanced.memoryStrategy.rung");
        }
        other => panic!("expected WorkerError::ReplayUnavailable, got: {other:?}"),
    }
}

fn sample_image_input(
    backend: &str,
    domain: BudgetDomain,
    peak_bytes: u64,
    fallback_staged_bytes: Option<u64>,
) -> ImagePlanAdmissionInput {
    let fallback_candidates = fallback_staged_bytes
        .map(|bytes| {
            vec![CandidateFeature::equivalent(
                None,
                MemoryStrategy::StagedResidency,
                MemoryStrategyParameters::default(),
                PricingPlan::single_stage(
                    "image_request",
                    MemoryPhase::Denoise,
                    domain,
                    bytes,
                    EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                    EvidenceBasis::Measured,
                ),
                "staged_residency",
            )]
        })
        .unwrap_or_default();

    ImagePlanAdmissionInput {
        route_id: "flux1_dev".to_owned(),
        backend: backend.to_owned(),
        tier: "q4".to_owned(),
        domain,
        strategy: MemoryStrategy::Resident,
        parameters: MemoryStrategyParameters::default(),
        predicted_peak_bytes: Some(peak_bytes),
        evidence_basis: EvidenceBasis::Measured,
        evidence_coverage: EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
        is_new_recipe: false,
        recipe_id: None,
        exact_replay: None,
        failure_policy: RouteFailurePolicy::legacy_ordinary(),
        tried_tiers: vec!["q4".to_owned()],
        suggestions: Vec::new(),
        fallback_candidates,
    }
}

#[test]
fn mlx_image_plan_before_load_and_run_warm_recheck_preserve_exact_admitted_plan() {
    let input = sample_image_input("mlx", BudgetDomain::UnifiedMemory, 10 * GIB, Some(6 * GIB));

    let budget = SnapshotBackendBudget::plan_then_run(
        "mlx",
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, 32 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        )),
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(
                BudgetDomain::UnifiedMemory,
                32 * GIB,
                10 * GIB,
                10 * GIB,
                2 * GIB,
            ),
            MemoryCacheState::Warm,
        )),
        10 * GIB,
        MarginPolicy::ZERO,
    );

    let plan_admitted = admit_image_plan(&input, &budget).expect("Plan phase must admit Resident");
    assert_eq!(plan_admitted.phase, AdmissionPhase::Plan);
    assert_eq!(plan_admitted.strategy, MemoryStrategy::Resident);
    assert_eq!(plan_admitted.priced_peak_bytes, 10 * GIB);

    let run_admitted =
        admit_image_run(&plan_admitted, &input, &budget).expect("Run phase must recheck and admit");
    assert_eq!(run_admitted.phase, AdmissionPhase::Run);
    assert_eq!(run_admitted.strategy, plan_admitted.strategy);
    assert_eq!(run_admitted.parameters, plan_admitted.parameters);
    assert_eq!(
        run_admitted.priced_peak_bytes,
        plan_admitted.priced_peak_bytes
    );
    assert_eq!(run_admitted.plan_digest, plan_admitted.plan_digest);
    assert!(!run_admitted.reselected_at_run);
    assert_eq!(
        run_admitted.budget_snapshot.as_ref().map(|s| s.cache_state),
        Some(MemoryCacheState::Warm)
    );

    let mut facts = JsonObject::new();
    stamp_memory_decision(&mut facts, &run_admitted);
    assert_eq!(memory_decision_rung(&facts).as_deref(), Some("resident"));
    assert_eq!(facts[MEMORY_STRATEGY_KEY]["phase"], "run");
    assert_eq!(
        facts[MEMORY_STRATEGY_KEY]["planDigest"],
        run_admitted.plan_digest
    );
}

#[test]
fn image_run_tightening_reselects_equivalent_on_fresh_but_refuses_exact_replay_with_typed_error() {
    let mut input = sample_image_input("mlx", BudgetDomain::UnifiedMemory, 10 * GIB, Some(6 * GIB));

    let tightening_budget = SnapshotBackendBudget::plan_then_run(
        "mlx",
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, 16 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        )),
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, 16 * GIB, 6 * GIB, 0, 2 * GIB),
            MemoryCacheState::Cold,
        )),
        0,
        MarginPolicy::ZERO,
    );

    let plan_admitted = admit_image_plan(&input, &tightening_budget).expect("Plan admits Resident");
    let fresh_run = admit_image_run(&plan_admitted, &input, &tightening_budget)
        .expect("fresh Run must reselect equivalent StagedResidency");
    assert_eq!(fresh_run.strategy, MemoryStrategy::StagedResidency);
    assert_eq!(fresh_run.priced_peak_bytes, 6 * GIB);
    assert!(fresh_run.reselected_at_run);
    assert_ne!(fresh_run.plan_digest, plan_admitted.plan_digest);

    // Lock exact replay via typed RouteMemoryStrategy bound from advanced.memoryStrategy (OPT-6).
    let mut payload = JsonObject::new();
    payload.insert(
        "advanced".to_owned(),
        json!({ "memoryStrategy": { "rung": "resident" } }),
    );
    let strategy =
        match sceneworks_core::resolved_options::RouteOptionFacts::from_payload_syntax(&payload)
            .memory_strategy
        {
            sceneworks_core::resolved_options::RouteField::Valid(strategy) => Some(strategy),
            _ => None,
        };
    input.exact_replay = exact_replay_pin_from_memory_strategy(strategy.as_ref());
    assert!(input.exact_replay.is_some());

    let replay_plan =
        admit_image_plan(&input, &tightening_budget).expect("Plan admits pinned Resident");
    let replay_err = admit_image_run(&replay_plan, &input, &tightening_budget)
        .expect_err("exact replay Run must refuse instead of switching to StagedResidency");
    assert_replay_unavailable_rung(replay_err);
}

#[test]
fn exact_replay_pin_preserves_unrecognized_rungs_and_feature_id_and_fails_closed() {
    let parse_pin = |memory_strategy: serde_json::Value| {
        let mut payload = JsonObject::new();
        payload.insert(
            "advanced".to_owned(),
            json!({ "memoryStrategy": memory_strategy }),
        );
        let strategy =
            match sceneworks_core::resolved_options::RouteOptionFacts::from_payload_syntax(&payload)
                .memory_strategy
            {
                sceneworks_core::resolved_options::RouteField::Valid(strategy) => Some(strategy),
                _ => None,
            };
        exact_replay_pin_from_memory_strategy(strategy.as_ref())
    };

    // Unrecognized legacy rung object must NOT silently become None.
    let pin = parse_pin(json!({ "rung": "tiled_vae" }))
        .expect("unrecognized rung must still produce a fail-closed ExactReplayPin");
    assert_eq!(pin.pinned_rung, "tiled_vae");
    assert_eq!(pin.pinned_feature_id, None);

    // Legacy string form must also produce a fail-closed pin.
    let str_pin =
        parse_pin(json!("q8_resident")).expect("legacy string rung must produce ExactReplayPin");
    assert_eq!(str_pin.pinned_rung, "q8_resident");
    assert_eq!(str_pin.pinned_feature_id, None);

    // Canonical object with selectedFeatureId preserves both rung and feature id.
    let feature_pin =
        parse_pin(json!({ "rung": "bounded_decode", "selectedFeatureId": "tiled_vae_v2" }))
            .expect("feature pin");
    assert_eq!(feature_pin.pinned_rung, "bounded_decode");
    assert_eq!(
        feature_pin.pinned_feature_id.as_deref(),
        Some("tiled_vae_v2")
    );

    // Submitting unrecognized rung to generic, MLX, and Candle Plan admission must fail closed
    // with WorkerError::ReplayUnavailable("quality_rung_unavailable", "advanced.memoryStrategy.rung").
    let mut input = sample_image_input("mlx", BudgetDomain::UnifiedMemory, 10 * GIB, Some(6 * GIB));
    input.exact_replay = Some(pin.clone());
    let budget = SnapshotBackendBudget::single(
        "mlx",
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::UnifiedMemory, 32 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        )),
        0,
        MarginPolicy::ZERO,
    );
    assert_replay_unavailable_rung(
        admit_image_plan(&input, &budget).expect_err("unknown rung must fail closed"),
    );

    let candle_ctx = sample_run_context(
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        MemoryOptimizationAuthority::Calibrated,
        24 * GIB,
        0,
        2 * GIB,
        10 * GIB,
        MemoryCacheState::Cold,
    );
    let raw = crate::fit_gate::VramBudget {
        free_gb: 22.0,
        total_gb: 24.0,
    };
    let candle_err = admit_candle_image_plan(&CandleImageAdmissionParams {
        engine_id: "flux1_dev",
        tier: "q4",
        use_sequential: false,
        generation_memory: None,
        context: Some(&candle_ctx),
        predicted_peak_gb: Some(10.0),
        admitted_peak_bytes: Some(10 * GIB),
        peak_includes_reserve: true,
        raw_budget: Some(raw),
        credited_budget: Some(raw),
        reclaimable_gb: 0.0,
        reserve_gb: 2.0,
        cache_state: MemoryCacheState::Cold,
        exact_replay: Some(&pin),
        equivalent_candidates: &[],
    })
    .expect_err("Candle Plan with unknown rung must fail closed");
    assert_replay_unavailable_rung(candle_err);
}

#[test]
fn candle_pad_carrying_measured_resident_within_reserve_admits_without_double_charging() {
    // Finding 1 (ADM-7): non-SDXL Candle Resident selections carry `HEADROOM_GB` inside their
    // predicted peak (`peak_includes_reserve == true`) even when `basis == Measured`
    // (`MemoryOptimizationAuthority::Calibrated`). With 15.0 GiB free, 2.0 GiB reserve, and a
    // 14.0 GiB peak (within reserve_gb of free_gb), admission MUST NOT subtract reserve_gb twice.
    let ctx = sample_run_context(
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        MemoryOptimizationAuthority::Calibrated,
        16 * GIB,
        GIB,
        2 * GIB,
        14 * GIB,
        MemoryCacheState::Cold,
    );
    let raw = crate::fit_gate::VramBudget {
        free_gb: 15.0,
        total_gb: 16.0,
    };

    let plan_exec = admit_candle_image_plan(&CandleImageAdmissionParams {
        engine_id: "ideogram_4",
        tier: "q4",
        use_sequential: false,
        generation_memory: None,
        context: Some(&ctx),
        predicted_peak_gb: Some(14.0),
        admitted_peak_bytes: Some(14 * GIB),
        peak_includes_reserve: true,
        raw_budget: Some(raw),
        credited_budget: Some(raw),
        reclaimable_gb: 0.0,
        reserve_gb: 2.0,
        cache_state: MemoryCacheState::Cold,
        exact_replay: None,
        equivalent_candidates: &[],
    })
    .expect("pad-carrying Candle Measured Resident within reserve_gb of free_gb must admit");
    assert_eq!(plan_exec.admitted_plan.strategy, MemoryStrategy::Resident);
    assert_eq!(
        plan_exec.admitted_plan.evidence_basis,
        EvidenceBasis::Measured
    );
    assert!(plan_exec.peak_includes_reserve);

    // Run phase with the same pad-carrying peak must also admit without double-charging reserve.
    let run_exec = admit_candle_image_run(
        &plan_exec.admitted_plan,
        &CandleImageAdmissionParams {
            engine_id: "ideogram_4",
            tier: "q4",
            use_sequential: false,
            generation_memory: None,
            context: Some(&ctx),
            predicted_peak_gb: Some(14.0),
            admitted_peak_bytes: Some(14 * GIB),
            peak_includes_reserve: true,
            raw_budget: Some(raw),
            credited_budget: Some(raw),
            reclaimable_gb: 0.0,
            reserve_gb: 2.0,
            cache_state: MemoryCacheState::Warm,
            exact_replay: None,
            equivalent_candidates: &[],
        },
    )
    .expect("pad-carrying Candle Run must admit without double-charging reserve");
    assert_eq!(
        run_exec.admitted_plan.plan_digest,
        plan_exec.admitted_plan.plan_digest
    );

    // Contrast: a reserve-free device-delta peak (`peak_includes_reserve == false`) of 14.0 GiB
    // against 15.0 GiB free and 2.0 GiB reserve has only 13.0 GiB effective and MUST refuse.
    let err = admit_candle_image_plan(&CandleImageAdmissionParams {
        engine_id: "sdxl",
        tier: "q4",
        use_sequential: false,
        generation_memory: Some(GenerationMemory::default()),
        context: Some(&ctx),
        predicted_peak_gb: Some(14.0),
        admitted_peak_bytes: Some(14 * GIB),
        peak_includes_reserve: false,
        raw_budget: Some(raw),
        credited_budget: Some(raw),
        reclaimable_gb: 0.0,
        reserve_gb: 2.0,
        cache_state: MemoryCacheState::Cold,
        exact_replay: None,
        equivalent_candidates: &[],
    })
    .expect_err("non-pad-carrying Candle candidate exceeding free - reserve must refuse");
    assert!(
        err.to_string().contains("refused at plan admission"),
        "expected insufficient_memory refusal, got: {err}"
    );
}

#[test]
fn candle_run_reprobes_live_budget_reselects_equivalent_and_syncs_execution_controls() {
    let staged_mem = GenerationMemory {
        stage_residency: true,
        ..Default::default()
    };
    let decode_params = MemoryStrategyParameters {
        stage_residency: Some(true),
        decode_tile_edge: Some(512),
        decode_overlap: Some(64),
        ..Default::default()
    };
    let decode_mem = GenerationMemory {
        stage_residency: true,
        tile_vae_decode: true,
        decode_tile_edge: Some(512),
        decode_overlap: Some(64),
        ..Default::default()
    };

    let resident_ctx = sample_run_context(
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        MemoryOptimizationAuthority::Calibrated,
        24 * GIB,
        2 * GIB,
        2 * GIB,
        16 * GIB,
        MemoryCacheState::Cold,
    );
    let staged_ctx = sample_run_context(
        MemoryStrategy::StagedResidency,
        MemoryStrategyParameters::default(),
        MemoryOptimizationAuthority::Estimated,
        24 * GIB,
        2 * GIB,
        2 * GIB,
        11 * GIB,
        MemoryCacheState::Cold,
    );
    let decode_ctx = sample_run_context(
        MemoryStrategy::BoundedDecode,
        decode_params,
        MemoryOptimizationAuthority::Estimated,
        24 * GIB,
        2 * GIB,
        2 * GIB,
        8 * GIB,
        MemoryCacheState::Cold,
    );
    let equivalents = vec![
        CandleEquivalentCandidate {
            strategy: MemoryStrategy::StagedResidency,
            parameters: MemoryStrategyParameters::default(),
            generation_memory: Some(staged_mem),
            context: Some(staged_ctx),
            predicted_peak_gb: 11.0,
            admitted_peak_bytes: 11 * GIB,
            evidence_basis: EvidenceBasis::AnchorDerived,
            peak_includes_reserve: true,
            use_sequential: true,
        },
        CandleEquivalentCandidate {
            strategy: MemoryStrategy::BoundedDecode,
            parameters: decode_params,
            generation_memory: Some(decode_mem),
            context: Some(decode_ctx),
            predicted_peak_gb: 8.0,
            admitted_peak_bytes: 8 * GIB,
            evidence_basis: EvidenceBasis::AnchorDerived,
            peak_includes_reserve: false,
            use_sequential: true,
        },
    ];

    // Plan sees 24 GiB total, 22 GiB free -> admits Resident (16 GiB pad-carrying).
    let plan_raw = crate::fit_gate::VramBudget {
        free_gb: 22.0,
        total_gb: 24.0,
    };
    let plan_exec = admit_candle_image_plan(&CandleImageAdmissionParams {
        engine_id: "flux1_dev",
        tier: "q4",
        use_sequential: false,
        generation_memory: None,
        context: Some(&resident_ctx),
        predicted_peak_gb: Some(16.0),
        admitted_peak_bytes: Some(16 * GIB),
        peak_includes_reserve: true,
        raw_budget: Some(plan_raw),
        credited_budget: Some(plan_raw),
        reclaimable_gb: 0.0,
        reserve_gb: 1.5,
        cache_state: MemoryCacheState::Cold,
        exact_replay: None,
        equivalent_candidates: &equivalents,
    })
    .expect("Plan admits Resident");
    assert_eq!(plan_exec.admitted_plan.strategy, MemoryStrategy::Resident);

    // Case 1: Cold load allocates 10 GiB weights, NO external tightening -> live free = 12 GiB.
    // Crediting owned 10 GiB restores 22 GiB effective -> Run preserves Resident verbatim.
    let steady_budget = resolve_candle_run_vram_budget(
        Some(crate::fit_gate::VramBudget {
            free_gb: 12.0,
            total_gb: 24.0,
        }),
        MemoryCacheState::Cold,
        10 * GIB,
        None,
        0.0,
        1.5,
    );
    assert_eq!(steady_budget.credited_budget.unwrap().free_gb, 22.0);
    let steady_run = admit_candle_image_run(
        &plan_exec.admitted_plan,
        &CandleImageAdmissionParams {
            engine_id: "flux1_dev",
            tier: "q4",
            use_sequential: false,
            generation_memory: None,
            context: Some(&resident_ctx),
            predicted_peak_gb: Some(16.0),
            admitted_peak_bytes: Some(16 * GIB),
            peak_includes_reserve: true,
            raw_budget: steady_budget.raw_budget,
            credited_budget: steady_budget.credited_budget,
            reclaimable_gb: steady_budget.reclaimable_gb,
            reserve_gb: steady_budget.reserve_gb,
            cache_state: MemoryCacheState::Cold,
            exact_replay: None,
            equivalent_candidates: &equivalents,
        },
    )
    .expect("steady Cold Run preserves Resident");
    assert_eq!(
        steady_run.admitted_plan.plan_digest,
        plan_exec.admitted_plan.plan_digest
    );
    assert!(!steady_run.admitted_plan.reselected_at_run);
    assert_eq!(steady_run.generation_memory, None);

    // Case 2: External process allocates 10 GiB between Plan and Run -> live free = 2 GiB.
    // Cold Run credits only our 10 GiB loaded weights -> credited free = 12 GiB (< 16 GiB Resident,
    // >= 11 GiB StagedResidency). Fresh Run must reselect StagedResidency and synchronize
    // generation_memory + MemoryRunContext + use_sequential!
    let tightened_budget = resolve_candle_run_vram_budget(
        Some(crate::fit_gate::VramBudget {
            free_gb: 2.0,
            total_gb: 24.0,
        }),
        MemoryCacheState::Cold,
        10 * GIB,
        None,
        16.0, // Cold Run MUST NOT credit unallocated note_loaded_peak high-water!
        1.5,
    );
    assert_eq!(tightened_budget.credited_budget.unwrap().free_gb, 12.0);
    let tightened_run = admit_candle_image_run(
        &plan_exec.admitted_plan,
        &CandleImageAdmissionParams {
            engine_id: "flux1_dev",
            tier: "q4",
            use_sequential: false,
            generation_memory: None,
            context: Some(&resident_ctx),
            predicted_peak_gb: Some(16.0),
            admitted_peak_bytes: Some(16 * GIB),
            peak_includes_reserve: true,
            raw_budget: tightened_budget.raw_budget,
            credited_budget: tightened_budget.credited_budget,
            reclaimable_gb: tightened_budget.reclaimable_gb,
            reserve_gb: tightened_budget.reserve_gb,
            cache_state: MemoryCacheState::Cold,
            exact_replay: None,
            equivalent_candidates: &equivalents,
        },
    )
    .expect("tightened fresh Run must reselect equivalent StagedResidency");
    assert_eq!(
        tightened_run.admitted_plan.strategy,
        MemoryStrategy::StagedResidency
    );
    assert!(tightened_run.admitted_plan.reselected_at_run);
    assert_eq!(tightened_run.generation_memory, Some(staged_mem));
    assert!(tightened_run.use_sequential);
    assert_eq!(
        tightened_run.context.as_ref().map(|c| c.selection.strategy),
        Some(MemoryStrategy::StagedResidency)
    );

    // Case 3: Tighter still -> credited free = 10.0 GiB (< 11 GiB Staged, >= 8.0 + 1.5 = 9.5 GiB
    // non-pad-carrying BoundedDecode). Must reselect BoundedDecode and sync tile knobs!
    let decode_budget = resolve_candle_run_vram_budget(
        Some(crate::fit_gate::VramBudget {
            free_gb: 0.0,
            total_gb: 24.0,
        }),
        MemoryCacheState::Cold,
        10 * GIB,
        None,
        0.0,
        1.5,
    );
    assert_eq!(decode_budget.credited_budget.unwrap().free_gb, 10.0);
    let decode_run = admit_candle_image_run(
        &plan_exec.admitted_plan,
        &CandleImageAdmissionParams {
            engine_id: "flux1_dev",
            tier: "q4",
            use_sequential: false,
            generation_memory: None,
            context: Some(&resident_ctx),
            predicted_peak_gb: Some(16.0),
            admitted_peak_bytes: Some(16 * GIB),
            peak_includes_reserve: true,
            raw_budget: decode_budget.raw_budget,
            credited_budget: decode_budget.credited_budget,
            reclaimable_gb: decode_budget.reclaimable_gb,
            reserve_gb: decode_budget.reserve_gb,
            cache_state: MemoryCacheState::Cold,
            exact_replay: None,
            equivalent_candidates: &equivalents,
        },
    )
    .expect("tighter fresh Run must reselect non-pad-carrying BoundedDecode");
    assert_eq!(
        decode_run.admitted_plan.strategy,
        MemoryStrategy::BoundedDecode
    );
    assert!(decode_run.admitted_plan.reselected_at_run);
    assert_eq!(decode_run.generation_memory, Some(decode_mem));
    assert_eq!(
        decode_run
            .context
            .as_ref()
            .map(|c| (c.selection.strategy, c.selection.parameters)),
        Some((MemoryStrategy::BoundedDecode, decode_params))
    );

    // Case 4: Exact replay pinned to non-default "bounded_decode" on spacious 22 GiB host MUST
    // admit BoundedDecode and synchronize execution controls (OPT-6).
    let pinned_decode = ExactReplayPin::for_strategy(MemoryStrategy::BoundedDecode);
    let pinned_plan = admit_candle_image_plan(&CandleImageAdmissionParams {
        engine_id: "flux1_dev",
        tier: "q4",
        use_sequential: false,
        generation_memory: None,
        context: Some(&resident_ctx),
        predicted_peak_gb: Some(16.0),
        admitted_peak_bytes: Some(16 * GIB),
        peak_includes_reserve: true,
        raw_budget: Some(plan_raw),
        credited_budget: Some(plan_raw),
        reclaimable_gb: 0.0,
        reserve_gb: 1.5,
        cache_state: MemoryCacheState::Cold,
        exact_replay: Some(&pinned_decode),
        equivalent_candidates: &equivalents,
    })
    .expect("exact replay pinned to valid non-default BoundedDecode must admit");
    assert_eq!(
        pinned_plan.admitted_plan.strategy,
        MemoryStrategy::BoundedDecode
    );
    assert_eq!(pinned_plan.generation_memory, Some(decode_mem));
    assert!(pinned_plan.use_sequential);

    // Case 5: Exact replay pinned to "resident" under tightening MUST refuse fail-closed with
    // WorkerError::ReplayUnavailable instead of silently switching to StagedResidency.
    let pinned_resident = ExactReplayPin::for_strategy(MemoryStrategy::Resident);
    let replay_err = admit_candle_image_run(
        &plan_exec.admitted_plan,
        &CandleImageAdmissionParams {
            engine_id: "flux1_dev",
            tier: "q4",
            use_sequential: false,
            generation_memory: None,
            context: Some(&resident_ctx),
            predicted_peak_gb: Some(16.0),
            admitted_peak_bytes: Some(16 * GIB),
            peak_includes_reserve: true,
            raw_budget: tightened_budget.raw_budget,
            credited_budget: tightened_budget.credited_budget,
            reclaimable_gb: tightened_budget.reclaimable_gb,
            reserve_gb: tightened_budget.reserve_gb,
            cache_state: MemoryCacheState::Cold,
            exact_replay: Some(&pinned_resident),
            equivalent_candidates: &equivalents,
        },
    )
    .expect_err("pinned Resident must refuse under tightened live Run VRAM");
    assert_replay_unavailable_rung(replay_err);

    // Case 6: Warm Run credits cudarc's prior reclaimable pool, and probe-unavailable admits
    // fail-open per ADM-7 / ADM-8.
    let warm_budget = resolve_candle_run_vram_budget(
        Some(crate::fit_gate::VramBudget {
            free_gb: 6.0,
            total_gb: 24.0,
        }),
        MemoryCacheState::Warm,
        10 * GIB,
        None,
        16.0,
        1.5,
    );
    assert_eq!(warm_budget.credited_budget.unwrap().free_gb, 22.0);
    let unavailable =
        resolve_candle_run_vram_budget(None, MemoryCacheState::Warm, 10 * GIB, None, 16.0, 1.5);
    assert_eq!(unavailable.raw_budget, None);
    assert_eq!(unavailable.credited_budget, None);
}

#[test]
fn candle_image_plan_and_run_handle_measured_vram_and_probe_unavailable_per_posture() {
    let input = sample_image_input("candle", BudgetDomain::DeviceVram, 14 * GIB, Some(9 * GIB));

    let budget = SnapshotBackendBudget::plan_then_run(
        "candle",
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, 24 * GIB, 0, 0, 2 * GIB),
            MemoryCacheState::Cold,
        )),
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(
                BudgetDomain::DeviceVram,
                24 * GIB,
                10 * GIB,
                10 * GIB,
                2 * GIB,
            ),
            MemoryCacheState::Warm,
        )),
        10 * GIB,
        MarginPolicy::ZERO,
    );
    let plan = admit_image_plan(&input, &budget).expect("Candle Plan admits Resident");
    let run = admit_image_run(&plan, &input, &budget).expect("Candle Run preserves Plan");
    assert_eq!(run.plan_digest, plan.plan_digest);
    assert_eq!(run.binding_domain, BudgetDomain::DeviceVram);

    // Probe unavailable (ADM-8): ordinary Candle route admits fail-open, preserving ADM-7.
    let unavailable_budget = SnapshotBackendBudget::single(
        "candle",
        Err(BudgetUnavailable::new(
            BudgetDomain::DeviceVram,
            "vram_probe_unavailable",
            "no nvidia-smi on host",
        )),
        0,
        MarginPolicy::ZERO,
    );
    let plan_open = admit_image_plan(&input, &unavailable_budget)
        .expect("ordinary Candle route admits on BudgetUnavailable");
    assert!(plan_open.unpriced_legacy_admitted);
    let run_open = admit_image_run(&plan_open, &input, &unavailable_budget)
        .expect("ordinary Candle Run admits on BudgetUnavailable");
    assert!(run_open.unpriced_legacy_admitted);

    // Strict route refuses with probe-unavailable message (not memory refusal).
    let mut strict_input = input;
    strict_input.failure_policy = RouteFailurePolicy::fail_closed_new_recipe();
    let err = admit_image_plan(&strict_input, &unavailable_budget)
        .expect_err("strict route refuses on BudgetUnavailable");
    assert!(
        err.to_string().contains("budget probe is unavailable"),
        "{err}"
    );
}

#[test]
fn mlx_real_evaluation_seam_reselects_equivalent_at_run_syncs_execution_and_honors_exact_replay() {
    let resident_mem = GenerationMemory::default();
    let staged_mem = GenerationMemory {
        stage_residency: true,
        ..Default::default()
    };
    let decode_params = MemoryStrategyParameters {
        stage_residency: Some(true),
        decode_tile_edge: Some(512),
        decode_overlap: Some(64),
        ..Default::default()
    };
    let decode_mem = GenerationMemory {
        stage_residency: true,
        tile_vae_decode: true,
        decode_tile_edge: Some(512),
        decode_overlap: Some(64),
        ..Default::default()
    };

    let make_eval = |cache_state: MemoryCacheState, committed_bytes: u64| {
        crate::mlx_fit_gate::MlxRequestEvaluation {
            memory: resident_mem,
            admitted_peak_bytes: 14 * GIB,
            prefix_kv_cache: None,
            process_limit_bytes: Some(28 * GIB),
            decode_quality_decisions: Vec::new(),
            equivalent_candidates: vec![
                crate::mlx_fit_gate::MlxAdmissibleRungCandidate {
                    selection: MemorySelection {
                        strategy: MemoryStrategy::StagedResidency,
                        parameters: MemoryStrategyParameters::default(),
                        tier: sample_tier(),
                    },
                    memory: staged_mem,
                    predicted_peak_bytes: 9 * GIB,
                    admitted_peak_bytes: 9 * GIB,
                    optimization_authority: MemoryOptimizationAuthority::Estimated,
                    calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
                    calibration_fingerprint: "sw-7052-fixture".to_owned(),
                    evidence_revision: "sw-7052-staged".to_owned(),
                    process_limit_bytes: Some(26 * GIB),
                    reserved_headroom_bytes: 4 * GIB,
                },
                crate::mlx_fit_gate::MlxAdmissibleRungCandidate {
                    selection: MemorySelection {
                        strategy: MemoryStrategy::BoundedDecode,
                        parameters: decode_params,
                        tier: sample_tier(),
                    },
                    memory: decode_mem,
                    predicted_peak_bytes: 7 * GIB,
                    admitted_peak_bytes: 7 * GIB,
                    optimization_authority: MemoryOptimizationAuthority::Calibrated,
                    calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
                    calibration_fingerprint: "sw-7052-fixture".to_owned(),
                    evidence_revision: "sw-7052-decode".to_owned(),
                    process_limit_bytes: Some(24 * GIB),
                    reserved_headroom_bytes: 4 * GIB,
                },
            ],
            context: sample_run_context(
                MemoryStrategy::Resident,
                MemoryStrategyParameters::default(),
                MemoryOptimizationAuthority::Calibrated,
                32 * GIB,
                committed_bytes,
                4 * GIB,
                14 * GIB,
                cache_state,
            ),
        }
    };

    // Plan admits Resident (14 GiB <= 28 GiB effective).
    let plan_eval = make_eval(MemoryCacheState::Cold, 0);
    let plan_admitted = admit_mlx_image_plan("flux1_dev", "q4", &plan_eval, None)
        .expect("MLX Plan admission must succeed");
    assert_eq!(plan_admitted.phase, AdmissionPhase::Plan);
    assert_eq!(plan_admitted.strategy, MemoryStrategy::Resident);
    assert_eq!(plan_admitted.priced_peak_bytes, 14 * GIB);

    // Steady warm Run (2 GiB committed -> 26 GiB effective) keeps exact Plan-admitted Resident.
    let steady_run = admit_mlx_image_run(
        &plan_admitted,
        "flux1_dev",
        "q4",
        make_eval(MemoryCacheState::Warm, 2 * GIB),
        MemoryCacheState::Warm,
        None,
    )
    .expect("steady MLX Run preserves Resident");
    assert_eq!(
        steady_run.admitted_plan.plan_digest,
        plan_admitted.plan_digest
    );
    assert!(!steady_run.admitted_plan.reselected_at_run);
    assert_eq!(steady_run.evaluation.memory, resident_mem);

    // Tightened Run (18 GiB committed -> 10 GiB effective, < 14 GiB Resident, >= 9 GiB Staged):
    // fresh Run MUST reselect StagedResidency and synchronize memory + context + process_limit!
    let tightened_run = admit_mlx_image_run(
        &plan_admitted,
        "flux1_dev",
        "q4",
        make_eval(MemoryCacheState::Warm, 18 * GIB),
        MemoryCacheState::Warm,
        None,
    )
    .expect("tightened fresh MLX Run must reselect StagedResidency");
    assert_eq!(
        tightened_run.admitted_plan.strategy,
        MemoryStrategy::StagedResidency
    );
    assert!(tightened_run.admitted_plan.reselected_at_run);
    assert_eq!(tightened_run.evaluation.memory, staged_mem);
    assert_eq!(
        tightened_run.evaluation.context.selection.strategy,
        MemoryStrategy::StagedResidency
    );
    assert_eq!(
        tightened_run.evaluation.context.predicted_peak_bytes,
        9 * GIB
    );
    assert_eq!(tightened_run.evaluation.process_limit_bytes, Some(26 * GIB));

    // OPT-6: exact replay pinned to valid non-default "bounded_decode" on spacious host MUST admit
    // BoundedDecode at Plan & Run and synchronize decode tile knobs onto evaluation!
    let pinned_decode = ExactReplayPin::for_strategy(MemoryStrategy::BoundedDecode);
    let pinned_plan = admit_mlx_image_plan("flux1_dev", "q4", &plan_eval, Some(&pinned_decode))
        .expect(
            "exact replay pinned to valid non-default BoundedDecode must admit on spacious host",
        );
    assert_eq!(pinned_plan.strategy, MemoryStrategy::BoundedDecode);

    let pinned_run = admit_mlx_image_run(
        &pinned_plan,
        "flux1_dev",
        "q4",
        make_eval(MemoryCacheState::Warm, 2 * GIB),
        MemoryCacheState::Warm,
        Some(&pinned_decode),
    )
    .expect("exact replay Run must keep pinned BoundedDecode");
    assert_eq!(
        pinned_run.admitted_plan.plan_digest,
        pinned_plan.plan_digest
    );
    assert!(!pinned_run.admitted_plan.reselected_at_run);
    assert_eq!(pinned_run.evaluation.memory, decode_mem);
    assert_eq!(
        pinned_run.evaluation.context.selection.strategy,
        MemoryStrategy::BoundedDecode
    );
    assert_eq!(
        pinned_run.evaluation.context.selection.parameters,
        decode_params
    );

    // OPT-6: exact replay pinned to unsupported rung fails closed with ReplayUnavailable.
    let unsupported_pin = ExactReplayPin::for_strategy(MemoryStrategy::BoundedAttention);
    let err = admit_mlx_image_plan("flux1_dev", "q4", &plan_eval, Some(&unsupported_pin))
        .expect_err("unsupported exact replay pin must refuse");
    assert_replay_unavailable_rung(err);
}

fn sample_estimate_evidence(
    backend: gen_core::MemoryBackend,
    strategy: MemoryStrategy,
    parameters: MemoryStrategyParameters,
    predicted_peak_bytes: u64,
) -> gen_core::MemoryEvidence {
    gen_core::MemoryEvidence {
        key: gen_core::MemoryEvidenceKey {
            model_family: "flux1_dev".to_owned(),
            resolved_route: "flux1_dev".to_owned(),
            backend,
            tier: sample_tier(),
            load_shape: LoadShape::DeferredMaterialization,
            mode: MemoryMode::TextToImage,
            reference_shape: gen_core::MemoryReferenceShape::None,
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
            engaged_composition: Vec::new(),
            parameters,
        },
        conformance: gen_core::MemoryConformanceState::Verified,
        dimensions: gen_core::MemoryEvidenceDimensions::VERIFIED,
        calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        calibration_fingerprint: "sw-7056-allowance-fixture".to_owned(),
        sceneworks_revision: "sw-7056-test".to_owned(),
        inference_revision: "sw-7056-test".to_owned(),
        harness_version: "sw-7056-test".to_owned(),
        predicted_peak_bytes,
        observed_peak_bytes: None,
        parity: gen_core::MemoryParityContract::Exact,
        parity_result: gen_core::MemoryParityResult::Passed,
    }
}

#[test]
fn candle_run_tightening_preserves_selector_allowance_for_estimate_backed_rungs() {
    // Regression test for PR #3608 Codex P2: when Run admission reselects an estimate-backed
    // Candle rung, it must price the shared selector's allowance-adjusted `admitted_peak_bytes`
    // (NOT the raw `predicted_peak_bytes` under `MarginPolicy::ZERO`).
    let staged_raw = 10 * GIB;
    let decode_raw = 8 * GIB;
    let decode_params = MemoryStrategyParameters {
        stage_residency: Some(true),
        decode_tile_edge: Some(512),
        decode_overlap: Some(64),
        ..Default::default()
    };
    let staged_evidence = sample_estimate_evidence(
        gen_core::MemoryBackend::Candle,
        MemoryStrategy::StagedResidency,
        MemoryStrategyParameters::default(),
        staged_raw,
    );
    let decode_evidence = sample_estimate_evidence(
        gen_core::MemoryBackend::Candle,
        MemoryStrategy::BoundedDecode,
        decode_params,
        decode_raw,
    );
    let staged_admitted = crate::memory_strategy::candidate_admitted_peak_bytes(
        gen_core::MemoryBackend::Candle,
        &crate::memory_strategy::Candidate {
            selection: MemorySelection {
                strategy: MemoryStrategy::StagedResidency,
                parameters: MemoryStrategyParameters::default(),
                tier: sample_tier(),
            },
            evidence: &staged_evidence,
            basis: crate::memory_strategy::CandidateBasis::EstimateAnchorDerived {
                lane: crate::memory_strategy::AnchorDerivationLane::Image,
            },
            unmodeled_activation_bytes: None,
        },
        0,
        0,
    );
    let decode_admitted = crate::memory_strategy::candidate_admitted_peak_bytes(
        gen_core::MemoryBackend::Candle,
        &crate::memory_strategy::Candidate {
            selection: MemorySelection {
                strategy: MemoryStrategy::BoundedDecode,
                parameters: decode_params,
                tier: sample_tier(),
            },
            evidence: &decode_evidence,
            basis: crate::memory_strategy::CandidateBasis::EstimateAnchorDerived {
                lane: crate::memory_strategy::AnchorDerivationLane::Image,
            },
            unmodeled_activation_bytes: None,
        },
        0,
        0,
    );
    // Anchor-derived Candle candidates carry the 2% recapture allowance (10 GiB -> 10.2 GiB).
    assert!(
        staged_admitted > staged_raw,
        "expected Candle anchor-derived allowance above raw peak: raw={staged_raw}, admitted={staged_admitted}"
    );
    assert!(
        decode_admitted > decode_raw,
        "expected Candle BoundedDecode allowance above raw peak: raw={decode_raw}, admitted={decode_admitted}"
    );

    let staged_mem = GenerationMemory {
        stage_residency: true,
        ..Default::default()
    };
    let decode_mem = GenerationMemory {
        stage_residency: true,
        tile_vae_decode: true,
        decode_tile_edge: Some(512),
        decode_overlap: Some(64),
        ..Default::default()
    };
    let resident_ctx = sample_run_context(
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        MemoryOptimizationAuthority::Calibrated,
        24 * GIB,
        2 * GIB,
        2 * GIB,
        16 * GIB,
        MemoryCacheState::Cold,
    );
    let staged_ctx = sample_run_context(
        MemoryStrategy::StagedResidency,
        MemoryStrategyParameters::default(),
        MemoryOptimizationAuthority::Estimated,
        24 * GIB,
        2 * GIB,
        2 * GIB,
        staged_raw,
        MemoryCacheState::Cold,
    );
    let decode_ctx = sample_run_context(
        MemoryStrategy::BoundedDecode,
        decode_params,
        MemoryOptimizationAuthority::Estimated,
        24 * GIB,
        2 * GIB,
        2 * GIB,
        decode_raw,
        MemoryCacheState::Cold,
    );
    let staged_candidate = CandleEquivalentCandidate {
        strategy: MemoryStrategy::StagedResidency,
        parameters: MemoryStrategyParameters::default(),
        generation_memory: Some(staged_mem),
        context: Some(staged_ctx.clone()),
        predicted_peak_gb: 10.0,
        admitted_peak_bytes: staged_admitted,
        evidence_basis: EvidenceBasis::AnchorDerived,
        peak_includes_reserve: false,
        use_sequential: true,
    };
    let decode_candidate = CandleEquivalentCandidate {
        strategy: MemoryStrategy::BoundedDecode,
        parameters: decode_params,
        generation_memory: Some(decode_mem),
        context: Some(decode_ctx),
        predicted_peak_gb: 8.0,
        admitted_peak_bytes: decode_admitted,
        evidence_basis: EvidenceBasis::AnchorDerived,
        peak_includes_reserve: false,
        use_sequential: true,
    };
    let equivalents = vec![staged_candidate.clone(), decode_candidate];

    // Plan admits Resident on a spacious 22 GiB free / 24 GiB total GPU.
    let plan_raw = crate::fit_gate::VramBudget {
        free_gb: 22.0,
        total_gb: 24.0,
    };
    let plan_exec = admit_candle_image_plan(&CandleImageAdmissionParams {
        engine_id: "flux1_dev",
        tier: "q4",
        use_sequential: false,
        generation_memory: None,
        context: Some(&resident_ctx),
        predicted_peak_gb: Some(16.0),
        admitted_peak_bytes: Some(16 * GIB),
        peak_includes_reserve: true,
        raw_budget: Some(plan_raw),
        credited_budget: Some(plan_raw),
        reclaimable_gb: 0.0,
        reserve_gb: 2.0,
        cache_state: MemoryCacheState::Cold,
        exact_replay: None,
        equivalent_candidates: &equivalents,
    })
    .expect("Plan admits Resident");
    assert_eq!(plan_exec.admitted_plan.strategy, MemoryStrategy::Resident);

    // Tighten Run available VRAM so reserve-free effective VRAM is strictly between raw (10.0 GiB)
    // and allowance-adjusted `staged_admitted` (10.2 GiB): 12.1 GiB free - 2.0 GiB reserve = 10.1 GiB.
    let midpoint_available_bytes = staged_raw + (staged_admitted - staged_raw) / 2;
    assert!(midpoint_available_bytes > staged_raw && midpoint_available_bytes < staged_admitted);
    let midpoint_available_gb = midpoint_available_bytes as f64 / crate::fit_gate::BYTES_PER_GIB;
    let tightened_vram = crate::fit_gate::VramBudget {
        free_gb: midpoint_available_gb + 2.0,
        total_gb: 24.0,
    };

    // Case 1: Run MUST NOT falsely admit StagedResidency (lacks its 2% uncertainty allowance)
    // and MUST instead reselect BoundedDecode (whose allowance-adjusted peak fits).
    let reselected = admit_candle_image_run(
        &plan_exec.admitted_plan,
        &CandleImageAdmissionParams {
            engine_id: "flux1_dev",
            tier: "q4",
            use_sequential: false,
            generation_memory: None,
            context: Some(&resident_ctx),
            predicted_peak_gb: Some(16.0),
            admitted_peak_bytes: Some(16 * GIB),
            peak_includes_reserve: true,
            raw_budget: Some(tightened_vram),
            credited_budget: Some(tightened_vram),
            reclaimable_gb: 0.0,
            reserve_gb: 2.0,
            cache_state: MemoryCacheState::Cold,
            exact_replay: None,
            equivalent_candidates: &equivalents,
        },
    )
    .expect("Run must skip under-margined StagedResidency and reselect BoundedDecode");
    assert_eq!(
        reselected.admitted_plan.strategy,
        MemoryStrategy::BoundedDecode
    );
    assert!(reselected.admitted_plan.reselected_at_run);
    assert_eq!(reselected.generation_memory, Some(decode_mem));
    assert_eq!(
        reselected.context.as_ref().map(|c| c.predicted_peak_bytes),
        Some(decode_raw)
    );
    assert_eq!(reselected.admitted_peak_bytes, Some(decode_admitted));

    // Case 2: With only StagedResidency as fallback at the same 10.1 GiB effective VRAM, Run MUST
    // refuse cleanly rather than admitting StagedResidency without its uncertainty allowance.
    let only_staged = [staged_candidate];
    let refused = admit_candle_image_run(
        &plan_exec.admitted_plan,
        &CandleImageAdmissionParams {
            engine_id: "flux1_dev",
            tier: "q4",
            use_sequential: false,
            generation_memory: None,
            context: Some(&resident_ctx),
            predicted_peak_gb: Some(16.0),
            admitted_peak_bytes: Some(16 * GIB),
            peak_includes_reserve: true,
            raw_budget: Some(tightened_vram),
            credited_budget: Some(tightened_vram),
            reclaimable_gb: 0.0,
            reserve_gb: 2.0,
            cache_state: MemoryCacheState::Cold,
            exact_replay: None,
            equivalent_candidates: &only_staged,
        },
    )
    .expect_err(
        "Run must refuse when only StagedResidency exists and available < admitted_peak_bytes",
    );
    assert!(
        refused.to_string().contains("refused at run admission"),
        "expected run admission refusal, got: {refused}"
    );

    // Case 3: When the primary Plan-admitted rung itself is estimate-backed (StagedResidency at
    // 10 GiB raw / 10.2 GiB admitted), tightening Run into the (10.0, 10.2) GiB band must NOT
    // retain StagedResidency and must reselect BoundedDecode.
    let primary_plan = admit_candle_image_plan(&CandleImageAdmissionParams {
        engine_id: "flux1_dev",
        tier: "q4",
        use_sequential: true,
        generation_memory: Some(staged_mem),
        context: Some(&staged_ctx),
        predicted_peak_gb: Some(10.0),
        admitted_peak_bytes: Some(staged_admitted),
        peak_includes_reserve: false,
        raw_budget: Some(plan_raw),
        credited_budget: Some(plan_raw),
        reclaimable_gb: 0.0,
        reserve_gb: 2.0,
        cache_state: MemoryCacheState::Cold,
        exact_replay: None,
        equivalent_candidates: &equivalents,
    })
    .expect("Plan admits estimate-backed StagedResidency on spacious GPU");
    assert_eq!(
        primary_plan.admitted_plan.strategy,
        MemoryStrategy::StagedResidency
    );
    let primary_tightened = admit_candle_image_run(
        &primary_plan.admitted_plan,
        &CandleImageAdmissionParams {
            engine_id: "flux1_dev",
            tier: "q4",
            use_sequential: true,
            generation_memory: Some(staged_mem),
            context: Some(&staged_ctx),
            predicted_peak_gb: Some(10.0),
            admitted_peak_bytes: Some(staged_admitted),
            peak_includes_reserve: false,
            raw_budget: Some(tightened_vram),
            credited_budget: Some(tightened_vram),
            reclaimable_gb: 0.0,
            reserve_gb: 2.0,
            cache_state: MemoryCacheState::Cold,
            exact_replay: None,
            equivalent_candidates: &equivalents,
        },
    )
    .expect("Run must reselect BoundedDecode when primary StagedResidency loses its allowance");
    assert_eq!(
        primary_tightened.admitted_plan.strategy,
        MemoryStrategy::BoundedDecode
    );
    assert!(primary_tightened.admitted_plan.reselected_at_run);
}

#[test]
fn mlx_run_tightening_preserves_selector_allowance_for_estimate_backed_rungs() {
    // Regression test for PR #3608 Codex P2: when MLX Run admission reselects an estimate-backed
    // rung, it must preserve the shared selector's allowance-adjusted `admitted_peak_bytes`
    // rather than repricing raw `predicted_peak_bytes` with `MarginPolicy::ZERO`.
    let staged_raw = 10 * GIB;
    let decode_raw = 8 * GIB;
    let decode_params = MemoryStrategyParameters {
        stage_residency: Some(true),
        decode_tile_edge: Some(512),
        decode_overlap: Some(64),
        ..Default::default()
    };
    let staged_evidence = sample_estimate_evidence(
        gen_core::MemoryBackend::Mlx,
        MemoryStrategy::StagedResidency,
        MemoryStrategyParameters::default(),
        staged_raw,
    );
    let decode_evidence = sample_estimate_evidence(
        gen_core::MemoryBackend::Mlx,
        MemoryStrategy::BoundedDecode,
        decode_params,
        decode_raw,
    );
    // EstimateFloor with a declared 4 GiB unmodeled activation slice (matching mlx_fit_gate's
    // synthesized floor allowance via `candidate_admitted_peak_bytes`).
    let staged_admitted = crate::memory_strategy::candidate_admitted_peak_bytes(
        gen_core::MemoryBackend::Mlx,
        &crate::memory_strategy::Candidate {
            selection: MemorySelection {
                strategy: MemoryStrategy::StagedResidency,
                parameters: MemoryStrategyParameters::default(),
                tier: sample_tier(),
            },
            evidence: &staged_evidence,
            basis: crate::memory_strategy::CandidateBasis::EstimateFloor,
            unmodeled_activation_bytes: Some(4 * GIB),
        },
        0,
        0,
    );
    let decode_admitted = crate::memory_strategy::candidate_admitted_peak_bytes(
        gen_core::MemoryBackend::Mlx,
        &crate::memory_strategy::Candidate {
            selection: MemorySelection {
                strategy: MemoryStrategy::BoundedDecode,
                parameters: decode_params,
                tier: sample_tier(),
            },
            evidence: &decode_evidence,
            basis: crate::memory_strategy::CandidateBasis::EstimateFloor,
            unmodeled_activation_bytes: Some(2 * GIB),
        },
        0,
        0,
    );
    assert!(
        staged_admitted > staged_raw,
        "expected MLX floor allowance above raw peak: raw={staged_raw}, admitted={staged_admitted}"
    );
    assert!(
        decode_admitted > decode_raw,
        "expected MLX BoundedDecode allowance above raw peak: raw={decode_raw}, admitted={decode_admitted}"
    );

    let resident_mem = GenerationMemory::default();
    let staged_mem = GenerationMemory {
        stage_residency: true,
        ..Default::default()
    };
    let decode_mem = GenerationMemory {
        stage_residency: true,
        tile_vae_decode: true,
        decode_tile_edge: Some(512),
        decode_overlap: Some(64),
        ..Default::default()
    };
    let staged_cand = crate::mlx_fit_gate::MlxAdmissibleRungCandidate {
        selection: MemorySelection {
            strategy: MemoryStrategy::StagedResidency,
            parameters: MemoryStrategyParameters::default(),
            tier: sample_tier(),
        },
        memory: staged_mem,
        predicted_peak_bytes: staged_raw,
        admitted_peak_bytes: staged_admitted,
        optimization_authority: MemoryOptimizationAuthority::Estimated,
        calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        calibration_fingerprint: "sw-7056-fixture".to_owned(),
        evidence_revision: "sw-7056-staged".to_owned(),
        process_limit_bytes: Some(28 * GIB),
        reserved_headroom_bytes: 4 * GIB,
    };
    let decode_cand = crate::mlx_fit_gate::MlxAdmissibleRungCandidate {
        selection: MemorySelection {
            strategy: MemoryStrategy::BoundedDecode,
            parameters: decode_params,
            tier: sample_tier(),
        },
        memory: decode_mem,
        predicted_peak_bytes: decode_raw,
        admitted_peak_bytes: decode_admitted,
        optimization_authority: MemoryOptimizationAuthority::Estimated,
        calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        calibration_fingerprint: "sw-7056-fixture".to_owned(),
        evidence_revision: "sw-7056-decode".to_owned(),
        process_limit_bytes: Some(28 * GIB),
        reserved_headroom_bytes: 4 * GIB,
    };

    let total_bytes = 32 * GIB;
    let reserve_bytes = 4 * GIB;
    let make_resident_eval =
        |committed_bytes: u64,
         equivalents: Vec<crate::mlx_fit_gate::MlxAdmissibleRungCandidate>| {
            crate::mlx_fit_gate::MlxRequestEvaluation {
                memory: resident_mem,
                admitted_peak_bytes: 14 * GIB,
                prefix_kv_cache: None,
                process_limit_bytes: Some(28 * GIB),
                decode_quality_decisions: Vec::new(),
                equivalent_candidates: equivalents,
                context: sample_run_context(
                    MemoryStrategy::Resident,
                    MemoryStrategyParameters::default(),
                    MemoryOptimizationAuthority::Calibrated,
                    total_bytes,
                    committed_bytes,
                    reserve_bytes,
                    14 * GIB,
                    MemoryCacheState::Warm,
                ),
            }
        };

    // Plan admits Resident (14 GiB <= 28 GiB effective).
    let plan_eval = make_resident_eval(0, vec![staged_cand.clone(), decode_cand.clone()]);
    let plan_admitted = admit_mlx_image_plan("flux1_dev", "q4", &plan_eval, None)
        .expect("MLX Plan admits Resident");
    assert_eq!(plan_admitted.strategy, MemoryStrategy::Resident);

    // Tighten Run effective unified memory strictly between `staged_raw` and `staged_admitted`.
    let midpoint_effective = staged_raw + (staged_admitted - staged_raw) / 2;
    assert!(midpoint_effective > staged_raw && midpoint_effective < staged_admitted);
    let tightened_committed = total_bytes - reserve_bytes - midpoint_effective;

    // Case 1: Run MUST skip StagedResidency (lacking its allowance) and reselect BoundedDecode.
    let reselected = admit_mlx_image_run(
        &plan_admitted,
        "flux1_dev",
        "q4",
        make_resident_eval(
            tightened_committed,
            vec![staged_cand.clone(), decode_cand.clone()],
        ),
        MemoryCacheState::Warm,
        None,
    )
    .expect("MLX Run must skip under-margined StagedResidency and reselect BoundedDecode");
    assert_eq!(
        reselected.admitted_plan.strategy,
        MemoryStrategy::BoundedDecode
    );
    assert!(reselected.admitted_plan.reselected_at_run);
    assert_eq!(reselected.evaluation.memory, decode_mem);
    assert_eq!(
        reselected.evaluation.context.predicted_peak_bytes,
        decode_raw
    );
    assert_eq!(reselected.evaluation.admitted_peak_bytes, decode_admitted);

    // Case 2: With only StagedResidency available at `midpoint_effective`, Run MUST refuse cleanly.
    let refused = admit_mlx_image_run(
        &plan_admitted,
        "flux1_dev",
        "q4",
        make_resident_eval(tightened_committed, vec![staged_cand]),
        MemoryCacheState::Warm,
        None,
    )
    .expect_err(
        "MLX Run must refuse when only StagedResidency exists and available < admitted_peak_bytes",
    );
    assert!(
        refused.to_string().contains("refused at run admission"),
        "expected MLX run admission refusal, got: {refused}"
    );

    // Case 3: When the primary Plan-admitted rung itself is estimate-backed (StagedResidency),
    // tightening Run into `(staged_raw, staged_admitted)` must NOT retain StagedResidency and
    // must reselect BoundedDecode.
    let make_staged_primary = |committed_bytes: u64| crate::mlx_fit_gate::MlxRequestEvaluation {
        memory: staged_mem,
        admitted_peak_bytes: staged_admitted,
        prefix_kv_cache: None,
        process_limit_bytes: Some(28 * GIB),
        decode_quality_decisions: Vec::new(),
        equivalent_candidates: vec![decode_cand.clone()],
        context: sample_run_context(
            MemoryStrategy::StagedResidency,
            MemoryStrategyParameters::default(),
            MemoryOptimizationAuthority::Estimated,
            total_bytes,
            committed_bytes,
            reserve_bytes,
            staged_raw,
            MemoryCacheState::Warm,
        ),
    };
    let primary_plan = admit_mlx_image_plan("flux1_dev", "q4", &make_staged_primary(0), None)
        .expect("MLX Plan admits estimate-backed StagedResidency on spacious Mac");
    assert_eq!(primary_plan.strategy, MemoryStrategy::StagedResidency);
    assert_eq!(primary_plan.priced_peak_bytes, staged_admitted);

    let primary_tightened = admit_mlx_image_run(
        &primary_plan,
        "flux1_dev",
        "q4",
        make_staged_primary(tightened_committed),
        MemoryCacheState::Warm,
        None,
    )
    .expect("MLX Run must reselect BoundedDecode when primary StagedResidency loses its allowance");
    assert_eq!(
        primary_tightened.admitted_plan.strategy,
        MemoryStrategy::BoundedDecode
    );
    assert!(primary_tightened.admitted_plan.reselected_at_run);
    assert_eq!(
        primary_tightened.evaluation.admitted_peak_bytes,
        decode_admitted
    );
}

#[test]
fn real_mlx_and_candle_image_streams_wire_plan_run_live_reprobe_sync_and_post_admit_peak() {
    let mlx_src = include_str!("../image_jobs/mlx.rs");
    let mlx_plan = mlx_src
        .find("admit_mlx_image_plan_with_minimum(")
        .expect("MLX image stream must run Plan admission before load");
    let mlx_cache = mlx_src
        .find("start_cached_gen_stream_with_request_state_using_prepared(")
        .expect("MLX image stream cache entry");
    let mlx_run = mlx_src
        .find("admit_mlx_image_run_with_minimum(")
        .expect("MLX image stream must run Run admission inside cache closure");
    let mlx_stamp = mlx_src
        .find("stamp_memory_decision(")
        .expect("MLX image stream must stamp canonical memoryStrategy receipt");
    assert!(
        mlx_plan < mlx_cache && mlx_cache < mlx_run && mlx_run < mlx_stamp,
        "MLX image stream must order Plan -> load/cache -> Run -> stamp_memory_decision"
    );
    assert!(
        mlx_src.contains("WorkerError::ReplayUnavailable("),
        "MLX preflight rejection under exact_replay_pin must fail closed with ReplayUnavailable"
    );

    let candle_src = include_str!("../image_jobs/candle.rs");
    let candle_plan = candle_src
        .find("admit_candle_image_plan_passes_with_minimum(")
        .expect("Candle image stream must run Plan admission for refinement and independent first pass before load");
    let candle_w4a8 = candle_src
        .find("refuse_w4a8_block_streaming(")
        .expect("Candle image stream W4A8 check");
    assert!(
        !candle_src.contains("note_loaded_peak("),
        "SW-7060 / LANE-3: image_jobs/candle.rs must delegate residency recording to generator_cache"
    );
    let candle_cache = candle_src
        .find("start_cached_gen_stream_with_request_state_using_prepared(")
        .expect("Candle image stream cache entry");
    let candle_live_probe = candle_src[candle_cache..]
        .find("probe_candle_vram_fresh_blocking(")
        .map(|offset| candle_cache + offset)
        .expect("Candle Run must re-probe live VRAM inside cache closure via admission::budget");
    let candle_run = candle_src
        .find("admit_candle_image_run_passes_with_minimum(")
        .expect("Candle image stream must run Run admission for both refinement and independent first pass inside cache closure");
    let candle_sync = candle_src[candle_run..]
        .find("generation_memory = admitted_run.generation_memory;")
        .map(|offset| candle_run + offset)
        .expect("Candle Run must synchronize refinement generation_memory from admitted_run");
    let candle_first_pass_sync = candle_src[candle_sync..]
        .find("hires_first_pass_generation_memory = first_pass_run.generation_memory;")
        .map(|offset| candle_sync + offset)
        .expect(
            "Candle Run must synchronize hires_first_pass_generation_memory from first_pass_run",
        );
    let candle_first_pass_ctx_sync = candle_src[candle_first_pass_sync..]
        .find("hires_first_pass_memory_context = first_pass_run.context;")
        .map(|offset| candle_first_pass_sync + offset)
        .expect("Candle Run must synchronize hires_first_pass_memory_context from first_pass_run");
    let candle_stamp = candle_src
        .find("stamp_memory_decision(")
        .expect("Candle image stream must stamp canonical memoryStrategy receipt");
    assert!(
        candle_plan < candle_w4a8
            && candle_w4a8 < candle_cache
            && candle_cache < candle_live_probe
            && candle_live_probe < candle_run
            && candle_run < candle_sync
            && candle_sync < candle_first_pass_sync
            && candle_first_pass_sync < candle_first_pass_ctx_sync
            && candle_first_pass_ctx_sync < candle_stamp,
        "Candle stream must order Plan -> w4a8 check -> cache -> live probe -> Run -> sync (both passes) -> stamp"
    );
}

#[test]
fn candle_hires_run_tightening_revalidates_and_syncs_both_passes() {
    // Regression test for PR #3608 Codex Round 2 P1: for Candle Hires.fix requests with an
    // independently priced first pass (Ideogram, SANA, SDXL), Plan-to-Run tightening must
    // revalidate BOTH the refinement pass and the first pass via `admit_candle_image_run_passes`
    // and synchronize both execution payloads (or refuse cleanly if the base pass has no fitting
    // rung even when the refinement pass reselects a cheaper rung).
    let staged_mem = GenerationMemory {
        stage_residency: true,
        ..Default::default()
    };
    let decode_params = MemoryStrategyParameters {
        stage_residency: Some(true),
        decode_tile_edge: Some(512),
        decode_overlap: Some(64),
        ..Default::default()
    };
    let decode_mem = GenerationMemory {
        stage_residency: true,
        tile_vae_decode: true,
        decode_tile_edge: Some(512),
        decode_overlap: Some(64),
        ..Default::default()
    };

    // Refinement pass: Resident (18 GiB) with BoundedDecode equivalent (9 GiB, pad-carrying).
    let refine_resident_ctx = sample_run_context(
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        MemoryOptimizationAuthority::Calibrated,
        24 * GIB,
        2 * GIB,
        2 * GIB,
        18 * GIB,
        MemoryCacheState::Cold,
    );
    let refine_decode_ctx = sample_run_context(
        MemoryStrategy::BoundedDecode,
        decode_params,
        MemoryOptimizationAuthority::Estimated,
        24 * GIB,
        2 * GIB,
        2 * GIB,
        9 * GIB,
        MemoryCacheState::Cold,
    );
    let refine_equivalents = vec![CandleEquivalentCandidate {
        strategy: MemoryStrategy::BoundedDecode,
        parameters: decode_params,
        generation_memory: Some(decode_mem),
        context: Some(refine_decode_ctx),
        predicted_peak_gb: 9.0,
        admitted_peak_bytes: 9 * GIB,
        evidence_basis: EvidenceBasis::AnchorDerived,
        peak_includes_reserve: true,
        use_sequential: true,
    }];

    // Base pass: Resident (14 GiB) with StagedResidency equivalent (10 GiB, pad-carrying).
    let base_resident_ctx = sample_run_context(
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        MemoryOptimizationAuthority::Calibrated,
        24 * GIB,
        2 * GIB,
        2 * GIB,
        14 * GIB,
        MemoryCacheState::Cold,
    );
    let base_staged_ctx = sample_run_context(
        MemoryStrategy::StagedResidency,
        MemoryStrategyParameters::default(),
        MemoryOptimizationAuthority::Estimated,
        24 * GIB,
        2 * GIB,
        2 * GIB,
        10 * GIB,
        MemoryCacheState::Cold,
    );
    let base_equivalents_fitting = vec![CandleEquivalentCandidate {
        strategy: MemoryStrategy::StagedResidency,
        parameters: MemoryStrategyParameters::default(),
        generation_memory: Some(staged_mem),
        context: Some(base_staged_ctx),
        predicted_peak_gb: 10.0,
        admitted_peak_bytes: 10 * GIB,
        evidence_basis: EvidenceBasis::AnchorDerived,
        peak_includes_reserve: true,
        use_sequential: true,
    }];
    let base_equivalents_over_budget = vec![CandleEquivalentCandidate {
        strategy: MemoryStrategy::StagedResidency,
        parameters: MemoryStrategyParameters::default(),
        generation_memory: Some(staged_mem),
        context: None,
        predicted_peak_gb: 12.0,
        admitted_peak_bytes: 12 * GIB,
        evidence_basis: EvidenceBasis::AnchorDerived,
        peak_includes_reserve: true,
        use_sequential: true,
    }];

    // Plan phase sees 22 GiB free / 24 GiB total: both Resident passes (18 GiB & 14 GiB) fit.
    let plan_raw = crate::fit_gate::VramBudget {
        free_gb: 22.0,
        total_gb: 24.0,
    };
    let refine_plan_params = CandleImageAdmissionParams {
        engine_id: "sdxl",
        tier: "q4",
        use_sequential: false,
        generation_memory: None,
        context: Some(&refine_resident_ctx),
        predicted_peak_gb: Some(18.0),
        admitted_peak_bytes: Some(18 * GIB),
        peak_includes_reserve: true,
        raw_budget: Some(plan_raw),
        credited_budget: Some(plan_raw),
        reclaimable_gb: 0.0,
        reserve_gb: 1.5,
        cache_state: MemoryCacheState::Cold,
        exact_replay: None,
        equivalent_candidates: &refine_equivalents,
    };
    let base_plan_params = CandleImageAdmissionParams {
        engine_id: "sdxl",
        tier: "q4",
        use_sequential: false,
        generation_memory: None,
        context: Some(&base_resident_ctx),
        predicted_peak_gb: Some(14.0),
        admitted_peak_bytes: Some(14 * GIB),
        peak_includes_reserve: true,
        raw_budget: Some(plan_raw),
        credited_budget: Some(plan_raw),
        reclaimable_gb: 0.0,
        reserve_gb: 1.5,
        cache_state: MemoryCacheState::Cold,
        exact_replay: None,
        equivalent_candidates: &base_equivalents_fitting,
    };
    let plan_passes = admit_candle_image_plan_passes(&refine_plan_params, Some(&base_plan_params))
        .expect("Plan admits both Resident refinement and Resident base pass");
    assert_eq!(
        plan_passes.refinement.admitted_plan.strategy,
        MemoryStrategy::Resident
    );
    let base_plan = plan_passes
        .first_pass
        .as_ref()
        .expect("first pass must be admitted at Plan");
    assert_eq!(base_plan.admitted_plan.strategy, MemoryStrategy::Resident);

    // Run phase tightens live credited VRAM to 11 GiB:
    // - Refinement Resident (18 GiB) fails -> reselects BoundedDecode (9 GiB, fits).
    // - Original base Resident (14 GiB) ALSO exceeds 11 GiB!
    let tightened_budget = resolve_candle_run_vram_budget(
        Some(crate::fit_gate::VramBudget {
            free_gb: 3.0,
            total_gb: 24.0,
        }),
        MemoryCacheState::Cold,
        8 * GIB,
        None,
        0.0,
        1.5,
    );
    assert_eq!(tightened_budget.credited_budget.unwrap().free_gb, 11.0);

    let refine_run_params = CandleImageAdmissionParams {
        engine_id: "sdxl",
        tier: "q4",
        use_sequential: false,
        generation_memory: None,
        context: Some(&refine_resident_ctx),
        predicted_peak_gb: Some(18.0),
        admitted_peak_bytes: Some(18 * GIB),
        peak_includes_reserve: true,
        raw_budget: tightened_budget.raw_budget,
        credited_budget: tightened_budget.credited_budget,
        reclaimable_gb: tightened_budget.reclaimable_gb,
        reserve_gb: tightened_budget.reserve_gb,
        cache_state: MemoryCacheState::Cold,
        exact_replay: None,
        equivalent_candidates: &refine_equivalents,
    };

    // Case 1: Base pass reselects fitting StagedResidency (10 GiB <= 11 GiB) and BOTH execution
    // payloads (`generation_memory` + `MemoryRunContext`) are synchronized.
    let base_run_params_fitting = CandleImageAdmissionParams {
        engine_id: "sdxl",
        tier: "q4",
        use_sequential: false,
        generation_memory: None,
        context: Some(&base_resident_ctx),
        predicted_peak_gb: Some(14.0),
        admitted_peak_bytes: Some(14 * GIB),
        peak_includes_reserve: true,
        raw_budget: tightened_budget.raw_budget,
        credited_budget: tightened_budget.credited_budget,
        reclaimable_gb: tightened_budget.reclaimable_gb,
        reserve_gb: tightened_budget.reserve_gb,
        cache_state: MemoryCacheState::Cold,
        exact_replay: None,
        equivalent_candidates: &base_equivalents_fitting,
    };
    let run_passes = admit_candle_image_run_passes(
        &plan_passes.refinement.admitted_plan,
        &refine_run_params,
        Some((&base_plan.admitted_plan, &base_run_params_fitting)),
    )
    .expect("Run must reselect fitting rungs for both refinement and base passes");
    assert_eq!(
        run_passes.refinement.admitted_plan.strategy,
        MemoryStrategy::BoundedDecode
    );
    assert!(run_passes.refinement.admitted_plan.reselected_at_run);
    assert_eq!(run_passes.refinement.generation_memory, Some(decode_mem));
    assert_eq!(
        run_passes
            .refinement
            .context
            .as_ref()
            .map(|c| (c.selection.strategy, c.selection.parameters)),
        Some((MemoryStrategy::BoundedDecode, decode_params))
    );
    let run_first_pass = run_passes
        .first_pass
        .expect("Run must return synchronized first pass payload");
    assert_eq!(
        run_first_pass.admitted_plan.strategy,
        MemoryStrategy::StagedResidency
    );
    assert!(run_first_pass.admitted_plan.reselected_at_run);
    assert_eq!(run_first_pass.generation_memory, Some(staged_mem));
    assert_eq!(
        run_first_pass
            .context
            .as_ref()
            .map(|c| c.selection.strategy),
        Some(MemoryStrategy::StagedResidency)
    );

    // Case 2: Refinement pass still fits BoundedDecode (9 GiB <= 11 GiB), but base pass has NO
    // fitting equivalent rung (14 GiB Resident and 12 GiB Staged both exceed 11 GiB) -> Run MUST
    // refuse cleanly rather than executing a stale over-budget base pass.
    let base_run_params_unfitting = CandleImageAdmissionParams {
        equivalent_candidates: &base_equivalents_over_budget,
        ..base_run_params_fitting
    };
    let refused = admit_candle_image_run_passes(
        &plan_passes.refinement.admitted_plan,
        &refine_run_params,
        Some((&base_plan.admitted_plan, &base_run_params_unfitting)),
    )
    .expect_err("Run must refuse when refinement fits but base pass has no fitting rung");
    assert!(
        refused.to_string().contains("refused at run admission"),
        "expected Candle Run refusal for over-budget base pass, got: {refused}"
    );
}

#[test]
fn mlx_exact_replay_honors_differing_candidate_reserves_symmetrically() {
    // Regression test for PR #3608 Codex Round 2 P2: MLX Evidence candidates carry their own
    // captured foreign reserve (`reserved_headroom_bytes`). When exact replay pins a candidate
    // with a SMALLER reserve than the freshly selected primary, the bridge must grade it against
    // its own smaller reserve (not clamp the negative delta to 0 while keeping the primary's
    // larger reserve), AND when a candidate has a LARGER reserve, it must still enforce it.
    let resident_mem = GenerationMemory::default();
    let staged_mem = GenerationMemory {
        stage_residency: true,
        ..Default::default()
    };
    let decode_params = MemoryStrategyParameters {
        stage_residency: Some(true),
        decode_tile_edge: Some(512),
        decode_overlap: Some(64),
        ..Default::default()
    };
    let decode_mem = GenerationMemory {
        stage_residency: true,
        tile_vae_decode: true,
        decode_tile_edge: Some(512),
        decode_overlap: Some(64),
        ..Default::default()
    };

    // 15 GiB available (15 GiB total, 0 committed); primary Resident requires 10 GiB + 4 GiB
    // reserve -> fits (10 <= 11).
    let make_eval = |equivalents: Vec<crate::mlx_fit_gate::MlxAdmissibleRungCandidate>| {
        crate::mlx_fit_gate::MlxRequestEvaluation {
            memory: resident_mem,
            admitted_peak_bytes: 10 * GIB,
            prefix_kv_cache: None,
            process_limit_bytes: Some(11 * GIB),
            decode_quality_decisions: Vec::new(),
            equivalent_candidates: equivalents,
            context: sample_run_context(
                MemoryStrategy::Resident,
                MemoryStrategyParameters::default(),
                MemoryOptimizationAuthority::Calibrated,
                15 * GIB,
                0,
                4 * GIB,
                10 * GIB,
                MemoryCacheState::Warm,
            ),
        }
    };

    let smaller_reserve_replay_cand = crate::mlx_fit_gate::MlxAdmissibleRungCandidate {
        selection: MemorySelection {
            strategy: MemoryStrategy::StagedResidency,
            parameters: MemoryStrategyParameters::default(),
            tier: sample_tier(),
        },
        memory: staged_mem,
        predicted_peak_bytes: 12 * GIB,
        admitted_peak_bytes: 12 * GIB,
        optimization_authority: MemoryOptimizationAuthority::Calibrated,
        calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        calibration_fingerprint: "sw-7056-reserve-fixture".to_owned(),
        evidence_revision: "sw-7056-smaller-reserve".to_owned(),
        process_limit_bytes: Some(14 * GIB),
        reserved_headroom_bytes: GIB,
    };
    let larger_reserve_replay_cand = crate::mlx_fit_gate::MlxAdmissibleRungCandidate {
        selection: MemorySelection {
            strategy: MemoryStrategy::BoundedDecode,
            parameters: decode_params,
            tier: sample_tier(),
        },
        memory: decode_mem,
        predicted_peak_bytes: 10 * GIB,
        admitted_peak_bytes: 10 * GIB,
        optimization_authority: MemoryOptimizationAuthority::Calibrated,
        calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        calibration_fingerprint: "sw-7056-reserve-fixture".to_owned(),
        evidence_revision: "sw-7056-larger-reserve".to_owned(),
        process_limit_bytes: Some(9 * GIB),
        reserved_headroom_bytes: 6 * GIB,
    };

    // Case 1: Replay candidate requires 12 GiB + 1 GiB reserve against 15 GiB available -> MUST
    // ADMIT at both Plan and Run (12 <= 15 - 1 = 14) and sync its 1 GiB reserve.
    let staged_pin = ExactReplayPin::for_strategy(MemoryStrategy::StagedResidency);
    let eval_smaller = make_eval(vec![
        smaller_reserve_replay_cand.clone(),
        larger_reserve_replay_cand.clone(),
    ]);
    let plan_admitted = admit_mlx_image_plan("flux1_dev", "q4", &eval_smaller, Some(&staged_pin))
        .expect("exact replay with 12 GiB peak + 1 GiB reserve must admit against 15 GiB total");
    assert_eq!(plan_admitted.strategy, MemoryStrategy::StagedResidency);
    assert_eq!(plan_admitted.priced_peak_bytes, 12 * GIB);
    assert_eq!(
        plan_admitted
            .budget_snapshot
            .as_ref()
            .and_then(|s| s.domain(BudgetDomain::UnifiedMemory))
            .map(|d| d.reserve_bytes),
        Some(GIB)
    );

    let run_admitted = admit_mlx_image_run(
        &plan_admitted,
        "flux1_dev",
        "q4",
        eval_smaller,
        MemoryCacheState::Warm,
        Some(&staged_pin),
    )
    .expect("Run admission must preserve exact replay with smaller 1 GiB captured reserve");
    assert_eq!(
        run_admitted.admitted_plan.plan_digest,
        plan_admitted.plan_digest
    );
    assert_eq!(run_admitted.evaluation.memory, staged_mem);
    assert_eq!(
        run_admitted
            .evaluation
            .context
            .budget
            .reserved_headroom_bytes,
        GIB
    );

    // Case 2: Same 12 GiB peak with a 4 GiB reserve against 15 GiB available -> MUST REFUSE with
    // ReplayUnavailable (12 > 15 - 4 = 11).
    let mut same_reserve_cand = smaller_reserve_replay_cand;
    same_reserve_cand.reserved_headroom_bytes = 4 * GIB;
    let eval_over = make_eval(vec![same_reserve_cand]);
    let err_same = admit_mlx_image_plan("flux1_dev", "q4", &eval_over, Some(&staged_pin))
        .expect_err("12 GiB peak + 4 GiB reserve must refuse against 15 GiB available");
    assert_replay_unavailable_rung(err_same);

    // Case 3: Replay candidate with LARGER reserve (10 GiB peak + 6 GiB reserve vs 15 GiB
    // available) -> MUST REFUSE with ReplayUnavailable (10 > 15 - 6 = 9).
    let decode_pin = ExactReplayPin::for_strategy(MemoryStrategy::BoundedDecode);
    let eval_larger = make_eval(vec![larger_reserve_replay_cand]);
    let err_larger = admit_mlx_image_plan("flux1_dev", "q4", &eval_larger, Some(&decode_pin))
        .expect_err("10 GiB peak + 6 GiB reserve must refuse against 15 GiB available");
    assert_replay_unavailable_rung(err_larger);
}

#[test]
fn sw7053_candle_budget_helpers_preserve_cap_clipping_host_separation_and_typed_unavailable() {
    use super::budget::{
        candle_driver_snapshot_from_total_free, candle_vram_snapshot_from_budget,
        domain_budget_to_vram_budget, reclaimable_pool_bytes, reclaimable_pool_gb,
        record_cached_generator_residency_bytes, resolve_emulated_vram_budget, retained_credit_gb,
        vram_budget_to_domain_budget, CandleBackendBudget, CandleProbeMode,
    };

    // 1. Typed BudgetUnavailable distinguishes every CandleProbeMode source (ADM-8).
    for (mode, expected_source) in [
        (
            CandleProbeMode::CachedNvidiaSmiPreflight,
            "nvidia_smi:cached_preflight",
        ),
        (
            CandleProbeMode::FreshBlockingNvidiaSmi,
            "nvidia_smi:fresh_blocking",
        ),
        (
            CandleProbeMode::LiveCudaDriverMemGetInfo,
            "cudarc:cuMemGetInfo_v2",
        ),
    ] {
        let err = resolve_emulated_vram_budget(None, None, mode, "0")
            .expect_err("missing reading and no cap must return BudgetUnavailable");
        assert_eq!(err.domain_kind(), BudgetDomain::DeviceVram);
        assert_eq!(err.reason_code, "vram_probe_unavailable");
        assert_eq!(err.source.as_deref(), Some(expected_source));
    }

    // 2. Emulation cap overrides missing reading cleanly and caps real free_gb.
    let emulated = resolve_emulated_vram_budget(
        None,
        Some(16.0),
        CandleProbeMode::CachedNvidiaSmiPreflight,
        "0",
    )
    .expect("cap synthesizes deterministic budget");
    assert_eq!(emulated.total_gb, 16.0);
    assert_eq!(emulated.free_gb, 16.0);

    let capped_real = resolve_emulated_vram_budget(
        Some(crate::fit_gate::VramBudget {
            free_gb: 20.0,
            total_gb: 24.0,
        }),
        Some(12.0),
        CandleProbeMode::FreshBlockingNvidiaSmi,
        "0",
    )
    .expect("capped real reading");
    assert_eq!(capped_real.total_gb, 12.0);
    assert_eq!(capped_real.free_gb, 12.0);

    // 3. CachedNvidiaSmiPreflight refuses sync probe rather than silently blocking/calling cuInit.
    let sync_err = CandleBackendBudget::cached_preflight("0")
        .probe(AdmissionPhase::Plan, "flux1_dev")
        .expect_err("sync probe on cached preflight mode must return typed BudgetUnavailable");
    assert_eq!(sync_err.reason_code, "async_probe_required");
    assert_eq!(sync_err.domain_kind(), BudgetDomain::DeviceVram);

    // 4. Discrete DeviceVram + HostRam snapshot keeps domains strictly separated (E2).
    let snap = candle_vram_snapshot_from_budget(
        crate::fit_gate::VramBudget {
            free_gb: 10.0,
            total_gb: 24.0,
        },
        6.0,
        2.0,
        MemoryCacheState::Warm,
        Some(32 * GIB),
    );
    let dev = snap
        .domain(BudgetDomain::DeviceVram)
        .expect("DeviceVram present");
    let host = snap.domain(BudgetDomain::HostRam).expect("HostRam present");
    assert_eq!(dev.total_bytes, 24 * GIB);
    assert_eq!(dev.committed_bytes, 14 * GIB);
    assert_eq!(dev.reclaimable_bytes, 6 * GIB);
    assert_eq!(dev.reserve_bytes, 2 * GIB);
    assert_eq!(host.total_bytes, 32 * GIB);
    assert_eq!(host.committed_bytes, 0);
    assert_eq!(snap.domain(BudgetDomain::UnifiedMemory), None);

    // 5. Driver snapshot cap clipping & non-double-counting of provider_resident_bytes.
    let invalid = candle_driver_snapshot_from_total_free(
        24 * GIB,
        25 * GIB,
        None,
        None,
        0,
        2 * GIB,
        MemoryCacheState::Cold,
    )
    .expect_err("free > total must return typed BudgetUnavailable");
    assert_eq!(invalid.reason_code, "invalid_driver_vram_reading");

    let clipped = candle_driver_snapshot_from_total_free(
        96 * GIB,
        46 * GIB,
        Some(32 * GIB),
        Some(20 * GIB),
        0,
        2 * GIB,
        MemoryCacheState::Warm,
    )
    .expect("clipped driver snapshot");
    let clipped_dev = clipped.domain(BudgetDomain::DeviceVram).unwrap();
    assert_eq!(clipped_dev.total_bytes, 32 * GIB);
    assert_eq!(clipped_dev.committed_bytes, 32 * GIB);
    assert_eq!(clipped_dev.reclaimable_bytes, 2 * GIB);

    let deduped = candle_driver_snapshot_from_total_free(
        96 * GIB,
        30 * GIB,
        None,
        Some(60 * GIB),
        10 * GIB,
        2 * GIB,
        MemoryCacheState::Warm,
    )
    .expect("deduped driver snapshot");
    assert_eq!(
        deduped
            .domain(BudgetDomain::DeviceVram)
            .unwrap()
            .reclaimable_bytes,
        56 * GIB
    );

    // 6. VramBudget <-> DomainBudget round-trip and reclaimable pool / retained credit helpers.
    let raw_vram = crate::fit_gate::VramBudget {
        free_gb: 8.0,
        total_gb: 24.0,
    };
    let domain = vram_budget_to_domain_budget(raw_vram, 2.0).with_additional_reclaimable(6 * GIB);
    let back = domain_budget_to_vram_budget(domain);
    assert!((back.total_gb - 24.0).abs() < 1e-6);
    assert!((back.free_gb - 14.0).abs() < 1e-6);
    assert!((retained_credit_gb(Some(raw_vram), 20.0) - 16.0).abs() < 1e-6);

    let _residency_guard = super::budget::cached_residency_test_lock();
    let unique_gpu = "sw7053-test-gpu-unique";
    record_cached_generator_residency_bytes(super::budget::gib_to_bytes_rounded(11.5));
    assert!((reclaimable_pool_gb(unique_gpu) - 11.5).abs() < 1e-6);
    assert_eq!(
        reclaimable_pool_bytes(unique_gpu),
        super::budget::gib_to_bytes_rounded(11.5)
    );
    // Replacing with a smaller resident model lowers the reclaimable pool (not monotonic high-water).
    record_cached_generator_residency_bytes(super::budget::gib_to_bytes_rounded(9.0));
    assert!((reclaimable_pool_gb(unique_gpu) - 9.0).abs() < 1e-6);
    record_cached_generator_residency_bytes(0);
    assert_eq!(reclaimable_pool_gb(unique_gpu), 0.0);
}

#[test]
fn sw7053_host_ram_parsers_and_budget_unavailable_on_unsupported_mode() {
    use super::budget::{
        parse_meminfo_available_bytes, parse_windows_commit_bounded_host_bytes, HostRamBudget,
    };

    let meminfo =
        "MemTotal:       65536000 kB\nMemFree:         1000 kB\nMemAvailable:   32768000 kB\n";
    assert_eq!(
        parse_meminfo_available_bytes(meminfo),
        Some(32_768_000 * 1024)
    );
    assert_eq!(parse_meminfo_available_bytes("MemTotal: 1000 kB\n"), None);

    assert_eq!(
        parse_windows_commit_bounded_host_bytes("40\n80\n20\n"),
        Some(40)
    );
    assert_eq!(
        parse_windows_commit_bounded_host_bytes("100\r\n80\r\n20\r\n"),
        Some(60)
    );
    assert_eq!(parse_windows_commit_bounded_host_bytes("100\n0\n0\n"), None);

    let sync_err = HostRamBudget::windows_commit_bounded()
        .probe(AdmissionPhase::Plan, "scail2")
        .expect_err("sync BackendBudget::probe on windows_commit_bounded must report typed BudgetUnavailable");
    assert_eq!(sync_err.domain_kind(), BudgetDomain::HostRam);
    assert_eq!(sync_err.reason_code, "sync_host_ram_probe_unavailable");

    #[cfg(not(windows))]
    {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        let err = rt
            .block_on(HostRamBudget::windows_commit_bounded().probe_available_bytes())
            .expect_err(
                "windows commit-bounded probe must return typed BudgetUnavailable off Windows",
            );
        assert_eq!(err.domain_kind(), BudgetDomain::HostRam);
        assert_eq!(err.reason_code, "windows_commit_host_probe_unavailable");
    }

    // SW-7512: deterministic macOS mapping, independent of live host memory. A loaded
    // macOS 27 sample whose vm_stat "Anonymous pages" exceed physical memory yields a
    // sane budget; a used reading above physical memory is typed BudgetUnavailable.
    #[cfg(target_os = "macos")]
    {
        use super::budget::macos_host_ram_available;
        use crate::gpu::{available_unified_memory_from_used, system_used_bytes_from_vm_stat};

        const PHYSICAL: u64 = 137_438_953_472;
        let loaded_vm_stat = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
            Pages wired down: 819290.\n\
            Pages purgeable: 40067.\n\
            Anonymous pages: 8640669.\n\
            Pages occupied by compressor: 1002015.\n";
        let used = system_used_bytes_from_vm_stat(loaded_vm_stat, 5_143_848).expect("used");
        let avail = macos_host_ram_available(available_unified_memory_from_used(PHYSICAL, used))
            .expect("loaded macOS 27 sample yields a host-RAM budget");
        assert_eq!(avail, PHYSICAL - used);
        assert!(avail > 20_000_000_000 && avail < PHYSICAL);

        let err =
            macos_host_ram_available(available_unified_memory_from_used(PHYSICAL, PHYSICAL + 1))
                .expect_err("used memory above physical memory must be typed BudgetUnavailable");
        assert_eq!(err.domain_kind(), BudgetDomain::HostRam);
        assert_eq!(err.reason_code, "macos_vm_stat_unavailable");
    }
}

#[test]
fn sw7053_probe_with_evict_reclaim_runs_evict_once_only_when_reclaim_improves_decision() {
    use super::budget::probe_with_evict_reclaim;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum GateResult {
        Reject,
        Admit,
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");

    let needed = 12 * GIB;
    let gate = |budget: Option<DomainBudget>| match budget {
        Some(b) if b.fits(needed) => GateResult::Admit,
        Some(_) => GateResult::Reject,
        None => GateResult::Admit,
    };
    let improves = |raw: &GateResult, reclaimed: &GateResult| {
        *raw == GateResult::Reject && *reclaimed == GateResult::Admit
    };

    // Case 1: Already fits on raw budget => skip eviction (0 evictions).
    let evict_calls = Arc::new(AtomicUsize::new(0));
    let evict_calls_c = evict_calls.clone();
    let raw_fits =
        DomainBudget::from_total_and_free(BudgetDomain::DeviceVram, 24 * GIB, 16 * GIB, 0, 2 * GIB);
    let out = rt
        .block_on(probe_with_evict_reclaim(
            Some(raw_fits),
            8 * GIB,
            "pool",
            gate,
            improves,
            move || {
                evict_calls_c.fetch_add(1, Ordering::SeqCst);
                async { Ok(true) }
            },
        ))
        .expect("already fitting");
    assert_eq!(out.decision, GateResult::Admit);
    assert!(!out.evicted);
    assert_eq!(out.reclaimed_bytes, 0);
    assert_eq!(evict_calls.load(Ordering::SeqCst), 0);

    // Case 2: Refused on raw (8 GiB free - 2 GiB reserve = 6 GiB < 12 GiB), fits after 8 GiB
    // reclaim (14 GiB >= 12 GiB) => evicts ONCE and returns credited budget.
    let evict_calls = Arc::new(AtomicUsize::new(0));
    let evict_calls_c = evict_calls.clone();
    let raw_tight =
        DomainBudget::from_total_and_free(BudgetDomain::DeviceVram, 24 * GIB, 8 * GIB, 0, 2 * GIB);
    let out = rt
        .block_on(probe_with_evict_reclaim(
            Some(raw_tight),
            8 * GIB,
            "pool",
            gate,
            improves,
            move || {
                evict_calls_c.fetch_add(1, Ordering::SeqCst);
                async { Ok(true) }
            },
        ))
        .expect("reclaim flips refusal to admit");
    assert_eq!(out.decision, GateResult::Admit);
    assert!(out.evicted);
    assert_eq!(out.reclaimed_bytes, 8 * GIB);
    assert_eq!(out.budget.unwrap().reclaimable_bytes, 8 * GIB);
    assert_eq!(evict_calls.load(Ordering::SeqCst), 1);

    // Case 3: Unrecoverable even with reclaim (4 GiB free + 4 GiB reclaim - 2 GiB reserve = 6 GiB
    // < 12 GiB) => skips eviction (0 evictions) so warm cache is not pointlessly evicted.
    let evict_calls = Arc::new(AtomicUsize::new(0));
    let evict_calls_c = evict_calls.clone();
    let raw_too_small =
        DomainBudget::from_total_and_free(BudgetDomain::DeviceVram, 24 * GIB, 4 * GIB, 0, 2 * GIB);
    let out = rt
        .block_on(probe_with_evict_reclaim(
            Some(raw_too_small),
            4 * GIB,
            "pool",
            gate,
            improves,
            move || {
                evict_calls_c.fetch_add(1, Ordering::SeqCst);
                async { Ok(true) }
            },
        ))
        .expect("unrecoverable stays rejected without evict");
    assert_eq!(out.decision, GateResult::Reject);
    assert!(!out.evicted);
    assert_eq!(out.reclaimed_bytes, 0);
    assert_eq!(evict_calls.load(Ordering::SeqCst), 0);

    // Case 4: Full card (committed == 0) cannot invent capacity from reclaimable_bytes.
    let evict_calls = Arc::new(AtomicUsize::new(0));
    let evict_calls_c = evict_calls.clone();
    let emulated_small =
        DomainBudget::from_total_and_free(BudgetDomain::DeviceVram, 10 * GIB, 10 * GIB, 0, 2 * GIB);
    let out = rt
        .block_on(probe_with_evict_reclaim(
            Some(emulated_small),
            16 * GIB,
            "pool",
            gate,
            improves,
            move || {
                evict_calls_c.fetch_add(1, Ordering::SeqCst);
                async { Ok(true) }
            },
        ))
        .expect("zero committed cannot invent capacity");
    assert_eq!(out.decision, GateResult::Reject);
    assert!(!out.evicted);
    assert_eq!(evict_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn sw7060_candle_vram_evict_reclaim_and_cache_owned_residency_pool() {
    use super::budget::{
        cached_generator_residency_bytes, cached_residency_test_lock,
        probe_candle_vram_budget_fresh, probe_candle_vram_with_evict_reclaim, reclaimable_pool_gb,
        record_cached_generator_residency_bytes, BYTES_PER_GIB_U64,
    };
    use crate::fit_gate::VramBudget;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    let _residency_guard = cached_residency_test_lock();

    // Exact current-resident tracking (never monotonic high-water):
    // Cold (0) -> load Large (24 GiB) -> replace with Small (6 GiB) -> evict (0).
    let fresh_gpu = "sw7060-fresh-cache-owned-gpu";
    assert_eq!(cached_generator_residency_bytes(), 0);
    assert_eq!(reclaimable_pool_gb(fresh_gpu), 0.0);

    record_cached_generator_residency_bytes(24 * BYTES_PER_GIB_U64);
    assert_eq!(cached_generator_residency_bytes(), 24 * BYTES_PER_GIB_U64);
    assert!((reclaimable_pool_gb(fresh_gpu) - 24.0).abs() < 1e-6);

    // Replacing a Large resident with a Small resident lowers reclaimable VRAM immediately.
    record_cached_generator_residency_bytes(6 * BYTES_PER_GIB_U64);
    assert_eq!(cached_generator_residency_bytes(), 6 * BYTES_PER_GIB_U64);
    assert!((reclaimable_pool_gb(fresh_gpu) - 6.0).abs() < 1e-6);

    // Eviction resets to 0 so admission never credits phantom VRAM from an evicted model.
    record_cached_generator_residency_bytes(0);
    assert_eq!(cached_generator_residency_bytes(), 0);
    assert_eq!(reclaimable_pool_gb(fresh_gpu), 0.0);

    // probe_candle_vram_with_evict_reclaim evicts once only when reclaiming improves the decision,
    // and once eviction clears the residency pool, a follow-up check sees zero phantom credit.
    let gpu_with_pool = "sw7060-evict-reclaim-gpu";
    record_cached_generator_residency_bytes(10 * BYTES_PER_GIB_U64);
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let evictions = Arc::new(AtomicUsize::new(0));
    let evictions_c = evictions.clone();
    let raw = VramBudget {
        free_gb: 8.0,
        total_gb: 24.0,
    };
    let (admitted, resolved) = rt
        .block_on(probe_candle_vram_with_evict_reclaim(
            gpu_with_pool,
            Some(raw),
            |budget| budget.is_some_and(|b| b.free_gb >= 14.0),
            |before, after| !*before && *after,
            move || {
                evictions_c.fetch_add(1, Ordering::SeqCst);
                record_cached_generator_residency_bytes(0);
                async { Ok(true) }
            },
        ))
        .expect("reclaim succeeds");
    assert!(admitted);
    assert_eq!(evictions.load(Ordering::SeqCst), 1);
    assert!(resolved.expect("resolved budget").free_gb >= 14.0);
    assert_eq!(
        reclaimable_pool_gb(gpu_with_pool),
        0.0,
        "after eviction clears residency, no phantom reclaimable pool remains"
    );

    // Exercise the fresh post-evict probe helper under test compilation as well.
    let _ = rt.block_on(probe_candle_vram_budget_fresh(gpu_with_pool));
}

#[cfg(target_os = "macos")]
#[test]
fn sw7053_mlx_backend_budget_honors_emulation_cap_and_evict_hook_consistently() {
    use super::budget::{
        probe_lane_total_gb, probe_mlx_total_unified_bytes, probe_mlx_total_unified_gib,
        MlxBackendBudget, MLX_MEMORY_CAP_ENV,
    };
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    let reclaimed_target = Arc::new(AtomicU64::new(0));
    let reclaimed_target_c = reclaimed_target.clone();
    let mlx = MlxBackendBudget::total_capacity().with_evict_hook(Arc::new(move |target| {
        reclaimed_target_c.store(target, Ordering::SeqCst);
        Ok(target)
    }));
    assert_eq!(mlx.backend_id(), "mlx");
    assert_eq!(mlx.evict_to_reclaim(4 * GIB).expect("hook"), 4 * GIB);
    assert_eq!(reclaimed_target.load(Ordering::SeqCst), 4 * GIB);

    crate::test_env::temp_env_var(MLX_MEMORY_CAP_ENV, "12", || {
        assert_eq!(probe_mlx_total_unified_gib().expect("capped gib"), 12.0);
        assert_eq!(
            probe_mlx_total_unified_bytes().expect("capped bytes"),
            12 * GIB
        );
        let snap = mlx
            .probe(AdmissionPhase::Plan, "sensenova_u1_8b")
            .expect("capped MlxBackendBudget probe");
        let domain = snap
            .domain(BudgetDomain::UnifiedMemory)
            .expect("UnifiedMemory domain");
        assert_eq!(domain.total_bytes, 12 * GIB);

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt");
        let lane_total = rt
            .block_on(probe_lane_total_gb("mlx"))
            .expect("lane_total_gb");
        assert_eq!(lane_total, 12.0);
    });
}

#[test]
fn sw7053_adm1_no_production_admission_module_bypasses_admission_budget() {
    fn collect_rs_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if path.is_dir() {
                if name == "tests" {
                    continue;
                }
                collect_rs_files(&path, out);
            } else if name.ends_with(".rs")
                && !name.ends_with("tests.rs")
                && !name.ends_with("_smoke.rs")
                && name != "architecture_tests.rs"
                && name != "source_tests.rs"
            {
                out.push(path);
            }
        }
    }

    let src_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src_root, &mut files);
    assert!(!files.is_empty(), "expected worker source files");

    let forbidden = [
        "crate::gpu::nvidia_vram_budget_gb(",
        "crate::gpu::nvidia_vram_budget_gb_fresh_blocking(",
        "crate::gpu::total_unified_memory_gb(",
        "crate::gpu::total_unified_memory_bytes(",
        "crate::gpu::available_unified_memory_bytes(",
        "crate::yue2_admission::host_available_bytes(",
        "crate::vram_gate::live_capped_budget(",
        "crate::vram_gate::live_capped_budget_fresh_blocking(",
        "crate::mlx_fit_gate::live_request_budget(",
        "crate::generator_cache::mlx_tier_budget(",
    ];

    let mut violations = Vec::new();
    for path in files {
        let rel = path
            .strip_prefix(&src_root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if matches!(
            rel.as_str(),
            "admission/budget.rs" | "gpu.rs" | "job_metrics.rs"
        ) {
            continue;
        }
        let raw = std::fs::read_to_string(&path).expect("read worker source file");
        // Exclude inline `#[cfg(test)] mod tests` blocks at the bottom of production files.
        let prod_slice = raw
            .split("\n#[cfg(test)]\nmod tests")
            .next()
            .unwrap_or(&raw)
            .split("\n#[cfg(test)]\npub(crate) mod tests")
            .next()
            .unwrap_or(&raw);
        let code = crate::architecture_tests::code_without_comments_or_literals(prod_slice);
        for token in forbidden {
            if code.contains(token) {
                violations.push(format!(
                    "{rel}: contains forbidden direct probe call `{token}`"
                ));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "ADM-1 violation: production admission code must probe exclusively via admission::budget:\n{}",
        violations.join("\n")
    );
}

// =============================================================================================
// SW-7054: Remaining admission paths, ADM-6 route-inventory coverage, ADM-7 FloorFirst &
// posture parity, ADM-8 BudgetUnavailable, and AP9/MIG-2 legacy deletion guards
// =============================================================================================

#[test]
fn sw7054_adm6_canonical_route_inventory_covers_every_admission_route_family() {
    use std::collections::BTreeSet;
    let listed: BTreeSet<AdmissionRouteFamily> = CANONICAL_ROUTE_INVENTORY
        .iter()
        .map(|(_, family)| *family)
        .collect();
    let expected: BTreeSet<AdmissionRouteFamily> =
        AdmissionRouteFamily::ALL.iter().copied().collect();
    assert_eq!(
        listed, expected,
        "CANONICAL_ROUTE_INVENTORY must cover every AdmissionRouteFamily 1-to-1"
    );
    assert_eq!(
        CANONICAL_ROUTE_INVENTORY.len(),
        AdmissionRouteFamily::ALL.len(),
        "CANONICAL_ROUTE_INVENTORY must not contain duplicate entries"
    );
    for &(key, family) in CANONICAL_ROUTE_INVENTORY {
        assert_eq!(key, family.as_key());
        let profile = route_admission_profile(family);
        assert_eq!(profile.family, family);
    }
}

#[test]
fn sw7054_adm6_every_job_type_is_explicitly_classified() {
    use sceneworks_core::contracts::JobType;
    let known_values = JobType::known_values();
    assert!(
        !known_values.is_empty(),
        "JobType::known_values() must list every declared JobType variant"
    );
    let mut routed_count = 0usize;
    for &wire in known_values {
        let job_type: JobType = serde_json::from_value(serde_json::Value::String(wire.to_owned()))
            .unwrap_or_else(|err| {
                panic!("failed to parse JobType::known_values() entry {wire:?}: {err}")
            });
        assert!(
            !matches!(job_type, JobType::Unknown(_)),
            "JobType::known_values() entry {wire:?} unexpectedly parsed as JobType::Unknown"
        );
        match classify_job_type_admission(&job_type) {
            RouteAdmissionDisposition::Routed(family) => {
                routed_count += 1;
                let _ = route_admission_profile(family);
            }
            RouteAdmissionDisposition::NotRouted { reason } => {
                assert!(
                    !reason.trim().is_empty(),
                    "NotRouted job type {job_type:?} must declare an explicit reason"
                );
                assert_ne!(
                    reason, "future non-exhaustive job type",
                    "declared JobType {job_type:?} ({wire:?}) fell through to the non-exhaustive fallback arm in classify_job_type_admission"
                );
            }
        }
    }
    assert!(
        routed_count >= 16,
        "expected all memory-admitted JobTypes to be Routed, saw {routed_count}"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn sw7054_adm6_every_mlx_image_and_video_route_is_classified() {
    use crate::image_jobs::ImageRoute;
    use crate::video_jobs::VideoRoute;

    let image_routes = [
        ImageRoute::FluxIpAdapterPoseReject,
        ImageRoute::ZImageControl,
        ImageRoute::ZImageBaseControl,
        ImageRoute::QwenControl,
        ImageRoute::KolorsControl,
        ImageRoute::KreaControl,
        ImageRoute::Flux1DevControl,
        ImageRoute::Flux2DevControl,
        ImageRoute::Flux2Edit,
        ImageRoute::QwenEdit,
        ImageRoute::KreaEdit,
        ImageRoute::KreaTurboOnRaw,
        ImageRoute::KreaMultiPhase,
        ImageRoute::CheckpointPlan,
        ImageRoute::KreaImported,
        ImageRoute::KreaImportedControl,
        ImageRoute::SdxlImported,
        ImageRoute::InstantId,
        ImageRoute::SdxlControl,
        ImageRoute::PulidFlux,
        ImageRoute::SdxlAdvanced,
        ImageRoute::SensenovaEdit,
        ImageRoute::PoseControlBaseMissing,
        ImageRoute::PoseReject,
        ImageRoute::Mlx,
    ];
    for route in &image_routes {
        match classify_mlx_image_route_admission(route) {
            RouteAdmissionDisposition::Routed(family) => {
                let _ = route_admission_profile(family);
            }
            RouteAdmissionDisposition::NotRouted { reason } => {
                assert!(!reason.is_empty());
            }
        }
    }

    let video_routes = [
        VideoRoute::ReplacePersonScail2("scail2_14b"),
        VideoRoute::ReplacePersonWanVaceFun,
        VideoRoute::ReplacePersonWanVace,
        VideoRoute::WanVaceExtendBridge,
        VideoRoute::Wan("wan2_2_ti2v_5b"),
        VideoRoute::Ltx("ltx_2_3"),
        VideoRoute::Scail2("scail2_14b"),
        VideoRoute::Mochi("mochi_1"),
        VideoRoute::MiniMaxH3("minimax_h3"),
        VideoRoute::NoPlanLane,
        VideoRoute::Stub,
    ];
    for route in &video_routes {
        match classify_mlx_video_route_admission(route) {
            RouteAdmissionDisposition::Routed(family) => {
                let _ = route_admission_profile(family);
            }
            RouteAdmissionDisposition::NotRouted { reason } => {
                assert!(!reason.is_empty());
            }
        }
    }
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn sw7054_adm6_every_candle_image_and_video_route_is_classified() {
    use crate::image_jobs::CandleImageRoute;
    use crate::video_jobs::CandleVideoRoute;

    let image_routes = [
        CandleImageRoute::MossImageEdit,
        CandleImageRoute::InstantId,
        CandleImageRoute::SdxlControl,
        CandleImageRoute::SdxlEdit,
        CandleImageRoute::Flux2Edit,
        CandleImageRoute::QwenEdit,
        CandleImageRoute::SenseNovaEdit,
        CandleImageRoute::ZimageEdit,
        CandleImageRoute::QwenImage21Edit,
        CandleImageRoute::Ideogram46Reference,
        CandleImageRoute::MinimaxH3ImageEdit,
        CandleImageRoute::Flux3Reference,
        CandleImageRoute::KreaEdit,
        CandleImageRoute::KreaTurboOnRaw,
        CandleImageRoute::KreaMultiPhase,
        CandleImageRoute::KreaImported,
        CandleImageRoute::KreaImportedControl,
        CandleImageRoute::CheckpointPlan,
        CandleImageRoute::SdxlImported,
        CandleImageRoute::SdxlIpAdapter,
        CandleImageRoute::KolorsIpAdapter,
        CandleImageRoute::FluxIpAdapter,
        CandleImageRoute::FluxIpAdapterPoseReject,
        CandleImageRoute::Pulid,
        CandleImageRoute::QwenControl,
        CandleImageRoute::KolorsControl,
        CandleImageRoute::KolorsCompositeReject,
        CandleImageRoute::KolorsEdit,
        CandleImageRoute::ZimageControl,
        CandleImageRoute::Flux2Control,
        CandleImageRoute::Flux1Control,
        CandleImageRoute::KreaControl,
        CandleImageRoute::PoseReject,
        CandleImageRoute::PoseControlBaseMissing,
        CandleImageRoute::ZimageComfyui,
        CandleImageRoute::QwenImageComfyui,
        CandleImageRoute::Flux2Comfyui,
        CandleImageRoute::CandleTxt2Img,
    ];
    for route in &image_routes {
        match classify_candle_image_route_admission(route) {
            RouteAdmissionDisposition::Routed(family) => {
                let _ = route_admission_profile(family);
            }
            RouteAdmissionDisposition::NotRouted { reason } => {
                assert!(!reason.is_empty());
            }
        }
    }

    let video_routes = [
        CandleVideoRoute::UnsupportedEros,
        CandleVideoRoute::ReplacePersonScail2("scail2_14b"),
        CandleVideoRoute::ReplacePersonWanVaceFun,
        CandleVideoRoute::ReplacePersonWanVace,
        CandleVideoRoute::AnimateScail2("scail2_14b"),
        CandleVideoRoute::WanVaceExtendBridge,
        CandleVideoRoute::CandleVideo,
        CandleVideoRoute::MiniMaxH3("minimax_h3"),
        CandleVideoRoute::WanComfyui,
        CandleVideoRoute::Stub,
    ];
    for route in &video_routes {
        match classify_candle_video_route_admission(route) {
            RouteAdmissionDisposition::Routed(family) => {
                let _ = route_admission_profile(family);
            }
            RouteAdmissionDisposition::NotRouted { reason } => {
                assert!(!reason.is_empty());
            }
        }
    }
}

#[test]
fn sw7054_remaining_image_admission_helpers_route_through_pipeline() {
    // 1. MLX residency policy: Resident -> StagedResidency -> Refuse.
    let res = image::admit_mlx_residency_policy("flux", Some(20.0), Some(14.0), true, Some(32.0));
    assert_eq!(res.admitted().unwrap().strategy, MemoryStrategy::Resident);

    let seq = image::admit_mlx_residency_policy("flux", Some(40.0), Some(22.0), true, Some(32.0));
    assert_eq!(
        seq.admitted().unwrap().strategy,
        MemoryStrategy::StagedResidency
    );

    let rej = image::admit_mlx_residency_policy("flux", Some(40.0), Some(36.0), true, Some(32.0));
    assert_eq!(rej.refusal().unwrap().reason_code, "insufficient_memory");

    // 2. Candle Krea control explicitly preserves FloorFirst (ADM-7).
    let floor_refusal = image::admit_candle_krea_control_floor_first(
        "krea_2_turbo_control",
        Some(30.0),
        Some(12.0),
        Some(24.0),
    );
    let refusal = floor_refusal
        .refusal()
        .expect("floor overflow must refuse BEFORE ladder even if ladder peak is smaller");
    assert_eq!(refusal.binding_phase, "conditioning_weights_floor");
    // Ensure clamping past `fit_gate::exceeds_budget`'s epsilon boundary refuses even at sub-ULP
    // float boundaries.
    for available_gb in [0.0_f64, 0.5, 16.0, 96.0] {
        let refusal_peak_gb = (available_gb + f64::EPSILON).next_up();
        let boundary_refusal = image::admit_candle_krea_control_floor_first(
            "krea_2_turbo",
            None,
            Some(refusal_peak_gb),
            Some(available_gb),
        );
        assert!(
            boundary_refusal.refusal().is_some(),
            "clamped Krea control peak {refusal_peak_gb} against {available_gb} GiB must refuse"
        );
    }

    // 3. MOSS-Image batch auto-chunking uses AdmissionPipeline.
    let budget = gen_core::MemoryBudget {
        total_bytes: 24 * GIB,
        committed_bytes: 4 * GIB,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 2 * GIB,
    };
    let peaks = [12 * GIB, 18 * GIB, 24 * GIB, 30 * GIB];
    let batch = image::select_moss_fitting_batch("candle", &peaks, 4, 0, budget)
        .expect("batch=2 (18 GiB <= 18 GiB effective) must fit");
    assert_eq!(batch, 2);
    let impossible = image::select_moss_fitting_batch("candle", &[25 * GIB], 1, 0, budget);
    assert!(impossible.is_err());

    // 4. InstantID: missing calibration refuses through AdmissionPipeline (preserving exact
    //    message), over-budget refuses, and probe unavailable admits.
    let no_cal = image::admit_instantid("mlx", "bf16", false, 10 * GIB, Some(32 * GIB));
    let no_cal_refusal = no_cal
        .refusal()
        .expect("missing InstantID calibration must refuse via AdmissionPipeline");
    assert_eq!(
        no_cal_refusal.message,
        "InstantID memory contract declares no calibration identity"
    );
    assert_eq!(no_cal_refusal.reason_code, "unpriced_recipe");
    let over_budget = image::admit_instantid("mlx", "bf16", true, 33 * GIB, Some(32 * GIB));
    assert!(over_budget.refusal().is_some());
    let no_probe = image::admit_instantid("mlx", "bf16", true, 10 * GIB, None);
    assert!(no_probe.admitted().is_some());

    // 5. Imported warm workspace & phase host RAM.
    assert!(
        image::admit_imported_warm_workspace("krea", 4 * GIB, Some(8.0))
            .admitted()
            .is_some()
    );
    assert!(
        image::admit_imported_warm_workspace("krea", 10 * GIB, Some(8.0))
            .refusal()
            .is_some()
    );
    assert!(image::admit_imported_phase_host_ram("krea", 4 * GIB, None)
        .admitted()
        .is_some());
    assert!(
        image::admit_imported_phase_host_ram("krea", 4 * GIB, Some(2 * GIB))
            .refusal()
            .is_some()
    );

    // 6. Candle bespoke base load & shared ladder.
    let base_seq = image::admit_candle_base_load(
        "krea_2_raw",
        "q8",
        Some(30.0),
        Some(18.0),
        true,
        Some(24.0),
        EvidenceBasis::Measured,
    );
    assert_eq!(
        base_seq.admitted().unwrap().strategy,
        MemoryStrategy::StagedResidency
    );
    let ladder_unpriced = image::admit_candle_bespoke_shared_ladder(
        "sdxl",
        "q8",
        None,
        Some(24 * GIB),
        EvidenceBasis::Unpriced,
    );
    assert!(ladder_unpriced.refusal().is_some());
}

#[test]
fn sw7054_video_audio_training_and_utility_admission_paths_flow_through_pipeline() {
    // Video: fail-closed host RAM refuses on None or shortfall; SCAIL-2 plural checks both domains.
    let host_unavail = video::admit_video_host_ram("minimax_h3", "h3_host", 8 * GIB, None);
    assert_eq!(
        host_unavail.refusal().unwrap().reason_code,
        "budget_probe_unavailable"
    );
    let plural_host_short = video::admit_video_scail2_plural(
        "candle",
        BudgetDomain::DeviceVram,
        "scail2_14b",
        16 * GIB,
        32 * GIB,
        Some(24 * GIB),
        Some(16 * GIB),
    );
    assert_eq!(
        plural_host_short.refusal().unwrap().domain_kind(),
        BudgetDomain::HostRam
    );
    let plural_host_unavail = video::admit_video_scail2_plural(
        "candle",
        BudgetDomain::DeviceVram,
        "scail2_14b",
        16 * GIB,
        0,
        Some(24 * GIB),
        None,
    );
    assert_eq!(
        plural_host_unavail.refusal().unwrap().reason_code,
        "budget_probe_unavailable"
    );

    // Audio: YuE evict-to-reclaim credit, YuE2 separate DeviceVram+HostRam, transcription fail-closed.
    let yue_evict = audio::admit_yue_plan(
        "yue",
        "q4",
        "stage1",
        10.0,
        2.0,
        Some(audio::YueBudgetInput::DedicatedVram {
            free_gb: 8.0,
            total_gb: 24.0,
            reclaimable_gb: 6.0,
        }),
    );
    assert!(matches!(
        yue_evict,
        audio::AudioPlanDecision::AdmitAfterEvict(_)
    ));

    let yue2_host_short = audio::admit_yue2_stage_bytes(
        "yue2",
        "candle",
        "q8",
        "load",
        BudgetDomain::DeviceVram,
        8 * GIB,
        16 * GIB,
        Some(24 * GIB),
        Some(8 * GIB),
    );
    assert_eq!(
        yue2_host_short.refusal().unwrap().domain_kind(),
        BudgetDomain::HostRam
    );

    let yue2_trans_unavail = audio::admit_yue2_transcription(
        "yue2",
        "transcription",
        BudgetDomain::HostRam,
        4 * GIB,
        None,
    );
    assert_eq!(
        yue2_trans_unavail.refusal().unwrap().reason_code,
        "budget_probe_unavailable"
    );

    // Utility: SenseNova divergent backend posture (MLX admits unpriced; Candle refuses unpriced).
    assert!(
        utility::admit_sensenova_direct("mlx", "q8", None, Some(64.0))
            .admitted()
            .is_some()
    );
    assert!(
        utility::admit_sensenova_direct("candle", "q8", None, Some(64.0))
            .refusal()
            .is_some()
    );
    assert!(
        utility::admit_sensenova_direct("candle", "q8", Some(16.0), None)
            .admitted()
            .is_some()
    );

    let mlx_missing = utility::admit_sensenova_direct("mlx", "q8", None, None);
    assert!(mlx_missing.admitted().unwrap().budget_snapshot.is_none());
    assert!(mlx_missing.admitted().unwrap().unpriced_legacy_admitted);
    let candle_missing = utility::admit_sensenova_direct("candle", "q8", None, None);
    assert_eq!(
        candle_missing.refusal().unwrap().reason_code,
        "unpriced_recipe"
    );

    // Utility: Iris Restoration admits probe-unavailable; Iris Depth & StarVector fail closed.
    assert!(utility::admit_iris_restoration("mlx", 12.0, 4.0, None)
        .admitted()
        .is_some());
    assert_eq!(
        utility::admit_iris_depth("mlx", 12.0, None)
            .refusal()
            .unwrap()
            .reason_code,
        "budget_probe_unavailable"
    );
    assert_eq!(
        utility::admit_starvector_memory("starvector_1b", "mlx", 5 * GIB, None)
            .refusal()
            .unwrap()
            .reason_code,
        "budget_probe_unavailable"
    );

    // Utility: DLSS 5 & Batch Describe admit probe-unavailable and refuse over-budget.
    assert!(utility::admit_dlss5(2.0, None).admitted().is_some());
    assert!(utility::admit_dlss5(2.0, Some(1.0)).refusal().is_some());
    let qwen38 = &sceneworks_core::dataset_batch_describe::QWEN38_27B_DESCRIBER;
    assert!(
        utility::admit_tiered_describer("mlx", qwen38, "q4", None, Some(32.0))
            .admitted()
            .is_some()
    );
    assert!(
        utility::admit_tiered_describer("mlx", qwen38, "q4", Some(40.0), Some(32.0))
            .refusal()
            .is_some()
    );

    // Utility: RefMod separates HostRam and DeviceVram and fails closed on unavailable probes.
    let refmod_host_short =
        utility::admit_refmod_extraction(4 * GIB, 16 * GIB, false, Some(24.0), Some(8 * GIB));
    assert_eq!(
        refmod_host_short.refusal().unwrap().domain_kind(),
        BudgetDomain::HostRam
    );
    let refmod_gpu_unavail =
        utility::admit_refmod_extraction(4 * GIB, 0, false, None, Some(32 * GIB));
    assert_eq!(
        refmod_gpu_unavail.refusal().unwrap().reason_code,
        "budget_probe_unavailable"
    );

    // Training: Iris worker floor fails closed on missing floor or unavailable capacity.
    let iris_missing = training::admit_iris_training_floor(
        AdmissionRouteFamily::TrainingIrisWorker,
        "mlx",
        "iris_3b",
        "iris_floor",
        None,
        Some(64.0),
        4.0,
        || "no floor row".into(),
        || "no capacity".into(),
        |_, _, _| "short".into(),
    );
    assert_eq!(iris_missing.refusal().unwrap().message, "no floor row");
    let iris_no_cap = training::admit_iris_training_floor(
        AdmissionRouteFamily::TrainingIrisWorker,
        "candle",
        "iris_3b",
        "iris_floor",
        Some(24),
        None,
        0.0,
        || "no floor row".into(),
        || "no capacity".into(),
        |_, _, _| "short".into(),
    );
    assert_eq!(iris_no_cap.refusal().unwrap().message, "no capacity");
}

#[test]
fn sw7054_ap9_mig2_dead_full_finetune_deleted_and_api_uses_unified_admission() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(
        !manifest_dir
            .join("src/mlx_fit_gate/full_finetune.rs")
            .exists(),
        "AP9/MIG-2: dead legacy full_finetune.rs must be deleted"
    );
    let worker_lib = std::fs::read_to_string(manifest_dir.join("src/lib.rs")).unwrap();
    assert!(
        !worker_lib.contains("full_finetune_memory_error"),
        "AP9/MIG-2: lib.rs must not re-export dead full_finetune_memory_error"
    );
    assert!(
        !worker_lib.contains("iris_plan_memory_error"),
        "AP9/MIG-2: lib.rs must not re-export legacy bare-string iris_plan_memory_error"
    );
    let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
    let api_gen =
        std::fs::read_to_string(repo_root.join("apps/rust-api/src/generation.rs")).unwrap();
    assert!(
        api_gen.contains("AdmissionPipeline::admit_geometry_envelope"),
        "apps/rust-api/src/generation.rs must route geometry envelope through AdmissionPipeline"
    );
    let api_train =
        std::fs::read_to_string(repo_root.join("apps/rust-api/src/training.rs")).unwrap();
    assert!(
        api_train.contains("sceneworks_core::iris_training::admit_iris_training_api"),
        "apps/rust-api/src/training.rs must route Iris training preflight through unified sceneworks_core::iris_training admission"
    );
    let worker_train =
        std::fs::read_to_string(manifest_dir.join("src/admission/training.rs")).unwrap();
    assert!(
        worker_train.contains("pub use sceneworks_core::iris_training::{admit_iris_training_api"),
        "crates/sceneworks-worker/src/admission/training.rs must re-export the shared core Iris training admission"
    );
}

/// Each tiered describer's admission is recorded under its own route and load stage: a Qwen4
/// refusal never carries Qwen3.8's labels, and Qwen3.8 keeps the ones it had.
#[test]
fn tiered_describer_admissions_record_their_own_route_labels() {
    use sceneworks_core::dataset_batch_describe::{
        GEMMA4_26B_A4B_DESCRIBER, GEMMA4_31B_DESCRIBER, QWEN38_27B_DESCRIBER,
        QWEN4_35B_A3B_DESCRIBER,
    };
    for (describer, route_id, stage_id) in [
        (
            &QWEN38_27B_DESCRIBER,
            "qwen38_27b_describer",
            "qwen38_describer_load",
        ),
        (
            &QWEN4_35B_A3B_DESCRIBER,
            "qwen4_35b_a3b_describer",
            "qwen4_describer_load",
        ),
        (
            &GEMMA4_31B_DESCRIBER,
            "gemma4_31b_describer",
            "gemma4_31b_describer_load",
        ),
        (
            &GEMMA4_26B_A4B_DESCRIBER,
            "gemma4_26b_a4b_describer",
            "gemma4_26b_a4b_describer_load",
        ),
    ] {
        let refused =
            utility::admit_tiered_describer("candle", describer, "bf16", Some(40.0), Some(32.0));
        let refusal = refused.refusal().expect("an over-budget tier is refused");
        assert_eq!(refusal.binding_phase, stage_id);
        assert!(
            refusal
                .message
                .starts_with(&format!("{route_id} (bf16) refused")),
            "{}",
            refusal.message
        );
        let admitted =
            utility::admit_tiered_describer("candle", describer, "q4", Some(20.0), Some(32.0));
        let plan = admitted.admitted().expect("a tier that fits is admitted");
        assert_eq!(plan.route_id, route_id);
        assert_eq!(plan.binding_stage_id, stage_id);
    }
}

#[test]
fn sw7423_parse_windows_kib_output_handles_valid_and_invalid_inputs() {
    assert_eq!(
        budget::parse_windows_kib_output("67108864\r\n"),
        Some(64 * GIB)
    );
    assert_eq!(
        budget::parse_windows_kib_output("  33554432 \n"),
        Some(32 * GIB)
    );
    assert_eq!(budget::parse_windows_kib_output(""), None);
    assert_eq!(budget::parse_windows_kib_output("0\r\n"), None);
    assert_eq!(budget::parse_windows_kib_output("not-a-number"), None);
    assert_eq!(
        budget::parse_windows_kib_output(&u64::MAX.to_string()),
        None
    );
}

fn sample_mma3_minimum(
    model_id: &str,
    backend: &str,
    tier: &str,
    domain: BudgetDomain,
    minimum_bytes: u64,
    basis: EvidenceBasis,
    optimized_strategy: MemoryStrategy,
) -> sceneworks_core::admission::ComputedMinimum {
    let optimized_parameters = match optimized_strategy {
        MemoryStrategy::BoundedDecode => MemoryStrategyParameters {
            stage_residency: Some(true),
            decode_tile_edge: Some(512),
            decode_overlap: Some(64),
            ..Default::default()
        },
        MemoryStrategy::StagedResidency => MemoryStrategyParameters {
            stage_residency: Some(true),
            ..Default::default()
        },
        _ => MemoryStrategyParameters::default(),
    };
    sceneworks_core::admission::ComputedMinimum {
        job_kind: sceneworks_core::admission::MinimumJobKind::Image,
        model_id: model_id.to_owned(),
        tier: tier.to_owned(),
        backend: backend.to_owned(),
        domain,
        minimum_bytes,
        basis,
        source_anchor_id: None,
        reserve_rule: sceneworks_core::admission::MinimumReserveRule::BackendDefault,
        exact_replay_pinned: false,
        unpriced_overlay: false,
        optimized_strategy,
        optimized_parameters,
    }
}

/// SW-7419 / MMA-3 AC1 (MLX):
/// With the live budget 1 byte above a cell's minimum, an MLX residency weights-floor refusal and
/// an MLX request refusal under today's lane estimate are admitted with the optimized composition
/// and zero warning; 1 byte below the minimum still refuses where today's rule refuses.
#[test]
fn mma3_ac1_mlx_residency_weights_floor_and_request_admit_at_minimum_plus_one() {
    use super::image::*;
    let minimum_bytes = 8 * GIB;
    let minimum = sample_mma3_minimum(
        "flux1_dev",
        "mlx",
        "q4",
        BudgetDomain::UnifiedMemory,
        minimum_bytes,
        EvidenceBasis::Measured,
        MemoryStrategy::BoundedDecode,
    );

    // 1. MLX residency weights floor: legacy rejects (15 GiB total weights / 4 GiB text encoder =>
    //    11 GiB staged DiT > 10 GiB available after 2 GiB reserve on a 12 GiB Mac).
    let mac_budget = Some(crate::mlx_fit_gate::MlxMemoryBudget { total_gb: 12.0 });
    let legacy_residency =
        crate::mlx_fit_gate::decide_residency(15 * GIB, 4 * GIB, mac_budget, true);
    assert!(
        matches!(
            legacy_residency,
            crate::mlx_fit_gate::ResidencyOutcome::Reject { .. }
        ),
        "fixture must exercise a legacy MLX residency weights-floor rejection"
    );

    // At minimum + 1: admitted with Sequential residency (optimized composition), zero warning!
    let above = crate::mlx_fit_gate::decide_residency_with_minimum(
        15 * GIB,
        4 * GIB,
        mac_budget,
        true,
        2.0,
        Some(minimum_bytes + 1),
        Some(&minimum),
        None,
    );
    assert_eq!(
        above.outcome,
        crate::mlx_fit_gate::ResidencyOutcome::Sequential,
        "AC1: MLX residency weights floor at minimum + 1 must admit optimized sequential composition"
    );
    assert!(above.warning.is_none());

    // At minimum - 1: today's rule refuses => still refuses below minimum.
    let below = crate::mlx_fit_gate::decide_residency_with_minimum(
        15 * GIB,
        4 * GIB,
        mac_budget,
        true,
        2.0,
        Some(minimum_bytes - 1),
        Some(&minimum),
        None,
    );
    assert!(
        matches!(
            below.outcome,
            crate::mlx_fit_gate::ResidencyOutcome::Reject { .. }
        ),
        "below minimum where today's residency rule refuses must still refuse"
    );

    // 2. MLX Plan + Run admission: lane estimate prices 14 GiB while live budget is minimum + 1.
    let make_over_budget_mlx_eval = |live_budget_bytes: u64, cache_state: MemoryCacheState| {
        let total = 16 * GIB;
        let reserve = 2 * GIB;
        let committed = total
            .saturating_sub(reserve)
            .saturating_sub(live_budget_bytes);
        crate::mlx_fit_gate::MlxRequestEvaluation {
            memory: GenerationMemory::default(),
            prefix_kv_cache: None,
            decode_quality_decisions: Vec::new(),
            admitted_peak_bytes: 14 * GIB,
            process_limit_bytes: Some(total - reserve),
            equivalent_candidates: Vec::new(),
            context: sample_run_context(
                MemoryStrategy::Resident,
                MemoryStrategyParameters::default(),
                MemoryOptimizationAuthority::Estimated,
                total,
                committed,
                reserve,
                14 * GIB,
                cache_state,
            ),
        }
    };

    // Legacy Plan refuses 14 GiB on (minimum + 1) live budget.
    let plan_eval_above = make_over_budget_mlx_eval(minimum_bytes + 1, MemoryCacheState::Cold);
    assert!(
        admit_mlx_image_plan("flux1_dev", "q4", &plan_eval_above, None).is_err(),
        "fixture must refuse under legacy MLX Plan admission"
    );

    // Minimum-aware Plan at minimum + 1 admits with optimized composition, no warning, and stamps
    // minimumBytes / minimumBasis on AdmittedPlan (E5 single-writer contract).
    let plan_admitted =
        admit_mlx_image_plan_with_minimum("flux1_dev", "q4", plan_eval_above, None, Some(&minimum))
            .expect("AC1: MLX Plan at minimum + 1 must admit with optimized composition");
    assert_eq!(
        plan_admitted.admitted_plan.strategy,
        MemoryStrategy::BoundedDecode
    );
    assert_eq!(
        plan_admitted.admitted_plan.minimum_bytes,
        Some(minimum_bytes)
    );
    assert_eq!(
        plan_admitted.admitted_plan.minimum_basis,
        Some(EvidenceBasis::Measured)
    );
    assert!(plan_admitted.warning.is_none());

    // E5 single-writer check: stamping writes minimum metadata into advanced.memoryStrategy and
    // never puts memoryWarning into the payload.
    let mut advanced = serde_json::Map::new();
    stamp_memory_decision(&mut advanced, &plan_admitted.admitted_plan);
    let ms = advanced
        .get("memoryStrategy")
        .expect("advanced.memoryStrategy stamped");
    assert_eq!(
        ms.get("minimumBytes").and_then(serde_json::Value::as_u64),
        Some(minimum_bytes)
    );
    assert_eq!(
        ms.get("minimumBasis").and_then(serde_json::Value::as_str),
        Some("measured")
    );
    assert!(!advanced.contains_key("memoryWarning"));

    // Run at minimum + 1 also admits with optimized GenerationMemory controls enabled!
    let run_eval_above = make_over_budget_mlx_eval(minimum_bytes + 1, MemoryCacheState::Warm);
    let run_admitted = admit_mlx_image_run_with_minimum(
        &plan_admitted.admitted_plan,
        "flux1_dev",
        "q4",
        run_eval_above,
        MemoryCacheState::Warm,
        None,
        Some(&minimum),
    )
    .expect("AC1: MLX Run at minimum + 1 must admit with optimized composition");
    assert_eq!(
        run_admitted.admitted_plan.strategy,
        MemoryStrategy::BoundedDecode
    );
    assert!(run_admitted.evaluation.memory.stage_residency);
    assert!(run_admitted.evaluation.memory.tile_vae_decode);
    assert!(run_admitted.warning.is_none());

    // Plan at minimum - 1 refuses (legacy refuses & below minimum).
    let plan_eval_below = make_over_budget_mlx_eval(minimum_bytes - 1, MemoryCacheState::Cold);
    assert!(
        admit_mlx_image_plan_with_minimum(
            "flux1_dev",
            "q4",
            plan_eval_below,
            None,
            Some(&minimum),
        )
        .is_err(),
        "MLX Plan at minimum - 1 where legacy refuses must still refuse"
    );
}

/// SW-7419 / MMA-3 AC1 (Candle) + AC2 (Candle unmeasured Unknown tier below minimum):
/// - At `minimum + 1`, a Candle job that today's lane estimate refuses is admitted with the
///   optimized composition and no warning.
/// - At `minimum - 1`, an unmeasured Candle tier (admitted today as `Unknown`, `predicted_peak_gb:
///   None`) is NOT refused (zero new refusal) and emits a below-minimum `MemoryWarning` at Plan
///   (`Claim`) and Run (`Run`).
#[test]
fn mma3_ac1_and_ac2_candle_main_override_and_unmeasured_unknown_warning() {
    use super::image::*;
    let minimum_bytes = 8 * GIB;
    let minimum = sample_mma3_minimum(
        "sdxl",
        "candle",
        "bf16",
        BudgetDomain::DeviceVram,
        minimum_bytes,
        EvidenceBasis::AnchorDerived,
        MemoryStrategy::BoundedDecode,
    );
    let reserve_gb = 2.0;
    let reserve_bytes = 2 * GIB;

    let budget_for_live = |live_bytes: u64| crate::fit_gate::VramBudget {
        free_gb: (live_bytes + reserve_bytes) as f64 / crate::fit_gate::BYTES_PER_GIB,
        total_gb: 16.0,
    };

    // 1. AC1: Candle job whose lane estimate (14 GiB) exceeds live budget (`minimum + 1`).
    let over_ctx = sample_run_context(
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        MemoryOptimizationAuthority::Estimated,
        16 * GIB,
        6 * GIB - 1,
        reserve_bytes,
        14 * GIB,
        MemoryCacheState::Cold,
    );
    let budget_above = budget_for_live(minimum_bytes + 1);
    let plan_params_above = CandleImageAdmissionParams {
        engine_id: "sdxl",
        tier: "bf16",
        use_sequential: false,
        generation_memory: None,
        context: Some(&over_ctx),
        predicted_peak_gb: Some(14.0),
        admitted_peak_bytes: Some(14 * GIB),
        peak_includes_reserve: false,
        raw_budget: Some(budget_above),
        credited_budget: Some(budget_above),
        reclaimable_gb: 0.0,
        reserve_gb,
        cache_state: MemoryCacheState::Cold,
        exact_replay: None,
        equivalent_candidates: &[],
    };
    assert!(
        admit_candle_image_plan(&plan_params_above).is_err(),
        "fixture must refuse under legacy Candle Plan admission"
    );
    let admitted_above = admit_candle_image_plan_with_minimum(&plan_params_above, Some(&minimum))
        .expect("AC1: Candle Plan at minimum + 1 must admit with optimized composition");
    assert_eq!(
        admitted_above.admitted_plan.strategy,
        MemoryStrategy::BoundedDecode
    );
    assert!(admitted_above.use_sequential);
    assert!(admitted_above
        .generation_memory
        .is_some_and(|m| m.stage_residency && m.tile_vae_decode));
    assert_eq!(
        admitted_above.admitted_plan.minimum_bytes,
        Some(minimum_bytes)
    );
    assert_eq!(
        admitted_above.admitted_plan.minimum_basis,
        Some(EvidenceBasis::AnchorDerived)
    );
    assert!(admitted_above.warning.is_none());

    // Run at minimum + 1 also admits with optimized composition and no warning.
    let run_above = admit_candle_image_run_with_minimum(
        &admitted_above.admitted_plan,
        &CandleImageAdmissionParams {
            cache_state: MemoryCacheState::Warm,
            ..plan_params_above
        },
        Some(&minimum),
    )
    .expect("AC1: Candle Run at minimum + 1 must admit with optimized composition");
    assert_eq!(
        run_above.admitted_plan.strategy,
        MemoryStrategy::BoundedDecode
    );
    assert!(run_above.warning.is_none());

    // Below minimum (`minimum - 1`) where legacy refuses => still refuses!
    let budget_below = budget_for_live(minimum_bytes - 1);
    let plan_params_below = CandleImageAdmissionParams {
        raw_budget: Some(budget_below),
        credited_budget: Some(budget_below),
        ..plan_params_above
    };
    assert!(
        admit_candle_image_plan_with_minimum(&plan_params_below, Some(&minimum)).is_err(),
        "Candle Plan at minimum - 1 where legacy refuses must still refuse"
    );

    // 2. AC2: Candle job on an unmeasured tier (`predicted_peak_gb: None`, admitted today as
    //    `Unknown`) at `minimum - 1` MUST NOT be refused — runs with the warning!
    let unknown_params_below = CandleImageAdmissionParams {
        engine_id: "sdxl",
        tier: "q4",
        use_sequential: false,
        generation_memory: None,
        context: None,
        predicted_peak_gb: None,
        admitted_peak_bytes: None,
        peak_includes_reserve: true,
        raw_budget: Some(budget_below),
        credited_budget: Some(budget_below),
        reclaimable_gb: 0.0,
        reserve_gb,
        cache_state: MemoryCacheState::Cold,
        exact_replay: None,
        equivalent_candidates: &[],
    };
    let unknown_plan = admit_candle_image_plan_with_minimum(&unknown_params_below, Some(&minimum))
        .expect("AC2: unmeasured Candle tier below minimum must NOT be refused");
    let claim_warning = unknown_plan
        .warning
        .as_ref()
        .expect("AC2: unmeasured Candle tier below minimum must emit Claim warning");
    assert_eq!(claim_warning.phase, MemoryWarningPhase::Claim);
    assert_eq!(claim_warning.minimum_bytes, minimum_bytes);
    assert_eq!(claim_warning.budget_bytes, minimum_bytes - 1);
    assert_eq!(claim_warning.basis, EvidenceBasis::AnchorDerived);

    // Run phase also admits with Run-phase warning (zero new refusal).
    let unknown_run = admit_candle_image_run_with_minimum(
        &unknown_plan.admitted_plan,
        &CandleImageAdmissionParams {
            cache_state: MemoryCacheState::Warm,
            ..unknown_params_below
        },
        Some(&minimum),
    )
    .expect("AC2: unmeasured Candle Run below minimum must NOT be refused");
    let run_warning = unknown_run
        .warning
        .as_ref()
        .expect("AC2: unmeasured Candle Run below minimum must emit Run warning");
    assert_eq!(run_warning.phase, MemoryWarningPhase::Run);
    assert_eq!(run_warning.minimum_bytes, minimum_bytes);

    // Same unmeasured tier at `minimum + 1`: admitted with NO warning.
    let unknown_above = admit_candle_image_plan_with_minimum(
        &CandleImageAdmissionParams {
            raw_budget: Some(budget_above),
            credited_budget: Some(budget_above),
            ..unknown_params_below
        },
        Some(&minimum),
    )
    .expect("unmeasured tier above minimum admits");
    assert!(unknown_above.warning.is_none());
}

/// SW-7419 / MMA-3 (E5 replay pin invariance + §6 posture invariant):
/// - Replay pins (`exact_replay_memory_pin`) keep today's exact refusal/admit behaviour unchanged,
///   even at `minimum + 1`.
/// - `admission/image.rs` preserves `RouteFailurePolicy::legacy_ordinary()` unchanged (§6).
#[test]
fn mma3_e5_exact_replay_pin_invariance_and_section6_legacy_ordinary_preserved() {
    use super::image::*;
    let minimum_bytes = 8 * GIB;
    let mut minimum = sample_mma3_minimum(
        "flux1_dev",
        "mlx",
        "q4",
        BudgetDomain::UnifiedMemory,
        minimum_bytes,
        EvidenceBasis::Measured,
        MemoryStrategy::BoundedDecode,
    );
    let pin = ExactReplayPin::for_strategy(MemoryStrategy::Resident);

    // MLX residency weights floor with replay pin keeps legacy Reject even at minimum + 1.
    let pinned_res = crate::mlx_fit_gate::decide_residency_with_minimum(
        15 * GIB,
        4 * GIB,
        Some(crate::mlx_fit_gate::MlxMemoryBudget { total_gb: 12.0 }),
        true,
        2.0,
        Some(minimum_bytes + 1),
        Some(&minimum),
        Some(&pin),
    );
    assert!(
        matches!(
            pinned_res.outcome,
            crate::mlx_fit_gate::ResidencyOutcome::Reject { .. }
        ),
        "E5: exact replay pin must keep legacy residency rejection unchanged even at minimum + 1"
    );
    assert!(pinned_res.warning.is_none());

    // Candle Plan with replay pin keeps legacy Refusal unchanged even at minimum + 1.
    minimum.backend = "candle".to_owned();
    minimum.domain = BudgetDomain::DeviceVram;
    minimum.exact_replay_pinned = true;
    let budget_above = crate::fit_gate::VramBudget {
        free_gb: (minimum_bytes + 1 + 2 * GIB) as f64 / crate::fit_gate::BYTES_PER_GIB,
        total_gb: 16.0,
    };
    let over_ctx = sample_run_context(
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        MemoryOptimizationAuthority::Calibrated,
        16 * GIB,
        6 * GIB - 1,
        2 * GIB,
        14 * GIB,
        MemoryCacheState::Cold,
    );
    let pinned_candle = admit_candle_image_plan_with_minimum(
        &CandleImageAdmissionParams {
            engine_id: "sdxl",
            tier: "bf16",
            use_sequential: false,
            generation_memory: None,
            context: Some(&over_ctx),
            predicted_peak_gb: Some(14.0),
            admitted_peak_bytes: Some(14 * GIB),
            peak_includes_reserve: false,
            raw_budget: Some(budget_above),
            credited_budget: Some(budget_above),
            reclaimable_gb: 0.0,
            reserve_gb: 2.0,
            cache_state: MemoryCacheState::Cold,
            exact_replay: Some(&pin),
            equivalent_candidates: &[],
        },
        Some(&minimum),
    );
    assert!(
        pinned_candle.is_err(),
        "E5: exact replay pin must keep legacy Candle refusal unchanged even at minimum + 1"
    );

    // §6: `RouteFailurePolicy::legacy_ordinary()` MUST remain unchanged in `admission/image.rs`.
    let image_rs = include_str!("image.rs");
    let legacy_ordinary_count = image_rs
        .matches("RouteFailurePolicy::legacy_ordinary()")
        .count();
    assert!(
        legacy_ordinary_count >= 2,
        "§6: admission/image.rs must keep RouteFailurePolicy::legacy_ordinary() unchanged for MLX and Candle bridges (found {legacy_ordinary_count})"
    );
}

/// SW-7419 / MMA-3 full route-family coverage matrix:
/// Exercises every remaining image route family at `minimum + 1` (admit without refusal/warning)
/// and `minimum - 1` (refuse ONLY where today's rule refuses; warn where today's rule admits;
/// never override structural / missing-calibration / probe-unavailable / domain-mismatched cases).
#[test]
fn mma3_all_16_image_route_families_minimum_plus_one_and_minus_one() {
    use super::image::*;
    let min_bytes = 8 * GIB;
    let candle_min = sample_mma3_minimum(
        "sdxl",
        "candle",
        "bf16",
        BudgetDomain::DeviceVram,
        min_bytes,
        EvidenceBasis::AnchorDerived,
        MemoryStrategy::StagedResidency,
    );
    let mlx_min = sample_mma3_minimum(
        "minimax_h3_image",
        "mlx",
        "q4",
        BudgetDomain::UnifiedMemory,
        min_bytes,
        EvidenceBasis::Measured,
        MemoryStrategy::StagedResidency,
    );

    // 1. MLX bespoke edit & control (`admit_mlx_bespoke_request_with_minimum`):
    let mlx_bespoke_above = admit_mlx_bespoke_request_with_minimum(
        "flux1_control",
        "q4",
        Some(14 * GIB),
        Some(min_bytes + 1),
        EvidenceBasis::Measured,
        Some(&mlx_min),
        None,
    );
    assert!(mlx_bespoke_above.decision.admitted().is_some());
    assert!(mlx_bespoke_above.warning.is_none());
    let mlx_bespoke_below = admit_mlx_bespoke_request_with_minimum(
        "flux1_control",
        "q4",
        Some(14 * GIB),
        Some(min_bytes - 1),
        EvidenceBasis::Measured,
        Some(&mlx_min),
        None,
    );
    assert!(mlx_bespoke_below.decision.refusal().is_some());

    // 2. MLX residency policy bridge (`admit_mlx_residency_policy_with_minimum`):
    let mlx_res_above = admit_mlx_residency_policy_with_minimum(
        "flux1_dev",
        Some(14.0),
        Some(12.0),
        true,
        Some(10.0),
        Some(min_bytes + 1),
        Some(&mlx_min),
        None,
    );
    assert!(mlx_res_above.decision.admitted().is_some());
    assert!(mlx_res_above.warning.is_none());
    let mlx_res_below = admit_mlx_residency_policy_with_minimum(
        "flux1_dev",
        Some(14.0),
        Some(12.0),
        true,
        Some(10.0),
        Some(min_bytes - 1),
        Some(&mlx_min),
        None,
    );
    assert!(mlx_res_below.decision.refusal().is_some());

    // 3. Candle bespoke shared ladder / image detail (`admit_candle_bespoke_shared_ladder_with_minimum`):
    let bespoke_ladder_above = admit_candle_bespoke_shared_ladder_with_minimum(
        "sdxl",
        "bf16",
        Some(14 * GIB),
        Some(min_bytes + 1),
        EvidenceBasis::AnchorDerived,
        Some(&candle_min),
        None,
    );
    assert!(bespoke_ladder_above.decision.admitted().is_some());
    assert!(bespoke_ladder_above.warning.is_none());
    let bespoke_ladder_below = admit_candle_bespoke_shared_ladder_with_minimum(
        "sdxl",
        "bf16",
        Some(14 * GIB),
        Some(min_bytes - 1),
        EvidenceBasis::AnchorDerived,
        Some(&candle_min),
        None,
    );
    assert!(bespoke_ladder_below.decision.refusal().is_some());
    // Unpriced structural refusal (needed_bytes: None) is NEVER overridden by minimum!
    let bespoke_unpriced = admit_candle_bespoke_shared_ladder_with_minimum(
        "sdxl",
        "bf16",
        None,
        Some(min_bytes + 1),
        EvidenceBasis::Unpriced,
        Some(&candle_min),
        None,
    );
    assert!(bespoke_unpriced.decision.refusal().is_some());

    // 4. Candle bespoke base floor (`admit_candle_base_load_with_minimum`):
    let base_above = admit_candle_base_load_with_minimum(
        "sdxl",
        "bf16",
        Some(14.0),
        Some(12.0),
        true,
        Some(10.0),
        Some(min_bytes + 1),
        EvidenceBasis::Floor,
        Some(&candle_min),
        None,
    );
    assert!(base_above.decision.admitted().is_some());
    assert!(base_above.warning.is_none());
    let base_below = admit_candle_base_load_with_minimum(
        "sdxl",
        "bf16",
        Some(14.0),
        Some(12.0),
        true,
        Some(10.0),
        Some(min_bytes - 1),
        EvidenceBasis::Floor,
        Some(&candle_min),
        None,
    );
    assert!(base_below.decision.refusal().is_some());

    // 5. Candle conditioning gate (`admit_candle_conditioning_floor_with_minimum`):
    let cond_above = admit_candle_conditioning_floor_with_minimum(
        "flux1_control",
        Some(14.0),
        Some(10.0),
        Some(min_bytes + 1),
        Some(&candle_min),
        None,
    );
    assert!(cond_above.decision.admitted().is_some());
    assert!(cond_above.warning.is_none());
    let cond_below = admit_candle_conditioning_floor_with_minimum(
        "flux1_control",
        Some(14.0),
        Some(10.0),
        Some(min_bytes - 1),
        Some(&candle_min),
        None,
    );
    assert!(cond_below.decision.refusal().is_some());

    // 6. Candle Krea control floor-first (`admit_candle_krea_control_floor_first_with_minimum`):
    //    Preserves FloorFirst: floor refusal + ladder refusal overridden at minimum + 1, refused at
    //    minimum - 1.
    let krea_above = admit_candle_krea_control_floor_first_with_minimum(
        "krea_control",
        Some(14.0),
        Some(16.0),
        Some(10.0),
        Some(min_bytes + 1),
        Some(&candle_min),
        None,
    );
    assert!(krea_above.decision.admitted().is_some());
    assert!(krea_above.warning.is_none());
    let krea_below = admit_candle_krea_control_floor_first_with_minimum(
        "krea_control",
        Some(14.0),
        Some(16.0),
        Some(10.0),
        Some(min_bytes - 1),
        Some(&candle_min),
        None,
    );
    assert!(krea_below.decision.refusal().is_some());

    // 7. Imported checkpoint warm workspace (DeviceVram) + phase host RAM (HostRam domain isolation):
    let warm_above = admit_imported_warm_workspace_with_minimum(
        "sdxl_imported",
        14 * GIB,
        Some(10.0),
        Some(min_bytes + 1),
        Some(&candle_min),
        None,
    );
    assert!(warm_above.decision.admitted().is_some());
    let warm_below = admit_imported_warm_workspace_with_minimum(
        "sdxl_imported",
        14 * GIB,
        Some(10.0),
        Some(min_bytes - 1),
        Some(&candle_min),
        None,
    );
    assert!(warm_below.decision.refusal().is_some());
    // HostRam vs DeviceVram discrete domain isolation: a DeviceVram minimum MUST NEVER override a
    // HostRam refusal!
    let host_ram_isolated = admit_imported_phase_host_ram_with_minimum(
        "krea_multiphase",
        14 * GIB,
        Some(min_bytes + 1),
        Some(&candle_min),
        None,
    );
    assert!(
        host_ram_isolated.decision.refusal().is_some(),
        "discrete DeviceVram minimum must NEVER override a HostRam phase refusal"
    );

    // 8. MOSS image (`admit_moss_image_with_minimum` & `select_moss_fitting_batch_with_minimum`):
    let moss_budget_above = gen_core::MemoryBudget {
        total_bytes: 16 * GIB,
        committed_bytes: 6 * GIB - 1,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 2 * GIB,
    };
    let moss_budget_below = gen_core::MemoryBudget {
        total_bytes: 16 * GIB,
        committed_bytes: 6 * GIB + 1,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 2 * GIB,
    };
    assert_eq!(moss_budget_above.effective_bytes(), min_bytes + 1);
    assert_eq!(moss_budget_below.effective_bytes(), min_bytes - 1);
    let moss_above = admit_moss_image_with_minimum(
        "candle",
        14 * GIB,
        0,
        moss_budget_above,
        Some(&candle_min),
        None,
    );
    assert!(moss_above.decision.admitted().is_some());
    let moss_below = admit_moss_image_with_minimum(
        "candle",
        14 * GIB,
        0,
        moss_budget_below,
        Some(&candle_min),
        None,
    );
    assert!(moss_below.decision.refusal().is_some());
    let moss_batch_above = select_moss_fitting_batch_with_minimum(
        "candle",
        &[14 * GIB, 20 * GIB],
        2,
        0,
        moss_budget_above,
        Some(&candle_min),
        None,
    )
    .expect("MOSS batch at minimum + 1 must admit single image via minimum override");
    assert_eq!(moss_batch_above.0, 1);

    // 9. InstantID (`admit_instantid_with_minimum`):
    let instantid_above = admit_instantid_with_minimum(
        "candle",
        "bf16",
        true,
        14 * GIB,
        Some(min_bytes + 1),
        Some(&candle_min),
        None,
    );
    assert!(instantid_above.decision.admitted().is_some());
    let instantid_below = admit_instantid_with_minimum(
        "candle",
        "bf16",
        true,
        14 * GIB,
        Some(min_bytes - 1),
        Some(&candle_min),
        None,
    );
    assert!(instantid_below.decision.refusal().is_some());
    // Missing calibration is a structural refusal and MUST NEVER be overridden even at minimum + 1!
    let instantid_no_cal = admit_instantid_with_minimum(
        "candle",
        "bf16",
        false,
        4 * GIB,
        Some(min_bytes + 1),
        Some(&candle_min),
        None,
    );
    assert!(
        instantid_no_cal.decision.refusal().is_some(),
        "structural missing-calibration InstantID refusal must never be overridden"
    );

    // 10. SenseNova direct (MLX & Candle):
    let sn_mlx_above = utility::admit_sensenova_direct_with_minimum(
        "mlx",
        "q4",
        Some(14.0),
        Some(10.0),
        Some(min_bytes + 1),
        Some(&mlx_min),
        None,
    );
    assert!(sn_mlx_above.decision.admitted().is_some());
    let sn_candle_below = utility::admit_sensenova_direct_with_minimum(
        "candle",
        "bf16",
        Some(14.0),
        Some(10.0),
        Some(min_bytes - 1),
        Some(&candle_min),
        None,
    );
    assert!(sn_candle_below.decision.refusal().is_some());

    // 11. Iris restoration (`admit_iris_restoration_with_minimum`):
    let iris_restore_above = utility::admit_iris_restoration_with_minimum(
        "mlx",
        14.0,
        2.0,
        Some(10.0),
        Some(min_bytes + 1),
        Some(&mlx_min),
        None,
    );
    assert!(iris_restore_above.decision.admitted().is_some());
    let iris_restore_below = utility::admit_iris_restoration_with_minimum(
        "mlx",
        14.0,
        2.0,
        Some(10.0),
        Some(min_bytes - 1),
        Some(&mlx_min),
        None,
    );
    assert!(iris_restore_below.decision.refusal().is_some());

    // 12. Iris depth (`admit_iris_depth_with_minimum`):
    let depth_above = utility::admit_iris_depth_with_minimum(
        "candle",
        14.0,
        Some(10.0),
        Some(min_bytes + 1),
        Some(&candle_min),
        None,
    );
    assert!(depth_above.decision.admitted().is_some());
    let depth_below = utility::admit_iris_depth_with_minimum(
        "candle",
        14.0,
        Some(10.0),
        Some(min_bytes - 1),
        Some(&candle_min),
        None,
    );
    assert!(depth_below.decision.refusal().is_some());
    // Probe-unavailable fail-closed posture MUST NEVER be overridden (E10)!
    let depth_probe_unavail =
        utility::admit_iris_depth_with_minimum("candle", 14.0, None, None, Some(&candle_min), None);
    assert_eq!(
        depth_probe_unavail
            .decision
            .refusal()
            .map(|r| r.reason_code.as_str()),
        Some("budget_probe_unavailable")
    );

    // 13. DLSS 5 (`admit_dlss5_with_minimum`):
    let dlss_above = utility::admit_dlss5_with_minimum(
        14.0,
        Some(10.0),
        Some(min_bytes + 1),
        Some(&candle_min),
        None,
    );
    assert!(dlss_above.decision.admitted().is_some());
    let dlss_below = utility::admit_dlss5_with_minimum(
        14.0,
        Some(10.0),
        Some(min_bytes - 1),
        Some(&candle_min),
        None,
    );
    assert!(dlss_below.decision.refusal().is_some());

    // 14. StarVector (`admit_starvector_memory_with_minimum`):
    let sv_above = utility::admit_starvector_memory_with_minimum(
        "starvector_8b",
        "mlx",
        14 * GIB,
        Some(min_bytes + 1),
        Some(&mlx_min),
        None,
    );
    assert!(sv_above.decision.admitted().is_some());
    let sv_below = utility::admit_starvector_memory_with_minimum(
        "starvector_8b",
        "mlx",
        14 * GIB,
        Some(min_bytes - 1),
        Some(&mlx_min),
        None,
    );
    assert!(sv_below.decision.refusal().is_some());
    // StarVector probe-unavailable fail-closed posture MUST NEVER be overridden (E10)!
    let sv_probe_unavail = utility::admit_starvector_memory_with_minimum(
        "starvector_8b",
        "mlx",
        14 * GIB,
        None,
        Some(&mlx_min),
        None,
    );
    assert_eq!(
        sv_probe_unavail
            .decision
            .refusal()
            .map(|r| r.reason_code.as_str()),
        Some("budget_probe_unavailable")
    );
}

/// SW-7419 review finding 5: when live budget is strictly below the cell minimum and today's
/// legacy rule admits a *shallower* optimized strategy (e.g. `StagedResidency`),
/// `apply_image_minimum_policy` must upgrade it all the way to the cell's full optimized
/// composition (`BoundedTransformerResidency`) with updated `parameters` and `plan_digest`.
#[test]
fn mma3_below_minimum_upgrades_shallower_staged_residency_to_full_optimized() {
    use super::image::apply_image_minimum_policy;
    use sceneworks_core::admission::{
        AdmissionDecision, AdmissionPhase, AdmittedPlan, BudgetDomain, EvidenceBasis,
        MemoryWarningPhase,
    };

    let min_bytes = 12 * GIB;
    let opt_params = MemoryStrategyParameters {
        stage_residency: Some(true),
        decode_tile_edge: Some(512),
        attention_chunk_size: Some(1024),
        transformer_window_size: Some(4),
        ..Default::default()
    };
    let mut minimum = sample_mma3_minimum(
        "flux2_dev",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        min_bytes,
        EvidenceBasis::Measured,
        MemoryStrategy::BoundedTransformerResidency,
    );
    minimum.optimized_parameters = opt_params;

    let staged_params = MemoryStrategyParameters {
        stage_residency: Some(true),
        ..Default::default()
    };
    let mut domain_peaks = std::collections::BTreeMap::new();
    domain_peaks.insert(BudgetDomain::DeviceVram, 10 * GIB);
    let staged_digest = AdmittedPlan::compute_plan_digest(
        "flux2_dev",
        "candle",
        "q4",
        MemoryStrategy::StagedResidency,
        &staged_params,
        None,
        EvidenceBasis::Measured,
        &domain_peaks,
        false,
    );
    let legacy_plan = AdmittedPlan {
        route_id: "flux2_dev".to_owned(),
        backend: "candle".to_owned(),
        phase: AdmissionPhase::Plan,
        tier: "q4".to_owned(),
        strategy: MemoryStrategy::StagedResidency,
        parameters: staged_params,
        parameter_summary: format!("{staged_params:?}"),
        selected_feature_id: None,
        evidence_basis: EvidenceBasis::Measured,
        binding_domain: BudgetDomain::DeviceVram,
        binding_stage_id: "legacy_staged".to_owned(),
        domain_peaks,
        priced_peak_bytes: 10 * GIB,
        budget_snapshot: None,
        unpriced_legacy_admitted: false,
        reselected_at_run: false,
        skipped_non_equivalent: Vec::new(),
        plan_digest: staged_digest.clone(),
        minimum_bytes: None,
        minimum_basis: None,
    };

    let resolved = apply_image_minimum_policy(
        AdmissionDecision::Admit(legacy_plan),
        "flux2_dev",
        "candle",
        "q4",
        BudgetDomain::DeviceVram,
        AdmissionPhase::Plan,
        MemoryWarningPhase::Claim,
        MemoryCacheState::Cold,
        Some(&minimum),
        Some(min_bytes - 1),
        None,
        None,
        true,
        None,
    );
    let admitted = resolved
        .decision
        .admitted()
        .expect("below minimum where legacy admits must still admit");
    assert_eq!(
        admitted.strategy,
        MemoryStrategy::BoundedTransformerResidency,
        "shallower StagedResidency plan below minimum must upgrade to full BoundedTransformerResidency"
    );
    assert_eq!(admitted.parameters, opt_params);
    assert_ne!(
        admitted.plan_digest, staged_digest,
        "plan_digest must be recomputed after upgrading strategy"
    );
    assert!(
        resolved.warning.is_some(),
        "below-minimum upgrade must emit a MemoryWarning"
    );
}

/// SW-7419 review finding 8: MLX `Evidence` path evaluations carry `foreign_reserve_bytes` in
/// `evaluation.context.budget.reserved_headroom_bytes`, which can be much larger than
/// `mlx_unified_reserve_bytes`. `admit_mlx_image_plan_with_minimum` and
/// `admit_mlx_image_run_with_minimum` must resolve `live_budget_bytes` using
/// `mlx_unified_reserve_bytes` resolved through `minimum.reserve_rule`, matching
/// `mlx_fit_gate/request.rs`, API submit, and the pre-guard.
#[test]
fn mma3_mlx_evidence_path_reserve_aligns_with_unified_reserve() {
    use super::image::{admit_mlx_image_plan_with_minimum, admit_mlx_image_run_with_minimum};
    use sceneworks_core::admission::BudgetDomain;

    let minimum_bytes = 12 * GIB;
    let minimum = sample_mma3_minimum(
        "flux1_dev",
        "mlx",
        "q4",
        BudgetDomain::UnifiedMemory,
        minimum_bytes,
        EvidenceBasis::Measured,
        MemoryStrategy::BoundedDecode,
    );
    // Host has 16 GiB total, 1 GiB committed, standard unified reserve is 2 GiB =>
    // standard-reserve live budget = 13 GiB (>= 12 GiB minimum!).
    // Evidence path puts a 6 GiB foreign_reserve_bytes into `budget.reserved_headroom_bytes`,
    // making raw `budget.effective_bytes()` = 9 GiB (< 12 GiB minimum) and causing legacy refusal
    // against a 14 GiB candidate.
    let total = 16 * GIB;
    let committed = GIB;
    let foreign_reserve = 6 * GIB;
    let make_evidence_eval =
        |cache_state: MemoryCacheState| crate::mlx_fit_gate::MlxRequestEvaluation {
            memory: GenerationMemory::default(),
            prefix_kv_cache: None,
            decode_quality_decisions: Vec::new(),
            admitted_peak_bytes: 14 * GIB,
            process_limit_bytes: Some(total - foreign_reserve),
            equivalent_candidates: Vec::new(),
            context: sample_run_context(
                MemoryStrategy::Resident,
                MemoryStrategyParameters::default(),
                MemoryOptimizationAuthority::Calibrated,
                total,
                committed,
                foreign_reserve,
                14 * GIB,
                cache_state,
            ),
        };

    let plan_admitted = admit_mlx_image_plan_with_minimum(
        "flux1_dev",
        "q4",
        make_evidence_eval(MemoryCacheState::Cold),
        None,
        Some(&minimum),
    )
    .expect("standard-reserve live budget (13 GiB) >= 12 GiB minimum must admit via D4 override");
    assert_eq!(
        plan_admitted.admitted_plan.strategy,
        MemoryStrategy::BoundedDecode
    );
    assert!(
        plan_admitted.warning.is_none(),
        "standard-reserve live budget covers minimum, so no warning should be emitted"
    );

    let run_admitted = admit_mlx_image_run_with_minimum(
        &plan_admitted.admitted_plan,
        "flux1_dev",
        "q4",
        make_evidence_eval(MemoryCacheState::Warm),
        MemoryCacheState::Warm,
        None,
        Some(&minimum),
    )
    .expect("Run must also align reserve with mlx_unified_reserve_bytes");
    assert_eq!(
        run_admitted.admitted_plan.strategy,
        MemoryStrategy::BoundedDecode
    );
    assert!(run_admitted.warning.is_none());
}

/// SW-7505: only memory refusals become `AdmissionRefused` (and record `admissionRefusal`); an
/// invalid pricing plan or an out-of-envelope geometry stays an ordinary `InvalidPayload`.
#[test]
fn only_memory_refusals_become_typed_admission_refusals() {
    let memory = [
        AdmissionRefusal::insufficient_memory(
            "route",
            "q4",
            AdmissionPhase::Plan,
            "load",
            BudgetDomain::DeviceVram,
            9,
            4,
            0,
            Vec::new(),
            Vec::new(),
        ),
        AdmissionRefusal::probe_unavailable(
            "route",
            AdmissionPhase::Run,
            BudgetDomain::HostRam,
            Vec::new(),
            Vec::new(),
            "probe failed",
        ),
    ];
    for refusal in memory {
        let reason = refusal.reason_code.clone();
        assert!(
            matches!(
                refusal_to_worker_error(refusal),
                WorkerError::AdmissionRefused(_)
            ),
            "{reason}"
        );
    }
    let invalid_plan = AdmissionRefusal::invalid_plan(
        "route",
        AdmissionPhase::Plan,
        BudgetDomain::DeviceVram,
        "no rungs",
    );
    let geometry = AdmissionRefusal::geometry_envelope(
        AdmissionPhase::Plan,
        BudgetDomain::DeviceVram,
        "too wide",
    );
    for refusal in [invalid_plan, geometry] {
        let message = refusal.message.clone();
        assert!(
            matches!(refusal_to_worker_error(refusal), WorkerError::InvalidPayload(m) if m == message),
            "{message}"
        );
    }
}

#[test]
fn request_overlay_bytes_for_minimum_includes_unsized_adapters_in_mixed_stacks() {
    use crate::admission::image::request_overlay_bytes_for_minimum;
    use gen_core::{AdapterKind, AdapterSpec, LoadSpec, WeightsSource};

    let dir = tempfile::tempdir().expect("tempdir");
    let sized_path = dir.path().join("sized.safetensors");
    let legacy_path = dir.path().join("legacy.safetensors");
    std::fs::write(&sized_path, vec![0_u8; 1_024]).expect("write sized adapter");
    std::fs::write(&legacy_path, vec![0_u8; 2_560]).expect("write legacy adapter");

    let mut spec = LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf()));
    spec.adapters = vec![
        AdapterSpec {
            path: sized_path.clone(),
            scale: 1.0,
            kind: AdapterKind::Lora,
            pass_scales: None,
            moe_expert: None,
        },
        AdapterSpec {
            path: legacy_path.clone(),
            scale: 1.0,
            kind: AdapterKind::Lora,
            pass_scales: None,
            moe_expert: None,
        },
    ];

    // 1. All-sized stack uses request metadata directly without touching spec.
    let all_sized = vec![
        serde_json::json!({ "id": "a", "sizeBytes": 4_096 }),
        serde_json::json!({ "id": "b", "fileSizeBytes": 8_192 }),
    ];
    assert_eq!(
        request_overlay_bytes_for_minimum(&all_sized, Some(&spec)),
        4_096 + 8_192
    );

    // 2. Mixed stack: first entry has sizeBytes, second legacy entry omits size metadata.
    //    Must include BOTH the sized adapter and the legacy adapter from LoadSpec.
    let mixed = vec![
        serde_json::json!({ "id": "sized", "sizeBytes": 1_024 }),
        serde_json::json!({ "id": "legacy" }),
    ];
    assert_eq!(
        request_overlay_bytes_for_minimum(&mixed, Some(&spec)),
        1_024 + 2_560
    );

    // 3. Mixed stack where the sized entry is not on disk (only request metadata knows its size)
    //    while the second entry is a legacy adapter resolved from LoadSpec.
    let mut partial_spec = LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf()));
    partial_spec.adapters = vec![
        AdapterSpec {
            path: dir.path().join("missing.safetensors"),
            scale: 1.0,
            kind: AdapterKind::Lora,
            pass_scales: None,
            moe_expert: None,
        },
        AdapterSpec {
            path: legacy_path,
            scale: 1.0,
            kind: AdapterKind::Lora,
            pass_scales: None,
            moe_expert: None,
        },
    ];
    let mixed_with_metadata_only_first = vec![
        serde_json::json!({ "id": "catalog", "sizeBytes": 4_096 }),
        serde_json::json!({ "id": "legacy" }),
    ];
    assert_eq!(
        request_overlay_bytes_for_minimum(&mixed_with_metadata_only_first, Some(&partial_spec)),
        4_096 + 2_560
    );

    // 4. All-unsized legacy stack falls back to full LoadSpec adapter total.
    let all_unsized = vec![
        serde_json::json!({ "id": "a" }),
        serde_json::json!({ "id": "b" }),
    ];
    assert_eq!(
        request_overlay_bytes_for_minimum(&all_unsized, Some(&spec)),
        1_024 + 2_560
    );

    // 5. Mixed stack without a LoadSpec still preserves the known request-level sizes.
    assert_eq!(request_overlay_bytes_for_minimum(&mixed, None), 1_024);
}

/// Codex PR #3665 P1 finding (`#4890744969`): a Candle Krea Turbo request with a LoRA forbids
/// transformer block streaming (`krea_streamed_blocks_adapter_evidence` -> `allow_streamed_blocks
/// = false`). When the live VRAM budget lies between the packaged streamed-blocks cell minimum and
/// the supported resident/staged peak, the shared minimum-selection path must preserve the adapter
/// composition restriction instead of overriding the refusal with `BoundedTransformerResidency`.
#[test]
fn krea_turbo_lora_minimum_override_preserves_adapter_composition_restriction() {
    use super::image::{
        admit_candle_image_plan_passes_with_minimum, apply_candle_minimum_override,
        select_candle_minimum_override, AllowedMemoryStrategies,
    };
    use sceneworks_core::admission::{
        compute_image_cell_minimum, ImageCellMinimumRequest, MinimumResolution,
    };
    use sceneworks_core::memory_anchor::packaged_memory_anchors;

    let store = packaged_memory_anchors().expect("packaged memory anchors");
    let lora_adapter_bytes: u64 = 512 * 1024 * 1024; // 0.5 GiB LoRA residual
    let MinimumResolution::Resolved(krea_minimum) = compute_image_cell_minimum(
        &ImageCellMinimumRequest {
            model_id: "krea_2_turbo",
            imported_family: None,
            imported_weight_bytes: None,
            imported_transformer_only: false,
            backend: "candle",
            tier: "q4",
            width: 1024,
            height: 1024,
            batch: 1,
            reference_count: 0,
            overlay_bytes: lora_adapter_bytes,
            mode: "text_to_image",
            exact_replay_pinned: false,
            unpriced_overlay: false,
        },
        store,
    ) else {
        panic!("packaged store must resolve a krea_2_turbo:candle:q4 cell minimum");
    };
    assert_eq!(
        krea_minimum.optimized_strategy,
        MemoryStrategy::BoundedTransformerResidency,
        "krea_2_turbo:candle:q4 optimized anchor uses streamed transformer blocks"
    );

    // Choose a live budget strictly between the streamed cell minimum (+ reserve) and the
    // supported non-streamed staged/resident peak.
    let streamed_min_gb = krea_minimum.minimum_bytes as f64 / crate::fit_gate::BYTES_PER_GIB;
    let reserve_gb = 2.0;
    let supported_staged_peak_gb = streamed_min_gb + 5.0;
    let between_free_gb = streamed_min_gb + reserve_gb + 1.0; // effective = streamed_min + 1 GiB < supported_staged_peak_gb
    let between_budget = crate::fit_gate::VramBudget {
        free_gb: between_free_gb,
        total_gb: 24.0,
    };
    let between_live_budget_bytes =
        crate::admission::budget::gib_to_bytes_rounded(between_free_gb - reserve_gb);
    assert!(between_live_budget_bytes >= krea_minimum.minimum_bytes);
    assert!(between_free_gb - reserve_gb < supported_staged_peak_gb);

    // 1. Krea Turbo + LoRA (`allow_streamed_blocks = false`): the streamed-blocks cell minimum is
    //    NOT executable and must NOT override the refusal.
    let lora_allowed = AllowedMemoryStrategies::for_candle_image(true, false);
    assert!(!lora_allowed.allows_minimum(&krea_minimum));
    assert!(
        select_candle_minimum_override(
            Some(&krea_minimum),
            Some(between_live_budget_bytes),
            false,
            lora_allowed,
        )
        .is_none(),
        "disallowed BoundedTransformerResidency minimum must not be selected for Krea + LoRA"
    );
    let mut gen_mem: Option<GenerationMemory> = None;
    let mut adapted_peak_gb: Option<f64> = None;
    let mut admitted_peak_bytes: Option<u64> = None;
    let mut peak_includes_reserve = true;
    assert_eq!(
        apply_candle_minimum_override(
            &krea_minimum,
            lora_allowed,
            &mut gen_mem,
            &mut adapted_peak_gb,
            &mut admitted_peak_bytes,
            &mut peak_includes_reserve,
        ),
        None,
        "apply_candle_minimum_override must decline when BoundedTransformerResidency is disallowed"
    );
    assert!(
        gen_mem.is_none(),
        "declined override must not enable stream_transformer_blocks"
    );

    let staged_mem = GenerationMemory {
        stage_residency: true,
        ..GenerationMemory::default()
    };
    let between_params = CandleImageAdmissionParams {
        engine_id: "krea_2_turbo",
        tier: "q4",
        use_sequential: true,
        generation_memory: Some(staged_mem),
        context: None,
        predicted_peak_gb: Some(supported_staged_peak_gb),
        admitted_peak_bytes: Some(crate::admission::budget::gib_to_bytes_rounded(
            supported_staged_peak_gb,
        )),
        peak_includes_reserve: false,
        raw_budget: Some(between_budget),
        credited_budget: Some(between_budget),
        reclaimable_gb: 0.0,
        reserve_gb,
        cache_state: MemoryCacheState::Cold,
        exact_replay: None,
        equivalent_candidates: &[],
    };
    let lora_plan_err = admit_candle_image_plan_passes_with_minimum(
        &between_params,
        None,
        Some(&krea_minimum),
        None,
        lora_allowed,
    )
    .expect_err(
        "Krea Turbo + LoRA with budget between streamed minimum and supported staged peak must refuse",
    );
    assert!(
        matches!(
            lora_plan_err,
            crate::error::WorkerError::AdmissionRefused(ref refusal)
                if refusal.reason_code == "insufficient_memory"
        ),
        "expected typed insufficient_memory admission refusal, got: {lora_plan_err:?}"
    );

    // 2. Without a LoRA (`allow_streamed_blocks = true`): the exact same budget covers the allowed
    //    BoundedTransformerResidency cell minimum and admits it cleanly (preserving D4).
    let no_lora_allowed = AllowedMemoryStrategies::for_candle_image(true, true);
    assert!(select_candle_minimum_override(
        Some(&krea_minimum),
        Some(between_live_budget_bytes),
        false,
        no_lora_allowed,
    )
    .is_some());
    let no_lora_override = apply_candle_minimum_override(
        &krea_minimum,
        no_lora_allowed,
        &mut gen_mem,
        &mut adapted_peak_gb,
        &mut admitted_peak_bytes,
        &mut peak_includes_reserve,
    );
    assert_eq!(no_lora_override, Some(true));
    assert!(
        gen_mem.is_some_and(|m| m.stream_transformer_blocks),
        "adapter-free Krea override engages streamed transformer blocks"
    );
    let no_lora_admitted = admit_candle_image_plan_passes_with_minimum(
        &between_params,
        None,
        Some(&krea_minimum),
        None,
        no_lora_allowed,
    )
    .expect("adapter-free Krea at the same budget must admit BoundedTransformerResidency");
    assert_eq!(
        no_lora_admitted.refinement.admitted_plan.strategy,
        MemoryStrategy::BoundedTransformerResidency
    );

    // 3. Krea Turbo + LoRA with budget covering the supported staged peak admits StagedResidency
    //    without engaging block streaming.
    let fitting_budget = crate::fit_gate::VramBudget {
        free_gb: supported_staged_peak_gb + reserve_gb + 1.0,
        total_gb: 24.0,
    };
    let fitting_params = CandleImageAdmissionParams {
        raw_budget: Some(fitting_budget),
        credited_budget: Some(fitting_budget),
        ..between_params
    };
    let lora_fitting = admit_candle_image_plan_passes_with_minimum(
        &fitting_params,
        None,
        Some(&krea_minimum),
        None,
        lora_allowed,
    )
    .expect("Krea Turbo + LoRA covering its supported staged peak must admit");
    assert_eq!(
        lora_fitting.refinement.admitted_plan.strategy,
        MemoryStrategy::StagedResidency
    );
    assert!(
        !lora_fitting
            .refinement
            .generation_memory
            .is_some_and(|m| m.stream_transformer_blocks),
        "admitted Krea + LoRA run must not enable block streaming"
    );
}
