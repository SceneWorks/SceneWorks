//! Pure, cfg-free non-inference worker admission bridge tests (`SW-7052` / `APP-4`).
//!
//! Exercises the real worker image admission bridge (`admit_image_plan` → `admit_image_run`) with
//! deterministic [`SnapshotBackendBudget`] fixtures — zero model weights, zero inference compute.

use gen_core::{MemoryCacheState, MemoryPhase, MemoryStrategy, MemoryStrategyParameters};
use serde_json::json;

use crate::JsonObject;

use super::image::{
    admit_image_plan, admit_image_run, exact_replay_pin_from_advanced, ImagePlanAdmissionInput,
    SnapshotBackendBudget,
};
use super::*;

const GIB: u64 = 1024 * 1024 * 1024;

fn sample_image_input(
    backend: &str,
    domain: BudgetDomain,
    peak_bytes: u64,
    fallback_staged_bytes: Option<u64>,
) -> ImagePlanAdmissionInput {
    let fallback_candidates = fallback_staged_bytes
        .map(|bytes| {
            vec![CandidateFeature::equivalent(
                Some("staged_residency".to_owned()),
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

    // Plan sees a Cold 32 GiB unified pool (2 GiB reserve -> 30 GiB effective).
    // Run sees a Warm 32 GiB pool where 10 GiB is already committed AND reclaimable/resident
    // (effective still 30 GiB). Execution must receive the exact Plan-admitted plan.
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

    // Stamp canonical memoryStrategy receipt onto image provenance facts.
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
fn image_run_tightening_reselects_equivalent_on_fresh_but_refuses_exact_replay() {
    let mut input = sample_image_input("mlx", BudgetDomain::UnifiedMemory, 10 * GIB, Some(6 * GIB));

    // Plan fits Resident (14 GiB effective), Run tightens to 8 GiB effective (e.g. concurrent
    // external allocation before execution).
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

    // Now lock exact replay via advanced.memoryStrategy.rung = "resident" (OPT-6).
    let mut advanced = JsonObject::new();
    advanced.insert("memoryStrategy".to_owned(), json!({ "rung": "resident" }));
    input.exact_replay = exact_replay_pin_from_advanced(&advanced);
    assert!(input.exact_replay.is_some());

    let replay_plan =
        admit_image_plan(&input, &tightening_budget).expect("Plan admits pinned Resident");
    let replay_err = admit_image_run(&replay_plan, &input, &tightening_budget)
        .expect_err("exact replay Run must refuse instead of switching to StagedResidency");
    let message = replay_err.to_string();
    assert!(
        message.contains("exact replay unavailable"),
        "expected typed replay refusal, got: {message}"
    );
}

#[test]
fn candle_image_plan_and_run_handle_measured_vram_and_probe_unavailable_per_posture() {
    let input = sample_image_input("candle", BudgetDomain::DeviceVram, 14 * GIB, Some(9 * GIB));

    // Measured VRAM budget: Plan (Cold 24 GiB, 2 GiB reserve) -> Run (Warm 24 GiB, 10 GiB
    // committed & reclaimable).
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

#[cfg(target_os = "macos")]
#[test]
fn mlx_real_evaluation_seam_routes_plan_and_run_and_preserves_execution_controls() {
    use gen_core::{
        GenerationMemory, LoadShape, MemoryBudget, MemoryGeometry, MemoryMode, MemoryNumericTier,
        MemoryOptimizationAuthority, MemoryRunContext, MemorySelection, Precision, Quant,
    };

    let memory = GenerationMemory {
        stage_residency: true,
        tile_vae_decode: true,
        decode_tile_edge: Some(512),
        decode_overlap: Some(64),
        ..Default::default()
    };

    let selection = MemorySelection {
        strategy: MemoryStrategy::BoundedDecode,
        parameters: MemoryStrategyParameters {
            stage_residency: Some(true),
            decode_tile_edge: Some(512),
            decode_overlap: Some(64),
            attention_chunk_size: None,
            transformer_window_size: None,
            transformer_window_component: None,
        },
        tier: MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        },
    };
    let make_eval = |cache_state: MemoryCacheState, committed_bytes: u64| {
        crate::mlx_fit_gate::MlxRequestEvaluation {
            memory,
            prefix_kv_cache: None,
            process_limit_bytes: Some(28 * GIB),
            decode_quality_decisions: Vec::new(),
            context: MemoryRunContext {
                selection,
                optimization_authority: MemoryOptimizationAuthority::Calibrated,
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
                    total_bytes: 32 * GIB,
                    committed_bytes,
                    reclaimable_bytes: 0,
                    reserved_headroom_bytes: 4 * GIB,
                },
                predicted_peak_bytes: 12 * GIB,
                cache_state,
                evidence_revision: "sw-7052".to_owned(),
                low_res_start: None,
            },
        }
    };

    let plan_eval = make_eval(MemoryCacheState::Cold, 0);
    let plan_admitted = super::image::admit_mlx_image_plan("flux1_dev", "q4", &plan_eval, None)
        .expect("MLX Plan admission must succeed");
    assert_eq!(plan_admitted.phase, AdmissionPhase::Plan);
    assert_eq!(plan_admitted.strategy, MemoryStrategy::BoundedDecode);
    assert_eq!(plan_admitted.priced_peak_bytes, 12 * GIB);

    let run_eval = make_eval(MemoryCacheState::Warm, 2 * GIB);
    let admitted_run = super::image::admit_mlx_image_run(
        &plan_admitted,
        "flux1_dev",
        "q4",
        run_eval,
        MemoryCacheState::Warm,
        None,
    )
    .expect("MLX Run admission must recheck warm state and admit");
    assert_eq!(admitted_run.admitted_plan.phase, AdmissionPhase::Run);
    assert_eq!(
        admitted_run.admitted_plan.plan_digest,
        plan_admitted.plan_digest
    );
    assert!(!admitted_run.admitted_plan.reselected_at_run);
    assert_eq!(admitted_run.evaluation.memory, memory);
    assert_eq!(admitted_run.evaluation.context.selection, selection);
    assert_eq!(admitted_run.evaluation.process_limit_bytes, Some(28 * GIB));

    // Exact replay pin mismatch refuses fail-closed with typed replay refusal.
    let wrong_pin = ExactReplayPin::for_strategy(MemoryStrategy::Resident);
    let err = super::image::admit_mlx_image_plan("flux1_dev", "q4", &plan_eval, Some(&wrong_pin))
        .expect_err("mismatched exact replay pin must refuse");
    assert!(
        err.to_string().contains("exact replay unavailable"),
        "{err}"
    );
}

#[test]
fn real_mlx_and_candle_image_streams_route_through_plan_then_run_admission_before_execution() {
    let mlx_src = include_str!("../image_jobs/mlx.rs");
    let mlx_plan = mlx_src
        .find("admit_mlx_image_plan(")
        .expect("MLX image stream must run Plan admission before load");
    let mlx_cache = mlx_src
        .find("start_cached_gen_stream_with_request_state_using_prepared(")
        .expect("MLX image stream cache entry");
    let mlx_run = mlx_src
        .find("admit_mlx_image_run(")
        .expect("MLX image stream must run Run admission inside cache closure");
    let mlx_stamp = mlx_src
        .find("stamp_memory_decision(")
        .expect("MLX image stream must stamp canonical memoryStrategy receipt");
    assert!(
        mlx_plan < mlx_cache && mlx_cache < mlx_run && mlx_run < mlx_stamp,
        "MLX image stream must order Plan -> load/cache -> Run -> stamp_memory_decision"
    );

    let candle_src = include_str!("../image_jobs/candle.rs");
    let candle_plan = candle_src
        .find("admit_candle_image_plan(")
        .expect("Candle image stream must run Plan admission before load");
    let candle_cache = candle_src
        .find("start_cached_gen_stream_with_request_state_using_prepared(")
        .expect("Candle image stream cache entry");
    let candle_run = candle_src
        .find("admit_candle_image_run(")
        .expect("Candle image stream must run Run admission inside cache closure");
    let candle_stamp = candle_src
        .find("stamp_memory_decision(")
        .expect("Candle image stream must stamp canonical memoryStrategy receipt");
    assert!(
        candle_plan < candle_cache && candle_cache < candle_run && candle_run < candle_stamp,
        "Candle image stream must order Plan -> load/cache -> Run -> stamp_memory_decision"
    );
}
