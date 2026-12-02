//! Pure cfg-free ADM-7 / B4 / M5 consumer decision-diff & admission contract proofs (`SW-7016`).
//!
//! Deliberately compiles without macOS, Metal, CUDA, or Candle backend features so Linux
//! `parity-rust`, Linux `candle`, macOS `mlx`, and Windows CI all run every assertion against the
//! embedded `sga.capabilities/2` exports, `builtin_model_entries()`, `memory_route_registry`,
//! `memory_strategy`, `execution_planner`, `video_admission`, `gen_core`, and `gen_core_h3`.

use super::*;
use crate::execution_planner::{
    eng2_low_res_architecture_params, evaluate_worker_low_res_transition_admission,
    qualify_first_cohort_low_res_transition_bound,
};
use crate::memory_strategy::{
    select_strategy, select_strategy_charging, Budget, Candidate, CandidateBasis, RequestScope,
    ReserveCharge, Selection,
};
use crate::video_admission::admit_h3_host_bytes;
use gen_core::{
    CfgBatching, ComponentLifetimes, ComponentResidencyPolicy, EvidencePeakBasis, FfnChunk,
    FnExecutionGuard, GenerationMemory, GenerationRequest, GraphEvalCadence, LowResStartSpec,
    LowResTransitionAdmissionRefusal, LowResTransitionPricingPosture, MemoryBackend,
    MemoryBackendRealization, MemoryBudget, MemoryCacheState, MemoryCalibrationIdentity,
    MemoryConformanceState, MemoryEvidence, MemoryEvidenceDimensions, MemoryEvidenceKey,
    MemoryEvidenceVerdict, MemoryFormulaKind, MemoryGeometry, MemoryLifecycleCapabilities,
    MemoryMode, MemoryNumericTier, MemoryParameterRanges, MemoryParityContract, MemoryParityResult,
    MemoryPhase, MemoryProviderContract, MemoryReferenceShape, MemoryRunContext, MemoryRunHandle,
    MemoryRunOutcome, MemorySelection, MemoryStrategy, MemoryStrategyCapability,
    MemoryStrategyParameters, MemoryStrategySupport, MemoryWindowMaterialization,
    PrefixKvCacheMode, PreparedMemoryExecution, ResidencyPhaseKind, StagedWeightSchedule,
    TransformerComponent, VedaRequest, CANDLE_FLUX1_DEV_Q4_1024_CONDITIONAL_LOW_RES_PEAK_BYTES,
    CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES, FLUX1_LOW_RES_1024_SIX_BUFFER_CEILING_BYTES,
};
use gen_core_h3::h3_plan::{
    H3EnvelopeArmKind, H3EnvelopeSpec, H3RenderPlan, H3StreamComponentScope, H3VedaExecutionPolicy,
    H3_CONTROL_95GIB_ENVELOPE_BYTES, H3_CONTROL_95GIB_POOL_BYTES, H3_CUBLASLT_WORKSPACE_BYTES,
    H3_M5_POOL_BUDGET_BYTES, H3_M5_RESERVE_BYTES, H3_M5_TOTAL_ENVELOPE_BYTES,
};
use sceneworks_core::{builtin_manifests, sga_capabilities};
use serde_json::{Map as JsonObject, Value};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

fn spec_for_profile(tier: MemoryRouteTier, profile: MemoryRouteLoadProfile) -> LoadSpec {
    let base = LoadSpec::new(WeightsSource::Dir("fixture".into()));
    let base = match tier {
        MemoryRouteTier::Bf16 => base,
        MemoryRouteTier::Q4 => base.with_quant(Quant::Q4),
        MemoryRouteTier::Q8 => base.with_quant(Quant::Q8),
        MemoryRouteTier::Nvfp4 => base.with_quant(Quant::Nvfp4),
        MemoryRouteTier::Fp8Rowwise => base.with_quant(Quant::Fp8Rowwise),
    };
    match profile {
        MemoryRouteLoadProfile::Plain => base,
        MemoryRouteLoadProfile::Lora => base.with_adapters(vec![gen_core::AdapterSpec::new(
            "adapter.safetensors".into(),
            1.0,
            gen_core::AdapterKind::Lora,
        )]),
        MemoryRouteLoadProfile::LoraPid => base
            .with_adapters(vec![gen_core::AdapterSpec::new(
                "adapter.safetensors".into(),
                1.0,
                gen_core::AdapterKind::Lora,
            )])
            .with_pid(
                WeightsSource::File("pid.safetensors".into()),
                WeightsSource::Dir("gemma".into()),
            ),
        MemoryRouteLoadProfile::LoraSingleControl => base
            .with_adapters(vec![gen_core::AdapterSpec::new(
                "adapter.safetensors".into(),
                1.0,
                gen_core::AdapterKind::Lora,
            )])
            .with_control(WeightsSource::File("control.safetensors".into())),
        MemoryRouteLoadProfile::LoraSingleControlPid => base
            .with_adapters(vec![gen_core::AdapterSpec::new(
                "adapter.safetensors".into(),
                1.0,
                gen_core::AdapterKind::Lora,
            )])
            .with_control(WeightsSource::File("control.safetensors".into()))
            .with_pid(
                WeightsSource::File("pid.safetensors".into()),
                WeightsSource::Dir("gemma".into()),
            ),
        MemoryRouteLoadProfile::LoraIpAdapter => base
            .with_adapters(vec![gen_core::AdapterSpec::new(
                "adapter.safetensors".into(),
                1.0,
                gen_core::AdapterKind::Lora,
            )])
            .with_ip_adapter(WeightsSource::Dir("ip-adapter".into())),
        MemoryRouteLoadProfile::IpAdapterPid => base
            .with_ip_adapter(WeightsSource::Dir("ip-adapter".into()))
            .with_pid(
                WeightsSource::File("pid.safetensors".into()),
                WeightsSource::Dir("gemma".into()),
            ),
        MemoryRouteLoadProfile::LoraIpAdapterPid => base
            .with_adapters(vec![gen_core::AdapterSpec::new(
                "adapter.safetensors".into(),
                1.0,
                gen_core::AdapterKind::Lora,
            )])
            .with_ip_adapter(WeightsSource::Dir("ip-adapter".into()))
            .with_pid(
                WeightsSource::File("pid.safetensors".into()),
                WeightsSource::Dir("gemma".into()),
            ),
        MemoryRouteLoadProfile::SingleControl => {
            base.with_control(WeightsSource::File("control.safetensors".into()))
        }
        MemoryRouteLoadProfile::SingleControlPid => base
            .with_control(WeightsSource::File("control.safetensors".into()))
            .with_pid(
                WeightsSource::File("pid.safetensors".into()),
                WeightsSource::Dir("gemma".into()),
            ),
        MemoryRouteLoadProfile::MultiControl => base
            .with_control(WeightsSource::File("control.safetensors".into()))
            .with_extra_control(WeightsSource::File("control-2.safetensors".into())),
        MemoryRouteLoadProfile::IpAdapter => {
            base.with_ip_adapter(WeightsSource::Dir("ip-adapter".into()))
        }
        MemoryRouteLoadProfile::Pid => base.with_pid(
            WeightsSource::File("pid.safetensors".into()),
            WeightsSource::Dir("gemma".into()),
        ),
        MemoryRouteLoadProfile::Identity => {
            let mut base = base;
            base.identity = Some(gen_core::IdentityWeights {
                encoder: Some(WeightsSource::File("identity.safetensors".into())),
                eva: Some(WeightsSource::File("vision.safetensors".into())),
                face_dir: Some(WeightsSource::Dir("face-analysis".into())),
            });
            base
        }
    }
}

fn synthetic_full_contract(
    provider: &str,
    backend: MemoryBackend,
    load_shape: LoadShape,
) -> MemoryProviderContract {
    let realization = match backend {
        MemoryBackend::Candle => MemoryBackendRealization::CandleCuda {
            device_residency: true,
            host_backed_weights: true,
            host_to_device_block_materialization: true,
            block_materialization: MemoryWindowMaterialization::DeviceFormatTransfer,
        },
        MemoryBackend::Mlx => MemoryBackendRealization::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: matches!(load_shape, LoadShape::DeferredMaterialization),
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
    };
    let mut contract = MemoryProviderContract::compatibility_default(provider, realization);
    contract.load_shape = load_shape;
    contract.formula = MemoryFormulaKind::AssetBytesPlusHeadroom;
    contract.strategies = MemoryStrategy::ALL
        .into_iter()
        .map(|strategy| {
            let support = if strategy == MemoryStrategy::BoundedTransformerResidency
                && matches!(load_shape, LoadShape::EagerMaterialization)
            {
                MemoryStrategySupport::Missing
            } else {
                MemoryStrategySupport::Implemented
            };
            MemoryStrategyCapability {
                strategy,
                support,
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
                        transformer_window_components: vec![TransformerComponent::Both],
                        ..Default::default()
                    },
                    _ => Default::default(),
                },
            }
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
        transformer_window_materialization: matches!(
            load_shape,
            LoadShape::DeferredMaterialization
        ),
    };
    contract.calibration = Some(MemoryCalibrationIdentity::new(
        "adm7-synthetic-calibration-v1",
        load_shape,
    ));
    assert!(
        contract.conformance_errors().is_empty(),
        "synthetic full contract for {provider} must satisfy conformance: {:?}",
        contract.conformance_errors()
    );
    contract
}

fn synthetic_params(strategy: MemoryStrategy) -> MemoryStrategyParameters {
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

fn synthetic_evidence(
    contract: &MemoryProviderContract,
    tier: MemoryNumericTier,
    mode: MemoryMode,
    geometry: MemoryGeometry,
    strategy: MemoryStrategy,
    predicted_peak_bytes: u64,
) -> MemoryEvidence {
    MemoryEvidence {
        key: MemoryEvidenceKey {
            model_family: "adm7_fixture".into(),
            resolved_route: contract.provider_id.clone(),
            backend: contract.backend.backend_kind(),
            tier,
            load_shape: contract.load_shape,
            mode,
            reference_shape: MemoryReferenceShape::None,
            overlay: None,
            geometry,
            frames_per_second: None,
            strategy,
            engaged_composition: contract.engaged_composition(strategy),
            parameters: synthetic_params(strategy),
        },
        conformance: MemoryConformanceState::Verified,
        dimensions: MemoryEvidenceDimensions::VERIFIED,
        calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        calibration_fingerprint: contract
            .calibration
            .as_ref()
            .expect("calibration present")
            .fingerprint
            .clone(),
        sceneworks_revision: "sw-adm7".into(),
        inference_revision: "inf-adm7".into(),
        harness_version: "adm7-test-v1".into(),
        predicted_peak_bytes,
        observed_peak_bytes: Some(predicted_peak_bytes),
        parity: MemoryParityContract::Exact,
        parity_result: MemoryParityResult::Passed,
    }
}

fn shipped_model_map<'a>() -> std::collections::BTreeMap<&'a str, &'a JsonObject<String, Value>> {
    builtin_manifests::builtin_model_entries()
        .iter()
        .filter_map(|entry| {
            let object = entry.as_object()?;
            let id = object.get("id").and_then(Value::as_str)?;
            Some((id, object))
        })
        .collect()
}

fn string_array(value: Option<&Value>) -> Vec<&str> {
    value
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

#[test]
fn adm7_all_shipping_sga_exports_preserve_memory_surfaces_and_strategies() {
    let exports = sga_capabilities::all_shipping();
    assert_eq!(exports.len(), 5);

    for (feature_set, export) in exports {
        assert_eq!(
            export.schema_version,
            sga_capabilities::CAPABILITIES_EXPORT_SCHEMA_VERSION,
            "{feature_set}: schema version"
        );
        assert_eq!(export.feature_set, feature_set);
        for (route_id, route) in &export.routes {
            assert_eq!(&route.route_id, route_id);
            if route.memory.supports_sequential_offload {
                assert_ne!(
                    route.memory.staged_residency_availability, "absent",
                    "{feature_set}/{route_id}: sequential offload requires staged residency"
                );
            }
            if route.memory.unconditionally_engages_staged_residency {
                assert_eq!(
                    route.memory.staged_residency_availability, "unconditionally_engaged",
                    "{feature_set}/{route_id}: unconditional staged availability mismatch"
                );
            }
            for phase in &route.memory.residency_phases {
                assert!(
                    !phase.phase.is_empty(),
                    "{feature_set}/{route_id}: empty residency phase"
                );
                assert!(
                    !phase.components.is_empty(),
                    "{feature_set}/{route_id}: empty components in phase {}",
                    phase.phase
                );
            }
            for strategy in &route.memory.request_memory_strategies {
                assert!(
                    !strategy.is_empty(),
                    "{feature_set}/{route_id}: empty request memory strategy"
                );
            }
        }
    }

    let mlx = sga_capabilities::macos_mlx();
    assert!(
        mlx.routes.len() >= 68,
        "macos-mlx route count regressed: {}",
        mlx.routes.len()
    );
    let mlx_mc = mlx
        .routes
        .values()
        .filter(|route| route.memory.has_memory_contract)
        .count();
    assert!(
        mlx_mc >= 59,
        "macos-mlx has_memory_contract count regressed: {mlx_mc}"
    );
    let mlx_flux = &mlx.routes["flux1_dev"];
    assert!(mlx_flux.memory.has_memory_contract);
    assert!(mlx_flux.memory.supports_sequential_offload);
    assert!(mlx_flux.memory.has_render_plan);
    assert!(mlx_flux.capabilities.supports_low_res_start);
    assert!(mlx.routes["qwen_image"].memory.supports_sequential_offload);
    assert!(mlx.routes["sdxl"].memory.supports_sequential_offload);

    let cuda = sga_capabilities::candle_cuda();
    assert!(
        cuda.routes.len() >= 77,
        "candle-cuda route count regressed: {}",
        cuda.routes.len()
    );
    let cuda_mc = cuda
        .routes
        .values()
        .filter(|route| route.memory.has_memory_contract)
        .count();
    assert!(
        cuda_mc >= 52,
        "candle-cuda has_memory_contract count regressed: {cuda_mc}"
    );
    let cuda_flux = &cuda.routes["flux1_dev"];
    assert!(cuda_flux.memory.has_memory_contract);
    assert!(cuda_flux.memory.supports_sequential_offload);
    assert!(cuda_flux.memory.has_render_plan);
    assert!(cuda_flux.capabilities.supports_low_res_start);
    let cuda_sdxl = &cuda.routes["sdxl"];
    assert!(!cuda_sdxl.memory.supports_sequential_offload);
    assert_eq!(cuda_sdxl.memory.staged_residency_availability, "absent");

    let cpu = sga_capabilities::candle_cpu();
    assert!(
        cpu.routes.len() >= 76,
        "candle-cpu route count regressed: {}",
        cpu.routes.len()
    );
    let cpu_mc = cpu
        .routes
        .values()
        .filter(|route| route.memory.has_memory_contract)
        .count();
    assert!(
        cpu_mc >= 26,
        "candle-cpu has_memory_contract count regressed: {cpu_mc}"
    );

    let ios_media = sga_capabilities::ios_media();
    assert_eq!(ios_media.routes.len(), 7);
    assert!(ios_media
        .routes
        .values()
        .all(|route| route.memory.has_memory_contract));
    assert!(sga_capabilities::ios_llm_only().routes.is_empty());
}

#[test]
fn adm7_mlx_and_candle_selectors_have_zero_unapproved_new_refusals_across_routes() {
    let models = builtin_manifests::builtin_model_entries();
    let models_by_id = shipped_model_map();
    let witnesses = deferred_route_witnesses();

    // 1. MLX deferred & request-strategy decision diff across all declared coordinates.
    let mut mlx_admissible_checked = 0_usize;
    let mut mlx_newly_refused = Vec::new();
    for (&model_id, manifest) in &models_by_id {
        let Some(contract) = manifest_contract(manifest, MemoryRouteBackend::Mlx) else {
            continue;
        };
        let contract_provider = contract
            .get("provider")
            .and_then(Value::as_str)
            .expect("mlx memoryStrategyContract.provider");
        let implementations = contract
            .get("implementations")
            .and_then(Value::as_array)
            .expect("mlx memoryStrategyContract.implementations");

        for imp in implementations {
            let rung = imp.get("rung").and_then(Value::as_str).unwrap_or("");
            let request_contexts = imp.get("requestContexts").and_then(Value::as_array);
            if rung != "bounded_transformer_residency"
                && !(rung == "staged_residency" && request_contexts.is_some())
            {
                continue;
            }
            let runtime_provider = imp
                .get("runtimeProvider")
                .and_then(Value::as_str)
                .unwrap_or(contract_provider);
            let source_kinds = string_array(imp.get("sourceKinds"));
            if !source_kinds.is_empty() && !source_kinds.contains(&"dir") {
                continue;
            }
            let overlays = string_array(imp.get("overlays"));
            let tiers = string_array(imp.get("tiers"));
            let modes = string_array(imp.get("modes"));
            let profiles = string_array(imp.get("loadProfiles"));

            for tier_str in &tiers {
                let Some(tier) = MemoryRouteTier::from_resolved_tier(tier_str) else {
                    continue;
                };
                for profile_str in &profiles {
                    let Some(profile) = MemoryRouteLoadProfile::ALL
                        .into_iter()
                        .find(|candidate| candidate.as_str() == *profile_str)
                    else {
                        continue;
                    };
                    if !overlays.contains(&profile.overlay().as_str()) {
                        continue;
                    }
                    let base_spec = spec_for_profile(tier, profile).with_resolved_route(model_id);
                    if let Some(expected_overlay) =
                        imp.get("providerOverlay").and_then(Value::as_str)
                    {
                        let actual_overlay =
                            expected_provider_overlay(runtime_provider, &base_spec, profile);
                        if actual_overlay != expected_overlay {
                            continue;
                        }
                    }

                    let contexts: Vec<MemoryRouteRequestContext> = match request_contexts {
                        Some(entries) => entries
                            .iter()
                            .filter_map(|ctx| {
                                let mode = ctx
                                    .get("mode")
                                    .and_then(Value::as_str)
                                    .and_then(MemoryRouteMode::from_manifest)?;
                                if !modes.contains(&mode.as_str()) {
                                    return None;
                                }
                                let selector = MemoryRouteSelector {
                                    backend: MemoryRouteBackend::Mlx,
                                    provider: runtime_provider,
                                    tier,
                                    mode,
                                    overlay: profile.overlay(),
                                    load_profile: profile,
                                };
                                if !rule_matches(selector, false) && !rule_matches(selector, true) {
                                    return None;
                                }
                                let ref_count = ctx
                                    .get("referenceCounts")
                                    .and_then(Value::as_array)?
                                    .iter()
                                    .filter_map(Value::as_u64)
                                    .min()? as u32;
                                let pid_allowed = ctx
                                    .get("pid")
                                    .and_then(Value::as_array)?
                                    .iter()
                                    .filter_map(Value::as_bool)
                                    .collect::<Vec<_>>();
                                if !pid_allowed.contains(&(base_spec.pid.is_some())) {
                                    return None;
                                }
                                let has_phases = ctx.get("hasPhases").and_then(Value::as_bool)?;
                                Some(MemoryRouteRequestContext {
                                    mode,
                                    reference_count: ref_count,
                                    use_pid: base_spec.pid.is_some(),
                                    has_phases,
                                })
                            })
                            .collect(),
                        None => modes
                            .iter()
                            .filter_map(|mode_str| MemoryRouteMode::from_manifest(mode_str))
                            .filter(|&mode| {
                                let selector = MemoryRouteSelector {
                                    backend: MemoryRouteBackend::Mlx,
                                    provider: runtime_provider,
                                    tier,
                                    mode,
                                    overlay: profile.overlay(),
                                    load_profile: profile,
                                };
                                matching_rules(selector).any(|rule| rule.legacy_shaping)
                            })
                            .map(|mode| MemoryRouteRequestContext {
                                mode,
                                reference_count: 0,
                                use_pid: base_spec.pid.is_some(),
                                has_phases: false,
                            })
                            .collect(),
                    };

                    for context in contexts {
                        mlx_admissible_checked += 1;
                        let evaluated = evaluate_declared_mlx_load_shape_for_request_with_strategy(
                            runtime_provider,
                            Some(tier.as_str()),
                            Some(context.mode),
                            manifest,
                            base_spec.clone(),
                            context,
                            |candidate, strategy| {
                                let synth = synthetic_full_contract(
                                    runtime_provider,
                                    MemoryBackend::Mlx,
                                    candidate.load_shape,
                                );
                                synth.capability(strategy).is_some_and(|cap| {
                                    cap.support == MemoryStrategySupport::Implemented
                                })
                            },
                        );
                        if evaluated.load_shape_declaration_result
                            == LoadShapeDeclarationResult::Refused
                        {
                            mlx_newly_refused.push(format!(
                                "{model_id}->{runtime_provider}/{}/{}/{}",
                                tier.as_str(),
                                context.mode.as_str(),
                                profile.as_str()
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(
        mlx_admissible_checked >= 50,
        "expected wide MLX route decision coverage, got {mlx_admissible_checked}"
    );
    assert!(
        mlx_newly_refused.is_empty(),
        "ADM-7 zero unapproved new MLX refusals violated: {mlx_newly_refused:?}"
    );

    // 2. Candle request-strategy decision diff across ALL shipped request-strategy witnesses.
    let request_witnesses = declared_candle_request_strategy_route_witnesses(models)
        .expect("shipped Candle request strategy witnesses must parse");
    assert!(
        request_witnesses.len() >= 150,
        "expected >=150 Candle request-strategy witnesses, got {}",
        request_witnesses.len()
    );
    let mut candle_request_checked = 0_usize;
    let mut candle_request_refused = Vec::new();
    for (&model_id, manifest) in &models_by_id {
        let Some(contract) = manifest_contract(manifest, MemoryRouteBackend::Candle) else {
            continue;
        };
        let contract_provider = contract
            .get("provider")
            .and_then(Value::as_str)
            .expect("candle contract provider");
        let Some(implementations) = contract.get("implementations").and_then(Value::as_array)
        else {
            continue;
        };
        for imp in implementations {
            if imp.get("rung").and_then(Value::as_str) != Some("staged_residency") {
                continue;
            }
            let Some(request_contexts) = imp.get("requestContexts").and_then(Value::as_array)
            else {
                continue;
            };
            let runtime_provider = imp
                .get("runtimeProvider")
                .and_then(Value::as_str)
                .unwrap_or(contract_provider);
            let tiers = string_array(imp.get("tiers"));
            let overlays = string_array(imp.get("overlays"));
            let profiles = string_array(imp.get("loadProfiles"));

            for tier_str in &tiers {
                let Some(tier) = MemoryRouteTier::from_resolved_tier(tier_str) else {
                    continue;
                };
                for profile_str in &profiles {
                    let Some(profile) = MemoryRouteLoadProfile::ALL
                        .into_iter()
                        .find(|candidate| candidate.as_str() == *profile_str)
                    else {
                        continue;
                    };
                    if !overlays.contains(&profile.overlay().as_str()) {
                        continue;
                    }
                    let spec = spec_for_profile(tier, profile).with_resolved_route(model_id);
                    for ctx in request_contexts {
                        let Some(mode) = ctx
                            .get("mode")
                            .and_then(Value::as_str)
                            .and_then(MemoryRouteMode::from_manifest)
                        else {
                            continue;
                        };
                        let pid_allowed = ctx
                            .get("pid")
                            .and_then(Value::as_array)
                            .expect("pid array")
                            .iter()
                            .filter_map(Value::as_bool)
                            .collect::<Vec<_>>();
                        if !pid_allowed.contains(&(spec.pid.is_some())) {
                            continue;
                        }
                        let ref_count =
                            ctx.get("referenceCounts")
                                .and_then(Value::as_array)
                                .and_then(|arr| arr.first())
                                .and_then(Value::as_u64)
                                .expect("referenceCount") as u32;
                        let has_phases = ctx
                            .get("hasPhases")
                            .and_then(Value::as_bool)
                            .expect("hasPhases");
                        let context = MemoryRouteRequestContext {
                            mode,
                            reference_count: ref_count,
                            use_pid: spec.pid.is_some(),
                            has_phases,
                        };
                        candle_request_checked += 1;
                        let result = declared_candle_request_strategy_contract_with(
                            runtime_provider,
                            Some(tier.as_str()),
                            manifest,
                            &spec,
                            context,
                            |_| {
                                Some(synthetic_full_contract(
                                    runtime_provider,
                                    MemoryBackend::Candle,
                                    LoadShape::EagerMaterialization,
                                ))
                            },
                        );
                        if !matches!(result, DeclaredCandleStrategyContract::Applied { .. }) {
                            candle_request_refused.push(format!(
                                "{model_id}->{runtime_provider}/{}/{}/{}",
                                tier.as_str(),
                                mode.as_str(),
                                profile.as_str()
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(candle_request_checked >= request_witnesses.len());
    assert!(
        candle_request_refused.is_empty(),
        "ADM-7 zero unapproved new Candle request-strategy refusals violated: {candle_request_refused:?}"
    );

    // 3. Candle BTR witness check & fail-closed checks on crossed coordinates.
    let mut candle_btr_checked = 0_usize;
    let mut candle_btr_refused = Vec::new();
    for witness in witnesses
        .iter()
        .filter(|w| w.backend == MemoryRouteBackend::Candle)
    {
        for (&model_id, manifest) in &models_by_id {
            if !manifest_declares_selector(manifest, *witness) {
                continue;
            }
            if has_relevant_btr_declaration(manifest, MemoryRouteBackend::Candle) != Ok(true) {
                continue;
            }
            let spec =
                spec_for_profile(witness.tier, witness.load_profile).with_resolved_route(model_id);
            candle_btr_checked += 1;
            let evaluated = evaluate_declared_candle_load_shape_with(
                witness.provider,
                Some(witness.tier.as_str()),
                Some(witness.mode),
                manifest,
                spec,
                false,
                |candidate| {
                    let synth = synthetic_full_contract(
                        witness.provider,
                        MemoryBackend::Candle,
                        candidate.load_shape,
                    );
                    synth
                        .capability(MemoryStrategy::BoundedTransformerResidency)
                        .is_some_and(|c| c.support == MemoryStrategySupport::Implemented)
                },
            );
            if evaluated.load_shape_declaration_result == LoadShapeDeclarationResult::Refused {
                candle_btr_refused.push(format!("{model_id}->{:?}", witness));
            }
        }
    }
    assert!(
        candle_btr_checked > 0,
        "expected Candle BTR witnesses across shipped manifests"
    );
    assert!(
        candle_btr_refused.is_empty(),
        "ADM-7 zero unapproved new Candle BTR refusals violated: {candle_btr_refused:?}"
    );

    // 4. Crossed route fails closed (safety parity preserved).
    let flux_manifest = models_by_id["flux_dev"];
    let crossed_spec = spec_for_profile(MemoryRouteTier::Q4, MemoryRouteLoadProfile::Plain)
        .with_resolved_route("wrong_route");
    let refused_candle = evaluate_declared_candle_load_shape_with(
        "flux1_dev",
        Some("q4"),
        Some(MemoryRouteMode::TextToImage),
        flux_manifest,
        crossed_spec,
        false,
        |_| true,
    );
    assert_eq!(
        refused_candle.load_shape_declaration_result,
        LoadShapeDeclarationResult::Refused
    );
}

#[test]
fn adm7_shared_ladder_and_prepared_memory_execution_cover_all_rungs_and_preserve_domains() {
    for (backend_kind, backend_str) in [
        (MemoryBackend::Mlx, "mlx"),
        (MemoryBackend::Candle, "candle"),
    ] {
        let contract = synthetic_full_contract(
            "adm7_provider",
            backend_kind,
            LoadShape::DeferredMaterialization,
        );
        for (mode, geometry, tier) in [
            (
                MemoryMode::TextToImage,
                MemoryGeometry {
                    width: 1024,
                    height: 1024,
                    batch: 1,
                    frames: 1,
                    reference_count: 0,
                },
                MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant: Some(Quant::Q4),
                    component_precision_floors: &[],
                },
            ),
            (
                MemoryMode::Other("text_to_video".to_owned()),
                MemoryGeometry {
                    width: 1344,
                    height: 768,
                    batch: 1,
                    frames: 345,
                    reference_count: 0,
                },
                MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant: None,
                    component_precision_floors: &[],
                },
            ),
        ] {
            let peaks_gib = [40_u64, 30, 20, 10, 4];
            let evidences: Vec<_> = MemoryStrategy::ALL
                .into_iter()
                .zip(peaks_gib)
                .map(|(strategy, gib)| {
                    synthetic_evidence(&contract, tier, mode.clone(), geometry, strategy, gib * GIB)
                })
                .collect();
            let candidates: Vec<_> = MemoryStrategy::ALL
                .into_iter()
                .zip(&evidences)
                .map(|(strategy, ev)| Candidate {
                    selection: MemorySelection {
                        strategy,
                        parameters: synthetic_params(strategy),
                        tier,
                    },
                    evidence: ev,
                    basis: CandidateBasis::Measured,
                    unmodeled_activation_bytes: None,
                })
                .collect();
            let scope = RequestScope {
                resolved_route: "adm7_provider",
                backend: backend_str,
                tier,
                mode: mode.as_key(),
                overlay: None,
                geometry,
            };

            for (budget_gb, expected_strategy, expected_peak_gb) in [
                (40.0, MemoryStrategy::Resident, 40.0),
                (30.0, MemoryStrategy::StagedResidency, 30.0),
                (20.0, MemoryStrategy::BoundedDecode, 20.0),
                (10.0, MemoryStrategy::BoundedAttention, 10.0),
                (4.0, MemoryStrategy::BoundedTransformerResidency, 4.0),
            ] {
                let budget = Some(Budget {
                    available_gb: budget_gb,
                    reclaimable_gb: 0.0,
                    total_gb: 64.0,
                    reserved_headroom_gb: 0.0,
                });
                let selection = select_strategy(scope, &contract, budget, &candidates);
                assert!(
                    matches!(
                        selection,
                        Selection::Selected {
                            selection: MemorySelection { strategy, .. },
                            needed_gb,
                            ..
                        } if strategy == expected_strategy && (needed_gb - expected_peak_gb).abs() < 1e-6
                    ),
                    "{backend_str} {mode:?} budget={budget_gb}: got {selection:?}"
                );
            }

            // Below rung 4 must reject cleanly, and unknown/None budget is Unverified(Missing).
            let too_tight = Some(Budget {
                available_gb: 3.9,
                reclaimable_gb: 0.0,
                total_gb: 64.0,
                reserved_headroom_gb: 0.0,
            });
            assert!(matches!(
                select_strategy_charging(
                    scope,
                    &contract,
                    too_tight,
                    &candidates,
                    ReserveCharge::EveryCandidate,
                ),
                Selection::Reject { .. }
            ));
            assert_eq!(
                select_strategy(scope, &contract, None, &candidates),
                Selection::Unverified {
                    reason: MemoryEvidenceVerdict::Missing
                }
            );

            // PreparedMemoryExecution + MemoryRunHandle non-destructive apply_to_request & single finish.
            let mut run_ctx_selection_params =
                synthetic_params(MemoryStrategy::BoundedTransformerResidency);
            run_ctx_selection_params.stage_residency = Some(true);
            let run_ctx = MemoryRunContext {
                selection: MemorySelection {
                    strategy: MemoryStrategy::BoundedTransformerResidency,
                    parameters: run_ctx_selection_params,
                    tier,
                },
                optimization_authority: gen_core::MemoryOptimizationAuthority::Calibrated,
                calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
                calibration_fingerprint: "adm7-synthetic-calibration-v1".into(),
                load_shape: LoadShape::DeferredMaterialization,
                mode: mode.clone(),
                has_reference: false,
                use_pid: false,
                has_phases: false,
                geometry,
                reference_resources: None,
                overlay: None,
                budget: MemoryBudget {
                    total_bytes: 16 * GIB,
                    committed_bytes: 0,
                    reclaimable_bytes: 0,
                    reserved_headroom_bytes: 0,
                },
                predicted_peak_bytes: 4 * GIB,
                cache_state: MemoryCacheState::Cold,
                evidence_revision: "adm7".into(),
                low_res_start: None,
            };
            let execution = PreparedMemoryExecution::from_contract(&contract, &run_ctx)
                .expect("PreparedMemoryExecution::from_contract succeeds");
            let applied = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let finish_outcomes = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let applied_hook = std::sync::Arc::clone(&applied);
            let finish_hook = std::sync::Arc::clone(&finish_outcomes);
            let guard = FnExecutionGuard::with_hooks(
                "adm7_guard",
                move |_exec, _req| {
                    applied_hook.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Ok(())
                },
                move |outcome| {
                    finish_hook.lock().unwrap().push(outcome);
                    Ok(())
                },
            );
            let mut handle = MemoryRunHandle::new(execution, guard);
            let mut req = GenerationRequest {
                width: geometry.width,
                height: geometry.height,
                count: geometry.batch,
                frames: Some(geometry.frames),
                memory: Some(GenerationMemory {
                    graph_eval_cadence: Some(GraphEvalCadence::new(4).unwrap()),
                    ffn_chunk: Some(FfnChunk::new(256).unwrap()),
                    cfg_batching: Some(CfgBatching::Sequential),
                    prefix_kv_cache: Some(PrefixKvCacheMode::Cached),
                    calibration_error_phase: Some(MemoryPhase::Denoise),
                    calibration_fault_harness_authorized: true,
                    ..Default::default()
                }),
                ..Default::default()
            };
            handle
                .apply_to_request(&mut req)
                .expect("apply_to_request succeeds non-destructively");
            let mem = req.memory.expect("memory populated");
            assert!(mem.stage_residency);
            assert!(mem.tile_vae_decode);
            assert!(mem.chunk_attention);
            assert!(mem.stream_transformer_blocks);
            assert_eq!(
                mem.graph_eval_cadence,
                Some(GraphEvalCadence::new(4).unwrap())
            );
            assert_eq!(mem.ffn_chunk, Some(FfnChunk::new(256).unwrap()));
            assert_eq!(mem.cfg_batching, Some(CfgBatching::Sequential));
            assert_eq!(mem.prefix_kv_cache, Some(PrefixKvCacheMode::Cached));
            assert_eq!(mem.calibration_error_phase, Some(MemoryPhase::Denoise));
            assert!(mem.calibration_fault_harness_authorized);
            handle
                .finish(MemoryRunOutcome::Complete)
                .expect("single finish succeeds");
            assert_eq!(applied.load(std::sync::atomic::Ordering::SeqCst), 1);
            assert_eq!(
                *finish_outcomes.lock().unwrap(),
                vec![MemoryRunOutcome::Complete]
            );
        }
    }
}

#[test]
fn b4_flux1_low_res_start_exact_byte_bounds_and_unqualified_fail_closed() {
    let dev_params = eng2_low_res_architecture_params("flux1_dev")
        .expect("flux1_dev must remain qualified for B4 low_res_start");
    let schnell_params = eng2_low_res_architecture_params("flux1_schnell")
        .expect("flux1_schnell must remain qualified for B4 low_res_start");
    assert_eq!(dev_params.max_text_tokens, 512);
    assert_eq!(schnell_params.max_text_tokens, 256);
    assert!(
        eng2_low_res_architecture_params("flux1_dev_control").is_none(),
        "conditioned-only flux1_dev_control stays excluded from ENG-2 low_res_start"
    );

    assert_eq!(CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES, 17_651_074_970);
    assert_eq!(FLUX1_LOW_RES_1024_SIX_BUFFER_CEILING_BYTES, 4_718_592);
    assert_eq!(
        CANDLE_FLUX1_DEV_Q4_1024_CONDITIONAL_LOW_RES_PEAK_BYTES,
        17_655_793_562
    );

    let spec = LowResStartSpec::new(4, Some(0.5));
    let resolved = spec
        .resolve_geometry(
            "flux1_dev",
            1024,
            1024,
            8,
            dev_params.vae_spatial_scale,
            dev_params.patch_size,
            dev_params.requires_multiple,
            dev_params.min_dim,
        )
        .expect("flux1_dev 1024x1024 resolves cleanly");
    let basis = EvidencePeakBasis::WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES;
    let trace = qualify_first_cohort_low_res_transition_bound(
        "flux1_dev",
        CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
        basis,
        &resolved,
        1,
    )
    .expect("first cohort qualification trace succeeds");
    assert_eq!(
        trace.six_buffer_ceiling.total_six_buffer_ceiling_bytes,
        4_718_592
    );

    // Exact conditional bound fits; one byte below refuses.
    let exact_fit = evaluate_worker_low_res_transition_admission(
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
    .expect("17,655,793,562 B exact equality must admit");
    assert!(exact_fit.low_res_active);
    assert_eq!(exact_fit.required_peak_bytes, 17_655_793_562);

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
    .expect_err("17,655,793,561 B must refuse");
    assert!(matches!(
        one_byte_below,
        LowResTransitionAdmissionRefusal::ExceedsEffectiveBudget {
            required_peak_bytes: 17_655_793_562,
            effective_budget_bytes: 17_655_793_561,
            deficit_bytes: 1,
            ..
        }
    ));

    // Ordinary peak without low_res_start admits unchanged at ordinary bytes, even under UnqualifiedRealEvidence,
    // while active low_res_start under UnqualifiedRealEvidence refuses fail-closed.
    let ordinary = evaluate_worker_low_res_transition_admission(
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
    .expect("ordinary T2I remains unaffected");
    assert!(!ordinary.low_res_active);

    let unqualified = evaluate_worker_low_res_transition_admission(
        "flux1_dev",
        CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
        basis,
        MemoryBudget {
            total_bytes: 64 * GIB,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        Some(&resolved),
        1,
        &LowResTransitionPricingPosture::UnqualifiedRealEvidence,
    )
    .expect_err("unqualified incremental real evidence must refuse low_res_start fail-closed");
    assert!(matches!(
        unqualified,
        LowResTransitionAdmissionRefusal::UnpricedTransitionIncrementsOnWholeRequestEvidence {
            ordinary_t2i_peak_bytes: 17_651_074_970,
            six_buffer_ceiling_bytes: 4_718_592,
            ..
        }
    ));

    for route_id in ["flux1_dev", "flux1_schnell"] {
        assert!(
            sga_capabilities::macos_mlx().routes[route_id]
                .capabilities
                .supports_low_res_start
        );
        assert!(
            sga_capabilities::candle_cuda().routes[route_id]
                .capabilities
                .supports_low_res_start
        );
    }
}

#[test]
fn m5_minimax_h3_envelopes_preserve_lifetimes_veda_sparse_and_host_ram_pool() {
    // 1. Canonical M5 (21+3 = 24 GiB) and 95 GiB control envelopes.
    let m5 = H3EnvelopeSpec::m5_24gib();
    m5.validate().expect("M5 24 GiB envelope validates");
    assert_eq!(m5.arm, H3EnvelopeArmKind::M5Streamed24GiB);
    assert_eq!(m5.pool_budget_bytes, H3_M5_POOL_BUDGET_BYTES);
    assert_eq!(m5.reserve_bytes, H3_M5_RESERVE_BYTES);
    assert_eq!(m5.total_envelope_bytes, H3_M5_TOTAL_ENVELOPE_BYTES);
    assert_eq!(m5.pool_budget_bytes, 21 * GIB);
    assert_eq!(m5.reserve_bytes, 3 * GIB);
    assert_eq!(m5.total_envelope_bytes, 24 * GIB);
    assert_eq!(m5.cublas_workspace_bytes, H3_CUBLASLT_WORKSPACE_BYTES);
    assert_eq!(m5.cublas_workspace_bytes, 32 * MIB);
    assert_eq!(m5.stream_component, Some(H3StreamComponentScope::Both));
    assert_eq!(m5.stream_window_size, Some(1));
    assert_eq!(
        (
            m5.canonical_width,
            m5.canonical_height,
            m5.canonical_frames,
            m5.canonical_steps
        ),
        (1344, 768, 345, 8)
    );

    let control = H3EnvelopeSpec::control_95gib();
    control
        .validate()
        .expect("95 GiB control envelope validates");
    assert_eq!(control.arm, H3EnvelopeArmKind::Control95GiB);
    assert_eq!(control.pool_budget_bytes, H3_CONTROL_95GIB_POOL_BYTES);
    assert_eq!(
        control.total_envelope_bytes,
        H3_CONTROL_95GIB_ENVELOPE_BYTES
    );
    assert_eq!(control.stream_component, m5.stream_component);
    assert_eq!(control.stream_window_size, m5.stream_window_size);

    // 2. Veda sparse vs dense fallback under the same canonical M5 envelope.
    let veda = VedaRequest {
        enabled: true,
        ..Default::default()
    };
    let sparse_plan = H3RenderPlan::m5_canonical_t2va_turbo8(Some(veda.clone()))
        .expect("M5 canonical sparse plan builds cleanly");
    let dense_plan = H3RenderPlan::m5_canonical_t2va_turbo8(None)
        .expect("M5 canonical dense fallback plan builds cleanly");
    assert!(matches!(
        sparse_plan.veda_policy,
        H3VedaExecutionPolicy::SparseWithDenseFallback {
            dense_fallback_supported: true,
            ..
        }
    ));
    assert_eq!(dense_plan.veda_policy, H3VedaExecutionPolicy::Disabled);
    assert_eq!(sparse_plan.envelope, m5);
    assert_eq!(dense_plan.envelope, m5);

    let mut req = GenerationRequest {
        width: 1344,
        height: 768,
        frames: Some(345),
        ..Default::default()
    };
    req.extensions.h3_mut().veda = Some(veda);
    for backend in [
        gen_core::veda::workspace::Backend::Cuda,
        gen_core::veda::workspace::Backend::Mlx,
    ] {
        let bound = gen_core_h3::veda::workspace::for_request(&req, backend)
            .expect("veda workspace computes")
            .expect("enabled veda returns WorkspaceBound");
        assert!(bound.total_bytes > 0);
        assert!(bound.dense_fallback_bytes > 0);
    }
    req.extensions.h3_mut().veda = None;
    assert!(gen_core_h3::veda::workspace::for_request(
        &req,
        gen_core::veda::workspace::Backend::Cuda
    )
    .expect("disabled veda succeeds")
    .is_none());

    // 3. Separate non-overlapping conditioning / denoise / decode lifetimes vs resident conversion.
    let three_stage = ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::ThreeStage);
    assert!(three_stage.drop_after_prompt_encode());
    assert!(three_stage.shed_dit_before_decode());
    assert!(three_stage.drops_after_phase(ResidencyPhaseKind::Denoise));
    let resident_lifetimes = three_stage.as_resident();
    assert!(!resident_lifetimes.drop_after_prompt_encode());
    assert!(!resident_lifetimes.shed_dit_before_decode());
    assert!(resident_lifetimes
        .edges
        .iter()
        .all(|edge| edge.policy == ComponentResidencyPolicy::KeepResident));

    // 4. Independent host RAM pool boundary (fail-closed on unknown None, exact boundary fit).
    let host_need = 4 * GIB;
    assert!(admit_h3_host_bytes(host_need, Some(host_need)).is_ok());
    let host_err = admit_h3_host_bytes(host_need, Some(host_need - 1))
        .unwrap_err()
        .to_string();
    assert!(
        host_err.contains("host") && host_err.contains("Free host RAM"),
        "unexpected host RAM error: {host_err}"
    );
    assert!(admit_h3_host_bytes(host_need, None).is_err());

    // 5. Shipped sga.capabilities/2 minimax_h3 routes preserve staging & conditioning modes.
    let mlx_h3 = &sga_capabilities::macos_mlx().routes["minimax_h3"];
    assert!(mlx_h3.memory.has_memory_contract);
    assert!(mlx_h3.memory.unconditionally_engages_staged_residency);
    assert_eq!(
        mlx_h3.memory.staged_residency_availability,
        "unconditionally_engaged"
    );
    assert_eq!(mlx_h3.memory.residency_phases.len(), 3);
    assert!(mlx_h3
        .conditioning
        .kinds
        .contains(&"refModLatent".to_owned()));
    assert!(mlx_h3.conditioning.kinds.contains(&"guideClip".to_owned()));

    let cuda_h3 = &sga_capabilities::candle_cuda().routes["minimax_h3"];
    assert!(cuda_h3.memory.has_memory_contract);
    assert!(cuda_h3.memory.supports_sequential_offload);
    assert_eq!(cuda_h3.memory.staged_residency_availability, "selectable");
    assert_eq!(cuda_h3.memory.residency_phases.len(), 3);
    assert!(cuda_h3.modes.contains(&"text_to_video".to_owned()));
    assert!(cuda_h3.modes.contains(&"image_to_video".to_owned()));
    assert!(cuda_h3.modes.contains(&"video_to_video".to_owned()));
}
