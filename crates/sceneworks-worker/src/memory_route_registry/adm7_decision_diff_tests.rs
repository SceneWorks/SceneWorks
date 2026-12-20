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
use crate::video_admission::{
    admit_h3_host_bytes, admit_video_generation, NativeQuantRequest, VideoAdmissionInputs,
    VideoAdmissionOutcome, VideoRuntimeMemoryState,
};
use gen_core::{
    CfgBatching, ComponentLifetimes, ComponentResidencyPolicy, EvidencePeakBasis, FfnChunk,
    FnExecutionGuard, GenerationMemory, GenerationRequest, GraphEvalCadence, LowResStartSpec,
    LowResTransitionAdmissionRefusal, LowResTransitionPricingPosture, MemoryBackend,
    MemoryBackendRealization, MemoryBudget, MemoryCacheState, MemoryCalibrationIdentity,
    MemoryConformanceState, MemoryEvidence, MemoryEvidenceDimensions, MemoryEvidenceKey,
    MemoryEvidenceVerdict, MemoryFormulaKind, MemoryGeometry, MemoryLifecycleCapabilities,
    MemoryMode, MemoryNumericTier, MemoryParameterRanges, MemoryParityContract, MemoryParityResult,
    MemoryPhase, MemoryPhaseFacts, MemoryProviderContract, MemoryReferenceShape, MemoryRunContext,
    MemoryRunHandle, MemoryRunOutcome, MemorySelection, MemoryStrategy, MemoryStrategyCapability,
    MemoryStrategyParameters, MemoryStrategySupport, MemoryWindowMaterialization,
    PrefixKvCacheMode, PreparedMemoryExecution, ResidencyPhaseKind, StagedWeightSchedule,
    StreamedWeightFacts, TransformerComponent, VedaRequest,
    CANDLE_FLUX1_DEV_Q4_1024_CONDITIONAL_LOW_RES_PEAK_BYTES,
    CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES, FLUX1_LOW_RES_1024_SIX_BUFFER_CEILING_BYTES,
};
use gen_core_h3::h3_plan::{
    H3EnvelopeArmKind, H3EnvelopeSpec, H3RenderPlan, H3StreamComponentScope, H3VedaExecutionPolicy,
    H3_CONTROL_95GIB_ENVELOPE_BYTES, H3_CONTROL_95GIB_POOL_BYTES, H3_CUBLASLT_WORKSPACE_BYTES,
    H3_M5_POOL_BUDGET_BYTES, H3_M5_RESERVE_BYTES, H3_M5_TOTAL_ENVELOPE_BYTES,
};
use sceneworks_core::memory_calibration::{Ltx25Decoder, Ltx25TransformerVariant};
use sceneworks_core::video_request::VideoLane;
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

fn sga_route_for(
    backend: MemoryRouteBackend,
    runtime_provider: &str,
) -> Option<&'static sga_capabilities::ExportedRouteV2> {
    let export = match backend {
        MemoryRouteBackend::Mlx => sga_capabilities::macos_mlx(),
        MemoryRouteBackend::Candle => sga_capabilities::candle_cuda(),
    };
    export.routes.get(runtime_provider)
}

fn sga_feature_applicable(route: &sga_capabilities::ExportedRouteV2, feature_id: &str) -> bool {
    route
        .features
        .iter()
        .find(|feature| feature.feature_id == feature_id)
        .is_some_and(|feature| feature.applicable)
}

fn sga_supports_strategy(
    route: &sga_capabilities::ExportedRouteV2,
    backend: MemoryBackend,
    load_shape: LoadShape,
    strategy: MemoryStrategy,
) -> bool {
    if !route.memory.has_memory_contract {
        return false;
    }
    match strategy {
        MemoryStrategy::Resident => true,
        MemoryStrategy::StagedResidency => {
            if !route.memory.has_memory_fixture {
                return false;
            }
            let explicit_or_requested = route.memory.staged_residency_availability != "absent"
                || route.memory.supports_sequential_offload
                || route.memory.unconditionally_engages_staged_residency
                || route
                    .memory
                    .request_memory_strategies
                    .iter()
                    .any(|name| name == "staged_residency");
            // Request-scoped Candle 3-stage image providers (e.g. Ideogram 4, SD3.5, Anima,
            // Kolors, Sana) execute prompt_encode -> denoise -> decode phase staging without exposing
            // an OffloadPolicy::Sequential knob, so SGA reports staged_residency_availability =
            // "absent". Multi-stage video routes (e.g. LTX 2.5 with upsample, or a route with
            // conditioning_encode) declare StagedResidency unsupported and must not match here.
            let candle_request_scoped = backend == MemoryBackend::Candle
                && route.memory.has_memory_behavior
                && route.weight_plan.source_kind == "snapshot_directory"
                && route
                    .memory
                    .residency_phases
                    .iter()
                    .map(|p| p.phase.as_str())
                    .eq(["prompt_encode", "denoise", "decode"]);
            explicit_or_requested || candle_request_scoped
        }
        MemoryStrategy::BoundedDecode => {
            route.memory.has_memory_fixture
                && (route
                    .memory
                    .request_memory_strategies
                    .iter()
                    .any(|name| name == "bounded_decode")
                    || sga_feature_applicable(route, "bounded_decode"))
        }
        MemoryStrategy::BoundedAttention => {
            route.memory.has_memory_fixture
                && (route
                    .memory
                    .request_memory_strategies
                    .iter()
                    .any(|name| name == "bounded_attention")
                    || sga_feature_applicable(route, "bounded_attention"))
        }
        MemoryStrategy::BoundedTransformerResidency => {
            if !route.memory.has_memory_fixture
                || !route.memory.has_memory_behavior
                || !matches!(load_shape, LoadShape::DeferredMaterialization)
            {
                return false;
            }
            route
                .memory
                .request_memory_strategies
                .iter()
                .any(|name| name == "bounded_transformer_residency")
                || sga_feature_applicable(route, "block_residency")
                || (route.modality == "image"
                    && (route.weight_plan.source_kind == "snapshot_directory"
                        || (route.weight_plan.source_kind == "directory_or_file"
                            && route.memory.supports_sequential_offload))
                    && route.memory.residency_phases.len() >= 3)
        }
    }
}

fn sga_derived_contract(
    route: &sga_capabilities::ExportedRouteV2,
    backend: MemoryBackend,
    load_shape: LoadShape,
) -> Option<MemoryProviderContract> {
    if !route.memory.has_memory_contract {
        return None;
    }
    let btr_supported = sga_supports_strategy(
        route,
        backend,
        load_shape,
        MemoryStrategy::BoundedTransformerResidency,
    );
    let realization = match backend {
        MemoryBackend::Candle => MemoryBackendRealization::CandleCuda {
            device_residency: true,
            host_backed_weights: true,
            host_to_device_block_materialization: btr_supported,
            block_materialization: MemoryWindowMaterialization::DeviceFormatTransfer,
        },
        MemoryBackend::Mlx => MemoryBackendRealization::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: matches!(load_shape, LoadShape::DeferredMaterialization),
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
    };
    let mut contract = MemoryProviderContract::compatibility_default(&route.route_id, realization);
    contract.load_shape = load_shape;
    contract.formula = MemoryFormulaKind::AssetBytesPlusHeadroom;
    let is_video = route.modality == "video";
    let staged_supported =
        sga_supports_strategy(route, backend, load_shape, MemoryStrategy::StagedResidency);
    let decode_supported =
        sga_supports_strategy(route, backend, load_shape, MemoryStrategy::BoundedDecode);
    let attention_supported =
        sga_supports_strategy(route, backend, load_shape, MemoryStrategy::BoundedAttention);
    contract.strategies = MemoryStrategy::ALL
        .into_iter()
        .map(|strategy| {
            let implemented = match strategy {
                MemoryStrategy::Resident => true,
                MemoryStrategy::StagedResidency => staged_supported,
                MemoryStrategy::BoundedDecode => decode_supported,
                MemoryStrategy::BoundedAttention => attention_supported,
                MemoryStrategy::BoundedTransformerResidency => btr_supported,
            };
            MemoryStrategyCapability {
                strategy,
                support: if implemented {
                    MemoryStrategySupport::Implemented
                } else {
                    MemoryStrategySupport::Missing
                },
                parameters: if !implemented {
                    Default::default()
                } else {
                    match strategy {
                        MemoryStrategy::BoundedDecode => MemoryParameterRanges {
                            decode_tile_edges: vec![256, 512],
                            decode_overlaps: vec![64, 128],
                            ..Default::default()
                        },
                        MemoryStrategy::BoundedAttention => MemoryParameterRanges {
                            attention_chunk_sizes: if is_video {
                                vec![1 << 20, 8 << 20, 32 << 20]
                            } else {
                                vec![1024]
                            },
                            ..Default::default()
                        },
                        MemoryStrategy::BoundedTransformerResidency => MemoryParameterRanges {
                            transformer_window_sizes: vec![1],
                            transformer_window_components: vec![TransformerComponent::Both],
                            ..Default::default()
                        },
                        _ => Default::default(),
                    }
                },
            }
        })
        .collect();
    contract.lifecycle = MemoryLifecycleCapabilities {
        phases: if route.memory.residency_phases.len() >= 2 {
            vec![
                MemoryPhase::Conditioning,
                MemoryPhase::Denoise,
                MemoryPhase::Decode,
            ]
        } else {
            vec![MemoryPhase::Conditioning]
        },
        synchronized_phase_release: staged_supported,
        decode_tiling: decode_supported,
        attention_chunking: attention_supported,
        transformer_window_materialization: btr_supported,
    };
    contract.calibration = None;
    assert!(
        contract.conformance_errors().is_empty(),
        "SGA-derived contract for {} must satisfy conformance: {:?}",
        route.route_id,
        contract.conformance_errors()
    );
    Some(contract)
}

fn ladder_domain_fixture_contract(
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
        "ladder domain fixture contract for {provider} must satisfy conformance: {:?}",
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
        mlx.routes.len() >= 61,
        "macos-mlx route count regressed: {}",
        mlx.routes.len()
    );
    let mlx_mc = mlx
        .routes
        .values()
        .filter(|route| route.memory.has_memory_contract)
        .count();
    assert!(
        mlx_mc >= 52,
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
        cuda.routes.len() >= 71,
        "candle-cuda route count regressed: {}",
        cuda.routes.len()
    );
    let cuda_mc = cuda
        .routes
        .values()
        .filter(|route| route.memory.has_memory_contract)
        .count();
    assert!(
        cuda_mc >= 46,
        "candle-cuda has_memory_contract count regressed: {cuda_mc}"
    );
    let cuda_flux = &cuda.routes["flux1_dev"];
    assert!(cuda_flux.memory.has_memory_contract);
    assert!(cuda_flux.memory.supports_sequential_offload);
    assert!(cuda_flux.memory.has_render_plan);
    assert!(cuda_flux.capabilities.supports_low_res_start);
    let cuda_sdxl = &cuda.routes["sdxl"];
    assert!(!cuda_sdxl.memory.supports_sequential_offload);
    // The native route contract stages unconditionally even though the public descriptor
    // offers no selectable sequential-offload control.
    assert!(cuda_sdxl.memory.unconditionally_engages_staged_residency);
    assert_eq!(
        cuda_sdxl.memory.staged_residency_availability,
        "unconditionally_engaged"
    );

    let cpu = sga_capabilities::candle_cpu();
    assert!(
        cpu.routes.len() >= 70,
        "candle-cpu route count regressed: {}",
        cpu.routes.len()
    );
    let cpu_mc = cpu
        .routes
        .values()
        .filter(|route| route.memory.has_memory_contract)
        .count();
    assert!(
        cpu_mc >= 22,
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

    // Verify every shipping manifest's declaration parsers succeed cleanly instead of silently
    // skipping Err(()).
    for (&model_id, manifest) in &models_by_id {
        assert!(
            has_relevant_mlx_request_declaration(manifest).is_ok(),
            "{model_id}: malformed MLX request declaration"
        );
        assert!(
            has_relevant_btr_declaration(manifest, MemoryRouteBackend::Mlx).is_ok(),
            "{model_id}: malformed MLX BTR declaration"
        );
        assert!(
            has_relevant_btr_declaration(manifest, MemoryRouteBackend::Candle).is_ok(),
            "{model_id}: malformed Candle BTR declaration"
        );
    }

    #[cfg(native_lane)]
    let surface_inventory = crate::inference_runtime::media()
        .memory_contract_surfaces()
        .expect("live runtime weights-free contract surface inventory must conform");
    #[cfg(native_lane)]
    assert!(
        !surface_inventory.is_empty(),
        "live native runtime must publish non-empty memory_contract_surfaces"
    );

    // 1. MLX deferred & request-strategy decision diff across all declared coordinates.
    let mut mlx_admissible_checked = 0_usize;
    let mut mlx_pid_mismatch_checked = 0_usize;
    let mut mlx_policy_chained = 0_usize;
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
            let sga_route = sga_route_for(MemoryRouteBackend::Mlx, runtime_provider)
                .unwrap_or_else(|| {
                    panic!("{model_id}->{runtime_provider}: missing MLX route in sga_capabilities")
                });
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

                    let contexts: Vec<(MemoryRouteRequestContext, bool)> = match request_contexts {
                        Some(entries) => {
                            let mut expanded = Vec::new();
                            for ctx in entries {
                                let Some(mode) = ctx
                                    .get("mode")
                                    .and_then(Value::as_str)
                                    .and_then(MemoryRouteMode::from_manifest)
                                else {
                                    continue;
                                };
                                if !modes.contains(&mode.as_str()) {
                                    continue;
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
                                    continue;
                                }
                                let ref_counts: Vec<u32> = ctx
                                    .get("referenceCounts")
                                    .and_then(Value::as_array)
                                    .expect("MLX requestContext.referenceCounts array")
                                    .iter()
                                    .map(|value| value.as_u64().expect("u64 referenceCount") as u32)
                                    .collect();
                                let pid_flags: Vec<bool> = ctx
                                    .get("pid")
                                    .and_then(Value::as_array)
                                    .expect("MLX requestContext.pid array")
                                    .iter()
                                    .map(|value| value.as_bool().expect("bool pid flag"))
                                    .collect();
                                let has_phases = ctx
                                    .get("hasPhases")
                                    .and_then(Value::as_bool)
                                    .expect("MLX requestContext.hasPhases");
                                for ref_count in ref_counts {
                                    for &use_pid in &pid_flags {
                                        expanded.push((
                                            MemoryRouteRequestContext {
                                                mode,
                                                reference_count: ref_count,
                                                use_pid,
                                                has_phases,
                                            },
                                            use_pid == base_spec.pid.is_some(),
                                        ));
                                    }
                                }
                            }
                            expanded
                        }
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
                            .map(|mode| {
                                (
                                    MemoryRouteRequestContext {
                                        mode,
                                        reference_count: 0,
                                        use_pid: base_spec.pid.is_some(),
                                        has_phases: false,
                                    },
                                    true,
                                )
                            })
                            .collect(),
                    };

                    for (context, expect_admissible) in contexts {
                        let evaluated = evaluate_declared_mlx_load_shape_for_request_with_strategy(
                            runtime_provider,
                            Some(tier.as_str()),
                            Some(context.mode),
                            manifest,
                            base_spec.clone(),
                            context,
                            |candidate, strategy| {
                                sga_supports_strategy(
                                    sga_route,
                                    MemoryBackend::Mlx,
                                    candidate.load_shape,
                                    strategy,
                                )
                            },
                        );
                        if !expect_admissible {
                            mlx_pid_mismatch_checked += 1;
                            assert_eq!(
                                evaluated.load_shape_declaration_result,
                                LoadShapeDeclarationResult::Refused,
                                "{model_id}->{runtime_provider}/{}/{}/{}: mismatched PiD \
                                 flag {:?} vs spec.pid={} must fail closed",
                                tier.as_str(),
                                context.mode.as_str(),
                                profile.as_str(),
                                context.use_pid,
                                base_spec.pid.is_some(),
                            );
                            continue;
                        }
                        mlx_admissible_checked += 1;
                        if evaluated.load_shape_declaration_result
                            == LoadShapeDeclarationResult::Refused
                        {
                            mlx_newly_refused.push(format!(
                                "sga:{model_id}->{runtime_provider}/{}/{}/{}/ref={}/pid={}",
                                tier.as_str(),
                                context.mode.as_str(),
                                profile.as_str(),
                                context.reference_count,
                                context.use_pid,
                            ));
                            continue;
                        }
                        if evaluated.load_shape_declaration_result
                            == LoadShapeDeclarationResult::Applied
                        {
                            mlx_policy_chained += 1;
                            let post_policy = apply_declared_mlx_load_policy_for_request(
                                runtime_provider,
                                Some(tier.as_str()),
                                Some(context.mode),
                                manifest,
                                evaluated.clone(),
                                context,
                            );
                            if post_policy.load_shape_declaration_result
                                == LoadShapeDeclarationResult::Refused
                            {
                                mlx_newly_refused.push(format!(
                                    "policy_chain:{model_id}->{runtime_provider}/{}/{}/{}/ref={}",
                                    tier.as_str(),
                                    context.mode.as_str(),
                                    profile.as_str(),
                                    context.reference_count,
                                ));
                            }
                        }

                        #[cfg(target_os = "macos")]
                        {
                            let mut observed_strategy = None;
                            let mut runtime_implements = false;
                            let live_evaluated =
                                evaluate_declared_mlx_load_shape_for_request_with_strategy(
                                    runtime_provider,
                                    Some(tier.as_str()),
                                    Some(context.mode),
                                    manifest,
                                    base_spec.clone(),
                                    context,
                                    |candidate, strategy| {
                                        let runtime_contract = crate::inference_runtime::media()
                                            .weights_free_memory_contract(
                                                runtime_provider,
                                                candidate,
                                            )
                                            .unwrap_or_else(|error| {
                                                panic!(
                                                    "{model_id}->{runtime_provider}: live \
                                                     weights_free_memory_contract failed: {error}"
                                                )
                                            })
                                            .unwrap_or_else(|| {
                                                panic!(
                                                    "{model_id}->{runtime_provider}: registered \
                                                     MLX route missing weights_free_memory_contract"
                                                )
                                            });
                                        observed_strategy = Some(strategy);
                                        let directly_implemented = runtime_contract
                                            .capability(strategy)
                                            .is_some_and(|cap| {
                                                cap.support == MemoryStrategySupport::Implemented
                                            });
                                        // On FLUX.2 Klein clean-base PiD loads, `klein_memory_contract_spec`
                                        // declares `allow_pid_when_clean_base: true` (checked above via
                                        // `runtime_contract`), while `mlx-gen-flux2`'s `build_klein_contract`
                                        // and `weights_free_klein_contract` strip `derive_spec.pid` before
                                        // `RouteRecord::derive_memory_contract_with_overrides` so `gen-core`'s
                                        // `has_any_overlay` does not trip `DisallowAllOverlays` on PiD.
                                        runtime_implements = if directly_implemented {
                                            true
                                        } else if matches!(
                                            runtime_provider,
                                            "flux2_klein_9b"
                                                | "flux2_klein_9b_edit"
                                                | "flux2_klein_9b_kv_edit"
                                        ) && candidate.pid.is_some()
                                            && strategy
                                                == MemoryStrategy::BoundedTransformerResidency
                                            && candidate.adapters.is_empty()
                                            && candidate.control.is_none()
                                            && candidate.extra_controls.is_empty()
                                            && candidate.ip_adapter.is_none()
                                            && candidate.identity.is_none()
                                            && candidate.text_encoder.is_none()
                                            && candidate.components.is_empty()
                                        {
                                            assert!(
                                                runtime_contract
                                                    .capability(MemoryStrategy::StagedResidency)
                                                    .is_some_and(|cap| {
                                                        cap.support
                                                            == MemoryStrategySupport::Implemented
                                                    }),
                                                "{model_id}->{runtime_provider}: PiD clean-base \
                                                 weights_free contract must still implement StagedResidency"
                                            );
                                            let mut without_pid = candidate.clone();
                                            without_pid.pid = None;
                                            crate::inference_runtime::media()
                                                .weights_free_memory_contract(
                                                    runtime_provider,
                                                    &without_pid,
                                                )
                                                .expect("Klein without_pid weights_free contract")
                                                .expect("Klein registered RouteRecord")
                                                .capability(strategy)
                                                .is_some_and(|cap| {
                                                    cap.support
                                                        == MemoryStrategySupport::Implemented
                                                })
                                        } else {
                                            false
                                        };
                                        runtime_implements
                                    },
                                );
                            if let Some(strategy) = observed_strategy {
                                assert!(
                                    runtime_implements,
                                    "live MLX weights_free_memory_contract for {model_id}->{runtime_provider} \
                                     /{}/{}/{} must implement {:?}",
                                    tier.as_str(),
                                    context.mode.as_str(),
                                    profile.as_str(),
                                    strategy,
                                );
                                let media = crate::inference_runtime::media();
                                let is_surface_route = media
                                    .memory_strategy_registrations()
                                    .any(|reg| reg.provider_id == runtime_provider)
                                    && media
                                        .route_record(runtime_provider)
                                        .and_then(|route| route.structure.memory_contract.as_ref())
                                        .is_some_and(|mem| !mem.resident_only);
                                if is_surface_route {
                                    assert!(
                                        surface_inventory.iter().any(|surface| {
                                            surface.contract.provider_id == runtime_provider
                                        }),
                                        "live MLX memory_contract_surfaces missing {runtime_provider}",
                                    );
                                    // Plain surface specs construct bare Dir `LoadSpec`s without
                                    // control/ip-adapter overlays; overlay-gated control routes are
                                    // already checked directly via `weights_free_memory_contract`
                                    // above using the exact profile `LoadSpec`.
                                    if profile == MemoryRouteLoadProfile::Plain {
                                        assert!(
                                            surface_inventory.iter().any(|surface| {
                                                surface.contract.provider_id == runtime_provider
                                                    && surface
                                                        .contract
                                                        .capability(strategy)
                                                        .is_some_and(|cap| {
                                                            cap.support
                                                                == MemoryStrategySupport::Implemented
                                                        })
                                            }),
                                            "live MLX memory_contract_surfaces missing {runtime_provider} {:?}",
                                            strategy,
                                        );
                                    }
                                }
                            }
                            assert_ne!(
                                live_evaluated.load_shape_declaration_result,
                                LoadShapeDeclarationResult::Refused,
                                "live MLX weights_free selector refused {model_id}->{runtime_provider}"
                            );
                            if live_evaluated.load_shape_declaration_result
                                == LoadShapeDeclarationResult::Applied
                            {
                                let live_chained = apply_declared_mlx_load_policy_for_request(
                                    runtime_provider,
                                    Some(tier.as_str()),
                                    Some(context.mode),
                                    manifest,
                                    live_evaluated,
                                    context,
                                );
                                assert_eq!(
                                    live_chained.load_shape_declaration_result,
                                    LoadShapeDeclarationResult::Applied,
                                    "live MLX policy chain refused {model_id}->{runtime_provider}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        mlx_admissible_checked >= 150,
        "expected wide MLX route+reference+pid decision coverage, got {mlx_admissible_checked}"
    );
    assert!(
        mlx_pid_mismatch_checked > 0,
        "expected crossed PiD requestContext coordinates to be tested and refused"
    );
    assert!(
        mlx_policy_chained > 0,
        "expected Applied MLX routes to be chained through apply_declared_mlx_load_policy_for_request"
    );
    assert!(
        mlx_newly_refused.is_empty(),
        "ADM-7 zero unapproved new MLX refusals violated: {mlx_newly_refused:?}"
    );

    // 2. Candle request-strategy decision diff across ALL shipped request-strategy coordinates
    //    and every reference count + pid flag declared in requestContexts.
    let request_witnesses = declared_candle_request_strategy_route_witnesses(models)
        .expect("shipped Candle request strategy witnesses must parse");
    assert!(
        request_witnesses.len() >= 150,
        "expected >=150 Candle request-strategy witnesses, got {}",
        request_witnesses.len()
    );
    let mut candle_request_checked = 0_usize;
    let mut candle_bespoke_instantid_checked = 0_usize;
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
            let sga_route = sga_route_for(MemoryRouteBackend::Candle, runtime_provider)
                .unwrap_or_else(|| {
                    panic!(
                        "{model_id}->{runtime_provider}: missing Candle route in sga_capabilities"
                    )
                });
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
                        let pid_flags: Vec<bool> = ctx
                            .get("pid")
                            .and_then(Value::as_array)
                            .expect("pid array")
                            .iter()
                            .map(|value| value.as_bool().expect("bool pid flag"))
                            .collect();
                        let ref_counts: Vec<u32> = ctx
                            .get("referenceCounts")
                            .and_then(Value::as_array)
                            .expect("referenceCounts array")
                            .iter()
                            .map(|value| value.as_u64().expect("u64 referenceCount") as u32)
                            .collect();
                        let has_phases = ctx
                            .get("hasPhases")
                            .and_then(Value::as_bool)
                            .expect("hasPhases");

                        for ref_count in ref_counts {
                            for &use_pid in &pid_flags {
                                let context = MemoryRouteRequestContext {
                                    mode,
                                    reference_count: ref_count,
                                    use_pid,
                                    has_phases,
                                };
                                // InstantID is intentionally registered without a shared
                                // `memory_strategy` contract (`BESPOKE_PROVIDERS`, using
                                // `instantid_provider_contract` directly), so SGA accurately
                                // reports `has_memory_contract == false`. Verify that bespoke
                                // invariant directly instead of mocking `synthetic_full_contract`.
                                if !sga_route.memory.has_memory_contract {
                                    assert_eq!(
                                        runtime_provider, "instantid",
                                        "only bespoke instantid may omit sga has_memory_contract"
                                    );
                                    candle_bespoke_instantid_checked += 1;
                                    let refused = declared_candle_request_strategy_contract_with(
                                        runtime_provider,
                                        Some(tier.as_str()),
                                        manifest,
                                        &spec,
                                        context,
                                        |_| None,
                                    );
                                    assert!(
                                        matches!(refused, DeclaredCandleStrategyContract::Refused),
                                        "bespoke instantid without registered memory_strategy must \
                                         fail closed if routed through shared strategy selector"
                                    );
                                    #[cfg(all(
                                        not(target_os = "macos"),
                                        feature = "backend-candle"
                                    ))]
                                    {
                                        assert!(
                                            crate::inference_runtime::media()
                                                .memory_strategy_contract(runtime_provider, &spec)
                                                .expect("instantid lookup")
                                                .is_none(),
                                            "instantid must stay bespoke in memory_strategy_contract"
                                        );
                                        let wf = crate::inference_runtime::media()
                                            .weights_free_memory_contract(runtime_provider, &spec)
                                            .expect("instantid weights_free contract")
                                            .expect("instantid RouteRecord has structure.memory_contract");
                                        assert!(wf
                                            .capability(MemoryStrategy::StagedResidency)
                                            .is_some_and(|cap| {
                                                cap.support == MemoryStrategySupport::Implemented
                                            }));
                                    }
                                    continue;
                                }

                                candle_request_checked += 1;
                                let result = declared_candle_request_strategy_contract_with(
                                    runtime_provider,
                                    Some(tier.as_str()),
                                    manifest,
                                    &spec,
                                    context,
                                    |candidate| {
                                        sga_derived_contract(
                                            sga_route,
                                            MemoryBackend::Candle,
                                            candidate.load_shape,
                                        )
                                    },
                                );
                                if !matches!(result, DeclaredCandleStrategyContract::Applied { .. })
                                {
                                    candle_request_refused.push(format!(
                                        "sga:{model_id}->{runtime_provider}/{}/{}/{}/ref={ref_count}/pid={use_pid}",
                                        tier.as_str(),
                                        mode.as_str(),
                                        profile.as_str()
                                    ));
                                }

                                #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
                                {
                                    let live = declared_candle_request_strategy_contract_with(
                                        runtime_provider,
                                        Some(tier.as_str()),
                                        manifest,
                                        &spec,
                                        context,
                                        |candidate| {
                                            crate::inference_runtime::media()
                                                .weights_free_memory_contract(
                                                    runtime_provider,
                                                    candidate,
                                                )
                                                .unwrap_or_else(|error| {
                                                    panic!(
                                                        "{model_id}->{runtime_provider}: live \
                                                         weights_free_memory_contract failed: \
                                                         {error}"
                                                    )
                                                })
                                        },
                                    );
                                    if !matches!(
                                        live,
                                        DeclaredCandleStrategyContract::Applied { .. }
                                    ) {
                                        candle_request_refused.push(format!(
                                            "live_wf:{model_id}->{runtime_provider}/{}/{}/{}/ref={ref_count}/pid={use_pid}",
                                            tier.as_str(),
                                            mode.as_str(),
                                            profile.as_str()
                                        ));
                                    }
                                    let media = crate::inference_runtime::media();
                                    let is_surface_route = media
                                        .memory_strategy_registrations()
                                        .any(|reg| reg.provider_id == runtime_provider)
                                        && media
                                            .route_record(runtime_provider)
                                            .and_then(|route| {
                                                route.structure.memory_contract.as_ref()
                                            })
                                            .is_some_and(|mem| !mem.resident_only);
                                    if is_surface_route {
                                        assert!(
                                            surface_inventory.iter().any(|surface| {
                                                surface.contract.provider_id == runtime_provider
                                            }),
                                            "live Candle memory_contract_surfaces missing {runtime_provider}",
                                        );
                                        if profile == MemoryRouteLoadProfile::Plain {
                                            assert!(
                                                surface_inventory.iter().any(|surface| {
                                                    surface.contract.provider_id == runtime_provider
                                                        && surface
                                                            .contract
                                                            .capability(MemoryStrategy::StagedResidency)
                                                            .is_some_and(|cap| {
                                                                cap.support
                                                                    == MemoryStrategySupport::Implemented
                                                            })
                                                }),
                                                "live Candle memory_contract_surfaces missing {runtime_provider} StagedResidency"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        candle_request_checked >= request_witnesses.len(),
        "expected >= {} Candle request cells, checked {candle_request_checked}",
        request_witnesses.len()
    );
    assert!(
        candle_bespoke_instantid_checked > 0,
        "expected bespoke instantid coordinate verification"
    );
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
            if !has_relevant_btr_declaration(manifest, MemoryRouteBackend::Candle)
                .expect("well-formed Candle BTR declaration")
            {
                continue;
            }
            let sga_route = sga_route_for(MemoryRouteBackend::Candle, witness.provider)
                .unwrap_or_else(|| {
                    panic!(
                        "{model_id}->{}: missing Candle BTR route in sga_capabilities",
                        witness.provider
                    )
                });
            let spec =
                spec_for_profile(witness.tier, witness.load_profile).with_resolved_route(model_id);
            candle_btr_checked += 1;
            let evaluated = evaluate_declared_candle_load_shape_with(
                witness.provider,
                Some(witness.tier.as_str()),
                Some(witness.mode),
                manifest,
                spec.clone(),
                false,
                |candidate| {
                    sga_supports_strategy(
                        sga_route,
                        MemoryBackend::Candle,
                        candidate.load_shape,
                        MemoryStrategy::BoundedTransformerResidency,
                    )
                },
            );
            if evaluated.load_shape_declaration_result == LoadShapeDeclarationResult::Refused {
                candle_btr_refused.push(format!("sga:{model_id}->{witness:?}"));
            }

            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            {
                let live_evaluated = evaluate_declared_candle_load_shape_with(
                    witness.provider,
                    Some(witness.tier.as_str()),
                    Some(witness.mode),
                    manifest,
                    spec,
                    false,
                    |candidate| {
                        crate::inference_runtime::media()
                            .weights_free_memory_contract(witness.provider, candidate)
                            .unwrap_or_else(|error| {
                                panic!(
                                    "{model_id}->{}: live BTR weights_free_memory_contract failed: {error}",
                                    witness.provider
                                )
                            })
                            .is_some_and(|live_contract| {
                                live_contract
                                    .capability(MemoryStrategy::BoundedTransformerResidency)
                                    .is_some_and(|cap| {
                                        cap.support == MemoryStrategySupport::Implemented
                                    })
                            })
                    },
                );
                if live_evaluated.load_shape_declaration_result
                    == LoadShapeDeclarationResult::Refused
                {
                    candle_btr_refused.push(format!("live_wf:{model_id}->{witness:?}"));
                }
                let media = crate::inference_runtime::media();
                let is_surface_route = media
                    .memory_strategy_registrations()
                    .any(|reg| reg.provider_id == witness.provider)
                    && media
                        .route_record(witness.provider)
                        .and_then(|route| route.structure.memory_contract.as_ref())
                        .is_some_and(|mem| !mem.resident_only);
                if is_surface_route {
                    assert!(
                        surface_inventory
                            .iter()
                            .any(|surface| { surface.contract.provider_id == witness.provider }),
                        "live Candle memory_contract_surfaces missing {}",
                        witness.provider
                    );
                    if witness.load_profile == MemoryRouteLoadProfile::Plain {
                        assert!(
                            surface_inventory.iter().any(|surface| {
                                surface.contract.provider_id == witness.provider
                                    && surface
                                        .contract
                                        .capability(MemoryStrategy::BoundedTransformerResidency)
                                        .is_some_and(|cap| {
                                            cap.support == MemoryStrategySupport::Implemented
                                        })
                            }),
                            "live Candle memory_contract_surfaces missing {} BTR",
                            witness.provider
                        );
                    }
                }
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

    // 4. Crossed route & discriminating rung-drop mutation checks fail closed.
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
        |candidate| {
            sga_supports_strategy(
                sga_route_for(MemoryRouteBackend::Candle, "flux1_dev").expect("flux1_dev"),
                MemoryBackend::Candle,
                candidate.load_shape,
                MemoryStrategy::BoundedTransformerResidency,
            )
        },
    );
    assert_eq!(
        refused_candle.load_shape_declaration_result,
        LoadShapeDeclarationResult::Refused
    );

    // Dropping BoundedTransformerResidency on a shipping BTR route must immediately refuse.
    let qwen_manifest = models_by_id["qwen_image"];
    let qwen_spec = spec_for_profile(MemoryRouteTier::Q4, MemoryRouteLoadProfile::Plain)
        .with_resolved_route("qwen_image");
    let qwen_btr_dropped = evaluate_declared_mlx_load_shape_for_request_with_strategy(
        "qwen_image",
        Some("q4"),
        Some(MemoryRouteMode::TextToImage),
        qwen_manifest,
        qwen_spec,
        MemoryRouteRequestContext {
            mode: MemoryRouteMode::TextToImage,
            reference_count: 0,
            use_pid: false,
            has_phases: false,
        },
        |_candidate, strategy| strategy != MemoryStrategy::BoundedTransformerResidency,
    );
    assert_eq!(
        qwen_btr_dropped.load_shape_declaration_result,
        LoadShapeDeclarationResult::Refused,
        "dropping BoundedTransformerResidency must cause selector refusal"
    );

    // Dropping StagedResidency on a shipping Candle staged-request route must immediately refuse.
    let krea_manifest = models_by_id["krea_2_raw"];
    let krea_spec = spec_for_profile(MemoryRouteTier::Q4, MemoryRouteLoadProfile::Plain)
        .with_resolved_route("krea_2_raw");
    let mut dropped_staged = sga_derived_contract(
        sga_route_for(MemoryRouteBackend::Candle, "krea_2_raw").expect("candle krea_2_raw"),
        MemoryBackend::Candle,
        LoadShape::EagerMaterialization,
    )
    .expect("krea_2_raw contract");
    dropped_staged
        .strategies
        .iter_mut()
        .find(|cap| cap.strategy == MemoryStrategy::StagedResidency)
        .expect("StagedResidency entry")
        .support = MemoryStrategySupport::Missing;
    let krea_staged_dropped = declared_candle_request_strategy_contract_with(
        "krea_2_raw",
        Some("q4"),
        krea_manifest,
        &krea_spec,
        MemoryRouteRequestContext {
            mode: MemoryRouteMode::TextToImage,
            reference_count: 0,
            use_pid: false,
            has_phases: false,
        },
        |_| Some(dropped_staged),
    );
    assert!(
        matches!(krea_staged_dropped, DeclaredCandleStrategyContract::Refused),
        "dropping StagedResidency must cause Candle request-strategy selector refusal"
    );
}

#[test]
fn adm7_shared_ladder_and_prepared_memory_execution_cover_all_rungs_and_preserve_domains() {
    for (backend_kind, backend_str) in [
        (MemoryBackend::Mlx, "mlx"),
        (MemoryBackend::Candle, "candle"),
    ] {
        let contract = ladder_domain_fixture_contract(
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
    assert!(cuda_h3.memory.unconditionally_engages_staged_residency);
    assert_eq!(
        cuda_h3.memory.staged_residency_availability,
        "unconditionally_engaged"
    );
    assert_eq!(cuda_h3.memory.residency_phases.len(), 3);
    assert!(cuda_h3.modes.contains(&"text_to_video".to_owned()));
    assert!(cuda_h3.modes.contains(&"image_to_video".to_owned()));
    assert!(cuda_h3.modes.contains(&"video_to_video".to_owned()));
}

fn tier_from_key(tier: &str) -> MemoryNumericTier {
    match tier {
        "q4" => MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        },
        "q8" => MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q8),
            component_precision_floors: &[],
        },
        "nvfp4" => MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Nvfp4),
            component_precision_floors: &[],
        },
        "fp8r" => MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Fp8Rowwise),
            component_precision_floors: &[],
        },
        "bf16" => MemoryNumericTier {
            precision: Precision::Bf16,
            quant: None,
            component_precision_floors: &[],
        },
        other => panic!("unsupported ADM-7 tier key {other}"),
    }
}

fn spec_for_tier_key(tier: &str, load_shape: LoadShape, model_id: &str) -> LoadSpec {
    let base = LoadSpec::new(WeightsSource::Dir("fixture".into()))
        .with_load_shape(load_shape)
        .with_resolved_route(model_id);
    match tier {
        "q4" => base.with_quant(Quant::Q4),
        "q8" => base.with_quant(Quant::Q8),
        "nvfp4" => base.with_quant(Quant::Nvfp4),
        "fp8r" => base.with_quant(Quant::Fp8Rowwise),
        "bf16" => base,
        other => panic!("unsupported ADM-7 tier key {other}"),
    }
}

fn manifest_declares_backend_tier(
    manifest: &JsonObject<String, Value>,
    backend: MemoryRouteBackend,
    engine_id: &str,
    tier: &str,
) -> bool {
    let Some(contract) = manifest_contract(manifest, backend) else {
        return false;
    };
    let Some(contract_provider) = contract.get("provider").and_then(Value::as_str) else {
        return false;
    };
    let Some(implementations) = contract.get("implementations").and_then(Value::as_array) else {
        return false;
    };
    implementations.iter().any(|imp| {
        let provider = imp
            .get("runtimeProvider")
            .and_then(Value::as_str)
            .unwrap_or(contract_provider);
        provider == engine_id && string_array(imp.get("tiers")).contains(&tier)
    })
}

fn manifest_tier_weights_bytes(
    manifest: &JsonObject<String, Value>,
    backend: &str,
    tier: &str,
) -> Option<u64> {
    let backend_obj = manifest.get(backend).and_then(Value::as_object);
    for table_key in ["vramGbByTier", "memoryGbByTier", "minMemoryGbByTier"] {
        if let Some(gb) = backend_obj
            .and_then(|b| b.get(table_key))
            .and_then(Value::as_object)
            .and_then(|t| t.get(tier))
            .and_then(Value::as_f64)
        {
            return Some((gb * GIB as f64).round() as u64);
        }
    }
    let platform = if backend == "mlx" { "macos" } else { "linux" };
    let download_bytes: u64 =
        manifest
            .get("downloads")
            .and_then(Value::as_array)
            .map(|entries| {
                entries
                    .iter()
                    .filter_map(|entry| {
                        let obj = entry.as_object()?;
                        let variant = obj.get("variant").and_then(Value::as_str)?;
                        if variant != tier {
                            return None;
                        }
                        let platform_ok =
                            obj.get("platforms").and_then(Value::as_array).is_none_or(
                                |platforms| platforms.iter().any(|p| p.as_str() == Some(platform)),
                            );
                        platform_ok.then(|| obj.get("estimatedSizeBytes")?.as_u64())?
                    })
                    .sum()
            })
            .unwrap_or(0);
    (download_bytes > 0).then_some(download_bytes)
}

fn empty_phase_facts() -> MemoryPhaseFacts {
    MemoryPhaseFacts::staged(StagedWeightSchedule::ThreeStage)
}

fn hydrate_contract_facts(
    mut contract: MemoryProviderContract,
    base_bytes: u64,
    conditioning_share_num: u64,
    conditioning_share_den: u64,
) -> MemoryProviderContract {
    let conditioning_bytes = base_bytes * conditioning_share_num / conditioning_share_den;
    let mut transformer_bytes = base_bytes.saturating_sub(conditioning_bytes);
    if let MemoryFormulaKind::ComponentPhaseEnvelope {
        resident_components,
        ..
    } = &mut contract.formula
    {
        for component in resident_components {
            if matches!(
                component.kind,
                gen_core::MemoryComponentKind::TransformerSubStack(_)
            ) && component.resident_bytes > transformer_bytes
            {
                let capped = transformer_bytes / 2;
                component.resident_bytes = capped.max(1);
                if let gen_core::MemoryComponentResidency::PrecomputedThenEvicted {
                    retained_bytes,
                    ..
                } = &mut component.residency
                {
                    *retained_bytes = (*retained_bytes).min(component.resident_bytes / 2);
                }
            }
        }
    }
    if contract.asset_facts.base_bytes > 0 {
        let min_base = contract
            .asset_facts
            .conditioning_bytes
            .saturating_add(contract.asset_facts.transformer_bytes)
            .saturating_add(contract.asset_facts.decoder_bytes);
        transformer_bytes = transformer_bytes.max(min_base);
    }
    let adjusted_base = conditioning_bytes.saturating_add(transformer_bytes);
    contract.asset_facts.base_bytes = adjusted_base;
    contract.asset_facts.conditioning_bytes = conditioning_bytes;
    contract.asset_facts.transformer_bytes = transformer_bytes;
    contract.asset_facts.decoder_bytes = 0;

    if contract
        .capability(MemoryStrategy::BoundedTransformerResidency)
        .is_some_and(|cap| cap.support == MemoryStrategySupport::Implemented)
    {
        let block_count = 40_usize;
        let block_bytes = (transformer_bytes / block_count as u64).max(1);
        let mut blocks = vec![block_bytes; block_count];
        if let Some(last) = blocks.last_mut() {
            *last = transformer_bytes.saturating_sub(block_bytes * (block_count as u64 - 1));
        }
        let phase_facts = contract.phase_facts.get_or_insert_with(empty_phase_facts);
        phase_facts.transformer_stream = Some(StreamedWeightFacts {
            resident_bytes: 0,
            stacks: vec![blocks],
        });
    }
    assert!(
        contract.conformance_errors().is_empty(),
        "hydrated contract for {} must conform: {:?}",
        contract.provider_id,
        contract.conformance_errors()
    );
    contract
}

/// Binary-search the exact 1-byte admission ceiling for a monotonic budget-gated predicate over
/// `[low, high]`. Panics if `high` does not admit or `low` is already admitted so exact/under-1
/// assertions are never vacuous.
fn find_exact_budget_threshold(low: u64, high: u64, fits: impl Fn(u64) -> bool) -> u64 {
    assert!(fits(high), "upper budget bound {high} must admit");
    assert!(
        !fits(low),
        "lower budget bound {low} must refuse so exact threshold is bracketed"
    );
    let mut lo = low;
    let mut hi = high;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    assert!(fits(hi), "computed threshold {hi} must admit");
    assert!(!fits(hi - 1), "one byte below {hi} must refuse");
    hi
}

#[test]
fn adm7_mlx_request_consumer_decision_diff_across_routes_tiers_geometries_budgets() {
    use crate::mlx_fit_gate::{
        request_geometry, select_request_with_budget_using_bundle, MlxAdmissionPhase,
        MlxRequestAdmission, MlxRequestInputs, MlxRequestPlan,
    };

    let models_by_id = shipped_model_map();
    let shipping_routes = [
        ("flux1_dev", "flux_dev"),
        ("z_image_turbo", "z_image_turbo"),
        ("qwen_image", "qwen_image"),
        ("krea_2_turbo", "krea_2_turbo"),
        ("sdxl", "sdxl"),
    ];
    let geometries = [(512_u32, 512_u32), (1024, 1024), (1152, 2048)];

    let packaged_bundle = sceneworks_core::memory_calibration::load_packaged_bundle()
        .expect("packaged MLX bundle must load once");

    let run_mlx = |contract: Option<&MemoryProviderContract>,
                   plan: &MlxRequestPlan,
                   inputs: &MlxRequestInputs,
                   total_bytes: u64| {
        let geom = request_geometry(inputs);
        let peak_breakdown_contract = contract.cloned();
        let predict = move |base| {
            peak_breakdown_contract.as_ref().map_or(
                gen_core::MemoryPeakBreakdown::from_unattributed(base),
                |c| c.predicted_peak_from_base(base),
            )
        };
        select_request_with_budget_using_bundle(
            MlxAdmissionPhase::TierProbe,
            &[],
            contract,
            None,
            &|_| None,
            predict,
            plan,
            inputs,
            MemoryCacheState::Cold,
            gen_core::OffloadPolicy::Sequential,
            crate::execution_planner::WarmPolicyProposal::inert(plan.test_engine_id()),
            MemoryBudget {
                total_bytes,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            plan.generic_total_peak_bytes(geom),
            0,
            &[],
            Some(&packaged_bundle),
            None,
        )
        .expect("MLX request admission should not return internal error")
    };

    #[cfg(target_os = "macos")]
    let surfaces = crate::inference_runtime::media()
        .memory_contract_surfaces()
        .expect("MLX runtime surfaces");

    let mut cells_checked = 0_usize;
    let mut newly_refused = Vec::new();
    let mut mutation_catches = 0_usize;

    for (engine_id, model_id) in shipping_routes {
        let manifest = models_by_id[model_id];
        let sga_route = sga_route_for(MemoryRouteBackend::Mlx, engine_id)
            .unwrap_or_else(|| panic!("missing SGA MLX route {engine_id}"));
        let base_sga = sga_derived_contract(
            sga_route,
            MemoryBackend::Mlx,
            LoadShape::DeferredMaterialization,
        )
        .unwrap_or_else(|| panic!("SGA contract for {engine_id}"));

        for tier_key in ["q4", "q8", "bf16"] {
            let Some(weight_bytes) = manifest_tier_weights_bytes(manifest, "mlx", tier_key) else {
                continue;
            };
            let tier = tier_from_key(tier_key);
            // Guarantee an informative transformer fraction so R4 windowing separates cleanly
            // from the resident ceiling across all geometries.
            let model_bytes = weight_bytes.max(12 * GIB);
            let derived = hydrate_contract_facts(base_sga.clone(), model_bytes, 1, 5);
            let plan_derived = MlxRequestPlan::new_for_test(
                engine_id,
                model_id,
                tier,
                model_bytes,
                6 * GIB,
                2 * GIB,
                LoadShapeDeclarationResult::Applied,
            );
            let plan_legacy = MlxRequestPlan::new_for_test(
                engine_id,
                model_id,
                tier,
                model_bytes,
                6 * GIB,
                2 * GIB,
                LoadShapeDeclarationResult::NotEvaluated,
            );

            #[cfg(target_os = "macos")]
            let live_contract = {
                let spec =
                    spec_for_tier_key(tier_key, LoadShape::DeferredMaterialization, model_id)
                        .with_offload_policy(gen_core::OffloadPolicy::Sequential);
                let live = crate::inference_runtime::media()
                    .weights_free_memory_contract(engine_id, &spec)
                    .unwrap_or_else(|error| {
                        panic!("MLX {engine_id}/{tier_key} weights_free_memory_contract: {error}")
                    })
                    .unwrap_or_else(|| panic!("missing live MLX contract {engine_id}/{tier_key}"));
                assert!(
                    surfaces.iter().any(|surface| {
                        surface.contract.provider_id == engine_id
                            && surface.selector.load_shape == LoadShape::DeferredMaterialization
                    }),
                    "memory_contract_surfaces missing Deferred surface for {engine_id}"
                );
                hydrate_contract_facts(live, model_bytes, 1, 5)
            };

            for (width, height) in geometries {
                let inputs = MlxRequestInputs {
                    native_batch: 1,
                    width,
                    height,
                    count: 1,
                    mode: "image_generation".to_owned(),
                    overlay: None,
                    has_reference: false,
                    reference_count: 0,
                    use_pid: false,
                    has_phases: false,
                    conditioning_windows: (engine_id == "sdxl").then_some(1),
                    negative_branch: false,
                    prefix_kv_cache_eligible: false,
                    reference_resources: None,
                    pag_workspace_bytes: 0,
                };
                let resident_threshold = find_exact_budget_threshold(GIB, 256 * GIB, |bytes| {
                    matches!(
                        run_mlx(None, &plan_legacy, &inputs, bytes),
                        MlxRequestAdmission::Admitted(_)
                    )
                });
                let derived_threshold = find_exact_budget_threshold(GIB, 256 * GIB, |bytes| {
                    matches!(
                        run_mlx(Some(&derived), &plan_derived, &inputs, bytes),
                        MlxRequestAdmission::Admitted(_)
                    )
                });
                assert!(
                    derived_threshold <= resident_threshold,
                    "{engine_id}/{tier_key}/{width}x{height}: derived threshold \
                     {derived_threshold} must not exceed legacy resident threshold {resident_threshold}"
                );

                // Sweep above peak, legacy exact-fit, intermediate ladder transition, derived exact-fit,
                // and 1-byte under.
                let ladder_mid = derived_threshold + (resident_threshold - derived_threshold) / 2;
                let sweep = [
                    resident_threshold + 8 * GIB,
                    resident_threshold,
                    ladder_mid,
                    derived_threshold,
                    derived_threshold - 1,
                ];
                for (budget_label, total_bytes) in [
                    ("above_peak", sweep[0]),
                    ("legacy_exact", sweep[1]),
                    ("ladder_transition", sweep[2]),
                    ("derived_exact", sweep[3]),
                    ("one_byte_under", sweep[4]),
                ] {
                    cells_checked += 1;
                    let legacy_res = run_mlx(None, &plan_legacy, &inputs, total_bytes);
                    let derived_res = run_mlx(Some(&derived), &plan_derived, &inputs, total_bytes);

                    if matches!(legacy_res, MlxRequestAdmission::Admitted(_))
                        && !matches!(derived_res, MlxRequestAdmission::Admitted(_))
                    {
                        newly_refused.push(format!(
                            "sga:{engine_id}/{tier_key}/{width}x{height}/{budget_label}@{total_bytes}"
                        ));
                    }
                    if budget_label == "one_byte_under" {
                        assert!(
                            matches!(derived_res, MlxRequestAdmission::Rejected(_)),
                            "{engine_id}/{tier_key}/{width}x{height} 1 byte below threshold must refuse"
                        );
                    } else {
                        assert!(
                            matches!(derived_res, MlxRequestAdmission::Admitted(_)),
                            "{engine_id}/{tier_key}/{width}x{height}/{budget_label} must admit"
                        );
                    }

                    #[cfg(target_os = "macos")]
                    {
                        let live_res =
                            run_mlx(Some(&live_contract), &plan_derived, &inputs, total_bytes);
                        if matches!(derived_res, MlxRequestAdmission::Admitted(_))
                            && !matches!(live_res, MlxRequestAdmission::Admitted(_))
                        {
                            newly_refused.push(format!(
                                "live:{engine_id}/{tier_key}/{width}x{height}/{budget_label}@{total_bytes}"
                            ));
                        }
                    }
                }

                // Discriminating mutation check on one strict ladder transition cell per route/tier:
                if derived_threshold < resident_threshold && (width, height) == (1024, 1024) {
                    let transition_budget = derived_threshold;
                    let mut dropped_rungs = derived.clone();
                    for cap in &mut dropped_rungs.strategies {
                        if cap.strategy == MemoryStrategy::BoundedTransformerResidency
                            || cap.strategy == MemoryStrategy::StagedResidency
                        {
                            cap.support = MemoryStrategySupport::Missing;
                        }
                    }
                    let mutated_drop = run_mlx(
                        Some(&dropped_rungs),
                        &plan_derived,
                        &inputs,
                        transition_budget,
                    );
                    assert!(
                        matches!(mutated_drop, MlxRequestAdmission::Rejected(_)),
                        "mutation check: dropping R4/R1 on {engine_id}/{tier_key}/1024x1024 at \
                         {transition_budget} must trigger a caught refusal"
                    );

                    let mut inflated_contract = derived.clone();
                    let extra_cond = 8 * GIB;
                    let extra_dit = 8 * GIB;
                    inflated_contract.asset_facts.conditioning_bytes += extra_cond;
                    inflated_contract.asset_facts.transformer_bytes += extra_dit;
                    inflated_contract.asset_facts.base_bytes += extra_cond + extra_dit;
                    if let Some(stream) = inflated_contract
                        .phase_facts
                        .as_mut()
                        .and_then(|phase| phase.transformer_stream.as_mut())
                    {
                        let t_bytes = inflated_contract.asset_facts.transformer_bytes;
                        let block_count = stream.stacks.first().map_or(40, |s| s.len().max(1));
                        let block_bytes = (t_bytes / block_count as u64).max(1);
                        let mut blocks = vec![block_bytes; block_count];
                        if let Some(last) = blocks.last_mut() {
                            *last = t_bytes.saturating_sub(block_bytes * (block_count as u64 - 1));
                        }
                        stream.stacks = vec![blocks];
                    }
                    let inflated_plan = plan_derived
                        .clone()
                        .with_extra_asset_bytes_for_test(extra_cond + extra_dit);
                    let inflated_res = run_mlx(
                        Some(&inflated_contract),
                        &inflated_plan,
                        &inputs,
                        transition_budget,
                    );
                    assert!(
                        matches!(inflated_res, MlxRequestAdmission::Rejected(_)),
                        "mutation check: inflating peak bytes on {engine_id}/{tier_key}/1024x1024 \
                         at {transition_budget} must trigger a caught refusal"
                    );
                    mutation_catches += 1;
                }
            }
        }
    }

    assert!(
        cells_checked >= 150,
        "expected wide MLX request decision-diff coverage, got {cells_checked}"
    );
    assert!(
        mutation_catches > 0,
        "expected discriminating mutation catches on MLX request consumer"
    );
    assert!(
        newly_refused.is_empty(),
        "ADM-7 zero unapproved new MLX consumer refusals violated: {newly_refused:?}"
    );
}

#[test]
fn adm7_candle_selector_and_ladder_decision_diff_across_routes_tiers_geometries_budgets() {
    let models_by_id = shipped_model_map();
    let candle_routes = [
        ("flux1_dev", "flux_dev", MemoryRouteMode::TextToImage, 0_u32),
        (
            "z_image_turbo",
            "z_image_turbo",
            MemoryRouteMode::TextToImage,
            0,
        ),
        ("qwen_image", "qwen_image", MemoryRouteMode::TextToImage, 0),
        (
            "flux2_klein_9b",
            "flux2_klein_9b",
            MemoryRouteMode::TextToImage,
            0,
        ),
        (
            "qwen_image_edit",
            "qwen_image_edit_2511",
            MemoryRouteMode::EditImage,
            1,
        ),
        ("sana_1600m", "sana_1600m", MemoryRouteMode::TextToImage, 0),
        ("krea_2_raw", "krea_2_raw", MemoryRouteMode::TextToImage, 0),
        (
            "qwen_image_2_1",
            "qwen_image_2_1",
            MemoryRouteMode::TextToImage,
            0,
        ),
        (
            "sd3_5_large",
            "sd3_5_large",
            MemoryRouteMode::TextToImage,
            0,
        ),
    ];
    let geometries = [(512_u32, 512_u32), (1024, 1024), (1152, 2048)];
    let mut cells_checked = 0_usize;
    let mut load_shape_btr_checked = 0_usize;
    let mut request_btr_eligible_checked = 0_usize;
    let mut request_strategy_checked = 0_usize;
    let mut newly_refused = Vec::new();
    let mut mutation_catches = 0_usize;

    for (engine_id, model_id, route_mode, ref_count) in candle_routes {
        let manifest = models_by_id[model_id];
        let sga_route = sga_route_for(MemoryRouteBackend::Candle, engine_id)
            .unwrap_or_else(|| panic!("missing Candle SGA route {engine_id}"));
        let btr_declared = has_relevant_btr_declaration(manifest, MemoryRouteBackend::Candle)
            .expect("well-formed Candle BTR declaration");
        let btr_uses_request_contexts = btr_declared
            && manifest_contract(manifest, MemoryRouteBackend::Candle)
                .and_then(|c| c.get("implementations"))
                .and_then(Value::as_array)
                .is_some_and(|imps| {
                    imps.iter().any(|imp| {
                        imp.get("rung").and_then(Value::as_str)
                            == Some("bounded_transformer_residency")
                            && imp.get("requestContexts").is_some()
                    })
                });
        let route_requires_sequential = sceneworks_core::registry::declared_memory_routes()
            .iter()
            .any(|row| row.backend == "candle" && row.provider == engine_id)
            && sceneworks_core::registry::declared_memory_routes()
                .iter()
                .filter(|row| row.backend == "candle" && row.provider == engine_id)
                .all(|row| row.requires_sequential_selection);
        let load_shape = if btr_declared {
            LoadShape::DeferredMaterialization
        } else {
            LoadShape::EagerMaterialization
        };
        let derived_base = sga_derived_contract(sga_route, MemoryBackend::Candle, load_shape)
            .unwrap_or_else(|| panic!("SGA Candle contract {engine_id}"));

        for tier_key in ["q4", "q8", "bf16"] {
            if !manifest_declares_backend_tier(
                manifest,
                MemoryRouteBackend::Candle,
                engine_id,
                tier_key,
            ) {
                continue;
            }
            let Some(weight_bytes) = manifest_tier_weights_bytes(manifest, "candle", tier_key)
            else {
                continue;
            };
            let tier = tier_from_key(tier_key);
            let spec = spec_for_tier_key(tier_key, load_shape, model_id);
            let ctx = MemoryRouteRequestContext {
                mode: route_mode,
                reference_count: ref_count,
                use_pid: false,
                has_phases: false,
            };

            // Exercise ALL real Candle selector entry points matching each manifest/policy shape:
            // (a) BTR without requestContexts -> load-shape Applied (`flux1_dev`, `z_image_turbo`, ...),
            // (b) BTR with requestContexts & !requiresSequential -> request load-shape Applied (`qwen_image_edit`),
            // (c) BTR with requiresSequential -> load-shape Eligible -> `declared_candle_selector_contract_with`
            //     (`sana_1600m`),
            // (d) `staged_residency` request-strategy -> `declared_candle_request_strategy_contract_with`
            //     (`krea_2_raw`, `qwen_image_2_1`, `sd3_5_large`).
            let resolved_contract = if btr_declared && route_requires_sequential {
                request_btr_eligible_checked += 1;
                let eager_spec =
                    spec_for_tier_key(tier_key, LoadShape::EagerMaterialization, model_id);
                let eligible = evaluate_declared_candle_load_shape_for_request_with(
                    engine_id,
                    Some(tier_key),
                    Some(route_mode),
                    manifest,
                    eager_spec,
                    false,
                    btr_uses_request_contexts.then_some(ctx),
                    |candidate| {
                        sga_supports_strategy(
                            sga_route,
                            MemoryBackend::Candle,
                            candidate.load_shape,
                            MemoryStrategy::BoundedTransformerResidency,
                        )
                    },
                );
                assert_eq!(
                    eligible.load_shape_declaration_result,
                    LoadShapeDeclarationResult::Eligible,
                    "Candle Eligible BTR selector refused {engine_id}/{tier_key}"
                );
                declared_candle_selector_contract_with(
                    engine_id,
                    Some(tier_key),
                    Some(route_mode),
                    manifest,
                    &eligible,
                    ctx,
                    |candidate| {
                        sga_derived_contract(sga_route, MemoryBackend::Candle, candidate.load_shape)
                    },
                )
                .unwrap_or_else(|| {
                    panic!("Candle selector contract refused {engine_id}/{tier_key}")
                })
            } else if btr_declared {
                load_shape_btr_checked += 1;
                let eager_spec =
                    spec_for_tier_key(tier_key, LoadShape::EagerMaterialization, model_id);
                let evaluated = evaluate_declared_candle_load_shape_for_request_with(
                    engine_id,
                    Some(tier_key),
                    Some(route_mode),
                    manifest,
                    eager_spec,
                    !btr_uses_request_contexts,
                    btr_uses_request_contexts.then_some(ctx),
                    |candidate| {
                        sga_supports_strategy(
                            sga_route,
                            MemoryBackend::Candle,
                            candidate.load_shape,
                            MemoryStrategy::BoundedTransformerResidency,
                        )
                    },
                );
                assert_eq!(
                    evaluated.load_shape_declaration_result,
                    LoadShapeDeclarationResult::Applied,
                    "Candle load-shape BTR selector refused {engine_id}/{tier_key}"
                );
                sga_derived_contract(sga_route, MemoryBackend::Candle, evaluated.load_shape)
                    .expect("Candle Applied SGA contract")
            } else {
                request_strategy_checked += 1;
                match declared_candle_request_strategy_contract_with(
                    engine_id,
                    Some(tier_key),
                    manifest,
                    &spec,
                    ctx,
                    |_| Some(derived_base.clone()),
                ) {
                    DeclaredCandleStrategyContract::Applied { contract, .. } => *contract,
                    DeclaredCandleStrategyContract::NoRelevantDeclaration => {
                        panic!("Candle request strategy missing declaration {engine_id}/{tier_key}")
                    }
                    DeclaredCandleStrategyContract::Refused => {
                        panic!("Candle request strategy refused {engine_id}/{tier_key}")
                    }
                }
            };

            let resident_only = {
                let mut r = MemoryProviderContract::compatibility_default(
                    engine_id,
                    resolved_contract.backend.clone(),
                );
                r.load_shape = resolved_contract.load_shape;
                r.asset_facts.base_bytes = weight_bytes.max(8 * GIB);
                r.asset_facts.transformer_bytes = r.asset_facts.base_bytes;
                r
            };
            let model_bytes = weight_bytes.max(8 * GIB);
            let headroom = 2 * GIB;
            let derived = hydrate_contract_facts(resolved_contract, model_bytes, 1, 5);

            for (width, height) in geometries {
                let mp_scale =
                    ((f64::from(width) * f64::from(height)) / (1024.0 * 1024.0)).max(1.0);
                let act = (headroom as f64 * mp_scale).round() as u64;
                let geometry = MemoryGeometry {
                    width,
                    height,
                    batch: 1,
                    frames: 1,
                    reference_count: 0,
                };
                let resident_peak = model_bytes + act;
                let staged_peak = (model_bytes - derived.asset_facts.conditioning_bytes) + act;
                let decode_peak = staged_peak.saturating_sub(256 * MIB);
                let attention_peak = decode_peak.saturating_sub(256 * MIB);
                let btr_peak = derived.asset_facts.conditioning_bytes
                    + (derived.asset_facts.transformer_bytes / 10)
                    + act;

                let mut evidences = vec![MemoryEvidence {
                    key: MemoryEvidenceKey {
                        model_family: model_id.to_owned(),
                        resolved_route: engine_id.to_owned(),
                        backend: MemoryBackend::Candle,
                        tier,
                        load_shape: derived.load_shape,
                        mode: MemoryMode::TextToImage,
                        reference_shape: MemoryReferenceShape::None,
                        overlay: None,
                        geometry,
                        frames_per_second: None,
                        strategy: MemoryStrategy::Resident,
                        engaged_composition: derived.engaged_composition(MemoryStrategy::Resident),
                        parameters: MemoryStrategyParameters::default(),
                    },
                    conformance: MemoryConformanceState::ImplementedUnverified,
                    dimensions: MemoryEvidenceDimensions::VERIFIED,
                    calibration_abi: 0,
                    calibration_fingerprint: String::new(),
                    sceneworks_revision: "adm7".into(),
                    inference_revision: "adm7".into(),
                    harness_version: "adm7".into(),
                    predicted_peak_bytes: resident_peak,
                    observed_peak_bytes: None,
                    parity: MemoryParityContract::Exact,
                    parity_result: MemoryParityResult::NotRun,
                }];

                for (strategy, peak) in [
                    (MemoryStrategy::StagedResidency, staged_peak),
                    (MemoryStrategy::BoundedDecode, decode_peak),
                    (MemoryStrategy::BoundedAttention, attention_peak),
                    (MemoryStrategy::BoundedTransformerResidency, btr_peak),
                ] {
                    if !derived
                        .capability(strategy)
                        .is_some_and(|c| c.support == MemoryStrategySupport::Implemented)
                    {
                        continue;
                    }
                    let params = synthetic_params(strategy);
                    let mut ev = evidences[0].clone();
                    ev.key.strategy = strategy;
                    ev.key.engaged_composition = derived.engaged_composition(strategy);
                    ev.key.parameters = params;
                    ev.predicted_peak_bytes = peak;
                    evidences.push(ev);
                }

                let candidates: Vec<_> = evidences
                    .iter()
                    .map(|ev| Candidate {
                        selection: MemorySelection {
                            strategy: ev.key.strategy,
                            parameters: ev.key.parameters,
                            tier,
                        },
                        evidence: ev,
                        basis: CandidateBasis::EstimateFloor,
                        unmodeled_activation_bytes: Some(act),
                    })
                    .collect();
                let scope = RequestScope {
                    resolved_route: engine_id,
                    backend: "candle",
                    tier,
                    mode: "text_to_image",
                    overlay: None,
                    geometry,
                };
                let run_sel = |contract: &MemoryProviderContract,
                               cands: &[Candidate<'_>],
                               avail_bytes: u64| {
                    select_strategy_charging(
                        scope,
                        contract,
                        Some(Budget {
                            available_gb: avail_bytes as f64 / GIB as f64,
                            reclaimable_gb: 0.0,
                            total_gb: 128.0,
                            reserved_headroom_gb: 2.0,
                        }),
                        cands,
                        ReserveCharge::EveryCandidate,
                    )
                };

                let resident_threshold = find_exact_budget_threshold(GIB, 256 * GIB, |bytes| {
                    matches!(
                        run_sel(&resident_only, &candidates[..1], bytes),
                        Selection::Selected { .. }
                    )
                });
                let derived_threshold = find_exact_budget_threshold(GIB, 256 * GIB, |bytes| {
                    matches!(
                        run_sel(&derived, &candidates, bytes),
                        Selection::Selected { .. }
                    )
                });
                assert!(derived_threshold <= resident_threshold);

                let mid = derived_threshold + (resident_threshold - derived_threshold) / 2;
                for (label, total_bytes) in [
                    ("above_peak", resident_threshold + 4 * GIB),
                    ("legacy_exact", resident_threshold),
                    ("ladder_transition", mid),
                    ("derived_exact", derived_threshold),
                    ("one_byte_under", derived_threshold - 1),
                ] {
                    cells_checked += 1;
                    let pre = run_sel(&resident_only, &candidates[..1], total_bytes);
                    let post = run_sel(&derived, &candidates, total_bytes);
                    if matches!(pre, Selection::Selected { .. })
                        && !matches!(post, Selection::Selected { .. })
                    {
                        newly_refused.push(format!(
                            "{engine_id}/{tier_key}/{width}x{height}/{label}@{total_bytes}"
                        ));
                    }
                    if label == "one_byte_under" {
                        assert!(matches!(post, Selection::Reject { .. }));
                    } else {
                        assert!(
                            matches!(post, Selection::Selected { .. }),
                            "{engine_id}/{tier_key}/{width}x{height}/{label}@{total_bytes} -> {post:?}"
                        );
                    }
                }

                if derived_threshold < resident_threshold && (width, height) == (1024, 1024) {
                    let mut dropped = derived.clone();
                    for cap in &mut dropped.strategies {
                        if cap.strategy.is_optimized() {
                            cap.support = MemoryStrategySupport::Missing;
                        }
                    }
                    assert!(
                        matches!(
                            run_sel(&dropped, &candidates, derived_threshold),
                            Selection::Reject { .. }
                        ),
                        "mutation check: dropping optimized rungs on Candle {engine_id}/{tier_key} \
                         must refuse at tight threshold"
                    );
                    let mut inflated_ev = evidences.clone();
                    for ev in &mut inflated_ev {
                        ev.predicted_peak_bytes += 2 * GIB;
                    }
                    let inflated_cands: Vec<_> = inflated_ev
                        .iter()
                        .zip(&candidates)
                        .map(|(ev, c)| Candidate { evidence: ev, ..*c })
                        .collect();
                    assert!(
                        matches!(
                            run_sel(&derived, &inflated_cands, derived_threshold),
                            Selection::Reject { .. }
                        ),
                        "mutation check: inflating Candle peak bytes must refuse at tight threshold"
                    );
                    mutation_catches += 1;
                }
            }
        }
    }

    assert!(
        cells_checked >= 200,
        "expected >=200 Candle selector/ladder decision-diff cells, got {cells_checked}"
    );
    assert!(load_shape_btr_checked > 0);
    assert!(request_btr_eligible_checked > 0);
    assert!(request_strategy_checked > 0);
    assert!(mutation_catches > 0);
    assert!(
        newly_refused.is_empty(),
        "ADM-7 zero unapproved new Candle refusals violated: {newly_refused:?}"
    );
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn adm7_candle_evaluate_shared_image_dispatch_decision_diff_across_routes_tiers_geometries_budgets()
{
    use crate::candle_memory_strategy::{
        evaluate_shared_image_dispatch, evaluate_shared_image_inner_priced_with_resources,
    };
    use crate::vram_gate::{ladder_reserve_gb, VramBudget};

    let models_by_id = shipped_model_map();
    let surface_inventory = crate::inference_runtime::media()
        .memory_contract_surfaces()
        .expect("live Candle surfaces");
    let geometries = [(512_u32, 512_u32), (1024, 1024), (1152, 2048)];
    let mut dispatch_cells = 0_usize;
    let mut contract_cells = 0_usize;
    let mut newly_refused = Vec::new();
    let mut mutation_catches = 0_usize;

    // 1. Direct production `evaluate_shared_image_dispatch` path (weights-free contract resolution
    //    from live runtime registry -> declared load-shape/request-strategy -> ladder selection),
    //    compared apples-to-apples against the SGA-derived DeferredMaterialization contract on the
    //    same `derived_spec` so both arms consult the exact same packaged Deferred anchors.
    let z_manifest = models_by_id["z_image_turbo"];
    let z_sga_route = sga_route_for(MemoryRouteBackend::Candle, "z_image_turbo")
        .expect("missing SGA Candle route z_image_turbo");
    let reserve_for = |free_gb: f64| {
        ladder_reserve_gb(VramBudget {
            free_gb,
            total_gb: 128.0,
        })
    };
    for tier_key in ["q4", "q8", "bf16"] {
        let Some(weight_bytes) = manifest_tier_weights_bytes(z_manifest, "candle", tier_key) else {
            continue;
        };
        let weight_gb = weight_bytes as f64 / GIB as f64;
        // Unoptimized resident peak strictly above the real measured Candle BTR anchors
        // (~11.7–16.5 GiB + margin) so dropping optimized rungs triggers a discriminating refusal.
        let resident_gb = weight_gb.max(24.0) + 6.0;
        // Candle Z-Image loads pre-quantized tier snapshots with `spec.quantize = None` (on-the-fly
        // quantization is refused by `candle-gen-z-image::memory_strategy::ordinary_streamable`).
        let base_spec = spec_for_tier_key("bf16", LoadShape::EagerMaterialization, "z_image_turbo");
        let derived_spec = evaluate_declared_candle_load_shape(
            "z_image_turbo",
            Some(tier_key),
            Some(MemoryRouteMode::TextToImage),
            z_manifest,
            base_spec.clone(),
            true,
        );
        assert_eq!(
            derived_spec.load_shape_declaration_result,
            LoadShapeDeclarationResult::Applied,
            "z_image_turbo/{tier_key} must apply DeferredMaterialization"
        );
        // Keep `sga_deferred_contract` weights-free (`asset_facts = default()`, `architecture_facts
        // = default()`), matching the weights-free contract `evaluate_shared_image_dispatch`
        // resolves for the synthetic `"fixture"` directory.
        let sga_deferred_contract = sga_derived_contract(
            z_sga_route,
            MemoryBackend::Candle,
            LoadShape::DeferredMaterialization,
        )
        .expect("SGA Candle z_image_turbo Deferred contract");

        for (width, height) in geometries {
            let geom = MemoryGeometry {
                width,
                height,
                batch: 1,
                frames: 1,
                reference_count: 0,
            };
            let run_sga_baseline =
                |contract: MemoryProviderContract, free_bytes: u64, peak_gb: f64| {
                    let free_gb = free_bytes as f64 / GIB as f64;
                    evaluate_shared_image_inner_priced_with_resources(
                        "z_image_turbo",
                        "z_image_turbo",
                        &derived_spec,
                        true,
                        z_manifest,
                        tier_key,
                        "text_to_image",
                        None,
                        None,
                        geom,
                        false,
                        false,
                        false,
                        false,
                        Some(VramBudget {
                            free_gb,
                            total_gb: 128.0,
                        }),
                        reserve_for(free_gb),
                        Some(peak_gb),
                        0,
                        MemoryCacheState::Cold,
                        None,
                        Some(contract),
                        None,
                        None,
                        None,
                        None,
                        0,
                        0,
                        None,
                        None,
                    )
                    .expect("evaluate_shared_image_inner_priced_with_resources must not fail")
                };
            let run_dispatch = |spec: &LoadSpec, free_bytes: u64, peak_gb: f64| {
                let free_gb = free_bytes as f64 / GIB as f64;
                evaluate_shared_image_dispatch(
                    "z_image_turbo",
                    "z_image_turbo",
                    spec,
                    true,
                    z_manifest,
                    tier_key,
                    "text_to_image",
                    None,
                    geom,
                    false,
                    false,
                    false,
                    false,
                    Some(VramBudget {
                        free_gb,
                        total_gb: 128.0,
                    }),
                    reserve_for(free_gb),
                    Some(peak_gb),
                    0,
                    MemoryCacheState::Cold,
                    None,
                    None,
                    0,
                    0,
                    None,
                    None,
                    None,
                )
                .expect("evaluate_shared_image_dispatch must not fail")
            };
            let baseline_threshold = find_exact_budget_threshold(GIB, 96 * GIB, |bytes| {
                run_sga_baseline(sga_deferred_contract.clone(), bytes, resident_gb).is_some()
            });
            let derived_threshold = find_exact_budget_threshold(GIB, 96 * GIB, |bytes| {
                run_dispatch(&derived_spec, bytes, resident_gb).is_some()
            });
            assert!(
                derived_threshold <= baseline_threshold,
                "z_image_turbo/{tier_key}/{width}x{height} dispatch threshold regressed: \
                 {derived_threshold} > {baseline_threshold}"
            );
            let mid = derived_threshold + (baseline_threshold - derived_threshold) / 2;
            for (label, bytes) in [
                ("above_peak", baseline_threshold + 4 * GIB),
                ("baseline_exact", baseline_threshold),
                ("ladder_transition", mid),
                ("derived_exact", derived_threshold),
                ("one_byte_under", derived_threshold - 1),
            ] {
                dispatch_cells += 1;
                let pre = run_sga_baseline(sga_deferred_contract.clone(), bytes, resident_gb);
                let post = run_dispatch(&derived_spec, bytes, resident_gb);
                if pre.is_some() && post.is_none() {
                    newly_refused.push(format!(
                        "dispatch:z_image_turbo/{tier_key}/{width}x{height}/{label}@{bytes}"
                    ));
                }
                if label == "one_byte_under" {
                    assert!(post.is_none());
                } else {
                    assert!(post.is_some());
                }
            }
            if (width, height) == (1024, 1024) {
                let mut dropped = sga_deferred_contract.clone();
                for cap in &mut dropped.strategies {
                    if cap.strategy.is_optimized() {
                        cap.support = MemoryStrategySupport::Missing;
                    }
                }
                let caught = run_sga_baseline(dropped, derived_threshold, resident_gb).is_none()
                    || run_dispatch(&derived_spec, derived_threshold, resident_gb + 4.0).is_none();
                assert!(
                    caught,
                    "dispatch mutation check ({tier_key}): dropping optimized rungs or inflating peak must trigger refusal"
                );
                mutation_catches += 1;
            }
        }
    }

    // 2. Full shipping Candle route coverage comparing pre-derived SGA contracts vs live
    //    `weights_free_memory_contract` + `memory_contract_surfaces()` through the shared image
    //    selector inner entry point.
    for (engine_id, model_id) in [
        ("flux1_dev", "flux_dev"),
        ("z_image_turbo", "z_image_turbo"),
        ("qwen_image", "qwen_image"),
        ("flux2_dev", "flux2_dev"),
        ("flux2_klein_9b", "flux2_klein_9b"),
        ("sdxl", "sdxl"),
    ] {
        let manifest = models_by_id[model_id];
        let sga_route = sga_route_for(MemoryRouteBackend::Candle, engine_id)
            .unwrap_or_else(|| panic!("missing SGA Candle route {engine_id}"));
        let btr_declared = has_relevant_btr_declaration(manifest, MemoryRouteBackend::Candle)
            .expect("well-formed Candle BTR");
        let load_shape = if btr_declared {
            LoadShape::DeferredMaterialization
        } else {
            LoadShape::EagerMaterialization
        };
        for tier_key in ["q4", "q8", "bf16"] {
            if !manifest_declares_backend_tier(
                manifest,
                MemoryRouteBackend::Candle,
                engine_id,
                tier_key,
            ) {
                continue;
            }
            let Some(weight_bytes) = manifest_tier_weights_bytes(manifest, "candle", tier_key)
            else {
                continue;
            };
            let resident_gb = (weight_bytes as f64 / GIB as f64).max(6.0) + 2.0;
            let spec_tier = if engine_id == "z_image_turbo" {
                "bf16"
            } else {
                tier_key
            };
            let mut spec = spec_for_tier_key(spec_tier, load_shape, model_id);
            if sga_route.memory.supports_sequential_offload {
                spec = spec.with_offload_policy(gen_core::OffloadPolicy::Sequential);
            }
            let live_wf = crate::inference_runtime::media()
                .weights_free_memory_contract(engine_id, &spec)
                .unwrap_or_else(|e| {
                    panic!("{engine_id}/{tier_key} weights_free_memory_contract: {e}")
                })
                .unwrap_or_else(|| panic!("{engine_id}/{tier_key} missing live Candle contract"));
            assert!(
                surface_inventory
                    .iter()
                    .any(|s| s.contract.provider_id == engine_id),
                "Candle surface inventory missing {engine_id}"
            );
            let mut sga_contract = hydrate_contract_facts(
                sga_derived_contract(sga_route, MemoryBackend::Candle, live_wf.load_shape)
                    .expect("SGA Candle contract"),
                weight_bytes.max(6 * GIB),
                1,
                5,
            );
            sga_contract.architecture_facts = live_wf.architecture_facts;
            for strategy in [
                MemoryStrategy::Resident,
                MemoryStrategy::StagedResidency,
                MemoryStrategy::BoundedDecode,
                MemoryStrategy::BoundedTransformerResidency,
            ] {
                if sga_contract
                    .capability(strategy)
                    .is_some_and(|cap| cap.support == MemoryStrategySupport::Implemented)
                {
                    assert!(
                        live_wf
                            .capability(strategy)
                            .is_some_and(|cap| cap.support == MemoryStrategySupport::Implemented),
                        "{engine_id}/{tier_key}: live Candle weights_free_memory_contract \
                         dropped {strategy:?} expected by SGA contract"
                    );
                }
            }
            let live_contract = hydrate_contract_facts(live_wf, weight_bytes.max(6 * GIB), 1, 5);

            for (width, height) in geometries {
                let geom = MemoryGeometry {
                    width,
                    height,
                    batch: 1,
                    frames: 1,
                    reference_count: 0,
                };
                let run_with = |contract: Option<MemoryProviderContract>,
                                predicted_gb: f64,
                                free_bytes: u64| {
                    let free_gb = free_bytes as f64 / GIB as f64;
                    evaluate_shared_image_inner_priced_with_resources(
                        engine_id,
                        model_id,
                        &spec,
                        true,
                        manifest,
                        tier_key,
                        "text_to_image",
                        None,
                        None,
                        geom,
                        false,
                        false,
                        false,
                        false,
                        Some(VramBudget {
                            free_gb,
                            total_gb: 128.0,
                        }),
                        reserve_for(free_gb),
                        Some(predicted_gb),
                        0,
                        MemoryCacheState::Cold,
                        None,
                        contract,
                        None,
                        None,
                        None,
                        None,
                        0,
                        0,
                        None,
                        None,
                    )
                    .expect("evaluate_shared_image_inner_priced_with_resources")
                };

                let pre_threshold = find_exact_budget_threshold(GIB, 96 * GIB, |bytes| {
                    run_with(Some(sga_contract.clone()), resident_gb, bytes).is_some()
                });
                let live_threshold = find_exact_budget_threshold(GIB, 96 * GIB, |bytes| {
                    run_with(Some(live_contract.clone()), resident_gb, bytes).is_some()
                });
                assert!(
                    live_threshold <= pre_threshold,
                    "inner:{engine_id}/{tier_key}/{width}x{height}: live threshold \
                     {live_threshold} exceeded pre-derived threshold {pre_threshold}"
                );
                let mid = live_threshold + (pre_threshold - live_threshold) / 2;
                let check_budgets = [
                    ("above_peak", pre_threshold + 4 * GIB),
                    ("pre_exact", pre_threshold),
                    ("ladder_transition", mid),
                    ("live_exact", live_threshold),
                    ("one_byte_under", live_threshold - 1),
                ];
                for (label, bytes) in check_budgets {
                    contract_cells += 1;
                    let pre = run_with(Some(sga_contract.clone()), resident_gb, bytes);
                    let post = run_with(Some(live_contract.clone()), resident_gb, bytes);
                    if pre.is_some() && post.is_none() {
                        newly_refused.push(format!(
                            "inner:{engine_id}/{tier_key}/{width}x{height}/{label}@{bytes}"
                        ));
                    }
                    if label == "one_byte_under" {
                        assert!(post.is_none());
                    } else {
                        assert!(post.is_some());
                    }
                }
                if (width, height) == (1024, 1024) {
                    let mut dropped = live_contract.clone();
                    for cap in &mut dropped.strategies {
                        if cap.strategy.is_optimized() {
                            cap.support = MemoryStrategySupport::Missing;
                        }
                    }
                    assert!(
                        run_with(Some(dropped.clone()), resident_gb, live_threshold).is_none()
                            || run_with(
                                Some(live_contract.clone()),
                                resident_gb + 4.0,
                                live_threshold
                            )
                            .is_none()
                            || run_with(Some(dropped), resident_gb + 4.0, live_threshold).is_none(),
                        "mutation check must trigger refusal on dropped rungs or inflated peak"
                    );
                    mutation_catches += 1;
                }
            }
        }
    }

    assert!(dispatch_cells >= 30);
    assert!(contract_cells >= 100);
    assert!(mutation_catches > 0);
    assert!(
        newly_refused.is_empty(),
        "ADM-7 zero unapproved new Candle image dispatch refusals violated: {newly_refused:?}"
    );
}

fn build_h3_native_quant_facts(lane: VideoLane) -> gen_core::h3_memory::NativeAllocationFacts {
    use gen_core::h3_conditioning_memory::H3ConditioningMemoryFacts;
    use gen_core::h3_memory::{
        window::WindowAllocation, NativeAllocationFacts, NativeBackend, NativeProjection,
        NativeTaskAllocation, RowDomain,
    };
    let projection = |base: &str, w4a8: bool, rows| NativeProjection {
        base: base.into(),
        descriptor_bytes: 0,
        input: 1024,
        output: 2048,
        rotation_group: 256,
        activation_width: 2,
        w4a8,
        bias_width: Some(4),
        bias_dtype: Some(gen_core::weightsmeta::Dtype::F32),
        rows,
    };
    let mut projections = vec![projection(
        "token_refiner.attn.to_q",
        false,
        RowDomain::Conditioning,
    )];
    let mut inventory = vec![(String::from("token_refiner.attn.to_q.weight"), GIB)];
    for block in 0..4 {
        projections.push(projection(
            &format!("transformer_blocks.{block}.attn.to_q"),
            true,
            RowDomain::Packed,
        ));
        inventory.push((
            format!("transformer_blocks.{block}.attn.to_q.weight"),
            2 * GIB,
        ));
    }
    let mut window = WindowAllocation::from_resident_tensors(&inventory, &projections, 0, true)
        .expect("ADM-7 H3 window plan must conform");
    if lane == VideoLane::Candle {
        window = window
            .with_cuda_working_set(gen_core::h3_memory::window::CudaWorkingSet {
                hidden: 2048,
                heads: 16,
                head_dim: 128,
                rotary_dim: 128,
                ffn_inner: 4096,
                element_bytes: 2,
                projection_decode_bytes: 0,
            })
            .expect("ADM-7 H3 CudaWorkingSet must conform");
    }
    NativeAllocationFacts {
        conditioning: Some(H3ConditioningMemoryFacts {
            unified_memory: lane == VideoLane::Mlx,
            lazy_encode: lane == VideoLane::Mlx,
            video_element_bytes: if lane == VideoLane::Mlx { 4 } else { 2 },
            audio_decode_element_bytes: if lane == VideoLane::Mlx { 4 } else { 2 },
            ..Default::default()
        }),
        conditioning_stream: Some(StreamedWeightFacts {
            resident_bytes: GIB,
            stacks: vec![vec![GIB / 2; 8]],
        }),
        conditioning_resident_bytes: 2 * GIB,
        conditioning_load_bytes: GIB,
        video_decode_resident_bytes: 2 * GIB,
        video_decode_load_bytes: 0,
        audio_decode_resident_bytes: GIB / 2,
        audio_decode_load_bytes: GIB / 4,
        default_evaluations: 50,
        backend: match lane {
            VideoLane::Mlx => NativeBackend::Mlx { tile_columns: 512 },
            VideoLane::Candle => NativeBackend::Candle {
                tile_rows: 512,
                workspace_bytes: 8 << 20,
            },
        },
        tasks: vec![
            NativeTaskAllocation {
                reference_task: false,
                patch_size: [1, 2, 2],
                window: Some(window.clone()),
                constructor_bytes: 0,
                resident_bytes: 9 * GIB,
                evicted_bytes: 0,
                table_bytes_per_timestep: 0,
                adapter: None,
                projections: projections.clone(),
            },
            NativeTaskAllocation {
                reference_task: true,
                patch_size: [1, 2, 2],
                window: Some(window),
                constructor_bytes: 0,
                resident_bytes: 9 * GIB,
                evicted_bytes: 0,
                table_bytes_per_timestep: 0,
                adapter: None,
                projections,
            },
        ],
    }
}

struct Adm7VideoGenerator {
    descriptor: gen_core::ModelDescriptor,
    contract: Option<MemoryProviderContract>,
}

impl Adm7VideoGenerator {
    fn new(
        id: &'static str,
        family: &'static str,
        backend: &'static str,
        contract: MemoryProviderContract,
    ) -> Self {
        Self {
            descriptor: gen_core::ModelDescriptor {
                id,
                family,
                backend,
                modality: gen_core::Modality::Video,
                capabilities: gen_core::Capabilities::default(),
                required_components: &[],
                control_kinds: None,
                encoder_contract: None,
                denoiser_output_latent_space: None,
            },
            contract: Some(contract),
        }
    }
}

impl gen_core::Generator for Adm7VideoGenerator {
    fn descriptor(&self) -> &gen_core::ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, _request: &gen_core::GenerationRequest) -> gen_core::Result<()> {
        Ok(())
    }

    fn generate(
        &self,
        _request: &gen_core::GenerationRequest,
        _on_progress: &mut dyn FnMut(gen_core::Progress),
    ) -> gen_core::Result<gen_core::GenerationOutput> {
        unreachable!("adm7 decision diff tests never invoke inference")
    }

    fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
        self.contract.as_ref()
    }
}

#[cfg(native_lane)]
fn resolve_and_check_live_video_contract(
    surface_inventory: &[gen_core::MemoryContractSurface],
    route_name: &str,
    tier_key: &str,
    model_id: &str,
    load_shape: LoadShape,
    sga_route: &sga_capabilities::ExportedRouteV2,
    derived_contract: &MemoryProviderContract,
) -> MemoryProviderContract {
    let mut spec = spec_for_tier_key(tier_key, load_shape, model_id);
    if sga_route.memory.supports_sequential_offload
        || (matches!(load_shape, LoadShape::DeferredMaterialization)
            && sga_feature_applicable(sga_route, "block_residency"))
    {
        spec = spec.with_offload_policy(gen_core::OffloadPolicy::Sequential);
    }
    assert!(
        surface_inventory
            .iter()
            .any(|surface| surface.contract.provider_id == route_name),
        "live surfaces must cover {route_name}"
    );
    let live_wf = crate::inference_runtime::media()
        .weights_free_memory_contract(route_name, &spec)
        .unwrap_or_else(|error| {
            panic!("{route_name}/{tier_key} live weights_free_memory_contract: {error}")
        })
        .unwrap_or_else(|| panic!("{route_name}/{tier_key} missing live RouteRecord contract"));
    for strategy in [
        MemoryStrategy::Resident,
        MemoryStrategy::StagedResidency,
        MemoryStrategy::BoundedDecode,
        MemoryStrategy::BoundedTransformerResidency,
    ] {
        if derived_contract
            .capability(strategy)
            .is_some_and(|cap| cap.support == MemoryStrategySupport::Implemented)
        {
            assert!(
                live_wf
                    .capability(strategy)
                    .is_some_and(|cap| cap.support == MemoryStrategySupport::Implemented),
                "{route_name}/{tier_key}/{load_shape:?}: live weights_free_memory_contract \
                 dropped {strategy:?} expected by SGA contract"
            );
            assert!(
                surface_inventory.iter().any(|surface| {
                    surface.contract.provider_id == route_name
                        && surface.selector.load_shape == load_shape
                        && surface
                            .contract
                            .capability(strategy)
                            .is_some_and(|cap| cap.support == MemoryStrategySupport::Implemented)
                }),
                "{route_name}/{tier_key}/{load_shape:?}: live memory_contract_surfaces missing \
                 {strategy:?}"
            );
        }
    }
    live_wf
}

#[test]
fn adm7_video_admission_consumer_decision_diff_including_minimax_h3() {
    let models_by_id = shipped_model_map();
    #[cfg(native_lane)]
    let surface_inventory = crate::inference_runtime::media()
        .memory_contract_surfaces()
        .expect("live video surfaces");

    let mut cells_checked = 0_usize;
    let mut newly_refused = Vec::new();
    let mut mutation_catches = 0_usize;

    // 1. MiniMax-H3 across both backends (MLX & Candle), T2V & Ref2V routes, multiple tiers,
    //    geometries, Eager vs Deferred BTR materialization, and budget sweeps.
    let h3_ref_image = gen_core::Image {
        width: 768,
        height: 1024,
        pixels: vec![0; 768 * 1024 * 3],
    };
    let h3_ref_conditioning: Vec<_> = (0..3)
        .map(|_| gen_core::Conditioning::Reference {
            image: h3_ref_image.clone(),
            strength: None,
        })
        .collect();

    for (lane, backend_kind, route_backend, backend_str) in [
        (
            VideoLane::Mlx,
            MemoryBackend::Mlx,
            MemoryRouteBackend::Mlx,
            "mlx",
        ),
        (
            VideoLane::Candle,
            MemoryBackend::Candle,
            MemoryRouteBackend::Candle,
            "candle",
        ),
    ] {
        let sga_route = sga_route_for(route_backend, "minimax_h3")
            .unwrap_or_else(|| panic!("missing SGA minimax_h3 on {backend_str}"));
        let native_quant = build_h3_native_quant_facts(lane);
        let h3_manifest = models_by_id["minimax_h3"];

        for load_shape in [
            LoadShape::EagerMaterialization,
            LoadShape::DeferredMaterialization,
        ] {
            let derived_base = sga_derived_contract(sga_route, backend_kind, load_shape)
                .expect("SGA minimax_h3 contract");

            #[cfg(native_lane)]
            let live_base_wf = ((lane == VideoLane::Mlx && cfg!(target_os = "macos"))
                || (lane == VideoLane::Candle
                    && cfg!(all(not(target_os = "macos"), feature = "backend-candle"))))
            .then(|| {
                resolve_and_check_live_video_contract(
                    &surface_inventory,
                    "minimax_h3",
                    "bf16",
                    "minimax_h3",
                    load_shape,
                    sga_route,
                    &derived_base,
                )
            });

            for tier_key in ["bf16", "q8"] {
                let tier = tier_from_key(tier_key);
                let base_bytes = manifest_tier_weights_bytes(h3_manifest, backend_str, tier_key)
                    .unwrap_or(24 * GIB);
                let model_bytes = base_bytes.max(16 * GIB);

                // Pre-derived resident/staged baseline vs derived SGA contract carrying H3
                // NativeAllocationFacts + TransformerSubStack/BTR capabilities.
                let mut legacy_contract = MemoryProviderContract::compatibility_default(
                    "minimax_h3",
                    derived_base.backend.clone(),
                );
                legacy_contract.load_shape = load_shape;
                legacy_contract.asset_facts.base_bytes = model_bytes;
                legacy_contract.asset_facts.conditioning_bytes = model_bytes / 4;
                legacy_contract.asset_facts.transformer_bytes = model_bytes - model_bytes / 4;
                legacy_contract
                    .phase_facts
                    .get_or_insert_with(empty_phase_facts)
                    .native_quant = Some(native_quant.clone());

                let mut derived_contract =
                    hydrate_contract_facts(derived_base.clone(), model_bytes, 1, 4);
                derived_contract
                    .phase_facts
                    .get_or_insert_with(empty_phase_facts)
                    .native_quant = Some(native_quant.clone());

                #[cfg(native_lane)]
                let live_contract = live_base_wf.clone().map(|wf| {
                    let mut c = hydrate_contract_facts(wf, model_bytes, 1, 4);
                    c.phase_facts
                        .get_or_insert_with(empty_phase_facts)
                        .native_quant = Some(native_quant.clone());
                    c
                });

                for (model_id, mode, width, height, frames, ref_count, ref_shape, conditioning) in [
                    (
                        "minimax_h3",
                        "text_to_video",
                        1344_u32,
                        768_u32,
                        345_u32,
                        0_u32,
                        "none",
                        &[][..],
                    ),
                    (
                        "minimax_h3",
                        "text_to_video",
                        768,
                        448,
                        124,
                        0,
                        "none",
                        &[][..],
                    ),
                    (
                        "minimax_h3_ref",
                        "reference_to_video",
                        768,
                        1024,
                        192,
                        3,
                        "multi_image",
                        h3_ref_conditioning.as_slice(),
                    ),
                ] {
                    let run_h3 = |contract: &MemoryProviderContract,
                                  total_bytes: u64|
                     -> VideoAdmissionOutcome {
                        let generator = Adm7VideoGenerator::new(
                            "minimax_h3",
                            "minimax_h3",
                            backend_str,
                            contract.clone(),
                        );
                        let native_req = NativeQuantRequest {
                            shape: gen_core_h3::veda::workspace::Request {
                                trailing_scene: false,
                                veda: None,
                                width,
                                height,
                                frames,
                                count: 1,
                                prompt: "adm7 h3 decision diff prompt",
                                conditioning,
                                reference_image_short_edge: None,
                                reference_image_resize_mode: (!conditioning.is_empty())
                                    .then_some(gen_core::ReferenceImageResizeMode::Match),
                                refmods: None,
                                checkpoint: None,
                                nag_negative_prompt: None,
                            },
                            evaluations: Some(4),
                        };
                        let request = VideoAdmissionInputs {
                            planned: None,
                            native_quant_request: Some(native_req),
                            continuity_bytes: 0,
                            model_id,
                            model_family: "minimax_h3",
                            route: "minimax_h3",
                            mode,
                            reference_count: ref_count,
                            reference_shape: ref_shape,
                            overlay: None,
                            lane,
                            tier,
                            transformer_variant: None,
                            decoder: None,
                            width,
                            height,
                            frames,
                            decode_chunk_size: None,
                            fps: 24,
                            runtime: Some(VideoRuntimeMemoryState {
                                budget: MemoryBudget {
                                    total_bytes,
                                    committed_bytes: 0,
                                    reclaimable_bytes: 0,
                                    reserved_headroom_bytes: 0,
                                },
                                cache_state: MemoryCacheState::Cold,
                                load_policy: gen_core::OffloadPolicy::Resident,
                                provider_resident_bytes: 0,
                            }),
                            headroom_bytes: GIB,
                            overlay_bytes: 0,
                            manifest_entry: None,
                            exact_replay_pinned: false,
                            nag_workspace_bytes: 0,
                        };
                        admit_video_generation(&generator, request)
                    };

                    if let Some(refusal) = run_h3(&legacy_contract, 512 * GIB).refusal {
                        panic!(
                            "H3 legacy {backend_str}/{load_shape:?}/{tier_key}/{model_id}/{width}x{height}x{frames} \
                             unexpectedly refused at 512 GiB: {refusal}"
                        );
                    }
                    if let Some(refusal) = run_h3(&derived_contract, 512 * GIB).refusal {
                        panic!(
                            "H3 derived {backend_str}/{load_shape:?}/{tier_key}/{model_id}/{width}x{height}x{frames} \
                             unexpectedly refused at 512 GiB: {refusal}"
                        );
                    }
                    let legacy_threshold =
                        find_exact_budget_threshold(512 * MIB, 512 * GIB, |bytes| {
                            run_h3(&legacy_contract, bytes).refusal.is_none()
                        });
                    let derived_threshold =
                        find_exact_budget_threshold(512 * MIB, 512 * GIB, |bytes| {
                            run_h3(&derived_contract, bytes).refusal.is_none()
                        });
                    assert!(
                        derived_threshold <= legacy_threshold,
                        "H3 {backend_str}/{load_shape:?}/{tier_key}/{model_id}/{width}x{height}x{frames}: \
                         derived {derived_threshold} > legacy {legacy_threshold}"
                    );
                    let mid = derived_threshold + (legacy_threshold - derived_threshold) / 2;
                    for (label, bytes) in [
                        ("above_peak", legacy_threshold + 8 * GIB),
                        ("legacy_exact", legacy_threshold),
                        ("ladder_transition", mid),
                        ("derived_exact", derived_threshold),
                        ("one_byte_under", derived_threshold - 1),
                    ] {
                        cells_checked += 1;
                        let pre = run_h3(&legacy_contract, bytes);
                        let post = run_h3(&derived_contract, bytes);
                        if pre.refusal.is_none() && post.refusal.is_some() {
                            newly_refused.push(format!(
                                "h3:{backend_str}/{load_shape:?}/{tier_key}/{model_id}/{width}x{height}x{frames}/{label}"
                            ));
                        }
                        if label == "one_byte_under" {
                            assert!(post.refusal.is_some());
                        } else {
                            assert!(
                                post.refusal.is_none(),
                                "H3 {backend_str}/{tier_key}/{label} unexpectedly refused: {:?}",
                                post.refusal
                            );
                        }

                        #[cfg(native_lane)]
                        if let Some(live) = live_contract.as_ref() {
                            let live_outcome = run_h3(live, bytes);
                            if post.refusal.is_none() && live_outcome.refusal.is_some() {
                                newly_refused.push(format!(
                                    "h3_live:{backend_str}/{load_shape:?}/{tier_key}/{model_id}/{width}x{height}x{frames}/{label}: {:?}",
                                    live_outcome.refusal
                                ));
                            }
                        }
                    }

                    // Discriminating mutation check for H3 (drop rung / inflate NativeAllocationFacts).
                    if (model_id, width, frames) == ("minimax_h3", 1344, 345) {
                        let mut dropped_r4 = derived_contract.clone();
                        for cap in &mut dropped_r4.strategies {
                            if cap.strategy.is_optimized() {
                                cap.support = MemoryStrategySupport::Missing;
                            }
                        }
                        let drop_outcome = run_h3(&dropped_r4, derived_threshold);
                        let mut inflated = derived_contract.clone();
                        if let Some(ref mut nq) = inflated
                            .phase_facts
                            .as_mut()
                            .and_then(|p| p.native_quant.as_mut())
                        {
                            nq.video_decode_resident_bytes += 64 * GIB;
                            nq.conditioning_resident_bytes += 64 * GIB;
                            nq.tasks[0].resident_bytes += 64 * GIB;
                            nq.tasks[0].evicted_bytes = 0;
                        }
                        let inflate_outcome = run_h3(&inflated, derived_threshold);
                        if derived_threshold < legacy_threshold {
                            assert!(
                                drop_outcome.refusal.is_some(),
                                "mutation check: dropping H3 optimized rungs must refuse at {derived_threshold}"
                            );
                        }
                        assert!(
                            inflate_outcome.refusal.is_some(),
                            "mutation check ({backend_str}/{load_shape:?}/{tier_key}): inflating H3 NativeAllocationFacts must refuse at {derived_threshold}, got memory={:?} context={:?}",
                            inflate_outcome.memory,
                            inflate_outcome.context.as_ref().map(|c| (&c.selection, c.predicted_peak_bytes)),
                        );
                        mutation_catches += 1;
                    }
                }
            }
        }
    }

    // 2. Packaged curve & anchor video routes (`ltx_2_3` MLX packaged curve/anchor + `ltx_2_5`
    //    anchored routes across MLX & Candle) through real `admit_video_generation`.
    for (
        lane,
        backend_kind,
        route_backend,
        backend_str,
        model_id,
        model_family,
        route_name,
        tier_key,
        transformer_variant,
        decoder,
        load_shape,
        geoms,
    ) in [
        (
            VideoLane::Mlx,
            MemoryBackend::Mlx,
            MemoryRouteBackend::Mlx,
            "mlx",
            "ltx_2_3",
            "ltx-video",
            "ltx_2_3",
            "q8",
            None,
            None,
            LoadShape::EagerMaterialization,
            vec![(768_u32, 512_u32, 121_u32), (704, 1280, 177)],
        ),
        (
            VideoLane::Mlx,
            MemoryBackend::Mlx,
            MemoryRouteBackend::Mlx,
            "mlx",
            "ltx_2_5",
            "ltx-video",
            "ltx_2_5",
            "bf16",
            Some(Ltx25TransformerVariant::Distilled),
            Some(Ltx25Decoder::Conv),
            LoadShape::DeferredMaterialization,
            vec![(768, 512, 145), (1280, 704, 145)],
        ),
        (
            VideoLane::Candle,
            MemoryBackend::Candle,
            MemoryRouteBackend::Candle,
            "candle",
            "ltx_2_5",
            "ltx-video",
            "ltx_2_5_distilled",
            "q4",
            Some(Ltx25TransformerVariant::Distilled),
            Some(Ltx25Decoder::Conv),
            LoadShape::DeferredMaterialization,
            vec![(768, 512, 145), (1280, 704, 145)],
        ),
    ] {
        let sga_route = sga_route_for(route_backend, route_name)
            .unwrap_or_else(|| panic!("missing SGA route {route_name}"));
        let derived_base =
            sga_derived_contract(sga_route, backend_kind, load_shape).expect("video SGA contract");
        let tier = tier_from_key(tier_key);
        let manifest = models_by_id[model_id];
        let model_bytes =
            manifest_tier_weights_bytes(manifest, backend_str, tier_key).unwrap_or(14 * GIB);
        let mut legacy_contract =
            MemoryProviderContract::compatibility_default(route_name, derived_base.backend.clone());
        legacy_contract.load_shape = load_shape;
        legacy_contract.asset_facts.base_bytes = model_bytes;
        legacy_contract.asset_facts.conditioning_bytes = model_bytes / 4;
        legacy_contract.asset_facts.transformer_bytes = model_bytes - model_bytes / 4;
        let derived_contract = hydrate_contract_facts(derived_base, model_bytes, 1, 4);

        #[cfg(native_lane)]
        let live_contract = ((lane == VideoLane::Mlx && cfg!(target_os = "macos"))
            || (lane == VideoLane::Candle
                && cfg!(all(not(target_os = "macos"), feature = "backend-candle"))))
        .then(|| {
            let live_wf = resolve_and_check_live_video_contract(
                &surface_inventory,
                route_name,
                tier_key,
                model_id,
                load_shape,
                sga_route,
                &derived_contract,
            );
            if matches!(route_name, "ltx_2_5" | "ltx_2_5_distilled") {
                assert!(
                    live_wf
                        .capability(MemoryStrategy::BoundedAttention)
                        .is_some_and(|cap| cap.support == MemoryStrategySupport::Implemented),
                    "{route_name}/{tier_key}: live contract must implement BoundedAttention"
                );
            }
            hydrate_contract_facts(live_wf, model_bytes, 1, 4)
        });

        for (width, height, frames) in geoms {
            let run_video = |contract: &MemoryProviderContract, total_bytes: u64| {
                let generator = Adm7VideoGenerator::new(
                    route_name,
                    model_family,
                    backend_str,
                    contract.clone(),
                );
                admit_video_generation(
                    &generator,
                    VideoAdmissionInputs {
                        planned: None,
                        native_quant_request: None,
                        continuity_bytes: 0,
                        model_id,
                        model_family,
                        route: route_name,
                        mode: "text_to_video",
                        reference_count: 0,
                        reference_shape: "none",
                        overlay: None,
                        lane,
                        tier,
                        transformer_variant,
                        decoder,
                        width,
                        height,
                        frames,
                        decode_chunk_size: None,
                        fps: 30,
                        runtime: Some(VideoRuntimeMemoryState {
                            budget: MemoryBudget {
                                total_bytes,
                                committed_bytes: 0,
                                reclaimable_bytes: 0,
                                reserved_headroom_bytes: 0,
                            },
                            cache_state: MemoryCacheState::Cold,
                            load_policy: gen_core::OffloadPolicy::Resident,
                            provider_resident_bytes: 0,
                        }),
                        headroom_bytes: 2 * GIB,
                        overlay_bytes: 0,
                        manifest_entry: None,
                        exact_replay_pinned: false,
                        nag_workspace_bytes: 0,
                    },
                )
            };

            let legacy_threshold = find_exact_budget_threshold(GIB, 512 * GIB, |bytes| {
                run_video(&legacy_contract, bytes).refusal.is_none()
            });
            let derived_threshold = find_exact_budget_threshold(GIB, 512 * GIB, |bytes| {
                run_video(&derived_contract, bytes).refusal.is_none()
            });
            assert!(derived_threshold <= legacy_threshold);
            let mid = derived_threshold + (legacy_threshold - derived_threshold) / 2;

            for (label, bytes) in [
                ("above_peak", legacy_threshold + 4 * GIB),
                ("legacy_exact", legacy_threshold),
                ("ladder_transition", mid),
                ("derived_exact", derived_threshold),
                ("one_byte_under", derived_threshold - 1),
            ] {
                cells_checked += 1;
                let pre = run_video(&legacy_contract, bytes);
                let post = run_video(&derived_contract, bytes);
                if pre.refusal.is_none() && post.refusal.is_some() {
                    newly_refused.push(format!(
                        "video:{route_name}/{tier_key}/{width}x{height}x{frames}/{label}"
                    ));
                }
                if label == "one_byte_under" {
                    assert!(post.refusal.is_some());
                } else {
                    assert!(
                        post.refusal.is_none(),
                        "{route_name} {label}: {:?}",
                        post.refusal
                    );
                }

                #[cfg(native_lane)]
                if let Some(live) = live_contract.as_ref() {
                    let live_outcome = run_video(live, bytes);
                    if post.refusal.is_none() && live_outcome.refusal.is_some() {
                        newly_refused.push(format!(
                            "video_live:{route_name}/{tier_key}/{width}x{height}x{frames}/{label}: {:?}",
                            live_outcome.refusal
                        ));
                    }
                }
            }
        }
    }

    assert!(
        cells_checked >= 100,
        "expected >=100 video admission decision-diff cells, got {cells_checked}"
    );
    assert!(mutation_catches > 0);
    assert!(
        newly_refused.is_empty(),
        "ADM-7 zero unapproved new video admission refusals violated: {newly_refused:?}"
    );
}
