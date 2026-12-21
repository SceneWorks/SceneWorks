//! Weights-free contract tests proving `memory-candle-adapter` drives every registered route in
//! `runtime_cuda::catalog()` generically through `RouteRecord` / `ProviderRegistry` /
//! `sceneworks_core::registry` with zero per-family dispatch arms (`SW-7068`).

use super::*;
use runtime_cuda::gen_core::{LoadShape, Modality, Quant};
use sceneworks_memory_adapter::generic_runner::{
    assess_registered_batch_with_env, run_probe, run_registered_route_with_env,
    validate_registered_plan_with_env,
};
use sceneworks_memory_adapter::registered_route::{
    resolve_planned_route_with_env, RouteDispatchKind, SynthesizedRequest,
};

#[allow(clippy::too_many_arguments)]
fn synthetic_plan_request(
    model_id: &str,
    provider: &str,
    tier: &str,
    mode: &str,
    overlay: &str,
    width: u32,
    height: u32,
    frames: u32,
    rung: &str,
    load_shape: &str,
    fingerprint: &str,
) -> Value {
    json!({
        "action": "run",
        "hardware": {
            "probe": "synthetic CUDA unit test",
            "memoryBytes": 24_u64 * 1024 * 1024 * 1024,
        },
        "planned": {
            "backend": "candle",
            "loadShape": load_shape,
            "fixture": format!("{provider}-{tier}-seed16402-step2"),
            "calibrationFingerprint": fingerprint,
            "target": {
                "modelId": model_id,
                "provider": provider,
                "tier": tier,
                "mode": mode,
                "overlay": overlay,
                "geometry": {
                    "width": width,
                    "height": height,
                    "batch": 1,
                    "frames": frames,
                }
            },
            "strategy": {
                "rung": rung,
                "engagedRungs": [rung],
                "parameters": {}
            }
        }
    })
}

fn empty_env(_: &str) -> Option<String> {
    None
}

/// Mirror the capture planner's expansion of compact resident strategy rows.
fn planned_strategy(row: &Value) -> Value {
    let mut strategy = row["strategy"].clone();
    strategy
        .as_object_mut()
        .expect("planned strategy object")
        .entry("parameters")
        .or_insert_with(|| json!({}));
    strategy
}

#[test]
fn packed_h3_calibration_binds_shared_upstream_and_exact_tier_components() {
    let catalog = build_catalog().unwrap();
    crate::adapter_test_support::assert_packed_h3_sources(&catalog_ref(&catalog));
}

#[test]
fn sana_and_sd3_calibration_contexts_bind_native_request_evidence() {
    use runtime_cuda::gen_core::{MemoryCacheState, MemorySafetyDecision};
    let plan_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../config/memory-calibration-plan.json");
    let plan: Value = serde_json::from_str(&std::fs::read_to_string(plan_path).unwrap()).unwrap();
    let catalog = build_catalog().unwrap();
    let view = catalog_ref(&catalog);
    let closures = packaged_anchor_loader_closures().unwrap();
    let hooks = CandleAdapterHooks {
        store: None,
        closures: &closures,
    };
    for (model, tiers, revision) in [
        (
            "sana_1600m",
            &["bf16"][..],
            runtime_cuda::memory_helpers::sana::memory_strategy::REQUEST_EVIDENCE_REVISION,
        ),
        (
            "sana_sprint_1600m",
            &["bf16"][..],
            runtime_cuda::memory_helpers::sana::memory_strategy::REQUEST_EVIDENCE_REVISION,
        ),
        (
            "sd3_5_large",
            &["bf16", "q4", "q8"][..],
            runtime_cuda::memory_helpers::sd3::memory_strategy::REQUEST_EVIDENCE_REVISION,
        ),
        (
            "sd3_5_medium",
            &["bf16", "q4", "q8"][..],
            runtime_cuda::memory_helpers::sd3::memory_strategy::REQUEST_EVIDENCE_REVISION,
        ),
    ] {
        for tier in tiers {
            let key = format!("{model}:{tier}:candle:optimized");
            let row = &plan["anchors"][&key];
            let request = json!({
                "action": "validate_plan",
                "planned": {
                    "backend": "candle", "loadShape": row["loadShape"],
                    "fixture": row["fixture"], "calibrationFingerprint": row["calibrationFingerprint"],
                    "target": { "modelId": model, "tier": tier, "provider": row["provider"],
                        "mode": row["mode"], "overlay": row["overlay"], "geometry": row["geometry"] },
                    "strategy": planned_strategy(row),
                },
            });
            let resolved = resolve_planned_route_with_env(&view, &request, &empty_env).unwrap();
            let registry = catalog.media();
            let route = registry.route_record(model).unwrap();
            let registration = registry
                .memory_strategy_registrations()
                .find(|entry| entry.provider_id == model)
                .unwrap();
            let contract = route
                .weights_free_memory_contract(&resolved.load_spec)
                .unwrap();
            let mut context = resolved.build_memory_run_context(
                96 * GIB,
                MemoryCacheState::Cold,
                Some(&contract),
            );
            // Exercise the request-evidence revision against the weights-free provider's own
            // handshake. SANA uses a distinct conformance fingerprint and SD3.5 has no calibrated
            // identity until the actual snapshot is sealed. The planned production fingerprint
            // must remain intact on the real installed-artifact admission path.
            assert_eq!(
                context.calibration_fingerprint,
                row["calibrationFingerprint"].as_str().unwrap(),
                "{key}"
            );
            context.calibration_abi = contract
                .calibration
                .as_ref()
                .map_or(0, |identity| identity.abi);
            context.calibration_fingerprint = contract
                .calibration
                .as_ref()
                .map_or_else(String::new, |identity| identity.fingerprint.clone());
            context.load_shape = contract.load_shape;
            let Some(SynthesizedRequest::Generation(mut generation)) = resolved.request.clone()
            else {
                panic!("{key} must synthesize a native generation request");
            };
            assert!(matches!(
                (registration.safety_check)(&resolved.load_spec, &contract, &context),
                MemorySafetyDecision::Reject { .. }
            ));
            hooks
                .project_loaded_memory_context(
                    model,
                    &resolved.load_spec,
                    Some(&contract),
                    None,
                    &mut generation,
                    &mut context,
                )
                .unwrap();
            assert_eq!(context.evidence_revision, revision, "{key}");
            assert_eq!(
                (registration.safety_check)(&resolved.load_spec, &contract, &context),
                MemorySafetyDecision::Accept,
                "{key}",
            );
            context.evidence_revision.push_str("-mutated");
            assert!(matches!(
                (registration.safety_check)(&resolved.load_spec, &contract, &context),
                MemorySafetyDecision::Reject { .. }
            ));
        }
    }
}

#[test]
fn iris_and_kolors_calibration_endpoints_validate_on_live_candle_catalog() {
    let plan_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../config/memory-calibration-plan.json");
    let plan: Value = serde_json::from_str(&std::fs::read_to_string(plan_path).unwrap()).unwrap();
    let catalog = build_catalog().unwrap();
    let view = catalog_ref(&catalog);
    let closures = packaged_anchor_loader_closures().unwrap();
    let hooks = CandleAdapterHooks {
        store: None,
        closures: &closures,
    };
    for model in ["iris_3b", "kolors"] {
        let resident = if model == "kolors" { ":resident" } else { "" };
        for tier in ["bf16", "q4", "q8"] {
            for role in [resident, ":optimized"] {
                let key = format!("{model}:{tier}:candle{role}");
                let row = &plan["anchors"][&key];
                let request = json!({
                    "action": "validate_plan",
                    "planned": {
                        "backend": "candle", "loadShape": row["loadShape"],
                        "fixture": row["fixture"], "calibrationFingerprint": row["calibrationFingerprint"],
                        "target": { "modelId": model, "tier": tier, "provider": row["provider"],
                            "mode": row["mode"], "overlay": row["overlay"], "geometry": row["geometry"] },
                        "strategy": planned_strategy(row),
                    },
                });
                let receipt = validate_registered_plan_with_env(&view, &request, &empty_env, None)
                    .unwrap_or_else(|error| panic!("{key}: {error}"));
                assert_eq!(receipt["valid"], true, "{key}");
                if model == "kolors" {
                    let resolved =
                        resolve_planned_route_with_env(&view, &request, &empty_env).unwrap();
                    let mut context = resolved.build_memory_run_context(
                        24 * GIB,
                        runtime_cuda::gen_core::MemoryCacheState::Cold,
                        resolved.memory_contract.as_ref(),
                    );
                    let Some(SynthesizedRequest::Generation(mut generation)) =
                        resolved.request.clone()
                    else {
                        panic!("Kolors must synthesize a native generation request");
                    };
                    hooks
                        .project_loaded_memory_context(
                            "kolors",
                            &resolved.load_spec,
                            resolved.memory_contract.as_ref(),
                            None,
                            &mut generation,
                            &mut context,
                        )
                        .unwrap();
                    assert_eq!(context.evidence_revision,
                        runtime_cuda::memory_helpers::kolors::memory_strategy::REQUEST_EVIDENCE_REVISION);
                    assert_eq!(context.overlay, runtime_cuda::memory_helpers::kolors::memory_strategy::provider_overlay_identity(resolved.memory_contract.as_ref().unwrap()));
                    // The physical receipt exists even for a base snapshot with no user adapters.
                    let mut installed = resolved.memory_contract.clone().unwrap();
                    let physical_receipt = format!("{}{}", runtime_cuda::memory_helpers::kolors::memory_strategy::PHYSICAL_RECEIPT_PREFIX, "1".repeat(64));
                    installed.formula = runtime_cuda::gen_core::MemoryFormulaKind::ComponentPhaseEnvelope {
                        phases: vec![], variables: vec![], resident_components: vec![runtime_cuda::gen_core::MemoryResidentComponent {
                            id: physical_receipt.clone(),
                            kind: runtime_cuda::gen_core::MemoryComponentKind::TransformerSubStack(runtime_cuda::gen_core::TransformerComponent::Dit),
                            resident_bytes: 1, bounded_by: None,
                            residency: runtime_cuda::gen_core::MemoryComponentResidency::WholeRender,
                        }],
                    };
                    hooks
                        .project_loaded_memory_context(
                            "kolors",
                            &resolved.load_spec,
                            Some(&installed),
                            None,
                            &mut generation,
                            &mut context,
                        )
                        .unwrap();
                    assert_eq!(context.overlay.as_deref(), Some(physical_receipt.as_str()));
                }
            }
        }
    }
}

#[test]
fn ltx25_dev_admission_carries_the_exact_loaded_refinement_adapter_stack() {
    use runtime_cuda::gen_core::{AdapterKind, AdapterSpec, MemoryCacheState, WeightsSource};
    let closures = packaged_anchor_loader_closures().unwrap();
    let hooks = CandleAdapterHooks {
        store: None,
        closures: &closures,
    };
    let catalog = build_catalog().unwrap();
    let view = catalog_ref(&catalog);
    let mut request = synthetic_plan_request(
        "ltx_2_5",
        "ltx_2_5_distilled",
        "bf16",
        "text_to_video",
        "none",
        768,
        512,
        9,
        "resident",
        "eager_materialization",
        "unit",
    );
    let weights = tempfile::tempdir().unwrap();
    request["planned"]["target"]["transformerVariant"] = json!("dev");
    request["planned"]["target"]["decoder"] = json!("conv");
    request["weightsRoot"] = json!(weights.path().join("dev/bf16"));
    let plan = resolve_planned_route_with_env(&view, &request, &empty_env).unwrap();
    let mut context = plan.build_memory_run_context(
        24 * GIB,
        MemoryCacheState::Cold,
        plan.memory_contract.as_ref(),
    );
    let mut spec = LoadSpec::new(WeightsSource::Dir(weights.path().join("dev/bf16")));
    let mut generation = GenerationRequest::default();
    spec.adapters.push(AdapterSpec::new(
        weights
            .path()
            .join("ltx-2.5-22b-distilled-lora-450-bf16.safetensors"),
        1.0,
        AdapterKind::Lora,
    ));
    hooks
        .project_loaded_memory_context(
            "ltx_2_5_distilled",
            &spec,
            plan.memory_contract.as_ref(),
            None,
            &mut generation,
            &mut context,
        )
        .unwrap();
    assert_eq!(
        context.overlay,
        runtime_cuda::gen_core::adapter_stack_identity(&spec.adapters)
    );
    assert!(context.overlay.is_some());
    spec.adapters.clear();
    hooks
        .project_loaded_memory_context(
            "ltx_2_5_distilled",
            &spec,
            plan.memory_contract.as_ref(),
            None,
            &mut generation,
            &mut context,
        )
        .unwrap();
    assert!(context.overlay.is_none());
}

#[test]
fn ltx23_i2v_calibration_projects_the_native_fitted_reference_receipt() {
    let catalog = build_catalog().unwrap();
    let view = catalog_ref(&catalog);
    let closures = packaged_anchor_loader_closures().unwrap();
    let hooks = CandleAdapterHooks {
        store: None,
        closures: &closures,
    };
    let plan_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../config/memory-calibration-plan.json");
    let plan: Value = serde_json::from_str(&std::fs::read_to_string(plan_path).unwrap()).unwrap();
    for key in ["ltx_2_3:q4:candle:resident", "ltx_2_3:q4:candle:optimized"] {
        let row = &plan["anchors"][key];
        let request = json!({ "action": "validate_plan", "planned": {
            "backend": "candle", "loadShape": row["loadShape"], "fixture": row["fixture"],
            "calibrationFingerprint": row["calibrationFingerprint"],
            "target": { "modelId": "ltx_2_3", "provider": row["provider"], "tier": "q4",
                "mode": row["mode"], "overlay": row["overlay"], "geometry": row["geometry"] },
            "strategy": planned_strategy(row),
        }});
        let plan = resolve_planned_route_with_env(&view, &request, &empty_env).unwrap();
        let mut context = plan.build_memory_run_context(
            96 * GIB,
            runtime_cuda::gen_core::MemoryCacheState::Cold,
            plan.memory_contract.as_ref(),
        );
        let Some(SynthesizedRequest::Generation(mut generation)) = plan.request.clone() else {
            panic!("LTX must synthesize a native generation request");
        };
        assert!(generation.video_mode.is_none());
        hooks
            .project_loaded_memory_context(
                "ltx_2_3_distilled",
                &plan.load_spec,
                plan.memory_contract.as_ref(),
                None,
                &mut generation,
                &mut context,
            )
            .unwrap();
        assert_eq!(
            context.overlay.as_deref(),
            Some("reference:image:768x512:strength:3f800000")
        );
        generation.conditioning.clear();
        assert!(hooks
            .project_loaded_memory_context(
                "ltx_2_3_distilled",
                &plan.load_spec,
                plan.memory_contract.as_ref(),
                None,
                &mut generation,
                &mut context
            )
            .is_err());
    }
}

#[test]
fn every_registered_candle_catalog_route_resolves_generically_without_family_arms() {
    let catalog = build_catalog().expect("build live runtime_cuda catalog");
    let view = catalog_ref(&catalog);
    let summaries = view.registered_route_summaries();
    assert!(
        summaries.len() >= 20,
        "expected a full runtime_cuda catalog, found {} routes",
        summaries.len()
    );

    let mut saw_image = false;
    let mut saw_video = false;
    let mut saw_audio = false;
    let mut saw_transform = false;
    let mut saw_feature_route = false;

    for summary in &summaries {
        let (default_w, default_h) = view
            .route_record(&summary.route_id)
            .map(|(_, route)| {
                if let Some((w, h)) = route.defaults.dimensions {
                    (w, h)
                } else {
                    let lo = route.limits.min_size.max(256);
                    let hi = if route.limits.max_size > 0 {
                        route.limits.max_size
                    } else {
                        512
                    };
                    let edge = 512_u32.clamp(lo.min(hi), hi);
                    (edge, edge)
                }
            })
            .unwrap_or((512, 512));
        let (mode, width, height, frames) = match summary.modality.as_str() {
            "image" | "both" => {
                saw_image = true;
                ("text_to_image", default_w, default_h, 1)
            }
            "video" => {
                saw_video = true;
                ("text_to_video", default_w, default_h, 9)
            }
            "audio" | "audio_transform" => {
                saw_audio = true;
                ("text_to_audio", 0, 0, 1)
            }
            "vector" => ("text_to_vector", 0, 0, 1),
            "transform" => {
                saw_transform = true;
                ("upscale", default_w, default_h, 1)
            }
            other => panic!("unexpected modality {other:?} for {}", summary.route_id),
        };
        if summary.dispatch_kind == RouteDispatchKind::FeatureRoute {
            saw_feature_route = true;
        }
        if matches!(
            summary.dispatch_kind,
            RouteDispatchKind::Transform | RouteDispatchKind::AudioTransform
        ) {
            saw_transform = true;
        }
        let mode = if summary.dispatch_kind == RouteDispatchKind::DepthEstimator {
            "depth"
        } else {
            mode
        };
        let req = synthetic_plan_request(
            &summary.route_id,
            &summary.route_id,
            "bf16",
            mode,
            "none",
            width,
            height,
            frames,
            "resident",
            "eager_materialization",
            "unit-test-fingerprint-v1",
        );
        let resolved =
            resolve_planned_route_with_env(&view, &req, &empty_env).unwrap_or_else(|err| {
                panic!(
                    "registered Candle route {:?} ({}/{}) failed generic resolution: {err}",
                    summary.route_id,
                    summary.lane.as_str(),
                    summary.dispatch_kind.as_str()
                )
            });
        assert_eq!(resolved.dispatch.kind(), summary.dispatch_kind);
        assert_eq!(resolved.dispatch.route_id(), summary.route_id);
        match summary.dispatch_kind {
            RouteDispatchKind::Generator | RouteDispatchKind::FeatureRoute => {
                assert!(matches!(
                    resolved.request,
                    Some(SynthesizedRequest::Generation(_))
                ));
            }
            RouteDispatchKind::Transform => {
                assert!(matches!(
                    resolved.request,
                    Some(SynthesizedRequest::Transform(_))
                ));
            }
            RouteDispatchKind::AudioTransform => {
                assert!(matches!(
                    resolved.request,
                    Some(SynthesizedRequest::AudioTransform(_))
                ));
            }
            RouteDispatchKind::DepthEstimator => {
                assert!(matches!(
                    resolved.request,
                    Some(SynthesizedRequest::Depth(_))
                ));
            }
            RouteDispatchKind::UtilityUnsupported => {
                assert!(resolved.request.is_none());
            }
        }
    }

    assert!(saw_image, "Candle catalog must cover image routes");
    assert!(saw_video, "Candle catalog must cover video routes");
    assert!(saw_audio, "Candle catalog must cover audio routes");
    assert!(saw_transform, "Candle catalog must cover transform routes");
    assert!(
        saw_feature_route,
        "Candle catalog must cover conditioned feature sub-routes"
    );
}

#[test]
fn resolved_candle_routes_carry_builtin_spec_and_verbatim_evidence_keys() {
    let catalog = build_catalog().expect("build live runtime_cuda catalog");
    let view = catalog_ref(&catalog);
    let req = synthetic_plan_request(
        "krea_2_turbo",
        "krea_2_turbo",
        "q4",
        "text_to_image",
        "none",
        1024,
        1024,
        1,
        "resident",
        "deferred_materialization",
        "unit-test-fingerprint-v1",
    );
    let plan = resolve_planned_route_with_env(&view, &req, &empty_env).unwrap();
    let spec = plan.model_spec.expect("builtin ModelSpec for krea_2_turbo");
    assert_eq!(spec.product.id, "krea_2_turbo");
    let expected_evidence = sceneworks_core::registry::builtin_memory_evidence("krea_2_turbo");
    assert_eq!(
        plan.memory_evidence, expected_evidence,
        "evidence.json keys and payload must be preserved verbatim"
    );
    assert_eq!(
        plan.load_spec.resolved_route.as_deref(),
        Some("krea_2_turbo"),
        "resolved_route must always be populated even when model_id == route_id"
    );
    assert_eq!(plan.load_spec.quantize, Some(Quant::Q4));
    assert_eq!(
        plan.load_spec.load_shape,
        LoadShape::DeferredMaterialization
    );
    assert!(
        plan.memory_contract.is_some(),
        "krea_2_turbo must resolve its weights-free memory contract through ProviderRegistry"
    );
}

#[test]
fn candle_probe_emits_hardware_and_typed_registered_routes() {
    struct FakeProbeHooks;
    impl BackendAdapterHooks for FakeProbeHooks {
        fn backend_name(&self) -> &'static str {
            "candle"
        }
        fn adapter_name(&self) -> &'static str {
            "memory-candle-adapter"
        }
        fn probe_hardware(&self) -> Result<Value, String> {
            Ok(json!({
                "hardware": {
                    "probe": "synthetic CUDA probe",
                    "memoryBytes": 24_u64 * 1024 * 1024 * 1024,
                    "deviceId": "0",
                    "name": "NVIDIA RTX 4090",
                    "computeCapability": "8.9",
                    "driverVersion": "560.0",
                    "runtimeVersion": "12.6",
                }
            }))
        }
        fn check_exceeded_bound(&self, _request: &Value) -> Result<Option<String>, String> {
            Ok(None)
        }
        fn open_telemetry_session(
            &self,
            _request: &Value,
        ) -> Result<Box<dyn CaptureTelemetrySession>, String> {
            unreachable!("probe does not open telemetry")
        }
    }

    let catalog = build_catalog().expect("build live runtime_cuda catalog");
    let view = catalog_ref(&catalog);
    let probed = run_probe(&FakeProbeHooks, &view).expect("probe succeeds");
    assert!(probed["hardware"]["memoryBytes"].as_u64().unwrap() > 0);
    let routes = probed["registeredRoutes"]
        .as_array()
        .expect("probe emits typed registeredRoutes array");
    assert!(!routes.is_empty());
    assert!(routes.iter().all(|entry| {
        entry["routeId"].is_string()
            && entry["modality"].is_string()
            && entry["dispatchKind"].is_string()
            && entry["capturable"].is_boolean()
    }));
}

#[test]
fn candle_preflight_gated_fragment_matches_memory_calibration_schema_properties() {
    let closures = packaged_anchor_loader_closures().unwrap();
    let hooks = CandleAdapterHooks {
        store: None,
        closures: &closures,
    };
    let catalog = build_catalog().unwrap();
    let view = catalog_ref(&catalog);
    let probe_req = synthetic_plan_request(
        "krea_2_turbo",
        "krea_2_turbo",
        "q4",
        "text_to_image",
        "none",
        1024,
        1024,
        1,
        "resident",
        "deferred_materialization",
        "placeholder",
    );
    let plan = resolve_planned_route_with_env(&view, &probe_req, &empty_env).unwrap();
    let expected_fp = plan
        .memory_contract
        .as_ref()
        .and_then(|c| c.calibration.as_ref())
        .map(|c| c.fingerprint.clone())
        .unwrap_or_else(|| "placeholder".to_owned());

    let req = synthetic_plan_request(
        "krea_2_turbo",
        "krea_2_turbo",
        "q4",
        "text_to_image",
        "none",
        1024,
        1024,
        1,
        "resident",
        "deferred_materialization",
        &expected_fp,
    );
    let fragment = run_registered_route_with_env(&hooks, &view, &req, &empty_env)
        .expect("missing weights returns schema-compliant gated fragment");
    assert_eq!(fragment["status"], "gated");
    assert_eq!(fragment["strategy"]["rung"], "resident");
    assert!(fragment["loadShape"].is_string());
    assert!(fragment["capturedAt"].is_string());
    assert!(fragment["artifact"]["repository"].is_string());
    assert!(fragment["loadability"]["result"].is_string());
    assert!(fragment["scenarios"].is_array());
    assert!(fragment["sweep"]["cases"].is_array());
    assert_eq!(
        fragment["diagnostics"]["execution"],
        "gated_before_execution"
    );

    let schema: Value = serde_json::from_str(include_str!(
        "../../../../packages/schemas/memory-calibration.schema.json"
    ))
    .unwrap();
    let allowed = schema["$defs"]["record"]["properties"].as_object().unwrap();
    for key in fragment.as_object().unwrap().keys() {
        assert!(
            allowed.contains_key(key),
            "fragment emitted disallowed schema property {key:?}"
        );
    }
}

#[test]
fn candle_refusals_reject_unknown_routes_bad_tiers_and_non_still_image_geometry() {
    let catalog = build_catalog().unwrap();
    let view = catalog_ref(&catalog);

    let unknown = synthetic_plan_request(
        "nonexistent_model",
        "nonexistent_provider",
        "q4",
        "text_to_image",
        "none",
        512,
        512,
        1,
        "resident",
        "eager_materialization",
        "fp",
    );
    let err = resolve_planned_route_with_env(&view, &unknown, &empty_env).unwrap_err();
    assert!(err.contains("nonexistent_provider"), "{err}");

    let first_image = view
        .media
        .route_records()
        .iter()
        .find(|r| r.modality == Modality::Image && r.bindings.generator.is_some())
        .expect("at least one image generator route");
    let bad_frames = synthetic_plan_request(
        first_image.route_id,
        first_image.route_id,
        "bf16",
        "text_to_image",
        "none",
        512,
        512,
        9,
        "resident",
        "eager_materialization",
        "fp",
    );
    let err = resolve_planned_route_with_env(&view, &bad_frames, &empty_env).unwrap_err();
    assert!(err.contains("geometry.frames == 1"), "{err}");

    let bad_tier = synthetic_plan_request(
        first_image.route_id,
        first_image.route_id,
        "int2_magic",
        "text_to_image",
        "none",
        512,
        512,
        1,
        "resident",
        "eager_materialization",
        "fp",
    );
    let err = resolve_planned_route_with_env(&view, &bad_tier, &empty_env).unwrap_err();
    assert!(err.contains("unsupported numeric tier"), "{err}");
}

#[test]
fn candle_assess_batch_evaluates_registered_route_load_shapes_generically() {
    let catalog = build_catalog().unwrap();
    let view = catalog_ref(&catalog);
    let item = synthetic_plan_request(
        "krea_2_turbo",
        "krea_2_turbo",
        "q4",
        "text_to_image",
        "none",
        1024,
        1024,
        1,
        "resident",
        "deferred_materialization",
        "fp-v1",
    )["planned"]
        .clone();
    let batch_req = json!({
        "action": "assess_batch",
        "planned": [item],
    });
    let assessment =
        assess_registered_batch_with_env(&view, &batch_req, &empty_env).expect("assess_batch");
    assert!(matches!(
        assessment["verdict"].as_str(),
        Some("unable_to_amortize" | "eligible_for_measurement")
    ));
    assert!(assessment["calibrationIdentities"].is_array());
}

#[test]
fn endpoint_device_binding_requires_one_physical_index_and_canonical_uuid() {
    let uuid = "GPU-e4b79931-7be6-f216-460a-f5405cfafffe";
    for index in ["0", "1"] {
        assert!(validate_endpoint_device_binding(index, index, uuid).is_ok());
    }
    for (visible, physical, expected) in [
        ("0", "1", uuid),
        ("1", "0", uuid),
        ("0,1", "0", uuid),
        ("2", "2", uuid),
        ("1", "1", "GPU-other"),
        ("1", "1", "1"),
        ("1", "1", "GPU-e4b799317be6-f216-460a-f5405cfafffe"),
    ] {
        assert!(validate_endpoint_device_binding(visible, physical, expected).is_err());
    }
}

fn fake_endpoint_idle(rows: &[&str]) -> (Result<Vec<u64>, String>, usize) {
    let clock = std::cell::Cell::new(Duration::ZERO);
    let calls = std::cell::Cell::new(0usize);
    let result = wait_for_endpoint_idle(
        |remaining| {
            assert!(remaining > Duration::ZERO && remaining <= Duration::from_secs(5));
            let index = calls.get();
            calls.set(index + 1);
            Ok(rows[index.min(rows.len() - 1)].to_owned())
        },
        || clock.get(),
        |duration| clock.set(clock.get() + duration),
    );
    (result, calls.get())
}

#[test]
fn endpoint_idle_wait_accepts_counter_decay_and_resets_memory_stability() {
    let (idle, calls) = fake_endpoint_idle(&["2048,96000,0,0"]);
    assert_eq!(idle.unwrap(), vec![2048; 5]);
    assert_eq!(calls, 5);
    let (shared, calls) = fake_endpoint_idle(&["31000,60000,12,9"]);
    assert_eq!(shared.unwrap(), vec![31000; 5]);
    assert_eq!(calls, 5);
    let (decay, calls) =
        fake_endpoint_idle(&["2048,96000,95,1", "2048,96000,31,1", "2048,96000,30,0"]);
    assert_eq!(decay.unwrap(), vec![2048; 5]);
    assert_eq!(calls, 7);
    let (drift, calls) = fake_endpoint_idle(&["2048,96000,0,0", "2176,96000,0,0"]);
    assert_eq!(drift.unwrap(), vec![2176; 5]);
    assert_eq!(calls, 6);
}

#[test]
fn endpoint_idle_wait_rejects_invalid_telemetry_and_times_out_with_samples() {
    for invalid in [
        "2048,96000,0",
        "2048,96000,NaN,0",
        "2048,96000,101,0",
        "2048,96000,0,101",
        "-1,96000,0,0",
    ] {
        let (result, calls) = fake_endpoint_idle(&[invalid]);
        let error = result.unwrap_err();
        assert!(error.contains("invalid activity telemetry") && error.contains(invalid));
        assert_eq!(calls, 1);
    }
    let polls = (ENDPOINT_ADMISSION_WAIT.as_millis() / 200) as usize;
    let unstable: Vec<_> = (0..polls)
        .map(|index| {
            if index % 2 == 0 {
                "2048,96000,0,0"
            } else {
                "2176,96000,0,0"
            }
        })
        .collect();
    for rows in [vec!["2048,96000,31,1"], vec!["2048,15000,0,0"], unstable] {
        let (result, calls) = fake_endpoint_idle(&rows);
        let error = result.unwrap_err();
        assert!(error.contains("within 600s") && error.contains(rows[rows.len() - 1]));
        assert_eq!(calls, polls);
    }
    let clock = std::cell::Cell::new(Duration::ZERO);
    let calls = std::cell::Cell::new(0usize);
    let late = wait_for_endpoint_idle(
        |_| {
            calls.set(calls.get() + 1);
            if calls.get() == 5 {
                clock.set(ENDPOINT_ADMISSION_WAIT + Duration::from_secs(1));
            }
            Ok("2048,96000,0,0".to_owned())
        },
        || clock.get(),
        |duration| clock.set(clock.get() + duration),
    );
    assert!(late.unwrap_err().contains("within 600s"));
}

#[test]
fn endpoint_measurement_assembly_enforces_runtime_complete_and_emits_settings_and_engine_build() {
    use sceneworks_memory_adapter::generic_runner::{
        assemble_endpoint_measurement, EndpointMeasurementContext,
    };
    let uuid = "GPU-e4b79931-7be6-f216-460a-f5405cfafffe";
    let request = json!({
        "action": "sdxl_endpoint",
        "sdxlEndpoint": "resident",
        "outputPath": "/tmp/resident.png",
        "planned": {
            "target": { "geometry": { "width": 1024, "height": 1024, "batch": 1, "frames": 1 } },
            "strategy": { "rung": "resident", "engagedRungs": ["resident"], "parameters": {} },
        },
    });
    let ctx = EndpointMeasurementContext {
        endpoint: "resident",
        device_uuid: uuid,
        cuda_context_uuid: uuid,
        baseline_bytes: 512 * MIB,
        after_bytes: 512 * MIB,
        adapter_candle_feature: cfg!(feature = "candle"),
        inventory_sha256: None,
    };
    let gated =
        json!({ "status": "gated", "diagnostics": { "execution": "gated_before_execution" } });
    assert!(assemble_endpoint_measurement(&request, gated, &ctx).is_err());

    let completed = json!({
        "status": "runtime_complete",
        "observedMemory": {
            "conditioning": { "activeBytes": 1024 * MIB },
            "overall": { "activeBytes": 2048 * MIB },
        },
        "retainedOutput": {
            "width": 1024,
            "height": 1024,
            "channels": 3,
            "rgbBytes": 1024 * 1024 * 3,
            "spatiallyNonFlat": true,
            "rgbSha256": "a".repeat(64),
        },
    });
    let assembled = assemble_endpoint_measurement(&request, completed, &ctx).unwrap();
    let m = &assembled["endpointMeasurement"];
    assert_eq!(m["settings"]["flashAttn"], true);
    assert_eq!(m["settings"]["count"], 1);
    assert_eq!(m["settings"]["cfgInterval"], Value::Null);
    assert_eq!(m["settings"]["guidanceMethod"], Value::Null);
    assert_eq!(m["settings"]["schedulerShift"], Value::Null);
    assert_eq!(
        m["engineBuild"]["adapterCandleFeature"],
        cfg!(feature = "candle")
    );
    assert_eq!(m["engineBuild"]["sdxlFlashAttentionKernelCompiled"], false);
}

#[test]
fn pulid_flux_dev_plan_row_synthesizes_reference_conditioning_and_context_on_live_candle_catalog() {
    let plan_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../config/memory-calibration-plan.json");
    let plan_json: Value =
        serde_json::from_str(&std::fs::read_to_string(&plan_path).unwrap()).unwrap();
    let catalog = build_catalog().expect("build live runtime_cuda catalog");
    let view = catalog_ref(&catalog);
    for role in ["resident", "optimized"] {
        let key = format!("pulid_flux_dev:bf16:candle:{role}");
        let row = &plan_json["anchors"][&key];
        assert_eq!(row["provider"], "pulid_flux", "{key}");
        let request = json!({
            "action": "run",
            "hardware": {
                "probe": "synthetic CUDA unit test",
                "memoryBytes": 32_u64 * 1024 * 1024 * 1024,
            },
            "planned": {
                "backend": "candle",
                "loadShape": row["loadShape"],
                "calibrationFingerprint": row["calibrationFingerprint"],
                "fixture": row["fixture"],
                "target": {
                    "modelId": "pulid_flux_dev",
                    "provider": row["provider"],
                    "tier": "bf16",
                    "mode": row["mode"],
                    "overlay": row["overlay"],
                    "geometry": row["geometry"],
                },
                "strategy": {
                    "rung": row["strategy"]["rung"],
                    "engagedRungs": row["strategy"]["engagedRungs"],
                    "parameters": row["strategy"].get("parameters").cloned().unwrap_or_else(|| json!({})),
                },
            },
        });
        let resolved = resolve_planned_route_with_env(&view, &request, &empty_env)
            .unwrap_or_else(|error| panic!("failed to resolve {key}: {error}"));
        let gen_req = match &resolved.request {
            Some(SynthesizedRequest::Generation(req)) => req,
            other => panic!("expected GenerationRequest for pulid_flux_dev, got {other:?}"),
        };
        assert!(
            gen_req.conditioning.iter().any(|c| matches!(
                c,
                runtime_cuda::gen_core::Conditioning::Reference { image, .. }
                    if image.width == 1024 && image.height == 1024
            )),
            "pulid_flux_dev character_image must attach Reference conditioning"
        );
        let ctx = resolved.build_memory_run_context(
            32_u64 * 1024 * 1024 * 1024,
            runtime_cuda::gen_core::MemoryCacheState::Cold,
            None,
        );
        assert!(ctx.has_reference);
        assert!(ctx.geometry.reference_count >= 1);
    }
}

#[test]
fn scail2_animation_plan_rows_synthesize_typed_carrier_on_live_candle_catalog() {
    let plan_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../config/memory-calibration-plan.json");
    let plan_json: Value =
        serde_json::from_str(&std::fs::read_to_string(&plan_path).unwrap()).unwrap();
    let catalog = build_catalog().expect("build live runtime_cuda catalog");
    let view = catalog_ref(&catalog);

    for tier in ["bf16", "q4", "q8"] {
        let key = format!("scail2_14b:{tier}:candle");
        let row = &plan_json["anchors"][&key];
        assert_eq!(row["provider"], "scail2_14b", "{key}");
        assert_eq!(row["mode"], "animation", "{key}");

        let request = json!({
            "action": "run",
            "hardware": {
                "probe": "synthetic CUDA unit test",
                "memoryBytes": 32_u64 * 1024 * 1024 * 1024,
            },
            "planned": {
                "backend": "candle",
                "loadShape": row["loadShape"],
                "calibrationFingerprint": row["calibrationFingerprint"],
                "fixture": row["fixture"],
                "target": {
                    "modelId": "scail2_14b",
                    "provider": row["provider"],
                    "tier": tier,
                    "mode": row["mode"],
                    "overlay": row["overlay"],
                    "geometry": row["geometry"],
                },
                "strategy": {
                    "rung": row["strategy"]["rung"].as_str().unwrap_or("resident"),
                    "engagedRungs": row["strategy"]
                        .get("engagedRungs")
                        .cloned()
                        .unwrap_or_else(|| json!(["resident"])),
                    "parameters": {},
                },
            },
        });
        let resolved = resolve_planned_route_with_env(&view, &request, &empty_env)
            .unwrap_or_else(|err| panic!("failed to resolve {key}: {err}"));
        let gen_req = match &resolved.request {
            Some(SynthesizedRequest::Generation(req)) => req,
            other => panic!("expected GenerationRequest for {key}, got {other:?}"),
        };
        let carrier = gen_req
            .scail2_animation_conditioning()
            .unwrap_or_else(|err| panic!("{key} must pass scail2_animation_conditioning(): {err}"));
        assert_eq!(gen_req.fps, Some(16), "{key}");
        assert_eq!(carrier.driving_frames.len(), 77, "{key}");
        assert_eq!(carrier.driving_masks.len(), 77, "{key}");
        for plane in [carrier.character, carrier.character_mask] {
            assert_eq!((plane.width, plane.height), (832, 480), "{key}");
            assert_eq!(plane.pixels.len(), 832 * 480 * 3, "{key}");
        }
        let ctx = resolved.build_memory_run_context(
            32_u64 * 1024 * 1024 * 1024,
            runtime_cuda::gen_core::MemoryCacheState::Cold,
            None,
        );
        assert!(ctx.has_reference, "{key}");
        assert_eq!(ctx.geometry.reference_count, 1, "{key}");
    }
}
