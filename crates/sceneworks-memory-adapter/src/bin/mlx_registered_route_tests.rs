//! Weights-free contract tests proving `memory-mlx-adapter` drives every registered route in
//! `runtime_macos::catalog()` generically through `RouteRecord` / `ProviderRegistry` /
//! `sceneworks_core::registry` with zero per-family dispatch arms (`SW-7068`).

use super::*;
use runtime_macos::gen_core::{LoadShape, Modality, OffloadPolicy, Quant};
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
            "probe": "synthetic unit test",
            "memoryBytes": 128_u64 * 1024 * 1024 * 1024,
        },
        "planned": {
            "backend": "mlx",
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

#[test]
fn packed_h3_calibration_binds_shared_upstream_and_exact_tier_components() {
    let catalog = build_catalog().unwrap();
    crate::adapter_test_support::assert_packed_h3_sources(&catalog_ref(&catalog));
}

#[test]
fn klein_preflight_does_not_mistake_registry_behavior_for_artifact_calibration() {
    let plan_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../config/memory-calibration-plan.json");
    let plan: Value = serde_json::from_str(&std::fs::read_to_string(plan_path).unwrap()).unwrap();
    let catalog = build_catalog().unwrap();
    let view = catalog_ref(&catalog);
    for model in ["flux2_klein_9b", "flux2_klein_9b_kv"] {
        for tier in ["bf16", "q4", "q8"] {
            let key = format!("{model}:{tier}:mlx:optimized");
            let row = &plan["anchors"][&key];
            let request = json!({
                "action": "validate_plan",
                "planned": {
                    "backend": "mlx", "loadShape": row["loadShape"],
                    "fixture": row["fixture"], "calibrationFingerprint": row["calibrationFingerprint"],
                    "target": { "modelId": model, "tier": tier, "provider": row["provider"],
                        "mode": row["mode"], "overlay": row["overlay"], "geometry": row["geometry"] },
                    "strategy": row["strategy"],
                },
            });
            let resolved = resolve_planned_route_with_env(&view, &request, &empty_env).unwrap();
            assert_eq!(
                resolved.load_spec.precision,
                gen_core::Precision::Bf16,
                "{key}"
            );
            assert_eq!(resolved.load_spec.quantize, None, "{key}");
            assert_eq!(
                resolved.selection.tier.quant,
                match tier {
                    "q4" => Some(Quant::Q4),
                    "q8" => Some(Quant::Q8),
                    _ => None,
                },
                "{key}"
            );
            assert!(
                resolved
                    .memory_contract
                    .as_ref()
                    .unwrap()
                    .calibration
                    .is_none(),
                "{key}"
            );
            let validated = validate_registered_plan_with_env(&view, &request, &empty_env, None)
                .unwrap_or_else(|error| panic!("{key}: {error}"));
            assert_eq!(validated["valid"], true, "{key}");
        }
    }
}

#[test]
fn sana_calibration_fingerprints_follow_the_native_offload_policy() {
    use runtime_macos::memory_helpers::sana::memory_strategy::production_calibration_fingerprint;

    let plan_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../config/memory-calibration-plan.json");
    let plan: Value = serde_json::from_str(&std::fs::read_to_string(plan_path).unwrap()).unwrap();
    let catalog = build_catalog().unwrap();
    let view = catalog_ref(&catalog);
    for model in ["sana_1600m", "sana_sprint_1600m"] {
        for tier in ["bf16", "q4", "q8"] {
            for (suffix, policy) in [
                ("", OffloadPolicy::Resident),
                (":optimized", OffloadPolicy::Sequential),
            ] {
                let key = format!("{model}:{tier}:mlx{suffix}");
                let row = &plan["anchors"][&key];
                let strategy = if row["strategy"].is_null() {
                    json!({ "rung": "resident", "engagedRungs": ["resident"], "parameters": {} })
                } else {
                    row["strategy"].clone()
                };
                let request = json!({
                    "action":"validate_plan",
                    "planned":{
                        "backend":"mlx", "loadShape":row["loadShape"], "fixture":row["fixture"],
                        "calibrationFingerprint":row["calibrationFingerprint"],
                        "target":{"modelId":model,"tier":tier,"provider":row["provider"],
                            "mode":row["mode"],"overlay":row["overlay"],"geometry":row["geometry"]},
                        "strategy":strategy,
                    },
                });
                let resolved = resolve_planned_route_with_env(&view, &request, &empty_env).unwrap();
                assert_eq!(resolved.load_spec.offload_policy, policy, "{key}");
                // Resolve the actual selected tier explicitly for this weights-free witness; the
                // installed native contract additionally proves the packed artifact's bit width.
                let mut spec = resolved.load_spec.clone();
                spec.quantize = resolved.selection.tier.quant;
                assert_eq!(
                    production_calibration_fingerprint(resolved.dispatch.route_id(), &spec)
                        .as_deref(),
                    row["calibrationFingerprint"].as_str(),
                    "{key}"
                );
                assert_eq!(
                    validate_registered_plan_with_env(&view, &request, &empty_env, None).unwrap()
                        ["valid"],
                    true,
                    "{key}"
                );
            }
        }
    }
}

#[test]
fn ltx23_calibration_requests_pass_native_prepared_request_validation() {
    let plan: Value = serde_json::from_str(include_str!(
        "../../../../config/memory-calibration-plan.json"
    ))
    .unwrap();
    let catalog = build_catalog().unwrap();
    let view = catalog_ref(&catalog);
    for tier in ["bf16", "q4", "q8"] {
        let key = format!("ltx_2_3:{tier}:mlx:optimized");
        let row = &plan["anchors"][&key];
        let mut request = json!({
            "action": "validate_plan",
            "planned": {
                "backend": "mlx", "loadShape": row["loadShape"],
                "fixture": row["fixture"], "calibrationFingerprint": row["calibrationFingerprint"],
                "target": { "modelId": "ltx_2_3", "tier": tier, "provider": row["provider"],
                    "mode": row["mode"], "overlay": row["overlay"], "geometry": row["geometry"] },
                "strategy": row["strategy"],
            },
        });
        for (overlay, expected_mode) in [
            ("none", None),
            ("provider_video_mode:no_audio", Some("no_audio")),
        ] {
            request["planned"]["target"]["overlay"] = json!(overlay);
            let resolved = resolve_planned_route_with_env(&view, &request, &empty_env).unwrap();
            let Some(SynthesizedRequest::Generation(generation)) = &resolved.request else {
                panic!("{key}: expected a generation request");
            };
            let mut generation = (**generation).clone();
            assert_eq!(generation.video_mode.as_deref(), expected_mode, "{key}");
            assert!(generation.conditioning.is_empty(), "{key}");
            assert_eq!(generation.fps, Some(30), "{key}");
            assert_eq!(generation.frames, Some(121), "{key}");
            // The registered weights-free execution scope runs the native request
            // validator without opening an actual model or allocating device memory.
            let mut spec = resolved.load_spec.clone();
            spec.quantize = resolved.selection.tier.quant;
            let contract = resolved
                .route_record
                .unwrap()
                .weights_free_memory_contract(&spec)
                .unwrap();
            let mut context = resolved.build_memory_run_context(
                128_u64 * 1024 * 1024 * 1024,
                gen_core::MemoryCacheState::Cold,
                Some(&contract),
            );
            context.calibration_fingerprint =
                contract.calibration.as_ref().unwrap().fingerprint.clone();
            let registration = view.media.memory_execution_registration("ltx_2_3").unwrap();
            let mut handle = (registration.prepare_execution)(&spec, &contract, &context)
                .unwrap_or_else(|error| panic!("{key}: prepare: {error}"))
                .expect("optimized LTX request has an execution scope");
            let mut invalid = generation.clone();
            invalid.video_mode = Some("text_to_video".into());
            assert!(handle.apply_to_request(&mut invalid).is_err(), "{key}");
            handle
                .apply_to_request(&mut generation)
                .unwrap_or_else(|error| panic!("{key}: apply: {error}"));
        }
        request["planned"]["target"]["overlay"] = json!("provider_video_mode:text_to_video");
        assert!(resolve_planned_route_with_env(&view, &request, &empty_env)
            .unwrap_err()
            .contains("unsupported LTX provider video mode"));
        request["planned"]["target"]["overlay"] = json!("none");
        request["planned"]["target"]["mode"] = json!("image_to_video");
        let resolved = resolve_planned_route_with_env(&view, &request, &empty_env).unwrap();
        let Some(SynthesizedRequest::Generation(generation)) = resolved.request else {
            panic!("{key}: expected a generation request");
        };
        assert!(generation.video_mode.is_none(), "{key}");
        assert!(matches!(
            generation.conditioning.as_slice(),
            [gen_core::Conditioning::Reference { .. }]
        ));
    }

    let row = &plan["anchors"]["wan_2_2:bf16:mlx:optimized"];
    let request = json!({
        "action": "validate_plan",
        "planned": {
            "backend": "mlx", "loadShape": row["loadShape"],
            "fixture": row["fixture"], "calibrationFingerprint": row["calibrationFingerprint"],
            "target": { "modelId": "wan_2_2", "tier": "bf16", "provider": row["provider"],
                "mode": row["mode"], "overlay": row["overlay"], "geometry": row["geometry"] },
            "strategy": row["strategy"],
        },
    });
    let resolved = resolve_planned_route_with_env(&view, &request, &empty_env).unwrap();
    let Some(SynthesizedRequest::Generation(generation)) = resolved.request else {
        panic!("Wan must synthesize a native generation request");
    };
    assert_eq!(generation.video_mode.as_deref(), Some("text_to_video"));
}

#[test]
fn production_default_and_downstream_contracts_validate_actual_plans() {
    let plan_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../config/memory-calibration-plan.json");
    let plan: Value = serde_json::from_str(&std::fs::read_to_string(plan_path).unwrap()).unwrap();
    let catalog = build_catalog().unwrap();
    let view = catalog_ref(&catalog);
    for key in [
        "ltx_2_5:bf16:mlx:dev:diffvae:optimized",
        "iris_3b_depth:bf16:mlx:optimized",
        "iris_3b_restore:bf16:mlx:optimized",
    ] {
        let row = &plan["anchors"][key];
        let model = key.split(':').next().unwrap();
        let mut request = json!({
            "action": "validate_plan",
            "planned": {
                "backend": "mlx", "loadShape": row["loadShape"], "fixture": row["fixture"],
                "calibrationFingerprint": row["calibrationFingerprint"],
                "target": { "modelId": model, "tier": "bf16", "provider": row["provider"],
                    "mode": row["mode"], "overlay": row["overlay"], "geometry": row["geometry"] },
                "strategy": row["strategy"],
            },
        });
        if model == "ltx_2_5" {
            request["weightsRoot"] = json!("/nonexistent/dev/bf16");
            request["planned"]["target"]["transformerVariant"] = row["transformerVariant"].clone();
            request["planned"]["target"]["decoder"] = row["decoder"].clone();
        }
        let resolved = resolve_planned_route_with_env(&view, &request, &empty_env).unwrap();
        let contract = resolved.memory_contract.as_ref().unwrap();
        assert_eq!(
            validate_registered_plan_with_env(&view, &request, &empty_env, None).unwrap()["valid"],
            true,
            "{key}"
        );
        if model == "ltx_2_5" {
            let Some(SynthesizedRequest::Generation(generation)) = &resolved.request else {
                panic!("{key}: expected a generation request");
            };
            assert!(generation.video_mode.is_none());
            assert_eq!(
                contract.calibration.as_ref().unwrap().fingerprint,
                row["calibrationFingerprint"].as_str().unwrap()
            );
            request["planned"]["calibrationFingerprint"] = json!("stale-fingerprint");
            assert!(validate_registered_plan_with_env(&view, &request, &empty_env, None).is_err());
        } else {
            let memory = contract.generation_memory(&resolved.selection).unwrap();
            assert!(memory.chunk_attention && memory.stream_transformer_blocks);
            assert!(!memory.stage_residency && !memory.tile_vae_decode);
            // The composed utility publishes the native admission surface used by the generic
            // capture runner, without needing a model-specific adapter hook.
            let registration = view
                .media
                .memory_strategy_registrations()
                .find(|registration| registration.provider_id == model)
                .expect("registered downstream admission");
            let context = resolved.build_memory_run_context(
                64_u64 * 1024 * 1024 * 1024,
                runtime_macos::gen_core::MemoryCacheState::Cold,
                Some(contract),
            );
            assert!(
                matches!(
                    (registration.safety_check)(&resolved.load_spec, contract, &context),
                    runtime_macos::gen_core::MemorySafetyDecision::Accept
                ),
                "{key}"
            );
            let mut unknown = context;
            unknown.budget.total_bytes = 0;
            assert!(
                matches!(
                    (registration.safety_check)(&resolved.load_spec, contract, &unknown),
                    runtime_macos::gen_core::MemorySafetyDecision::Reject { .. }
                ),
                "{key}"
            );
        }
    }
}

#[test]
fn every_registered_mlx_catalog_route_resolves_generically_without_family_arms() {
    let catalog = build_catalog().expect("build live runtime_macos catalog");
    let view = catalog_ref(&catalog);
    let summaries = view.registered_route_summaries();
    assert!(
        summaries.len() >= 20,
        "expected a full runtime_macos catalog, found {} routes",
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
                    "registered MLX route {:?} ({}/{}) failed generic resolution: {err}",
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

    assert!(saw_image, "MLX catalog must cover image routes");
    assert!(saw_video, "MLX catalog must cover video routes");
    assert!(saw_audio, "MLX catalog must cover audio routes");
    assert!(saw_transform, "MLX catalog must cover transform routes");
    assert!(
        saw_feature_route,
        "MLX catalog must cover conditioned feature sub-routes"
    );
}

#[test]
fn resolved_routes_carry_builtin_spec_and_verbatim_evidence_keys() {
    let catalog = build_catalog().expect("build live runtime_macos catalog");
    let view = catalog_ref(&catalog);
    let req = synthetic_plan_request(
        "krea_2_turbo",
        "krea_2_turbo",
        "q4",
        "text_to_image",
        "none",
        768,
        768,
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

    // Resident-only routes (e.g. sensenova_u1_8b, which does not support sequential offload) must
    // never be forced to OffloadPolicy::Sequential and must always carry resolved_route.
    if view.route_record("sensenova_u1_8b").is_some() {
        let resident_req = synthetic_plan_request(
            "sensenova_u1_8b",
            "sensenova_u1_8b",
            "bf16",
            "text_to_image",
            "none",
            1024,
            1024,
            1,
            "staged_residency",
            "eager_materialization",
            "unit-test-fingerprint-v1",
        );
        let resident_plan =
            resolve_planned_route_with_env(&view, &resident_req, &empty_env).unwrap();
        assert_eq!(
            resident_plan.load_spec.resolved_route.as_deref(),
            Some("sensenova_u1_8b")
        );
        assert_eq!(
            resident_plan.load_spec.offload_policy,
            OffloadPolicy::Resident,
            "resident-only sensenova_u1_8b must remain OffloadPolicy::Resident"
        );
    }
}

#[test]
fn probe_emits_hardware_and_typed_registered_routes() {
    struct FakeProbeHooks;
    impl BackendAdapterHooks for FakeProbeHooks {
        fn backend_name(&self) -> &'static str {
            "mlx"
        }
        fn adapter_name(&self) -> &'static str {
            "memory-mlx-adapter"
        }
        fn probe_hardware(&self) -> Result<Value, String> {
            Ok(json!({
                "hardware": {
                    "probe": "synthetic probe",
                    "memoryBytes": 128_u64 * 1024 * 1024 * 1024,
                    "model": "Mac16,5",
                    "chip": "Apple M4 Max",
                    "osVersion": "26.0",
                    "metalDevice": "Apple M4 Max",
                    "mlxMemoryLimitBytes": 96_u64 * 1024 * 1024 * 1024,
                    "wiredLimitBytes": 64_u64 * 1024 * 1024 * 1024,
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

    let catalog = build_catalog().expect("build live runtime_macos catalog");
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
fn preflight_gated_fragment_matches_memory_calibration_schema_properties() {
    let closures = packaged_anchor_loader_closures().unwrap();
    let hooks = MlxAdapterHooks {
        store: None,
        closures: &closures,
        watchdog: None,
    };
    let catalog = build_catalog().unwrap();
    let view = catalog_ref(&catalog);
    // Pick a registered image generator with a memory contract and use its actual weights-free
    // calibration fingerprint so we reach the missingWeights preflight fragment.
    let probe_req = synthetic_plan_request(
        "krea_2_turbo",
        "krea_2_turbo",
        "q4",
        "text_to_image",
        "none",
        768,
        768,
        1,
        "resident",
        "eager_materialization",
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
        768,
        768,
        1,
        "resident",
        "eager_materialization",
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

    // Mismatched fingerprint also returns a clean gated fragment with contractFingerprintMismatch.
    if plan
        .memory_contract
        .as_ref()
        .and_then(|c| c.calibration.as_ref())
        .is_some()
    {
        let mismatched = run_registered_route_with_env(&hooks, &view, &probe_req, &empty_env)
            .expect("fingerprint mismatch returns gated fragment");
        assert_eq!(mismatched["status"], "gated");
        assert_eq!(
            mismatched["diagnostics"]["measurements"][0]["name"],
            "contractFingerprintMismatch"
        );
    }
}

#[test]
fn refusals_reject_unknown_routes_bad_tiers_and_non_still_image_geometry() {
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
    assert!(
        err.contains("nonexistent_provider"),
        "unknown route refusal must name the provider: {err}"
    );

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
    assert!(
        err.contains("geometry.frames == 1"),
        "image route must refuse multi-frame geometry: {err}"
    );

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
fn assess_batch_evaluates_registered_route_load_shapes_generically() {
    let catalog = build_catalog().unwrap();
    let view = catalog_ref(&catalog);
    let item = synthetic_plan_request(
        "z_image_turbo",
        "z_image_turbo",
        "q4",
        "text_to_image",
        "none",
        1024,
        1024,
        1,
        "resident",
        "eager_materialization",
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
fn mlx_runtime_helpers_preserve_wired_limit_and_watchdog_semantics() {
    assert_eq!(
        resolve_wired_limit(Some("123"), Some("456"), Some("789"), 999).unwrap(),
        WiredLimit {
            bytes: 123,
            source: "SCENEWORKS_MLX_WIRED_LIMIT_BYTES",
        }
    );
    let watched_request = json!({
        "action": "canary",
        "planned": {
            "_watchdog": { "maxFootprintBytes": 1024 }
        }
    });
    let err = acquire_watchdog_attestation_from_path(&watched_request, None)
        .err()
        .expect("missing socket must fail closed");
    assert!(err.contains("SCENEWORKS_MEMORY_WATCHDOG_SOCKET"), "{err}");
    assert!(acquire_watchdog_attestation_from_path(
        &json!({ "action": "run", "planned": {} }),
        None
    )
    .unwrap()
    .is_none());
}

#[test]
fn watchdog_socket_guard_completes_hello_ack_go_and_holds_lease_open_during_execution() {
    use std::io::{BufRead, BufReader, ErrorKind, Write};
    use std::os::unix::net::UnixListener;
    use std::sync::mpsc;

    let temp_dir = tempfile::Builder::new()
        .prefix("sw-wd-")
        .tempdir_in("/tmp")
        .expect("create short /tmp dir for Unix socket");
    let sock_path = temp_dir.path().join("watchdog.sock");
    let listener = UnixListener::bind(&sock_path).expect("bind watchdog UnixListener");
    let nonce = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
    let (mid_exec_tx, mid_exec_rx) = mpsc::channel::<()>();
    let (still_open_tx, still_open_rx) = mpsc::channel::<bool>();

    let server = std::thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept client");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        stream
            .set_write_timeout(Some(Duration::from_secs(5)))
            .expect("set write timeout");
        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
        let mut writer = stream;

        let hello = json!({
            "protocol": "sceneworks-memory-watchdog-v1",
            "nonce": nonce,
            "maxFootprintBytes": 64_u64 * 1024 * 1024 * 1024,
            "maxRuntimeSeconds": 1800,
            "hostMemoryBytes": 128_u64 * 1024 * 1024 * 1024,
            "minInitialMemoryFreeBytes": 130_u64 * 1024 * 1024 * 1024,
            "minMemoryFreeBytes": 66_u64 * 1024 * 1024 * 1024,
            "providerPhaseProtocol": "sceneworks-provider-phase-v1",
            "providerPhaseProfile": "bounded-carrier",
            "providerPhases": ["conditioning", "denoise", "decode"],
        });
        writeln!(writer, "{hello}").expect("send hello");
        writer.flush().expect("flush hello");

        let mut ack = String::new();
        reader.read_line(&mut ack).expect("read ACK");
        assert_eq!(ack, format!("ACK {nonce}\n"));

        writeln!(writer, "GO {nonce}").expect("send GO");
        writer.flush().expect("flush GO");

        // Wait until the client signals it is mid-execution, then probe the socket to prove it
        // has NOT been closed or dropped while work is running.
        mid_exec_rx.recv().expect("receive mid-exec signal");
        writer
            .set_read_timeout(Some(Duration::from_millis(80)))
            .expect("short read timeout");
        let mut probe = [0_u8; 1];
        let still_open = matches!(
            writer.read(&mut probe),
            Err(err) if matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut)
        );
        still_open_tx.send(still_open).expect("send still_open");
        writer
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("restore read timeout");

        for (seq, phase) in [(1, "conditioning"), (2, "denoise"), (3, "decode")] {
            let mut phase_line = String::new();
            reader.read_line(&mut phase_line).expect("read PHASE");
            assert_eq!(phase_line, format!("PHASE {nonce} {seq} {phase}\n"));
            writeln!(writer, "PHASE_ACK {nonce} {seq} {phase}").expect("send PHASE_ACK");
            writer.flush().expect("flush PHASE_ACK");
        }

        let mut done = String::new();
        reader.read_line(&mut done).expect("read DONE");
        assert_eq!(done, format!("DONE {nonce}\n"));
        writeln!(writer, "BYE {nonce}").expect("send BYE");
        writer.flush().expect("flush BYE");
    });

    let request = json!({
        "action": "bounded_carrier_proof",
        "planned": { "_watchdog": { "maxFootprintBytes": 64_u64 * 1024 * 1024 * 1024 } },
    });
    let mut guard = acquire_watchdog_attestation_from_path(&request, sock_path.to_str())
        .expect("handshake succeeds")
        .expect("guard returned");

    // Nonce must never leak into serialized attestation metadata; required must be attested.
    assert_eq!(guard.attestation()["required"], true);
    assert_eq!(
        guard.attestation()["protocol"],
        "sceneworks-memory-watchdog-v1"
    );
    assert!(guard.attestation().get("nonce").is_none());

    // Simulate execution while guard is held alive, then emit each declared phase at its
    // execution boundary BEFORE calling `complete()`.
    mid_exec_tx.send(()).expect("signal mid-exec");
    assert!(
        still_open_rx.recv().expect("receive still_open"),
        "watchdog socket must stay open throughout execution"
    );
    for phase in ["conditioning", "denoise", "decode"] {
        guard
            .mark_phase(phase)
            .expect("mark declared phase at execution boundary");
    }

    guard.complete().expect("complete handshake cleanly");
    server.join().expect("server thread completes cleanly");

    // Verify `complete()` refuses to replay un-emitted declared phases.
    let unemitted_sock_path = temp_dir.path().join("unemitted.sock");
    let unemitted_listener =
        UnixListener::bind(&unemitted_sock_path).expect("bind unemitted listener");
    let unemitted_server = std::thread::spawn(move || {
        let (mut stream, _) = unemitted_listener.accept().expect("accept");
        writeln!(
            stream,
            "{}",
            json!({
                "protocol": "sceneworks-memory-watchdog-v1",
                "nonce": nonce,
                "providerPhases": ["common_load", "primary_conditioning"],
            })
        )
        .expect("send hello");
        let mut reader = BufReader::new(stream.try_clone().expect("clone"));
        let mut ack = String::new();
        reader.read_line(&mut ack).expect("read ACK");
        writeln!(stream, "GO {nonce}").expect("send GO");
        let _ = stream.flush();
    });
    let unemitted_guard =
        acquire_watchdog_attestation_from_path(&request, unemitted_sock_path.to_str())
            .expect("handshake succeeds")
            .expect("guard returned");
    let err = unemitted_guard
        .complete()
        .expect_err("complete() must refuse when declared phases were not emitted at boundaries");
    assert!(
        err.contains("before all declared provider phases were emitted"),
        "{err}"
    );
    unemitted_server.join().expect("unemitted server joins");

    // Verify malformed GO line fails closed.
    let bad_sock_path = temp_dir.path().join("bad-go.sock");
    let bad_listener = UnixListener::bind(&bad_sock_path).expect("bind bad listener");
    let bad_server = std::thread::spawn(move || {
        let (mut stream, _) = bad_listener.accept().expect("accept");
        writeln!(
            stream,
            "{}",
            json!({ "protocol": "sceneworks-memory-watchdog-v1", "nonce": nonce })
        )
        .expect("send hello");
        let mut reader = BufReader::new(stream.try_clone().expect("clone"));
        let mut ack = String::new();
        reader.read_line(&mut ack).expect("read ACK");
        writeln!(stream, "GO wrong-nonce").expect("send bad GO");
    });
    let err = acquire_watchdog_attestation_from_path(&request, bad_sock_path.to_str())
        .err()
        .expect("wrong GO nonce must fail closed");
    assert!(err.contains("did not release allocation work"), "{err}");
    bad_server.join().expect("bad server joins");
}

#[test]
fn watched_route_envelopes_satisfy_all_five_canary_and_campaign_contracts() {
    let watchdog = Some(json!({
        "required": true,
        "protocol": "sceneworks-memory-watchdog-v1",
        "maxFootprintBytes": 64_u64 * 1024 * 1024 * 1024,
        "maxRuntimeSeconds": 1800,
        "hostMemoryBytes": 128_u64 * 1024 * 1024 * 1024,
        "minInitialMemoryFreeBytes": 130_u64 * 1024 * 1024 * 1024,
        "minMemoryFreeBytes": 66_u64 * 1024 * 1024 * 1024,
        "providerPhaseProtocol": "sceneworks-provider-phase-v1",
        "providerPhaseProfile": "bounded-carrier",
        "providerPhases": ["conditioning", "denoise", "decode"],
    }));
    let mlx_limits = Some(json!({
        "memoryLimitBytes": 64_u64 * 1024 * 1024 * 1024,
        "wiredLimitBytes": 42_u64 * 1024 * 1024 * 1024,
    }));
    let cleanup = WatchedCleanupTelemetry {
        pre_provider_active_bytes: 1024,
        pre_provider_cache_bytes: 0,
        post_cleanup_active_bytes: 13_312,
        post_cleanup_cache_bytes: 0,
    };

    let base_fragment = |frames: u64, fps: u64, audio_present: bool| -> Value {
        json!({
            "status": "runtime_complete",
            "loadShape": "eager_materialization",
            "artifact": {
                "repository": "SceneWorks/ltx-2.3-mlx",
                "resolvedRevision": "01df27d308466533aa09d251e3aebdcc627d07eb",
                "variant": "q4",
            },
            "strategy": {
                "rung": "bounded_decode",
                "engagedRungs": ["resident", "staged_residency", "bounded_decode"],
                "parameters": { "decodeTileEdge": 192, "decodeOverlap": 64 },
            },
            "observedMemory": {
                "conditioning": { "activeBytes": 10_000, "allocatorBytes": 12_000, "reclaimableBytes": 2_000 },
                "denoise": { "activeBytes": 25_000, "allocatorBytes": 28_000, "reclaimableBytes": 3_000 },
                "decode": { "activeBytes": 18_000, "allocatorBytes": 20_000, "reclaimableBytes": 2_000 },
                "overall": { "activeBytes": 25_000, "allocatorBytes": 28_000, "reclaimableBytes": 3_000 },
            },
            "retainedOutput": {
                "frames": frames,
                "fps": fps,
                "audio": if audio_present {
                    json!({ "present": true, "samples": 96_000, "sampleRate": 24_000, "channels": 2 })
                } else {
                    json!({ "present": false, "samples": 0, "sampleRate": 0, "channels": 0 })
                },
                "frameTimelineSeconds": if (frames - 1).is_multiple_of(fps) { json!((frames - 1) / fps) } else { json!((frames - 1) as f64 / fps as f64) },
                "firstFrameNondegenerate": true,
            },
        })
    };

    // 1. canary
    let canary_req = json!({
        "action": "canary",
        "planned": {
            "calibrationFingerprint": "fp-ltx-v1",
            "fixture": "ltx-2-3-mlx-q4-256x256-f9-fps24-seed1234-safety-canary",
            "target": { "provider": "ltx_2_3", "tier": "q4", "geometry": { "width": 256, "height": 256, "batch": 1, "frames": 9 } },
            "strategy": { "rung": "bounded_decode", "engagedRungs": ["resident", "staged_residency", "bounded_decode"], "parameters": { "decodeTileEdge": 192, "decodeOverlap": 64 } },
            "_canary": { "identity": "sc-19741-safety", "videoMode": "no_audio", "fps": 24, "seed": 1234 },
            "_artifact": {
                "repository": "SceneWorks/ltx-2.3-mlx",
                "revision": "01df27d308466533aa09d251e3aebdcc627d07eb",
                "numericTierInventory": { "files": 11, "bytes": 20_467_690_460_u64, "sha256": "4e811932e87bb258f642ada790525e36ef2a55959c520e755f1807caf6fa225a" },
                "textEncoderInventory": { "files": 17, "bytes": 26_427_894_918_u64, "sha256": "abde2d155aa8991747cc2999d40688d29a50261c080c0d51fac20357653928d7" },
            },
        },
    });
    let canary = assemble_watched_route_envelope(
        "canary",
        &canary_req,
        base_fragment(9, 24, false),
        watchdog.clone(),
        mlx_limits.clone(),
        cleanup,
    )
    .expect("canary envelope");
    assert_eq!(canary["status"], "diagnostic_canary_complete");
    assert_eq!(canary["diagnosticOnly"], true);
    assert_eq!(canary["promotable"], false);
    assert_eq!(canary["ingestible"], false);
    assert_eq!(canary["canaryIdentity"], "sc-19741-safety");
    assert_eq!(canary["strategy"]["spatialDecodeTiles"], 4);
    assert_eq!(canary["target"]["videoMode"], "no_audio");
    assert_eq!(canary["target"]["audio"], false);
    assert_eq!(canary["output"]["frames"], 9);
    assert_eq!(canary["output"]["fps"], 24);
    assert_eq!(canary["output"]["audio"]["present"], false);
    assert_eq!(canary["observedMemory"]["peakActiveBytes"], 25_000);
    assert_eq!(canary["observedMemory"]["preProviderActiveBytes"], 1024);
    assert_eq!(canary["observedMemory"]["postCleanupActiveBytes"], 13_312);

    // 2. product_envelope_canary
    let mut prod_req = canary_req.clone();
    prod_req["action"] = json!("product_envelope_canary");
    prod_req["planned"]["target"]["geometry"] =
        json!({ "width": 768, "height": 512, "batch": 1, "frames": 97 });
    prod_req["planned"]["_canary"] = json!({
        "identity": "sc-20169-product-envelope",
        "videoMode": "default_av",
        "fps": 24,
        "seed": 1234,
    });
    let prod = assemble_watched_route_envelope(
        "product_envelope_canary",
        &prod_req,
        base_fragment(97, 24, true),
        watchdog.clone(),
        mlx_limits.clone(),
        cleanup,
    )
    .expect("product_envelope_canary envelope");
    assert_eq!(
        prod["status"],
        "diagnostic_product_envelope_canary_complete"
    );
    assert_eq!(prod["canaryIdentity"], "sc-20169-product-envelope");
    assert_eq!(prod["strategy"]["spatialDecodeTiles"], 24);
    assert_eq!(prod["output"]["frameTimelineSeconds"], 4);
    assert_eq!(prod["output"]["audio"]["present"], true);

    // 3. bounded_carrier_proof
    let carrier_req = json!({
        "action": "bounded_carrier_proof",
        "planned": {
            "logicalCaseId": "implan-carrier-1",
            "calibrationFingerprint": "fp-ltx-v1",
            "fixture": "ltx-2-3-mlx-q4-768x512-f121-fps30-bounded-decode-192-64-seed18946",
            "target": { "provider": "ltx_2_3", "tier": "q4", "geometry": { "width": 768, "height": 512, "batch": 1, "frames": 121 } },
            "strategy": { "rung": "bounded_decode", "engagedRungs": ["resident", "staged_residency", "bounded_decode"], "parameters": { "decodeTileEdge": 192, "decodeOverlap": 64 } },
            "_boundedCarrier": {
                "identity": "sc-20254-q4-768x512-f121-fps30-bounded-192-64-non-ingestible-v1",
                "fps": 30,
                "seed": 18_946,
                "videoMode": "default_av",
                "artifact": {
                    "repository": "SceneWorks/ltx-2.3-mlx",
                    "revision": "01df27d308466533aa09d251e3aebdcc627d07eb",
                    "numericTierInventory": { "files": 11, "bytes": 20_467_690_460_u64, "sha256": "4e811932e87bb258f642ada790525e36ef2a55959c520e755f1807caf6fa225a" },
                    "textEncoderInventory": { "files": 17, "bytes": 26_427_894_918_u64, "sha256": "abde2d155aa8991747cc2999d40688d29a50261c080c0d51fac20357653928d7" },
                },
            },
        },
    });
    let carrier = assemble_watched_route_envelope(
        "bounded_carrier_proof",
        &carrier_req,
        base_fragment(121, 30, true),
        watchdog.clone(),
        mlx_limits.clone(),
        cleanup,
    )
    .expect("bounded_carrier_proof envelope");
    assert_eq!(
        carrier["recordType"],
        "sceneworks_bounded_carrier_proof_response_v1"
    );
    assert_eq!(carrier["status"], "diagnostic_bounded_carrier_complete");
    assert_eq!(carrier["story"], "sc-20254");
    assert_eq!(carrier["logicalCaseId"], "implan-carrier-1");
    assert_eq!(carrier["strategy"]["spatialDecodeTiles"], 24);
    assert_eq!(carrier["target"]["geometry"]["fps"], 30);
    assert_eq!(carrier["output"]["frames"], 121);
    assert_eq!(carrier["output"]["fps"], 30);
    assert_eq!(carrier["output"]["frameTimelineSeconds"], 4);
    assert_eq!(carrier["output"]["firstFrameNondegenerate"], true);
    assert_eq!(carrier["observedMemory"]["peakActiveBytes"], 25_000);
    assert_eq!(carrier["observedMemory"]["preProviderCacheBytes"], 0);
    assert_eq!(carrier["observedMemory"]["postCleanupCacheBytes"], 0);

    // 4. campaign_entry
    let campaign_req = json!({
        "action": "campaign_entry",
        "planned": {
            "target": { "provider": "ltx_2_3", "tier": "q4", "geometry": { "width": 768, "height": 512, "batch": 1, "frames": 121 } },
            "_campaignEntry": {
                "identity": "sc-20191-campaign-entry-v1",
                "artifact": {
                    "repository": "SceneWorks/ltx-2.3-mlx",
                    "revision": "01df27d308466533aa09d251e3aebdcc627d07eb",
                },
            },
        },
    });
    let campaign = assemble_watched_route_envelope(
        "campaign_entry",
        &campaign_req,
        base_fragment(121, 30, true),
        watchdog.clone(),
        mlx_limits.clone(),
        cleanup,
    )
    .expect("campaign_entry envelope");
    assert_eq!(campaign["status"], "runtime_complete");
    assert!(campaign.get("retainedOutput").is_none());
    assert_eq!(campaign["output"]["frames"], 121);
    assert_eq!(campaign["output"]["fps"], 30);
    assert_eq!(campaign["output"]["audio"]["present"], true);
    assert_eq!(campaign["output"]["firstFrameNondegenerate"], true);
    assert_eq!(
        campaign["_campaignEntry"]["identity"],
        "sc-20191-campaign-entry-v1"
    );
    assert_eq!(
        campaign["_campaignEntry"]["inferenceRevision"],
        protocol::INFERENCE_PIN
    );
    assert_eq!(campaign["_campaignEntry"]["watchdog"]["required"], true);
    assert_eq!(
        campaign["_campaignEntry"]["mlxLimits"]["memoryLimitBytes"],
        64_u64 * 1024 * 1024 * 1024
    );
    assert_eq!(
        campaign["_campaignEntry"]["cleanup"]["preProviderActiveBytes"],
        1024
    );
    assert_eq!(
        campaign["_campaignEntry"]["cleanup"]["postCleanupActiveBytes"],
        13_312
    );

    // 5. bounded_campaign_entry
    let bounded_campaign_req = json!({
        "action": "bounded_campaign_entry",
        "planned": {
            "target": { "provider": "ltx_2_3", "tier": "q4", "geometry": { "width": 768, "height": 512, "batch": 1, "frames": 121 } },
            "_boundedCampaignEntry": {
                "identity": "sc-20318-q4-768x512-f121-fps30-bounded-192-64-authoritative-v1",
                "fps": 30,
                "seed": 18_946,
                "videoMode": "default_av",
                "spatialDecodeTiles": 24,
                "artifact": {
                    "repository": "SceneWorks/ltx-2.3-mlx",
                    "revision": "01df27d308466533aa09d251e3aebdcc627d07eb",
                },
            },
        },
    });
    let bounded_campaign = assemble_watched_route_envelope(
        "bounded_campaign_entry",
        &bounded_campaign_req,
        base_fragment(121, 30, true),
        watchdog,
        mlx_limits,
        cleanup,
    )
    .expect("bounded_campaign_entry envelope");
    assert_eq!(bounded_campaign["status"], "runtime_complete");
    assert_eq!(bounded_campaign["output"]["frames"], 121);
    assert_eq!(bounded_campaign["output"]["audio"]["channels"], 2);
    assert_eq!(
        bounded_campaign["_boundedCampaignEntry"]["identity"],
        "sc-20318-q4-768x512-f121-fps30-bounded-192-64-authoritative-v1"
    );
    assert_eq!(
        bounded_campaign["_boundedCampaignEntry"]["watchdog"]["providerPhaseProfile"],
        "bounded-carrier"
    );
    assert_eq!(
        bounded_campaign["_boundedCampaignEntry"]["mlxLimits"]["wiredLimitBytes"],
        42_u64 * 1024 * 1024 * 1024
    );
    assert_eq!(
        bounded_campaign["_boundedCampaignEntry"]["cleanup"]["postCleanupCacheBytes"],
        0
    );

    // Non-runtime_complete fragment fails closed across watched actions.
    let gated = json!({ "status": "gated" });
    let err = assemble_watched_route_envelope("canary", &canary_req, gated, None, None, cleanup)
        .unwrap_err();
    assert!(
        err.contains("runtime_complete") && err.contains("gated"),
        "{err}"
    );
}

#[test]
fn pulid_flux_dev_plan_row_synthesizes_reference_conditioning_and_context_on_live_mlx_catalog() {
    let plan_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../config/memory-calibration-plan.json");
    let plan_json: Value =
        serde_json::from_str(&std::fs::read_to_string(&plan_path).unwrap()).unwrap();
    let row = &plan_json["anchors"]["pulid_flux_dev:q4:mlx"];
    let catalog = build_catalog().expect("build live runtime_macos catalog");
    let view = catalog_ref(&catalog);
    let request = json!({
        "action": "run",
        "hardware": {
            "probe": "synthetic unit test",
            "memoryBytes": 128_u64 * 1024 * 1024 * 1024,
        },
        "planned": {
            "backend": "mlx",
            "loadShape": row["loadShape"],
            "calibrationFingerprint": row["calibrationFingerprint"],
            "fixture": row["fixture"],
            "target": {
                "modelId": "pulid_flux_dev",
                "provider": row["provider"],
                "tier": "q4",
                "mode": row["mode"],
                "overlay": row["overlay"],
                "referenceCount": row["referenceCount"],
                "geometry": row["geometry"],
            },
            "strategy": {
                "rung": "resident",
                "engagedRungs": ["resident"],
                "parameters": {},
            },
        },
    });
    let resolved = resolve_planned_route_with_env(&view, &request, &empty_env).unwrap();
    let gen_req = match &resolved.request {
        Some(SynthesizedRequest::Generation(req)) => req,
        other => panic!("expected GenerationRequest for pulid_flux_dev, got {other:?}"),
    };
    assert!(
        gen_req.conditioning.iter().any(|c| matches!(
            c,
            runtime_macos::gen_core::Conditioning::Reference { image, .. }
                if image.width == 1024 && image.height == 1024
        )),
        "pulid_flux_dev character_image must attach Reference conditioning"
    );
    let contract = resolved.memory_contract.as_ref().unwrap();
    let ctx = resolved.build_memory_run_context(
        128_u64 * 1024 * 1024 * 1024,
        runtime_macos::gen_core::MemoryCacheState::Cold,
        Some(contract),
    );
    assert!(ctx.has_reference);
    assert_eq!(ctx.geometry.reference_count, 1);
    assert_eq!(ctx.mode, runtime_macos::gen_core::MemoryMode::ImageToImage);
    let registration = view
        .media
        .memory_strategy_registrations()
        .find(|registration| registration.provider_id == "pulid_flux")
        .unwrap();
    assert!(matches!(
        (registration.safety_check)(&resolved.load_spec, contract, &ctx),
        runtime_macos::gen_core::MemorySafetyDecision::Accept
    ));
    let mut wrong_mode = ctx;
    wrong_mode.mode = runtime_macos::gen_core::MemoryMode::Other("character_image".into());
    assert!(matches!(
        (registration.safety_check)(&resolved.load_spec, contract, &wrong_mode),
        runtime_macos::gen_core::MemorySafetyDecision::Reject { .. }
    ));
}

#[test]
fn scail2_animation_plan_rows_synthesize_typed_carrier_on_live_mlx_catalog() {
    let plan_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../config/memory-calibration-plan.json");
    let plan_json: Value =
        serde_json::from_str(&std::fs::read_to_string(&plan_path).unwrap()).unwrap();
    let catalog = build_catalog().expect("build live runtime_macos catalog");
    let view = catalog_ref(&catalog);

    for tier in ["bf16", "q4", "q8"] {
        let key = format!("scail2_14b:{tier}:mlx");
        let row = &plan_json["anchors"][&key];
        assert_eq!(row["provider"], "scail2_14b", "{key}");
        assert_eq!(row["mode"], "animation", "{key}");

        let request = json!({
            "action": "run",
            "hardware": {
                "probe": "synthetic unit test",
                "memoryBytes": 128_u64 * 1024 * 1024 * 1024,
            },
            "planned": {
                "backend": "mlx",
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
                    "rung": "resident",
                    "engagedRungs": ["resident"],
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
            128_u64 * 1024 * 1024 * 1024,
            runtime_macos::gen_core::MemoryCacheState::Cold,
            None,
        );
        assert!(ctx.has_reference, "{key}");
        assert_eq!(ctx.geometry.reference_count, 1, "{key}");
    }
}

#[test]
fn watchdog_emits_provider_phases_at_real_boundaries_even_when_render_is_interrupted() {
    use runtime_macos::gen_core::{
        Capabilities, GenerationOutput, GenerationRequest, Generator, LoadSpec,
        MemoryBackendRealization, MemoryCalibrationIdentity, MemoryProviderContract,
        MemoryRunContext, MemorySafetyDecision, ModelDescriptor, ProviderRegistryBuilder,
        RouteBindings, RouteDefaults, RouteRecord, RouteStructure, SeedAndBatchSemantics,
    };
    use std::io::{BufRead, BufReader};
    use std::os::unix::net::UnixListener;
    use std::sync::{Arc, Mutex};

    let temp_dir = tempfile::Builder::new()
        .prefix("sw-f355-watchdog-interrupted-")
        .tempdir()
        .expect("create temp dir");
    let weights_dir = temp_dir.path().join("weights");
    std::fs::create_dir_all(&weights_dir).unwrap();

    let nonce = "f0e1d2c3b4a5968778695a4b3c2d1e0ff0e1d2c3b4a5968778695a4b3c2d1e0f";
    let expected_phases = [
        "common_load",
        "primary_conditioning",
        "primary_denoise",
        "primary_decode",
        "cleanup",
    ];

    let spawn_watchdog = |sock_path: std::path::PathBuf| {
        let listener = UnixListener::bind(&sock_path).expect("bind watchdog socket");
        let events = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorded = Arc::clone(&events);
        let handle = std::thread::spawn(move || {
            let (stream, _) = listener.accept().expect("accept client");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("set read timeout");
            stream
                .set_write_timeout(Some(Duration::from_secs(5)))
                .expect("set write timeout");
            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
            let mut writer = stream;
            let hello = json!({
                "protocol": "sceneworks-memory-watchdog-v1",
                "nonce": nonce,
                "providerPhaseProtocol": "sceneworks-provider-phase-v1",
                "providerPhaseProfile": "bounded-carrier",
                "providerPhases": expected_phases,
            });
            writeln!(writer, "{hello}").expect("send hello");
            writer.flush().expect("flush hello");

            let mut line = String::new();
            reader.read_line(&mut line).expect("read ACK");
            assert_eq!(line, format!("ACK {nonce}\n"));
            writeln!(writer, "GO {nonce}").expect("send GO");
            writer.flush().expect("flush GO");

            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        let trimmed = line.trim().to_owned();
                        if let Some(rest) = trimmed.strip_prefix("PHASE ") {
                            let parts: Vec<&str> = rest.split_whitespace().collect();
                            assert_eq!(parts.len(), 3, "malformed PHASE: {trimmed}");
                            assert_eq!(parts[0], nonce);
                            recorded.lock().unwrap().push(parts[2].to_owned());
                            writeln!(writer, "PHASE_ACK {} {} {}", parts[0], parts[1], parts[2])
                                .expect("write PHASE_ACK");
                            writer.flush().expect("flush PHASE_ACK");
                        } else if trimmed == format!("DONE {nonce}") {
                            recorded.lock().unwrap().push("DONE".to_owned());
                            writeln!(writer, "BYE {nonce}").expect("write BYE");
                            writer.flush().expect("flush BYE");
                            break;
                        } else {
                            panic!("unexpected watchdog client line: {trimmed:?}");
                        }
                    }
                    Err(err) => panic!("watchdog read error: {err}"),
                }
            }
        });
        (events, handle)
    };

    struct InterruptibleVideoGen {
        desc: ModelDescriptor,
        contract: MemoryProviderContract,
        fail_in_denoise: bool,
    }
    impl Generator for InterruptibleVideoGen {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.desc
        }
        fn validate(&self, _: &GenerationRequest) -> runtime_macos::gen_core::Result<()> {
            Ok(())
        }
        fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
            Some(&self.contract)
        }
        fn memory_strategy_safety_check(&self, ctx: &MemoryRunContext) -> MemorySafetyDecision {
            if ctx.budget.total_bytes == 0 || ctx.calibration_fingerprint.ends_with("-stale") {
                MemorySafetyDecision::Reject {
                    reason: "rejected".to_owned(),
                }
            } else {
                MemorySafetyDecision::Accept
            }
        }
        fn generate(
            &self,
            req: &GenerationRequest,
            progress: &mut dyn FnMut(Progress),
        ) -> runtime_macos::gen_core::Result<GenerationOutput> {
            progress(Progress::ConditioningComplete);
            progress(Progress::Step {
                current: 1,
                total: 2,
            });
            if self.fail_in_denoise {
                return Err(runtime_macos::gen_core::Error::Canceled);
            }
            progress(Progress::Decoding);
            Ok(GenerationOutput::Video {
                frames: vec![Image {
                    width: req.width,
                    height: req.height,
                    pixels: vec![16_u8; (req.width as usize) * (req.height as usize) * 3],
                }],
                fps: req.fps.unwrap_or(24),
                audio: None,
            })
        }
    }

    fn test_video_desc() -> ModelDescriptor {
        ModelDescriptor {
            id: "watched_test_video",
            family: "ltx",
            backend: "mlx",
            modality: Modality::Video,
            capabilities: Capabilities {
                min_size: 64,
                max_size: 2048,
                max_count: 1,
                ..Default::default()
            },
            encoder_contract: None,
            denoiser_output_latent_space: None,
            required_components: &[],
            control_kinds: None,
        }
    }
    fn build_test_contract() -> MemoryProviderContract {
        let mut contract = MemoryProviderContract::compatibility_default(
            "watched_test_video",
            MemoryBackendRealization::MlxMetal {
                bounded_wired_residency: true,
                lazy_or_mmap_materialization: true,
                explicit_evaluation_and_synchronization: true,
                cache_eviction: true,
            },
        );
        contract.calibration = Some(MemoryCalibrationIdentity::new(
            "watched-test-video-fp-v1",
            LoadShape::EagerMaterialization,
        ));
        contract
    }

    fn load_failing(_: &LoadSpec) -> runtime_macos::gen_core::Result<Box<dyn Generator>> {
        Ok(Box::new(InterruptibleVideoGen {
            desc: test_video_desc(),
            contract: build_test_contract(),
            fail_in_denoise: true,
        }))
    }
    fn load_succeeding(_: &LoadSpec) -> runtime_macos::gen_core::Result<Box<dyn Generator>> {
        Ok(Box::new(InterruptibleVideoGen {
            desc: test_video_desc(),
            contract: build_test_contract(),
            fail_in_denoise: false,
        }))
    }

    let make_registry = |fail_in_denoise: bool| {
        let load: fn(&LoadSpec) -> runtime_macos::gen_core::Result<Box<dyn Generator>> =
            if fail_in_denoise {
                load_failing
            } else {
                load_succeeding
            };
        let route = RouteRecord {
            route_id: "watched_test_video",
            family: "ltx",
            backend: "mlx",
            modality: Modality::Video,
            mac_only: false,
            structure: RouteStructure::default(),
            limits: runtime_macos::gen_core::ProductLimits {
                min_size: 64,
                max_size: 2048,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults {
                steps: Some(2),
                dimensions: Some((64, 64)),
                ..Default::default()
            },
            bindings: RouteBindings::generator(test_video_desc, load),
        };
        ProviderRegistryBuilder::new()
            .register_route(route)
            .build()
            .unwrap()
    };

    let req = json!({
        "action": "run",
        "hardware": {
            "probe": "synthetic unit test",
            "memoryBytes": 128_u64 * 1024 * 1024 * 1024,
        },
        "planned": {
            "backend": "mlx",
            "loadShape": "eager_materialization",
            "fixture": "watched-test-seed1-step2",
            "calibrationFingerprint": "watched-test-video-fp-v1",
            "_watchdog": { "maxFootprintBytes": 64_u64 * 1024 * 1024 * 1024 },
            "target": {
                "modelId": "watched_test_video",
                "provider": "watched_test_video",
                "tier": "q4",
                "mode": "text_to_video",
                "overlay": "none",
                "geometry": { "width": 64, "height": 64, "batch": 1, "frames": 9 },
            },
            "strategy": {
                "rung": "resident",
                "engagedRungs": ["resident"],
                "parameters": {},
            },
        },
    });
    let env = |key: &str| {
        (key == "SCENEWORKS_ADAPTER_WEIGHTS_ROOT")
            .then(|| weights_dir.to_string_lossy().into_owned())
    };
    let closures = packaged_anchor_loader_closures().unwrap();

    // Case 1: Render interrupted mid-denoise. The watchdog MUST already have received
    // `common_load`, `primary_conditioning`, and `primary_denoise` BEFORE the failure returned.
    let interrupted_sock = temp_dir.path().join("interrupted.sock");
    let (events, server) = spawn_watchdog(interrupted_sock.clone());
    let guard = acquire_watchdog_attestation_from_path(&req, interrupted_sock.to_str())
        .unwrap()
        .unwrap();
    let shared_watchdog: SharedWatchdog = Rc::new(RefCell::new(Some(guard)));
    shared_watchdog
        .borrow_mut()
        .as_mut()
        .unwrap()
        .mark_phase("common_load")
        .unwrap();
    let media = make_registry(true);
    let view = CatalogRef {
        backend: "mlx",
        platform: "macos",
        media: &media,
        audio: None,
    };
    let hooks = MlxAdapterHooks {
        store: None,
        closures: &closures,
        watchdog: Some(Rc::clone(&shared_watchdog)),
    };
    let err = run_registered_route_with_env(&hooks, &view, &req, &env)
        .expect_err("interrupted render must return an error");
    assert!(err.to_lowercase().contains("cancel"), "{err}");
    // Drop the hooks and watchdog guard without calling `complete()` (just like a crashed/aborted run).
    drop(hooks);
    drop(shared_watchdog);
    server
        .join()
        .expect("watchdog server exits on socket close");
    assert_eq!(
        *events.lock().unwrap(),
        vec!["common_load", "primary_conditioning", "primary_denoise"],
        "interrupted render must already have emitted current boundary phases before failing"
    );

    // Case 2: Successful render emits all 5 phases at real boundaries BEFORE `DONE`.
    let complete_sock = temp_dir.path().join("complete.sock");
    let (ok_events, ok_server) = spawn_watchdog(complete_sock.clone());
    let guard = acquire_watchdog_attestation_from_path(&req, complete_sock.to_str())
        .unwrap()
        .unwrap();
    let shared_watchdog: SharedWatchdog = Rc::new(RefCell::new(Some(guard)));
    shared_watchdog
        .borrow_mut()
        .as_mut()
        .unwrap()
        .mark_phase("common_load")
        .unwrap();
    let media = make_registry(false);
    let view = CatalogRef {
        backend: "mlx",
        platform: "macos",
        media: &media,
        audio: None,
    };
    let hooks = MlxAdapterHooks {
        store: None,
        closures: &closures,
        watchdog: Some(Rc::clone(&shared_watchdog)),
    };
    let fragment = run_registered_route_with_env(&hooks, &view, &req, &env).unwrap();
    assert_eq!(fragment["status"], "runtime_complete");
    shared_watchdog
        .borrow_mut()
        .as_mut()
        .unwrap()
        .mark_phase("cleanup")
        .unwrap();
    shared_watchdog
        .borrow_mut()
        .take()
        .unwrap()
        .complete()
        .unwrap();
    ok_server.join().expect("watchdog server exits cleanly");
    assert_eq!(
        *ok_events.lock().unwrap(),
        vec![
            "common_load",
            "primary_conditioning",
            "primary_denoise",
            "primary_decode",
            "cleanup",
            "DONE",
        ]
    );
}

#[test]
fn scail2_prepare_load_spec_clears_quantize_so_mlx_scail2_seals_production_receipt() {
    let closures = packaged_anchor_loader_closures().expect("packaged closures");
    let hooks = MlxAdapterHooks {
        store: None,
        closures: &closures,
        watchdog: None,
    };
    let mut spec = LoadSpec::new(runtime_macos::gen_core::WeightsSource::Dir(
        std::path::PathBuf::from("/tmp/scail2-q4"),
    ));
    spec.quantize = Some(Quant::Q4);
    hooks
        .prepare_load_spec("scail2_14b", &mut spec)
        .expect("prepare_load_spec for scail2_14b");
    assert_eq!(
        spec.quantize, None,
        "mlx-gen-scail2 determines tier from the snapshot directory and requires spec.quantize = None"
    );

    let mut unrelated = LoadSpec::new(runtime_macos::gen_core::WeightsSource::Dir(
        std::path::PathBuf::from("/tmp/wan-ti2v-5b"),
    ));
    unrelated.quantize = Some(Quant::Q4);
    hooks
        .prepare_load_spec("wan2_2_ti2v_5b", &mut unrelated)
        .expect("prepare_load_spec for unrelated route");
    assert_eq!(
        unrelated.quantize,
        Some(Quant::Q4),
        "non-SCAIL-2 routes must preserve their requested quantize setting"
    );
}
