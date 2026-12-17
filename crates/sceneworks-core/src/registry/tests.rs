use super::*;
use serde_json::json;
const PRODUCTS: &str = include_str!("../../../../config/manifests/builtin.models.jsonc");
fn product_json() -> String {
    crate::jsonc::strip_jsonc_comments(PRODUCTS)
}
const EVIDENCE: &str = include_str!("../../../../config/manifests/registry/evidence.json");
const POLICY: &str = include_str!("../../../../config/manifests/registry/route-policy.json");
const PREVIEW: &str = include_str!("../../../../config/manifests/builtin.preview-support.jsonc");
fn preview_json() -> String {
    crate::jsonc::strip_jsonc_comments(PREVIEW)
}
const MLX: &str = crate::sga_capabilities::MACOS_MLX_JSON;
const CANDLE: &str = crate::sga_capabilities::CANDLE_CUDA_JSON;

#[test]
fn every_builtin_memory_fact_is_projected_from_validated_evidence() {
    let raw: Value = serde_json::from_str(&crate::jsonc::strip_jsonc_comments(include_str!(
        "../../../../config/manifests/builtin.models.jsonc"
    )))
    .unwrap();
    assert_eq!(raw["schemaVersion"], 2);
    super::evidence::validate_evidence_document(EVIDENCE, &raw).unwrap();
    let effective = crate::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
    assert!(!raw["models"].as_array().unwrap().is_empty());
    assert_eq!(
        raw["models"].as_array().unwrap().len(),
        effective["models"].as_array().unwrap().len()
    );
    let evidence: Value = serde_json::from_str(EVIDENCE).unwrap();
    let mut mlx_count = 0;
    let mut candle_count = 0;
    for (original, projected) in raw["models"]
        .as_array()
        .unwrap()
        .iter()
        .zip(effective["models"].as_array().unwrap())
    {
        assert_eq!(original["id"], projected["id"]);
        let id = original["id"].as_str().unwrap();
        let mut once = original.clone();
        if let Some(spec) = super::builtin_model_spec(id) {
            // The trusted route projection is added before measured evidence in the
            // effective builtin manifest; it is not an author-owned manifest field.
            once["optionRouteFacts"] = spec.option_route_facts();
            if let Some(pag) = spec.pag_value() {
                once["pag"] = pag;
            }
            if let Some(nag) = spec.nag_value() {
                once["nag"] = nag;
            }
            if let Some(nag_modes) = spec.nag_modes_value() {
                once[sceneworks_options::nag::NAG_MODES_KEY] = nag_modes;
            }
            if let Some(nag_variants) = spec.nag_variants_value() {
                once[sceneworks_options::nag::NAG_VARIANTS_KEY] = nag_variants;
            }
            if let Some(lossy) = spec.lossy_attention_value() {
                once["lossyAttention"] = lossy;
            }
            if let Some(features) = spec.features_value() {
                once["features"] = features;
            }
            if let Some(feature_details) = spec.feature_details_value() {
                once["feature_details"] = feature_details;
            }
        }
        project_builtin_memory_evidence(&mut once).unwrap();
        let mut twice = once.clone();
        project_builtin_memory_evidence(&mut twice).unwrap();
        assert_eq!(once, twice, "{id}: evidence projection must be idempotent");
        if once != *projected {
            let differing: std::collections::BTreeSet<_> = once
                .as_object()
                .unwrap()
                .keys()
                .chain(projected.as_object().unwrap().keys())
                .filter(|key| once[*key] != projected[*key])
                .cloned()
                .collect();
            panic!("{id}: effective model differs from evidence projection in {differing:?}");
        }
        for backend in ["mlx", "candle"] {
            if original.get(backend).is_some() {
                if backend == "mlx" {
                    mlx_count += 1;
                } else {
                    candle_count += 1;
                }
            }
            if let Some(facts) = evidence[id].get(backend).and_then(Value::as_object) {
                for (key, value) in facts {
                    assert!(
                        original[backend].get(key).is_none(),
                        "{id}/{backend}.{key} leaked into product"
                    );
                    assert_eq!(&projected[backend][key], value);
                }
            }
        }
        for row in original["downloads"].as_array().unwrap_or(&Vec::new()) {
            if let Some(footprint) = row.get("footprint") {
                for key in ["residentMemoryBytes", "peakMemoryBytes", "measuredPixels"] {
                    assert!(
                        footprint.get(key).is_none(),
                        "{id} product download has {key}"
                    );
                }
            }
        }
    }
    assert!(
        mlx_count > 0 && candle_count > 0,
        "the projection reached no backend block (mlx {mlx_count}, candle {candle_count})"
    );
    let mut malformed = evidence.clone();
    malformed["flux_schnell"]["mlx"]["unknownMemoryKey"] = json!(1);
    assert!(super::evidence::validate_evidence_document(&malformed.to_string(), &raw).is_err());
    let mut ambiguous = evidence.clone();
    let rows = ambiguous["flux3_klein"]["downloads"]
        .as_array_mut()
        .unwrap();
    let row = rows
        .iter_mut()
        .find(|row| row.get("platforms").is_some())
        .unwrap();
    row.as_object_mut().unwrap().remove("platforms");
    assert!(super::evidence::validate_evidence_document(&ambiguous.to_string(), &raw).is_err());
}

/// SW-7032: the depth job's measured admission facts live in the evidence store, keyed verbatim
/// under `depth.admission`; the product row keeps only its declared parameters, and the effective
/// projection restores the recorded values unchanged.
#[test]
fn depth_admission_measurements_project_from_the_evidence_store() {
    let raw: Value = serde_json::from_str(&product_json()).unwrap();
    let product = raw["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == "iris_3b_depth")
        .unwrap();
    assert_eq!(
        product["depth"],
        json!({"admission": {"referenceModelPixels": 524288, "extrapolationFactor": 1.5}})
    );
    let expected = json!({"admission": {
        "measured": false,
        "referenceModelPixels": 524288,
        "extrapolationFactor": 1.5,
        "mlx": {"residentGb": 6.5, "referencePeakGb": 9.4},
        "candle": {"residentGb": 7.2, "referencePeakGb": 8.4}
    }});
    let spec = builtin_model_spec("iris_3b_depth").unwrap();
    assert_eq!(spec.project(None)["depth"], expected);
    let effective = crate::builtin_manifests::builtin_model_entry("iris_3b_depth").unwrap();
    assert_eq!(effective["depth"], expected);
    let evidence: Value = serde_json::from_str(EVIDENCE).unwrap();
    for (field, value) in [
        ("/admission/measured", json!(1)),
        ("/admission/mlx/peakGb", json!(9.4)),
        ("/admission/candle/residentGb", json!(-1.0)),
        ("/admission/referenceModelPixels", json!(524288)),
    ] {
        let mut malformed = evidence.clone();
        let mut target = &mut malformed["iris_3b_depth"]["depth"];
        for segment in field.trim_start_matches('/').split('/') {
            target = &mut target[segment];
        }
        *target = value;
        assert!(
            super::evidence::validate_evidence_document(&malformed.to_string(), &raw).is_err(),
            "{field}"
        );
    }
    let mut orphan = evidence.clone();
    orphan["flux_schnell"]["depth"] = evidence["iris_3b_depth"]["depth"].clone();
    assert!(super::evidence::validate_evidence_document(&orphan.to_string(), &raw).is_err());
}

#[test]
fn both_shipping_routes_and_the_v1_compatibility_projection_are_preserved() {
    let spec = builtin_model_spec("flux_schnell").unwrap();
    assert_eq!(spec.routes["mlx"].id, "flux1_schnell");
    assert_eq!(spec.routes["mlx"].conditioning, ["reference"]);
    assert_eq!(spec.routes["mlx"].supported_quants, ["q4", "q8"]);
    assert!(spec.routes["candle"].supported_quants.is_empty());
    assert!(spec.routes["candle"].conditioning.is_empty());
    let effective = crate::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
    let legacy = effective["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == "flux_schnell")
        .unwrap();
    assert_eq!(
        &spec.project(None),
        legacy,
        "effective readers must see the same public facts and exact calibration identities"
    );
    assert_eq!(
        crate::builtin_manifests::builtin_model_entry("flux_schnell"),
        legacy.as_object()
    );
    assert!(builtin_model_spec("flux_dev").is_some());
}

#[test]
fn author_can_override_product_choices_but_cannot_replace_native_or_evidence_authority() {
    let spec = builtin_model_spec("flux_schnell").unwrap();
    let overlay = json!({
        "name":"Family favorite","hidden":true,"ui":{"label":"Custom","pid":null,"promptGuide":{"path":"/tmp"}},
        "defaults":{"steps":8,"guidanceScale":99,"count":999,"sampler":"heun","resolution":"1024x1024"},
        "id":"alias","family":"sdxl","adapter":"external","downloads":[],"gated":true,"paths":{"model":"/tmp"},
        "limits":{"samplers":[]},"image":{"supportsGuidance":true},"mlx":{"minMemoryGb":0},"candle":{"calibrations":[]},
        "modelPath":"/tmp", "installed":true,"catalogScope":"user"
    });
    let mut expected = spec.project(None);
    expected["name"] = json!("Family favorite");
    expected["hidden"] = json!(true);
    expected["ui"]["label"] = json!("Custom");
    expected["defaults"]["steps"] = json!(8);
    expected["defaults"]["sampler"] = json!("heun");
    assert_eq!(spec.project(Some(&overlay)), expected);
}

#[test]
fn descriptor_contents_change_the_spec_while_provenance_does_not() {
    let mut mlx: Value = serde_json::from_str(MLX).unwrap();
    let build = |mlx: &Value| {
        assemble::assemble(
            &product_json(),
            EVIDENCE,
            POLICY,
            &preview_json(),
            &[("mlx", &mlx.to_string()), ("candle", CANDLE)],
        )
        .unwrap()
    };
    let before = build(&mlx);
    // M8: sga.capabilities/2 is hardware- and pin-free — no generatedFrom/inferenceRevision exists.
    assert!(mlx.get("generatedFrom").is_none());
    assert_eq!(
        serde_json::to_value(&before).unwrap(),
        serde_json::to_value(build(&mlx)).unwrap()
    );
    let desc = &mut mlx["routes"]["flux1_schnell"];
    desc["capabilities"]["supports_preview"] = json!(false);
    desc["solvers"]
        .as_array_mut()
        .unwrap()
        .retain(|entry| entry != "heun");
    let changed = build(&mlx);
    let spec = &changed["flux_schnell"];
    assert!(!spec.routes["mlx"].supports_preview);
    assert!(spec.routes["candle"].supports_preview);
    assert!(!spec.product.fields["limits"]["samplers"]
        .as_array()
        .unwrap()
        .iter()
        .any(|menu| menu == "heun"));
    let mut evidence: Value = serde_json::from_str(EVIDENCE).unwrap();
    evidence["flux_schnell"]["candle"]["calibrations"][0]["provider"] = json!("other");
    assert!(
        assemble::assemble(
            &product_json(),
            &evidence.to_string(),
            POLICY,
            &preview_json(),
            &[("mlx", MLX), ("candle", CANDLE)]
        )
        .is_ok(),
        "existing calibration identities are evidence, not a primary-route alias"
    );
}

#[test]
fn registry_refuses_disagreement_in_native_nag_workspace_geometry() {
    let mut mlx: Value = serde_json::from_str(MLX).unwrap();
    let width = &mut mlx["routes"]["krea_2_raw"]["guidance"]["nag"]["workspace"]["hiddenSize"];
    *width = json!(width.as_u64().expect("exported NAG hidden size") + 1);
    let error = assemble::assemble(
        &product_json(),
        EVIDENCE,
        POLICY,
        &preview_json(),
        &[("mlx", &mlx.to_string()), ("candle", CANDLE)],
    )
    .unwrap_err();
    assert_eq!(
        error,
        "NAG capability mismatch across backends for krea_2_raw"
    );
}

#[test]
fn shipped_snapshot_matches_the_build_time_join() {
    let shipped = include_str!("../../../../config/manifests/registry/specs.json").trim_end();
    let compiled = include_str!(concat!(env!("OUT_DIR"), "/model-registry.json"));
    assert!(
        compiled == shipped,
        "registry/specs.json differs at line {}. Refresh with cargo run --locked -q -p sceneworks-core --bin dump-model-registry",
        compiled.lines().zip(shipped.lines()).take_while(|(a, b)| a == b).count() + 1
    );
}

#[test]
fn user_menus_only_narrow_native_product_choices_and_reconcile_defaults() {
    let spec = builtin_model_spec("flux_schnell").unwrap();
    let row = spec.project(Some(&json!({
        "limits": {"resolutions": ["768x768"], "count": [1, 2], "samplers": ["unshipped"], "schedulers": ["karras"]},
        "defaults": {"resolution": "1024x1024", "count": 2, "sampler": "unshipped"}
    })));
    assert_eq!(row["defaults"]["resolution"], "768x768");
    assert_eq!(row["defaults"]["count"], 2);
    assert_eq!(row["defaults"]["scheduler"], "karras");
    assert_eq!(
        row["limits"]["samplers"],
        spec.project(None)["limits"]["samplers"]
    );
    assert!(row["defaults"].get("sampler").is_none());
}

/// Lightning availability is the typed `video.supportsLightning` fact of exactly the two shipped
/// Wan A14B engines. It is served whatever the platform's download rows say (the distill pair
/// downloads only on macOS), and an author choice cannot flip it on either side.
#[test]
fn lightning_is_an_immutable_product_fact_of_the_wan_a14b_engines() {
    let mut lightning: Vec<_> = super::builtin_model_specs()
        .filter(|spec| spec.product.supports_lightning())
        .map(|spec| spec.product.id.as_str())
        .collect();
    lightning.sort_unstable();
    assert_eq!(lightning, ["wan_2_2_i2v_14b", "wan_2_2_t2v_14b"]);
    let flip =
        |value: bool| json!({"video": {"supportsLightning": value}, "ui": {"label": "Mine"}});
    for id in lightning {
        let spec = builtin_model_spec(id).unwrap();
        let projected = spec.project(Some(&flip(false)));
        assert_eq!(
            projected["ui"]["label"], "Mine",
            "the author choice applies"
        );
        assert_eq!(projected["video"]["supportsLightning"], true, "{id}");
    }
    let dense = builtin_model_spec("wan_2_2").unwrap();
    assert!(!dense.product.supports_lightning());
    assert!(dense.project(Some(&flip(true)))["video"]["supportsLightning"].is_null());
}

#[test]
fn presentation_overrides_never_panic_when_builtin_lacks_image_menus() {
    // Video, audio, and utility builtins lack `limits.count` (or `limits` altogether).
    // Sweeping every registered builtin with a presentation-plus-menu override proves
    // `GET /models` cannot panic on a `user.models.json` row for any modality.
    let override_row = json!({
        "hidden": true,
        "name": "Custom label",
        "ui": {"label": "Custom", "description": "Note"},
        "limits": {"count": [1], "resolutions": ["512x512"]},
        "defaults": {"count": 1, "resolution": "512x512"}
    });
    let mut saw_menuless = false;
    for spec in super::builtin_model_specs() {
        let base = spec.project(None);
        if base["limits"]["count"].as_array().is_none() {
            saw_menuless = true;
        }
        let projected = spec.project(Some(&override_row));
        assert_eq!(projected["hidden"], true);
        assert_eq!(projected["name"], "Custom label");
    }
    assert!(
        saw_menuless,
        "expected at least one non-image builtin without limits.count"
    );
}

#[test]
fn mutable_distribution_revision_cannot_enter_the_static_catalog() {
    let mut products: Value = serde_json::from_str(&product_json()).unwrap();
    let flux = products["models"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|row| row["id"] == "flux_schnell")
        .unwrap();
    flux["downloads"][0]["revision"] = json!("main");
    let result = assemble::assemble(
        &products.to_string(),
        EVIDENCE,
        POLICY,
        &preview_json(),
        &[("mlx", MLX), ("candle", CANDLE)],
    );
    assert!(result.unwrap_err().contains("valid download"));
}

#[test]
fn all_builtin_rows_have_exact_typed_product_and_evidence_projection() {
    let effective = crate::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
    let rows = effective["models"].as_array().unwrap();
    assert!(!rows.is_empty());
    assert_eq!(super::BUILTINS.len(), rows.len());
    for row in rows {
        let id = row["id"].as_str().unwrap();
        let spec = builtin_model_spec(id).unwrap_or_else(|| panic!("missing typed spec for {id}"));
        let projected = spec.project(None);
        if projected != *row {
            let fields: Vec<_> = row
                .as_object()
                .unwrap()
                .keys()
                .filter(|field| row[*field] != projected[*field])
                .collect();
            let candle: Vec<_> = row["candle"]
                .as_object()
                .into_iter()
                .flat_map(|fields| fields.keys())
                .filter(|field| row["candle"][*field] != projected["candle"][*field])
                .collect();
            panic!("{id}: public product/evidence drift in {fields:?}, candle {candle:?}");
        }
    }
}

#[test]
fn compiled_spec_evidence_is_the_projection_authority() {
    let mut spec = builtin_model_spec("flux_schnell").unwrap().clone();
    spec.evidence.get_mut("candle").unwrap().min_memory_gb = Some(99);
    assert_eq!(spec.project(None)["candle"]["minMemoryGb"], 99);
    let footprint = spec.download_evidence[0]["footprint"]
        .as_object_mut()
        .unwrap();
    footprint.insert("residentMemoryBytes".to_owned(), json!(12345));
    let projected = spec.project(None);
    assert!(projected["downloads"]
        .as_array()
        .unwrap()
        .iter()
        .any(|download| download["footprint"]["residentMemoryBytes"] == 12345));
}

#[test]
fn all_public_generator_and_provider_families_have_native_projections() {
    let models = &super::BUILTINS;
    let count = |model_type: &str, has_route: fn(&ModelSpec) -> bool| {
        models
            .values()
            .filter(|spec| spec.product.model_type == model_type && has_route(spec))
            .count()
    };
    // Shape, not population: every shipped video, audio and vector model has its native projection,
    // and the only image models without a generic native route are identity-only models (their sole
    // operation is `character_image`), which bespoke identity lanes serve.
    for (model_type, has_route) in [
        (
            "video",
            (|spec| !spec.video_routes.is_empty()) as fn(&ModelSpec) -> bool,
        ),
        ("audio", |spec| !spec.provider_routes.is_empty()),
        ("vector", |spec| !spec.provider_routes.is_empty()),
    ] {
        let total = count(model_type, |_| true);
        assert!(total > 0, "no shipped {model_type} model");
        assert_eq!(
            count(model_type, has_route),
            total,
            "{model_type} projection"
        );
    }
    assert!(count("image", |spec| !spec.routes.is_empty()) > 0);
    for spec in models
        .values()
        .filter(|spec| spec.product.model_type == "image" && spec.routes.is_empty())
    {
        assert_eq!(
            spec.product.fields["capabilities"],
            json!(["character_image"]),
            "{} has no native image route but is not an identity-only model",
            spec.product.id
        );
    }
    assert_eq!(
        models["starvector_1b"].provider_routes["mlx"][0].id,
        "mlx-starvector-1b"
    );
    assert_eq!(
        models["starvector_1b"].provider_routes["candle"][0].id,
        "candle-starvector-1b"
    );
    assert_eq!(
        models["ltx_2_5"].video_routes["mlx"]
            .iter()
            .map(|route| route.mode.as_str())
            .collect::<Vec<_>>(),
        models["ltx_2_5"].video_routes["candle"]
            .iter()
            .map(|route| route.mode.as_str())
            .collect::<Vec<_>>(),
    );
}

#[test]
fn yue2_tiers_require_the_candle_audio_export() {
    let spec = builtin_model_spec("yue2").expect("shipped audio model");
    let tiers: std::collections::BTreeSet<_> = spec.product.fields["downloads"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|row| row["variant"].as_str())
        .collect();
    assert_eq!(tiers, ["bf16", "q4", "q8"].into_iter().collect());
    let candle_audio = crate::sga_capabilities::candle_cuda();
    assert_eq!(candle_audio.audio_backend.as_deref(), Some("candle"));
    assert!(candle_audio
        .audio_routes
        .get("yue2")
        .is_some_and(|route| route.modality == "audio"));
    assert!(spec.provider_routes.contains_key("candle"));
    // The generic runtime export also mentions YuE2 on MLX. The typed public projection
    // correctly withholds that provider because only Candle registers the audio engine.
    assert!(!spec.provider_routes.contains_key("mlx"));
}

#[test]
fn starvector_install_exposes_only_image_to_svg_on_both_native_lanes() {
    for id in ["starvector_1b", "starvector_8b"] {
        let spec = builtin_model_spec(id).expect("shipped vector model");
        assert_eq!(spec.product.model_type, "vector");
        assert_eq!(spec.product.fields["capabilities"], json!(["image_to_svg"]));
        for backend in ["mlx", "candle"] {
            assert_eq!(spec.provider_routes[backend].len(), 1, "{id}/{backend}");
            assert!(spec.provider_routes[backend][0].id.starts_with(backend));
        }
    }
}

#[test]
fn pid_decoder_overlays_are_installable_without_standalone_provider_routes() {
    for id in ["pid_qwenimage", "pid_flux", "pid_flux2", "pid_sdxl"] {
        let spec = builtin_model_spec(id).expect("shipped decoder overlay");
        assert_eq!(spec.product.model_type, "utility");
        assert!(
            spec.provider_routes.is_empty(),
            "{id} is loaded by its owning image model"
        );
        assert!(spec.routes.is_empty(), "{id} is not an image generator");
    }
}

#[test]
fn router_policy_and_preview_feature_export_cover_every_builtin() {
    let policy = super::policy::parse(POLICY).unwrap();
    // Shape, not population: one row per shipped image/video builtin plus the legacy aliases.
    let builtins = |model_type: &str| {
        super::BUILTINS
            .values()
            .filter(|spec| spec.product.model_type == model_type)
            .count()
    };
    let image_aliases = policy.image.iter().filter(|row| row.legacy_alias).count();
    let video_aliases = policy.video.iter().filter(|row| row.legacy_alias).count();
    assert!(builtins("image") > 0 && builtins("video") > 0);
    assert_eq!(policy.image.len(), builtins("image") + image_aliases);
    assert_eq!(policy.video.len(), builtins("video") + video_aliases);
    let aliases: Vec<_> = policy
        .image
        .iter()
        .filter(|row| row.legacy_alias)
        .map(|row| row.id.as_str())
        .chain(
            policy
                .video
                .iter()
                .filter(|row| row.legacy_alias)
                .map(|row| row.id.as_str()),
        )
        .collect();
    assert_eq!(
        aliases,
        ["qwen_image_edit", "qwen_image_edit_2509", "mochi_1"]
    );
    for id in policy
        .image
        .iter()
        .filter(|row| !row.legacy_alias)
        .map(|row| row.id.as_str())
        .chain(
            policy
                .video
                .iter()
                .filter(|row| !row.legacy_alias)
                .map(|row| row.id.as_str()),
        )
    {
        assert!(builtin_model_spec(id).unwrap().routing.is_some(), "{id}");
    }

    let source: Value = serde_json::from_str(&preview_json()).unwrap();
    let preview = source["models"].as_object().unwrap();
    assert!(!preview.is_empty());
    for (id, lanes) in preview {
        let exported = super::preview_feature(id).unwrap_or_else(|| panic!("missing {id} preview"));
        assert_eq!(
            serde_json::to_value(exported).unwrap(),
            *lanes,
            "{id} preview changed"
        );
        if let Some(spec) = builtin_model_spec(id) {
            for (backend, route) in &spec.routes {
                if let Some(advertised) = exported.get(backend) {
                    assert_eq!(*advertised, route.supports_preview, "{id}/{backend}");
                }
            }
        }
    }
    // The legacy table holds exactly the exported ids that are not builtins.
    let legacy: std::collections::BTreeSet<_> = super::LEGACY_PREVIEW.keys().cloned().collect();
    let non_builtin: std::collections::BTreeSet<_> = preview
        .keys()
        .filter(|id| builtin_model_spec(id).is_none())
        .cloned()
        .collect();
    assert_eq!(legacy, non_builtin);
}

#[test]
fn pag_capability_projects_across_all_six_target_families_aliases_and_pulid_without_hardcoding() {
    let expected = [
        // MOSS-Image
        (
            "moss_image_base",
            42,
            "layers",
            vec![20],
            0.0,
            1.0,
            2.5,
            15.0,
        ),
        (
            "moss_image_sft",
            42,
            "layers",
            vec![20],
            0.0,
            1.0,
            2.5,
            15.0,
        ),
        // MiniMax-H3-Image
        (
            "minimax_h3_image",
            50,
            "dit_blocks",
            vec![25],
            0.0,
            0.66,
            1.2,
            15.0,
        ),
        // Krea 2 (T2I + Kontext edit share the krea_2_raw and krea_2_turbo product entries)
        (
            "krea_2_raw",
            28,
            "single_stream_blocks",
            vec![14],
            0.0,
            1.0,
            1.5,
            15.0,
        ),
        (
            "krea_2_turbo",
            28,
            "single_stream_blocks",
            vec![14],
            0.0,
            0.75,
            1.2,
            15.0,
        ),
        // Z-Image + alias (z_image_edit routes to z_image_turbo)
        ("z_image", 30, "layers", vec![15], 0.0, 1.0, 1.5, 15.0),
        (
            "z_image_turbo",
            30,
            "layers",
            vec![15],
            0.0,
            0.75,
            1.2,
            15.0,
        ),
        ("z_image_edit", 30, "layers", vec![15], 0.0, 0.75, 1.2, 15.0),
        // FLUX.1, FLUX.2, FLUX 3 + aliases + PuLID
        ("flux_dev", 57, "flux_blocks", vec![28], 0.0, 1.0, 1.5, 15.0),
        (
            "flux_schnell",
            57,
            "flux_blocks",
            vec![28],
            0.0,
            0.75,
            1.2,
            15.0,
        ),
        (
            "pulid_flux_dev",
            57,
            "flux_blocks",
            vec![28],
            0.0,
            1.0,
            1.5,
            15.0,
        ),
        (
            "flux2_dev",
            56,
            "flux2_blocks",
            vec![28],
            0.0,
            1.0,
            1.5,
            15.0,
        ),
        (
            "flux2_klein_9b",
            32,
            "flux2_blocks",
            vec![20],
            0.0,
            0.75,
            1.2,
            15.0,
        ),
        (
            "flux2_klein_9b_kv",
            32,
            "flux2_blocks",
            vec![20],
            0.0,
            0.75,
            1.2,
            15.0,
        ),
        (
            "flux2_klein_9b_true_v2",
            32,
            "flux2_blocks",
            vec![20],
            0.0,
            0.75,
            1.2,
            15.0,
        ),
        (
            "flux3_klein",
            33,
            "flux3_blocks",
            vec![19],
            0.0,
            0.75,
            1.2,
            15.0,
        ),
        (
            "flux3_klein_base",
            33,
            "flux3_blocks",
            vec![19],
            0.0,
            1.0,
            1.5,
            15.0,
        ),
        // Qwen-Image + alias
        ("qwen_image", 60, "blocks", vec![30], 0.0, 1.0, 1.5, 15.0),
        (
            "qwen_image_edit_2511",
            60,
            "blocks",
            vec![30],
            0.0,
            1.0,
            1.5,
            15.0,
        ),
        (
            "qwen_image_edit_2511_lightning",
            60,
            "blocks",
            vec![30],
            0.0,
            1.0,
            1.5,
            15.0,
        ),
        (
            "qwen_image_2_1",
            32,
            "blocks",
            vec![16],
            0.0,
            1.0,
            1.5,
            15.0,
        ),
        (
            "qwen_image_2_1_turbo",
            32,
            "blocks",
            vec![16],
            0.0,
            0.75,
            1.2,
            15.0,
        ),
    ];

    for (id, num_blocks, domain, layers, start, stop, rec_scale, max_scale) in expected {
        let spec = builtin_model_spec(id).unwrap_or_else(|| panic!("missing builtin {id}"));
        let pag = spec
            .pag
            .as_ref()
            .unwrap_or_else(|| panic!("{id} must project PAG capability"));
        assert_eq!(pag.num_blocks, num_blocks, "{id} numBlocks");
        assert_eq!(pag.block_domain, domain, "{id} blockDomain");
        assert_eq!(pag.default_layers, layers, "{id} defaultLayers");
        assert_eq!(pag.default_start, start, "{id} defaultStart");
        assert_eq!(pag.default_stop, stop, "{id} defaultStop");
        assert_eq!(pag.recommended_scale, rec_scale, "{id} recommendedScale");
        assert_eq!(pag.max_scale, max_scale, "{id} maxScale");

        let projected = spec.project(Some(&json!({
            "pag": { "numBlocks": 999, "blockDomain": "forged", "defaultLayers": [0], "defaultStart": 0.0, "defaultStop": 1.0, "recommendedScale": 9.9, "maxScale": 99.0 }
        })));
        assert_eq!(
            projected["pag"],
            json!({
                "numBlocks": num_blocks,
                "blockDomain": domain,
                "defaultLayers": layers,
                "defaultStart": start,
                "defaultStop": stop,
                "recommendedScale": rec_scale,
                "maxScale": max_scale,
            }),
            "{id} projected PAG metadata must ignore user overrides"
        );
    }

    // MiniMax-H3-Image stays CFG-free / negative-prompt-free while advertising PAG.
    let h3 = builtin_model_spec("minimax_h3_image")
        .unwrap()
        .project(None);
    assert_eq!(h3["image"]["supportsGuidance"], json!(false));
    assert_eq!(h3["image"]["supportsNegativePrompt"], json!(false));

    // Non-PAG models and non-image modalities omit `pag` and scrub forged user `pag`.
    for unsupported in [
        "sdxl",
        "iris_3b",
        "supra2_img",
        "instantid_realvisxl",
        "ltx_2_5",
        "acestep_v15_turbo",
    ] {
        let spec = builtin_model_spec(unsupported)
            .unwrap_or_else(|| panic!("missing builtin {unsupported}"));
        assert!(spec.pag.is_none(), "{unsupported} must not advertise PAG");
        let projected = spec.project(None);
        assert!(
            projected.get("pag").is_none(),
            "{unsupported} projected pag"
        );
    }
}

#[test]
fn hook4_low_res_start_feature_projects_from_runtime_snapshot_and_flips_when_precondition_removed()
{
    let low_res_option = crate::options::by_wire("advanced", "lowResStart")
        .expect("lowResStart OptionSpec must exist");
    for (id, expected_steps, expected_max_k) in [
        ("flux_schnell", 4, 3),
        ("flux_dev", 25, 24),
        ("flux2_dev", 28, 27),
        ("flux2_klein_9b", 4, 3),
        ("qwen_image_2_1", 40, 39),
        ("sdxl", 30, 29),
    ] {
        let spec = builtin_model_spec(id).unwrap_or_else(|| panic!("missing builtin {id}"));
        assert_eq!(
            spec.features.get("low_res_start"),
            Some(&true),
            "{id} must project features.low_res_start = true from runtime snapshot"
        );
        let detail = spec
            .feature_details
            .get("low_res_start")
            .unwrap_or_else(|| panic!("{id} must project feature_details.low_res_start"));
        assert_eq!(detail["applicable"], json!(true));
        assert_eq!(detail["class"], json!("recipe"));
        assert_eq!(detail["version"], json!(1));
        assert_eq!(
            detail["parameter_schema"]["k"]["default_executed_steps"],
            json!(expected_steps)
        );
        assert_eq!(
            detail["parameter_schema"]["k"]["max"],
            json!(expected_max_k)
        );
        assert_eq!(detail["parameter_schema"]["scale"]["min"], json!(0.25));
        assert_eq!(detail["parameter_schema"]["scale"]["max"], json!(0.9));
        assert_eq!(detail["parameter_schema"]["scale"]["default"], json!(0.5));

        let projected = spec.project(Some(&json!({
            "features": { "low_res_start": false, "forged": true },
            "feature_details": { "low_res_start": { "applicable": false }, "forged": { "applicable": true } }
        })));
        assert_eq!(
            projected["features"]["low_res_start"],
            json!(true),
            "{id} projected features must ignore user overrides"
        );
        assert!(
            projected["features"].get("forged").is_none(),
            "{id} projected features must scrub forged user flags"
        );
        assert_eq!(
            projected["feature_details"]["low_res_start"]["applicable"],
            json!(true)
        );
        assert!(
            projected["feature_details"].get("forged").is_none(),
            "{id} projected feature_details must scrub forged user entries"
        );

        for backend in ["mlx", "candle"] {
            let facts = crate::options_context::for_model(spec, backend, "text_to_image", None);
            assert!(
                low_res_option.applies_when.matches(&facts.context()),
                "{id}/{backend} must satisfy Predicate::Feature(\"low_res_start\")"
            );
        }
    }

    // Conditioned and unmigrated models must omit low_res_start and scrub forged user features.
    for unsupported in [
        "pulid_flux_dev",
        "flux3_klein",
        "krea_2_raw",
        "krea_2_turbo",
        "sana_sprint_1600m",
        "ltx_2_5",
    ] {
        let spec = builtin_model_spec(unsupported)
            .unwrap_or_else(|| panic!("missing builtin {unsupported}"));
        assert!(
            !spec.features.contains_key("low_res_start"),
            "{unsupported} must not advertise low_res_start"
        );
        let projected = spec.project(Some(&json!({
            "features": { "low_res_start": true, "forged": true },
            "feature_details": { "low_res_start": { "applicable": true }, "forged": { "applicable": true } }
        })));
        assert!(
            projected
                .get("features")
                .and_then(|f| f.get("low_res_start"))
                .is_none(),
            "{unsupported} must scrub forged low_res_start feature"
        );
        assert!(
            projected
                .get("features")
                .and_then(|f| f.get("forged"))
                .is_none(),
            "{unsupported} must scrub forged features"
        );
        assert!(
            projected
                .get("feature_details")
                .and_then(|f| f.get("low_res_start"))
                .is_none(),
            "{unsupported} must scrub forged low_res_start feature_details"
        );
        let facts = crate::options_context::for_model(spec, "mlx", "text_to_image", None);
        assert!(
            !low_res_option.applies_when.matches(&facts.context()),
            "{unsupported} must not match Predicate::Feature(\"low_res_start\")"
        );
    }

    // Krea 2 Turbo supports it on Candle only, so it appears on a Candle host for the builtin and
    // for imported checkpoints, and nowhere else.
    for (id, backend, shape, expected) in [
        ("krea_2_turbo", "candle", None, true),
        ("krea_2_turbo", "mlx", None, false),
        ("krea_2_raw", "candle", None, false),
        ("user_krea", "candle", Some("transformer_file"), true),
        ("user_krea", "mlx", Some("transformer_file"), false),
        ("user_krea", "candle", Some("comfy_ui_tree"), false),
    ] {
        let mut entry = json!({ "id": id, "type": "image", "family": "krea_2" });
        if let Some(shape) = shape {
            entry["importSourceShape"] = json!(shape);
        }
        project_backend_low_res_start(entry.as_object_mut().unwrap(), backend);
        assert_eq!(
            entry["features"]["low_res_start"] == true,
            expected,
            "{id}/{backend}/{shape:?}"
        );
    }

    // A model that offers it on every backend keeps its own cross-backend details.
    let mut offered = builtin_model_spec("z_image_turbo").unwrap().project(None);
    let before = offered.clone();
    project_backend_low_res_start(offered.as_object_mut().unwrap(), "candle");
    assert_eq!(offered, before);

    // HOOK-4 end-to-end: removing a structural precondition in the sga.capabilities/2 export
    // flips availability in the assembled spec and catalog projection with zero table edits.
    let mut mlx: Value = serde_json::from_str(MLX).unwrap();
    let low_res = mlx["routes"]["flux1_dev"]["features"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|feature| feature["feature_id"] == "low_res_start")
        .unwrap();
    low_res["applicable"] = json!(false);
    low_res["reasons"] = json!([{
        "code": "missing_spatial_unpack_repack",
        "message": "route 'flux1_dev' does not declare spatial unpack/repack support"
    }]);

    let reassembled = assemble::assemble(
        &product_json(),
        EVIDENCE,
        POLICY,
        &preview_json(),
        &[("mlx", &mlx.to_string()), ("candle", CANDLE)],
    )
    .unwrap();
    let flipped_dev = &reassembled["flux_dev"];
    assert!(
        !flipped_dev.features.contains_key("low_res_start"),
        "removing a structural precondition in the snapshot must withdraw features.low_res_start without table edits"
    );
    assert!(
        flipped_dev
            .project(None)
            .get("features")
            .and_then(|f| f.get("low_res_start"))
            .is_none(),
        "catalog projection must withdraw features.low_res_start when precondition is removed"
    );
    let flipped_facts =
        crate::options_context::for_model(flipped_dev, "mlx", "text_to_image", None);
    assert!(
        !low_res_option.applies_when.matches(&flipped_facts.context()),
        "OptionSpec Predicate::Feature(\"low_res_start\") must flip to false when precondition is removed"
    );
    // Sibling migrated route flux_schnell remains true.
    assert_eq!(
        reassembled["flux_schnell"].features.get("low_res_start"),
        Some(&true)
    );
}

/// SW-6132 / SW-6138: the lossy attention capability is projected for every candle engine a
/// product loads, including the direct-dispatch identity engines (PuLID, InstantID) that have no
/// generic image route, and the Qwen-Image-Edit 2511 routes Candle registers under their own ids.
#[test]
fn identity_and_qwen_edit_2511_products_project_the_lossy_attention_capability() {
    for (model, engine) in [
        ("pulid_flux_dev", "pulid_flux"),
        ("instantid_realvisxl", "instantid"),
        ("qwen_image_edit_2511", "qwen_image_edit_2511"),
        (
            "qwen_image_edit_2511_lightning",
            "qwen_image_edit_2511_lightning",
        ),
    ] {
        let spec = builtin_model_spec(model).unwrap();
        assert_eq!(
            spec.candle_attention_provider_ids(),
            vec![engine],
            "{model}"
        );
        let capability = spec
            .lossy_attention_capability()
            .unwrap_or_else(|| panic!("{model} projects a lossy attention capability"));
        assert!(capability.int8.served && capability.sol.served, "{model}");
    }
}

#[test]
fn nag_projection_drops_untrusted_capabilities_and_uses_the_linked_import_provider() {
    let forged = json!({"defaultGuidance":999,"cfgOffGuidance":42});
    let forged_modes = json!({"text_to_video": forged});
    let forged_variants =
        json!({"field":"transformerVariant","default":"dev","variants":{"dev":{"nag":forged}}});
    for mut entry in [
        json!({"id":"unsupported","type":"image","nag":forged}),
        json!({"id":"z_image_control","type":"image","nag":forged}),
        json!({"id":"user_checkpoint","type":"image","family":"krea_2","importSourceShape":"unsupported","nag":forged}),
        json!({"id":"undeclared_video","type":"video","nag":forged,"nagModes":forged_modes}),
        json!({"id":"unsupported_video","type":"video","nagModes":forged_modes}),
        json!({"id":"wan_2_2","type":"video","nagVariants":forged_variants}),
    ] {
        project_option_route_facts(&mut entry);
        if entry["id"] != "wan_2_2" {
            assert!(entry.get("nag").is_none());
            assert!(entry.get("nagModes").is_none());
        }
        assert!(entry.get("nagVariants").is_none());
    }
    // A shipped video model's per-mode and per-checkpoint-variant capabilities replace forged ones.
    let ltx = builtin_model_spec("ltx_2_5").unwrap();
    let mut entry = json!({"id":"ltx_2_5","type":"video","nag":forged,"nagModes":forged_modes,"nagVariants":forged_variants});
    project_option_route_facts(&mut entry);
    assert_eq!(entry.get("nag").cloned(), ltx.nag_value());
    assert_eq!(entry.get("nagModes").cloned(), ltx.nag_modes_value());
    assert!(entry["nagModes"]["text_to_video"]["cfgOffGuidance"].is_number());
    assert_eq!(entry.get("nagVariants").cloned(), ltx.nag_variants_value());
    assert_eq!(entry["nagVariants"]["field"], "transformerVariant");
    assert_eq!(entry["nagVariants"]["variants"]["dev"], json!({}));
    let spec = builtin_model_spec("krea_2_raw").unwrap();
    let mut entry = json!({"id":"krea_2_raw","nag":forged});
    project_option_route_facts(&mut entry);
    assert_eq!(entry.get("nag").cloned(), spec.nag_value());
    let route = ["mlx", "candle"]
        .into_iter()
        .flat_map(|backend| crate::jobs_store::imported_provider_routes(backend, "krea_2"))
        .find(|route| route.operation == "generate" && route.source == "transformer_file")
        .expect("linked Krea generation provider");
    {
        let mut imported = json!({"id":"user_checkpoint","type":"image","family":"krea_2","importSourceShape":route.source,"nag":forged});
        project_option_route_facts(&mut imported);
        assert_eq!(
            imported.get("nag").cloned(),
            builtin_model_spec(&route.provider_id).and_then(ModelSpec::nag_value)
        );
    }
}

/// SW-7048 (`HOOK-4` + `PAT-1` foundation): exported features (`chained_denoise_passes` and any
/// future feature id) propagate generically from `sga.capabilities/2` snapshots across image and
/// audio routes, flip validation & panel predicate availability when removed with zero table edits,
/// and require zero SceneWorks edits to project a brand-new feature id.
#[test]
fn hook4_chained_denoise_passes_and_generic_features_propagate_and_flip_without_table_edits() {
    use sceneworks_options::Predicate;

    let chained_option = crate::options::by_wire("advanced", "chainedDenoisePasses")
        .expect("advanced.chainedDenoisePasses must be registered in sceneworks-options");

    // 1. Live shipped catalog projects `chained_denoise_passes` across participating image, audio,
    //    and utility-typed audio diffusion routes (including `mmaudio_large_44k` and
    //    `mmaudio_small_16k`), and withholds it from non-participating routes.
    for participating in [
        "flux_dev",
        "flux_schnell",
        "sdxl",
        "z_image_turbo",
        "acestep_v15_turbo",
        "moss_sfx_v2",
        "mmaudio_large_44k",
        "mmaudio_small_16k",
    ] {
        let spec = builtin_model_spec(participating)
            .unwrap_or_else(|| panic!("{participating} must exist in builtin catalog"));
        assert_eq!(
            spec.features.get("chained_denoise_passes"),
            Some(&true),
            "{participating} must project features.chained_denoise_passes"
        );
    }
    // Every model whose provider_routes all export `chained_denoise_passes: applicable=true`
    // must surface it on `ModelSpec::features` regardless of `product.model_type`.
    for spec in builtin_model_specs() {
        let provider_gens: Vec<_> = spec
            .provider_routes
            .values()
            .flat_map(|providers| providers.iter())
            .filter_map(|p| p.generator.as_ref())
            .collect();
        if !provider_gens.is_empty()
            && provider_gens.iter().all(|g| {
                g.features
                    .get("chained_denoise_passes")
                    .and_then(|d| d.get("applicable"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
            })
        {
            assert_eq!(
                spec.features.get("chained_denoise_passes"),
                Some(&true),
                "{} (type={}) has applicable provider_routes chained_denoise_passes and must project it",
                spec.product.id,
                spec.product.model_type
            );
        }
    }
    for non_participating in ["flux3_klein", "ideogram_4", "supra2_img", "kokoro_82m"] {
        let spec = builtin_model_spec(non_participating)
            .unwrap_or_else(|| panic!("{non_participating} must exist in builtin catalog"));
        assert!(
            spec.features.get("chained_denoise_passes") != Some(&true),
            "{non_participating} must NOT project features.chained_denoise_passes"
        );
    }

    // 2. HOOK-4: Removing `chained_denoise_passes` from flux1_dev's exported features in the snapshot
    //    flips ModelSpec, Predicate::Feature, and shared request validation with zero table edits,
    //    while injecting a brand-new synthetic feature propagates generically (PAT-1 foundation).
    let mut mlx: Value = serde_json::from_str(MLX).unwrap();
    let mut candle: Value = serde_json::from_str(CANDLE).unwrap();
    for doc in [&mut mlx, &mut candle] {
        let features = doc["routes"]["flux1_dev"]["features"]
            .as_array_mut()
            .expect("flux1_dev features array");
        let chained = features
            .iter_mut()
            .find(|feature| feature["feature_id"] == "chained_denoise_passes")
            .expect("chained_denoise_passes feature entry");
        let mut synthetic = chained.clone();
        synthetic["feature_id"] = json!("pat1_synthetic_feature");
        synthetic["applicable"] = json!(true);
        chained["applicable"] = json!(false);
        features.push(synthetic);
    }

    let reassembled = assemble::assemble(
        &product_json(),
        EVIDENCE,
        POLICY,
        &preview_json(),
        &[("mlx", &mlx.to_string()), ("candle", &candle.to_string())],
    )
    .unwrap();
    let flipped_dev = &reassembled["flux_dev"];
    assert!(
        !flipped_dev.features.contains_key("chained_denoise_passes"),
        "removing chained_denoise_passes in snapshot must withdraw it without table edits"
    );
    assert_eq!(
        flipped_dev.features.get("pat1_synthetic_feature"),
        Some(&true),
        "new exported feature ids must propagate generically with zero SceneWorks code edits"
    );
    assert!(
        flipped_dev
            .feature_details
            .contains_key("pat1_synthetic_feature"),
        "new exported feature_details must propagate generically"
    );

    let flipped_facts =
        crate::options_context::for_model(flipped_dev, "mlx", "text_to_image", None);
    assert!(
        !chained_option
            .applies_when
            .matches(&flipped_facts.context()),
        "Predicate::Feature(\"chained_denoise_passes\") must flip to false when removed"
    );
    assert!(
        Predicate::Feature("pat1_synthetic_feature").matches(&flipped_facts.context()),
        "Predicate::Feature for any new exported feature id must evaluate true automatically"
    );

    // Shared validator refuses chainedDenoisePasses on the flipped route immediately.
    let payload = json!({
        "projectId": "p",
        "model": "flux_dev",
        "prompt": "a fox",
        "advanced": {
            "chainedDenoisePasses": {
                "version": 1,
                "passes": [
                    { "pass_role": "pass_0", "steps": 8, "denoise": 1.0 }
                ]
            }
        }
    });
    let refusal = crate::request_validation::validate(
        "image",
        payload.as_object().unwrap(),
        flipped_facts.model.as_object().unwrap(),
    )
    .expect_err("flipped route must refuse chainedDenoisePasses in shared validation");
    assert_eq!(refusal.field, "advanced.chainedDenoisePasses");

    // Sibling route flux_schnell remains true.
    assert_eq!(
        reassembled["flux_schnell"]
            .features
            .get("chained_denoise_passes"),
        Some(&true)
    );
}

#[path = "pat3_model_addition_tests.rs"]
mod pat3_model_addition;
