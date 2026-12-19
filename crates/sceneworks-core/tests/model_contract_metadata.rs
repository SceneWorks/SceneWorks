//! Pure metadata/filesystem regressions for SW-F327 F-061/064/065/066.
use sceneworks_core::{builtin_manifests, film_plan, lora_family, model_family};
use serde_json::json;

#[test]
fn film_and_enqueue_use_the_same_canonical_one_directional_family_gate() {
    for row in builtin_manifests::builtin_model_entries() {
        let Some(model) = row.as_object() else {
            continue;
        };
        let id = model["id"].as_str().unwrap();
        let accepted = lora_family::accepted_model_lora_families(model);
        for family in [
            "flux",
            "flux2",
            "wan-video",
            "krea_2",
            "krea-2",
            "minimax-h3",
            "qwen-image",
            "qwen-image-2-1",
        ] {
            let lora = film_plan::PlanLoraEntry {
                id: "fixture".to_owned(),
                name: "fixture".to_owned(),
                family: family.to_owned(),
                default_weight: 1.0,
                model_ids: Vec::new(),
            };
            assert_eq!(
                film_plan::lora_family_matches_model(&lora, id),
                accepted.contains(&model_family::canonical(family)),
                "{id}/{family}"
            );
        }
    }
    // SW-7546: Chroma is retired; it no longer borrows FLUX LoRAs, and FLUX never accepts Chroma's.
    assert!(!lora_family::accepted_lora_families("chroma").contains(&"flux".to_owned()));
    assert!(!lora_family::accepted_lora_families("flux").contains(&"chroma".to_owned()));
}

#[test]
fn manifest_gates_preserve_every_existing_generation_and_size_pair() {
    let ids = [
        "ltx_2_3",
        "ltx_2_3_eros",
        "ltx_2_5",
        "wan_2_2",
        "wan_2_2_t2v_14b",
        "wan_2_2_i2v_14b",
        "wan_2_2_vace_fun_14b",
        "scail2_14b",
    ];
    for model in ids {
        let row = builtin_manifests::builtin_model_entry(model).unwrap();
        let family = row["family"].as_str().unwrap();
        for base in ids {
            let old = base == model
                || match family {
                    "ltx-video" => {
                        ["ltx_2_3", "ltx_2_3_eros"].contains(&model)
                            && ["ltx_2_3", "ltx_2_3_eros"].contains(&base)
                    }
                    "scail2" => model.ends_with("_14b") && base.ends_with("_14b"),
                    _ => false,
                };
            assert_eq!(
                lora_family::base_model_satisfies_gate(family, model, base),
                old,
                "{model}/{base}"
            );
        }
    }
    // Unregistered custom ids keep the historical family policy: SCAIL-2 is image-conditioned, so
    // both a T2V and an I2V 14B base satisfy it, while a retired family has no relaxation at all.
    assert!(lora_family::base_model_satisfies_gate(
        "scail2",
        "custom_14b",
        "custom_t2v_14b"
    ));
    assert!(lora_family::base_model_satisfies_gate(
        "scail2",
        "custom_14b",
        "custom_i2v_14b"
    ));
    assert!(!lora_family::base_model_satisfies_gate(
        "krea-realtime",
        "custom_14b",
        "custom_t2v_14b"
    ));
}

#[test]
fn supplied_custom_generations_override_ids_and_keep_sibling_generations_separate() {
    let host = json!({"family":"ltx-video", "loraCompatibility":{"generation":"2.3"}});
    let base = json!({"family":"ltx-video", "loraCompatibility":{"generation":"2.3"}});
    let different = json!({"family":"ltx-video", "loraCompatibility":{"generation":"2.5"}});
    assert!(lora_family::base_model_satisfies_gate_with_manifest(
        "ltx-video",
        "custom_host",
        "custom_base",
        host.as_object(),
        base.as_object()
    ));
    assert!(!lora_family::base_model_satisfies_gate_with_manifest(
        "ltx-video",
        "custom_host",
        "custom_base",
        host.as_object(),
        different.as_object()
    ));
    assert!(lora_family::base_model_satisfies_gate_with_manifest(
        "ltx-video",
        "ltx_2_3",
        "ltx_2_3_eros",
        json!({}).as_object(),
        None
    ));
    let legacy = json!({"id":"old_custom", "family":"ltx-video", "baseModel":"ltx_2_3"});
    assert!(lora_family::base_model_satisfies_gate_with_manifest(
        "ltx-video",
        "old_custom",
        "ltx_2_3_eros",
        legacy.as_object(),
        None
    ));
}

#[test]
fn namespace_aliases_keep_generation_and_family_specific_evidence() {
    for (alias, family) in [
        ("krea2", "krea_2"),
        ("KREA-2", "krea_2"),
        ("QWEN_IMAGE_2_1", "qwen-image-2-1"),
        ("moss_image", "moss-image"),
    ] {
        let header = json!({"__metadata__":{"family":alias}});
        assert_eq!(
            lora_family::detect_lora_family(&header).as_deref(),
            Some(family)
        );
        assert_eq!(model_family::canonical(alias), family);
    }
    for (class, family) in [
        ("FluxPipeline", "flux"),
        ("ChromaPipeline", "chroma"),
        ("WanI2VPipeline", "wan-video"),
        ("LTXVideoPipeline", "ltx-video"),
        ("StableDiffusionXLPipeline", "sdxl"),
    ] {
        assert_eq!(
            lora_family::diffusers_class_name_to_family(class).as_deref(),
            Some(family)
        );
    }
    let qwen = json!({"__metadata__":{"family":"qwen-image"}});
    let qwen_21 = json!({"__metadata__":{"family":"qwen-image-2-1"}});
    assert_ne!(
        lora_family::detect_lora_family(&qwen),
        lora_family::detect_lora_family(&qwen_21)
    );
}

#[test]
fn film_known_empty_support_is_refused_while_unknown_catalog_ids_remain_permissive() {
    let lora = film_plan::PlanLoraEntry {
        id: "fixture".into(),
        name: "fixture".into(),
        family: "qwen-image".into(),
        model_ids: Vec::new(),
        default_weight: 1.0,
    };
    assert!(!film_plan::lora_family_matches_model(
        &lora,
        "qwen_image_2_1_pe_t2i"
    ));
    assert!(!film_plan::lora_family_matches_model(&lora, "real_esrgan"));
    assert!(film_plan::lora_family_matches_model(
        &lora,
        "user_custom_model"
    ));
}

#[test]
fn explicit_family_metadata_preserves_identity_without_manufacturing_loader_support() {
    use sceneworks_core::base_weights::{
        import_supported, BaseWeightVerdict, ComponentRole, QuantFormat,
    };
    {
        let family = "qwen-image-2-1";
        for key in [
            "baseModel",
            "ss_base_model_version",
            "modelspec.architecture",
        ] {
            let header = json!({"__metadata__":{(key):family}});
            assert_eq!(
                lora_family::detect_lora_family(&header).as_deref(),
                Some(family),
                "{key}/{family}"
            );
        }
        let adapter = json!({"id":"fixture", "family":family});
        assert!(lora_family::validate_lora_compatibility(
            std::slice::from_ref(&adapter),
            Some(family),
            "fixture",
            None
        )
        .is_ok());
        let wrong_host = "qwen-image";
        assert!(lora_family::validate_lora_compatibility(
            &[adapter],
            Some(wrong_host),
            "fixture",
            None
        )
        .is_err());
        let verdict = BaseWeightVerdict {
            family: Some(family.to_owned()),
            component: ComponentRole::Transformer,
            quant: QuantFormat::Bf16,
        };
        assert!(
            import_supported(&verdict).is_err(),
            "identity recognition must not authorize a new {family} loader"
        );
    }
    // A retired family is still RECOGNIZED (so the guard can name it), but an adapter declaring
    // it is refused with the retired-model detail rather than validated (SW-7541).
    let header = json!({"__metadata__":{"family":"krea-realtime"}});
    assert_eq!(
        lora_family::detect_lora_family(&header).as_deref(),
        Some("krea-realtime")
    );
    let error = lora_family::validate_lora_compatibility(
        &[json!({"id":"fixture", "family":"krea-realtime"})],
        Some("wan-video"),
        "wan_video",
        Some("wan_2_2_t2v_14b"),
    )
    .expect_err("a retired-family LoRA must be refused");
    assert!(error.contains("no longer supported"), "{error}");
}

#[test]
fn artifact_identity_stores_the_parser_normalized_repository() {
    let identity = sceneworks_core::model_artifacts::ArtifactIdentity::pinned(
        " Owner/_Model.git ",
        "0123456789abcdef0123456789abcdef01234567",
        "default",
    )
    .unwrap();
    assert_eq!(identity.repository, "Owner/_Model.git");
    assert!(identity.fingerprint.starts_with("Owner/_Model.git@"));
}

#[test]
fn recorded_base_precedence_preserves_explicit_native_family_authority() {
    let mut header = json!({"__metadata__":{"baseModel":"community/Krea-style-adapter", "modelspec.architecture":"krea-realtime"}});
    assert_eq!(
        lora_family::detect_lora_family(&header).as_deref(),
        Some("krea_2")
    );
    header["__metadata__"]["family"] = json!("krea-realtime");
    assert_eq!(
        lora_family::detect_lora_family(&header).as_deref(),
        Some("krea-realtime")
    );
    header["__metadata__"]
        .as_object_mut()
        .unwrap()
        .remove("family");
    header["__metadata__"]["baseModel"] = json!("community/unclassified");
    assert_eq!(
        lora_family::detect_lora_family(&header).as_deref(),
        Some("krea-realtime")
    );
}

#[test]
fn ideogram_46_adapter_provenance_separates_shared_split_weights_from_legacy() {
    use sceneworks_core::lora_family::{
        apply_adapter_metadata_to_manifest_entry, detect_lora_family, read_adapter_metadata,
        reconcile_detected_family, validate_ideogram_46_adapter_header,
    };
    use sceneworks_core::model_family::{IDEOGRAM, IDEOGRAM_4_6_DEV};
    use serde_json::json;

    let mut split = json!({
        "transformer.layers.33.attention.to_q.lora_A.weight": {"shape": [4, 4608]},
        "transformer.layers.33.attention.to_q.lora_B.weight": {"shape": [4608, 4]},
    });
    assert_eq!(detect_lora_family(&split), None);
    assert_eq!(
        reconcile_detected_family(
            Some(IDEOGRAM_4_6_DEV.to_owned()),
            detect_lora_family(&split)
        ),
        Ok(Some(IDEOGRAM_4_6_DEV.to_owned()))
    );
    assert!(validate_ideogram_46_adapter_header(&split).is_ok());
    split["__metadata__"] = json!({"ss_base_model_version": "ideogram4"});
    assert_eq!(detect_lora_family(&split).as_deref(), Some(IDEOGRAM));
    assert!(validate_ideogram_46_adapter_header(&split).is_err());
    assert!(reconcile_detected_family(
        Some(IDEOGRAM_4_6_DEV.to_owned()),
        detect_lora_family(&split),
    )
    .is_err());

    split["__metadata__"] = json!({
        "baseModel": "ideogram_4_6_dev",
        "trainingMode": "edit",
        "lora_adapter_metadata": r#"{"transformer.r":4,"transformer.lora_alpha":2}"#,
    });
    assert_eq!(
        detect_lora_family(&split).as_deref(),
        Some(IDEOGRAM_4_6_DEV)
    );
    assert!(validate_ideogram_46_adapter_header(&split).is_ok());
    let metadata = read_adapter_metadata(&split);
    let mut imported = serde_json::Map::new();
    apply_adapter_metadata_to_manifest_entry(&mut imported, &metadata);
    assert_eq!(imported["trainingMode"], json!("edit"));
    assert_eq!(imported["rank"], json!(4));
    assert_eq!(imported["alpha"], json!(2.0));

    split["__metadata__"]["family"] = json!(IDEOGRAM_4_6_DEV);
    split["__metadata__"]["baseModel"] = json!("ideogram_4_turbo");
    assert!(validate_ideogram_46_adapter_header(&split).is_err());
}
