use sceneworks_options::training_validation::{self as training, iris, TrainingTarget};
use serde_json::{json, Value};

fn facts(target: &TrainingTarget) -> serde_json::Map<String, Value> {
    serde_json::to_value(target)
        .unwrap()
        .as_object()
        .unwrap()
        .clone()
}
fn submission(target: &TrainingTarget) -> serde_json::Map<String, Value> {
    json!({"targetId": target.id, "datasetId": "dataset", "outputName": "adapter", "config": target.defaults})
        .as_object().unwrap().clone()
}
fn job(target: &TrainingTarget, config: Value) -> serde_json::Map<String, Value> {
    json!({"plan": {"target": {"targetId": target.id, "kernel": target.kernel, "baseModel": target.base_model}, "config": config}})
        .as_object().unwrap().clone()
}

#[test]
fn submit_and_plan_seams_preserve_typed_target_bounds() {
    let target = iris::iris_generation_target();
    let mut submit = submission(&target);
    submit["config"]["rank"] = json!(100_000);
    let plan = job(&target, submit["config"].clone());
    let expected = training::validate("training", &submit, &facts(&target)).unwrap_err();
    for kind in ["lora_train", "control_training"] {
        assert_eq!(
            training::validate(kind, &plan, &facts(&target)).unwrap_err(),
            expected
        );
    }
    assert_eq!(expected.code, "training_target_limit");
    assert_eq!(expected.field, "rank");
    assert_eq!(expected.context["maximum"], 128);
}

#[test]
fn malformed_common_and_nested_authored_values_refuse_before_parsing() {
    let target = iris::iris_generation_target();
    for (path, invalid) in [
        (vec!["samplePrompts"], json!(["one", 2])),
        (vec!["requestedGpu"], json!({"device": "auto"})),
        (vec!["sampleCount"], json!(4294967296_u64)),
        (vec!["sampleEvery"], json!("later")),
        (vec!["cacheLatents"], json!("yes")),
        (vec!["iris", "dist", "world", "world_size"], json!(1.5)),
        (vec!["iris", "repa", "weight"], json!("bad")),
        (vec!["iris", "upstream_validation_prompts"], json!([1])),
    ] {
        let mut submit = submission(&target);
        let mut current = &mut submit["config"]["advanced"];
        for key in &path[..path.len() - 1] {
            if !current[*key].is_object() {
                current[*key] = json!({});
            }
            current = &mut current[*key];
        }
        current[path[path.len() - 1]] = invalid;
        let plan = job(&target, submit["config"].clone());
        let expected = training::validate_shape("training", &submit).unwrap_err();
        for kind in ["lora_train", "control_training"] {
            assert_eq!(
                training::validate_shape(kind, &plan).unwrap_err(),
                expected,
                "{path:?}/{kind}"
            );
        }
        assert_eq!(expected.code, "training_field_error");
        assert!(
            expected.field.contains(path.last().unwrap()),
            "{expected:?}"
        );
    }
}

#[test]
fn legacy_coercions_and_null_omission_survive_without_inserting_defaults() {
    let target = training::flux3::target(false);
    let mut submit = submission(&target);
    submit["config"]["advanced"]["cacheLatents"] = json!(" TrUe ");
    submit["config"]["advanced"]["sampleEvery"] = json!(" 0 ");
    submit["config"]["advanced"]["memoryLimitBytes"] = json!(" 4294967296 ");
    submit["config"]["advanced"]["memoryLimitFraction"] = json!(" 0.75 ");
    submit["config"]["advanced"]["weightNoiseSigma"] = Value::Null;
    let original = submit.clone();
    training::validate_shape("training", &submit).unwrap();
    assert_eq!(submit, original);
    let advanced = submit["config"]["advanced"].as_object().unwrap();
    assert!(training::preflight_bool(advanced, "cacheLatents", false).unwrap());
    assert_eq!(
        training::preflight_u32(advanced, "sampleEvery", 99).unwrap(),
        0
    );
    assert_eq!(
        training::preflight_u32(advanced, "omitted", 99).unwrap(),
        99
    );
    assert_eq!(
        training::training_output_scope(json!({}).as_object().unwrap()).unwrap(),
        "project"
    );
    assert!(!submit.contains_key("dryRun"));
}

#[test]
fn active_memory_caps_reject_invalid_values_instead_of_lowering_to_absence() {
    let target = training::flux3::target(false);
    for (key, value) in [
        ("memoryLimitBytes", json!(0)),
        ("memoryLimitBytes", json!(-1)),
        ("memoryLimitBytes", json!("18446744073709551616")),
        ("memoryLimitFraction", json!(1.00000000001_f64)),
        ("memoryLimitFraction", json!(1e-100_f64)),
        ("memoryLimitFraction", json!("NaN")),
    ] {
        let mut submit = submission(&target);
        submit["config"]["advanced"][key] = value;
        let error = training::validate_shape("training", &submit).unwrap_err();
        assert!(error.field.ends_with(key), "{error:?}");
    }
}

#[test]
fn authoritative_target_facts_are_required_and_plan_identity_is_resolved() {
    let target = training::flux3::target(false);
    let plan = job(&target, serde_json::to_value(&target.defaults).unwrap());
    let catalog = json!({"trainingTargets": [target]})
        .as_object()
        .unwrap()
        .clone();
    training::validate("lora_train", &plan, &catalog).unwrap();
    assert!(training::validate("lora_train", &plan, &Default::default()).is_err());
}

#[test]
fn portable_resolution_matches_native_legacy_defaults_and_preserves_authored_snapshot() {
    let mut target = training::flux3::target(false);
    // The target-independent generic mapper receives this legacy shape; source-family validation
    // still owns target-specific omissions and does not seed the snapshot from current defaults.
    target.defaults.advanced.clear();
    let legacy = training::resolve_advanced(&target.defaults.advanced).unwrap();
    assert_eq!(legacy.train_dtype, "bf16");
    assert_eq!(legacy.lr_scheduler, "constant");
    assert_eq!(legacy.decompose_factor, -1);
    assert_eq!(legacy.timestep_type, "sigmoid");
    assert!(!legacy.gradient_checkpointing);
    assert!(legacy.cache_latents && legacy.cache_text_embeddings);
    assert_eq!(legacy.sample_every, 0);
    assert_eq!(legacy.sample_steps, 20);
    assert_eq!(legacy.sample_count, 4);
    assert_eq!(legacy.output_scope, "project");
    assert_eq!(legacy.requested_gpu, "auto");
    let target = iris::iris_generation_target();
    let authored = submission(&target);
    let original = authored.clone();
    let effective = training::resolve_payload("training", &authored, &facts(&target)).unwrap();
    assert_eq!(authored, original);
    assert!(!authored.contains_key("dryRun"));
    assert_eq!(effective["dryRun"], true);
    assert_eq!(effective["config"]["advanced"]["cacheLatents"], true);
    assert_eq!(
        effective["config"]["advanced"]["memoryLimitBytes"],
        Value::Null
    );
    assert_eq!(
        training::moss_timestep_type(&Default::default(), "sigmoid".into()),
        "moss_stage3_v1"
    );
    assert_eq!(
        training::moss_model_options(&Default::default())["vae_posterior"],
        "posterior_mean_v1"
    );
}

#[test]
fn rectangle_carriers_use_one_geometry_parser_and_refuse_ambiguous_authoring() {
    let mut advanced = json!({"aspectRatioBuckets": [{"width":768,"height":1024,"repeats":3}]})
        .as_object()
        .unwrap()
        .clone();
    assert!(matches!(
        training::parse_training_bucket_config(&advanced).unwrap(),
        Some(training::ResolutionBucketConfig::AspectRatio(_))
    ));
    advanced.insert(
        "resolutionBuckets".into(),
        json!([{"resolution":512,"repeats":1}]),
    );
    assert!(training::parse_training_bucket_config(&advanced)
        .unwrap_err()
        .contains("both"));
    advanced.remove("resolutionBuckets");
    advanced["aspectRatioBuckets"][0]["width"] = json!(769);
    assert!(training::parse_training_bucket_config(&advanced).is_err());
}

#[test]
fn iris_fp16_survives_effective_submission_and_worker_plan() {
    let target = iris::iris_generation_target();
    let mut submit = submission(&target);
    submit["config"]["advanced"]["mixedPrecision"] = json!("fp16");
    let plan = job(&target, submit["config"].clone());
    let effective = training::resolve_payload("training", &submit, &facts(&target)).unwrap();
    let worker = training::resolve_payload("lora_train", &plan, &facts(&target)).unwrap();
    assert_eq!(effective["config"]["advanced"]["mixedPrecision"], "fp16");
    assert_eq!(
        worker["plan"]["config"]["advanced"]["mixedPrecision"],
        "fp16"
    );
    assert_eq!(training::train_dtype_for_kernel("other", "fp16"), "f32");
    let advanced = serde_json::json!({"mixedPrecision":"fp16"});
    assert_eq!(
        training::resolve_advanced_for_kernel(
            advanced.as_object().unwrap(),
            iris::IRIS_TRAINING_KERNEL
        )
        .unwrap()
        .train_dtype,
        "fp16"
    );
    assert_eq!(
        training::resolve_advanced_for_kernel(advanced.as_object().unwrap(), "other")
            .unwrap()
            .train_dtype,
        "f32"
    );

    assert_eq!(
        training::train_dtype_for_kernel(iris::IRIS_TRAINING_KERNEL, " FP16 "),
        "fp16"
    );
}

#[test]
fn iris_legacy_task_network_defaults_are_full_at_submit_plan_and_bare_config() {
    for target in [
        iris::depth::iris_depth_target(),
        iris::restore::iris_restore_target(),
        iris::iris_generation_target(),
    ] {
        let expected = if target.base_model == "iris_3b" {
            "lora"
        } else {
            "full"
        };
        for blank in [None, Some(json!("  "))] {
            let mut submit = submission(&target);
            let advanced = submit["config"]["advanced"].as_object_mut().unwrap();
            advanced.remove("networkType");
            if let Some(value) = blank {
                advanced.insert("networkType".into(), value);
            }
            let bare =
                training::resolve_advanced_for_model(advanced, &target.kernel, &target.base_model)
                    .unwrap();
            assert_eq!(bare.network_type, expected);
            assert_eq!(bare.full_finetune, expected == "full");
            let plan = job(&target, submit["config"].clone());
            assert_eq!(
                training::resolve_payload("training", &submit, &facts(&target)).unwrap()["config"]
                    ["advanced"]["networkType"],
                expected
            );
            assert_eq!(
                training::resolve_payload("lora_train", &plan, &facts(&target)).unwrap()["plan"]
                    ["config"]["advanced"]["networkType"],
                expected
            );
        }
    }
}

#[test]
fn sw7435_iris_opt8_options_validate_across_generation_depth_and_restore() {
    // Generation accepts repa_conditioning, optimizer_offload, and optimizer_precision.
    let gen_target = iris::iris_generation_target();
    let mut cfg = gen_target.defaults.clone();
    cfg.advanced["iris"]["repa_conditioning"] = json!("cached");
    cfg.advanced["iris"]["optimizer_offload"] = json!("cpu");
    cfg.advanced["iris"]["optimizer_precision"] = json!("int8");
    training::validate_training_config_for_target(&gen_target, &cfg)
        .expect("generation accepts OPT-8 and OPT-9 iris options");

    // Invalid values are refused.
    for (key, bad) in [
        ("repa_conditioning", json!("disk")),
        ("optimizer_offload", json!("nvme")),
        ("optimizer_precision", json!("fp16")),
    ] {
        let mut bad_cfg = gen_target.defaults.clone();
        bad_cfg.advanced["iris"][key] = bad;
        assert!(
            training::validate_training_config_for_target(&gen_target, &bad_cfg).is_err(),
            "generation must refuse invalid iris.{key}"
        );
    }

    // MLX refuses optimizer_offload = "cpu" while Candle accepts it across all three objectives.
    for (objective, target, bag_key) in [
        (
            iris::IrisObjective::Generation,
            iris::iris_generation_target(),
            "iris",
        ),
        (
            iris::IrisObjective::Depth,
            iris::depth::iris_depth_target(),
            "iris",
        ),
        (
            iris::IrisObjective::Restoration,
            iris::restore::iris_restore_target(),
            "iris_restore",
        ),
    ] {
        let mut offload_cfg = target.defaults.clone();
        offload_cfg.advanced[bag_key]["optimizer_offload"] = json!("cpu");
        training::validate_training_config_for_target(&target, &offload_cfg)
            .expect("target config validation accepts optimizer_offload = cpu");
        let mlx_refusal = iris::iris_optimizer_offload_refusal(objective, "mlx", &offload_cfg)
            .expect("MLX must refuse optimizer_offload = cpu");
        assert!(mlx_refusal.contains("MLX"), "{mlx_refusal}");
        assert!(
            iris::iris_optimizer_offload_refusal(objective, "candle", &offload_cfg).is_none(),
            "Candle/CUDA must allow optimizer_offload = cpu"
        );

        // Top-level optimizerPrecision contradicting nested optimizer_precision is refused.
        let mut contradict = target.defaults.clone();
        contradict
            .advanced
            .insert("optimizerPrecision".into(), json!("int8"));
        contradict.advanced[bag_key]["optimizer_precision"] = json!("fp32");
        assert!(
            training::validate_training_config_for_target(&target, &contradict).is_err(),
            "{}: contradicting optimizerPrecision vs {bag_key}.optimizer_precision must fail",
            target.id
        );
    }
}

#[test]
fn sw7436_qlora_and_optimizer_precision_defaults_opt_in_and_validation() {
    // Supported large DiT targets accept explicit qloraQuantizedBase = true (camelCase or
    // snake_case) and optional baseTier when opted in; defaults remain false / fp32.
    let qwen_target = training::TrainingTarget {
        id: "qwen_image_2_1_lora".into(),
        name: "Qwen Image 2.1 LoRA".into(),
        modality: training::TrainingModality::Image,
        output_kind: training::TrainingOutputKind::Lora,
        family: "qwen_image_2_1".into(),
        base_model: "qwen_image_2_1".into(),
        base_model_repo: Some("Qwen/Qwen-Image-2.1".into()),
        kernel: "qwen_image_2_1_lora".into(),
        defaults: iris::iris_generation_target().defaults,
        limits: Default::default(),
        ui: Default::default(),
        extra: Default::default(),
    };
    let mut base_cfg = qwen_target.defaults.clone();
    base_cfg.advanced.remove("iris");
    base_cfg
        .advanced
        .insert("networkType".into(), json!("lora"));

    // Defaults: qlora_quantized_base = false, optimizer_precision = "fp32", omitted from effective JSON.
    let resolved_default = training::resolve_advanced_for_model(
        &base_cfg.advanced,
        &qwen_target.kernel,
        &qwen_target.base_model,
    )
    .unwrap();
    assert!(!resolved_default.qlora_quantized_base);
    assert_eq!(resolved_default.optimizer_precision, "fp32");
    let serialized_default = serde_json::to_value(&resolved_default).unwrap();
    assert!(serialized_default.get("qloraQuantizedBase").is_none());
    assert!(serialized_default.get("optimizerPrecision").is_none());

    // Explicit QLoRA opt-in + baseTier = q4 + optimizerPrecision = int8.
    let mut opted_in = base_cfg.clone();
    opted_in
        .advanced
        .insert("qloraQuantizedBase".into(), json!(true));
    opted_in.advanced.insert("baseTier".into(), json!("q4"));
    opted_in
        .advanced
        .insert("optimizerPrecision".into(), json!("int8"));
    training::validate_training_config_for_target(&qwen_target, &opted_in)
        .expect("supported DiT accepts explicit QLoRA + baseTier + int8 optimizer");
    let resolved_opt_in = training::resolve_advanced_for_model(
        &opted_in.advanced,
        &qwen_target.kernel,
        &qwen_target.base_model,
    )
    .unwrap();
    assert!(resolved_opt_in.qlora_quantized_base);
    assert_eq!(resolved_opt_in.qlora_base_tier.as_deref(), Some("q4"));
    assert_eq!(resolved_opt_in.optimizer_precision, "int8");

    // Without qloraQuantizedBase = true, baseTier is still refused on non-H3 targets.
    let mut base_tier_without_qlora = base_cfg.clone();
    base_tier_without_qlora
        .advanced
        .insert("baseTier".into(), json!("q4"));
    assert!(
        training::validate_training_config_for_target(&qwen_target, &base_tier_without_qlora)
            .is_err()
    );

    // QLoRA cannot be combined with full fine-tuning.
    let mut full_qlora = opted_in.clone();
    full_qlora
        .advanced
        .insert("networkType".into(), json!("full"));
    assert!(training::validate_training_config_for_target(&qwen_target, &full_qlora).is_err());

    // Unsupported target (Iris) refuses qloraQuantizedBase = true.
    let iris_target = iris::iris_generation_target();
    let mut iris_qlora = iris_target.defaults.clone();
    iris_qlora
        .advanced
        .insert("qloraQuantizedBase".into(), json!(true));
    assert!(training::validate_training_config_for_target(&iris_target, &iris_qlora).is_err());

    // Contradicting camelCase vs snake_case aliases are refused.
    let mut contradict_qlora = base_cfg.clone();
    contradict_qlora
        .advanced
        .insert("qloraQuantizedBase".into(), json!(true));
    contradict_qlora
        .advanced
        .insert("qlora_quantized_base".into(), json!(false));
    assert!(
        training::validate_training_config_for_target(&qwen_target, &contradict_qlora).is_err()
    );

    let mut contradict_opt = base_cfg.clone();
    contradict_opt
        .advanced
        .insert("optimizerPrecision".into(), json!("int8"));
    contradict_opt
        .advanced
        .insert("optimizer_precision".into(), json!("fp32"));
    assert!(training::validate_training_config_for_target(&qwen_target, &contradict_opt).is_err());

    // Support matrix covers all 7 large DiT trainer families and rejects non-QLoRA families.
    for (kernel, base) in [
        ("qwen_image_2_1_lora", "qwen_image_2_1"),
        ("qwen_image_2_1_edit_lora", "qwen_image_2_1"),
        ("wan_lora", "wan_2_2"),
        ("wan_moe_lora", "wan_2_2_t2v_14b"),
        ("wan_moe_lora", "wan_2_2_i2v_14b"),
        ("ltx_mlx_lora", "ltx_2_3"),
        ("ltx_mlx_lora", "ltx_2_5"),
        ("sd3_lora", "sd3_5_large"),
        ("sd3_lora", "sd3_5_medium"),
        ("krea_lora", "krea_2_raw"),
        ("z_image_lora", "z_image_turbo"),
        ("flux3_klein_lora", "flux3_klein_base"),
        ("flux3_klein_edit_lora", "flux3_klein_base"),
    ] {
        assert!(
            training::supports_qlora_quantized_base(kernel, base),
            "{kernel}/{base} must support QLoRA opt-in"
        );
    }
    for (kernel, base) in [
        ("sdxl_lora", "sdxl"),
        ("kolors_lora", "kolors"),
        ("anima_lora", "anima_base"),
        ("moss_image_lora", "moss_image_base"),
        ("iris_train", "iris_3b"),
        ("krea_control", "krea_2_raw"),
        ("minimax_h3_image_lora", "minimax_h3_image"),
    ] {
        assert!(
            !training::supports_qlora_quantized_base(kernel, base),
            "{kernel}/{base} must NOT support QLoRA opt-in"
        );
    }
}
