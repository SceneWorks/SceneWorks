//! Actual exported model facts through the exact portable/native owner. Metadata only.
use sceneworks_core::{options, options_context, registry::builtin_model_spec, request_validation};
use serde_json::{json, Value};

fn facts(id: &str, mode: &str) -> Value {
    options_context::for_model(
        builtin_model_spec(id).expect("shipped model"),
        "mlx",
        mode,
        None,
    )
    .model
}
fn compare(
    kind: &str,
    payload: Value,
    entry: Value,
) -> Result<(), options::request_validation::ValidationRefusal> {
    let payload = payload.as_object().unwrap();
    let entry = entry.as_object().unwrap();
    let portable = options::request_validation::validate(kind, payload, entry);
    assert_eq!(portable, request_validation::validate(kind, payload, entry));
    portable
}

#[test]
fn strict_raw_image_integers_and_numeric_string_steps_do_not_disappear() {
    let entry = facts("flux_dev", "text_to_image");
    let valid =
        json!({"projectId":"p","model":"flux_dev","prompt":"a tree","advanced":{"steps":"20"}});
    compare("image", valid.clone(), entry.clone()).unwrap();
    for (key, value, field) in [
        ("width", json!("1024"), "width"),
        ("count", json!(1.5), "count"),
        ("advanced", json!({"steps":"oops"}), "advanced.steps"),
        ("referenceAssetIds", json!(["a", 17]), "referenceAssetIds"),
    ] {
        let mut request = valid.clone();
        request[key] = value;
        let refusal = compare("image", request, entry.clone()).unwrap_err();
        assert_eq!(refusal.code, "invalid_generation_option");
        assert_eq!(refusal.field, field);
        assert_eq!(refusal.context["model"], "flux_dev");
    }
}

#[test]
fn defaults_and_capabilities_come_from_real_model_facts() {
    let entry = facts("flux_dev", "text_to_image");
    let payload = json!({"projectId":"p","model":"flux_dev","prompt":"a tree"});
    let resolved = options::request_validation::resolve(
        "image",
        payload.as_object().unwrap(),
        entry.as_object().unwrap(),
    )
    .unwrap();
    let mut native = payload.as_object().unwrap().clone();
    native.insert("modelManifestEntry".into(), entry);
    let request = sceneworks_core::image_request::ImageRequest::from_payload(&native);
    assert_eq!(resolved["width"], request.width);
    assert_eq!(resolved["height"], request.height);
    assert_eq!(resolved["count"], request.count);
    assert!(payload.get("count").is_none());
    let mut supported_low_res = payload.clone();
    supported_low_res["advanced"] = json!({"lowResStart":{"version":1,"k":2,"scale":0.5}});
    compare(
        "image",
        supported_low_res,
        facts("flux_dev", "text_to_image"),
    )
    .expect("flux_dev supports lowResStart");

    let mut invalid_low_res_k = payload.clone();
    invalid_low_res_k["advanced"] =
        json!({"steps":4,"lowResStart":{"version":1,"k":4,"scale":0.5}});
    assert_eq!(
        compare(
            "image",
            invalid_low_res_k,
            facts("flux_dev", "text_to_image")
        )
        .unwrap_err()
        .field,
        "advanced.lowResStart.k"
    );

    let unsupported = json!({
        "projectId": "p",
        "model": "flux3_klein",
        "prompt": "a tree",
        "advanced": {"lowResStart":{"version":1,"k":2,"scale":0.5}}
    });
    assert_eq!(
        compare("image", unsupported, facts("flux3_klein", "text_to_image"))
            .unwrap_err()
            .field,
        "advanced.lowResStart"
    );
}

#[test]
fn video_limits_apply_before_tolerant_worker_parsing() {
    let entry = facts("ltx_2_5", "text_to_video");
    let valid = json!({"projectId":"p","model":"ltx_2_5","mode":"text_to_video","prompt":"a tree"});
    compare("video", valid.clone(), entry.clone()).unwrap();
    for (key, value, field) in [
        ("duration", json!(30), "duration"),
        ("fps", json!(60), "fps"),
        (
            "referenceAudioAssetIds",
            json!(["sound"]),
            "referenceAssetIds",
        ),
        (
            "sourceClipAssetIds",
            json!(["clip", 7]),
            "sourceClipAssetIds",
        ),
    ] {
        let mut request = valid.clone();
        request[key] = value;
        assert_eq!(
            compare("video", request, entry.clone()).unwrap_err().field,
            field
        );
    }
}

/// SW-7523: video NAG is admitted from the model's declared per-mode capability, refused with the
/// typed reason elsewhere, and keeps CFG off.
#[test]
fn video_nag_follows_each_modes_declared_capability() {
    let nag = json!({"negativePrompt":"flicker, warped hands","phi":4,"tau":2.5,"alpha":0.25});
    // LTX-2.5 (distilled on Candle, base on MLX): CFG is off by default, so NAG runs as authored.
    let entry = facts("ltx_2_5", "text_to_video");
    assert!(entry["nagModes"]["text_to_video"].is_object());
    let ltx = json!({"projectId":"p","model":"ltx_2_5","mode":"text_to_video","prompt":"a tree",
                     "advanced":{"nag":nag}});
    compare("video", ltx.clone(), entry.clone()).unwrap();
    let resolved = options::request_validation::resolve(
        "video",
        ltx.as_object().unwrap(),
        entry.as_object().unwrap(),
    )
    .unwrap();
    assert_eq!(resolved["advanced"]["nag"], nag);

    // Wan 2.2 TI2V-5B defaults to CFG 5: NAG needs the CFG-off guidance 1.
    let entry = facts("wan_2_2", "text_to_video");
    let mut wan = json!({"projectId":"p","model":"wan_2_2","mode":"text_to_video","prompt":"a tree",
                         "advanced":{"nag":nag}});
    let refusal = compare("video", wan.clone(), entry.clone()).unwrap_err();
    assert_eq!(refusal.field, "advanced.nag");
    assert!(refusal.detail.contains("CFG off"), "{}", refusal.detail);
    wan["advanced"]["guidanceScale"] = json!(1);
    compare("video", wan.clone(), entry.clone()).unwrap();
    // The ordinary CFG negative prompt has no effect at CFG off and is refused beside NAG.
    wan["negativePrompt"] = json!("blurry");
    assert_eq!(
        compare("video", wan.clone(), entry.clone())
            .unwrap_err()
            .field,
        "negativePrompt"
    );
    // An inactive config is NAG off, even beside CFG on.
    let off = json!({"projectId":"p","model":"wan_2_2","mode":"text_to_video","prompt":"a tree",
                     "advanced":{"nag":{"phi":0},"guidanceScale":5}});
    compare("video", off, entry).unwrap();

    // A selected checkpoint variant whose engines declare no NAG (LTX-2.5 dev): refused with the
    // typed reason, never ignored. Every shipped video model declares NAG on its default variant
    // since SW-F407 retired SVD.
    let entry = facts("ltx_2_5", "text_to_video");
    assert_eq!(entry["nagVariants"]["variants"]["dev"], json!({}));
    let dev = json!({"projectId":"p","model":"ltx_2_5","mode":"text_to_video","prompt":"a tree",
                     "advanced":{"transformerVariant":"dev","useDistillLora":true,"nag":nag}});
    let refusal = compare("video", dev, entry).unwrap_err();
    assert_eq!(refusal.field, "advanced.nag");
    assert!(refusal.detail.contains("unsupported"), "{}", refusal.detail);
}

/// SW-7523 AC2: the Krea accelerator regime (Raw + an accelerator-role LoRA, plain text-to-image)
/// still runs NAG without an authored guidance, derived from declared data rather than the id.
#[test]
fn krea_raw_accelerator_regime_is_derived_from_declared_facts() {
    let entry = facts("krea_2_raw", "text_to_image");
    let nag = json!({"negativePrompt":"eyeglasses"});
    let accelerated = json!({"projectId":"p","model":"krea_2_raw","prompt":"a portrait",
        "loras":[{"id":"krea2_turbo_accel","family":"krea_2","role":"accelerator","weight":1.0}],
        "advanced":{"nag":nag}});
    compare("image", accelerated.clone(), entry.clone()).unwrap();
    // Without the accelerator Raw runs its true-CFG default, so NAG needs CFG off.
    let mut plain = accelerated.clone();
    plain.as_object_mut().unwrap().remove("loras");
    let refusal = compare("image", plain.clone(), entry.clone()).unwrap_err();
    assert!(refusal.detail.contains("CFG off"), "{}", refusal.detail);
    plain["advanced"]["guidanceScale"] = json!(0);
    compare("image", plain, entry).unwrap();
    // Krea 2 Turbo's own route defaults to CFG off.
    let turbo = json!({"projectId":"p","model":"krea_2_turbo","prompt":"a portrait",
                       "advanced":{"nag":nag}});
    compare("image", turbo, facts("krea_2_turbo", "text_to_image")).unwrap();
}

/// SW-7523: image NAG on the real exported facts. Strict control (the Kolors / FLUX.1 / FLUX.2
/// control lanes) is refused before enqueue naming the carrier; the identity lanes whose models
/// declare no NAG (InstantID, PuLID-FLUX) are refused by that missing capability; the Detail lane
/// refuses by kind; text-to-image, plain edit, img2img and IP-Adapter reference shapes on models
/// declaring NAG are admitted (their worker lanes forward it).
#[test]
fn image_nag_refuses_strict_control_and_undeclared_routes_before_enqueue() {
    let nag = json!({"negativePrompt":"watermark"});
    let pose = json!([{"keypoints":[[0.5,0.2,1.0]]}]);
    for (model, payload, carrier) in [
        (
            "kolors",
            json!({"mode":"text_to_image","advanced":{"poses":pose,"guidanceScale":1}}),
            "advanced.poses",
        ),
        (
            "flux_dev",
            json!({"mode":"text_to_image","advanced":{"poses":pose}}),
            "advanced.poses",
        ),
        (
            "flux_dev",
            json!({"mode":"text_to_image","sourceAssetId":"photo","advanced":{"controlMode":"canny"}}),
            "advanced.controlMode",
        ),
        (
            "flux2_dev",
            json!({"mode":"text_to_image","advanced":{"poses":pose}}),
            "advanced.poses",
        ),
        (
            "flux2_dev",
            json!({"mode":"text_to_image","advanced":{"controlImage":"pose_map"}}),
            "advanced.controlImage",
        ),
    ] {
        let entry = facts(model, "text_to_image");
        assert!(entry["nag"].is_object(), "{model} declares NAG");
        let mut request = payload.clone();
        request["projectId"] = json!("p");
        request["model"] = json!(model);
        request["prompt"] = json!("a portrait");
        request["advanced"]["nag"] = nag.clone();
        let refusal = compare("image", request, entry).unwrap_err();
        assert_eq!(refusal.field, "advanced.nag", "{model} {carrier}");
        assert_eq!(
            refusal.context["blockingConditioning"], carrier,
            "{model}: {}",
            refusal.detail
        );
        assert!(refusal.detail.starts_with(model), "{}", refusal.detail);
    }

    for model in ["instantid_realvisxl", "pulid_flux_dev"] {
        let entry = facts(model, "character_image");
        assert!(entry.get("nag").is_none(), "{model} declares no NAG");
        let request = json!({"projectId":"p","model":model,"mode":"character_image",
            "prompt":"a portrait","referenceAssetId":"face","advanced":{"nag":nag,"guidanceScale":1}});
        let refusal = compare("image", request, entry).unwrap_err();
        assert_eq!(refusal.field, "advanced.nag", "{model}");
        assert!(refusal.detail.contains("unsupported"), "{}", refusal.detail);
    }

    let detail = json!({"projectId":"p","model":"flux_dev","sourceAssetId":"source",
        "advanced":{"nag":nag}});
    let refusal = compare("imageDetail", detail, facts("flux_dev", "text_to_image")).unwrap_err();
    assert_eq!(refusal.field, "advanced.nag");
    assert!(
        refusal.detail.ends_with("for imageDetail requests"),
        "{}",
        refusal.detail
    );

    for (model, payload) in [
        ("flux_dev", json!({"mode":"text_to_image"})),
        (
            "sdxl",
            json!({"mode":"edit_image","sourceAssetId":"source","advanced":{"guidanceScale":1}}),
        ),
        (
            "z_image_turbo",
            json!({"mode":"text_to_image","referenceAssetId":"start","advanced":{"strength":0.6}}),
        ),
        (
            "sdxl",
            json!({"mode":"character_image","referenceAssetId":"face","advanced":{"guidanceScale":1}}),
        ),
        (
            "kolors",
            json!({"mode":"character_image","referenceAssetId":"face","advanced":{"guidanceScale":1}}),
        ),
    ] {
        let mode = payload["mode"].as_str().unwrap().to_owned();
        let mut request = payload.clone();
        request["projectId"] = json!("p");
        request["model"] = json!(model);
        request["prompt"] = json!("a portrait");
        if request.get("advanced").is_none() {
            request["advanced"] = json!({});
        }
        request["advanced"]["nag"] = nag.clone();
        compare("image", request, facts(model, &mode))
            .unwrap_or_else(|refusal| panic!("{model} {mode}: {refusal:?}"));
    }
}

#[test]
fn independent_pose_budget_and_moss_positive_embeddings_remain_supported() {
    let mut request = json!({"projectId":"p","model":"flux_dev","prompt":"poses","advanced":{"poses":vec![json!({"keypoints":vec![json!([0.123456789,0.987654321,1.0]);128]});64]}});
    options::request_validation::validate_shape("image", request.as_object().unwrap()).unwrap();
    request["advanced"]["poses"]
        .as_array_mut()
        .unwrap()
        .push(json!({}));
    assert!(
        options::request_validation::validate_shape("image", request.as_object().unwrap()).is_err()
    );
    let tensor = json!({"projectId":"p","model":"moss_image_base","mode":"edit_image","prompt":"","advanced":{"mossImageAdvanced":{"positive":{"values":{"assetId":"tensor","sha256":"a"}}}}});
    options::request_validation::validate_shape("image", tensor.as_object().unwrap()).unwrap();
}

#[test]
fn absent_image_reference_cap_is_not_the_video_default() {
    assert_eq!(
        options::image_limits::image_reference_limit_error("custom", 99, &Default::default()),
        None
    );
    let caps = options::video_request::reference_caps(&Default::default());
    assert_eq!((caps.images, caps.clips, caps.audio), (8, 8, 0));
}

#[test]
fn portable_corpus_model_facts_are_actual_exports() {
    let corpus: Value = serde_json::from_str(include_str!(
        "../../sceneworks-options/tests/fixtures/validation_corpus.json"
    ))
    .unwrap();
    for (id, entry) in corpus["modelFacts"].as_object().unwrap() {
        if id == "z_image_turbo_lora" || id == "krea_2_control" {
            let target = sceneworks_core::training::effective_training_targets_for_candle(
                id == "krea_2_control",
            )
            .targets
            .into_iter()
            .find(|target| target.id == *id)
            .unwrap();
            assert_eq!(serde_json::to_value(target).unwrap(), *entry);
            continue;
        }
        if id == "vectorPrompt" {
            assert_eq!(entry["raster"], corpus["modelFacts"]["flux_dev"]);
            assert_eq!(entry["vector"], corpus["modelFacts"]["starvector_1b"]);
            continue;
        }
        let mode = match entry["type"].as_str().unwrap() {
            "image" => "text_to_image",
            "video" => "text_to_video",
            "audio" => "text_to_speech",
            "vector" => "image_to_svg",
            _ => unreachable!(),
        };
        assert_eq!(
            &facts(id, mode),
            entry,
            "model facts must be regenerated from the actual ModelSpec: {id}"
        );
    }
}

#[test]
fn route_facts_are_compiled_and_ignore_live_availability() {
    let mut forged = json!({"id":"custom-video","optionRouteFacts":{"videoMlxRouted":true}});
    sceneworks_core::registry::project_option_route_facts(&mut forged);
    assert!(forged.get("optionRouteFacts").is_none());
    let mut entry = facts("ltx_2_5", "text_to_video");
    let trusted = entry["optionRouteFacts"].clone();
    entry["optionRouteFacts"] = json!({"videoMlxRouted":false});
    sceneworks_core::registry::project_option_route_facts(&mut entry);
    assert_eq!(entry["optionRouteFacts"], trusted);
    let payload = json!({"projectId":"p","model":"ltx_2_5","mode":"text_to_video","prompt":"tree"});
    let before = options::request_validation::resolve(
        "video",
        payload.as_object().unwrap(),
        entry.as_object().unwrap(),
    )
    .unwrap();
    entry["installed"] = json!(false);
    entry["usable"] = json!(false);
    entry["installState"] = json!("missing");
    entry["availability"] = json!({"device":"unavailable"});
    assert_eq!(
        before,
        options::request_validation::resolve(
            "video",
            payload.as_object().unwrap(),
            entry.as_object().unwrap()
        )
        .unwrap()
    );
}

#[test]
fn portable_video_refusal_agrees_with_native_lane_owner() {
    use sceneworks_core::{contracts::JobType, jobs_store::video_request_is_claimable_by_any_lane};
    for (model, mode, expected) in [
        ("ltx_2_5", "text_to_video", true),
        ("wan_2_2_i2v_14b", "first_last_frame", false),
    ] {
        let entry = facts(model, mode);
        let mut payload = json!({"projectId":"p","model":model,"mode":mode,"prompt":"tree"});
        if mode == "first_last_frame" {
            payload["sourceAssetId"] = json!("first");
            payload["lastFrameAssetId"] = json!("last");
        }
        payload["modelManifestEntry"] = entry.clone();
        assert_eq!(
            video_request_is_claimable_by_any_lane(
                &JobType::VideoGenerate,
                payload.as_object().unwrap()
            ),
            expected
        );
        let decision = compare("video", payload, entry);
        assert_eq!(decision.is_ok(), expected);
        if let Err(error) = decision {
            assert_eq!(error.field, "mode");
        }
    }
}

#[test]
fn effective_defaults_do_not_fabricate_unsupported_family_controls() {
    for model in ["moss_image_base", "moss_image_sft", "supra2_img"] {
        let entry = facts(model, "text_to_image");
        let payload = json!({"projectId":"p","model":model,"prompt":"tree"});
        let resolved = options::request_validation::resolve(
            "image",
            payload.as_object().unwrap(),
            entry.as_object().unwrap(),
        )
        .unwrap();
        assert!(resolved["advanced"].get("flashAttn").is_none());
        sceneworks_core::moss_image::native_request(&resolved, entry.as_object().unwrap()).unwrap();
        sceneworks_core::supra2::validate_request(&resolved, entry.as_object().unwrap()).unwrap();
    }
}

#[test]
fn flash_attention_is_accepted_but_never_injected_into_effective_options() {
    // SW-7276: `advanced.flashAttn` is accepted for non-MOSS image families, but an absent value
    // stays absent so an unchanged job's effective payload (replay digests, recipe identity) does
    // not move; the worker treats absent as on. An authored value is kept.
    for model in ["flux_dev", "qwen_image_2_1", "flux3_klein"] {
        let entry = facts(model, "text_to_image");
        let entry = entry.as_object().unwrap();
        let bare = json!({"projectId":"p","model":model,"prompt":"tree"});
        let resolved =
            options::request_validation::resolve("image", bare.as_object().unwrap(), entry)
                .unwrap();
        assert!(resolved["advanced"].get("flashAttn").is_none(), "{model}");
        let authored =
            json!({"projectId":"p","model":model,"prompt":"tree","advanced":{"flashAttn":false}});
        let resolved =
            options::request_validation::resolve("image", authored.as_object().unwrap(), entry)
                .unwrap();
        assert_eq!(resolved["advanced"]["flashAttn"], json!(false), "{model}");
    }
}

/// The only promptless video model (SVD) was retired (SW-7541), so every shipped video model
/// requires a prompt — and neither a forged payload flag nor forged entry facts can waive it.
#[test]
fn shared_video_prompt_is_required_and_cannot_be_waived() {
    use sceneworks_core::{options_context, registry::builtin_model_spec, request_validation};
    let model = options_context::for_model(
        builtin_model_spec("ltx_2_5").unwrap(),
        "candle",
        "text_to_video",
        None,
    )
    .model;
    let payload =
        serde_json::json!({"projectId":"p","model":"ltx_2_5","mode":"text_to_video","prompt":""});
    let mut forged_facts = model.clone();
    forged_facts["promptless"] = serde_json::json!(true);
    for facts in [model.clone(), forged_facts, serde_json::json!({})] {
        let error = request_validation::resolve(
            "video",
            payload.as_object().unwrap(),
            facts.as_object().unwrap(),
        )
        .unwrap_err();
        assert_eq!(error.field, "prompt");
    }
    let mut forged = payload.clone();
    forged["promptless"] = serde_json::json!(true);
    assert_eq!(
        request_validation::resolve(
            "video",
            forged.as_object().unwrap(),
            model.as_object().unwrap()
        )
        .unwrap_err()
        .field,
        "prompt"
    );
    let mut oversized = payload.clone();
    oversized["prompt"] = serde_json::json!("x".repeat(4001));
    assert_eq!(
        request_validation::validate_shape("video", oversized.as_object().unwrap())
            .unwrap_err()
            .field,
        "prompt"
    );
}

/// A model that declares a long encoder window takes prompts as long as that window, instead of the
/// flat 4,000-character cap that refused MiniMax-H3-Image prompts its 4,096-token encoder reads in
/// full. A model with no declared window keeps the 4,000 cap.
#[test]
fn image_prompt_ceiling_follows_the_declared_token_window() {
    let h3 = facts("minimax_h3_image", "text_to_image");
    assert_eq!(
        sceneworks_core::image_prompt_char_limit(h3.as_object().unwrap()),
        sceneworks_core::MAX_IMAGE_PROMPT_CHARS
    );
    let long = "x".repeat(10_000);
    compare(
        "image",
        json!({"projectId":"p","model":"minimax_h3_image","prompt":long}),
        h3.clone(),
    )
    .expect("a 10,000-character prompt fits H3-Image's 4,096-token window");
    let over = "x".repeat(sceneworks_core::MAX_IMAGE_PROMPT_CHARS + 1);
    assert_eq!(
        compare(
            "image",
            json!({"projectId":"p","model":"minimax_h3_image","prompt":over}),
            h3,
        )
        .unwrap_err()
        .field,
        "prompt"
    );

    let flux = facts("flux_dev", "text_to_image");
    assert_eq!(
        sceneworks_core::image_prompt_char_limit(flux.as_object().unwrap()),
        sceneworks_core::MAX_PROMPT_CHARS
    );
    let refusal = compare(
        "image",
        json!({"projectId":"p","model":"flux_dev","prompt":"x".repeat(4001)}),
        flux,
    )
    .unwrap_err();
    assert_eq!(refusal.field, "prompt");
    assert_eq!(
        refusal.detail,
        "prompt must be between 1 and 4000 characters"
    );
}

/// SW-6132: `advanced.lossyAttention` is validated against the catalog's `lossyAttention`
/// capability, which `sceneworks-core` projects from the checked-in copy of inference's
/// `SHARED_ATTENTION_ROUTING` (the candle worker's test pins the copy to the linked table).
#[test]
fn lossy_attention_is_admitted_only_where_the_shared_routing_serves_it() {
    let int8 = json!({ "int8": {} });
    let sol = json!({ "sol": { "topkRatio": 0.5 } });
    let resolve = |model: &str, lossy: &Value| {
        let entry = facts(model, "text_to_image");
        let payload = json!({"projectId":"p","model":model,"prompt":"tree",
                             "advanced":{"lossyAttention": lossy}});
        options::request_validation::resolve(
            "image",
            payload.as_object().unwrap(),
            entry.as_object().unwrap(),
        )
    };
    for model in ["krea_2_turbo", "flux_dev"] {
        let capability = &facts(model, "text_to_image")["lossyAttention"];
        assert_eq!(capability["int8"]["served"], json!(true), "{model}");
        assert_eq!(capability["sol"]["served"], json!(true), "{model}");
        for lossy in [&int8, &sol] {
            let resolved = resolve(model, lossy).unwrap_or_else(|e| panic!("{model}: {e:?}"));
            // The effective options carry the same configuration, with inference's defaults
            // materialized for the requested kernel (and nothing for the one not requested).
            let parse = options::lossy_attention::parse_wire_value;
            let effective = parse(&resolved["advanced"]["lossyAttention"]).unwrap();
            let authored = parse(lossy).unwrap();
            assert_eq!(effective.int8.is_some(), authored.int8.is_some(), "{model}");
            assert_eq!(effective.sol.is_some(), authored.sol.is_some(), "{model}");
            if let (Some(effective), Some(authored)) = (effective.int8, authored.int8) {
                assert_eq!(effective.pv_precision(), authored.pv_precision(), "{model}");
                assert_eq!(effective.k_centering(), authored.k_centering(), "{model}");
            }
            if let (Some(effective), Some(authored)) = (effective.sol, authored.sol) {
                assert_eq!(
                    effective.selection().unwrap(),
                    authored.selection().unwrap()
                );
                assert_eq!(effective.sink_blocks(), authored.sink_blocks());
                assert_eq!(effective.sink_q(), authored.sink_q());
                assert_eq!(effective.tail(), authored.tail());
                assert_eq!(
                    effective.query_chunk_blocks(),
                    authored.query_chunk_blocks()
                );
            }
        }
    }
    // INT8 only: block-causal attention gives Sol-Attn no self-attention to route.
    assert!(resolve("qwen_image_2_1", &int8).is_ok());
    let refused = resolve("qwen_image_2_1", &sol).unwrap_err();
    assert_eq!(refused.field, "advanced.lossyAttention.sol");
    assert!(
        refused.detail.contains("block-causally"),
        "{}",
        refused.detail
    );
    // Neither: 256-wide heads.
    let refused = resolve("ideogram_4", &int8).unwrap_err();
    assert!(refused.detail.contains("256-wide"), "{}", refused.detail);
    // MOSS-Image: INT8 only, and only for text to image (edits run their own exact attention).
    for model in ["moss_image_base", "moss_image_sft"] {
        assert!(resolve(model, &int8).is_ok(), "{model}");
        let refused = resolve(model, &sol).unwrap_err();
        assert_eq!(refused.field, "advanced.lossyAttention.sol");
        assert!(refused.detail.contains("mosaics"), "{}", refused.detail);
    }
    // Bespoke attention: no capability is projected, so the option is refused.
    for model in ["sana_1600m", "supra2_img"] {
        assert!(
            facts(model, "text_to_image")
                .get("lossyAttention")
                .is_none(),
            "{model}"
        );
        assert!(resolve(model, &int8).is_err(), "{model}");
    }
    // Out of range is a shape refusal whatever the model.
    let refused = resolve("krea_2_turbo", &json!({ "sol": { "topkRatio": 0 } })).unwrap_err();
    assert_eq!(refused.field, "advanced.lossyAttention.sol.topkRatio");
    // Absent stays absent (no injected default).
    let entry = facts("krea_2_turbo", "text_to_image");
    let bare = json!({"projectId":"p","model":"krea_2_turbo","prompt":"tree"});
    let resolved = options::request_validation::resolve(
        "image",
        bare.as_object().unwrap(),
        entry.as_object().unwrap(),
    )
    .unwrap();
    assert!(resolved["advanced"].get("lossyAttention").is_none());
}

/// SW-6132: the typed image request carries the option to the worker unchanged, and the
/// provider wire (the recipe's raw settings) records it.
#[test]
fn lossy_attention_round_trips_through_the_typed_image_request() {
    let entry = facts("krea_2_turbo", "text_to_image");
    let lossy = json!({ "int8": { "pvPrecision": "int8", "kCentering": "always" } });
    let payload = json!({"projectId":"p","model":"krea_2_turbo","prompt":"tree",
                         "advanced":{"lossyAttention": lossy}});
    let resolved = options::request_validation::resolve(
        "image",
        payload.as_object().unwrap(),
        entry.as_object().unwrap(),
    )
    .unwrap();
    let request = sceneworks_core::image_request::ImageRequest::from_resolved(
        payload.as_object().unwrap(),
        &resolved,
    )
    .unwrap();
    let wire = request.lossy_attention().expect("typed lossy attention");
    assert_eq!(serde_json::to_value(wire).unwrap(), lossy);
    assert_eq!(request.effective_advanced_wire()["lossyAttention"], lossy);
}

/// SW-6132: video models take the option per engine; the capability is every mode's engines.
#[test]
fn lossy_attention_is_validated_for_video_models() {
    let entry = facts("wan_2_2", "text_to_video");
    assert_eq!(entry["lossyAttention"]["sol"]["served"], json!(true));
    let payload = json!({"projectId":"p","model":"wan_2_2","prompt":"a fox","mode":"text_to_video",
                         "advanced":{"lossyAttention":{"sol":{"topkRatio":0.25}}}});
    options::request_validation::validate(
        "video",
        payload.as_object().unwrap(),
        entry.as_object().unwrap(),
    )
    .unwrap();
    let request = sceneworks_core::video_request::VideoRequest::from_resolved(
        payload.as_object().unwrap(),
        payload.as_object().unwrap(),
    )
    .unwrap();
    let bound = request.options().lossy_attention.as_ref().expect("bound");
    assert_eq!(bound.value.sol.unwrap().topk_ratio, Some(0.25));
}

#[test]
fn moss_modes_and_sampling_choices_resolve_through_the_full_public_gate() {
    let entry = facts("moss_image_sft", "text_to_image");
    for (mode, steps, guidance) in [
        ("off", 50, 3.0),
        ("unmerged_bf16", 8, 0.0),
        ("full_fp32", 8, 0.0),
        ("turbo4_bf16", 4, 1.0),
        ("turbo4_fp32", 4, 1.0),
    ] {
        let payload = json!({"projectId":"p","model":"moss_image_sft","prompt":"a sign","advanced":{"mossImage":{"acceleration":mode}}});
        let resolved = options::request_validation::resolve(
            "image",
            payload.as_object().unwrap(),
            entry.as_object().unwrap(),
        )
        .unwrap();
        assert_eq!(resolved["advanced"]["steps"], steps, "{mode}");
        assert_eq!(resolved["advanced"]["guidanceScale"], guidance, "{mode}");
        sceneworks_core::moss_image::native_request(&resolved, entry.as_object().unwrap()).unwrap();
    }
    for sampler in ["euler", "er_sde"] {
        for scheduler in [
            "moss_training_grid",
            "simple",
            "beta",
            "normal",
            "sgm_uniform",
        ] {
            let payload = json!({"projectId":"p","model":"moss_image_sft","prompt":"a sign","width":2048,"height":2048,"advanced":{"sampler":sampler,"scheduler":scheduler}});
            options::request_validation::resolve(
                "image",
                payload.as_object().unwrap(),
                entry.as_object().unwrap(),
            )
            .unwrap();
        }
    }
    for scheduler in ["karras", "exponential"] {
        let payload = json!({"projectId":"p","model":"moss_image_sft","prompt":"a sign","advanced":{"scheduler":scheduler}});
        assert!(options::request_validation::resolve(
            "image",
            payload.as_object().unwrap(),
            entry.as_object().unwrap()
        )
        .is_err());
    }
    let payload = json!({"projectId":"p","model":"moss_image_base","prompt":"a sign","advanced":{"mossImage":{"acceleration":"turbo4_fp32"}}});
    assert!(options::request_validation::resolve(
        "image",
        payload.as_object().unwrap(),
        facts("moss_image_base", "text_to_image")
            .as_object()
            .unwrap()
    )
    .is_err());
}

#[test]
fn chained_denoise_passes_parity_with_gen_core_and_m10_witness_across_all_boundaries() {
    use sceneworks_options::chained_denoise_passes::{
        ChainedDenoisePassesWireConfig, WholeJobWorkIssueCode as OptCode,
        WholeJobWorkLimits as OptLimits,
    };

    // 1. Exact v1 limits parity between portable sceneworks-options and native gen-core.
    let opt_limits = OptLimits::v1();
    let core_limits = gen_core::WholeJobWorkLimits::v1();
    assert_eq!(opt_limits.version, core_limits.version);
    assert_eq!(
        opt_limits.max_authored_passes,
        core_limits.max_authored_passes
    );
    assert_eq!(
        opt_limits.max_total_passes_per_sample,
        core_limits.max_total_passes_per_sample
    );
    assert_eq!(
        opt_limits.max_expanded_passes,
        core_limits.max_expanded_passes
    );
    assert_eq!(
        opt_limits.max_executed_outer_steps,
        core_limits.max_executed_outer_steps
    );
    assert_eq!(
        opt_limits.max_solver_evaluations,
        core_limits.max_solver_evaluations
    );
    assert_eq!(
        opt_limits.max_endpoint_evaluations,
        core_limits.max_endpoint_evaluations
    );
    assert_eq!(
        opt_limits.max_retained_output_bytes,
        core_limits.max_retained_output_bytes
    );

    // 2. Exact typed issue code string parity across all 8 whole-job refusal codes.
    let pairs = [
        (
            OptCode::WholeJobWorkOverflow,
            gen_core::WholeJobWorkIssueCode::WholeJobWorkOverflow,
        ),
        (
            OptCode::WholeJobAuthoredPassesExceeded,
            gen_core::WholeJobWorkIssueCode::WholeJobAuthoredPassesExceeded,
        ),
        (
            OptCode::WholeJobTotalPassesExceeded,
            gen_core::WholeJobWorkIssueCode::WholeJobTotalPassesExceeded,
        ),
        (
            OptCode::WholeJobExpandedPassesExceeded,
            gen_core::WholeJobWorkIssueCode::WholeJobExpandedPassesExceeded,
        ),
        (
            OptCode::WholeJobExecutedStepsExceeded,
            gen_core::WholeJobWorkIssueCode::WholeJobExecutedStepsExceeded,
        ),
        (
            OptCode::WholeJobSolverEvaluationsExceeded,
            gen_core::WholeJobWorkIssueCode::WholeJobSolverEvaluationsExceeded,
        ),
        (
            OptCode::WholeJobEndpointEvaluationsExceeded,
            gen_core::WholeJobWorkIssueCode::WholeJobEndpointEvaluationsExceeded,
        ),
        (
            OptCode::WholeJobRetainedOutputBytesExceeded,
            gen_core::WholeJobWorkIssueCode::WholeJobRetainedOutputBytesExceeded,
        ),
    ];
    for (opt_code, core_code) in pairs {
        assert_eq!(opt_code.as_str(), core_code.as_str());
    }

    // 3. Exact serde wire round-trip parity between ChainedDenoisePassesWireConfig and
    //    gen_core::ChainedDenoisePassesSpec, including u64::MAX decimal-string explicit seed.
    let wire_json = json!({
        "version": 1,
        "passes": [
            {
                "pass_role": "pass_0",
                "steps": 12,
                "denoise": 1.0,
                "sampler": "euler",
                "scheduler": "simple",
                "seed_policy": { "kind": "explicit", "seed": "18446744073709551615" },
                "history": "reset"
            },
            {
                "pass_role": "pass_1",
                "steps": 8,
                "denoise": 0.45,
                "sampler": "heun",
                "transition": { "kind": "continue" },
                "history": "carry"
            }
        ]
    });
    let opt_wire: ChainedDenoisePassesWireConfig =
        serde_json::from_value(wire_json.clone()).expect("decodes in sceneworks-options");
    let core_spec: gen_core::ChainedDenoisePassesSpec = serde_json::from_value(
        serde_json::to_value(&opt_wire).unwrap(),
    )
    .expect("lowers directly into gen_core::ChainedDenoisePassesSpec with zero parallel schema");
    assert_eq!(core_spec.version, 1);
    assert_eq!(core_spec.passes.len(), 2);
    assert_eq!(
        core_spec.passes[0].seed_policy,
        Some(gen_core::ChainedDenoiseSeedPolicy::Explicit { seed: u64::MAX })
    );

    // 4. Shared validation & M10 witness consistency across portable (WASM), HTTP, shape/MCP,
    //    and native gen_core worker validator.
    let flux_entry = facts("flux_dev", "text_to_image");
    let valid_payload = json!({
        "projectId": "p",
        "model": "flux_dev",
        "prompt": "a lighthouse",
        "advanced": { "chainedDenoisePasses": wire_json }
    });
    compare("image", valid_payload, flux_entry.clone())
        .expect("flux_dev accepts valid chainedDenoisePasses");

    // Non-participating route refuses.
    let unsupported_payload = json!({
        "projectId": "p",
        "model": "flux3_klein",
        "prompt": "a lighthouse",
        "advanced": { "chainedDenoisePasses": wire_json }
    });
    let unsupported_err = compare(
        "image",
        unsupported_payload,
        facts("flux3_klein", "text_to_image"),
    )
    .expect_err("flux3_klein must refuse chainedDenoisePasses");
    assert_eq!(unsupported_err.field, "advanced.chainedDenoisePasses");

    // 17 authored passes -> whole_job_authored_passes_exceeded across shape/MCP, portable/WASM, HTTP, and gen_core!
    let seventeen_passes: Vec<Value> = (0..17)
        .map(|i| json!({ "pass_role": format!("pass_{i}"), "steps": 4, "denoise": 0.5 }))
        .collect();
    let over_authored = json!({
        "projectId": "p",
        "model": "flux_dev",
        "prompt": "a lighthouse",
        "advanced": {
            "chainedDenoisePasses": { "version": 1, "passes": seventeen_passes }
        }
    });
    let shape_err = request_validation::validate_shape("image", over_authored.as_object().unwrap())
        .expect_err("shape gate must refuse >16 authored passes");
    assert_eq!(shape_err.code, "whole_job_authored_passes_exceeded");
    let full_err = compare("image", over_authored, flux_entry.clone())
        .expect_err("full validation must refuse >16 authored passes");
    assert_eq!(full_err.code, "whole_job_authored_passes_exceeded");

    // Solver evaluations exceeded (4 samples * 16 passes * 180 steps * 2 heun stages * 3 PAG+CFG
    // = 69,120 + endpoint evals > 65,536, while expanded_passes = 64 <= 256 and
    // executed_outer_steps = 11,520 <= 16,384) must produce the EXACT same typed refusal code in
    // portable/WASM, HTTP, and gen_core worker validation!
    let heavy_passes: Vec<Value> = (0..16)
        .map(|i| {
            json!({
                "pass_role": format!("pass_{i}"),
                "steps": 180,
                "denoise": 1.0,
                "sampler": "heun",
                "guidance": 7.0,
                "guidance_operator": "pag"
            })
        })
        .collect();
    let heavy_chained = json!({ "version": 1, "passes": heavy_passes });
    let heavy_payload = json!({
        "projectId": "p",
        "model": "flux_dev",
        "prompt": "a lighthouse",
        "count": 4,
        "advanced": { "chainedDenoisePasses": heavy_chained }
    });
    let heavy_err = compare("image", heavy_payload, flux_entry.clone())
        .expect_err("exceeding 65,536 solver evaluations must be refused");
    assert_eq!(heavy_err.code, "whole_job_solver_evaluations_exceeded");

    let heavy_core_spec: gen_core::ChainedDenoisePassesSpec =
        serde_json::from_value(heavy_chained).unwrap();
    let core_err = gen_core::validate_chained_denoise_spec_work(
        &heavy_core_spec,
        4,
        None,
        None,
        None,
        28,
        "euler",
        Some(3.5),
        true,
        false,
        Some((1024, 1024)),
        gen_core::OutputChannels::Rgb,
        false,
        1,
        &[],
        &core_limits,
    )
    .expect_err("gen_core must refuse the same solver-eval breach");
    assert_eq!(core_err.code.as_str(), heavy_err.code);

    // Per-pass guidance & guidance_operator refused on flux_schnell (`image.supportsGuidance: false`),
    // matching gen_core::Capabilities::validate_request.
    let schnell_entry = facts("flux_schnell", "text_to_image");
    let schnell_bad_guidance = json!({
        "projectId": "p",
        "model": "flux_schnell",
        "prompt": "a lighthouse",
        "advanced": {
            "chainedDenoisePasses": {
                "version": 1,
                "passes": [{ "steps": 4, "guidance": 3.5 }]
            }
        }
    });
    let schnell_err = compare("image", schnell_bad_guidance, schnell_entry.clone())
        .expect_err("flux_schnell must refuse per-pass guidance");
    assert_eq!(
        schnell_err.field,
        "advanced.chainedDenoisePasses.passes[0].guidance"
    );

    let schnell_bad_op = json!({
        "projectId": "p",
        "model": "flux_schnell",
        "prompt": "a lighthouse",
        "advanced": {
            "chainedDenoisePasses": {
                "version": 1,
                "passes": [{ "steps": 4, "guidance_operator": "plain_cfg" }]
            }
        }
    });
    let schnell_op_err = compare("image", schnell_bad_op, schnell_entry)
        .expect_err("flux_schnell must refuse per-pass guidance_operator");
    assert_eq!(
        schnell_op_err.field,
        "advanced.chainedDenoisePasses.passes[0].guidance_operator"
    );

    // Unsupported route-specific guidance_operator refused on sdxl.
    let sdxl_entry = facts("sdxl", "text_to_image");
    let sdxl_bad_op = json!({
        "projectId": "p",
        "model": "sdxl",
        "prompt": "a lighthouse",
        "advanced": {
            "chainedDenoisePasses": {
                "version": 1,
                "passes": [{ "steps": 8, "guidance_operator": "qwen_channel_l2_norm_rescale" }]
            }
        }
    });
    let sdxl_op_err = compare("image", sdxl_bad_op, sdxl_entry)
        .expect_err("sdxl must refuse qwen_channel_l2_norm_rescale");
    assert_eq!(
        sdxl_op_err.field,
        "advanced.chainedDenoisePasses.passes[0].guidance_operator"
    );

    // `pass.sampler == "default"` refused at shape & full validation to match gen_core.
    let default_sampler_payload = json!({
        "projectId": "p",
        "model": "flux_dev",
        "prompt": "a lighthouse",
        "advanced": {
            "chainedDenoisePasses": {
                "version": 1,
                "passes": [{ "steps": 4, "sampler": "default" }]
            }
        }
    });
    let default_sampler_err = compare("image", default_sampler_payload, flux_entry.clone())
        .expect_err("pass.sampler == 'default' must be refused");
    assert_eq!(
        default_sampler_err.field,
        "advanced.chainedDenoisePasses.passes[0].sampler"
    );

    // Audio chained request reads top-level steps/guidance, targetDurationSecs, and audio.sampleRates.
    let moss_sfx_entry = options_context::for_model(
        builtin_model_spec("moss_sfx_v2").expect("shipped model"),
        "candle",
        "text_to_audio",
        None,
    )
    .model;
    let audio_chained = json!({
        "projectId": "p",
        "model": "moss_sfx_v2",
        "prompt": "thunderclap",
        "steps": 12,
        "guidance": 4.0,
        "targetDurationSecs": 5.0,
        "advanced": {
            "chainedDenoisePasses": {
                "version": 1,
                "passes": [{ "denoise": 1.0 }]
            }
        }
    });
    compare("audio", audio_chained, moss_sfx_entry)
        .expect("moss_sfx_v2 accepts valid audio chained request");

    // Non-chained WholeJobWorkLimits parity on image requests (`request_validation::validate`).
    let mut tight_flux = flux_entry;
    tight_flux["feature_details"]["chained_denoise_passes"]["parameter_schema"]["passes"]
        ["whole_job_limits"] = json!({
        "version": 1,
        "max_authored_passes": 16,
        "max_total_passes_per_sample": 32,
        "max_expanded_passes": 256,
        "max_executed_outer_steps": 10,
        "max_solver_evaluations": 65536,
        "max_endpoint_evaluations": 1024,
        "max_retained_output_bytes": 4294967296u64
    });
    let non_chained_over = json!({
        "projectId": "p",
        "model": "flux_dev",
        "prompt": "a lighthouse",
        "count": 2,
        "advanced": { "steps": 8 }
    });
    let non_chained_err = compare("image", non_chained_over, tight_flux)
        .expect_err("non-chained 2 × 8 = 16 steps > 10 must be refused");
    assert_eq!(non_chained_err.code, "whole_job_executed_steps_exceeded");
}
