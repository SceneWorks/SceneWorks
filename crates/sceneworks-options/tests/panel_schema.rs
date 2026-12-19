use sceneworks_options::{panel_schema, registry};
use serde_json::Value;

#[test]
fn pulid_legacy_cfg_start_is_accepted_but_hidden() {
    let option = sceneworks_options::by_wire("advanced", "timestepToStartCfg").unwrap();
    assert!(
        option.user_settable,
        "saved requests retain their typed field"
    );
    assert!(!panel_schema::schema()
        .all_options()
        .any(|entry| entry.id == option.id));
}

#[test]
fn browser_panel_schema_is_generated_from_the_native_registry() {
    let browser: Value = serde_json::from_str(include_str!(
        "../../../apps/web/src/optionPanels/optionPanelSchema.json"
    ))
    .unwrap();
    let expected = serde_json::to_value(panel_schema::schema()).unwrap();
    assert_eq!(
        browser, expected,
        "cargo run -p sceneworks-options --example panel_schema > apps/web/src/optionPanels/optionPanelSchema.json, then `npm run gen:help-reference` in apps/web (the Help model settings reference reads these schemas)"
    );

    let browser_image: Value = serde_json::from_str(include_str!(
        "../../../apps/web/src/optionPanels/imagePanelSchema.json"
    ))
    .unwrap();
    let expected_image = serde_json::to_value(panel_schema::image_schema()).unwrap();
    assert_eq!(
        browser_image, expected_image,
        "cargo run -p sceneworks-options --example panel_schema -- --domain image > apps/web/src/optionPanels/imagePanelSchema.json, then `npm run gen:help-reference` in apps/web (the Help model settings reference reads these schemas)"
    );

    let browser_video: Value = serde_json::from_str(include_str!(
        "../../../apps/web/src/optionPanels/videoPanelSchema.json"
    ))
    .unwrap();
    let expected_video = serde_json::to_value(panel_schema::video_schema()).unwrap();
    assert_eq!(
        browser_video, expected_video,
        "cargo run -p sceneworks-options --example panel_schema -- --domain video > apps/web/src/optionPanels/videoPanelSchema.json, then `npm run gen:help-reference` in apps/web (the Help model settings reference reads these schemas)"
    );

    let browser_audio: Value = serde_json::from_str(include_str!(
        "../../../apps/web/src/optionPanels/audioPanelSchema.json"
    ))
    .unwrap();
    let expected_audio = serde_json::to_value(panel_schema::audio_schema()).unwrap();
    assert_eq!(
        browser_audio, expected_audio,
        "cargo run -p sceneworks-options --example panel_schema -- --domain audio > apps/web/src/optionPanels/audioPanelSchema.json, then `npm run gen:help-reference` in apps/web (the Help model settings reference reads these schemas)"
    );

    let browser_training: Value = serde_json::from_str(include_str!(
        "../../../apps/web/src/optionPanels/trainingPanelSchema.json"
    ))
    .unwrap();
    let expected_training = serde_json::to_value(panel_schema::training_schema()).unwrap();
    assert_eq!(
        browser_training, expected_training,
        "cargo run -p sceneworks-options --example panel_schema -- --domain training > apps/web/src/optionPanels/trainingPanelSchema.json, then `npm run gen:help-reference` in apps/web (the Help model settings reference reads these schemas)"
    );

    let browser_document: Value = serde_json::from_str(include_str!(
        "../../../apps/web/src/optionPanels/documentPanelSchema.json"
    ))
    .unwrap();
    let expected_document = serde_json::to_value(panel_schema::document_schema()).unwrap();
    assert_eq!(
        browser_document, expected_document,
        "cargo run -p sceneworks-options --example panel_schema -- --domain document > apps/web/src/optionPanels/documentPanelSchema.json, then `npm run gen:help-reference` in apps/web (the Help model settings reference reads these schemas)"
    );

    let browser_character: Value = serde_json::from_str(include_str!(
        "../../../apps/web/src/optionPanels/characterPanelSchema.json"
    ))
    .unwrap();
    let expected_character = serde_json::to_value(panel_schema::character_schema()).unwrap();
    assert_eq!(
        browser_character, expected_character,
        "cargo run -p sceneworks-options --example panel_schema -- --domain character > apps/web/src/optionPanels/characterPanelSchema.json, then `npm run gen:help-reference` in apps/web (the Help model settings reference reads these schemas)"
    );
}

#[test]
fn ltx_continuity_options_belong_to_the_video_panel_only() {
    let full = panel_schema::schema();
    let video = panel_schema::video_schema();
    for id in ["advanced.ltxContinuity", "advanced.videoWindows"] {
        assert!(video.video.iter().any(|option| option.id == id), "{id}");
        assert!(
            full.shared.iter().all(|option| option.id != id),
            "{id} must not enter other domains through the shared panel"
        );
    }
}

#[test]
fn panel_schema_covers_all_user_settable_options_and_enforces_collapsed_disclosures() {
    let exported = panel_schema::schema();
    assert_eq!(exported.schema_version, panel_schema::PANEL_SCHEMA_VERSION);

    let expected_count = registry()
        .filter(|spec| spec.user_settable && spec.ui.renderer != "hidden")
        .count();
    assert_eq!(exported.total_options(), expected_count);

    for option in exported.all_options() {
        assert!(
            !option.ui.default_open,
            "OPT-5: disclosure defaultOpen must be false for {}",
            option.id
        );
    }

    for required_renderer in [
        "phaseEditor",
        "poseEditor",
        "layoutEditor",
        "structuredPrompt",
        "h3Veda",
        "mossImage",
        "mossImageEdit",
        "mossImageAdvanced",
        "mossOrdinary",
        "mossTensor",
        "promptBatch",
        "sampleIndex",
        "numberPair",
        "yue2Lab",
        "ideogramCaption",
        "characterBuilder",
    ] {
        assert!(
            exported.custom_renderers.contains(&required_renderer),
            "missing required custom renderer {required_renderer}"
        );
    }

    let find = |id: &str| {
        exported
            .all_options()
            .find(|option| option.id == id)
            .unwrap_or_else(|| panic!("missing {id}"))
    };

    let pid = find("advanced.usePid");
    assert!(pid
        .effects
        .iter()
        .any(|effect| effect.action == "exclude" && effect.target == "image.hiresFix"));
    assert!(pid
        .effects
        .iter()
        .any(|effect| effect.action == "exclude" && effect.target == "image.upscale"));

    let phases = find("advanced.phases");
    assert_eq!(phases.ui.renderer, "phaseEditor");
    assert!(phases
        .effects
        .iter()
        .any(|effect| effect.target == "advanced.usePid"));

    let moss_accel = find("advanced.mossImage.acceleration");
    assert!(moss_accel
        .effects
        .iter()
        .any(|effect| effect.when == "DMD" && effect.target == "image.negativePrompt"));

    let moss_max_edge = find("advanced.mossImageEdit.reference_max_edge");
    assert_eq!(moss_max_edge.ui.label, "Reference maximum edge");
    assert_eq!(moss_max_edge.ui.renderer, "number");
    assert_eq!(moss_max_edge.ui.min, Some("16"));
    assert_eq!(moss_max_edge.ui.max, Some("4096"));
    assert_eq!(moss_max_edge.ui.step, Some("1"));

    let moss_kv_cache = find("advanced.mossImageEdit.use_kv_cache");
    assert_eq!(moss_kv_cache.ui.label, "Cache reference K/V");
    assert_eq!(moss_kv_cache.ui.renderer, "checkbox");

    let control_scale = find("advanced.controlScale");
    assert_eq!(control_scale.ui.label, "Control strength");
    assert_eq!(control_scale.ui.renderer, "range");
    assert_eq!(control_scale.ui.min, Some("0"));
    assert_eq!(control_scale.ui.max, Some("2"));
    assert_eq!(control_scale.ui.step, Some("0.05"));

    let iris_input_sizing = find("image.upscale.inputSizing");
    assert_eq!(iris_input_sizing.ui.label, "Iris input sizing");
    assert_eq!(iris_input_sizing.ui.renderer, "radioGroup");

    let iris_color_fix = find("image.upscale.colorFix");
    assert_eq!(iris_color_fix.ui.label, "Colour correction");
    assert_eq!(iris_color_fix.ui.renderer, "checkbox");

    let char_prompt = find("characterTest.prompt");
    assert_eq!(char_prompt.ui.label, "Prompt");
    assert_eq!(char_prompt.ui.renderer, "textarea");

    let char_count = find("characterTest.count");
    assert_eq!(char_count.ui.label, "Count");
    assert_eq!(char_count.ui.renderer, "number");
    assert_eq!(char_count.ui.min, Some("1"));
    assert_eq!(char_count.ui.max, Some("8"));

    let char_slice = panel_schema::character_schema();
    assert_eq!(char_slice.character, exported.character);

    // SW-7523: NAG is offered by image AND video studios (gated by the model's declared `nag`
    // capability) and never by the document panel, whose interleave requests refuse it.
    let has_nag = |options: &[panel_schema::PanelOptionSpec]| {
        options.iter().any(|option| option.id == "advanced.nag")
    };
    assert!(has_nag(&panel_schema::image_schema().shared));
    assert!(has_nag(&panel_schema::video_schema().shared));
    let document = panel_schema::document_schema();
    assert!(!has_nag(&document.shared) && !has_nag(&document.document));
    let nag = find("advanced.nag");
    for (model, expected) in [
        (
            serde_json::json!({"id": "v", "type": "video", "nag": {"cfgOffGuidance": 1, "defaultGuidance": 1}}),
            true,
        ),
        (
            serde_json::json!({"id": "undeclared", "type": "video"}),
            false,
        ),
    ] {
        let ctx = sceneworks_options::OptionContext {
            operation: "text_to_video",
            model: &model,
            features: &Value::Null,
            target: &Value::Null,
        };
        assert_eq!(nag.applies_when.matches(&ctx), expected, "{model}");
    }

    // NB5: stepCache panel predicate admits supported multi-step models and excludes distilled
    // turbo siblings that validate_step_cache_route refuses.
    let step_cache = find("advanced.stepCache");
    for (id, family, modality, expected) in [
        ("flux2_dev", "flux2-dev", "image", true),
        ("qwen_image_2_1", "qwen-image-2-1", "image", true),
        ("qwen_image_2_1_turbo", "qwen-image-2-1", "image", false),
        ("sd3_5_large", "sd3", "image", true),
        ("sd3_5_medium", "sd3", "image", true),
        ("sd3_5_large_turbo", "sd3", "image", false),
        ("ideogram_4", "ideogram", "image", true),
        ("ideogram_4_turbo", "ideogram", "image", false),
        ("wan_2_2", "wan-video", "video", true),
        ("ltx_2_3", "ltx-video", "video", true),
        ("mochi_1", "mochi", "video", true),
    ] {
        let model = serde_json::json!({ "id": id, "family": family, "type": modality });
        let ctx = sceneworks_options::OptionContext {
            operation: if modality == "image" {
                "text_to_image"
            } else {
                "text_to_video"
            },
            model: &model,
            features: &Value::Null,
            target: &Value::Null,
        };
        assert_eq!(
            step_cache.applies_when.matches(&ctx),
            expected,
            "stepCache predicate mismatch for {id}"
        );
    }
}
