use sceneworks_options::{panel_schema, registry};
use serde_json::Value;

#[test]
fn browser_panel_schema_is_generated_from_the_native_registry() {
    let browser: Value = serde_json::from_str(include_str!(
        "../../../apps/web/src/optionPanels/optionPanelSchema.json"
    ))
    .unwrap();
    let expected = serde_json::to_value(panel_schema::schema()).unwrap();
    assert_eq!(
        browser, expected,
        "cargo run -p sceneworks-options --example panel_schema > apps/web/src/optionPanels/optionPanelSchema.json"
    );

    let browser_image: Value = serde_json::from_str(include_str!(
        "../../../apps/web/src/optionPanels/imagePanelSchema.json"
    ))
    .unwrap();
    let expected_image = serde_json::to_value(panel_schema::image_schema()).unwrap();
    assert_eq!(
        browser_image, expected_image,
        "cargo run -p sceneworks-options --example panel_schema -- --domain image > apps/web/src/optionPanels/imagePanelSchema.json"
    );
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
}
