//! Tier 0 `PAT-1` conformance suite for SceneWorks (`SW-7050` / `ENG-16`: `PAT-1`, `HOOK-4`,
//! `OPT-1..6`, `APP-3`).
//!
//! Proves that adding ONE `OptionSpec` (`advanced.cfgZeroStar`) gated by
//! `Predicate::Feature("cfg_zero_star")`:
//! - Automatically exports into the generated panel schemas (`optionPanelSchema.json`,
//!   `imagePanelSchema.json`, `videoPanelSchema.json`, `documentPanelSchema.json`) with built-in
//!   `"checkbox"` renderer and `default: Literal("false")` (so `schemaVersion: 1` and default
//!   payloads remain untouched when off).
//! - Flips availability purely from `OptionContext.features` (`RouteOptionFacts.features`) with
//!   zero lane, route, admission, or web-gating edits (`HOOK-4`).
//! - Validates cleanly through `sceneworks_options::request_validation` (shared by native HTTP,
//!   MCP, worker preflight, and browser WASM) for both `advanced.cfgZeroStar` and per-pass
//!   `advanced.chainedDenoisePasses.passes[].guidance_operator = "cfg_zero_star"`.

use sceneworks_options::chained_denoise_passes::{
    guidance_eval_multiplier, guidance_method_eval_multiplier, GuidanceOperatorWire,
};
use sceneworks_options::request_validation::{validate, validate_shape};
use sceneworks_options::{
    by_id, panel_schema, DefaultRule, IntentClass, OptionContext, Predicate, Shape,
};
use serde_json::{json, Value};

fn flux_entry(
    cfg_zero_star: Option<bool>,
    supports_guidance: bool,
) -> serde_json::Map<String, Value> {
    let mut features = serde_json::Map::new();
    features.insert("id".into(), json!("flux_dev"));
    features.insert("chained_denoise_passes".into(), json!(true));
    if let Some(enabled) = cfg_zero_star {
        features.insert("cfg_zero_star".into(), json!(enabled));
    }
    json!({
        "id": "flux_dev",
        "type": "image",
        "family": "flux",
        "capabilities": ["text_to_image"],
        "defaults": {
            "resolution": "1024x1024",
            "steps": 20,
            "guidanceScale": 3.5,
            "sampler": "euler",
            "scheduler": "simple"
        },
        "limits": {
            "minDimension": 256,
            "maxDimension": 2048,
            "requiresDimensionsMultipleOf": 16,
            "hardMinSteps": 1,
            "hardMaxSteps": 100,
            "samplers": ["euler", "heun"],
            "schedulers": ["simple", "linear"]
        },
        "image": {
            "supportsGuidance": supports_guidance
        },
        "features": Value::Object(features)
    })
    .as_object()
    .unwrap()
    .clone()
}

fn base_image_payload(advanced: Value) -> serde_json::Map<String, Value> {
    json!({
        "projectId": "pat1-project",
        "model": "flux_dev",
        "mode": "text_to_image",
        "prompt": "A studio portrait with crisp lighting",
        "width": 1024,
        "height": 1024,
        "advanced": advanced
    })
    .as_object()
    .unwrap()
    .clone()
}

#[test]
fn cfg_zero_star_option_spec_exports_to_generated_panel_schemas_and_flips_from_features_hook4() {
    let spec = by_id("advanced.cfgZeroStar").expect("advanced.cfgZeroStar registered");
    assert_eq!(spec.location, "advanced");
    assert_eq!(spec.key, "cfgZeroStar");
    assert_eq!(spec.shape, Shape::Bool);
    assert_eq!(spec.default, DefaultRule::Literal("false"));
    assert_eq!(spec.applies_when, Predicate::Feature("cfg_zero_star"));
    assert_eq!(spec.intent, IntentClass::WhatToMake);
    assert!(spec.user_settable);
    assert_eq!(spec.ui.renderer, "checkbox");
    assert_eq!(spec.ui.group, "sampling");
    assert!(!spec.ui.default_open);
    assert!(!spec.ui.emit_when_default);

    // Generated panel schemas automatically include advanced.cfgZeroStar in `shared`.
    let full = panel_schema::schema();
    let image = panel_schema::image_schema();
    let video = panel_schema::video_schema();
    let document = panel_schema::document_schema();
    for (name, slice) in [
        ("optionPanelSchema.shared", &full.shared),
        ("imagePanelSchema.shared", &image.shared),
        ("videoPanelSchema.shared", &video.shared),
        ("documentPanelSchema.shared", &document.shared),
    ] {
        let entry = slice
            .iter()
            .find(|opt| opt.id == "advanced.cfgZeroStar")
            .unwrap_or_else(|| panic!("{name} must contain advanced.cfgZeroStar"));
        assert_eq!(entry.applies_when, Predicate::Feature("cfg_zero_star"));
        assert_eq!(entry.ui.renderer, "checkbox");
    }

    // Committed generated JSON files match the generated schema entry verbatim.
    for (label, raw) in [
        (
            "optionPanelSchema.json",
            include_str!("../../../apps/web/src/optionPanels/optionPanelSchema.json"),
        ),
        (
            "imagePanelSchema.json",
            include_str!("../../../apps/web/src/optionPanels/imagePanelSchema.json"),
        ),
        (
            "videoPanelSchema.json",
            include_str!("../../../apps/web/src/optionPanels/videoPanelSchema.json"),
        ),
        (
            "documentPanelSchema.json",
            include_str!("../../../apps/web/src/optionPanels/documentPanelSchema.json"),
        ),
    ] {
        let parsed: Value = serde_json::from_str(raw).expect(label);
        let opt = parsed["shared"]
            .as_array()
            .expect("shared array")
            .iter()
            .find(|item| item["id"] == "advanced.cfgZeroStar")
            .unwrap_or_else(|| panic!("{label} must export advanced.cfgZeroStar"));
        assert_eq!(opt["appliesWhen"], json!({ "feature": "cfg_zero_star" }));
        assert_eq!(opt["ui"]["renderer"], json!("checkbox"));
        assert_eq!(opt["default"], json!({ "literal": "false" }));
    }

    // HOOK-4: availability flips purely from RouteOptionFacts.features with zero hardcoded tables.
    let model = json!({ "type": "image", "family": "flux" });
    let enabled = OptionContext {
        operation: "text_to_image",
        model: &model,
        features: &json!({ "cfg_zero_star": true }),
        target: &Value::Null,
    };
    let disabled = OptionContext {
        operation: "text_to_image",
        model: &model,
        features: &json!({ "cfg_zero_star": false }),
        target: &Value::Null,
    };
    let absent = OptionContext {
        operation: "text_to_image",
        model: &model,
        features: &json!({}),
        target: &Value::Null,
    };
    assert!(spec.applies_when.matches(&enabled));
    assert!(!spec.applies_when.matches(&disabled));
    assert!(!spec.applies_when.matches(&absent));
}

#[test]
fn cfg_zero_star_request_validation_and_chained_operator_enforce_hook4_and_hook5() {
    let guided_with_feature = flux_entry(Some(true), true);
    let guided_without_feature = flux_entry(Some(false), true);
    let guided_absent_feature = flux_entry(None, true);
    let unguided = flux_entry(Some(false), false);

    // 1. Enabled when exported `features.cfg_zero_star == true`.
    let active = base_image_payload(json!({ "cfgZeroStar": true }));
    validate("image", &active, &guided_with_feature).expect(
        "route exporting features.cfg_zero_star=true must accept advanced.cfgZeroStar=true",
    );

    // 2. Refused when exported `features.cfg_zero_star` is false or absent.
    for entry in [&guided_without_feature, &guided_absent_feature, &unguided] {
        let err = validate("image", &active, entry)
            .expect_err("route without features.cfg_zero_star=true must refuse cfgZeroStar=true");
        assert_eq!(err.field, "advanced.cfgZeroStar");
        assert!(
            err.detail.contains("cfg_zero_star"),
            "detail: {}",
            err.detail
        );
    }

    // 3. HOOK-5 inertness: false or omitted passes on every route (including unguided routes).
    for inert_adv in [json!({}), json!({ "cfgZeroStar": false })] {
        let payload = base_image_payload(inert_adv);
        validate("image", &payload, &guided_absent_feature)
            .expect("false/omitted cfgZeroStar must stay inert");
        validate("image", &payload, &unguided)
            .expect("false/omitted cfgZeroStar must stay inert on unguided route");
    }

    // 4. Non-boolean wire value fails closed in validate_shape (WASM + native).
    let malformed = base_image_payload(json!({ "cfgZeroStar": "yes" }));
    let shape_err = validate_shape("image", &malformed)
        .expect_err("non-boolean advanced.cfgZeroStar must fail shape validation");
    assert_eq!(shape_err.field, "advanced.cfgZeroStar");

    // 5. Per-pass GuidanceOperatorWire::CfgZeroStar mirrors gen_core::GuidanceOperator::CfgZeroStar.
    assert_eq!(GuidanceOperatorWire::CfgZeroStar.as_str(), "cfg_zero_star");
    assert_eq!(
        guidance_eval_multiplier(
            true,
            Some(4.0),
            Some(GuidanceOperatorWire::CfgZeroStar),
            false
        ),
        2
    );
    assert_eq!(
        guidance_method_eval_multiplier(true, Some(4.0), Some("cfg_zero_star"), false, None),
        2
    );

    let chained_payload = base_image_payload(json!({
        "chainedDenoisePasses": {
            "version": 1,
            "passes": [
                { "steps": 6, "denoise": 1.0, "guidance_operator": "cfg_zero_star" },
                { "steps": 4, "denoise": 0.4, "guidance_operator": "cfg_zero_star" }
            ]
        }
    }));
    validate("image", &chained_payload, &guided_absent_feature)
        .expect("any supportsGuidance=true route accepts per-pass cfg_zero_star");
    let unguided_err = validate("image", &chained_payload, &unguided)
        .expect_err("supportsGuidance=false route must refuse per-pass cfg_zero_star");
    assert_eq!(
        unguided_err.field,
        "advanced.chainedDenoisePasses.passes[0].guidance_operator"
    );

    // 6. Simultaneous `advanced.cfgZeroStar: true` + conflicting explicit per-pass
    //    `guidance_operator` (not `cfg_zero_star`) is refused with a typed `ValidationRefusal`
    //    in both `validate_shape` and `validate`, while matching/omitted passes are accepted.
    let conflicting_payload = base_image_payload(json!({
        "cfgZeroStar": true,
        "chainedDenoisePasses": {
            "version": 1,
            "passes": [
                { "steps": 6, "denoise": 1.0 },
                { "steps": 4, "denoise": 0.4, "guidance_operator": "plain_cfg" }
            ]
        }
    }));
    let conflict_shape_err = validate_shape("image", &conflicting_payload)
        .expect_err("simultaneous cfgZeroStar=true and plain_cfg pass must fail shape validation");
    assert_eq!(conflict_shape_err.code, "invalid_generation_option");
    assert_eq!(
        conflict_shape_err.field,
        "advanced.chainedDenoisePasses.passes[1].guidance_operator"
    );
    assert!(
        conflict_shape_err.detail.contains(
            "advanced.cfgZeroStar conflicts with explicit pass 1 guidance_operator 'plain_cfg'"
        ),
        "detail: {}",
        conflict_shape_err.detail
    );
    let conflict_val_err = validate("image", &conflicting_payload, &guided_with_feature)
        .expect_err("simultaneous cfgZeroStar=true and plain_cfg pass must fail validate");
    assert_eq!(conflict_val_err.code, "invalid_generation_option");
    assert_eq!(
        conflict_val_err.field,
        "advanced.chainedDenoisePasses.passes[1].guidance_operator"
    );

    // Matching explicit `cfg_zero_star` + omitted `guidance_operator` passes succeed when enabled.
    let compatible_payload = base_image_payload(json!({
        "cfgZeroStar": true,
        "chainedDenoisePasses": {
            "version": 1,
            "passes": [
                { "steps": 6, "denoise": 1.0 },
                { "steps": 4, "denoise": 0.4, "guidance_operator": "cfg_zero_star" }
            ]
        }
    }));
    validate("image", &compatible_payload, &guided_with_feature)
        .expect("cfgZeroStar=true with omitted or matching cfg_zero_star passes must succeed");

    // When `cfgZeroStar: false`, explicit `plain_cfg` on a chained pass is not conflicted.
    let inert_with_explicit = base_image_payload(json!({
        "cfgZeroStar": false,
        "chainedDenoisePasses": {
            "version": 1,
            "passes": [
                { "steps": 6, "denoise": 1.0, "guidance_operator": "plain_cfg" }
            ]
        }
    }));
    validate("image", &inert_with_explicit, &guided_with_feature)
        .expect("cfgZeroStar=false must not conflict with explicit per-pass guidance_operator");
}
