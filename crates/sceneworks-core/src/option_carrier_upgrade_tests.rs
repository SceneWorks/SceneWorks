// The archived production module resolves its original crate-owned imports through these exports.
#[allow(dead_code)]
#[path = "../tests/fixtures/sw7037/workflow_share_v1.rs"]
mod old_reader;
use crate::workflow_share::{build_workflow_share_from, parse_workflow_share, WorkflowAssetFacts};
use serde_json::{json, Value};

fn share(advanced: Value) -> Value {
    let facts = WorkflowAssetFacts {
        mode: "text_to_image".into(),
        model: "z_image_turbo".into(),
        prompt: "fox".into(),
        negative_prompt: String::new(),
        seed: 7,
        width: Some(1024),
        height: Some(1024),
    };
    serde_json::to_value(build_workflow_share_from(
        &facts,
        json!({"advanced":advanced}).as_object().unwrap(),
    ))
    .unwrap()
}
#[test]
fn released_reader_accepts_new_ordinary_shares_but_refuses_active_v2() {
    let ordinary = share(json!({"steps":9,"sampler":"euler"}));
    assert_eq!(ordinary["schemaVersion"], 1);
    assert!(old_reader::parse_workflow_share(&ordinary).is_ok());
    assert!(parse_workflow_share(&ordinary).is_ok());
    let active = share(json!({"lowResStart":{"version":1,"k":4,"scale":0.5}}));
    assert_eq!(active["schemaVersion"], 2);
    assert_eq!(
        active["advanced"]["lowResStart"],
        json!({"version":1,"k":4,"scale":0.5})
    );
    assert!(matches!(
        old_reader::parse_workflow_share(&active),
        Err(old_reader::WorkflowShareError::UnsupportedSchemaVersion {
            file: 2,
            supported: 1
        })
    ));
    assert!(parse_workflow_share(&active).is_ok());
    // Demonstrate why the outer gate is necessary with the real old reader.
    let mut falsely_v1 = active.clone();
    falsely_v1["schemaVersion"] = json!(1);
    assert!(!old_reader::parse_workflow_share(&falsely_v1)
        .unwrap()
        .advanced
        .contains_key("lowResStart"));
    assert!(parse_workflow_share(&falsely_v1).is_err());
}
#[test]
fn future_nested_identity_refuses_and_does_not_modify_input() {
    let mut active = share(json!({"lowResStart":{"version":1,"k":4,"scale":0.5}}));
    active["advanced"]["lowResStart"]["version"] = json!(9);
    let original = active.clone();
    assert!(parse_workflow_share(&active).is_err());
    assert_eq!(active, original);
}
#[test]
fn disabled_low_res_keeps_legacy_envelope() {
    for disabled in [Value::Null, json!(false)] {
        let value = share(json!({"lowResStart":disabled}));
        assert_eq!(value["schemaVersion"], 1);
        assert!(old_reader::parse_workflow_share(&value).is_ok());
    }
}

#[test]
fn reading_a_future_recipe_refuses_without_rewriting_the_sidecar() {
    let corpus: Value = serde_json::from_str(include_str!(
        "../../sceneworks-options/tests/fixtures/historical-builders.json"
    ))
    .unwrap();
    let mut recipe = corpus["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["name"] == "historical-recipe-sidecar")
        .unwrap()["value"]
        .clone();
    recipe["optionsSchemaVersion"] = json!(9);
    let original = serde_json::to_string_pretty(&recipe).unwrap();
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("recipe.json");
    std::fs::write(&file, &original).unwrap();
    assert!(matches!(
        crate::store_util::read_json(&file),
        Err(crate::project_store::ProjectStoreError::FieldInvalid {
            code: "UnsupportedSchemaVersion",
            ..
        })
    ));
    assert_eq!(std::fs::read_to_string(file).unwrap(), original);
}

#[test]
fn indexed_history_stays_visible_with_a_typed_upgrade_refusal() {
    let asset = json!({"id":"historic","recipe":{"optionsSchemaVersion":9,"prompt":"keep me"},"provenance":{"checkpoint":"legacy"}});
    let mut cache = crate::asset_index::GenerationSetCache::default();
    let visible = crate::asset_index::hydrate_indexed_asset_cached(
        "project",
        std::path::Path::new("unused"),
        asset.clone(),
        &mut cache,
    )
    .unwrap();
    assert_eq!(visible["recipe"], asset["recipe"]);
    assert_eq!(visible["provenance"], asset["provenance"]);
    assert_eq!(
        visible["optionsUpgradeError"]["code"],
        "UnsupportedSchemaVersion"
    );
}

#[test]
fn an_unknown_v2_recipe_cannot_be_silently_dropped() {
    let mut envelope = share(json!({"lowResStart":{"version":1,"k":4,"scale":0.5}}));
    envelope["advanced"]["futureRecipe"] = json!({"version":1});
    let original = envelope.clone();
    assert!(parse_workflow_share(&envelope).is_err());
    assert_eq!(envelope, original);
}

#[test]
fn upgrade_preserves_malformed_request_fields_for_shared_shape_validation() {
    use crate::options::upgrade::{upgrade, Carrier};
    let request = json!({"task":"image_caption","sourceAssetId":"source","prompt":null});
    let upgraded = upgrade(&request, Carrier::Request).unwrap();
    assert_eq!(upgraded["prompt"], Value::Null);
    let refusal =
        crate::request_validation::validate_shape("promptRefine", upgraded.as_object().unwrap());
    assert!(refusal.is_err());
}

#[test]
fn missing_or_unknown_low_res_recipe_version_returns_typed_refusal_code() {
    let mut missing_version = share(json!({"lowResStart":{"version":1,"k":4,"scale":0.5}}));
    missing_version["advanced"]["lowResStart"]
        .as_object_mut()
        .unwrap()
        .remove("version");
    let err = parse_workflow_share(&missing_version).unwrap_err();
    assert!(
        matches!(
            &err,
            crate::workflow_share::WorkflowShareError::Malformed { field, detail }
                if field == "advanced.lowResStart.version" && detail.contains("MissingRecipeVersion")
        ),
        "expected MissingRecipeVersion refusal, got {err:?}"
    );

    let mut unknown_version = share(json!({"lowResStart":{"version":1,"k":4,"scale":0.5}}));
    unknown_version["advanced"]["lowResStart"]["version"] = json!(2);
    let err = parse_workflow_share(&unknown_version).unwrap_err();
    assert!(
        matches!(
            &err,
            crate::workflow_share::WorkflowShareError::Malformed { field, detail }
                if field == "advanced.lowResStart.version" && detail.contains("UnsupportedSchemaVersion")
        ),
        "expected UnsupportedSchemaVersion refusal, got {err:?}"
    );
}

#[test]
fn portable_import_revalidates_route_support_and_records_omitted_low_res_start() {
    use crate::workflow_share::{
        revalidate_portable_import, OMITTED_LOW_RES_START, WORKFLOW_SHARE_LEGACY_VERSION,
        WORKFLOW_SHARE_SCHEMA_VERSION,
    };

    let active_value = share(json!({"steps":9,"lowResStart":{"version":1,"k":4,"scale":0.5}}));
    let parsed = parse_workflow_share(&active_value).unwrap();
    assert_eq!(parsed.schema_version, WORKFLOW_SHARE_SCHEMA_VERSION);

    // Supported route preserves active lowResStart and outer v2.
    let supported_entry = json!({
        "id": "z_image_turbo",
        "defaults": { "steps": 9 },
        "resolution": { "multipleOf": 16, "minDimension": 64 },
        "features": { "low_res_start": true }
    });
    let preserved = revalidate_portable_import(&parsed, supported_entry.as_object().unwrap());
    assert_eq!(preserved.schema_version, WORKFLOW_SHARE_SCHEMA_VERSION);
    assert_eq!(
        preserved.advanced.get("lowResStart"),
        Some(&json!({"version":1,"k":4,"scale":0.5}))
    );
    assert!(preserved.omitted.is_empty());

    // Unsupported route strips lowResStart, records "advanced.lowResStart" in omitted, and downgrades to v1.
    let unsupported_entry = json!({
        "id": "flux_dev",
        "defaults": { "steps": 28 },
        "features": {}
    });
    let stripped = revalidate_portable_import(&parsed, unsupported_entry.as_object().unwrap());
    assert_eq!(stripped.schema_version, WORKFLOW_SHARE_LEGACY_VERSION);
    assert!(!stripped.advanced.contains_key("lowResStart"));
    assert_eq!(stripped.omitted, vec![OMITTED_LOW_RES_START.to_owned()]);
    assert!(old_reader::parse_workflow_share(&serde_json::to_value(&stripped).unwrap()).is_ok());

    // Route where executed steps <= k strips lowResStart and records omission.
    let too_few_steps_entry = json!({
        "id": "z_image_turbo",
        "defaults": { "steps": 4 },
        "features": { "low_res_start": true }
    });
    let mut four_step_share = parsed.clone();
    four_step_share.advanced.insert("steps".into(), json!(4));
    let step_stripped =
        revalidate_portable_import(&four_step_share, too_few_steps_entry.as_object().unwrap());
    assert_eq!(step_stripped.schema_version, WORKFLOW_SHARE_LEGACY_VERSION);
    assert!(!step_stripped.advanced.contains_key("lowResStart"));
    assert_eq!(
        step_stripped.omitted,
        vec![OMITTED_LOW_RES_START.to_owned()]
    );
}

#[test]
fn chained_denoise_passes_share_v2_old_reader_rejection_decimal_seed_and_portable_revalidation() {
    use crate::workflow_share::{
        revalidate_portable_import, OMITTED_CHAINED_DENOISE_PASSES, WORKFLOW_SHARE_LEGACY_VERSION,
        WORKFLOW_SHARE_SCHEMA_VERSION,
    };

    // Absent or disabled keeps outer schemaVersion: 1 accepted by old v1 reader.
    for disabled in [Value::Null, json!(false)] {
        let legacy = share(json!({"steps": 9, "chainedDenoisePasses": disabled}));
        assert_eq!(legacy["schemaVersion"], WORKFLOW_SHARE_LEGACY_VERSION);
        assert!(old_reader::parse_workflow_share(&legacy).is_ok());
        assert!(parse_workflow_share(&legacy).is_ok());
    }

    // Active recipe with decimal-string u64::MAX explicit seed emits outer schemaVersion: 2.
    let active_recipe = json!({
        "version": 1,
        "passes": [
            {
                "pass_role": "pass_0",
                "steps": 12,
                "denoise": 1.0,
                "seed_policy": { "kind": "explicit", "seed": "18446744073709551615" }
            },
            {
                "pass_role": "pass_1",
                "steps": 6,
                "denoise": 0.45,
                "transition": { "kind": "renoise" },
                "history": "reset"
            }
        ]
    });
    let active = share(json!({ "chainedDenoisePasses": active_recipe }));
    assert_eq!(active["schemaVersion"], WORKFLOW_SHARE_SCHEMA_VERSION);
    assert_eq!(
        active["advanced"]["chainedDenoisePasses"]["passes"][0]["seed_policy"]["seed"],
        json!("18446744073709551615")
    );

    // Pinned released v1 reader rejects active v2 chained-pass share with UnsupportedSchemaVersion { file: 2, supported: 1 }.
    assert!(matches!(
        old_reader::parse_workflow_share(&active),
        Err(old_reader::WorkflowShareError::UnsupportedSchemaVersion {
            file: 2,
            supported: 1
        })
    ));

    // Current reader accepts active v2 and preserves exact decimal-string seed.
    let parsed = parse_workflow_share(&active).expect("current reader accepts active v2");
    assert_eq!(parsed.schema_version, WORKFLOW_SHARE_SCHEMA_VERSION);
    assert_eq!(
        parsed.advanced["chainedDenoisePasses"]["passes"][0]["seed_policy"]["seed"],
        json!("18446744073709551615")
    );

    // Active chainedDenoisePasses mislabeled under schemaVersion 1 is refused.
    let mut falsely_v1 = active.clone();
    falsely_v1["schemaVersion"] = json!(1);
    assert!(parse_workflow_share(&falsely_v1).is_err());

    // Unknown nested version and unknown nested field are refused without modifying input.
    let mut future_version = active.clone();
    future_version["advanced"]["chainedDenoisePasses"]["version"] = json!(2);
    assert!(parse_workflow_share(&future_version).is_err());

    let mut unknown_field = active.clone();
    unknown_field["advanced"]["chainedDenoisePasses"]["unknownKey"] = json!(true);
    assert!(parse_workflow_share(&unknown_field).is_err());

    // Portable import onto a supporting route keeps active chainedDenoisePasses and v2.
    let supported_entry = json!({
        "id": "z_image_turbo",
        "defaults": { "steps": 9 },
        "features": { "chained_denoise_passes": true }
    });
    let preserved = revalidate_portable_import(&parsed, supported_entry.as_object().unwrap());
    assert_eq!(preserved.schema_version, WORKFLOW_SHARE_SCHEMA_VERSION);
    assert!(preserved.advanced.contains_key("chainedDenoisePasses"));
    assert!(preserved.omitted.is_empty());

    // Portable import onto an unsupported route strips chainedDenoisePasses, records
    // OMITTED_CHAINED_DENOISE_PASSES, and downgrades to v1 accepted by the old v1 reader.
    let unsupported_entry = json!({
        "id": "flux3_klein",
        "defaults": { "steps": 4 },
        "features": {}
    });
    let stripped = revalidate_portable_import(&parsed, unsupported_entry.as_object().unwrap());
    assert_eq!(stripped.schema_version, WORKFLOW_SHARE_LEGACY_VERSION);
    assert!(!stripped.advanced.contains_key("chainedDenoisePasses"));
    assert_eq!(
        stripped.omitted,
        vec![OMITTED_CHAINED_DENOISE_PASSES.to_owned()]
    );
    assert!(old_reader::parse_workflow_share(&serde_json::to_value(&stripped).unwrap()).is_ok());
}
