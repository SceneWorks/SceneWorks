//! SW-6060: the shared MiniMax-H3 composition table drives the rule, the portable validator and
//! both claim predicates, so a request one layer accepts no other layer refuses.
use sceneworks_options::h3_composition::{minimax_h3_composition_error, MinimaxH3Composition};
use sceneworks_options::video_eligibility::{
    candle_eligible, mlx_eligible, VideoJobKind, VideoRouteFacts,
};
use serde_json::{json, Value};

fn cases() -> Vec<Value> {
    let raw = include_str!("fixtures/h3_composition_cases.json");
    let table: Value = serde_json::from_str(raw).expect("fixture parses");
    table["cases"].as_array().expect("cases").clone()
}

#[test]
fn every_case_gets_its_expected_verdict_from_the_shared_rule() {
    for case in cases() {
        let payload = case["payload"].as_object().unwrap();
        let frames = case["frames"].as_u64().map(|f| f as u32);
        let error =
            minimax_h3_composition_error(&MinimaxH3Composition::from_payload(payload, frames));
        assert_eq!(
            error.is_none(),
            case["accept"].as_bool().unwrap(),
            "{}: {error:?}",
            case["name"]
        );
        if let Some(error) = error {
            assert!(
                error.starts_with(payload["model"].as_str().unwrap()),
                "refusals name the entry: {error}"
            );
        }
    }
}

/// Frame-independent rows are claimable by both native lanes exactly when the rule admits them.
#[test]
fn both_claim_predicates_agree_with_the_rule() {
    let facts = VideoRouteFacts::new(true, true, false, false, true);
    for case in cases() {
        let mut payload = case["payload"].as_object().unwrap().clone();
        let shape_ok =
            minimax_h3_composition_error(&MinimaxH3Composition::from_payload(&payload, None))
                .is_none();
        payload.insert("projectId".into(), json!("p"));
        let kind = VideoJobKind::for_mode(payload["mode"].as_str().unwrap());
        assert_eq!(
            mlx_eligible(kind, &payload, facts),
            shape_ok,
            "mlx {}",
            case["name"]
        );
        assert_eq!(
            candle_eligible(kind, &payload, facts),
            shape_ok,
            "candle {}",
            case["name"]
        );
    }
}

/// SW-6060 review: an imported Ref2VA checkpoint is claimable only with a CONTRIBUTING reference;
/// a zero-strength-only RefMod set (no reference at all) is not part of its declared task.
#[test]
fn imported_ref2va_claim_counts_only_contributing_ref_mods() {
    let entry = json!({"id":"import_ref","family":"minimax-h3","baseModel":"minimax_h3_ref","minimaxH3Partition":"ref2va","importSourceShape":"transformer_directory","importPlan":{"checkpointId":"sha","assembly":{"schemaVersion":1,"partition":"ref2va"}}});
    let claim = |ref_mods: Value| {
        let payload = json!({
            "model": "import_ref", "mode": "reference_to_video", "refModIds": ref_mods,
            "modelManifestEntry": entry
        });
        let payload = payload.as_object().unwrap().clone();
        (
            mlx_eligible(VideoJobKind::Generate, &payload, VideoRouteFacts::default()),
            candle_eligible(VideoJobKind::Generate, &payload, VideoRouteFacts::default()),
        )
    };
    assert_eq!(claim(json!([{"id": "a", "strength": 0.5}])), (true, true));
    assert_eq!(claim(json!([{"id": "a", "strength": 0}])), (false, false));
}
