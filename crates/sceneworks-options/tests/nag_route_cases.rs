//! SW-7523: the shared image NAG route table drives the portable server rule here and Image
//! Studio's NAG gate (`apps/web/src/nagControls.test.js`), so a request shape the studio offers NAG
//! on is one validation admits, and a strict-control shape the worker refuses after enqueue is
//! refused before it, with the same typed reason, whatever the model.
use sceneworks_options::nag::{
    nag_blocking_conditioning, requested_nag_for_kind, NagPolicyError, NAG_BLOCKING_CONDITIONING,
};
use serde_json::{json, Map, Value};

fn cases() -> Vec<Value> {
    let table: Value = serde_json::from_str(include_str!("fixtures/nag_route_cases.json"))
        .expect("fixture parses");
    table["cases"].as_array().expect("cases").clone()
}

/// A model whose provider declares NAG with CFG off by default, so every admitted row runs NAG
/// without an authored guidance.
fn declared() -> Map<String, Value> {
    json!({"nag":{"defaultGuidance":0,"cfgOffGuidance":0,"workspace":{"hiddenSize":8,"intermediateSize":16,"textEmbeddingWidth":4,"maxTextTokens":8,"maxEditTextTokens":8,"activationElementBytes":4,"imagePatchEdge":16}}})
        .as_object()
        .unwrap()
        .clone()
}

fn with_nag(case: &Value, nag: Value) -> (Map<String, Value>, Map<String, Value>) {
    let payload = case["payload"].as_object().expect("payload").clone();
    let mut advanced = payload
        .get("advanced")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    advanced.insert("nag".into(), nag);
    (payload, advanced)
}

#[test]
fn every_row_gets_its_verdict_from_the_shared_shape_rule() {
    for case in cases() {
        let name = case["name"].as_str().expect("name");
        let blocked = case["blockedBy"].as_str();
        let empty = Map::new();
        let authored = case["payload"]
            .get("advanced")
            .and_then(Value::as_object)
            .unwrap_or(&empty);
        assert_eq!(
            nag_blocking_conditioning(authored)
                .map(|carrier| format!("advanced.{carrier}"))
                .as_deref(),
            blocked,
            "{name}"
        );

        let (payload, advanced) = with_nag(&case, json!({"negativePrompt":"watermark"}));
        let verdict =
            requested_nag_for_kind("image", "any_model", &payload, &advanced, &declared());
        match blocked {
            None => assert!(
                verdict.as_ref().is_ok_and(Option::is_some),
                "{name}: {verdict:?}"
            ),
            Some(carrier) => {
                let refusal = verdict.expect_err(name);
                assert_eq!(refusal.code, "invalid_generation_option", "{name}");
                assert_eq!(refusal.field, "advanced.nag", "{name}");
                assert_eq!(refusal.context["blockingConditioning"], carrier, "{name}");
                assert_eq!(
                    refusal.detail,
                    format!(
                        "any_model: {} with strict control conditioning ({carrier}); turn NAG off or remove the control input",
                        NagPolicyError::Unsupported
                    ),
                    "{name}"
                );
            }
        }

        // An inactive config is NAG off on every shape; it is never refused.
        let (payload, advanced) = with_nag(&case, json!({"negativePrompt":"watermark","phi":0}));
        let off = requested_nag_for_kind("image", "any_model", &payload, &advanced, &declared());
        assert!(matches!(off, Ok(None)), "{name}: {off:?}");
    }
}

#[test]
fn the_table_covers_every_blocking_carrier_and_both_verdicts() {
    let cases = cases();
    for carrier in NAG_BLOCKING_CONDITIONING {
        let wire = format!("advanced.{carrier}");
        assert!(
            cases.iter().any(|case| case["blockedBy"] == wire.as_str()),
            "no row is blocked by {wire}"
        );
    }
    for mode in ["text_to_image", "edit_image", "character_image"] {
        assert!(
            cases
                .iter()
                .any(|case| case["payload"]["mode"] == mode && case["blockedBy"].is_null()),
            "no admitted {mode} row"
        );
    }
}

/// The shape decides only whether a route can carry NAG; whether the model runs it is still its
/// declared capability. An admitted shape on a model declaring nothing is the typed `Unsupported`
/// refusal, and a strict-control shape is refused the same way on any entry.
#[test]
fn the_shape_rule_composes_with_the_declared_capability() {
    for case in cases() {
        let name = case["name"].as_str().expect("name");
        let (payload, advanced) = with_nag(&case, json!({"negativePrompt":"watermark"}));
        let refusal = requested_nag_for_kind("image", "plain", &payload, &advanced, &Map::new())
            .expect_err(name);
        assert_eq!(refusal.field, "advanced.nag", "{name}");
        if case["blockedBy"].is_null() {
            assert_eq!(
                refusal.detail,
                format!("plain: {}", NagPolicyError::Unsupported),
                "{name}"
            );
        } else {
            assert_eq!(
                refusal.context["blockingConditioning"], case["blockedBy"],
                "{name}"
            );
        }
    }
}
