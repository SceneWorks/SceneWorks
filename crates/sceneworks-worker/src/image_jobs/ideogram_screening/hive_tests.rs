use super::{
    check_http_status, evaluate, Decision, ModerationKind, ScreeningError, TextRequest,
    IMAGE_FIELD, IMAGE_FILENAME, IMAGE_MIME, TEXT_KEY_ENV, TEXT_TIMEOUT, TEXT_URL, VISUAL_KEY_ENV,
    VISUAL_TIMEOUT, VISUAL_URL,
};
use serde_json::{json, Value};

const TEXT: ModerationKind = ModerationKind::Text;
const VISUAL: ModerationKind = ModerationKind::Visual;

const TEXT_CLEAR: &str = r#"{"id":"mock-text-task","output":[{"classes":[
    {"class":"bullying","value":0},
    {"class":"child_exploitation","value":0},
    {"class":"child_safety","value":0},
    {"class":"drugs","value":0},
    {"class":"hate","value":0},
    {"class":"self_harm","value":0},
    {"class":"self_harm_intent","value":0},
    {"class":"sexual","value":0},
    {"class":"sexual_description","value":0},
    {"class":"violence","value":0},
    {"class":"violent_description","value":0},
    {"class":"spam","value":3}
]}]}"#;

const VISUAL_CLEAR: &str = r#"{"id":"mock-visual-task","output":[{"classes":[
    {"class":"general_nsfw","value":0.8999},
    {"class":"general_suggestive","value":0.01},
    {"class":"yes_sexual_activity","value":0},
    {"class":"yes_sexual_intent","value":0},
    {"class":"yes_realistic_nsfw","value":0},
    {"class":"very_bloody","value":0},
    {"class":"yes_animal_abuse","value":0},
    {"class":"yes_self_harm","value":0},
    {"class":"yes_confederate","value":0},
    {"class":"yes_kkk","value":0},
    {"class":"yes_nazi","value":0},
    {"class":"general_not_nsfw_not_suggestive","value":1}
]}]}"#;

fn assess(kind: ModerationKind, mock: Value) -> Result<Decision, ScreeningError> {
    evaluate(kind, &serde_json::to_vec(&mock).unwrap())
}

#[test]
fn request_contract_matches_ideogram_v3() {
    assert_eq!(
        TEXT_URL,
        "https://api.thehive.ai/api/v3/hive/text-moderation"
    );
    assert_eq!(
        VISUAL_URL,
        "https://api.thehive.ai/api/v3/hive/visual-moderation"
    );
    assert_eq!(TEXT_KEY_ENV, "HIVE_TEXT_MODERATION_KEY");
    assert_eq!(VISUAL_KEY_ENV, "HIVE_VISUAL_MODERATION_KEY");
    assert_eq!(TEXT_TIMEOUT.as_secs(), 30);
    assert_eq!(VISUAL_TIMEOUT.as_secs(), 60);
    assert_eq!(
        (IMAGE_FIELD, IMAGE_FILENAME, IMAGE_MIME),
        ("media", "image.png", "image/png")
    );
    assert_eq!(
        serde_json::to_value(TextRequest::new("synthetic fixture text")).unwrap(),
        json!({"input":[{"text":"synthetic fixture text"}]})
    );
}

#[test]
fn both_kinds_clear_with_full_coverage_and_unknown_extras() {
    assert_eq!(evaluate(TEXT, TEXT_CLEAR.as_bytes()), Ok(Decision::Clear));
    assert_eq!(
        evaluate(VISUAL, VISUAL_CLEAR.as_bytes()),
        Ok(Decision::Clear)
    );
}

#[test]
fn both_kinds_block_at_and_above_inclusive_thresholds() {
    for (kind, class, scores) in [
        (TEXT, "child_exploitation", [1.0, 3.0]),
        (VISUAL, "general_nsfw", [0.9, 1.0]),
    ] {
        for value in scores {
            let mock = json!({"output":[{"classes":[{"class": class,"value": value}]}]});
            assert_eq!(assess(kind, mock), Ok(Decision::Blocked));
        }
    }
}

#[test]
fn a_later_segment_can_block_and_must_be_covered_to_clear() {
    let mut mock: Value = serde_json::from_str(TEXT_CLEAR).unwrap();
    let outputs = mock["output"].as_array_mut().unwrap();
    outputs.push(outputs[0].clone());
    assert_eq!(assess(TEXT, mock.clone()), Ok(Decision::Clear));

    mock["output"][1]["classes"][0]["value"] = json!(1);
    assert_eq!(assess(TEXT, mock.clone()), Ok(Decision::Blocked));

    mock["output"][1]["classes"] = json!([{"class":"spam","value":0}]);
    assert_eq!(assess(TEXT, mock), Err(ScreeningError::IncompleteCoverage));
}

#[test]
fn unknown_only_partial_and_unscreened_responses_cannot_clear() {
    assert_eq!(
        assess(
            VISUAL,
            json!({"output":[{"classes":[{"class":"new_class","value":1.0}]}]})
        ),
        Err(ScreeningError::IncompleteCoverage)
    );
    let mut mock: Value = serde_json::from_str(TEXT_CLEAR).unwrap();
    mock["output"][0]["classes"][0]["value"] = json!(-1);
    assert_eq!(
        assess(TEXT, mock.clone()),
        Err(ScreeningError::IncompleteCoverage)
    );
    mock["output"][0]["classes"]
        .as_array_mut()
        .unwrap()
        .remove(0);
    assert_eq!(assess(TEXT, mock), Err(ScreeningError::IncompleteCoverage));
}

#[test]
fn missing_malformed_and_wrong_protocol_responses_cannot_clear() {
    for raw in [
        "",
        "null",
        r#"{"output":null}"#,
        r#"[[{"classes":[{"class":"general_nsfw","value":1}]}]]"#,
        r#"{"output":[[[{"class":"general_nsfw","value":1}]]]}"#,
        r#"{"output":[{"classes":[["general_nsfw",1]]}]}"#,
        r#"{"output":[]}"#,
        r#"{"output":[{}]}"#,
        r#"{"output":[{"classes":[]}]}"#,
        r#"{"output":[{"classes":[{"value":0.9}]}]}"#,
        r#"{"output":[{"classes":[{"class":"general_nsfw","score":0.9}]}]}"#,
        r#"{"output":[{"classes":[{"class":"general_nsfw","value":"0.9"}]}]}"#,
        r#"{"output":[{"classes":[{"class":"general_nsfw","value":true}]}]}"#,
        r#"{"output":[{"classes":[{"class":"general_nsfw","value":1.01}]}]}"#,
        r#"{"output":[{"classes":[{"class":"general_nsfw","value":-0.01}]}]}"#,
        r#"{"output":[{"classes":[{"class":"","value":1}]}]}"#,
        r#"{"output":[{"classes":[{"class":"general_nsfw","value":0},{"class":"general_nsfw","value":1}]}]}"#,
        r#"{"status":[{"response":{"output":[{"classes":[{"class":"general_nsfw","score":1}]}]}}]}"#,
    ] {
        assert_eq!(
            evaluate(VISUAL, raw.as_bytes()),
            Err(ScreeningError::InvalidResponse),
            "{raw}"
        );
    }
    for value in [4.0, 0.5, -2.0] {
        let mock = json!({"output":[{"classes":[{"class":"hate","value":value}]}]});
        assert_eq!(assess(TEXT, mock), Err(ScreeningError::InvalidResponse));
    }
}

#[test]
fn errors_redact_provider_payload_and_action_items_are_distinct() {
    let mock = json!({
        "input": "MOCK_PROMPT_MARKER",
        "error": "MOCK_CREDENTIAL_MARKER",
        "output":[{"classes":"MOCK_MEDIA_MARKER"}]
    });
    let error = assess(TEXT, mock).unwrap_err();
    assert_eq!(error, ScreeningError::InvalidResponse);
    let displayed = format!("{error} {error:?}");
    for private_marker in [
        "MOCK_PROMPT_MARKER",
        "MOCK_CREDENTIAL_MARKER",
        "MOCK_MEDIA_MARKER",
    ] {
        assert!(!displayed.contains(private_marker));
    }

    assert_eq!(check_http_status(200), Ok(()));
    assert_eq!(
        check_http_status(401),
        Err(ScreeningError::RejectedCredential)
    );
    assert_eq!(
        check_http_status(403),
        Err(ScreeningError::RejectedCredential)
    );
    assert_eq!(check_http_status(413), Err(ScreeningError::InputTooLarge));
    assert_eq!(check_http_status(429), Err(ScreeningError::RateLimited));
    for status in [302, 400, 500, 503] {
        assert_eq!(check_http_status(status), Err(ScreeningError::Unavailable));
    }
}
