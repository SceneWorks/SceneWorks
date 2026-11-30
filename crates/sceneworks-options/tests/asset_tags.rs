use sceneworks_options::{generation_contracts::ImageJobRequest, request_validation::shape};
use serde_json::json;

#[test]
fn image_tags_survive_the_wire_and_are_validated_before_enqueue() {
    let mut wire =
        json!({"projectId":"project", "prompt":"portrait", "tags":[" Portrait ", "portrait"]});
    let request: ImageJobRequest = serde_json::from_value(wire.clone()).unwrap();
    shape::validate_image_job(&request).unwrap();
    assert_eq!(
        serde_json::to_value(&request).unwrap()["tags"],
        wire["tags"]
    );
    for tags in [
        json!(["x".repeat(41)]),
        json!((0..25).map(|n| format!("tag-{n}")).collect::<Vec<_>>()),
    ] {
        wire["tags"] = tags;
        let request: ImageJobRequest = serde_json::from_value(wire.clone()).unwrap();
        assert!(shape::validate_image_job(&request).is_err());
    }
    for tags in [json!(null), json!("portrait"), json!([42])] {
        wire["tags"] = tags;
        assert!(serde_json::from_value::<ImageJobRequest>(wire.clone()).is_err());
    }
    wire.as_object_mut().unwrap().remove("tags");
    let legacy: ImageJobRequest = serde_json::from_value(wire).unwrap();
    shape::validate_image_job(&legacy).unwrap();
    assert!(legacy.tags.is_empty());
}
