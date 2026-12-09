//! rust-api saved Prompt Builder builds (SW-7477, feature SW-F401 E20).
use super::support::*;

fn pinned_build() -> Value {
    json!({
        "version": 1,
        "variant": "woman",
        "selections": {
            "subject-age": ["young-adult"],
            "clothing-top": ["denim-jacket", "white-tee"]
        },
        "edits": { "lighting": "soft window light, golden hour" },
        "roulette": {
            "variantPinned": true,
            "categoryStates": { "subject-age": "pinned", "camera-lens": "off" },
            "pinnedOptions": { "clothing-top": ["denim-jacket"] }
        }
    })
}

#[tokio::test]
async fn saved_builds_create_list_rename_and_delete() {
    let temp = tempfile::tempdir().unwrap();
    let app = create_app(test_settings(&temp)).unwrap();

    let (status, created) = request(
        app.clone(),
        "POST",
        "/api/v1/prompt-builds",
        json!({ "name": "  Pinned Hero  ", "build": pinned_build() }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    assert_eq!(created["id"], "pinned_hero");
    assert_eq!(created["name"], "Pinned Hero");
    assert_eq!(created["scope"], "global");
    // The build round-trips exactly: selections, step text, variant, pins and states.
    assert_eq!(created["build"], pinned_build());
    assert!(created["createdAt"].is_string());

    // Stored in its own global manifest, not in the recipe presets.
    assert!(
        temp.path()
            .join("config/manifests/user.prompt-builds.jsonc")
            .exists(),
        "saved builds manifest is written"
    );
    let (status, presets) =
        request(app.clone(), "GET", "/api/v1/recipe-presets", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert!(presets
        .as_array()
        .unwrap()
        .iter()
        .all(|preset| preset["id"] != "pinned_hero"));

    let (status, list) = request(app.clone(), "GET", "/api/v1/prompt-builds", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(list.as_array().unwrap().len(), 1);
    assert_eq!(list[0]["build"], pinned_build());

    // A second save under the same name is refused while the first is live.
    let (status, duplicate) = request(
        app.clone(),
        "POST",
        "/api/v1/prompt-builds",
        json!({ "name": "Pinned Hero", "build": pinned_build() }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        duplicate["detail"],
        "A saved build with this name already exists"
    );

    // Rename keeps the id and the build.
    let (status, renamed) = request(
        app.clone(),
        "PATCH",
        "/api/v1/prompt-builds/pinned_hero",
        json!({ "name": "Hero in denim" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{renamed}");
    assert_eq!(renamed["id"], "pinned_hero");
    assert_eq!(renamed["name"], "Hero in denim");
    assert_eq!(renamed["build"], pinned_build());
    let (status, fetched) = request(
        app.clone(),
        "GET",
        "/api/v1/prompt-builds/pinned_hero",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(fetched["name"], "Hero in denim");

    // Delete takes it out of the list; the name is free again.
    let (status, _) = request(
        app.clone(),
        "DELETE",
        "/api/v1/prompt-builds/pinned_hero",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, list) = request(app.clone(), "GET", "/api/v1/prompt-builds", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert!(list.as_array().unwrap().is_empty());
    let (status, _) = request(
        app.clone(),
        "PATCH",
        "/api/v1/prompt-builds/missing",
        json!({ "name": "Nope" }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, recreated) = request(
        app,
        "POST",
        "/api/v1/prompt-builds",
        json!({ "name": "Pinned Hero", "build": pinned_build() }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{recreated}");
}

#[tokio::test]
async fn saved_builds_refuse_malformed_payloads() {
    let temp = tempfile::tempdir().unwrap();
    let app = create_app(test_settings(&temp)).unwrap();
    let with_build = |build: Value| json!({ "name": "Bad", "build": build });
    let mut huge = pinned_build();
    huge["edits"]["lighting"] = json!("x".repeat(crate::prompt_builds::MAX_PROMPT_BUILD_BYTES));
    let refused = [
        (
            json!({ "name": "No build" }),
            "Saved build requires a build",
        ),
        (
            json!({ "build": pinned_build() }),
            "Saved build name is required",
        ),
        (
            json!({ "name": "n".repeat(121), "build": pinned_build() }),
            "Saved build name must be at most 120 characters",
        ),
        (
            with_build(json!("text")),
            "Saved build build must be an object",
        ),
        (
            with_build(json!({ "version": 2 })),
            "Saved build build version must be 1",
        ),
        (
            with_build(json!({ "version": 1, "selections": { "subject-age": "young-adult" } })),
            "Saved build selections must map ids to arrays of ids",
        ),
        (
            with_build(json!({ "version": 1, "edits": { "lighting": 3 } })),
            "Saved build edits must map step ids to text",
        ),
        (
            with_build(
                json!({ "version": 1, "roulette": { "categoryStates": { "subject-age": "locked" } } }),
            ),
            "Saved build categoryStates must be \"roll\", \"pinned\" or \"off\"",
        ),
        (
            with_build(json!({ "version": 1, "roulette": { "variantPinned": "yes" } })),
            "Saved build variantPinned must be true or false",
        ),
    ];
    for (payload, detail) in refused {
        let (status, body) = request(app.clone(), "POST", "/api/v1/prompt-builds", payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["detail"], detail);
    }
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/prompt-builds",
        with_build(huge),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        body["detail"]
            .as_str()
            .unwrap()
            .starts_with("Saved build is too large"),
        "{body}"
    );

    // A rename cannot smuggle a malformed build in either.
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/prompt-builds",
        json!({ "name": "Good", "build": pinned_build() }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, _) = request(
        app.clone(),
        "PATCH",
        "/api/v1/prompt-builds/good",
        json!({ "name": "  " }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = request(
        app.clone(),
        "PATCH",
        "/api/v1/prompt-builds/good",
        json!({ "build": { "version": 1, "variant": 7 } }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Saved builds are global only.
    let (status, _) = request(
        app,
        "GET",
        "/api/v1/prompt-builds?scope=project",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}
