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

const NAME_TAKEN: &str =
    "Another saved build already has this name (letter case is ignored); choose a different name";

/// Saves `name` and returns the new build's id.
async fn create_build(app: &axum::Router, name: &str) -> String {
    let (status, created) = request(
        app.clone(),
        "POST",
        "/api/v1/prompt-builds",
        json!({ "name": name, "build": pinned_build() }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{name}: {created}");
    assert_eq!(created["name"], name.trim());
    created["id"].as_str().unwrap().to_owned()
}

async fn rename_build(app: &axum::Router, id: &str, name: &str) -> (StatusCode, Value) {
    request(
        app.clone(),
        "PATCH",
        &format!("/api/v1/prompt-builds/{id}"),
        json!({ "name": name }),
    )
    .await
}

async fn live_build_names(app: &axum::Router) -> Vec<String> {
    let (status, list) = request(app.clone(), "GET", "/api/v1/prompt-builds", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    list.as_array()
        .unwrap()
        .iter()
        .map(|build| build["name"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn saved_build_ids_do_not_depend_on_the_name() {
    let temp = tempfile::tempdir().unwrap();
    let app = create_app(test_settings(&temp)).unwrap();

    // Rename, then save a new build under the old name: both live, with distinct ids.
    let hero = create_build(&app, "Hero").await;
    let (status, renamed) = rename_build(&app, &hero, "Hero in denim").await;
    assert_eq!(status, StatusCode::OK, "{renamed}");
    let new_hero = create_build(&app, "Hero").await;
    assert_ne!(hero, new_hero);

    // Names that slug alike both save.
    let bang = create_build(&app, "Villain!").await;
    let plain = create_build(&app, "villain?").await;
    assert_ne!(bang, plain);

    // Names with no Latin letters save, several times over.
    let mut ids = vec![hero, new_hero, bang, plain];
    for name in ["主人公", "Герой", "🦸‍♀️", "🦸‍♀️🔥", "ヒーロー"] {
        ids.push(create_build(&app, name).await);
    }
    let unique: std::collections::BTreeSet<_> = ids.iter().collect();
    assert_eq!(unique.len(), ids.len(), "{ids:?}");
    let names = live_build_names(&app).await;
    assert_eq!(names.len(), 9, "{names:?}");
    for name in ["Hero", "Hero in denim", "主人公", "Герой", "🦸‍♀️", "🦸‍♀️🔥"]
    {
        assert!(
            names.iter().any(|stored| stored == name),
            "{name}: {names:?}"
        );
    }
}

#[tokio::test]
async fn saved_build_names_are_unique_ignoring_case_among_live_builds() {
    let temp = tempfile::tempdir().unwrap();
    let app = create_app(test_settings(&temp)).unwrap();
    let hero = create_build(&app, "Hero").await;
    let villain = create_build(&app, "Villain").await;

    // Create refuses a name another live build has, compared trimmed and ignoring case.
    for name in ["hero", "  HERO  ", "Hero"] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/prompt-builds",
            json!({ "name": name, "build": pinned_build() }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{name}: {body}");
        assert_eq!(body["detail"], NAME_TAKEN);
    }

    // Rename refuses it too, but a build may change only its own letter case.
    let (status, body) = rename_build(&app, &villain, " hERO ").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["detail"], NAME_TAKEN);
    let (status, body) = rename_build(&app, &hero, "HERO").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["name"], "HERO");

    // A deleted build holds no name.
    let (status, _) = request(
        app.clone(),
        "DELETE",
        &format!("/api/v1/prompt-builds/{hero}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = rename_build(&app, &villain, "hero").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/prompt-builds",
        json!({ "name": "HERO ", "build": pinned_build() }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["detail"], NAME_TAKEN);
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
    let id = created["id"].as_str().unwrap().to_owned();
    assert!(id.starts_with("build_"), "{id}");
    let build_uri = format!("/api/v1/prompt-builds/{id}");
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
        .all(|preset| preset["id"] != id.as_str()));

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
    assert_eq!(duplicate["detail"], NAME_TAKEN);

    // Rename keeps the id and the build.
    let (status, renamed) = request(
        app.clone(),
        "PATCH",
        &build_uri,
        json!({ "name": "Hero in denim" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{renamed}");
    assert_eq!(renamed["id"], id.as_str());
    assert_eq!(renamed["name"], "Hero in denim");
    assert_eq!(renamed["build"], pinned_build());
    let (status, fetched) = request(app.clone(), "GET", &build_uri, Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(fetched["name"], "Hero in denim");

    // Delete takes it out of the list; the name is free again.
    let (status, _) = request(app.clone(), "DELETE", &build_uri, Value::Null).await;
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
    let good = create_build(&app, "Good").await;
    let good_uri = format!("/api/v1/prompt-builds/{good}");
    let (status, _) = request(app.clone(), "PATCH", &good_uri, json!({ "name": "  " })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = request(
        app.clone(),
        "PATCH",
        &good_uri,
        json!({ "build": { "version": 1, "variant": 7 } }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // A client cannot choose or change a build's id.
    let (status, body) = request(
        app.clone(),
        "PATCH",
        &good_uri,
        json!({ "id": "other", "name": "Good again" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["id"], good.as_str());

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
