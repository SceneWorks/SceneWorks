//! rust-api prompt_batches tests (split from tests.rs, sc-11217 F-030).
use super::support::*;

#[tokio::test]
async fn prompt_batch_tags_validate_and_clear() {
    let temp = tempfile::tempdir().unwrap();
    let app = create_app(test_settings(&temp)).unwrap();
    for tags in [
        json!("portrait"),
        json!([42]),
        json!(["x".repeat(41)]),
        json!((0..25).map(|n| format!("tag-{n}")).collect::<Vec<_>>()),
    ] {
        let (status, _) = request(
            app.clone(),
            "POST",
            "/api/v1/prompt-batches",
            json!({"name":"Tagged", "prompts":["portrait"], "tags":tags}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/prompt-batches",
        json!({"name":"Tagged", "prompts":["portrait"], "tags":["portrait"]}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, cleared) = request(
        app,
        "PATCH",
        "/api/v1/prompt-batches/tagged",
        json!({"tags":[]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(cleared["tags"], json!([]));
}

#[tokio::test]
async fn prompt_batch_negative_prompts_validate_and_round_trip() {
    let temp = tempfile::tempdir().unwrap();
    let app = create_app(test_settings(&temp)).unwrap();
    for negative_prompts in [json!(["beard"]), json!({"a man": 3}), json!("beard")] {
        let (status, _) = request(
            app.clone(),
            "POST",
            "/api/v1/prompt-batches",
            json!({"name":"Rolled", "prompts":["a man"], "negativePrompts":negative_prompts}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
    let negative_prompts = json!({"a clean-shaven man": "beard, stubble"});
    let (status, created) = request(
        app.clone(),
        "POST",
        "/api/v1/prompt-batches",
        json!({
            "name":"Rolled",
            "prompts":["a clean-shaven man", "a bearded man"],
            "negativePrompts":negative_prompts,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(created["negativePrompts"], negative_prompts);
    let (status, listed) = request(app, "GET", "/api/v1/prompt-batches", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let saved = listed
        .as_array()
        .unwrap()
        .iter()
        .find(|batch| batch["name"] == "Rolled")
        .unwrap();
    assert_eq!(saved["negativePrompts"], negative_prompts);
}

#[tokio::test]
async fn prompt_batch_crud_routes_persist_global_and_project_batches() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    // Create a global batch with templated prompts + multi-valued variables.
    let (status, created) = request(
        app.clone(),
        "POST",
        "/api/v1/prompt-batches",
        json!({
            "name": "Character Turnaround",
            "tags": [" Portrait ", "portrait", "Reference"],
            "prompts": [
                "{{name}} with {{hair}} hair, front view",
                "{{name}} with {{hair}} hair, profile"
            ],
            "variables": [
                { "key": "name", "values": ["Alice"] },
                { "key": "hair", "values": ["red", "blue"] }
            ],
            "lastValues": { "name": ["Alice"], "hair": ["red", "blue"] }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(created["id"], "character_turnaround");
    assert_eq!(created["scope"], "global");
    assert_eq!(created["tags"], json!(["portrait", "reference"]));
    assert_eq!(
        created["prompts"][0],
        "{{name}} with {{hair}} hair, front view"
    );
    assert_eq!(created["variables"][1]["values"][1], "blue");
    assert!(created["createdAt"].is_string());
    assert!(created["updatedAt"].is_string());

    let (status, list) = request(app.clone(), "GET", "/api/v1/prompt-batches", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(list.as_array().expect("list array").len(), 1);
    assert_eq!(list[0]["id"], "character_turnaround");

    let (status, fetched) = request(
        app.clone(),
        "GET",
        "/api/v1/prompt-batches/character_turnaround",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(fetched["name"], "Character Turnaround");
    assert_eq!(fetched["tags"], created["tags"]);

    // Patch replaces prompts + variables and stamps updatedAt.
    let (status, updated) = request(
        app.clone(),
        "PATCH",
        "/api/v1/prompt-batches/character_turnaround",
        json!({
            "prompts": ["{{name}} smiling"],
            "variables": [{ "key": "name", "values": ["Bob"] }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(updated["prompts"].as_array().expect("prompts").len(), 1);
    assert_eq!(updated["variables"][0]["values"][0], "Bob");

    // Duplicate carries the current (patched) state under a copied id/name.
    let (status, duplicated) = request(
        app.clone(),
        "POST",
        "/api/v1/prompt-batches/character_turnaround/duplicate",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(duplicated["id"], "character_turnaround_copy");
    assert_eq!(duplicated["name"], "Character Turnaround Copy");
    assert_eq!(duplicated["prompts"][0], "{{name}} smiling");
    assert_eq!(duplicated["tags"], created["tags"]);

    // Non-string variable values are rejected.
    let (status, bad) = request(
        app.clone(),
        "POST",
        "/api/v1/prompt-batches",
        json!({ "name": "Bad", "variables": [{ "key": "x", "values": [1, 2] }] }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        bad["detail"],
        "Prompt batch variable values must be an array of strings"
    );

    // Read-only-ish scopes are rejected on the query.
    let (status, _) = request(
        app.clone(),
        "GET",
        "/api/v1/prompt-batches?scope=builtin",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Project-scoped batch lives in the project's own manifest.
    let (status, project) =
        crate::tests::support::create_project(app.clone(), &"Batch Project").await;
    assert_eq!(status, StatusCode::CREATED);
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (status, project_batch) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/prompt-batches?scope=project&projectId={project_id}"),
        json!({
            "name": "Project Batch",
            "prompts": ["{{subject}} portrait"],
            "variables": [{ "key": "subject", "values": ["cat"] }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(project_batch["scope"], "project");

    // With the project in context, both global and project batches list together.
    let (status, both) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/prompt-batches?projectId={project_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let ids: Vec<&str> = both
        .as_array()
        .expect("both array")
        .iter()
        .filter_map(|batch| batch["id"].as_str())
        .collect();
    assert!(ids.contains(&"character_turnaround"));
    assert!(ids.contains(&"project_batch"));

    // Delete soft-archives: hidden from the default list, duplicate survives.
    let (status, archived) = request(
        app.clone(),
        "DELETE",
        "/api/v1/prompt-batches/character_turnaround",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(archived["archived"], true);

    let (status, after) = request(app.clone(), "GET", "/api/v1/prompt-batches", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let remaining: Vec<&str> = after
        .as_array()
        .expect("after array")
        .iter()
        .filter_map(|batch| batch["id"].as_str())
        .collect();
    assert!(!remaining.contains(&"character_turnaround"));
    assert!(remaining.contains(&"character_turnaround_copy"));
}

#[tokio::test]
async fn deleted_prompt_batch_name_can_be_saved_again() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let create = |prompt: &'static str| {
        request(
            app.clone(),
            "POST",
            "/api/v1/prompt-batches",
            json!({ "name": "Reused Name", "prompts": [prompt] }),
        )
    };

    let (status, _) = create("first").await;
    assert_eq!(status, StatusCode::CREATED);

    // A live batch with the name still conflicts.
    let (status, conflict) = create("clash").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(conflict["detail"], "Prompt batch already exists");

    let (status, _) = request(
        app.clone(),
        "DELETE",
        "/api/v1/prompt-batches/reused_name",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // Once deleted, the name is free: the new batch replaces the archived entry.
    let (status, recreated) = create("second").await;
    assert_eq!(status, StatusCode::CREATED, "{recreated}");
    assert_eq!(recreated["id"], "reused_name");
    assert_eq!(recreated["prompts"][0], "second");
    assert!(recreated.get("archived").is_none(), "{recreated}");

    let (status, list) = request(
        app.clone(),
        "GET",
        "/api/v1/prompt-batches?include_archived=true",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let list = list.as_array().expect("list array");
    assert_eq!(list.len(), 1, "the archived entry is replaced, not kept");
    assert_eq!(list[0]["prompts"][0], "second");
}
