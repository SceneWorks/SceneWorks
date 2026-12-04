//! SW-6061: the batch RefMod MCP tools (`preview_ref_mod_batch`, `create_ref_mod_batch`) through a
//! real rmcp client against a stub `/api/v1`: each forwards the API's own batch body, and refuses a
//! malformed batch with the shared rule (`validate_refmod_batch_shape`) before any request.

mod common;

use std::sync::{Arc, Mutex};

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use rmcp::model::CallToolRequestParams;
use serde_json::{json, Value};

use common::{call_args, connect_mcp, error_text, fast_job_wait, result_json, spawn, TestClient};

type Calls = Arc<Mutex<Vec<(String, Value)>>>;

fn router(calls: Calls) -> Router {
    Router::new()
        .route(
            "/api/v1/projects/:project_id/ref-mods/batch/preview",
            post(
                |State(calls): State<Calls>,
                 Path(project): Path<String>,
                 Json(body): Json<Value>| async move {
                    calls
                        .lock()
                        .unwrap()
                        .push((format!("preview {project}"), body));
                    Json(
                        json!({"items": [{"datasetId": "ds_a", "status": "planned"}],
                                "planned": 1, "refused": 0, "maxItems": 64}),
                    )
                },
            ),
        )
        .route(
            "/api/v1/projects/:project_id/ref-mods/batch/jobs",
            post(
                |State(calls): State<Calls>,
                 Path(project): Path<String>,
                 Json(body): Json<Value>| async move {
                    calls
                        .lock()
                        .unwrap()
                        .push((format!("create {project}"), body));
                    (
                        StatusCode::CREATED,
                        Json(json!({
                            "id": "job_batch", "type": "ref_mod_batch_create", "status": "queued",
                            "progress": 0.0, "stage": "queued", "message": "", "error": null,
                            "payload": {"items": [
                                {"refModId": "refmod_a", "datasetId": "ds_a",
                                 "recipe": {"name": "Ada set"}, "plan": {"estimatedTokens": 2048}},
                                {"refModId": "refmod_b", "datasetId": "ds_b",
                                 "recipe": {"name": "Bea"}, "plan": {"estimatedTokens": 1024}}
                            ]},
                        })),
                    )
                },
            ),
        )
        .route(
            "/api/v1/jobs/:job_id/result-items",
            get(
                |State(calls): State<Calls>,
                 Path(job): Path<String>,
                 Query(query): Query<std::collections::HashMap<String, String>>| async move {
                    calls
                        .lock()
                        .unwrap()
                        .push((format!("items {job}"), json!(query)));
                    Json(json!({
                        "items": [
                            {"itemId": "refmod_a", "refModId": "refmod_a", "status": "succeeded",
                             "artifactSha256": "a".repeat(64)},
                            {"itemId": "refmod_b", "refModId": "refmod_b", "status": "canceled"}
                        ],
                        "total": 2, "nextOffset": null,
                    }))
                },
            ),
        )
        .with_state(calls)
}

/// SW-6061: `get_job_items` pages a batch's per-item results back, one per dataset.
#[tokio::test]
async fn get_job_items_pages_a_batchs_items() {
    let calls: Calls = Arc::default();
    let api_base = spawn(router(calls.clone())).await;
    let (_mcp, client) = connect_mcp(api_base, None, fast_job_wait(), TestClient).await;
    let result = client
        .call_tool(
            CallToolRequestParams::new("get_job_items").with_arguments(call_args(
                json!({"jobId": "job_batch", "offset": 0, "limit": 50}),
            )),
        )
        .await
        .expect("tool call");
    assert_ne!(result.is_error, Some(true), "{result:?}");
    let page = result_json(&result);
    assert_eq!(page["total"], 2);
    assert_eq!(page["items"][0]["status"], "succeeded");
    assert_eq!(page["items"][1]["status"], "canceled");
    assert_eq!(page["nextOffset"], Value::Null);
    let log = calls.lock().unwrap().clone();
    assert_eq!(
        log,
        vec![(
            "items job_batch".to_owned(),
            json!({"offset": "0", "limit": "50"})
        )]
    );
}

#[tokio::test]
async fn batch_tools_forward_the_api_body_and_refuse_bad_shapes_first() {
    let calls: Calls = Arc::default();
    let api_base = spawn(router(calls.clone())).await;
    let (_mcp, client) = connect_mcp(api_base, None, fast_job_wait(), TestClient).await;
    let call = |name: &'static str, args: Value| {
        let client = &client;
        async move {
            client
                .call_tool(CallToolRequestParams::new(name).with_arguments(call_args(args)))
                .await
                .expect("tool call")
        }
    };
    let args = json!({
        "projectId": "project_1",
        "items": [{"datasetId": "ds_a", "itemIds": ["i1"]}, {"datasetId": "ds_b", "name": "Bea"}],
        "mask": {"kind": "datasetSubjectMasks"},
        "recipe": {"name": "ignored", "shortEdge": 512},
        "scope": "project",
    });
    let preview = call("preview_ref_mod_batch", args.clone()).await;
    assert_ne!(preview.is_error, Some(true), "{preview:?}");
    assert_eq!(result_json(&preview)["planned"], 1);
    let created = call("create_ref_mod_batch", args).await;
    assert_ne!(created.is_error, Some(true), "{created:?}");
    let summary = result_json(&created);
    assert_eq!(summary["jobId"], "job_batch");
    assert_eq!(summary["items"][1]["refModId"], "refmod_b");
    assert_eq!(summary["items"][1]["name"], "Bea");
    assert_eq!(summary["items"][0]["estimatedTokens"], 2048);

    let log = calls.lock().unwrap().clone();
    assert_eq!(log.len(), 2);
    let expected = json!({
        "items": [{"datasetId": "ds_a", "itemIds": ["i1"]}, {"datasetId": "ds_b", "name": "Bea"}],
        "mask": {"kind": "datasetSubjectMasks"},
        "recipe": {"shortEdge": 512},
        "scope": "project",
    });
    assert_eq!(log[0], ("preview project_1".to_owned(), expected.clone()));
    assert_eq!(log[1], ("create project_1".to_owned(), expected));

    // The shared shape rules refuse before anything reaches the API, with the API's own message.
    for (items, mask) in [
        (json!([]), Value::Null),
        (
            json!([{"datasetId": "ds_a"}, {"datasetId": "ds_a"}]),
            Value::Null,
        ),
        (
            json!([{"datasetId": "ds_a"}]),
            json!({"kind": "perSource", "assetIds": ["m"]}),
        ),
    ] {
        let mask_spec = (!mask.is_null()).then(|| serde_json::from_value(mask.clone()).unwrap());
        let ids: Vec<String> = items
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["datasetId"].as_str().unwrap().to_owned())
            .collect();
        let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
        let expected =
            sceneworks_core::refmod::validate_refmod_batch_shape(&ids, mask_spec.as_ref())
                .unwrap_err()
                .message;
        let mut args = json!({"projectId": "project_1", "items": items});
        if !mask.is_null() {
            args["mask"] = mask;
        }
        let refused = call("create_ref_mod_batch", args).await;
        assert_eq!(refused.is_error, Some(true));
        assert_eq!(error_text(&refused), expected);
    }
    assert_eq!(calls.lock().unwrap().len(), 2, "nothing else was submitted");
}
