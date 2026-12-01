//! SW-6062: the RefMod preset-management, composition-preview and curve import/export MCP tools
//! (`create_ref_mod_preset`, `update_ref_mod_preset`, `delete_ref_mod_preset`,
//! `compose_ref_mods`, `import_ref_mod_curve`, `export_ref_mod_curve`) through a real rmcp client
//! against a stub `/api/v1`: each reaches the API's own route with its request shape.

mod common;

use std::sync::{Arc, Mutex};

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::{patch, post};
use axum::{Json, Router};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use rmcp::model::{CallToolRequestParams, ResourceContents};
use serde_json::{json, Value};

use common::{call_args, connect_mcp, fast_job_wait, result_json, spawn, TestClient};

type Calls = Arc<Mutex<Vec<(String, Value)>>>;

fn router(calls: Calls) -> Router {
    Router::new()
        .route(
            "/api/v1/ref-mod-presets",
            post(
                |State(calls): State<Calls>, Json(body): Json<Value>| async move {
                    calls
                        .lock()
                        .unwrap()
                        .push(("create preset".to_owned(), body.clone()));
                    let mut saved = body;
                    saved["id"] = json!("refmodpreset_abc");
                    saved["builtin"] = json!(false);
                    (StatusCode::CREATED, Json(saved))
                },
            ),
        )
        .route(
            "/api/v1/ref-mod-presets/:id",
            patch(
                |State(calls): State<Calls>, Path(id): Path<String>, Json(body): Json<Value>| async move {
                    calls
                        .lock()
                        .unwrap()
                        .push((format!("patch preset {id}"), body.clone()));
                    let mut updated = body;
                    updated["id"] = json!(id);
                    Json(updated)
                },
            )
            .delete(
                |State(calls): State<Calls>, Path(id): Path<String>| async move {
                    calls
                        .lock()
                        .unwrap()
                        .push((format!("delete preset {id}"), Value::Null));
                    StatusCode::NO_CONTENT
                },
            ),
        )
        .route(
            "/api/v1/video/ref-mods/compose",
            post(
                |State(calls): State<Calls>, Json(body): Json<Value>| async move {
                    calls.lock().unwrap().push(("compose".to_owned(), body));
                    Json(json!({
                        "blocks": [{"entry": 0, "refModId": "refmod_a", "copy": 0, "strength": 1.0,
                                    "mix": {"kind": "uniform", "strength": 1.0}, "tokens": 2}],
                        "refModTokens": 4, "nativeConditionTokens": null, "totalTokens": 4,
                        "frameCurves": [], "stepCurve": [{"x": 0.0, "y": 1.0}],
                        "promptHint": "clothing: a red coat", "promptHintRows": []
                    }))
                },
            ),
        )
        .route(
            "/api/v1/video/ref-mods/curves/import",
            post(
                |State(calls): State<Calls>, Json(body): Json<Value>| async move {
                    calls.lock().unwrap().push(("curve import".to_owned(), body));
                    Json(json!({
                        "curve": {"direction": "concept_at_end", "shape": "ease", "value": 1.0},
                        "source": "legacyName", "presetJson": "{}"
                    }))
                },
            ),
        )
        .route(
            "/api/v1/video/ref-mods/curves/export",
            post(
                |State(calls): State<Calls>, Json(body): Json<Value>| async move {
                    calls
                        .lock()
                        .unwrap()
                        .push(("curve export".to_owned(), body.clone()));
                    let (file, mime, bytes): (&str, &str, &[u8]) = if body["format"] == "png" {
                        ("fade.png", "image/png", b"\x89PNG fixture")
                    } else {
                        ("fade.json", "application/json", b"{\"curve\":1}")
                    };
                    Json(json!({"fileName": file, "mimeType": mime, "data": BASE64.encode(bytes)}))
                },
            ),
        )
        .with_state(calls)
}

#[tokio::test]
async fn preset_composition_and_curve_tools_forward_the_api_shape() {
    let calls: Calls = Arc::default();
    let api_base = spawn(router(calls.clone())).await;
    let (_mcp, client) = connect_mcp(api_base, None, fast_job_wait(), TestClient).await;
    let call = |name: &'static str, args: Value| {
        let client = &client;
        async move {
            client
                .call_tool(CallToolRequestParams::new(name).with_arguments(call_args(args)))
                .await
        }
    };

    let created = result_json(
        &call(
            "create_ref_mod_preset",
            json!({"name": "Coats", "recipe": {"conceptType": "clothing"}, "load": {"maxItems": 8}}),
        )
        .await
        .unwrap(),
    );
    assert_eq!(created["id"], "refmodpreset_abc");
    let updated = result_json(
        &call(
            "update_ref_mod_preset",
            json!({"presetId": "refmodpreset_abc", "name": "Coats 2"}),
        )
        .await
        .unwrap(),
    );
    assert_eq!(updated["name"], "Coats 2");
    let deleted = result_json(
        &call(
            "delete_ref_mod_preset",
            json!({"presetId": "refmodpreset_abc"}),
        )
        .await
        .unwrap(),
    );
    assert_eq!(deleted["deleted"], true);
    let bad = call("delete_ref_mod_preset", json!({"presetId": "../x"}))
        .await
        .unwrap();
    assert_eq!(bad.is_error, Some(true));

    let preview = result_json(
        &call(
            "compose_ref_mods",
            json!({
                "projectId": "p1", "model": "minimax_h3_ref", "mode": "reference_to_video",
                "refModIds": [{"id": "refmod_a", "strength": 0.5, "options": {"copies": 2}}],
                "refModComposition": {"retention": 0.7},
                "width": 1344, "height": 768, "duration": 5.1667
            }),
        )
        .await
        .unwrap(),
    );
    assert_eq!(preview["refModTokens"], 4);
    assert_eq!(preview["promptHint"], "clothing: a red coat");

    let imported = result_json(
        &call("import_ref_mod_curve", json!({"legacyName": "fade_in"}))
            .await
            .unwrap(),
    );
    assert_eq!(imported["source"], "legacyName");
    let neither = call("import_ref_mod_curve", json!({})).await.unwrap();
    assert_eq!(neither.is_error, Some(true));

    let curve = json!({"direction": "concept_at_end", "shape": "ease", "value": 1.0});
    let png = call(
        "export_ref_mod_curve",
        json!({"curve": curve, "format": "png", "name": "fade"}),
    )
    .await
    .unwrap();
    let blob = png
        .content
        .iter()
        .find_map(|block| match &block.as_resource()?.resource {
            ResourceContents::BlobResourceContents { blob, .. } => Some(blob.clone()),
            _ => None,
        })
        .expect("a png blob");
    assert_eq!(BASE64.decode(blob).unwrap(), b"\x89PNG fixture");
    assert_eq!(result_json(&png)["fileName"], "fade.png");
    let json_export = call(
        "export_ref_mod_curve",
        json!({"curve": curve, "format": "json"}),
    )
    .await
    .unwrap();
    assert!(json_export.content.iter().any(|block| matches!(
        block.as_resource().map(|r| &r.resource),
        Some(ResourceContents::TextResourceContents { text, .. }) if text == "{\"curve\":1}"
    )));
    let bad_format = call(
        "export_ref_mod_curve",
        json!({"curve": curve, "format": "svg"}),
    )
    .await
    .unwrap();
    assert_eq!(bad_format.is_error, Some(true));

    let log = calls.lock().unwrap().clone();
    assert_eq!(log.len(), 7, "{log:?}");
    assert_eq!(
        log[0],
        (
            "create preset".to_owned(),
            json!({"name": "Coats", "recipe": {"conceptType": "clothing"}, "load": {"maxItems": 8}})
        )
    );
    assert_eq!(
        log[1],
        (
            "patch preset refmodpreset_abc".to_owned(),
            json!({"name": "Coats 2"})
        )
    );
    assert_eq!(log[2].0, "delete preset refmodpreset_abc");
    assert_eq!(
        log[3],
        (
            "compose".to_owned(),
            json!({
                "refModIds": [{"id": "refmod_a", "strength": 0.5, "options": {"copies": 2}}],
                "projectId": "p1", "model": "minimax_h3_ref", "mode": "reference_to_video",
                "refModComposition": {"retention": 0.7},
                "width": 1344, "height": 768, "duration": 5.1667
            })
        )
    );
    assert_eq!(
        log[4],
        ("curve import".to_owned(), json!({"legacyName": "fade_in"}))
    );
    assert_eq!(
        log[5],
        (
            "curve export".to_owned(),
            json!({"curve": curve, "format": "png", "name": "fade"})
        )
    );
    assert_eq!(log[6].0, "curve export");
}
