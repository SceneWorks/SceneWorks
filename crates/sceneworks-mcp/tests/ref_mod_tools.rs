//! SW-6058: the portable-RefMod MCP tools (`import_ref_mods`, `inspect_ref_mod`,
//! `export_ref_mod`, `rename_ref_mod`, `delete_ref_mod`, `relink_ref_mod`) through a real rmcp
//! client against a stub `/api/v1`: each forwards the API's own request shape, refuses a malformed
//! source with the shared rule before any request, and returns the export as an embedded resource.

mod common;

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use rmcp::model::{CallToolRequestParams, ResourceContents};
use serde_json::{json, Value};

use common::{call_args, connect_mcp, error_text, fast_job_wait, result_json, spawn, TestClient};

type Calls = Arc<Mutex<Vec<(String, Value)>>>;

const FILE: &[u8] = b"exported refmod bytes";

fn entry(id: &str, name: &str) -> Value {
    json!({
        "id": id, "name": name, "description": "a red coat", "conceptType": "clothing",
        "tags": [], "kind": "image", "mode": "training", "modeAlias": "pooled",
        "tokenCount": 2, "latent": {"t": 1, "h": 2, "w": 4}, "installState": "stale",
        "artifactState": {"status": "stale", "message": "changed on disk; Relink it"},
        "promptHint": "clothing: a red coat", "origin": "import",
        "exportFileName": format!("{name}.safetensors"), "baseModel": "minimax_h3_ref",
        "provenance": {"secret": "not compacted"}, "source": {"path": "refmods/x"}
    })
}

fn router(calls: Calls) -> Router {
    Router::new()
        .route(
            "/api/v1/ref-mods/import",
            post(|State(calls): State<Calls>, Json(body): Json<Value>| async move {
                calls.lock().unwrap().push(("import".to_owned(), body));
                (
                    StatusCode::CREATED,
                    Json(json!({
                        "imported": [entry("refmod_a", "Ada (2)")],
                        "rejected": [{"fileName": "lora.safetensors", "code": "unrelated_safetensors",
                                      "error": "This file is not a usable RefMod — ..."}],
                        "job": {"id": "job_dl", "type": "ref_mod_import", "status": "queued",
                                "progress": 0.0, "stage": "queued", "message": "", "error": null},
                    })),
                )
            }),
        )
        .route(
            "/api/v1/ref-mods/:id",
            get(|Path(id): Path<String>| async move { Json(entry(&id, "Ada")) })
                .patch(
                    |State(calls): State<Calls>, Path(id): Path<String>, Json(body): Json<Value>| async move {
                        calls.lock().unwrap().push((format!("patch {id}"), body.clone()));
                        Json(entry(&id, body["name"].as_str().unwrap()))
                    },
                )
                .delete(|State(calls): State<Calls>, Path(id): Path<String>| async move {
                    calls.lock().unwrap().push((format!("delete {id}"), Value::Null));
                    StatusCode::NO_CONTENT
                }),
        )
        .route(
            "/api/v1/ref-mods/:id/inspect",
            get(|Path(id): Path<String>| async move {
                Json(json!({"refMod": entry(&id, "Ada"), "metadata": {"promptHint": "clothing: a red coat", "modeAlias": "pooled"}}))
            }),
        )
        .route(
            "/api/v1/ref-mods/:id/export",
            get(
                |State(calls): State<Calls>,
                 Path(id): Path<String>,
                 Query(query): Query<std::collections::HashMap<String, String>>| async move {
                    calls
                        .lock()
                        .unwrap()
                        .push((format!("export {id}"), json!(query)));
                    let body = if query.get("format").map(String::as_str) == Some("sidecar") {
                        b"{\"name\": \"Ada\"}".to_vec()
                    } else {
                        FILE.to_vec()
                    };
                    Response::builder()
                        .header(header::CONTENT_TYPE, "application/octet-stream")
                        .body(Body::from(body))
                        .unwrap()
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/ref-mods/:id/relink",
            post(
                |State(calls): State<Calls>, Path(id): Path<String>, Json(body): Json<Value>| async move {
                    calls.lock().unwrap().push((format!("relink {id}"), body));
                    let mut relinked = entry(&id, "Ada");
                    relinked["installState"] = json!("installed");
                    Json(relinked)
                },
            ),
        )
        .with_state(calls)
}

#[tokio::test]
async fn ref_mod_tools_forward_the_api_shape_and_return_the_export() {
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

    // Import: path and inline sources reach the API verbatim; the result is compacted.
    let content = BASE64.encode(b"bytes");
    let result = call(
        "import_ref_mods",
        json!({"sources": [
            {"path": "/data/refmods/inbox"},
            {"fileName": "ada.safetensors", "contentBase64": content, "sidecarBase64": "e30=", "name": "Ada"},
            {"repo": "someone/h3-refmods", "revision": "v1", "files": ["h3/adele.safetensors"]},
            {"sourceUrl": "https://example.com/a.safetensors"}
        ], "scope": "project", "projectId": "p1", "licenseAcknowledged": true}),
    )
    .await
    .expect("import succeeds");
    assert_ne!(result.is_error, Some(true), "{result:?}");
    let summary = result_json(&result);
    assert_eq!(summary["imported"][0]["name"], "Ada (2)");
    assert_eq!(summary["imported"][0]["promptHint"], "clothing: a red coat");
    assert!(summary["imported"][0].get("provenance").is_none());
    assert_eq!(summary["rejected"][0]["code"], "unrelated_safetensors");
    assert_eq!(
        calls.lock().unwrap()[0],
        (
            "import".to_owned(),
            json!({"sources": [
                {"path": "/data/refmods/inbox"},
                {"fileName": "ada.safetensors", "contentBase64": content, "sidecarBase64": "e30=", "name": "Ada"},
                {"repo": "someone/h3-refmods", "revision": "v1", "files": ["h3/adele.safetensors"]},
                {"sourceUrl": "https://example.com/a.safetensors"}
            ], "scope": "project", "projectId": "p1", "licenseAcknowledged": true})
        )
    );
    assert_eq!(summary["job"]["jobId"], "job_dl");

    // A malformed source is refused with the shared rule's message, before any request.
    use sceneworks_core::refmod::RefModImportSourceShape as S;
    for (source, shape) in [
        (
            json!({"contentBase64": content}),
            S {
                content: true,
                ..S::default()
            },
        ),
        (
            json!({"path": "/x", "fileName": "x.safetensors"}),
            S {
                path: true,
                file_name: true,
                ..S::default()
            },
        ),
        (
            json!({"name": "only a name"}),
            S {
                name: true,
                ..S::default()
            },
        ),
        (
            json!({"repo": "someone/h3-refmods"}),
            S {
                repo: true,
                ..S::default()
            },
        ),
    ] {
        let refused = call("import_ref_mods", json!({"sources": [source]}))
            .await
            .expect("tool-level error");
        assert_eq!(refused.is_error, Some(true));
        let expected = sceneworks_core::refmod::refmod_import_source_shape_error(shape).unwrap();
        assert_eq!(error_text(&refused), expected);
    }
    // A repo file is checked with the shared path rule, too.
    let refused = call(
        "import_ref_mods",
        json!({"sources": [{"repo": "someone/h3-refmods", "files": ["../x.safetensors"]}]}),
    )
    .await
    .unwrap();
    assert_eq!(
        error_text(&refused),
        sceneworks_core::refmod::refmod_repo_file_error("../x.safetensors").unwrap()
    );
    assert_eq!(calls.lock().unwrap().len(), 1, "nothing else was submitted");

    // Inspect.
    let inspected = result_json(
        &call("inspect_ref_mod", json!({"refModId": "refmod_a"}))
            .await
            .unwrap(),
    );
    assert_eq!(inspected["metadata"]["modeAlias"], "pooled");
    assert_eq!(inspected["refMod"]["installState"], "stale");

    // Export: the API's bytes as an embedded blob named after the catalog name.
    let exported = call(
        "export_ref_mod",
        json!({"refModId": "refmod_a", "stripProvenance": true}),
    )
    .await
    .unwrap();
    let blob = exported
        .content
        .iter()
        .find_map(|block| match &block.as_resource()?.resource {
            ResourceContents::BlobResourceContents {
                blob,
                uri,
                mime_type,
                ..
            } => Some((blob.clone(), uri.clone(), mime_type.clone())),
            _ => None,
        })
        .expect("an embedded blob");
    assert_eq!(BASE64.decode(&blob.0).unwrap(), FILE);
    assert!(blob.1.ends_with("/Ada.safetensors"), "{}", blob.1);
    assert_eq!(blob.2.as_deref(), Some("application/octet-stream"));
    let summary = result_json(&exported);
    assert_eq!(summary["fileName"], "Ada.safetensors");
    assert_eq!(summary["bytes"], FILE.len());
    assert_eq!(summary["provenance"], "stripped");
    let sidecar = call(
        "export_ref_mod",
        json!({"refModId": "refmod_a", "format": "sidecar"}),
    )
    .await
    .unwrap();
    assert!(sidecar.content.iter().any(|block| matches!(
        block.as_resource().map(|r| &r.resource),
        Some(ResourceContents::TextResourceContents { text, .. }) if text.contains("Ada")
    )));
    let exports: Vec<Value> = calls
        .lock()
        .unwrap()
        .iter()
        .filter(|(kind, _)| kind.starts_with("export"))
        .map(|(_, query)| query.clone())
        .collect();
    assert_eq!(
        exports,
        vec![
            json!({"provenance": "strip", "format": "safetensors"}),
            json!({"provenance": "keep", "format": "sidecar"}),
        ]
    );
    let bad_format = call(
        "export_ref_mod",
        json!({"refModId": "refmod_a", "format": "zip"}),
    )
    .await
    .unwrap();
    assert!(error_text(&bad_format).contains("safetensors or sidecar"));

    // Rename, relink and delete.
    let renamed = result_json(
        &call(
            "rename_ref_mod",
            json!({"refModId": "refmod_a", "name": "Bea"}),
        )
        .await
        .unwrap(),
    );
    assert_eq!(renamed["name"], "Bea");
    let relinked = result_json(
        &call(
            "relink_ref_mod",
            json!({"refModId": "refmod_a", "source": {"path": "/data/refmods/ada.safetensors"}}),
        )
        .await
        .unwrap(),
    );
    assert_eq!(relinked["installState"], "installed");
    let deleted = result_json(
        &call("delete_ref_mod", json!({"refModId": "refmod_a"}))
            .await
            .unwrap(),
    );
    assert_eq!(deleted["deleted"], true);
    let log: Vec<String> = calls
        .lock()
        .unwrap()
        .iter()
        .map(|(kind, _)| kind.clone())
        .collect();
    assert!(log.contains(&"patch refmod_a".to_owned()));
    assert!(log.contains(&"relink refmod_a".to_owned()));
    assert!(log.contains(&"delete refmod_a".to_owned()));

    // A non-RefMod id never reaches a route.
    let traversal = call("delete_ref_mod", json!({"refModId": "../etc"}))
        .await
        .unwrap();
    assert_eq!(traversal.is_error, Some(true));
    assert!(error_text(&traversal).contains("not a RefMod id"));
}
