//! SW-6058 — portable RefMods through the API, against real community/upstream headers with
//! synthesized tensors: import by upload (with legacy sidecars), by confined local file or folder
//! and by base64; typed refusals before any write; name collisions; the inspector; export (the
//! upstream-loadable file, without provenance, and the legacy sidecar) and re-import; rename;
//! missing, relocated and stale artifacts (listed, refused on submission and export) and relink.
use super::*;
use sceneworks_core::refmod::fixtures::{
    community_refmod, reflora_bundle, small_meta, small_refmod,
};

const ADELE: &str = "minimaxh3_adele_v1_refmod";
const VANELLOPE: &str = "vanellope_example";

/// The fixture with the linked inference engine (imports validate real files).
async fn portable_fixture() -> Fixture {
    with_linked_engine(fixture().await)
}

fn with_linked_engine(fixture: Fixture) -> Fixture {
    *fixture.state.test_hooks.refmod_engine_override.lock() = None;
    fixture
}

/// `(field, file name, bytes)` parts as one multipart body.
fn multipart(parts: &[(&str, &str, &[u8])]) -> (Vec<u8>, String) {
    let boundary = "SW6058BOUNDARY";
    let mut body = Vec::new();
    for (field, file_name, bytes) in parts {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        if file_name.is_empty() {
            body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{field}\"\r\n\r\n").as_bytes(),
            );
        } else {
            body.extend_from_slice(
                format!(
                    "Content-Disposition: form-data; name=\"{field}\"; filename=\"{file_name}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
                )
                .as_bytes(),
            );
        }
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    (body, format!("multipart/form-data; boundary={boundary}"))
}

async fn upload(
    fixture: &Fixture,
    uri: &str,
    parts: &[(&str, &str, &[u8])],
) -> (StatusCode, Value) {
    let (body, content_type) = multipart(parts);
    let (status, _, bytes) = request_raw(
        fixture.app.clone(),
        "POST",
        uri,
        body,
        &[("content-type", &content_type)],
    )
    .await;
    (status, serde_json::from_slice(&bytes).expect("json body"))
}

async fn import_json(fixture: &Fixture, sources: Value) -> (StatusCode, Value) {
    request(
        fixture.app.clone(),
        "POST",
        "/api/v1/ref-mods/import",
        json!({ "sources": sources }),
    )
    .await
}

async fn catalog(fixture: &Fixture) -> Vec<Value> {
    let (status, list) = request(fixture.app.clone(), "GET", "/api/v1/ref-mods", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    list.as_array().unwrap().clone()
}

async fn export(
    fixture: &Fixture,
    id: &str,
    query: &str,
) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    request_raw(
        fixture.app.clone(),
        "GET",
        &format!("/api/v1/ref-mods/{id}/export{query}"),
        Body::empty(),
        &[],
    )
    .await
}

fn header_meta(bytes: &[u8]) -> Value {
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + len]).unwrap();
    serde_json::from_str(header["__metadata__"]["refmod_meta"].as_str().unwrap()).unwrap()
}

fn latent_header(bytes: &[u8]) -> Value {
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + len]).unwrap();
    header["latent"].clone()
}

fn artifact_dirs(fixture: &Fixture) -> Vec<String> {
    let mut dirs = std::fs::read_dir(fixture.state.settings.data_dir.join("refmods"))
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .filter(|name| name.starts_with("refmod_"))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    dirs.sort();
    dirs
}

#[tokio::test]
async fn uploads_import_compatible_files_and_refuse_the_rest_before_any_write() {
    let fixture = portable_fixture().await;
    let adele = community_refmod(ADELE);
    let vanellope = community_refmod(VANELLOPE);
    let mut legacy_meta = small_meta("legacy", "a red coat");
    legacy_meta["mode"] = json!("full");
    legacy_meta["concept_type"] = json!("clothing");
    let legacy = small_refmod(None, [1, 2, 4], "F16", 7);
    let sidecar = legacy_meta.to_string();
    let mut lora_header = serde_json::Map::new();
    for index in 0..12 {
        lora_header.insert(
            format!("diffusion_model.blocks.{index}.attn.to_q.lora_down.weight"),
            json!({"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 0]}),
        );
    }
    let lora =
        sceneworks_core::refmod::fixtures::synthesize_safetensors(&Value::Object(lora_header), 0);
    let bundle = reflora_bundle();
    let (status, body) = upload(
        &fixture,
        "/api/v1/ref-mods/import",
        &[
            ("file", &format!("{ADELE}.safetensors"), &adele),
            ("file", &format!("{VANELLOPE}.safetensors"), &vanellope),
            ("file", "legacy.safetensors", &legacy),
            ("sidecar", "legacy.json", sidecar.as_bytes()),
            ("file", "minimaxh3_aaliyah_v1_reflora.safetensors", &bundle),
            ("file", "style_lora.safetensors", &lora),
        ],
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let imported = body["imported"].as_array().unwrap();
    assert_eq!(imported.len(), 3, "{body}");
    let codes: Vec<_> = body["rejected"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| {
            (
                item["fileName"].as_str().unwrap(),
                item["code"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        codes,
        vec![
            ("minimaxh3_aaliyah_v1_reflora.safetensors", "reflora_bundle"),
            ("style_lora.safetensors", "unrelated_safetensors"),
        ]
    );
    // Only accepted files were written, each under its own id.
    assert_eq!(artifact_dirs(&fixture).len(), 3);
    let by_name = |name: &str| {
        imported
            .iter()
            .find(|entry| entry["name"] == name)
            .unwrap_or_else(|| panic!("{name} in {body}"))
            .clone()
    };
    let adele_entry = by_name(ADELE);
    assert_eq!(adele_entry["installState"], "installed");
    assert_eq!(adele_entry["origin"], "import");
    assert_eq!(adele_entry["tokenCount"], 8192);
    assert_eq!(adele_entry["conceptType"], "identity");
    assert_eq!(adele_entry["promptHint"], "identity: RefMod dataset adele");
    assert_eq!(adele_entry["latent"], json!({"t": 8, "h": 64, "w": 64}));
    assert_eq!(
        adele_entry["import"]["sourceFileName"],
        format!("{ADELE}.safetensors")
    );
    assert_eq!(
        adele_entry["import"]["sourceSha256"],
        sceneworks_core::hashing::sha256_bytes(&adele)
    );
    assert_eq!(
        adele_entry["exportFileName"],
        format!("{ADELE}.safetensors")
    );
    let path = refmod_artifact_path(
        &fixture.state.settings.data_dir,
        adele_entry["id"].as_str().unwrap(),
    )
    .unwrap();
    assert_eq!(
        sceneworks_core::hashing::sha256_file(&path).unwrap(),
        adele_entry["artifactSha256"].as_str().unwrap()
    );
    let vanellope_entry = by_name(VANELLOPE);
    assert_eq!(vanellope_entry["mode"], "training");
    assert_eq!(vanellope_entry["modeAlias"], "pooled");
    assert_eq!(vanellope_entry["promptHint"], "");
    let legacy_entry = by_name("legacy");
    assert_eq!(legacy_entry["mode"], "encode");
    assert_eq!(legacy_entry["modeAlias"], "full");
    assert_eq!(legacy_entry["import"]["metadataSource"], "sidecar");
    assert_eq!(legacy_entry["promptHint"], "clothing: a red coat");
    // The catalog persists across a reload of the manifest (a fresh read of the file), every entry
    // stamped global.
    let manifest = std::fs::read_to_string(sceneworks_core::refmod::refmod_global_manifest_path(
        &fixture.state.settings.config_dir,
    ))
    .unwrap();
    let manifest: Value =
        serde_json::from_str(&sceneworks_core::jsonc::strip_jsonc_comments(&manifest)).unwrap();
    let entries = manifest["refmods"].as_array().unwrap();
    assert_eq!(entries.len(), 3);
    assert!(entries.iter().all(|entry| entry["scope"] == "global"));
    assert_eq!(catalog(&fixture).await.len(), 3);

    // A single refused file is a 400 naming the file, the typed code and the remedy.
    let mut corrupt = adele.clone();
    let at = corrupt.len() - 4;
    corrupt[at..].copy_from_slice(&[0x00, 0x7e, 0x00, 0x7e]);
    let (status, error) = upload(
        &fixture,
        "/api/v1/ref-mods/import",
        &[("file", "nan.safetensors", &corrupt)],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "non_finite");
    assert!(error["detail"]
        .as_str()
        .unwrap()
        .starts_with("nan.safetensors: "));
    // Oversized uploads are drained and refused by size, never buffered whole.
    let big = vec![0u8; 33 * 1024 * 1024];
    let (status, error) = upload(
        &fixture,
        "/api/v1/ref-mods/import",
        &[("file", "big.safetensors", &big)],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "oversized");
    // An unmatched sidecar, and a missing file field, are request errors.
    let (status, _) = upload(
        &fixture,
        "/api/v1/ref-mods/import",
        &[
            ("file", "a.safetensors", &adele),
            ("sidecar", "b.json", b"{}"),
        ],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = upload(&fixture, "/api/v1/ref-mods/import", &[("name", "", b"x")]).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(artifact_dirs(&fixture).len(), 3, "refusals wrote nothing");
}

#[tokio::test]
async fn name_collisions_create_distinct_entries_and_never_overwrite() {
    let fixture = portable_fixture().await;
    let adele = community_refmod(ADELE);
    let mut ids = Vec::new();
    let mut names = Vec::new();
    for _ in 0..3 {
        let (status, body) = upload(
            &fixture,
            "/api/v1/ref-mods/import",
            &[("file", &format!("{ADELE}.safetensors"), &adele)],
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        ids.push(body["imported"][0]["id"].as_str().unwrap().to_owned());
        names.push(body["imported"][0]["name"].as_str().unwrap().to_owned());
    }
    assert_eq!(
        names,
        vec![
            ADELE.to_owned(),
            format!("{ADELE} (2)"),
            format!("{ADELE} (3)")
        ]
    );
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 3);
    assert_eq!(artifact_dirs(&fixture).len(), 3);
    // A requested name collides the same way.
    let (_, body) = upload(
        &fixture,
        "/api/v1/ref-mods/import",
        &[
            ("file", "x.safetensors", &adele),
            ("name", "", ADELE.as_bytes()),
        ],
    )
    .await;
    assert_eq!(body["imported"][0]["name"], format!("{ADELE} (4)"));
}

#[tokio::test]
async fn local_files_and_folders_import_as_copies_inside_approved_folders_only() {
    let fixture = portable_fixture().await;
    let inbox = fixture
        .state
        .settings
        .data_dir
        .join("refmods")
        .join("inbox");
    std::fs::create_dir_all(&inbox).unwrap();
    let adele = community_refmod(ADELE);
    let source = inbox.join("adele.safetensors");
    std::fs::write(&source, &adele).unwrap();
    let mut legacy_meta = small_meta("legacy", "");
    legacy_meta["mode"] = json!("pooled");
    std::fs::write(
        inbox.join("legacy.safetensors"),
        small_refmod(None, [1, 2, 4], "F16", 1),
    )
    .unwrap();
    std::fs::write(inbox.join("legacy.json"), legacy_meta.to_string()).unwrap();
    std::fs::write(inbox.join("notes.txt"), b"ignored").unwrap();
    // A single file, renamed on import.
    let (status, body) = import_json(
        &fixture,
        json!([{"path": source.display().to_string(), "name": "Adele"}]),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    assert_eq!(body["imported"][0]["name"], "Adele");
    // The whole folder: every top-level .safetensors, the legacy sidecar beside its file.
    let (status, body) =
        import_json(&fixture, json!([{"path": inbox.display().to_string()}])).await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let names: Vec<_> = body["imported"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["name"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(names, vec![ADELE.to_owned(), "legacy".to_owned()]);
    assert_eq!(body["imported"][1]["modeAlias"], "pooled");
    // The sources were copied, never moved or changed.
    assert_eq!(std::fs::read(&source).unwrap(), adele);
    assert!(inbox.join("legacy.json").is_file());
    // Outside the approved folders, or not a RefMod file: refused before reading.
    let outside = tempfile::tempdir().unwrap();
    let elsewhere = outside.path().join("adele.safetensors");
    std::fs::write(&elsewhere, &adele).unwrap();
    for path in [
        elsewhere.display().to_string(),
        inbox.join("notes.txt").display().to_string(),
        "relative/adele.safetensors".to_owned(),
    ] {
        let (status, error) = import_json(&fixture, json!([{"path": path}])).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {error}");
        assert_eq!(error["code"], "refmod_path_refused", "{path}");
    }
    #[cfg(unix)]
    {
        // A link inside the folder that points outside it is not followed out.
        let link = inbox.join("escape.safetensors");
        std::os::unix::fs::symlink(&elsewhere, &link).unwrap();
        let (status, _) =
            import_json(&fixture, json!([{"path": link.display().to_string()}])).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
    // Base64 content, with the shared shape rule for malformed sources.
    use base64::Engine as _;
    let encoded = base64::engine::general_purpose::STANDARD.encode(&adele);
    let (status, body) = import_json(
        &fixture,
        json!([{"fileName": "inline.safetensors", "contentBase64": encoded}]),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    use sceneworks_core::refmod::RefModImportSourceShape as S;
    for (source, shape) in [
        (
            json!({"contentBase64": encoded}),
            S {
                content: true,
                ..S::default()
            },
        ),
        (
            json!({"path": "/x", "contentBase64": encoded}),
            S {
                path: true,
                content: true,
                ..S::default()
            },
        ),
        (
            json!({"path": "/x", "sidecarBase64": "e30="}),
            S {
                path: true,
                sidecar: true,
                ..S::default()
            },
        ),
        (
            json!({"repo": "someone/refmods"}),
            S {
                repo: true,
                ..S::default()
            },
        ),
    ] {
        let (status, error) = import_json(&fixture, json!([source])).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["detail"],
            sceneworks_core::refmod::refmod_import_source_shape_error(shape).unwrap()
        );
    }
}

#[tokio::test]
async fn inspect_and_export_produce_an_upstream_loadable_file_that_round_trips() {
    let fixture = portable_fixture().await;
    let mut meta = small_meta("Ada", "a woman with red hair");
    meta["sceneworks"] = json!({"recipe": sceneworks_core::refmod::RefModRecipe::identity("Ada"),
                                "source_fingerprints": ["f".repeat(64)]});
    meta["third_party"] = json!(1);
    let source = small_refmod(Some(&meta), [1, 2, 4], "F16", 3);
    let (_, body) = upload(
        &fixture,
        "/api/v1/ref-mods/import",
        &[("file", "Ada.safetensors", &source)],
    )
    .await;
    let id = body["imported"][0]["id"].as_str().unwrap().to_owned();
    assert!(
        body["imported"][0]["recipe"].is_object(),
        "a SceneWorks recipe is reusable"
    );

    let (status, inspected) = request(
        fixture.app.clone(),
        "GET",
        &format!("/api/v1/ref-mods/{id}/inspect"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{inspected}");
    let metadata = &inspected["metadata"];
    assert_eq!(metadata["latentShape"], json!([1, 24, 1, 2, 4]));
    assert_eq!(metadata["dtype"], "F16");
    assert_eq!(metadata["tokenCount"], 2);
    assert_eq!(metadata["kind"], "image");
    assert_eq!(metadata["promptHint"], "identity: a woman with red hair");
    assert_eq!(metadata["extraKeys"], json!(["third_party"]));
    assert_eq!(metadata["imports"][0]["sourceFileName"], "Ada.safetensors");
    assert!(metadata["conceptDescription"].is_string());
    assert!(metadata["recipe"].is_object());
    assert_eq!(inspected["refMod"]["installState"], "installed");

    // Rename, then export: upstream's loader reads the file, named and titled after the catalog.
    let (status, renamed) = request(
        fixture.app.clone(),
        "PATCH",
        &format!("/api/v1/ref-mods/{id}"),
        json!({"name": "Ada Lovelace"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{renamed}");
    assert_eq!(renamed["exportFileName"], "Ada Lovelace.safetensors");
    let (status, headers, exported) = export(&fixture, &id, "").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers["content-disposition"],
        "attachment; filename=\"Ada Lovelace.safetensors\"; filename*=UTF-8''Ada%20Lovelace.safetensors"
    );
    let latent = latent_header(&exported);
    assert_eq!(latent["dtype"], "F16");
    assert_eq!(latent["shape"], json!([1, 24, 1, 2, 4]));
    let exported_meta = header_meta(&exported);
    assert_eq!(exported_meta["name"], "Ada Lovelace");
    assert_eq!(exported_meta["_format_version"], 2);
    assert_eq!(exported_meta["description"], "a woman with red hair");
    assert_eq!(exported_meta["third_party"], 1);
    assert_eq!(
        exported_meta["sceneworks"]["source_fingerprints"],
        json!(["f".repeat(64)])
    );
    // The tensor bytes are the source's, untouched.
    let payload = |bytes: &[u8]| {
        let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        bytes[8 + len..].to_vec()
    };
    assert_eq!(payload(&exported), payload(&source));
    // Without provenance.
    let (_, _, stripped) = export(&fixture, &id, "?provenance=strip").await;
    assert!(header_meta(&stripped).get("sceneworks").is_none());
    assert_eq!(header_meta(&stripped)["third_party"], 1);
    // The legacy sidecar.
    let (status, headers, sidecar) = export(&fixture, &id, "?format=sidecar").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers["content-type"], "application/json");
    let sidecar: Value = serde_json::from_slice(&sidecar).unwrap();
    assert_eq!(sidecar["name"], "Ada Lovelace");
    assert_eq!(sidecar["latent_t"], 1);
    let (status, _, _) = export(&fixture, &id, "?format=zip").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Re-import the export: metadata, hint, provenance and recipe survive; the import is recorded.
    let (status, body) = upload(
        &fixture,
        "/api/v1/ref-mods/import",
        &[("file", "Ada Lovelace.safetensors", &exported)],
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let again = &body["imported"][0];
    assert_eq!(again["name"], "Ada Lovelace (2)");
    assert_eq!(again["promptHint"], "identity: a woman with red hair");
    assert!(again["recipe"].is_object());
    assert_eq!(again["latentSha256"], renamed["latentSha256"]);
    let imports = again["provenance"]["imports"].as_array().unwrap();
    assert_eq!(imports.len(), 2);
    assert_eq!(imports[1]["sourceFileName"], "Ada Lovelace.safetensors");

    // Rename refusals: empty, too long, or another RefMod's name.
    for (name, status_expected) in [
        ("  ", StatusCode::BAD_REQUEST),
        (&*"x".repeat(121), StatusCode::BAD_REQUEST),
        ("ada lovelace (2)", StatusCode::CONFLICT),
    ] {
        let (status, error) = request(
            fixture.app.clone(),
            "PATCH",
            &format!("/api/v1/ref-mods/{id}"),
            json!({"name": name}),
        )
        .await;
        assert_eq!(status, status_expected, "{name}: {error}");
    }
}

#[tokio::test]
async fn missing_relocated_and_stale_artifacts_are_shown_refused_and_relinkable() {
    let fixture = portable_fixture().await;
    let adele = community_refmod(ADELE);
    let (_, body) = upload(
        &fixture,
        "/api/v1/ref-mods/import",
        &[("file", "adele.safetensors", &adele)],
    )
    .await;
    let id = body["imported"][0]["id"].as_str().unwrap().to_owned();
    let path = refmod_artifact_path(&fixture.state.settings.data_dir, &id).unwrap();
    let stored = std::fs::read(&path).unwrap();

    // Relocated: the file is moved away.
    let moved = fixture
        .state
        .settings
        .data_dir
        .join("refmods")
        .join("moved.safetensors");
    std::fs::rename(&path, &moved).unwrap();
    let entry = catalog(&fixture)
        .await
        .into_iter()
        .find(|e| e["id"] == id)
        .unwrap();
    assert_eq!(entry["installState"], "missing");
    assert!(entry["artifactState"]["message"]
        .as_str()
        .unwrap()
        .contains("removed or moved"));
    let (status, inspected) = request(
        fixture.app.clone(),
        "GET",
        &format!("/api/v1/ref-mods/{id}/inspect"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(inspected["metadata"].is_null());
    let (status, _, body) = export(&fixture, &id, "").await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(
        serde_json::from_slice::<Value>(&body).unwrap()["code"],
        "refmod_missing"
    );
    let (status, error) = submit_video(&fixture, "minimax_h3_ref", json!([{"id": id}])).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "refmod_missing");
    assert!(error["detail"].as_str().unwrap().contains("Relink"));
    // Relink to the moved file (the exact saved bytes).
    let (status, relinked) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/ref-mods/{id}/relink"),
        json!({"sources": [{"path": moved.display().to_string()}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{relinked}");
    assert_eq!(relinked["installState"], "installed");
    assert_eq!(std::fs::read(&path).unwrap(), stored);
    assert!(moved.is_file(), "the relink source is copied, not moved");

    // Stale: the stored file is replaced by another valid RefMod.
    std::fs::write(&path, community_refmod(VANELLOPE)).unwrap();
    let entry = catalog(&fixture)
        .await
        .into_iter()
        .find(|e| e["id"] == id)
        .unwrap();
    assert_eq!(entry["installState"], "stale");
    let (status, error) = submit_video(&fixture, "minimax_h3_ref", json!([{"id": id}])).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "refmod_stale");
    // A different latent cannot relink it…
    let (status, error) = upload(
        &fixture,
        &format!("/api/v1/ref-mods/{id}/relink"),
        &[(
            "file",
            "vanellope.safetensors",
            &community_refmod(VANELLOPE),
        )],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "relink_mismatch");
    // …the original community file (same latent, different bytes) does.
    let (status, relinked) = upload(
        &fixture,
        &format!("/api/v1/ref-mods/{id}/relink"),
        &[("file", "adele.safetensors", &adele)],
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{relinked}");
    assert_eq!(relinked["installState"], "installed");
    assert!(relinked["relinkedAt"].is_string());
    let (status, job) = submit_video(&fixture, "minimax_h3_ref", json!([{"id": id}])).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    // SW-6062: the queued render pins the RefMod, so it is deleted only once that job is over.
    let (status, _) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{}/cancel", job["id"].as_str().unwrap()),
        Value::Null,
    )
    .await;
    assert!(status.is_success());

    // Remove: delete drops the entry and the stored copy only.
    let (status, _) = request(
        fixture.app.clone(),
        "DELETE",
        &format!("/api/v1/ref-mods/{id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert!(moved.is_file());
    let (status, _) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/ref-mods/{id}/relink"),
        json!({"sources": [{"path": moved.display().to_string()}]}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

async fn upload_to(
    fixture: &Fixture,
    project_id: Option<&str>,
    file: &str,
    bytes: &[u8],
) -> (StatusCode, Value) {
    let mut parts: Vec<(&str, &str, &[u8])> = vec![("file", file, bytes)];
    if let Some(project_id) = project_id {
        parts.push(("scope", "", b"project"));
        parts.push(("projectId", "", project_id.as_bytes()));
    }
    upload(fixture, "/api/v1/ref-mods/import", &parts).await
}

async fn list_ids(fixture: &Fixture, query: &str) -> Vec<String> {
    let (_, list) = request(
        fixture.app.clone(),
        "GET",
        &format!("/api/v1/ref-mods{query}"),
        Value::Null,
    )
    .await;
    let mut ids = list
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["id"].as_str().unwrap().to_owned())
        .collect::<Vec<_>>();
    ids.sort();
    ids
}

#[tokio::test]
async fn project_libraries_are_separate_and_resolve_with_the_global_one() {
    let fixture = portable_fixture().await;
    let project = fixture.project_id.clone();
    let other = fixture
        .state
        .project_store
        .create_project("Other")
        .unwrap()
        .id;
    let (status, body) = upload_to(
        &fixture,
        Some(&project),
        "adele.safetensors",
        &community_refmod(ADELE),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let entry = &body["imported"][0];
    let id = entry["id"].as_str().unwrap().to_owned();
    assert_eq!(entry["scope"], "project");
    assert_eq!(entry["projectId"], project);
    // Stored in the project's library, never the global one.
    let project_root = std::path::PathBuf::from(
        fixture
            .state
            .project_store
            .get_project(&project)
            .unwrap()
            .path,
    );
    assert!(refmod_artifact_path(&project_root, &id).unwrap().is_file());
    assert!(!refmod_artifact_path(&fixture.state.settings.data_dir, &id)
        .unwrap()
        .exists());
    assert!(sceneworks_core::refmod::refmod_project_manifest_path(&project_root).is_file());
    let (_, body) = upload_to(
        &fixture,
        None,
        "vanellope.safetensors",
        &community_refmod(VANELLOPE),
    )
    .await;
    let global_id = body["imported"][0]["id"].as_str().unwrap().to_owned();
    assert_eq!(body["imported"][0]["scope"], "global");
    // Listing: the global library alone, or a project's with the global one.
    assert_eq!(list_ids(&fixture, "").await, vec![global_id.clone()]);
    let mut expected = vec![global_id.clone(), id.clone()];
    expected.sort();
    assert_eq!(
        list_ids(&fixture, &format!("?projectId={project}")).await,
        expected
    );
    assert_eq!(
        list_ids(&fixture, &format!("?projectId={other}")).await,
        vec![global_id.clone()]
    );
    // Item routes resolve a project RefMod only with its project.
    let route = |suffix: &str, project: Option<&str>| {
        format!(
            "/api/v1/ref-mods/{id}{suffix}{}",
            project
                .map(|p| format!("?projectId={p}"))
                .unwrap_or_default()
        )
    };
    let (status, _) = request(fixture.app.clone(), "GET", &route("", None), Value::Null).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = request(
        fixture.app.clone(),
        "GET",
        &route("", Some(&other)),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, inspected) = request(
        fixture.app.clone(),
        "GET",
        &route("/inspect", Some(&project)),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{inspected}");
    assert_eq!(inspected["refMod"]["scope"], "project");
    let (status, _, exported) = export(
        &fixture,
        &id,
        &format!("?projectId={project}&provenance=strip"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(header_meta(&exported).get("sceneworks").is_none());
    let (status, renamed) = request(
        fixture.app.clone(),
        "PATCH",
        &route("", Some(&project)),
        json!({"name": "Adele (project)"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{renamed}");
    // A pin a request already carries must be the verified digest (SW-6059): a saved or replayed
    // request renders the artifact it named or nothing — never another file under the same id.
    let (status, refused) = submit_video(
        &fixture,
        "minimax_h3_ref",
        json!([{"id": id}, {"id": global_id, "artifactSha256": "0".repeat(64)}]),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
    assert!(
        refused
            .to_string()
            .contains("changed since this request was saved"),
        "{refused}"
    );
    // A video job in the project resolves the project RefMod and the global one and pins both.
    let (status, job) = submit_video(
        &fixture,
        "minimax_h3_ref",
        json!([{"id": id}, {"id": global_id}]),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let pins = job["payload"]["refModIds"].as_array().unwrap();
    let project_sha =
        sceneworks_core::hashing::sha256_file(&refmod_artifact_path(&project_root, &id).unwrap())
            .unwrap();
    assert_eq!(pins[0]["artifactSha256"], project_sha);
    let global_sha = sceneworks_core::hashing::sha256_file(
        &refmod_artifact_path(&fixture.state.settings.data_dir, &global_id).unwrap(),
    )
    .unwrap();
    assert_eq!(pins[1]["artifactSha256"], global_sha);
    // SW-6062: the queued render pins the RefMod, so it is deleted only once that job is over.
    let (status, _) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{}/cancel", job["id"].as_str().unwrap()),
        Value::Null,
    )
    .await;
    assert!(status.is_success());
    // Delete removes it from the project library only.
    let (status, _) = request(
        fixture.app.clone(),
        "DELETE",
        &route("", Some(&project)),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert!(!refmod_artifact_path(&project_root, &id).unwrap().exists());
    assert_eq!(
        list_ids(&fixture, &format!("?projectId={project}")).await,
        vec![global_id]
    );
    // A project import needs a project.
    let (status, error) = upload(
        &fixture,
        "/api/v1/ref-mods/import",
        &[
            ("file", "a.safetensors", &exported),
            ("scope", "", b"project"),
        ],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error["detail"].as_str().unwrap().contains("projectId"));
}

async fn import_json_with(fixture: &Fixture, body: Value) -> (StatusCode, Value) {
    request(fixture.app.clone(), "POST", "/api/v1/ref-mods/import", body).await
}

#[tokio::test]
async fn repo_and_url_sources_queue_one_download_import_that_registers_on_completion() {
    let fixture = portable_fixture().await;
    let (status, body) = import_json_with(
        &fixture,
        json!({
            "scope": "project",
            "projectId": fixture.project_id,
            "sources": [
                {"repo": "someone/h3-refmods", "files": ["h3/adele.safetensors", "h3/vanellope.safetensors"]},
                {"sourceUrl": "https://example.com/refmods/legacy.safetensors", "name": "Legacy"},
            ],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    assert_eq!(body["imported"], json!([]));
    assert_eq!(body["job"]["type"], "ref_mod_import");
    let job_id = body["job"]["id"].as_str().unwrap().to_owned();
    let stored = fixture.state.jobs_store.get_job(&job_id).unwrap();
    assert_eq!(stored.payload["scope"], "project");
    assert_eq!(stored.payload["projectId"], fixture.project_id);
    let items = stored.payload["items"].as_array().unwrap().clone();
    assert_eq!(items.len(), 3);
    assert_eq!(items[0]["repo"], "someone/h3-refmods");
    assert_eq!(items[0]["revision"], "main");
    assert_eq!(items[0]["file"], "h3/adele.safetensors");
    assert_eq!(
        items[2]["sourceUrl"],
        "https://example.com/refmods/legacy.safetensors"
    );
    assert_eq!(items[2]["name"], "Legacy");
    let ids: Vec<String> = items
        .iter()
        .map(|item| item["refModId"].as_str().unwrap().to_owned())
        .collect();
    // Stand in for the worker: publish each downloaded file through the shared preparation.
    let project_root = std::path::PathBuf::from(
        fixture
            .state
            .project_store
            .get_project(&fixture.project_id)
            .unwrap()
            .path,
    );
    let mut result_items = Vec::new();
    for (index, (id, bytes)) in ids
        .iter()
        .zip([
            community_refmod(ADELE),
            community_refmod(VANELLOPE),
            community_refmod(ADELE),
        ])
        .enumerate()
    {
        if index == 1 {
            result_items.push(json!({"index": 1, "refModId": id, "status": "rejected",
                "code": "not_found", "error": "missing"}));
            continue;
        }
        let prepared = sceneworks_core::refmod::prepare_refmod_import(
            &sceneworks_core::refmod::RefModImportSource::new("x.safetensors", bytes),
            "2026-12-01T00:00:00Z",
        )
        .unwrap();
        let published = sceneworks_core::refmod::publish_refmod_artifact(
            sceneworks_core::refmod::linked_refmod_engine().as_ref(),
            &project_root,
            id,
            &prepared.bytes,
            &|| false,
        )
        .unwrap();
        result_items.push(json!({"index": index, "refModId": id, "status": "imported",
            "artifactSha256": published.sha256, "embedded": prepared.embedded,
            "import": prepared.import}));
    }
    let mut completed = stored.clone();
    completed.status = JobStatus::Completed;
    completed.result = json!({"items": result_items}).as_object().unwrap().clone();
    let status = crate::refmods::register_completed_ref_mod(&fixture.state, &completed)
        .await
        .unwrap();
    assert_eq!(status["refModRegistered"], true, "{status:?}");
    assert_eq!(status["refModIds"], json!([ids[0], ids[2]]));
    // A replayed completion is idempotent: no duplicate, names kept.
    crate::refmods::register_completed_ref_mod(&fixture.state, &completed)
        .await
        .unwrap();
    let (_, list) = request(
        fixture.app.clone(),
        "GET",
        &format!("/api/v1/ref-mods?projectId={}", fixture.project_id),
        Value::Null,
    )
    .await;
    let list = list.as_array().unwrap().clone();
    assert_eq!(list.len(), 2, "{list:?}");
    let named = |id: &str| list.iter().find(|entry| entry["id"] == id).unwrap().clone();
    assert_eq!(named(&ids[0])["name"], ADELE);
    assert_eq!(named(&ids[2])["name"], "Legacy");
    assert_eq!(named(&ids[0])["scope"], "project");
    assert_eq!(named(&ids[0])["installState"], "installed");
    // SW-6062: a retried import staged other bytes over the registered file: they are swapped in
    // and the entry records them.
    let prepared = sceneworks_core::refmod::prepare_refmod_import(
        &sceneworks_core::refmod::RefModImportSource::new(
            "x.safetensors",
            community_refmod(VANELLOPE),
        ),
        "2026-12-02T00:00:00Z",
    )
    .unwrap();
    let staged = sceneworks_core::refmod::publish_refmod_artifact_staged(
        sceneworks_core::refmod::linked_refmod_engine().as_ref(),
        &project_root,
        &ids[0],
        &prepared.bytes,
        &|| false,
    )
    .unwrap();
    assert!(staged.staged);
    let mut retried = completed.clone();
    retried.result = json!({"items": [{"index": 0, "refModId": ids[0], "status": "imported",
        "artifactSha256": staged.sha256, "embedded": prepared.embedded,
        "import": prepared.import, "staged": true}]})
    .as_object()
    .unwrap()
    .clone();
    let status = crate::refmods::register_completed_ref_mod(&fixture.state, &retried)
        .await
        .unwrap();
    assert_eq!(status["refModRegistered"], true, "{status:?}");
    assert_eq!(
        sceneworks_core::hashing::sha256_file(
            &refmod_artifact_path(&project_root, &ids[0]).unwrap()
        )
        .unwrap(),
        staged.sha256
    );
    assert!(!staged.path.exists(), "the staged file was swapped in");
    // A tampered artifact registers nothing.
    std::fs::write(
        refmod_artifact_path(&project_root, &ids[0]).unwrap(),
        b"tampered",
    )
    .unwrap();
    let status = crate::refmods::register_completed_ref_mod(&fixture.state, &completed)
        .await
        .unwrap();
    assert_eq!(status["refModRegistered"], false);
    assert!(status["refModRegistrationErrors"][0]["error"]
        .as_str()
        .unwrap()
        .contains("does not match"));
    // The raw job route refuses the job type, and a replay cannot change its sources.
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({"type": "ref_mod_import", "payload": stored.payload, "requestedGpu": "auto"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({"payloadChanges": {"items": []}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
}

/// SW-6062: a mixed request whose remote source the licence gate refuses imports nothing — the
/// local file in the same request is not imported first.
#[tokio::test]
async fn a_licence_refused_remote_source_imports_none_of_a_mixed_request() {
    use base64::Engine as _;
    let fixture = portable_fixture().await;
    let content = base64::engine::general_purpose::STANDARD.encode(community_refmod(ADELE));
    let (status, error) = import_json_with(
        &fixture,
        json!({"sources": [
            {"fileName": "adele.safetensors", "contentBase64": content},
            {"repo": "MiniMaxAI/MiniMax-H3", "files": ["refmods/adele.safetensors"]},
        ]}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{error}");
    assert!(catalog(&fixture).await.is_empty(), "nothing was imported");
    assert!(artifact_dirs(&fixture).is_empty(), "nothing was written");
    let jobs = fixture.state.jobs_store.list_jobs(None, None, 100).unwrap();
    assert!(!jobs
        .iter()
        .any(|job| matches!(job.job_type, JobType::RefModImport)));
}

#[tokio::test]
async fn remote_sources_are_validated_before_anything_is_queued() {
    let fixture = portable_fixture().await;
    for (source, needle) in [
        (
            json!({"repo": "someone/refmods", "files": []}),
            "explicitly",
        ),
        (
            json!({"repo": "someone/refmods", "files": ["notes.json"]}),
            ".safetensors",
        ),
        (
            json!({"repo": "someone/refmods", "files": ["../x.safetensors"]}),
            "plain repo-relative",
        ),
        (
            json!({"repo": "someone/refmods", "files": ["*.safetensors"]}),
            "plain repo-relative",
        ),
        (
            json!({"repo": "not a repo", "files": ["a.safetensors"]}),
            "repo",
        ),
        (
            json!({"repo": "someone/refmods", "revision": "../main", "files": ["a.safetensors"]}),
            "revision",
        ),
        (json!({"sourceUrl": "http://127.0.0.1/a.safetensors"}), ""),
        (
            json!({"sourceUrl": "https://example.com/a.bin"}),
            ".safetensors",
        ),
    ] {
        let (status, error) =
            import_json_with(&fixture, json!({"sources": [source.clone()]})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{source}: {error}");
        assert!(
            error["detail"].as_str().unwrap().contains(needle),
            "{source}: {error}"
        );
    }
    let jobs = fixture.state.jobs_store.list_jobs(None, None, 100).unwrap();
    assert!(!jobs
        .iter()
        .any(|job| matches!(job.job_type, JobType::RefModImport)));
}

#[tokio::test]
async fn json_bodies_and_folders_are_bounded_before_anything_is_read() {
    let fixture = portable_fixture().await;
    // A JSON body above its own small limit is refused whole.
    let huge = "A".repeat(49 * 1024 * 1024);
    let body =
        format!(r#"{{"sources":[{{"fileName":"a.safetensors","contentBase64":"{huge}"}}]}}"#);
    let (status, _, bytes) = request_raw(
        fixture.app.clone(),
        "POST",
        "/api/v1/ref-mods/import",
        body,
        &[("content-type", "application/json")],
    )
    .await;
    assert_eq!(
        status,
        StatusCode::PAYLOAD_TOO_LARGE,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    // A folder holding more RefMods than one import takes is refused by count.
    let folder = fixture.state.settings.data_dir.join("refmods").join("many");
    std::fs::create_dir_all(&folder).unwrap();
    for index in 0..65 {
        std::fs::write(folder.join(format!("m{index:02}.safetensors")), b"x").unwrap();
    }
    let (status, error) =
        import_json(&fixture, json!([{"path": folder.display().to_string()}])).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error["detail"].as_str().unwrap().contains("holds 65"),
        "{error}"
    );
}

#[tokio::test]
async fn relink_refreshes_the_metadata_the_file_declares() {
    let fixture = portable_fixture().await;
    let old = small_refmod(
        Some(&small_meta("coat", "old description")),
        [1, 2, 4],
        "F16",
        11,
    );
    let (_, body) = upload(
        &fixture,
        "/api/v1/ref-mods/import",
        &[("file", "coat.safetensors", &old)],
    )
    .await;
    let id = body["imported"][0]["id"].as_str().unwrap().to_owned();
    // The same latent, re-described upstream.
    let mut meta = small_meta("coat", "a red wool coat");
    meta["concept_type"] = json!("clothing");
    meta["mode"] = json!("full");
    let new = small_refmod(Some(&meta), [1, 2, 4], "F16", 11);
    // SW-6062: an installed RefMod is never relinked — queued jobs may pin its bytes.
    let path = refmod_artifact_path(&fixture.state.settings.data_dir, &id).unwrap();
    let installed = std::fs::read(&path).unwrap();
    let (status, error) = upload(
        &fixture,
        &format!("/api/v1/ref-mods/{id}/relink"),
        &[("file", "coat.safetensors", &new)],
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{error}");
    assert_eq!(error["code"], "refmod_relink_installed");
    assert_eq!(std::fs::read(&path).unwrap(), installed, "bytes untouched");
    // Once its file is missing, the re-described file relinks it.
    std::fs::remove_file(&path).unwrap();
    let (status, relinked) = upload(
        &fixture,
        &format!("/api/v1/ref-mods/{id}/relink"),
        &[("file", "coat.safetensors", &new)],
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{relinked}");
    assert_eq!(relinked["description"], "a red wool coat");
    assert_eq!(relinked["conceptType"], "clothing");
    assert_eq!(relinked["modeAlias"], "full");
    assert_eq!(relinked["promptHint"], "clothing: a red wool coat");
    assert_eq!(relinked["installState"], "installed");
}

/// SW-6058 x SW-6059: a project-scoped RefMod selected with a composition, end to end without a
/// model — the draft resolver prices it from the project library (copies included), submission
/// resolves and pins it, and the worker loads exactly that pinned file from the project library
/// with the per-RefMod options and composition passed through unchanged.
#[tokio::test]
async fn a_project_ref_mod_with_a_composition_is_priced_pinned_and_loaded_from_its_project() {
    let fixture = portable_fixture().await;
    let project = fixture.project_id.clone();
    let (status, body) = upload_to(
        &fixture,
        Some(&project),
        "adele.safetensors",
        &community_refmod(ADELE),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let entry = body["imported"][0].clone();
    let id = entry["id"].as_str().unwrap().to_owned();
    let tokens = entry["tokenCount"]
        .as_u64()
        .expect("an imported RefMod records its tokens");
    let selections = json!([{"id": id, "strength": 0.8, "options": {"copies": 2}}]);
    let composition = json!({"retention": 0.5, "axes": [{"id": "mood", "value": 0.25}]});

    // Preview: priced from the project library (the global library alone does not list it).
    let (status, preview) = compose(
        &fixture,
        json!({"projectId": project, "refModIds": selections, "refModComposition": composition}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    assert_eq!(preview["refModTokens"].as_u64(), Some(2 * tokens));
    assert_eq!(preview["blocks"].as_array().unwrap().len(), 2);
    let (status, _) = compose(&fixture, json!({"refModIds": selections})).await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "a project RefMod needs its project"
    );

    // Submit: resolved in the project library and pinned to its file.
    let (status, job) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": project, "model": "minimax_h3_ref", "mode": "reference_to_video",
            "prompt": "rain", "refModIds": selections, "refModComposition": composition,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let project_root = std::path::PathBuf::from(
        fixture
            .state
            .project_store
            .get_project(&project)
            .unwrap()
            .path,
    );
    let project_sha =
        sceneworks_core::hashing::sha256_file(&refmod_artifact_path(&project_root, &id).unwrap())
            .unwrap();
    assert_eq!(
        job["payload"]["refModIds"][0]["artifactSha256"],
        project_sha
    );
    assert_eq!(job["payload"]["refModComposition"], composition);

    // Worker: the queued payload's RefMod read from the project library by its pin.
    #[cfg(all(
        feature = "worker-test-support",
        any(
            target_os = "macos",
            all(not(target_os = "macos"), feature = "backend-candle")
        )
    ))]
    {
        let stored = fixture
            .state
            .jobs_store
            .get_job(job["id"].as_str().unwrap())
            .unwrap();
        let mut payload = stored.payload.clone();
        // The worker's funnel reads the model's declared cap from the resolved entry.
        payload
            .entry("modelManifestEntry")
            .or_insert_with(|| json!({"limits": {"maxRefMods": 8}}));
        let (conditioning, sent) =
            sceneworks_worker::test_support::minimax_h3_ref_mod_engine_parts(
                &fixture.state.settings.data_dir,
                Some(&project_root),
                &payload,
            )
            .unwrap();
        let [sceneworks_worker::test_support::gen_core::Conditioning::RefModLatent {
            strength,
            options,
            ..
        }] = conditioning.as_slice()
        else {
            panic!("one RefMod conditioning");
        };
        assert_eq!(*strength, 0.8);
        assert_eq!(options.copies, 2);
        let sent = sent.expect("the composition rides to the engine");
        assert_eq!(sent.retention, 0.5);
        assert_eq!(sent.axes.len(), 1);
        // The global library holds no such file: the project library is what was read.
        assert!(!refmod_artifact_path(&fixture.state.settings.data_dir, &id)
            .unwrap()
            .exists());
    }
}

/// SW-6062: an uploaded sidecar over the metadata bound, or one not named `<stem>.json`, is
/// refused with the same typed code as the inline and host-path imports.
#[tokio::test]
async fn an_uploaded_sidecar_is_refused_with_a_typed_code() {
    let fixture = portable_fixture().await;
    let oversized =
        vec![b' '; usize::try_from(sceneworks_core::refmod::REFMOD_MAX_SIDECAR_BYTES).unwrap() + 1];
    let (status, error) = upload(
        &fixture,
        "/api/v1/ref-mods/import",
        &[
            ("file", "a.safetensors", b"RMOD"),
            ("sidecar", "a.json", &oversized),
        ],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "oversized", "{error}");
    assert_eq!(
        error["context"]["rejected"][0]["fileName"], "a.json",
        "{error}"
    );

    let (status, error) = upload(
        &fixture,
        "/api/v1/ref-mods/import",
        &[
            ("file", "a.safetensors", b"RMOD"),
            ("sidecar", "a.txt", b"{}"),
        ],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "bad_sidecar", "{error}");
    assert!(artifact_dirs(&fixture).is_empty());
}

/// The workflow `job` (an image render) writes into its output, as a PNG another install opens.
fn shared_png(job: &Value) -> Vec<u8> {
    let share = sceneworks_core::workflow_share::build_workflow_share_from(
        &sceneworks_core::workflow_share::WorkflowAssetFacts {
            mode: "text_to_image".to_owned(),
            model: "minimax_h3_image".to_owned(),
            prompt: "rain".to_owned(),
            negative_prompt: String::new(),
            seed: 7,
            width: Some(1024),
            height: Some(768),
        },
        job["payload"].as_object().unwrap(),
    );
    let scratch = tempfile::tempdir().unwrap();
    crate::tests::workflows::sceneworks_png(&scratch, Some(&share))
}

/// How `fixture`'s install resolves the first RefMod of a shared PNG.
async fn open_shared(fixture: &Fixture, png: &[u8]) -> Value {
    let (status, body) = crate::tests::workflows::inspect(
        fixture.app.clone(),
        "shared.png",
        png,
        &[("projectId", fixture.project_id.as_str())],
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    body["resolution"]["refMods"][0].clone()
}

/// SW-7369: the route a shared recipe takes between two people. Export and import both rewrite the
/// file's header, so the recipient's file never has the sender's digest; its latent does match, and
/// the render is accepted with the recipient's own pin.
#[tokio::test]
async fn a_ref_mod_exported_to_another_install_resolves_and_renders_there() {
    let sender = portable_fixture().await;
    let source = small_refmod(Some(&small_meta("Ada", "red hair")), [1, 2, 4], "F16", 3);
    let (_, body) = upload(
        &sender,
        "/api/v1/ref-mods/import",
        &[("file", "Ada.safetensors", &source)],
    )
    .await;
    let sent = body["imported"][0].clone();
    let id = sent["id"].as_str().unwrap().to_owned();
    let (status, job) =
        submit_image(&sender, json!({"refModIds": [{"id": id, "strength": 0.6}]})).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let png = shared_png(&job);
    assert_eq!(open_shared(&sender, &png).await["catalogId"], json!(id));

    let (_, _, plain) = export(&sender, &id, "").await;
    let (status, _) = request(
        sender.app.clone(),
        "PATCH",
        &format!("/api/v1/ref-mods/{id}"),
        json!({"name": "Someone Else"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (_, _, renamed) = export(&sender, &id, "").await;
    let (_, _, stripped) = export(&sender, &id, "?provenance=strip").await;

    for (case, file) in [
        ("plain", plain),
        ("renamed", renamed),
        ("stripped", stripped),
    ] {
        let recipient = with_linked_engine(install(None).await);
        assert_eq!(open_shared(&recipient, &png).await["state"], "missing");
        // Another RefMod there is never used instead, even with the same name.
        let other = small_refmod(Some(&small_meta("Ada", "red hair")), [1, 2, 4], "F16", 4);
        upload(
            &recipient,
            "/api/v1/ref-mods/import",
            &[("file", "Ada.safetensors", &other)],
        )
        .await;
        assert_eq!(open_shared(&recipient, &png).await["state"], "missing");

        let (status, body) = upload(
            &recipient,
            "/api/v1/ref-mods/import",
            &[("file", "received.safetensors", &file)],
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{case}: {body}");
        let received = &body["imported"][0];
        assert_ne!(received["artifactSha256"], sent["artifactSha256"], "{case}");
        let found = open_shared(&recipient, &png).await;
        assert_eq!(found["state"], "resolved", "{case}: {found}");
        assert_eq!(found["catalogId"], received["id"], "{case}");
        assert_eq!(found["name"], received["name"], "{case}");
        assert_eq!(found["catalogSha256"], received["artifactSha256"], "{case}");

        // The recipient's pin renders; the sender's would be refused as a changed file.
        let pinned = |sha: &Value| json!({"refModIds": [{"id": found["catalogId"], "strength": found["strength"], "artifactSha256": sha}]});
        let (status, job) = submit_image(&recipient, pinned(&found["catalogSha256"])).await;
        assert_eq!(status, StatusCode::CREATED, "{case}: {job}");
        assert_eq!(
            job["payload"]["refModIds"][0]["latentSha256"], sent["latentSha256"],
            "{case}"
        );
        let (status, _) = submit_image(&recipient, pinned(&found["artifactSha256"])).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{case}");

        // What the recipient shares goes back to the sender's RefMod the same way.
        let back = open_shared(&sender, &shared_png(&job)).await;
        assert_eq!(back["catalogId"], json!(id), "{case}: {back}");
    }

    // A file saved before latent digests were recorded matches only where it was made.
    let mut older = job.clone();
    older["payload"]["refModIds"][0]
        .as_object_mut()
        .unwrap()
        .remove("latentSha256");
    let older = shared_png(&older);
    assert_eq!(open_shared(&sender, &older).await["catalogId"], json!(id));
    let recipient = with_linked_engine(install(None).await);
    upload(
        &recipient,
        "/api/v1/ref-mods/import",
        &[("file", "Ada.safetensors", &export(&sender, &id, "").await.2)],
    )
    .await;
    let missing = open_shared(&recipient, &older).await;
    assert_eq!(missing["state"], "missing");
    assert!(
        missing["detail"]
            .as_str()
            .unwrap()
            .contains("select it yourself"),
        "{missing}"
    );
}

/// A recipe whose two RefMods hold the same latent needs two saved copies, and saving the second
/// by exporting and importing the first, as the report says, is enough.
#[tokio::test]
async fn a_recipe_using_the_same_ref_mod_content_twice_asks_for_a_second_copy() {
    let sender = portable_fixture().await;
    let file = small_refmod(Some(&small_meta("Ada", "red hair")), [1, 2, 4], "F16", 3);
    let mut ids = Vec::new();
    for _ in 0..2 {
        let (status, body) = upload(
            &sender,
            "/api/v1/ref-mods/import",
            &[("file", "Ada.safetensors", &file)],
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        ids.push(body["imported"][0]["id"].clone());
    }
    let (status, job) = submit_image(
        &sender,
        json!({"refModIds": [{"id": ids[0]}, {"id": ids[1], "strength": 0.5}]}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let png = shared_png(&job);

    let recipient = with_linked_engine(install(None).await);
    let open = || async {
        let (_, body) = crate::tests::workflows::inspect(
            recipient.app.clone(),
            "shared.png",
            &png,
            &[("projectId", recipient.project_id.as_str())],
        )
        .await;
        body["resolution"]["refMods"].as_array().unwrap().clone()
    };
    let (_, first) = upload(
        &recipient,
        "/api/v1/ref-mods/import",
        &[("file", "Ada.safetensors", &file)],
    )
    .await;
    let first = first["imported"][0]["id"].as_str().unwrap().to_owned();
    // Either entry may get the one copy: an import stamps its time in seconds, so this copy can be
    // the exact file of the sender's second RefMod.
    let found = open().await;
    let (resolved, missing): (Vec<_>, Vec<_>) = found
        .iter()
        .partition(|ref_mod| ref_mod["state"] == "resolved");
    assert_eq!((resolved.len(), missing.len()), (1, 1), "{found:?}");
    assert_eq!(resolved[0]["catalogId"], json!(first));
    let detail = missing[0]["detail"].as_str().unwrap();
    assert!(detail.contains("second copy"), "{detail}");

    let (_, _, exported) = export(&recipient, &first, "").await;
    upload(
        &recipient,
        "/api/v1/ref-mods/import",
        &[("file", "Ada.safetensors", &exported)],
    )
    .await;
    let found = open().await;
    for ref_mod in &found {
        assert_eq!(ref_mod["state"], "resolved", "{found:?}");
    }
    assert_ne!(found[0]["catalogId"], found[1]["catalogId"]);
}
