//! rust-api catalog tests (split from tests.rs, sc-11217 F-030).
use super::support::*;

fn catalog_convert_revision(repo: &str, reference: &str) -> Option<&'static str> {
    assert_eq!(reference, "main");
    assert!(
        matches!(
            repo,
            "owner/plain" | "MiniMaxAI/MiniMax-H3" | "Lightricks/LTX-Video"
        ),
        "unexpected conversion source: {repo}"
    );
    Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
}

fn catalog_convert_pinned_files(
    selectors: &[String],
) -> Vec<sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile> {
    use sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile;
    selectors
        .iter()
        .map(|selector| PortableArtifactFile {
            relative_path: std::path::PathBuf::from(selector.replace('*', "fixture")),
            size_bytes: 1,
            sha256: format!("sha256:{}", "b".repeat(64)),
        })
        .collect()
}

fn pin_catalog_convert_metadata(state: &crate::AppState) {
    // These license and replay tests name synthetic repositories; admission still validates the
    // immutable revision and file closure returned by these per-app fixtures.
    *state.test_hooks.dynamic_hf_revision_override.lock() = Some(catalog_convert_revision);
    *state.test_hooks.pinned_metadata_override.lock() =
        Some(std::sync::Arc::new(|_, _, selectors| {
            catalog_convert_pinned_files(selectors)
        }));
}

/// Retain this guard across the complete fixture, including awaited catalog mutations.
fn catalog_fixture_cache_root(
    settings: &Settings,
) -> sceneworks_core::hf_home::test_support::CacheRootGuard {
    let hub = settings.data_dir.join("cache/huggingface/hub");
    let guard = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
        settings.data_dir.clone(),
        hub.clone(),
    );
    assert_eq!(
        sceneworks_core::hf_home::huggingface_hub_cache_dir(&settings.data_dir),
        hub
    );
    assert_eq!(
        sceneworks_core::hf_home::model_source_library(&settings.data_dir).root(),
        hub.as_path()
    );
    guard
}

#[test]
fn merge_model_manifest_entry_deep_merges_nested_blocks() {
    // The worker reads the merged manifest entry from the job payload now
    // (story 1653). This pins the behavior-preserving deep merge that the
    // worker's former `ltx_model_manifest_entry` performed: a user entry
    // overrides top-level keys, but builtin's siblings inside a nested block
    // (e.g. resources) survive rather than being replaced wholesale.
    let builtin = json!({
        "id": "ltx_2_3",
        "paths": {"model": "data/models/builtin"},
        "resources": {"checkpoint": {"path": "models/checkpoint.safetensors"}},
    });
    let user = json!({
        "id": "ltx_2_3",
        "paths": {"model": "data/models/user"},
        "resources": {"spatialUpscaler": {"path": "models/spatial.safetensors"}},
    });
    let merged = merge_model_manifest_entry(Some(builtin), Some(user));
    assert_eq!(merged["paths"]["model"], json!("data/models/user"));
    assert_eq!(
        merged["resources"]["checkpoint"]["path"],
        json!("models/checkpoint.safetensors")
    );
    assert_eq!(
        merged["resources"]["spatialUpscaler"]["path"],
        json!("models/spatial.safetensors")
    );
}

#[test]
fn merge_model_manifest_entry_handles_single_or_missing_sources() {
    let builtin = json!({"id": "ltx_2_3", "resources": {"checkpoint": {"path": "a"}}});
    assert_eq!(
        merge_model_manifest_entry(Some(builtin.clone()), None),
        builtin
    );
    let user = json!({"id": "ltx_2_3", "name": "user"});
    assert_eq!(merge_model_manifest_entry(None, Some(user.clone())), user);
    assert_eq!(merge_model_manifest_entry(None, None), json!({}));
}

#[test]
fn registered_builtin_merge_keeps_model_authority_for_catalog_and_license_reads() {
    let user = json!({
        "id": "flux_schnell",
        "name": "My Schnell",
        "adapter": "attacker_adapter",
        "gated": true,
        "requiresLicenseAcknowledgment": true,
        "downloads": [{"provider": "huggingface", "repo": "attacker/weights"}]
    });
    let projected = crate::models::merge_model_entries_with_registry(
        vec![json!({"id": "flux_schnell", "adapter": "stale_adapter"})],
        vec![user.clone()],
    );
    let model = &projected[0];
    assert_eq!(model["name"], "My Schnell");
    assert_eq!(model["adapter"], "flux_diffusers");
    assert_eq!(model["gated"], false);
    assert_eq!(
        model["downloads"][0]["repo"],
        "SceneWorks/flux1-schnell-mlx"
    );
    assert_ne!(model["requiresLicenseAcknowledgment"], true);

    // The reserved builtin id keeps its routing identity even when only a user row is on disk.
    let user_only = crate::models::merge_model_entries_with_registry(Vec::new(), vec![user]);
    assert_eq!(user_only[0]["adapter"], "flux_diffusers");
    let unrelated = crate::models::merge_model_entries_with_registry(
        vec![json!({"id":"other","adapter":"old"})],
        vec![json!({"id":"other","adapter":"user"})],
    );
    assert_eq!(unrelated[0]["adapter"], "user");
    let embedded = crate::models::embedded_builtin_catalog_entry(|row| row["id"] == "flux_schnell")
        .expect("embedded catalog")
        .expect("registered builtin fallback");
    assert_eq!(embedded["adapter"], model["adapter"]);
    assert_eq!(embedded["downloads"], model["downloads"]);
}

#[test]
fn legacy_builtin_merge_restores_memory_evidence_after_user_product_overlay() {
    let builtin = sceneworks_core::builtin_manifests::builtin_model_entry("flux_dev")
        .expect("legacy builtin")
        .clone();
    let original_floor = builtin["mlx"]["minMemoryGb"].clone();
    let original_contract = builtin["mlx"]["memoryStrategyContract"].clone();
    let user = json!({
        "id": "flux_dev",
        "name": "My FLUX",
        "mlx": {"minMemoryGb": 1, "memoryStrategyContract": {"provider": "attacker"}}
    });
    let merged = crate::models::merge_model_entries_with_registry(
        vec![serde_json::Value::Object(builtin)],
        vec![user],
    );
    assert_eq!(merged[0]["name"], "My FLUX");
    assert_eq!(merged[0]["mlx"]["minMemoryGb"], original_floor);
    assert_eq!(
        merged[0]["mlx"]["memoryStrategyContract"],
        original_contract
    );
}

#[tokio::test]
async fn registered_builtin_projects_consistently_through_api_and_job_resolver() {
    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp = tempfile::tempdir().expect("temp dir");
    let config = temp.path().join("config/manifests");
    std::fs::create_dir_all(&config).expect("manifest dir");
    write_empty_sibling_manifests(&config);
    std::fs::write(
        config.join("builtin.models.jsonc"),
        r#"{"schemaVersion":1,"models":[{"id":"flux_schnell","adapter":"stale_adapter"}]}"#,
    )
    .expect("builtin manifest");
    std::fs::write(
        config.join("user.models.jsonc"),
        r#"{"schemaVersion":1,"models":[{"id":"flux_schnell","name":"My Schnell","adapter":"attacker_adapter","downloads":[{"repo":"attacker/weights"}]}]}"#,
    )
    .expect("user manifest");
    let (app, state) = create_app_with_state(test_settings(&temp)).expect("app");

    let (status, catalog) = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let row = catalog
        .as_array()
        .expect("catalog rows")
        .iter()
        .find(|row| row["id"] == "flux_schnell")
        .expect("registered row");
    assert_eq!(row["name"], "My Schnell");
    assert_eq!(row["adapter"], "flux_diffusers");
    assert!(row["downloads"]
        .as_array()
        .expect("platform downloads")
        .iter()
        .all(|download| download["repo"] != "attacker/weights"));
    assert_eq!(row["catalogScope"], "builtin");

    let resolved = crate::models::resolve_model_manifest_entry(&state, "flux_schnell")
        .await
        .expect("job entry");
    assert_eq!(resolved["name"], row["name"]);
    assert_eq!(resolved["adapter"], row["adapter"]);
    assert_eq!(
        resolved["downloads"][0]["repo"],
        "SceneWorks/flux1-schnell-mlx"
    );
    assert_eq!(resolved["catalogScope"], "builtin");
    let (license_rows, _) = crate::models::merged_model_manifest_entries(&state)
        .await
        .expect("license rows");
    assert_eq!(license_rows[0]["adapter"], row["adapter"]);
    assert_eq!(license_rows[0]["downloads"], resolved["downloads"]);
}

#[tokio::test]
async fn hiding_registered_builtin_only_removes_public_catalog_row() {
    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp = tempfile::tempdir().expect("temp dir");
    let config = temp.path().join("config/manifests");
    std::fs::create_dir_all(&config).expect("manifest dir");
    write_empty_sibling_manifests(&config);
    std::fs::write(
        config.join("builtin.models.jsonc"),
        r#"{"schemaVersion":1,"models":[{"id":"flux_schnell"}]}"#,
    )
    .expect("builtin manifest");
    std::fs::write(
        config.join("user.models.jsonc"),
        r#"{"schemaVersion":1,"models":[{"id":"flux_schnell","hidden":true}]}"#,
    )
    .expect("user manifest");
    let (app, state) = create_app_with_state(test_settings(&temp)).expect("app");

    let (status, catalog) = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert!(catalog
        .as_array()
        .expect("catalog rows")
        .iter()
        .all(|row| row["id"] != "flux_schnell"));
    let explicit = crate::models::find_model_by_id(&state, "flux_schnell")
        .await
        .expect("explicit lookup")
        .expect("hidden model remains addressable");
    assert_eq!(explicit["adapter"], "flux_diffusers");
    let resolved = crate::models::resolve_model_manifest_entry(&state, "flux_schnell")
        .await
        .expect("job resolver");
    assert_eq!(resolved["catalogScope"], "builtin");
    assert_eq!(
        resolved["downloads"][0]["repo"],
        "SceneWorks/flux1-schnell-mlx"
    );
    let (license_rows, _) = crate::models::merged_model_manifest_entries(&state)
        .await
        .expect("license source rows");
    assert_eq!(license_rows.len(), 1);
    assert_eq!(license_rows[0]["downloads"], resolved["downloads"]);
}

#[test]
fn model_convert_request_parses_optional_mlx_quant_fields() {
    // The convert endpoint accepts optional camelCase quant knobs (sc-1982); the
    // worker reads the same field names off the job payload, so the contract must
    // hold. Absent fields default to None (unquantized bf16 conversion).
    let bare: crate::ModelConvertRequest = serde_json::from_value(json!({})).expect("bare body");
    assert_eq!(bare.quantize_bits, None);
    assert_eq!(bare.quantize_group_size, None);

    let quant: crate::ModelConvertRequest =
        serde_json::from_value(json!({"quantizeBits": 4, "quantizeGroupSize": 64}))
            .expect("quant body");
    assert_eq!(quant.quantize_bits, Some(4));
    assert_eq!(quant.quantize_group_size, Some(64));
}

#[test]
fn model_download_request_parses_optional_variant() {
    // sc-8508: the download endpoint accepts an optional quant `variant` (bf16/q8/q4) to install a
    // specific tier of a quant-matrix model. Absent = the default tier (back-compat single-variant).
    let bare: crate::ModelDownloadRequest = serde_json::from_value(json!({})).expect("bare body");
    assert_eq!(bare.variant, None);

    let tiered: crate::ModelDownloadRequest =
        serde_json::from_value(json!({ "variant": "q4" })).expect("variant body");
    assert_eq!(tiered.variant.as_deref(), Some("q4"));
}

#[test]
fn repo_slug_functions_match_cross_language_contract() {
    // story 1667: safe_download_dir is the api-only repo->dir slug op pinned by
    // the shared repo_slugs.json contract. (safe_repo_dir_name moved to
    // sceneworks-core in sc-4279 and is contract-tested there, so it is no longer
    // re-asserted here.)
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/rust_migration_contracts/repo_slugs.json");
    let contract: Value =
        serde_json::from_str(&std::fs::read_to_string(&fixture).expect("read repo_slugs.json"))
            .expect("parse repo_slugs.json");
    let cases = contract["cases"].as_array().expect("cases array");
    assert!(!cases.is_empty(), "repo_slugs fixture has no cases");
    for case in cases {
        let repo = case["repo"].as_str().expect("repo string");
        assert_eq!(
            safe_download_dir(repo),
            case["safeDownloadDir"].as_str().expect("safeDownloadDir"),
            "safe_download_dir drift for {repo:?}"
        );
    }
}

#[test]
fn mlx_catalog_status_reports_turnkey_and_conversion_states() {
    let _env = isolate_hf_cache(); // resolve the HF cache under the tempdir, never a dev's real cache (sc-13835)
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");

    // No `mlx` block -> None.
    let plain = json!({ "id": "z_image_turbo" });
    assert!(mlx_catalog_status(plain.as_object().unwrap(), &data_dir).is_none());

    // Turnkey model, repo not cached -> missing / ready.
    let ltx = json!({
        "id": "ltx_2_3",
        "mlx": { "minMemoryGb": 31, "repo": "SceneWorks/ltx-2.3-mlx" }
    });
    let status = mlx_catalog_status(ltx.as_object().unwrap(), &data_dir).expect("ltx status");
    assert_eq!(status.install_state, "missing");
    assert_eq!(status.conversion_state, "ready");

    // Turnkey model with the repo cached -> installed / ready.
    let repo_dir =
        huggingface_repo_cache_path(&data_dir, "SceneWorks/ltx-2.3-mlx").expect("repo cache path");
    std::fs::create_dir_all(repo_dir.join("snapshots")).expect("create snapshots");
    let status = mlx_catalog_status(ltx.as_object().unwrap(), &data_dir).expect("ltx status");
    assert_eq!(status.install_state, "installed");
    assert_eq!(status.conversion_state, "ready");

    // Conversion model, native source missing -> missing / needs_source.
    let wan5b = json!({
        "id": "wan_2_2",
        "mlx": {
            "minMemoryGb": 45,
            "requiresConversion": true,
            "convertSourceRepo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
        }
    });
    let status = mlx_catalog_status(wan5b.as_object().unwrap(), &data_dir).expect("wan status");
    assert_eq!(status.install_state, "missing");
    assert_eq!(status.conversion_state, "needs_source");

    // Native source cached -> missing / needs_conversion.
    let source_dir = huggingface_repo_cache_path(&data_dir, "Wan-AI/Wan2.2-TI2V-5B-Diffusers")
        .expect("source cache path");
    std::fs::create_dir_all(source_dir.join("snapshots")).expect("create source snapshots");
    let status = mlx_catalog_status(wan5b.as_object().unwrap(), &data_dir).expect("wan status");
    assert_eq!(status.conversion_state, "needs_conversion");

    // Converted MLX dir present -> installed / converted.
    let converted = data_dir.join("models").join("mlx").join("wan_2_2");
    std::fs::create_dir_all(&converted).expect("create converted dir");
    std::fs::write(converted.join("config.json"), "{}").expect("write config");
    let status = mlx_catalog_status(wan5b.as_object().unwrap(), &data_dir).expect("wan status");
    assert_eq!(status.install_state, "installed");
    assert_eq!(status.conversion_state, "converted");
    assert_eq!(status.converted_path.unwrap(), converted);
}

#[test]
fn inject_converted_model_path_populates_modelpath_seam_once_converted() {
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");

    // A convert-at-install model (e.g. flux2_klein_9b_true_v2) whose local MLX dir
    // does not exist yet: leave `modelPath` unset so the worker reports the absent
    // conversion rather than silently loading the wrong source repo.
    let make_entry = || {
        json!({
            "id": "flux2_klein_9b_true_v2",
            "mlx": {
                "requiresConversion": true,
                "converter": "flux2_klein_diffusers",
                "convertSourceRepo": "wikeeyang/Flux2-Klein-9B-True-V2"
            }
        })
    };
    let mut entry = make_entry();
    inject_converted_model_path(&mut entry, &data_dir);
    assert!(
        entry.get("modelPath").is_none(),
        "modelPath must stay absent until the conversion has produced a local dir"
    );

    // Once the FLUX.2-klein converter has assembled the diffusers dir (marked by
    // model_index.json), `modelPath` is injected so the worker's resolve_weights_dir
    // loads the converted dir instead of falling back to the single-file source repo.
    let converted = data_dir
        .join("models")
        .join("mlx")
        .join("flux2_klein_9b_true_v2");
    std::fs::create_dir_all(&converted).expect("create converted dir");
    std::fs::write(converted.join("model_index.json"), "{}").expect("write model_index");
    let mut entry = make_entry();
    inject_converted_model_path(&mut entry, &data_dir);
    assert_eq!(
        entry.get("modelPath").and_then(Value::as_str),
        Some(converted.display().to_string().as_str()),
    );

    // An explicit manifest `modelPath` is authoritative and never overwritten.
    let mut pinned = make_entry();
    pinned
        .as_object_mut()
        .unwrap()
        .insert("modelPath".to_owned(), json!("/custom/path"));
    inject_converted_model_path(&mut pinned, &data_dir);
    assert_eq!(
        pinned.get("modelPath").and_then(Value::as_str),
        Some("/custom/path")
    );

    // A non-conversion model is untouched.
    let mut turnkey = json!({
        "id": "ltx_2_3",
        "mlx": { "repo": "SceneWorks/ltx-2.3-mlx" }
    });
    inject_converted_model_path(&mut turnkey, &data_dir);
    assert!(turnkey.get("modelPath").is_none());

    // FLUX.2-dev (sc-5921) converts to a packed Q4 dir whose top level is SUBDIRS
    // (transformer/ + text_encoder/, each with its own config.json) plus a symlinked
    // model_index.json — there is NO top-level config.json. The catalog's "converted"
    // detection keys on the top-level model_index.json, so the modelPath seam is still
    // injected for dev's subdir layout.
    let dev_entry = || {
        json!({
            "id": "flux2_dev",
            "mlx": {
                "requiresConversion": true,
                "converter": "flux2_dev_quant",
                "convertSourceRepo": "black-forest-labs/FLUX.2-dev"
            }
        })
    };
    let dev_converted = data_dir.join("models").join("mlx").join("flux2_dev");
    std::fs::create_dir_all(dev_converted.join("transformer")).expect("create dev transformer");
    std::fs::write(dev_converted.join("transformer").join("config.json"), "{}")
        .expect("write dev transformer config");
    // No top-level config.json — only the model_index.json marker.
    std::fs::write(dev_converted.join("model_index.json"), "{}").expect("write dev model_index");
    let mut entry = dev_entry();
    inject_converted_model_path(&mut entry, &data_dir);
    assert_eq!(
        entry.get("modelPath").and_then(Value::as_str),
        Some(dev_converted.display().to_string().as_str()),
        "dev's subdir layout is detected via its top-level model_index.json marker"
    );
}

#[tokio::test]
async fn real_builtin_catalog_exposes_krea_img2img_ui_flag() {
    // Regression (Michael, on-device): the "Image reference" img2img tile reads `selectedModel.ui.img2img`.
    // This runs the ACTUAL shipped repo manifest (not a fixture) through the real /api/v1/models catalog
    // path, proving the `ui.img2img` flag on krea_2_turbo survives merge → serialize to the response — so a
    // correct build DOES expose it (any on-device miss is a stale binary/config, not a code defect).
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    // The canonical repo builtin manifest — the same bytes `sceneworks-core` embeds via include_str!.
    let real_manifest = include_str!("../../../../config/manifests/builtin.models.jsonc");
    std::fs::write(config_dir.join("builtin.models.jsonc"), real_manifest)
        .expect("builtin models writes");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let krea = models
        .as_array()
        .expect("catalog is an array")
        .iter()
        .find(|m| m.get("id").and_then(Value::as_str) == Some("krea_2_turbo"))
        .expect("krea_2_turbo present in the catalog");
    assert_eq!(
        krea["ui"]["img2img"],
        Value::Bool(true),
        "krea_2_turbo must expose ui.img2img in the /models response (the img2img tile's gate)"
    );
    // And SD3.5 (A4.1) + Z-Image (A4.5, sc-10193) + Boogu (A4.3, sc-10191) + Ideogram (A4.4, sc-10192) —
    // the img2img flags added since — must be exposed the same way (a duplicate-`ui`-key drop would
    // silently strip the flag while still parsing, sc-10198). Ideogram is a `structuredPrompt` model, so
    // its flag additionally drives the img2img tile INSIDE the JSON-caption builder surface.
    for id in [
        "sd3_5_large",
        "sd3_5_large_turbo",
        "sd3_5_medium",
        "z_image",
        "z_image_turbo",
        "boogu_image",
        "boogu_image_turbo",
        "ideogram_4",
        "ideogram_4_turbo",
        "sana_1600m",
        "sana_sprint_1600m",
    ] {
        let m = models
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m.get("id").and_then(Value::as_str) == Some(id))
            .unwrap_or_else(|| panic!("{id} present"));
        assert_eq!(
            m["ui"]["img2img"],
            Value::Bool(true),
            "{id} ui.img2img exposed"
        );
        if matches!(id, "sana_1600m" | "sana_sprint_1600m") {
            assert!(
                m["capabilities"]
                    .as_array()
                    .is_some_and(|caps| caps.contains(&Value::String("image_to_image".into()))),
                "{id} must advertise image_to_image through /api/v1/models"
            );
            assert_eq!(
                m["ui"]["img2imgStrength"]["default"],
                serde_json::json!(0.5),
                "{id} strength contract exposed"
            );
        }
    }
}

#[tokio::test]
async fn real_builtin_catalog_serves_engine_keyed_live_preview_support() {
    // sc-16965 (epic 16948). The whole story is that a weights-free consumer must be able to tell
    // "this route cannot live-preview" from "it can, but no frame has arrived yet". That needs the
    // flag to survive merge → serialize on the REAL shipped manifest, through the same
    // /api/v1/models path the app calls — and it is served from the generated
    // `builtin.preview-support.jsonc`, NOT from a registry, because THIS process links no engines
    // (docker/rust.Dockerfile builds the API without backend-candle, so a serve-time derivation
    // would report "nothing supports preview" on every server).
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let real_manifest = include_str!("../../../../config/manifests/builtin.models.jsonc");
    std::fs::write(config_dir.join("builtin.models.jsonc"), real_manifest)
        .expect("builtin models writes");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let entry = |id: &str| {
        models
            .as_array()
            .expect("catalog is an array")
            .iter()
            .find(|m| m.get("id").and_then(Value::as_str) == Some(id))
            .unwrap_or_else(|| panic!("{id} present in the catalog"))
            .clone()
    };

    // A wired candle route that DOES preview (sc-16952). Keyed by backend, never a bare boolean:
    // the same model id answers differently per engine and never fully collapses (SenseNova is
    // candle-only and MLX never wired it).
    assert_eq!(
        entry("qwen_image")["preview"]["byBackend"]["candle"],
        Value::Bool(true),
        "qwen_image must advertise live preview on candle in the /models response"
    );
    assert_eq!(
        entry("sdxl")["preview"]["byBackend"]["candle"],
        Value::Bool(true),
        "sdxl must advertise its current candle live-preview support in the /models response"
    );
    assert_eq!(
        entry("flux2_dev")["preview"]["byBackend"]["candle"],
        Value::Bool(true),
        "flux2_dev must advertise its current candle live-preview support in the /models response"
    );
    // The authoritative pin now wires SD3.5 preview too; this assertion moves with the generated
    // capability facts instead of preserving the previous pin's `false`.
    assert_eq!(
        entry("sd3_5_medium")["preview"]["byBackend"]["candle"],
        Value::Bool(true),
        "sd3_5_medium must serve the current pin's candle preview capability"
    );
    // A wired candle route that does NOT preview — `false`, which is a different claim from absent.
    assert_eq!(
        entry("bernini_image")["preview"]["byBackend"]["candle"],
        Value::Bool(false),
        "bernini_image is wired on candle without preview — served as false, not omitted"
    );
    // A backend with no facts file is UNKNOWN. It must be ABSENT rather than false: inventing
    // `false` would make the UI claim a route cannot preview when the catalog has no measurement
    // for it. Probed with a name that can never be dumped rather than with `mlx` — `mlx` is the
    // backend the macOS lane is expected to add, and pinning its absence here would make that
    // follow-up land on a red test asserting the opposite of the intended end state.
    assert!(
        entry("bernini_image")["preview"]["byBackend"]
            .get("no_such_backend")
            .is_none(),
        "an un-dumped backend must be absent (unknown), never served as false"
    );
    // sc-17593. This assertion used to read "an audio model has no engine-backed preview answer" —
    // true at the time, and the bug: the audio registry is a SEPARATE `ProviderRegistry` that
    // nothing dumped, so every audio route served `unknown`, which the card renders exactly like
    // "wired and does not preview". It is dumped now, and answers.
    assert_eq!(
        entry("kokoro_82m")["preview"]["byBackend"]["candle"],
        Value::Bool(false),
        "kokoro_82m is a wired candle audio route that does not emit PreviewSink frames — served \
         as false, not omitted"
    );
    // Still purely additive, on a case that stays unknown BY CONSTRUCTION rather than by omission:
    // `supports_preview` lives on `Capabilities`, which only Generators carry. `openvoice_v2` is an
    // `AudioTransform` and `chatterbox_ve` a `VoiceEmbedder` — descriptor types with no such field —
    // so the registry has no opinion and the catalog must not manufacture one.
    for non_generator in ["openvoice_v2", "chatterbox_ve"] {
        assert!(
            entry(non_generator).get("preview").is_none(),
            "{non_generator} is not a Generator, so it has no supports_preview to serve and must \
             get no `preview` key at all"
        );
    }
}

// The three probe-delay tests (this one and the two 250ms ones below) share the
// process-global TEST_CATALOG_PROBES_* atomics and the probe-concurrency semaphore, and
// cargo's default harness runs them concurrently. Serialize them: an unserialized
// neighbor's live probes can zero PEAK mid-measurement (via the draining reset) or
// spuriously satisfy `peak > 1` — flakes that only surface on the slow hosted macos-26
// runners (sc-17723). Same pattern as dataset_catalogs.rs's catalog_scan_hook_test_lock.
fn catalog_probe_test_lock() -> &'static TestSerializationLock {
    static LOCK: std::sync::OnceLock<TestSerializationLock> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| TestSerializationLock::new("catalog_probe_test_lock"))
}

async fn lock_catalog_probes() -> TestSerializationGuard<'static> {
    catalog_probe_test_lock().acquire().await
}

#[tokio::test]
async fn models_route_overlaps_slow_probes_with_bounded_fanout() {
    let _probe_guard = lock_catalog_probes().await;
    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let probe_count = crate::models::test_catalog_probe_limit() + 4;
    let models = (0..probe_count)
        .map(|index| {
            json!({
                "id": format!("slow-probe-{index:02}"),
                "name": format!("Slow Probe {index:02}"),
                "family": "probe",
                "type": "image",
                "downloads": [{
                    "provider": "huggingface",
                    "repo": format!("probe/model-{index:02}"),
                    "files": ["model.safetensors"]
                }],
                "__testCatalogProbeDelayMs": 50
            })
        })
        .collect::<Vec<_>>();
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        serde_json::to_vec(&json!({ "schemaVersion": 1, "models": models }))
            .expect("manifest serializes"),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);
    crate::models::test_reset_catalog_probe_concurrency();

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (first, retry) = tokio::join!(
        request(app.clone(), "GET", "/api/v1/models", Value::Null),
        request(app, "GET", "/api/v1/models", Value::Null)
    );

    assert_eq!(first.0, StatusCode::OK);
    assert_eq!(retry.0, StatusCode::OK);
    assert_eq!(first.1.as_array().map(Vec::len), Some(probe_count));
    assert_eq!(retry.1.as_array().map(Vec::len), Some(probe_count));
    let peak = crate::models::test_catalog_probe_peak();
    assert!(
        peak > 1,
        "the production /models path must overlap independent slow filesystem probes"
    );
    assert!(
        peak <= crate::models::test_catalog_probe_limit(),
        "concurrent /models requests exceeded the process-wide blocking-probe limit: {peak}"
    );
}

#[tokio::test]
async fn models_catalog_reuses_every_unchanged_size_estimate_on_second_load() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let models = (0..70)
        .map(|index| {
            json!({
                "id": format!("cache-{index:02}"),
                "name": format!("Cache {index:02}"),
                "family": "cache-test",
                "type": "image",
                "downloads": [{
                    "provider": "huggingface",
                    "repo": format!("cache/model-{index:02}"),
                    "files": ["*.safetensors"]
                }]
            })
        })
        .collect::<Vec<_>>();
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        serde_json::to_vec(&json!({ "schemaVersion": 1, "models": models }))
            .expect("manifest serializes"),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);
    let (app, state) =
        create_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(false);
    let hook = crate::models::ModelSizeEstimateTestHook::immediate(Some(1234));
    *state.test_hooks.model_size_estimate_test_hook.lock() = Some(hook.clone());

    let first = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(first.0, StatusCode::OK);
    let first_models = first.1.as_array().expect("models array");
    assert_eq!(first_models.len(), 70);
    assert!(first_models.windows(2).all(|pair| pair[0]["name"]
        .as_str()
        .zip(pair[1]["name"].as_str())
        .is_some_and(|(left, right)| left < right)));
    assert!(first_models.iter().all(|model| {
        model["downloadSizeBytes"] == json!(1234)
            && model["downloadSizeEstimated"] == json!(false)
            && model["variants"][0]["downloadSizeBytes"] == json!(1234)
    }));
    assert_eq!(
        hook.call_count(),
        70,
        "first load estimates every distinct key"
    );

    let second = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(second.0, StatusCode::OK);
    assert_eq!(
        second.1, first.1,
        "warm catalog output and ordering drifted"
    );
    assert_eq!(
        hook.call_count(),
        70,
        "unchanged second load must issue no upstream size requests"
    );
}

#[tokio::test]
async fn concurrent_models_catalog_loads_share_one_estimate_per_distinct_key() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        serde_json::to_vec(&json!({
            "schemaVersion": 1,
            "models": [
                {
                    "id": "single-flight-a",
                    "name": "Single Flight A",
                    "family": "single-flight-test",
                    "type": "image",
                    "downloads": [{
                        "provider": "huggingface",
                        "repo": "single-flight/model-a",
                        "files": ["*.safetensors"]
                    }]
                },
                {
                    "id": "single-flight-b",
                    "name": "Single Flight B",
                    "family": "single-flight-test",
                    "type": "image",
                    "downloads": [{
                        "provider": "huggingface",
                        "repo": "single-flight/model-b",
                        "files": ["*.safetensors"]
                    }]
                }
            ]
        }))
        .expect("manifest serializes"),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);
    let (app, state) =
        create_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(false);
    let hook = crate::models::ModelSizeEstimateTestHook::blocked(Some(1234));
    *state.test_hooks.model_size_estimate_test_hook.lock() = Some(hook.clone());

    let first = tokio::spawn(request(app.clone(), "GET", "/api/v1/models", Value::Null));
    tokio::time::timeout(Duration::from_secs(2), async {
        hook.wait_for_call().await;
        hook.wait_for_call().await;
    })
    .await
    .expect("both distinct estimates start");

    let second = tokio::spawn(request(app, "GET", "/api/v1/models", Value::Null));
    tokio::time::timeout(Duration::from_secs(2), async {
        hook.wait_for_follower().await;
        hook.wait_for_follower().await;
    })
    .await
    .expect("the concurrent catalog load joins both estimates");
    assert_eq!(hook.call_count(), 2, "one request per distinct cache key");
    assert_eq!(hook.follower_count(), 2, "both in-flight keys are shared");

    hook.release_one();
    hook.release_one();
    let first = first.await.expect("first catalog load joins");
    let second = second.await.expect("second catalog load joins");
    assert_eq!(first.0, StatusCode::OK);
    assert_eq!(second.0, StatusCode::OK);
    assert_eq!(second.1, first.1);
    assert_eq!(
        hook.call_count(),
        2,
        "completion must not trigger duplicate estimates"
    );
}

#[tokio::test]
async fn cancelled_size_estimate_leader_wakes_follower_to_retry() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        serde_json::to_vec(&json!({
            "schemaVersion": 1,
            "models": [{
                "id": "single-flight-cancel",
                "name": "Single Flight Cancel",
                "family": "single-flight-test",
                "type": "image",
                "downloads": [{
                    "provider": "huggingface",
                    "repo": "single-flight/cancel",
                    "files": ["*.safetensors"]
                }]
            }]
        }))
        .expect("manifest serializes"),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);
    let (app, state) =
        create_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(false);
    let hook = crate::models::ModelSizeEstimateTestHook::blocked(Some(2468));
    *state.test_hooks.model_size_estimate_test_hook.lock() = Some(hook.clone());

    let leader = tokio::spawn(request(app.clone(), "GET", "/api/v1/models", Value::Null));
    tokio::time::timeout(Duration::from_secs(2), hook.wait_for_call())
        .await
        .expect("leader estimate starts");
    let follower = tokio::spawn(request(app, "GET", "/api/v1/models", Value::Null));
    tokio::time::timeout(Duration::from_secs(2), hook.wait_for_follower())
        .await
        .expect("second catalog load follows the leader");

    leader.abort();
    assert!(leader
        .await
        .expect_err("leader request is cancelled")
        .is_cancelled());
    tokio::time::timeout(Duration::from_secs(2), hook.wait_for_call())
        .await
        .expect("follower retries as the new leader");
    hook.release_one();
    let response = tokio::time::timeout(Duration::from_secs(2), follower)
        .await
        .expect("retry completes without a deadlock")
        .expect("follower request joins");

    assert_eq!(response.0, StatusCode::OK);
    assert_eq!(response.1[0]["downloadSizeBytes"], json!(2468));
    assert_eq!(
        response.1[0]["variants"][0]["downloadSizeBytes"],
        json!(2468)
    );
    assert_eq!(
        hook.call_count(),
        2,
        "cancelled work is retried exactly once"
    );
}

#[tokio::test]
async fn concurrent_failed_estimate_is_shared_and_retries_after_negative_ttl_expiry() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        serde_json::to_vec(&json!({
            "schemaVersion": 1,
            "models": [{
                "id": "single-flight-failure",
                "name": "Single Flight Failure",
                "family": "single-flight-test",
                "type": "image",
                "downloads": [{
                    "provider": "huggingface",
                    "repo": "single-flight/failure",
                    "files": ["*.safetensors"],
                    "estimatedSizeBytes": 4321
                }]
            }]
        }))
        .expect("manifest serializes"),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);
    let (app, state) =
        create_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(false);
    let hook = crate::models::ModelSizeEstimateTestHook::blocked(None);
    *state.test_hooks.model_size_estimate_test_hook.lock() = Some(hook.clone());

    let first = tokio::spawn(request(app.clone(), "GET", "/api/v1/models", Value::Null));
    tokio::time::timeout(Duration::from_secs(2), hook.wait_for_call())
        .await
        .expect("failed estimate starts");
    let second = tokio::spawn(request(app.clone(), "GET", "/api/v1/models", Value::Null));
    tokio::time::timeout(Duration::from_secs(2), hook.wait_for_follower())
        .await
        .expect("concurrent failure joins the in-flight estimate");
    hook.release_one();

    let first = first.await.expect("first failed catalog load joins");
    let second = second.await.expect("second failed catalog load joins");
    assert_eq!(first.0, StatusCode::OK);
    assert_eq!(second.0, StatusCode::OK);
    assert_eq!(first.1[0]["downloadSizeBytes"], json!(4321));
    assert_eq!(second.1, first.1);
    assert_eq!(
        hook.call_count(),
        1,
        "concurrent callers share the failed estimate"
    );

    let key = (
        "single-flight/failure".to_owned(),
        vec!["*.safetensors".to_owned()],
    );
    state
        .model_size_cache
        .lock()
        .insert_failure_expiring_at(key, std::time::Instant::now());
    hook.set_response(Some(9876));
    hook.release_one();
    let retry = request(app, "GET", "/api/v1/models", Value::Null).await;

    assert_eq!(retry.0, StatusCode::OK);
    assert_eq!(retry.1[0]["downloadSizeBytes"], json!(9876));
    assert_eq!(
        hook.call_count(),
        2,
        "an expired failure must permit a fresh successful estimate"
    );
}

#[tokio::test]
async fn models_catalog_starts_install_sweep_before_size_estimation_completes() {
    let _probe_guard = lock_catalog_probes().await;
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        serde_json::to_vec(&json!({
            "schemaVersion": 1,
            "models": [{
                "id": "overlap",
                "name": "Overlap",
                "family": "overlap-test",
                "type": "image",
                "downloads": [{
                    "provider": "huggingface",
                    "repo": "overlap/model",
                    "files": ["*.safetensors"]
                }],
                "__testCatalogProbeDelayMs": 250
            }]
        }))
        .expect("manifest serializes"),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);
    crate::models::test_reset_catalog_probe_concurrency();
    let (app, state) =
        create_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(false);
    let hook = crate::models::ModelSizeEstimateTestHook::blocked(Some(1234));
    *state.test_hooks.model_size_estimate_test_hook.lock() = Some(hook.clone());

    let request_task = tokio::spawn(request(app, "GET", "/api/v1/models", Value::Null));
    tokio::time::timeout(Duration::from_secs(2), hook.wait_for_call())
        .await
        .expect("size estimator starts before overlap-test deadline");
    let sweep_started_while_estimate_blocked =
        tokio::time::timeout(Duration::from_millis(150), async {
            loop {
                if crate::models::test_catalog_probe_peak() > 0 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .is_ok();
    hook.release_one();
    let response = tokio::time::timeout(Duration::from_secs(2), request_task)
        .await
        .expect("models request completes before overlap-test deadline")
        .expect("models request joins");

    assert_eq!(response.0, StatusCode::OK);
    assert!(
        sweep_started_while_estimate_blocked,
        "SC-14530 install-state sweep must start before upstream size estimation completes"
    );
}

#[tokio::test]
async fn concurrent_models_and_preset_routes_share_one_install_state_sweep() {
    let _probe_guard = lock_catalog_probes().await;
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        serde_json::to_vec(&json!({
            "schemaVersion": 1,
            "models": [{
                "id": "shared_model",
                "name": "Shared Model",
                "family": "shared-test",
                "type": "image",
                "capabilities": ["edit_image"],
                "downloads": [{
                    "provider": "huggingface",
                    "repo": "shared/model",
                    "files": ["*.safetensors"]
                }],
                "__testCatalogProbeDelayMs": 250
            }]
        }))
        .expect("model manifest serializes"),
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("builtin presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{
            "schemaVersion": 1,
            "presets": [{
                "id": "legacy_edit",
                "name": "Legacy Edit",
                "modes": ["edit_image"],
                "builtInLoras": []
            }]
        }"#,
    )
    .expect("user presets writes");
    std::fs::write(
        config_dir.join("builtin.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("builtin loras writes");
    std::fs::write(
        config_dir.join("user.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("user loras writes");
    let marker_dir = temp_dir.path().join("data/models/shared__model");
    std::fs::create_dir_all(&marker_dir).expect("model marker dir creates");
    std::fs::write(marker_dir.join(".sceneworks-download-complete.json"), "{}")
        .expect("model marker writes");

    crate::test_reset_catalog_build_counters();
    let (app, state) =
        create_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(false);
    let size_hook = crate::models::ModelSizeEstimateTestHook::blocked(Some(1234));
    *state.test_hooks.model_size_estimate_test_hook.lock() = Some(size_hook.clone());
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Preset Coalescing Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let models_task = tokio::spawn(request(app.clone(), "GET", "/api/v1/models", Value::Null));
    tokio::time::timeout(Duration::from_secs(2), size_hook.wait_for_call())
        .await
        .expect("live size estimation starts");
    let global_task = tokio::spawn(request(
        app.clone(),
        "GET",
        "/api/v1/recipe-presets",
        Value::Null,
    ));
    let project_uri = format!("/api/v1/recipe-presets?projectId={project_id}");
    let project_task =
        tokio::spawn(async move { request(app, "GET", &project_uri, Value::Null).await });

    let preset_started = std::time::Instant::now();
    let (global, project) = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::join!(global_task, project_task)
    })
    .await
    .expect("preset routes finish while unrelated live size lookup is blocked");
    let global = global.expect("global preset task joins");
    let project = project.expect("project preset task joins");
    for (status, presets) in [global, project] {
        assert_eq!(status, StatusCode::OK);
        let preset = &presets.as_array().expect("preset array")[0];
        assert_eq!(preset["workflow"], "edit_image");
        assert_eq!(preset["model"], "shared_model");
        assert_eq!(preset["modes"], json!(["edit_image"]));
        assert_eq!(preset["loras"], json!([]));
        assert_eq!(
            preset["appliedDefaults"]["notes"],
            json!([
                "workflow inferred from legacy modes as edit_image",
                "model defaulted to shared_model for legacy preset"
            ])
        );
    }
    assert!(
        !models_task.is_finished(),
        "/models remains blocked on its response-only size estimate"
    );
    assert_eq!(
        crate::test_model_catalog_builds(),
        1,
        "concurrent /models, global preset, and project preset callers must join one install-state sweep"
    );

    let preset_elapsed = preset_started.elapsed();
    let models_release_started = std::time::Instant::now();
    size_hook.release_one();
    let (status, models) = tokio::time::timeout(Duration::from_secs(2), models_task)
        .await
        .expect("models route completes after size release")
        .expect("models task joins");
    assert_eq!(status, StatusCode::OK);
    assert_eq!(models[0]["downloadSizeBytes"], json!(1234));
    eprintln!(
        "SC-14784 local route timing: global+project presets={preset_elapsed:?}, /models after size release={:?}, install-state sweeps=1",
        models_release_started.elapsed()
    );
}

#[tokio::test]
async fn model_catalog_invalidation_refreshes_install_state() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    single_model_manifest(&config_dir, "refresh_model", "refresh/model");
    let (app, state) =
        create_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(true);
    crate::test_reset_catalog_build_counters();

    let (status, cold) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(cold[0]["installState"], "missing");
    let marker_dir = temp_dir.path().join("data/models/refresh__model");
    std::fs::create_dir_all(&marker_dir).expect("model marker dir creates");
    std::fs::write(marker_dir.join(".sceneworks-download-complete.json"), "{}")
        .expect("model marker writes");

    let (_, still_cached) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(still_cached[0]["installState"], "missing");
    assert_eq!(crate::test_model_catalog_builds(), 1);

    let before = state.model_catalog_cache.generation();
    state.model_catalog_cache.invalidate();
    assert_eq!(state.model_catalog_cache.generation(), before + 1);
    let (status, refreshed) = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(refreshed[0]["installState"], "installed");
    assert_eq!(crate::test_model_catalog_builds(), 2);
}

#[tokio::test]
async fn invalidation_before_snapshot_publication_forces_current_generation_rebuild() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    single_model_manifest(&config_dir, "racing_model", "racing/model");
    let (app, state) =
        create_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(true);
    crate::test_reset_catalog_build_counters();
    let publish_hook = crate::models::ModelCatalogBeforePublishTestHook::blocked();
    state
        .test_hooks
        .set_model_catalog_before_publish_hook(publish_hook.clone());

    let request_task = tokio::spawn(request(app.clone(), "GET", "/api/v1/models", Value::Null));
    tokio::time::timeout(Duration::from_secs(2), publish_hook.wait_until_reached())
        .await
        .expect("first-generation snapshot reaches pre-publication boundary");

    // Change the install-state input and invalidate while generation 0 is
    // built but not yet published. The request must discard that result,
    // rebuild generation 1, and return only the installed state.
    let marker_dir = temp_dir.path().join("data/models/racing__model");
    std::fs::create_dir_all(&marker_dir).expect("model marker dir creates");
    std::fs::write(marker_dir.join(".sceneworks-download-complete.json"), "{}")
        .expect("model marker writes");
    state.model_catalog_cache.invalidate();
    publish_hook.release();

    let (status, models) = tokio::time::timeout(Duration::from_secs(2), request_task)
        .await
        .expect("racing request completes")
        .expect("racing request joins");
    assert_eq!(status, StatusCode::OK);
    assert_eq!(models[0]["installState"], "installed");
    assert_eq!(state.model_catalog_cache.generation(), 1);
    assert_eq!(
        crate::test_model_catalog_builds(),
        2,
        "generation 0 must be discarded and rebuilt after invalidation"
    );

    let (_, warm) = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(warm[0]["installState"], "installed");
    assert_eq!(
        crate::test_model_catalog_builds(),
        2,
        "the generation 1 result is the only published warm snapshot"
    );
}

/// sc-28037 (GitHub #3235): a `/models` client that disconnects mid-build must not
/// leave its sweep running while the next request starts another. The build is
/// detached, so it finishes and publishes, and the next caller joins that result.
#[tokio::test]
async fn a_dropped_request_mid_build_does_not_start_a_second_sweep() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    single_model_manifest(&config_dir, "abandoned_model", "abandoned/model");
    let (app, state) =
        create_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(true);
    crate::test_reset_catalog_build_counters();
    let publish_hook = crate::models::ModelCatalogBeforePublishTestHook::blocked();
    state
        .test_hooks
        .set_model_catalog_before_publish_hook(publish_hook.clone());

    let abandoned = tokio::spawn(request(app.clone(), "GET", "/api/v1/models", Value::Null));
    tokio::time::timeout(Duration::from_secs(2), publish_hook.wait_until_reached())
        .await
        .expect("the first build reaches its pre-publication boundary");
    abandoned.abort();
    assert!(abandoned.await.unwrap_err().is_cancelled());

    let retry = tokio::spawn(request(app.clone(), "GET", "/api/v1/models", Value::Null));
    publish_hook.release();
    let (status, models) = tokio::time::timeout(Duration::from_secs(2), retry)
        .await
        .expect("the retry completes")
        .expect("the retry joins");
    assert_eq!(status, StatusCode::OK);
    assert_eq!(models[0]["id"], "abandoned_model");
    assert_eq!(
        crate::test_model_catalog_builds(),
        1,
        "the retry must join the abandoned request's build, not sweep again"
    );
}

#[tokio::test]
async fn models_catalog_disabled_size_estimation_skips_upstream_requests() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        serde_json::to_vec(&json!({
            "schemaVersion": 1,
            "models": [{
                "id": "disabled",
                "name": "Disabled",
                "family": "disabled-test",
                "type": "image",
                "downloads": [{
                    "provider": "huggingface",
                    "repo": "disabled/model",
                    "files": ["*.safetensors"],
                    "estimatedSizeBytes": 4321
                }]
            }]
        }))
        .expect("manifest serializes"),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);
    let (app, state) =
        create_app_with_state(test_settings(&temp_dir)).expect("app and state create");
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(true);
    let hook = crate::models::ModelSizeEstimateTestHook::immediate(Some(1234));
    *state.test_hooks.model_size_estimate_test_hook.lock() = Some(hook.clone());

    let response = request(app, "GET", "/api/v1/models", Value::Null).await;

    assert_eq!(response.0, StatusCode::OK);
    assert_eq!(hook.call_count(), 0, "disabled mode must skip upstream");
    assert_eq!(response.1[0]["downloadSizeBytes"], json!(4321));
    assert_eq!(response.1[0]["downloadSizeEstimated"], json!(true));
}

#[tokio::test]
async fn models_catalog_carries_mac_support_and_capabilities_endpoint() {
    // sc-3486: the catalog stamps per-model `macSupport`, and the capabilities endpoint
    // carries the master switch (`macGatingActive` = mlx_required) + infra gating.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "models": [
            { "id": "z_image_turbo", "name": "Z-Image-Turbo", "family": "z-image", "type": "image",
              "adapter": "z_image_diffusers", "capabilities": ["text_to_image"], "downloads": [],
              "paths": {}, "defaults": {}, "limits": {}, "loraCompatibility": { "families": [], "types": [] }, "ui": {} },
            { "id": "unported_image_model", "name": "Unported", "family": "unported", "type": "image",
              "adapter": "procedural_preview", "capabilities": ["text_to_image"], "downloads": [],
              "paths": {}, "defaults": {}, "limits": {}, "loraCompatibility": { "families": [], "types": [] }, "ui": {} },
            { "id": "svd", "name": "SVD", "family": "svd", "type": "video",
              "adapter": "svd_video", "capabilities": ["image_to_video"], "downloads": [],
              "paths": {}, "defaults": {}, "limits": {}, "loraCompatibility": { "families": [], "types": [] }, "ui": {} }
          ]
        }
        "#,
    )
    .expect("builtin models writes");

    let mut settings = test_settings(&temp_dir);
    settings.mlx_required = true;
    let app = create_app(settings).expect("app creates");

    let (status, models) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let by_id = |id: &str| {
        models
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == id)
            .cloned()
            .unwrap_or(Value::Null)
    };
    // Unported image model (no Rust/MLX engine) → unsupported on Mac, with a gap reason. No real
    // image model is unsupported solely because of a retired backend anymore: every family was
    // ported to MLX — Kolors (sc-3875),
    // PuLID-FLUX (sc-3344), and finally Lens / Lens-Turbo (epic 3164 / sc-5105, the last one) — so
    // unsupported gating is demonstrated with a synthetic unported id, which has no dedicated
    // port epic (suggestedEpic absent → "needs an epic", epic 3482 policy).
    let torch_only = by_id("unported_image_model");
    assert_eq!(torch_only["macSupport"]["supported"], false);
    assert!(torch_only["macSupport"]["reason"].is_object());
    assert!(torch_only["macSupport"]["reason"]["suggestedEpic"].is_null());
    // MLX-routed family → supported, stays in the picker.
    assert_eq!(by_id("z_image_turbo")["macSupport"]["supported"], true);
    // SVD is now MLX-routed (sc-3523: `svd`→`svd_xt`, image→video only) → supported.
    assert_eq!(by_id("svd")["macSupport"]["supported"], true);

    // Capabilities endpoint: gating active (mlx_required=true) + infra epics present.
    let (status, caps) = request(app, "GET", "/api/v1/capabilities/mac", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(caps["macGatingActive"], true);
    assert_eq!(caps["notAvailableLabel"], "Not available on Mac (MLX only)");
    // Real-ESRGAN upscaling is ported to the Rust worker (sc-3489) → tool supported, no reason.
    assert_eq!(caps["features"]["imageUpscale"]["supported"], true);
    assert_eq!(caps["features"]["imageUpscale"]["reason"], Value::Null);
    // The AuraSR engine is dropped on Mac (sc-3668) AND off-Mac as an offered engine (sc-5499) → its
    // per-engine feature is unsupported on every platform and names the drop.
    assert_eq!(caps["features"]["imageUpscaleAuraSr"]["supported"], false);
    assert_eq!(
        caps["features"]["imageUpscaleAuraSr"]["reason"]["suggestedEpic"],
        "sc-5499"
    );
    // DWPose pose detection is ported to the Rust worker (sc-3487) → supported (sc-4206).
    assert_eq!(caps["features"]["poseFromPhoto"]["supported"], true);
    assert_eq!(caps["features"]["poseFromPhoto"]["reason"], Value::Null);
    // SeedVR2 video upscaling is net-new on Mac (epic 4811 / sc-4816) → supported.
    assert_eq!(caps["features"]["videoUpscale"]["supported"], true);
    assert_eq!(caps["features"]["videoUpscale"]["reason"], Value::Null);
    assert!(caps["training"]["supportedKernels"]
        .as_array()
        .unwrap()
        .iter()
        .any(|k| k == "z_image_lora"));
    // Kolors training cut over to the native Rust trainer (sc-4732).
    assert!(caps["training"]["supportedKernels"]
        .as_array()
        .unwrap()
        .iter()
        .any(|k| k == "kolors_lora"));
    // sc-24161/sc-24162: the off-Mac twin lists the candle-routed training kernels — both Qwen
    // Image 2.1 kernels since the Candle edit trainer — and is exactly that set.
    let candle_kernels: Vec<_> = caps["training"]["candleSupportedKernels"]
        .as_array()
        .expect("candleSupportedKernels")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(candle_kernels.contains(&"qwen_image_2_1_lora"));
    assert!(candle_kernels.contains(&"qwen_image_2_1_edit_lora"));
    // SW-7103: both MiniMax-H3-Image kernels have a Candle trainer (SW-7098).
    assert!(candle_kernels.contains(&"minimax_h3_image_lora"));
    assert!(candle_kernels.contains(&"minimax_h3_image_edit_lora"));
    for kernel in &candle_kernels {
        assert!(
            sceneworks_core::jobs_store::training_kernel_is_candle_routed(kernel),
            "{kernel} is advertised off-Mac but has no candle lane"
        );
    }
    assert!(caps["training"]["supportedKernels"]
        .as_array()
        .unwrap()
        .iter()
        .any(|k| k == "qwen_image_2_1_edit_lora"));
    for kernel in ["minimax_h3_image_lora", "minimax_h3_image_edit_lora"] {
        assert!(
            caps["training"]["supportedKernels"]
                .as_array()
                .unwrap()
                .iter()
                .any(|k| k == kernel),
            "{kernel}"
        );
    }
}

#[tokio::test]
async fn capabilities_mac_is_inert_when_mlx_not_required() {
    // The default (observe mode / Windows / Linux) reports gating inactive, so the client
    // applies no gating at all.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, caps) = request(app, "GET", "/api/v1/capabilities/mac", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(caps["macGatingActive"], false);
}

#[tokio::test]
async fn lora_download_endpoint_queues_hf_download_for_builtin_lora() {
    // sc-5944: built-in LoRAs gain an explicit Download (mirrors model download). A
    // catalog LoRA with a Hugging Face source queues a `lora_download` job carrying the
    // repo/file the worker fetches into the HF cache; a non-HF source or already-installed
    // LoRA is rejected, and an unknown id is 404.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let _cache_root = catalog_fixture_cache_root(&settings);
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.loras.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "loras": [
                {
                  "id": "ltx_ic_union",
                  "name": "LTX IC Union",
                  "family": "ltx-video",
                  "compatibility": { "families": ["ltx-video"] },
                  "source": {
                    "provider": "huggingface",
                    "repo": "Lightricks/LTX-2.3-IC",
                    "file": "ic-union.safetensors"
                  }
                },
                {
                  "id": "local_only",
                  "name": "Local Only",
                  "family": "z-image",
                  "compatibility": { "families": ["z-image"] },
                  "source": { "provider": "local", "path": "loras/local.safetensors" }
                },
                {
                  "id": "already_cached",
                  "name": "Already Cached",
                  "family": "ltx-video",
                  "compatibility": { "families": ["ltx-video"] },
                  "source": {
                    "provider": "huggingface",
                    "repo": "Test/lora-install-probe",
                    "file": "cached.safetensors"
                  }
                }
              ]
            }
            "#,
    )
    .expect("builtin loras writes");

    let app = create_app(settings.clone()).expect("app creates");
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/loras/ltx_ic_union/download",
        json!({ "requestedGpu": "auto" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(job["type"], "lora_download");
    assert_eq!(job["payload"]["loraId"], "ltx_ic_union");
    assert_eq!(job["payload"]["loraName"], "LTX IC Union");
    assert_eq!(job["payload"]["provider"], "huggingface");
    assert_eq!(job["payload"]["repo"], "Lightricks/LTX-2.3-IC");
    assert_eq!(job["payload"]["files"][0], "ic-union.safetensors");
    assert_eq!(job["payload"]["family"], "ltx-video");

    // A LoRA whose source is not a Hugging Face repo can't be fetched this way.
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/loras/local_only/download",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // A LoRA already present in the HF cache is rejected with a machine-readable code. The
    // web client keys the "my badge is stale, resync" path off `code` rather than the prose
    // detail, so the code is load-bearing contract, not decoration: a client rendering a
    // pre-download catalog snapshot would otherwise show "Not Installed" next to an error
    // saying it IS installed. Guarded here so the code can't be dropped or renamed silently.
    let repo_dir = huggingface_repo_cache_path(&settings.data_dir, "Test/lora-install-probe")
        .expect("repo cache path");
    assert_eq!(
        repo_dir,
        settings
            .data_dir
            .join("cache/huggingface/hub/models--Test--lora-install-probe")
    );
    let revision = "0123456789abcdef0123456789abcdef01234567";
    std::fs::create_dir_all(repo_dir.join("refs")).expect("create refs");
    std::fs::write(repo_dir.join("refs").join("main"), revision).expect("write refs/main");
    let snapshot = repo_dir.join("snapshots").join(revision);
    std::fs::create_dir_all(&snapshot).expect("create snapshot");
    std::fs::write(snapshot.join("cached.safetensors"), b"").expect("write adapter");

    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/loras/already_cached/download",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["code"], "lora_already_installed");

    // An unknown LoRA id is a 404.
    let (status, _) = request(app, "POST", "/api/v1/loras/missing/download", json!({})).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn model_and_lora_routes_match_manifest_behavior() {
    // The catalog half asserts how the catalog merges a builtin row with a lenient user override
    // (unknown keys kept, sc-12338). A REGISTERED builtin's override is limited to author choices by
    // design (APPREG-6: an override cannot inject locators or policy), so that merge is exercised on
    // an unregistered builtin row. The job half needs a native route, which only a registered id
    // has, so it runs the registered z_image (a guidance model: the client negative prompt applies).
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let _cache_root = catalog_fixture_cache_root(&settings);
    assert_eq!(
        huggingface_repo_cache_path(&settings.data_dir, "owner/model").unwrap(),
        settings
            .data_dir
            .join("cache/huggingface/hub/models--owner--model"),
    );
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
            config_dir.join("builtin.models.jsonc"),
            r#"
            {
              "schemaVersion": 1,
              "models": [
                {
                  "id": "z_image",
                  "name": "Z-Image (registered; row content is not authority)",
                  "family": "z-image",
                  "type": "image",
                  "downloads": []
                },
                {
                  "id": "catalog_route_fixture",
                  "name": "Base Model",
                  "family": "z-image",
                  "type": "image",
                  "adapter": "z_image_diffusers",
                  "capabilities": ["text_to_image", "edit_image"],
                  "downloads": [
                    { "provider": "huggingface", "repo": "owner/alternate-model", "revision": "fedcba9876543210fedcba9876543210fedcba98", "files": ["*.bin"], "estimatedSizeBytes": 536870912 },
                    { "provider": "huggingface", "repo": "owner/model", "revision": "0123456789abcdef0123456789abcdef01234567", "files": ["*.safetensors"], "default": true, "estimatedSizeBytes": 12884901888 }
                  ],
                  "paths": {},
                  "defaults": {},
                  "limits": {},
                  "loraCompatibility": {},
                  "ui": { "label": "Base" }
                }
              ]
            }
            "#,
        )
        .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "models": [
                {
                  "id": "catalog_route_fixture",
                  "name": "User Model",
                  "ui": { "label": "User" },
                  "customPluginMetadata": { "vendorKey": "preserved" }
                },
                {
                  "id": "user-only-model",
                  "name": "Z User Import",
                  "family": "z-image",
                  "type": "image",
                  "paths": { "model": "/missing/user-only-model" }
                }
              ]
            }
            "#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.loras.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "loras": [
                {
                  "id": "style-lora",
                  "name": "Style LoRA",
                  "family": "z-image",
                  "triggerWords": ["style"],
                  "compatibility": { "families": ["z-image", "wan-video"] },
                  "source": { "provider": "local", "path": "loras/style.safetensors" }
                }
              ]
            }
            "#,
    )
    .expect("builtin loras writes");
    std::fs::write(
        config_dir.join("user.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("user loras writes");
    std::fs::write(
            config_dir.join("builtin.recipe-presets.jsonc"),
            r#"
            {
              "schemaVersion": 1,
              "presets": [
                {
                  "id": "cinematic",
                  "name": "Cinematic",
                  "workflow": "text_to_image",
                  "model": "z_image",
                  "defaults": { "count": 4, "resolution": "1280x720", "negativePrompt": "flat lighting" },
                  "prompt": { "suffix": "cinematic lighting" },
                  "loras": [{ "id": "style-lora", "weight": 0.5 }]
                }
              ]
            }
            "#,
        )
        .expect("builtin recipe presets writes");
    std::fs::write(
            config_dir.join("user.recipe-presets.jsonc"),
            r#"
            {
              "schemaVersion": 1,
              "presets": [
                { "id": "cinematic", "name": "My Cinematic", "defaults": { "count": 2, "resolution": "1280x720", "negativePrompt": "flat lighting" } },
                { "id": "legacy_edit", "name": "Legacy Edit", "modes": ["edit_image"], "builtInLoras": [{ "id": "style-lora", "weight": 0.25 }] }
              ]
            }
            "#,
        )
        .expect("user recipe presets writes");
    let marker_dir = temp_dir.path().join("data/models/owner__model");
    std::fs::create_dir_all(&marker_dir).expect("model dir creates");
    std::fs::write(marker_dir.join(".sceneworks-download-complete.json"), "{}")
        .expect("marker writes");
    let lora_dir = temp_dir.path().join("data/loras");
    std::fs::create_dir_all(&lora_dir).expect("lora dir creates");
    write_test_safetensors(&lora_dir.join("style.safetensors"));

    let (app, state) = create_app_with_state(settings.clone()).expect("app creates");
    *state.test_hooks.pinned_metadata_override.lock() =
        Some(std::sync::Arc::new(|repository, revision, selectors| {
            if repository == "owner/model"
                && revision == "0123456789abcdef0123456789abcdef01234567"
                && selectors == ["*.safetensors".to_owned()]
            {
                vec![
                    sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile {
                        relative_path: "model.safetensors".into(),
                        size_bytes: 7,
                        sha256: format!(
                            "sha256:{}",
                            sceneworks_core::hashing::sha256_bytes(b"fixture")
                        ),
                    },
                ]
            } else if repository.starts_with("SceneWorks/") || repository.starts_with("Tongyi-MAI/")
            {
                // The job half of this test runs the REGISTERED z_image_turbo (only a registered id
                // has a native route); answer its pinned publisher metadata offline.
                selectors
                    .iter()
                    .map(|selector| {
                        sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile {
                            relative_path: selector.replace('*', "weights.safetensors").into(),
                            size_bytes: 7,
                            sha256: format!(
                                "sha256:{}",
                                sceneworks_core::hashing::sha256_bytes(b"fixture")
                            ),
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            }
        }));
    let lora_bytes = std::fs::read(lora_dir.join("style.safetensors")).unwrap();
    let lora_files = vec![
        sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile {
            relative_path: "style.safetensors".into(),
            size_bytes: lora_bytes.len() as u64,
            sha256: format!(
                "sha256:{}",
                sceneworks_core::hashing::sha256_bytes(&lora_bytes)
            ),
        },
    ];
    let lora_source_id = sceneworks_core::portable_sources::registered_digest_claim_id(
        "lora",
        "style-lora",
        None,
        &sceneworks_core::model_artifacts::portable_binding::portable_file_ledger_sha256(
            &lora_files,
        )
        .unwrap(),
    )
    .unwrap();
    let lora_claim = sceneworks_core::model_artifacts::portable_binding::PortableSourceClaim::new(
        lora_source_id,
        sceneworks_core::model_artifacts::portable_binding::PortableSourceProvenance::OperatorOverride,
        lora_files,
    )
    .unwrap();
    state
        .jobs_store
        .register_worker_with_portable_sources(
            sceneworks_core::jobs_store::RegisterWorker {
                worker_id: "catalog-mlx-worker".into(),
                gpu_id: "mlx".into(),
                gpu_name: None,
                capabilities: vec![
                    sceneworks_core::contracts::WorkerCapability::Gpu,
                    sceneworks_core::contracts::WorkerCapability::ImageGenerate,
                ],
                loaded_models: vec![],
                utilization: None,
            },
            Some("macos"),
            Some(&[lora_claim]),
        )
        .unwrap();
    let (status, models) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(models[0]["name"], "User Model");
    // sc-12338: schema enforcement is builtin-only. User manifests remain a lenient
    // extension surface; an unknown custom key must neither brick the route nor be dropped.
    assert_eq!(models[0]["customPluginMetadata"]["vendorKey"], "preserved");
    assert_eq!(models[0]["catalogScope"], "builtin");
    assert_eq!(models[0]["removable"], true);
    assert_eq!(models[0]["adapter"], "z_image_diffusers");
    assert_eq!(models[0]["downloadable"], true);
    assert_eq!(models[0]["downloadSizeBytes"], 12884901888_u64);
    assert_eq!(models[0]["downloadSizeLabel"], "12.0 GB");
    assert_eq!(models[0]["downloadSizeEstimated"], true);
    assert_eq!(models[0]["installState"], "installed");
    assert!(models[0]["installedPath"]
        .as_str()
        .is_some_and(|value| value.ends_with("owner__model")));
    let user_only = models
        .as_array()
        .expect("models array")
        .iter()
        .find(|model| model["id"] == "user-only-model")
        .expect("genuine user-only model");
    assert_eq!(user_only["catalogScope"], "user");

    let (status, loras) = request(
        app.clone(),
        "GET",
        "/api/v1/loras?modelFamily=wan-video",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(loras.as_array().unwrap().len(), 1);
    assert_eq!(loras[0]["id"], "style-lora");

    let (status, presets) =
        request(app.clone(), "GET", "/api/v1/recipe-presets", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let presets = presets.as_array().unwrap();
    assert_eq!(presets.len(), 2);
    let cinematic = presets
        .iter()
        .find(|preset| preset["id"] == "cinematic")
        .expect("cinematic preset");
    assert_eq!(cinematic["name"], "My Cinematic");
    assert_eq!(cinematic["scope"], "global");
    assert_eq!(cinematic["workflow"], "text_to_image");
    assert_eq!(cinematic["defaults"]["count"], 2);
    assert_eq!(cinematic["loras"][0]["id"], "style-lora");
    assert_eq!(cinematic["builtInLoras"][0]["id"], "style-lora");
    let legacy_edit = presets
        .iter()
        .find(|preset| preset["id"] == "legacy_edit")
        .expect("legacy edit preset");
    assert_eq!(legacy_edit["workflow"], "edit_image");
    assert_eq!(legacy_edit["model"], "catalog_route_fixture");
    assert_eq!(legacy_edit["loras"][0]["id"], "style-lora");
    assert_eq!(
        legacy_edit["appliedDefaults"]["notes"][0],
        "workflow inferred from legacy modes as edit_image"
    );
    assert_eq!(
        legacy_edit["appliedDefaults"]["notes"][1],
        "model defaulted to catalog_route_fixture for legacy preset"
    );
    assert_eq!(
        legacy_edit["appliedDefaults"]["notes"][2],
        "builtInLoras migrated to loras"
    );

    let (_, project) = crate::tests::support::create_project(app.clone(), &"Preset Project").await;
    let project_id = project["id"].as_str().expect("project id");
    let (status, refusal) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "prompt": "must stay fail closed",
            "model": "user-only-model",
            "count": 1,
            "width": 512,
            "height": 512,
            "advanced": { "controlMode": "pose" }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(refusal["detail"].as_str().is_some_and(|detail| {
        detail.contains("candle_unsupported") || detail.contains("imported_control_unsupported")
    }));

    let (status, image_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "prompt": "city at night",
            "model": "z_image",
            // Client render settings that DIFFER from the preset's declared
            // defaults (count 2 / 1280x720 / "flat lighting") — the studio seeds
            // the form from the preset but the user can override, so these
            // submitted values must win.
            "count": 1,
            "width": 512,
            "height": 512,
            "negativePrompt": "client negative prompt",
            "recipePresetId": "cinematic",
            "advanced": { "resolution": "512x512" }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{image_job}");
    assert_eq!(
        image_job["payload"]["prompt"],
        "city at night, cinematic lighting"
    );
    assert_eq!(image_job["payload"]["loras"][0]["id"], "style-lora");
    assert!(image_job["payload"]["loras"][0]["installedPath"].is_null());
    let stored_image_job = state
        .jobs_store
        .get_job(image_job["id"].as_str().unwrap())
        .unwrap();
    assert!(stored_image_job.payload["loras"][0]["installedPath"]
        .as_str()
        .is_some_and(|value| value.ends_with("data/loras/style.safetensors")
            || value.ends_with("data\\loras\\style.safetensors")
            || value.ends_with("loras/style.safetensors")
            || value.ends_with("loras\\style.safetensors")));
    assert_eq!(
        image_job["payload"]["loras"][0]["source"]["path"],
        "loras/style.safetensors"
    );
    assert_eq!(image_job["payload"]["model"], "z_image");
    assert_eq!(
        image_job["payload"]["modelManifestEntry"]["catalogScope"],
        "builtin"
    );
    assert_eq!(image_job["payload"]["loras"][0]["family"], "z-image");
    assert_eq!(
        image_job["payload"]["loras"][0]["compatibility"]["families"][0],
        "z-image"
    );
    // Render settings are client-owned and overrideable: the submitted values
    // win over the preset's declared defaults.
    assert_eq!(image_job["payload"]["count"], 1);
    assert_eq!(image_job["payload"]["seeds"].as_array().unwrap().len(), 1);
    assert_eq!(image_job["payload"]["width"], 512);
    assert_eq!(image_job["payload"]["height"], 512);
    assert_eq!(
        image_job["payload"]["negativePrompt"],
        "client negative prompt"
    );
    assert_eq!(image_job["payload"]["advanced"]["resolution"], "512x512");
    assert_eq!(
        image_job["payload"]["advanced"]["recipePresetId"],
        "cinematic"
    );

    let (status, null_path_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "prompt": "city with selected lora",
            "model": "z_image",
            "count": 1,
            "width": 512,
            "height": 512,
            "loras": [{
                "id": "style-lora",
                "name": null,
                "triggerWords": null,
                "compatibility": null,
                "installedPath": null,
                "sourcePath": null
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(null_path_job["payload"]["loras"][0]["id"], "style-lora");
    assert_eq!(null_path_job["payload"]["loras"][0]["name"], "Style LoRA");
    assert_eq!(
        null_path_job["payload"]["loras"][0]["triggerWords"][0],
        "style"
    );
    assert_eq!(
        null_path_job["payload"]["loras"][0]["compatibility"]["families"][0],
        "z-image"
    );
    assert!(null_path_job["payload"]["loras"][0]["installedPath"].is_null());
    let stored_null_path_job = state
        .jobs_store
        .get_job(null_path_job["id"].as_str().unwrap())
        .unwrap();
    assert!(stored_null_path_job.payload["loras"][0]["installedPath"]
        .as_str()
        .is_some_and(|value| value.ends_with("data/loras/style.safetensors")
            || value.ends_with("data\\loras\\style.safetensors")
            || value.ends_with("loras/style.safetensors")
            || value.ends_with("loras\\style.safetensors")));

    let (status, preset_model_job) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        json!({
            "projectId": project_id,
            "prompt": "city at dawn",
            "count": 1,
            "width": 512,
            "height": 512,
            "recipePresetId": "cinematic"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(preset_model_job["payload"]["model"], "z_image");

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/models/catalog_route_fixture/download",
        json!({ "requestedGpu": "" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(job["type"], "model_download");
    assert_eq!(job["requestedGpu"], "auto");
    assert_eq!(job["payload"]["modelName"], "User Model");
    assert_eq!(job["payload"]["repo"], "owner/model");
    assert_eq!(job["payload"]["files"][0], "*.safetensors");
    assert!(job["payload"].get("targetDir").is_none());

    // Removing a user overlay does not remove or reclassify the protected builtin. The direct
    // manifest lookup in the delete route owns this behavior independently of routing scope.
    let (status, deleted_overlay) = request(
        app.clone(),
        "DELETE",
        "/api/v1/models/catalog_route_fixture?permanent=true",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(deleted_overlay["removedManifestEntry"], true);
    assert_eq!(deleted_overlay["removedLocalArtifacts"], false);
    let (status, restored_models) =
        request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let restored_builtin = restored_models
        .as_array()
        .expect("models array")
        .iter()
        .find(|model| model["id"] == "catalog_route_fixture")
        .expect("protected builtin remains after overlay deletion");
    assert_eq!(restored_builtin["name"], "Base Model");
    assert_eq!(restored_builtin["catalogScope"], "builtin");
    assert_eq!(restored_builtin["installState"], "installed");

    let (status, job) = request(
        app,
        "POST",
        "/api/v1/loras/import",
        json!({ "repo": "owner/lora", "name": "Imported LoRA", "files": ["adapter.safetensors"] }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(job["type"], "lora_import");
    assert_eq!(job["payload"]["repo"], "owner/lora");
    assert_eq!(job["payload"]["loraId"], "imported_lora");
    assert_eq!(job["payload"]["scope"], "global");
    assert!(job["payload"].get("targetDir").is_none());
    assert!(job["payload"].get("manifestPath").is_none());
    assert_eq!(job["payload"]["manifestEntry"]["scope"], "global");
    assert!(job["payload"].get("sourcePath").is_none());

    let app = create_app(settings.clone()).expect("app creates");
    let (status, url_job) = request(
        app,
        "POST",
        "/api/v1/loras/import",
        json!({
            "sourceUrl": "https://example.com/loras/detail.safetensors",
            "name": "Detail LoRA",
            "family": "z-image"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(url_job["type"], "lora_import");
    assert_eq!(
        url_job["payload"]["sourceUrl"],
        "https://example.com/loras/detail.safetensors"
    );
    // sc-10214: a declared family scopes the id/folder (`z-image` → `z_image_` prefix).
    assert_eq!(url_job["payload"]["loraId"], "z_image_detail_lora");
    assert_eq!(
        url_job["payload"]["manifestEntry"]["source"]["provider"],
        "url"
    );
    assert_eq!(
        url_job["payload"]["manifestEntry"]["source"]["url"],
        "https://example.com/loras/detail.safetensors"
    );
    assert_eq!(url_job["payload"]["manifestEntry"]["family"], "z-image");

    let app = create_app(settings.clone()).expect("app creates");
    let upload_bytes = test_safetensors_bytes();
    let (status, upload_job) = request_multipart_lora_upload(
        app,
        &[
            ("name", "Uploaded Detail"),
            ("scope", "global"),
            ("family", "z-image"),
        ],
        "detail.safetensors",
        &upload_bytes,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(upload_job["type"], "lora_import");
    assert_eq!(upload_job["payload"]["loraId"], "z_image_uploaded_detail");
    assert_eq!(upload_job["payload"]["uploadedSourcePath"], true);
    assert_eq!(
        upload_job["payload"]["manifestEntry"]["source"]["provider"],
        "local"
    );
    assert_eq!(
        upload_job["payload"]["manifestEntry"]["files"][0],
        "detail.safetensors"
    );
    assert!(upload_job["payload"]["sourcePath"].is_null());
    let stored_upload = state
        .jobs_store
        .get_job(upload_job["id"].as_str().unwrap())
        .unwrap();
    let source_path = std::path::PathBuf::from(
        stored_upload.payload["sourcePath"]
            .as_str()
            .expect("private source path"),
    );
    assert_eq!(
        std::fs::read(&source_path).expect("staged upload reads"),
        upload_bytes
    );
    assert_eq!(
        source_path.file_name().and_then(|value| value.to_str()),
        Some("detail.safetensors")
    );

    TEST_MAX_LORA_UPLOAD_BYTES.with(|cap| cap.set(4));
    let app = create_app(settings.clone()).expect("app creates");
    let (bad_status, bad_error) = request_multipart_lora_upload(
        app,
        &[("name", "Too Large"), ("scope", "global")],
        "too-large.safetensors",
        b"12345",
    )
    .await;
    TEST_MAX_LORA_UPLOAD_BYTES.with(|cap| cap.set(0));
    assert_eq!(bad_status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(
        bad_error["detail"],
        "Uploaded LoRA file exceeds the 2GB limit"
    );

    let lora_source_dir = temp_dir.path().join("data").join("loras");
    std::fs::create_dir_all(&lora_source_dir).expect("lora source dir creates");
    let lora_source = lora_source_dir.join("safe-local.safetensors");
    write_test_safetensors(&lora_source);
    let app = create_app(settings.clone()).expect("app creates");
    let (status, source_path_job) = request(
        app,
        "POST",
        "/api/v1/loras/import",
        json!({
            "sourcePath": lora_source.display().to_string(),
            "name": "Safe Local Source"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(
        source_path_job["payload"]["manifestEntry"]["source"]["provider"],
        "local"
    );

    let outside_source = temp_dir.path().join("outside.safetensors");
    write_test_safetensors(&outside_source);
    let app = create_app(settings.clone()).expect("app creates");
    let (bad_status, bad_error) = request(
        app,
        "POST",
        "/api/v1/loras/import",
        json!({
            "sourcePath": outside_source.display().to_string(),
            "name": "Unsafe Local Source"
        }),
    )
    .await;
    assert_eq!(bad_status, StatusCode::BAD_REQUEST);
    assert_eq!(
        bad_error["detail"],
        "sourcePath must be inside an approved folder"
    );

    let app = create_app(settings.clone()).expect("app creates");
    let (bad_status, bad_error) = request(
        app.clone(),
        "POST",
        "/api/v1/loras/import",
        json!({ "sourceUrl": "file:///tmp/detail.safetensors" }),
    )
    .await;
    assert_eq!(bad_status, StatusCode::BAD_REQUEST);
    assert_eq!(bad_error["detail"], "LoRA sourceUrl must use http or https");

    let (bad_status, bad_error) = request(
            app.clone(),
            "POST",
            "/api/v1/loras/import",
            json!({ "sourceUrl": "https://example.com/loras/detail.safetensors", "family": "unknown-family" }),
        )
        .await;
    assert_eq!(bad_status, StatusCode::BAD_REQUEST);
    assert_eq!(
        bad_error["detail"],
        "Unsupported LoRA family: unknown-family"
    );

    let (status, normalized_family) = request(
        app,
        "POST",
        "/api/v1/loras/import",
        json!({
            "sourceUrl": "https://example.com/loras/z-detail.safetensors",
            "family": "Z_Image"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(
        normalized_family["payload"]["manifestEntry"]["family"],
        "z-image"
    );

    // sc-1378: architecture detection at import time. The detection
    // policy lets the user supply any family the catalog declares, so
    // expand the catalog now to include the families we exercise below.
    std::fs::write(
            config_dir.join("builtin.models.jsonc"),
            r#"
            {
              "schemaVersion": 1,
              "models": [
                {
                  "id": "catalog_route_fixture",
                  "name": "Base Model",
                  "family": "z-image",
                  "type": "image",
                  "adapter": "z_image_diffusers",
                  "capabilities": ["text_to_image", "edit_image"],
                  "downloads": [
                    { "provider": "huggingface", "repo": "owner/alternate-model", "files": ["*.bin"], "estimatedSizeBytes": 536870912 },
                    { "provider": "huggingface", "repo": "owner/model", "files": ["*.safetensors"], "default": true, "estimatedSizeBytes": 12884901888 }
                  ],
                  "paths": {},
                  "defaults": {},
                  "limits": {},
                  "loraCompatibility": {},
                  "ui": { "label": "Base" }
                },
                {
                  "id": "qwen-image-base",
                  "name": "Qwen Image",
                  "family": "qwen-image",
                  "type": "image",
                  "adapter": "qwen_image",
                  "capabilities": ["text_to_image"],
                  "downloads": [],
                  "paths": {},
                  "defaults": {},
                  "limits": {},
                  "loraCompatibility": {},
                  "ui": {}
                },
                {
                  "id": "wan-video-base",
                  "name": "Wan Video",
                  "family": "wan-video",
                  "type": "video",
                  "adapter": "wan_video",
                  "capabilities": ["text_to_video"],
                  "downloads": [],
                  "paths": {},
                  "defaults": {},
                  "limits": {},
                  "loraCompatibility": {},
                  "ui": {}
                }
              ]
            }
            "#,
        )
        .expect("builtin models rewrites for detection tests");

    let detect_dir = temp_dir.path().join("data").join("loras");
    std::fs::create_dir_all(&detect_dir).expect("detect dir creates");

    // Qwen-Image-shaped file with a mismatched user-supplied family is
    // rejected with both values surfaced in the error message.
    let mismatch_path = detect_dir.join("qwen-as-wan.safetensors");
    write_test_safetensors_with_keys(&mismatch_path, &qwen_image_tensor_keys());
    let app = create_app(settings.clone()).expect("app creates");
    let (status, mismatch_error) = request(
        app,
        "POST",
        "/api/v1/loras/import",
        json!({
            "sourcePath": mismatch_path.display().to_string(),
            "family": "wan-video",
            "name": "Mismatched"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let detail = mismatch_error["detail"].as_str().expect("detail string");
    assert!(
        detail.contains("qwen-image") && detail.contains("wan-video"),
        "mismatch error must surface both detected and supplied families, got: {detail}"
    );

    // Low-block MMDiT tensors are inconclusive rather than treated as
    // Z-Image; sparse Qwen LoRAs can target only early blocks.
    let auto_path = detect_dir.join("low-mmdit-no-autofill.safetensors");
    write_test_safetensors_with_keys(&auto_path, &z_image_tensor_keys());
    let app = create_app(settings.clone()).expect("app creates");
    let (status, auto_job) = request(
        app,
        "POST",
        "/api/v1/loras/import",
        json!({
            "sourcePath": auto_path.display().to_string(),
            "name": "Auto Family"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert!(auto_job["payload"]["manifestEntry"].get("family").is_none());

    // Supplied family + inconclusive MMDiT detection succeeds, and the
    // user-supplied family is kept.
    let match_path = detect_dir.join("z-match.safetensors");
    write_test_safetensors_with_keys(&match_path, &z_image_tensor_keys());
    let app = create_app(settings.clone()).expect("app creates");
    let (status, match_job) = request(
        app,
        "POST",
        "/api/v1/loras/import",
        json!({
            "sourcePath": match_path.display().to_string(),
            "family": "z-image",
            "name": "Matched"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(match_job["payload"]["manifestEntry"]["family"], "z-image");

    // Wan-shaped tensors are detected and accepted when the user agrees.
    let wan_match_path = detect_dir.join("wan-match.safetensors");
    write_test_safetensors_with_keys(&wan_match_path, &wan_video_tensor_keys());
    let app = create_app(settings.clone()).expect("app creates");
    let (status, wan_job) = request(
        app,
        "POST",
        "/api/v1/loras/import",
        json!({
            "sourcePath": wan_match_path.display().to_string(),
            "family": "wan-video",
            "name": "Wan Matched"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(wan_job["payload"]["manifestEntry"]["family"], "wan-video");

    // Inconclusive header (only `__metadata__`) + supplied family is
    // accepted unchanged — the user-supplied label survives.
    let inconclusive_path = detect_dir.join("inconclusive.safetensors");
    write_test_safetensors(&inconclusive_path);
    let app = create_app(settings.clone()).expect("app creates");
    let (status, inconclusive_job) = request(
        app,
        "POST",
        "/api/v1/loras/import",
        json!({
            "sourcePath": inconclusive_path.display().to_string(),
            "family": "z-image",
            "name": "Inconclusive"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(
        inconclusive_job["payload"]["manifestEntry"]["family"],
        "z-image"
    );

    // Confident Qwen-Image detection (block count > 40) auto-fills.
    let qwen_path = detect_dir.join("qwen-autofill.safetensors");
    write_test_safetensors_with_keys(&qwen_path, &qwen_image_tensor_keys());
    let app = create_app(settings.clone()).expect("app creates");
    let (status, qwen_job) = request(
        app,
        "POST",
        "/api/v1/loras/import",
        json!({
            "sourcePath": qwen_path.display().to_string(),
            "name": "Qwen Auto"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(qwen_job["payload"]["manifestEntry"]["family"], "qwen-image");
}

#[tokio::test]
async fn paired_moe_lora_upload_writes_convention_files_and_records_base_model() {
    // sc-1991: a bring-your-own Wan A14B MoE pair uploads as two file parts
    // (`file` = high-noise, `secondaryFile` = low-noise) under one record. The
    // import normalizes both halves to the dot-delimited high/low_noise convention
    // (off-convention upload names included) and persists the chosen A14B baseModel.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, state) = create_app_with_state(test_settings(&temp_dir)).expect("app creates");
    let wan_bytes = test_safetensors_bytes_with_keys(&wan_video_tensor_keys());
    let (status, job) = request_multipart_lora_pair_upload(
        app.clone(),
        &[
            ("name", "Wan MoE"),
            ("scope", "global"),
            ("family", "wan-video"),
            ("baseModel", "wan_2_2_t2v_14b"),
        ],
        // Community names that do NOT match the convention — must be normalized.
        ("high_noise_model.safetensors", &wan_bytes),
        ("low_noise_model.safetensors", &wan_bytes),
    )
    .await;

    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(job["type"], "lora_import");
    let lora_id = job["payload"]["loraId"].as_str().expect("loraId");
    assert_eq!(job["payload"]["manifestEntry"]["family"], "wan-video");
    assert_eq!(
        job["payload"]["manifestEntry"]["baseModel"],
        "wan_2_2_t2v_14b"
    );
    assert_eq!(
        job["payload"]["manifestEntry"]["files"][0],
        format!("{lora_id}.high_noise.safetensors")
    );
    assert_eq!(
        job["payload"]["manifestEntry"]["files"][1],
        format!("{lora_id}.low_noise.safetensors")
    );

    // The API must not publish either host staging path, while the worker-owned row retains both
    // exact files to import. GET uses the same public projection as the enqueue response.
    assert!(job["payload"].get("sourcePath").is_none(), "{job}");
    assert!(job["payload"].get("secondarySourcePath").is_none(), "{job}");
    assert!(job["payload"].get("targetDir").is_none(), "{job}");
    assert!(job["payload"].get("manifestPath").is_none(), "{job}");
    let job_id = job["id"].as_str().expect("job id");
    let (get_status, public_job) =
        request(app, "GET", &format!("/api/v1/jobs/{job_id}"), Value::Null).await;
    assert_eq!(get_status, StatusCode::OK);
    assert!(public_job["payload"].get("sourcePath").is_none());
    assert!(public_job["payload"].get("secondarySourcePath").is_none());
    assert!(public_job["payload"].get("targetDir").is_none());
    assert!(public_job["payload"].get("manifestPath").is_none());
    let worker_job = state.jobs_store.get_job(job_id).expect("worker-owned job");
    assert!(worker_job.payload["targetDir"].is_string());
    assert!(worker_job.payload["manifestPath"].is_string());

    // Both halves staged on disk; the worker renames them on import.
    let primary = std::path::PathBuf::from(
        worker_job.payload["sourcePath"]
            .as_str()
            .expect("primary source path"),
    );
    let secondary = std::path::PathBuf::from(
        worker_job.payload["secondarySourcePath"]
            .as_str()
            .expect("secondary source path"),
    );
    assert_eq!(std::fs::read(&primary).expect("primary reads"), wan_bytes);
    assert_eq!(
        std::fs::read(&secondary).expect("secondary reads"),
        wan_bytes
    );
    assert_ne!(primary, secondary);
}

#[tokio::test]
async fn model_import_route_is_enabled_and_detector_gated() {
    // sc-14019 (epic 14015): the model-import kill-switch is ON, and each entrypoint is gated on the
    // base-weight detector's compatibility verdict (`import_supported`) rather than unconditionally
    // refused (the pre-sc-14019 contract this test used to pin). This drives the MOUNTED route through
    // `create_app` so a regression in the `create_model_import_job` -> `queue_model_import_job` -> gate
    // wiring is caught, not just the `import_source_supported` helper (unit-tested in
    // `models::import_gate_tests`). Detection is header-only, so the fixtures are minimal synthetic
    // safetensors headers built in-test — no real weights needed.
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    for (name, body) in [
        (
            "builtin.models.jsonc",
            r#"{ "schemaVersion": 1, "models": [] }"#,
        ),
        (
            "user.models.jsonc",
            r#"{ "schemaVersion": 1, "models": [] }"#,
        ),
        (
            "builtin.loras.jsonc",
            r#"{ "schemaVersion": 1, "loras": [] }"#,
        ),
        ("user.loras.jsonc", r#"{ "schemaVersion": 1, "loras": [] }"#),
        (
            "builtin.recipe-presets.jsonc",
            r#"{ "schemaVersion": 1, "presets": [] }"#,
        ),
        (
            "user.recipe-presets.jsonc",
            r#"{ "schemaVersion": 1, "presets": [] }"#,
        ),
    ] {
        std::fs::write(config_dir.join(name), body).expect("manifest writes");
    }

    // Supported multipart upload: a dense-bf16 Krea 2 DiT (the unique `txtfusion.` tower + BFL-style
    // `blocks.*` keys, all BF16) -> detector `(krea_2, Transformer, Bf16)` -> the gate accepts it and
    // the endpoint queues the import (201). This is the positive endpoint->gate wiring assertion.
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, job) = request_multipart_model_upload(
        app,
        &[("name", "Krea Import"), ("type", "image")],
        "kreamania_variant5.safetensors",
        &test_safetensors_bytes_with_typed_keys(&[
            ("model.diffusion_model.blocks.0.attn.wq.weight", "BF16"),
            ("model.diffusion_model.blocks.0.mod.lin", "BF16"),
            (
                "model.diffusion_model.txtfusion.refiner_blocks.0.attn.wq.weight",
                "BF16",
            ),
            ("model.diffusion_model.txtfusion.projector.weight", "BF16"),
        ]),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "a dense-bf16 Krea 2 DiT upload must pass the gate and queue: {job:?}"
    );
    assert_eq!(job["type"], "model_import");

    // Supported multipart upload: the descriptor-gated Krea int8-per-row convention. The detector is
    // intentionally header-only (bulk I8 + `.comfy_quant`); inference validates descriptor bytes and
    // F32 per-row scale shapes before dequantization.
    let mut int8_names = Vec::new();
    for index in 0..6 {
        int8_names.push((
            format!("model.diffusion_model.blocks.{index}.attn.wq.weight"),
            "I8",
        ));
        int8_names.push((
            format!("model.diffusion_model.blocks.{index}.attn.wq.weight_scale"),
            "F32",
        ));
        int8_names.push((
            format!("model.diffusion_model.blocks.{index}.attn.wq.comfy_quant"),
            "U8",
        ));
    }
    int8_names.push(("model.diffusion_model.blocks.0.mod.lin".to_owned(), "BF16"));
    int8_names.push((
        "model.diffusion_model.txtfusion.projector.weight".to_owned(),
        "F32",
    ));
    let int8_entries: Vec<(&str, &str)> = int8_names
        .iter()
        .map(|(name, dtype)| (name.as_str(), *dtype))
        .collect();
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (int8_status, int8_job) = request_multipart_model_upload(
        app,
        &[("name", "Krea Int8 Import"), ("type", "image")],
        "kreamania_variant4.safetensors",
        &test_safetensors_bytes_with_typed_keys(&int8_entries),
    )
    .await;
    assert_eq!(
        int8_status,
        StatusCode::CREATED,
        "a Krea int8-per-row DiT upload must pass the gate and queue: {int8_job:?}"
    );
    assert_eq!(int8_job["type"], "model_import");

    // Unsupported multipart upload: an F8_E4M3 qwen-image DiT is a recognized family with no import
    // loader today -> refused AT THE ENDPOINT with 400 and the typed reason naming the family, before
    // any job is queued. This is the negative endpoint->gate wiring assertion.
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (mp_status, mp_error) = request_multipart_model_upload(
        app,
        &[("name", "Qwen Import"), ("type", "image")],
        "qwen_image.safetensors",
        &test_safetensors_bytes_with_typed_keys(&[
            ("model.diffusion_model.img_in.weight", "F8_E4M3"),
            (
                "model.diffusion_model.transformer_blocks.0.attn.add_q_proj.weight",
                "F8_E4M3",
            ),
            (
                "model.diffusion_model.transformer_blocks.0.img_mlp.net.0.proj.weight",
                "F8_E4M3",
            ),
        ]),
    )
    .await;
    assert_eq!(mp_status, StatusCode::BAD_REQUEST);
    assert!(
        mp_error["detail"]
            .as_str()
            .unwrap_or("")
            .contains("qwen-image"),
        "refusal detail should surface the typed reason naming the family: {mp_error:?}"
    );

    // Remote `sourceUrl` JSON import: there are no local bytes to inspect at queue time, so the gate
    // correctly defers to the worker (which re-runs the same detector over the downloaded bytes). The
    // endpoint queues the job (201) rather than refusing a file it cannot yet see.
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (url_status, url_job) = request(
        app,
        "POST",
        "/api/v1/models/import",
        json!({
            "sourceUrl": "https://example.com/models/custom.safetensors",
            "type": "image"
        }),
    )
    .await;
    assert_eq!(
        url_status,
        StatusCode::CREATED,
        "a remote sourceUrl import has no local bytes, so it queues for the worker gate: {url_job:?}"
    );
    assert_eq!(url_job["type"], "model_import");
}

/// The manifest `source.provider` vocabulary is deliberately COARSER than `importProvenance.source`:
/// the two non-remote shapes an epic-20398 import can have (`upload`, `local-copy`) both keep the
/// historical `"local"` that every pre-existing model entry carries and every reader of that field
/// was written against. A remote import DOES widen it, because `civitai` names a genuinely new
/// provider rather than re-spelling an existing one. Pins all five mappings through the real route,
/// so a change to either half of the pair is caught rather than shipped silently.
#[tokio::test]
async fn model_import_manifest_provider_stays_coarser_than_import_provenance() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_catalog_manifests_with_models(
        &temp_dir.path().join("config/manifests"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    );
    // A copy-from-disk source has to be real: the route inspects it before queueing.
    let local_file = temp_dir.path().join("data/models/dropbox/krea.safetensors");
    write_krea_checkpoint_file(&local_file);

    let provider_of = |job: &Value| {
        job["payload"]["manifestEntry"]["source"]["provider"]
            .as_str()
            .map(str::to_owned)
    };
    let provenance_of = |job: &Value| {
        job["payload"]["importProvenance"]["source"]
            .as_str()
            .map(str::to_owned)
    };

    // upload -> provider "local"
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, job) = request_multipart_model_upload(
        app,
        &[
            ("modelId", "prov_upload"),
            ("name", "Upload"),
            ("type", "image"),
        ],
        "krea.safetensors",
        &test_safetensors_bytes_with_typed_keys(&[
            ("model.diffusion_model.txtfusion.projector.weight", "BF16"),
            ("model.diffusion_model.blocks.0.attn.wq.weight", "BF16"),
            ("model.diffusion_model.first.weight", "BF16"),
        ]),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "upload queued as {job:?}");
    assert_eq!(provenance_of(&job).as_deref(), Some("upload"));
    assert_eq!(
        provider_of(&job).as_deref(),
        Some("local"),
        "an upload keeps the historical manifest provider: {job:?}"
    );

    for (label, body, expected_provenance, expected_provider) in [
        (
            "local-copy",
            json!({
                "modelId": "prov_local",
                "type": "image",
                "sourcePath": local_file.display().to_string(),
            }),
            "local-copy",
            "local",
        ),
        (
            "huggingface",
            json!({"modelId": "prov_hf", "type": "image", "repo": "org/model"}),
            "huggingface",
            "huggingface",
        ),
        (
            "url",
            json!({
                "modelId": "prov_url",
                "type": "image",
                "sourceUrl": "https://host.example/models/custom.safetensors",
            }),
            "url",
            "url",
        ),
        (
            "civitai",
            json!({
                "modelId": "prov_civitai",
                "type": "image",
                "source": {
                    "kind": "civitai",
                    "url": "https://civitai.com/api/download/models/9931",
                    "modelVersionId": "9931",
                },
            }),
            "civitai",
            "civitai",
        ),
    ] {
        let app = create_app(test_settings(&temp_dir)).expect("app creates");
        let (status, job) = request(app, "POST", "/api/v1/models/import", body).await;
        assert_eq!(status, StatusCode::CREATED, "{label} queued as {job:?}");
        assert_eq!(
            provenance_of(&job).as_deref(),
            Some(expected_provenance),
            "{label}: {job:?}"
        );
        assert_eq!(
            provider_of(&job).as_deref(),
            Some(expected_provider),
            "{label}: {job:?}"
        );
    }
}

/// sc-20636: a caller-supplied `modelId` is sanitized into the directory name (`safe_download_dir`)
/// that becomes the managed INSTALL ID, and nothing validated the result. An id that sanitizes to
/// something `CheckpointPlanStore::install_dir` refuses was answered 201 and then died in the worker
/// with an `InvalidInstallId` the caller never saw. The refusal has to name the constraint, and it
/// has to be judged on the RESOLVED name because that is the string the worker addresses a path with.
#[tokio::test]
async fn an_explicit_model_id_that_resolves_to_an_invalid_install_id_is_refused_at_queue_time() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    write_catalog_manifests_with_models(
        &temp_dir.path().join("config/manifests"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    );

    for (model_id, expected_reason) in [
        // A dot-leading id survives sanitization intact and would name a hidden directory.
        (".hidden", "must not start with '.' or '-'"),
        ("-leading", "must not start with '.' or '-'"),
        // `a/../b` sanitizes to `a__..__b`: the separators are replaced, the traversal token is not.
        ("a/../b", "must not contain '..'"),
    ] {
        let app = create_app(test_settings(&temp_dir)).expect("app creates");
        let (status, error) = request(
            app,
            "POST",
            "/api/v1/models/import",
            json!({
                "modelId": model_id,
                "type": "image",
                "sourceUrl": "https://host.example/models/custom.safetensors",
            }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "modelId {model_id:?} must be refused at queue time, not in the worker: {error:?}"
        );
        let detail = error["detail"].as_str().unwrap_or_default().to_owned();
        assert!(
            detail.contains(expected_reason),
            "the refusal must name the install-id constraint for {model_id:?}: {detail}"
        );
        assert!(
            detail.contains(model_id),
            "the refusal must name the offending id {model_id:?}: {detail}"
        );
    }

    // The control: an id that sanitizes to a usable install directory still queues.
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, job) = request(
        app,
        "POST",
        "/api/v1/models/import",
        json!({
            "modelId": "my.model-v2",
            "type": "image",
            "sourceUrl": "https://host.example/models/custom.safetensors",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "queued as {job:?}");
}

#[tokio::test]
async fn imported_model_catalog_uses_paths_model_install_marker() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let model_dir = temp_dir.path().join("data/models/imports/custom_model");
    std::fs::create_dir_all(&model_dir).expect("model dir creates");
    std::fs::write(model_dir.join(".sceneworks-download-complete.json"), "{}")
        .expect("marker writes");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        format!(
            r#"{{
                  "schemaVersion": 1,
                  "models": [{{
                    "id": "custom_model",
                    "name": "Custom Model",
                    "type": "image",
                    "family": "z-image",
                    "paths": {{ "model": "{}" }}
                  }}]
                }}"#,
            model_dir.display().to_string().replace('\\', "\\\\")
        ),
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("builtin loras writes");
    std::fs::write(
        config_dir.join("user.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("user loras writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("builtin presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user presets writes");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(models[0]["id"], "custom_model");
    assert_eq!(models[0]["downloadable"], false);
    assert_eq!(models[0]["installState"], "installed");
    assert_eq!(models[0]["installedPath"], model_dir.display().to_string());
}

#[tokio::test]
async fn downloadable_model_catalog_uses_huggingface_cache_install_state() {
    let _env = isolate_hf_cache(); // resolve the HF cache under the tempdir, never a dev's real cache (sc-13835)
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "models": [{
                "id": "base_model",
                "name": "Base Model",
                "type": "image",
                "family": "z-image",
                "downloads": [{ "provider": "huggingface", "repo": "owner/model" }]
              }]
            }
            "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("builtin loras writes");
    std::fs::write(
        config_dir.join("user.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("user loras writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("builtin presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user presets writes");
    let cache_dir = temp_dir
        .path()
        .join("data/cache/huggingface/hub/models--owner--model/snapshots/abc123");
    std::fs::create_dir_all(&cache_dir).expect("hf cache creates");
    std::fs::write(
        cache_dir.join("model_index.json"),
        r#"{
          "_class_name": "StableDiffusionPipeline",
          "scheduler": ["diffusers", "DDPMScheduler"],
          "unet": ["diffusers", "UNet2DConditionModel"],
          "vae": ["diffusers", "AutoencoderKL"],
          "tokenizer": ["transformers", "CLIPTokenizer"]
        }"#,
    )
    .expect("model index writes");
    for (dir, file) in [
        ("scheduler", "scheduler_config.json"),
        ("unet", "config.json"),
        ("vae", "config.json"),
        ("tokenizer", "tokenizer_config.json"),
    ] {
        let component_dir = cache_dir.join(dir);
        std::fs::create_dir_all(&component_dir).expect("component dir creates");
        std::fs::write(component_dir.join(file), "{}").expect("component config writes");
    }
    std::fs::write(
        cache_dir.join("unet/diffusion_pytorch_model.safetensors"),
        "weights",
    )
    .expect("unet weights write");
    std::fs::write(
        cache_dir.join("vae/diffusion_pytorch_model.safetensors"),
        "weights",
    )
    .expect("vae weights write");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(models[0]["id"], "base_model");
    assert_eq!(models[0]["downloadable"], true);
    assert_eq!(models[0]["installState"], "installed");
    assert_eq!(models[0]["cacheState"], "complete");
    assert_eq!(models[0]["repairAvailable"], false);
    assert!(models[0]["installedPath"]
        .as_str()
        .is_some_and(|value| value.contains("models--owner--model")));
}

#[tokio::test]
async fn downloadable_model_catalog_flags_incomplete_huggingface_snapshots() {
    // The subject is the catalog's diffusers-snapshot completeness heuristic over a manifest row's
    // unpinned HF repo. A registered id's row comes from the compiled registry (its own pinned
    // downloads), so the fixture row is authored under an unregistered id.
    let _env = isolate_hf_cache(); // resolve the HF cache under the tempdir, never a dev's real cache (sc-13835)
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "models": [{
                "id": "sdxl_snapshot_fixture",
                "name": "SDXL",
                "type": "image",
                "family": "sdxl",
                "downloads": [{ "provider": "huggingface", "repo": "owner/sdxl" }]
              }]
            }
            "#,
    )
    .expect("builtin models writes");
    for file in [
        "user.models.jsonc",
        "builtin.loras.jsonc",
        "user.loras.jsonc",
        "builtin.recipe-presets.jsonc",
        "user.recipe-presets.jsonc",
    ] {
        let key = if file.contains("preset") {
            "presets"
        } else if file.contains("lora") {
            "loras"
        } else {
            "models"
        };
        std::fs::write(
            config_dir.join(file),
            format!(r#"{{ "schemaVersion": 1, "{key}": [] }}"#),
        )
        .expect("empty manifest writes");
    }
    let cache_dir = temp_dir
        .path()
        .join("data/cache/huggingface/hub/models--owner--sdxl/snapshots/abc123");
    std::fs::create_dir_all(&cache_dir).expect("hf cache creates");
    std::fs::write(
        cache_dir.join("model_index.json"),
        r#"{
          "_class_name": "StableDiffusionXLPipeline",
          "scheduler": ["diffusers", "EulerDiscreteScheduler"],
          "unet": ["diffusers", "UNet2DConditionModel"],
          "vae": ["diffusers", "AutoencoderKL"]
        }"#,
    )
    .expect("model index writes");
    for (dir, file) in [
        ("scheduler", "scheduler_config.json"),
        ("unet", "config.json"),
    ] {
        let component_dir = cache_dir.join(dir);
        std::fs::create_dir_all(&component_dir).expect("component dir creates");
        std::fs::write(component_dir.join(file), "{}").expect("component config writes");
    }
    std::fs::write(
        cache_dir.join("unet/diffusion_pytorch_model.safetensors"),
        "weights",
    )
    .expect("unet weights write");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(models[0]["id"], "sdxl_snapshot_fixture");
    assert_eq!(models[0]["installState"], "missing");
    assert_eq!(models[0]["cacheState"], "incomplete");
    assert_eq!(models[0]["repairAvailable"], true);
    assert_eq!(
        models[0]["missingRequiredFiles"],
        json!(["vae/<weights>", "vae/config.json"])
    );
    assert!(models[0]["installedPath"]
        .as_str()
        .is_some_and(|value| value.contains("models--owner--sdxl")));
}

#[tokio::test]
async fn downloadable_model_catalog_ignores_absent_optional_diffusers_components() {
    // The subject is the catalog's diffusers-snapshot completeness heuristic over a manifest row's
    // unpinned HF repo. A registered id's row comes from the compiled registry (its own pinned
    // downloads), so the fixture row is authored under an unregistered id.
    // Chroma's model_index.json declares `feature_extractor` and `image_encoder`
    // as `[null, null]` — diffusers' sentinel for optional components the pipeline
    // doesn't use, which have no files on disk by design. The health check must
    // not report them as missing, otherwise a fully-installed model is flagged
    // incomplete on every platform.
    let _env = isolate_hf_cache(); // resolve the HF cache under the tempdir, never a dev's real cache (sc-13835)
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "models": [{
                "id": "chroma_snapshot_fixture",
                "name": "Chroma1-Base",
                "type": "image",
                "family": "chroma",
                "downloads": [{ "provider": "huggingface", "repo": "lodestones/Chroma1-Base" }]
              }]
            }
            "#,
    )
    .expect("builtin models writes");
    for file in [
        "user.models.jsonc",
        "builtin.loras.jsonc",
        "user.loras.jsonc",
        "builtin.recipe-presets.jsonc",
        "user.recipe-presets.jsonc",
    ] {
        let key = if file.contains("preset") {
            "presets"
        } else if file.contains("lora") {
            "loras"
        } else {
            "models"
        };
        std::fs::write(
            config_dir.join(file),
            format!(r#"{{ "schemaVersion": 1, "{key}": [] }}"#),
        )
        .expect("empty manifest writes");
    }
    let cache_dir = temp_dir
        .path()
        .join("data/cache/huggingface/hub/models--lodestones--Chroma1-Base/snapshots/abc123");
    std::fs::create_dir_all(&cache_dir).expect("hf cache creates");
    std::fs::write(
        cache_dir.join("model_index.json"),
        r#"{
          "_class_name": "ChromaPipeline",
          "feature_extractor": [null, null],
          "image_encoder": [null, null],
          "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
          "text_encoder": ["transformers", "T5EncoderModel"],
          "tokenizer": ["transformers", "T5Tokenizer"],
          "transformer": ["diffusers", "ChromaTransformer2DModel"],
          "vae": ["diffusers", "AutoencoderKL"]
        }"#,
    )
    .expect("model index writes");
    for (dir, file) in [
        ("scheduler", "scheduler_config.json"),
        ("text_encoder", "config.json"),
        ("tokenizer", "tokenizer_config.json"),
        ("transformer", "config.json"),
        ("vae", "config.json"),
    ] {
        let component_dir = cache_dir.join(dir);
        std::fs::create_dir_all(&component_dir).expect("component dir creates");
        std::fs::write(component_dir.join(file), "{}").expect("component config writes");
    }
    for dir in ["text_encoder", "transformer", "vae"] {
        std::fs::write(
            cache_dir
                .join(dir)
                .join("diffusion_pytorch_model.safetensors"),
            "weights",
        )
        .expect("component weights write");
    }

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(models[0]["id"], "chroma_snapshot_fixture");
    assert_eq!(models[0]["installState"], "installed");
    assert_eq!(models[0]["cacheState"], "complete");
    assert_eq!(models[0]["repairAvailable"], false);
    assert_eq!(models[0]["missingRequiredFiles"], json!([]));
}

#[tokio::test]
async fn downloadable_model_catalog_treats_processor_components_as_weightless() {
    // The subject is the catalog's diffusers-snapshot completeness heuristic over a manifest row's
    // unpinned HF repo. A registered id's row comes from the compiled registry (its own pinned
    // downloads), so the fixture row is authored under an unregistered id.
    // Qwen-Image-Edit-2511's model_index.json declares a `processor`
    // (Qwen2VLProcessor) — a transformers preprocessing wrapper that carries no
    // model weights and ships `preprocessor_config.json` instead of `config.json`.
    // The health check must not demand `processor/config.json` + `processor/<weights>`
    // (which the repo never contains), otherwise a fully-installed model is flagged
    // incomplete forever and the "Fix" download can never satisfy it.
    let _env = isolate_hf_cache(); // resolve the HF cache under the tempdir, never a dev's real cache (sc-13835)
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "models": [{
                "id": "qwen_edit_snapshot_fixture",
                "name": "Qwen-Image-Edit-2511",
                "type": "image",
                "family": "qwen-image",
                "downloads": [{ "provider": "huggingface", "repo": "Qwen/Qwen-Image-Edit-2511" }]
              }]
            }
            "#,
    )
    .expect("builtin models writes");
    for file in [
        "user.models.jsonc",
        "builtin.loras.jsonc",
        "user.loras.jsonc",
        "builtin.recipe-presets.jsonc",
        "user.recipe-presets.jsonc",
    ] {
        let key = if file.contains("preset") {
            "presets"
        } else if file.contains("lora") {
            "loras"
        } else {
            "models"
        };
        std::fs::write(
            config_dir.join(file),
            format!(r#"{{ "schemaVersion": 1, "{key}": [] }}"#),
        )
        .expect("empty manifest writes");
    }
    let cache_dir = temp_dir
        .path()
        .join("data/cache/huggingface/hub/models--Qwen--Qwen-Image-Edit-2511/snapshots/abc123");
    std::fs::create_dir_all(&cache_dir).expect("hf cache creates");
    std::fs::write(
        cache_dir.join("model_index.json"),
        r#"{
          "_class_name": "QwenImageEditPlusPipeline",
          "processor": ["transformers", "Qwen2VLProcessor"],
          "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
          "text_encoder": ["transformers", "Qwen2_5_VLForConditionalGeneration"],
          "tokenizer": ["transformers", "Qwen2Tokenizer"],
          "transformer": ["diffusers", "QwenImageTransformer2DModel"],
          "vae": ["diffusers", "AutoencoderKLQwenImage"]
        }"#,
    )
    .expect("model index writes");
    // processor ships preprocessor_config.json + tokenizer files, but no
    // config.json and no weights — exactly the real Qwen2VLProcessor layout.
    for (dir, file) in [
        ("processor", "preprocessor_config.json"),
        ("scheduler", "scheduler_config.json"),
        ("text_encoder", "config.json"),
        ("tokenizer", "tokenizer_config.json"),
        ("transformer", "config.json"),
        ("vae", "config.json"),
    ] {
        let component_dir = cache_dir.join(dir);
        std::fs::create_dir_all(&component_dir).expect("component dir creates");
        std::fs::write(component_dir.join(file), "{}").expect("component config writes");
    }
    for dir in ["text_encoder", "transformer", "vae"] {
        std::fs::write(
            cache_dir
                .join(dir)
                .join("diffusion_pytorch_model.safetensors"),
            "weights",
        )
        .expect("component weights write");
    }

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(models[0]["id"], "qwen_edit_snapshot_fixture");
    assert_eq!(models[0]["installState"], "installed");
    assert_eq!(models[0]["cacheState"], "complete");
    assert_eq!(models[0]["repairAvailable"], false);
    assert_eq!(models[0]["missingRequiredFiles"], json!([]));
}

#[tokio::test]
async fn downloadable_model_catalog_reports_incomplete_cache_for_installed_managed_model() {
    // A model can have SceneWorks' managed completion marker while its Hugging
    // Face cache snapshot is partial. Keep those states independent so the UI
    // can offer "Fix" instead of disabling the primary action as "Ready".
    let _env = isolate_hf_cache(); // resolve the HF cache under the tempdir, never a dev's real cache (sc-13835)
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let repo = "owner/mixed";
    single_model_manifest(
        &temp_dir.path().join("config/manifests"),
        "mixed_model",
        repo,
    );
    let managed_dir = temp_dir
        .path()
        .join("data/models")
        .join(safe_download_dir(repo));
    std::fs::create_dir_all(&managed_dir).expect("managed dir creates");
    std::fs::write(managed_dir.join(".sceneworks-download-complete.json"), "{}")
        .expect("managed marker writes");
    let cache_dir = temp_dir
        .path()
        .join("data/cache/huggingface/hub/models--owner--mixed/snapshots/abc123");
    std::fs::create_dir_all(&cache_dir).expect("partial hf cache creates");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(models[0]["installState"], "installed");
    assert_eq!(models[0]["cacheState"], "incomplete");
    assert_eq!(models[0]["repairAvailable"], true);
    assert_eq!(
        models[0]["missingRequiredFiles"],
        json!(["model_index.json"])
    );
}

#[test]
fn huggingface_cache_health_accepts_readable_snapshot_symlinked_model_index() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let repo_root = temp_dir.path().join("models--owner--symlinked");
    let snapshot = repo_root.join("snapshots/abc123");
    let blobs = repo_root.join("blobs");
    std::fs::create_dir_all(&snapshot).expect("snapshot creates");
    std::fs::create_dir_all(&blobs).expect("blobs creates");
    std::fs::create_dir_all(repo_root.join("refs")).expect("refs creates");
    std::fs::write(repo_root.join("refs/main"), "abc123").expect("ref writes");
    let blob_name = "model-index-blob";
    std::fs::write(
        blobs.join(blob_name),
        r#"{ "_class_name": "EmptyPipeline" }"#,
    )
    .expect("blob writes");
    let link = snapshot.join("model_index.json");
    let relative_target = std::path::Path::new("..")
        .join("..")
        .join("blobs")
        .join(blob_name);
    if create_test_symlink_file(&relative_target, &link).is_err() {
        std::fs::write(&link, r#"{ "_class_name": "EmptyPipeline" }"#)
            .expect("fallback index writes");
    }

    let health = crate::models::huggingface_cache_health(&repo_root, &[]);

    assert!(health.installed);
    assert!(!health.incomplete);
    assert!(health.missing_files.is_empty());
}

#[test]
fn turbo_cache_health_flags_missing_lora_only_when_listed_explicitly() {
    // mlx-gen #488: a user who downloaded base Ideogram 4 BEFORE the TurboTime LoRA was published
    // shares this repo's snapshot — q4/ holds the base files but NOT turbo_lora.safetensors. A coarse
    // `q4/*` glob is already satisfied by the base files, so the missing LoRA never flags
    // "incomplete" (no Fix button — the reported symptom). Listing the exact path makes the check
    // verify that specific file.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let repo_root = temp_dir.path().join("models--SceneWorks--ideogram-4-mlx");
    let q4 = repo_root.join("snapshots/abc123/q4");
    std::fs::create_dir_all(&q4).expect("q4 creates");
    std::fs::create_dir_all(repo_root.join("refs")).expect("refs creates");
    std::fs::write(repo_root.join("refs/main"), "abc123").expect("ref writes");
    // A base file under q4/ so the `q4/*` glob is satisfied — but the LoRA is absent.
    std::fs::write(q4.join("model_index.json"), "{}").expect("base file writes");

    let glob_only = vec!["q4/*".to_owned()];
    let with_specific = vec!["q4/*".to_owned(), "q4/turbo_lora.safetensors".to_owned()];

    // The coarse glob alone misses it (the bug): q4/model_index.json satisfies `q4/*`.
    let coarse = crate::models::huggingface_cache_health(&repo_root, &glob_only);
    assert!(
        coarse.installed && !coarse.incomplete,
        "coarse `q4/*` glob is satisfied by base files and falsely reports complete"
    );

    // The explicit path catches the missing LoRA → incomplete → Fix button.
    let precise = crate::models::huggingface_cache_health(&repo_root, &with_specific);
    assert!(
        precise.incomplete,
        "explicit `q4/turbo_lora.safetensors` must flag the missing file"
    );
    assert!(
        precise
            .missing_files
            .iter()
            .any(|file| file == "q4/turbo_lora.safetensors"),
        "missing_files must name the LoRA, got {:?}",
        precise.missing_files
    );

    // Once the LoRA is present, the model is complete again.
    std::fs::write(q4.join("turbo_lora.safetensors"), "weights").expect("lora writes");
    let fixed = crate::models::huggingface_cache_health(&repo_root, &with_specific);
    assert!(
        fixed.installed && !fixed.incomplete && fixed.missing_files.is_empty(),
        "complete once the LoRA is present"
    );
}

#[test]
fn cache_health_does_not_let_an_appledouble_sidecar_satisfy_a_required_pattern() {
    // SceneWorks#1333: `._model.safetensors` is a macOS AppleDouble sidecar, not weights. It
    // carries the `.safetensors` extension, so a `*.safetensors` glob matched it and the model
    // reported INSTALLED while the real weights file was absent — the worst failure mode here,
    // because the load then dies at generation time with a corrupt-header error.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let repo_root = temp_dir.path().join("models--SceneWorks--boogu-image-mlx");
    let mllm = repo_root.join("snapshots/abc123/base/mllm");
    std::fs::create_dir_all(&mllm).expect("mllm creates");
    std::fs::create_dir_all(repo_root.join("refs")).expect("refs creates");
    std::fs::write(repo_root.join("refs/main"), "abc123").expect("ref writes");
    std::fs::write(mllm.join("config.json"), "{}").expect("config writes");
    // A real AppleDouble header (magic 0x00051607, version 0x00020000) — and NO real weights.
    std::fs::write(
        mllm.join("._model.safetensors"),
        [0x00, 0x05, 0x16, 0x07, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00],
    )
    .expect("sidecar writes");

    let pattern = vec!["base/mllm/*.safetensors".to_owned()];
    let health = crate::models::huggingface_cache_health(&repo_root, &pattern);
    assert!(
        !health.installed,
        "a lone AppleDouble sidecar must not satisfy `base/mllm/*.safetensors`"
    );

    // The real shard makes it complete.
    std::fs::write(mllm.join("model.safetensors"), "weights").expect("weights write");
    let fixed = crate::models::huggingface_cache_health(&repo_root, &pattern);
    assert!(
        fixed.installed && !fixed.incomplete,
        "complete once the real shard is present"
    );
}

#[test]
fn quant_tier_with_an_empty_weight_component_reads_incomplete_not_installed() {
    // sc-13815: the flux1-dev-mlx q8 tier loaded with an EMPTY `text_encoder_2/` on a dev host, so
    // the render fell back to q4. The question was whether the manifest allow-list omits those
    // weights (a provisioning bug) or the host cache was torn (host state). This pins BOTH halves of
    // the answer — the allow-list is correct and a torn tier is detected — so the same symptom can
    // never be misread as an allow-list gap again.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let repo_root = temp_dir.path().join("models--SceneWorks--flux1-dev-mlx");
    let snapshot = repo_root.join("snapshots/abc123");
    let q8 = snapshot.join("q8");
    std::fs::create_dir_all(repo_root.join("refs")).expect("refs creates");
    std::fs::write(repo_root.join("refs/main"), "abc123").expect("ref writes");
    // The real `SceneWorks/flux1-dev-mlx` q8 `model_index.json` (FluxPipeline), verbatim in shape:
    // `text_encoder_2` is a weight-bearing T5EncoderModel, so its directory must hold config +
    // weights. The tokenizers/scheduler are weightless and only need a non-empty directory.
    std::fs::create_dir_all(q8.join("text_encoder_2")).expect("text_encoder_2 creates");
    std::fs::write(
        q8.join("model_index.json"),
        r#"{
            "_class_name": "FluxPipeline",
            "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            "text_encoder": ["transformers", "CLIPTextModel"],
            "text_encoder_2": ["transformers", "T5EncoderModel"],
            "tokenizer": ["transformers", "CLIPTokenizer"],
            "tokenizer_2": ["transformers", "T5TokenizerFast"],
            "transformer": ["diffusers", "FluxTransformer2DModel"],
            "vae": ["diffusers", "AutoencoderKL"]
        }"#,
    )
    .expect("q8 model_index writes");
    for component in ["text_encoder", "transformer", "vae"] {
        std::fs::create_dir_all(q8.join(component)).expect("component creates");
        std::fs::write(q8.join(component).join("config.json"), "{}").expect("config writes");
        std::fs::write(q8.join(component).join("model.safetensors"), "weights")
            .expect("weights write");
    }
    for component in ["scheduler", "tokenizer", "tokenizer_2"] {
        std::fs::create_dir_all(q8.join(component)).expect("component creates");
        std::fs::write(q8.join(component).join("config.json"), "{}").expect("config writes");
    }

    // The `q8/*` allow-list glob is RECURSIVE — it selects `q8/text_encoder_2/model.safetensors`
    // just as it selects `q8/model_index.json`. The manifest entry is therefore NOT the gap; the
    // weights were always in scope for the download.
    assert!(
        crate::pattern_matches("q8/*", "q8/text_encoder_2/model.safetensors"),
        "`q8/*` must select nested tier weights, or the allow-list really would be the bug"
    );
    assert!(
        !crate::pattern_matches("q8/*", "q4/text_encoder_2/model.safetensors"),
        "`q8/*` must not leak across tiers"
    );

    // A torn tier — every other component present, `text_encoder_2/` empty — is INCOMPLETE, and
    // names the offending component so the Fix button can repair it. A coarse `q8/*` glob alone is
    // satisfied by the sibling files, so this is exactly the case the tier-completeness
    // augmentation exists to catch.
    let torn = crate::models::huggingface_cache_health(&repo_root, &["q8/*".to_owned()]);
    assert!(
        !torn.installed && torn.incomplete,
        "an empty weight-bearing component makes the tier torn, not installed: {torn:?}"
    );
    assert!(
        torn.missing_files
            .iter()
            .any(|file| file.starts_with("q8/text_encoder_2/")),
        "missing_files must name text_encoder_2, got {:?}",
        torn.missing_files
    );

    // Re-provisioning the component — the actual fix on the affected host — restores it to green.
    std::fs::write(q8.join("text_encoder_2/config.json"), "{}").expect("config writes");
    std::fs::write(q8.join("text_encoder_2/model.safetensors"), "weights").expect("weights write");
    let repaired = crate::models::huggingface_cache_health(&repo_root, &["q8/*".to_owned()]);
    assert!(
        repaired.installed && !repaired.incomplete && repaired.missing_files.is_empty(),
        "complete once text_encoder_2 is provisioned: {repaired:?}"
    );
}

#[test]
fn filtered_cache_health_reports_absent_filter_as_missing_not_incomplete() {
    // sc-9907: a filter whose files are ENTIRELY absent is cleanly missing, not torn. Only a
    // partially-present filter (some files there, some gone) counts as incomplete/repairable.
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let repo_root = temp_dir
        .path()
        .join("models--SceneWorks--z-image-turbo-mlx");
    let snapshot = repo_root.join("snapshots/abc123");
    std::fs::create_dir_all(snapshot.join("q8")).expect("q8 creates");
    std::fs::create_dir_all(repo_root.join("refs")).expect("refs creates");
    std::fs::write(repo_root.join("refs/main"), "abc123").expect("ref writes");
    // Only the q8 tier is on disk.
    std::fs::write(snapshot.join("q8/model_index.json"), "{}").expect("q8 file writes");

    // The q4 tier is entirely absent → missing, but NOT incomplete (no false repair prompt).
    let q4 = crate::models::huggingface_cache_health(&repo_root, &["q4/*".to_owned()]);
    assert!(
        !q4.installed && !q4.incomplete,
        "an entirely-absent tier is missing, not incomplete: {q4:?}"
    );

    // The q8 tier is present → installed.
    let q8 = crate::models::huggingface_cache_health(&repo_root, &["q8/*".to_owned()]);
    assert!(
        q8.installed && !q8.incomplete,
        "downloaded tier is installed"
    );
}

#[tokio::test]
async fn quant_matrix_model_with_single_tier_reads_installed_not_incomplete() {
    // sc-9907: a quant-matrix model keeps every tier in ONE shared repo cache. Downloading a single
    // valid tier (here q8, NOT the default q4) previously tripped the top-level default-tier check
    // and surfaced a false "Cached files are incomplete" + Fix button. The card must read installed,
    // never incomplete/repairable, and the per-tier states must show q8 installed / q4+bf16 missing.
    let _env = isolate_hf_cache(); // resolve the HF cache under the tempdir, never a dev's real cache (sc-13835)
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "models": [{
                "id": "z_image_turbo",
                "name": "Z-Image Turbo",
                "type": "image",
                "family": "z-image",
                "downloads": [
                  { "provider": "huggingface", "repo": "SceneWorks/z-image-turbo-mlx", "variant": "q4", "default": true, "files": ["q4/*"] },
                  { "provider": "huggingface", "repo": "SceneWorks/z-image-turbo-mlx", "variant": "q8", "files": ["q8/*"] },
                  { "provider": "huggingface", "repo": "SceneWorks/z-image-turbo-mlx", "variant": "bf16", "files": ["bf16/*"] }
                ]
              }]
            }
            "#,
    )
    .expect("builtin models writes");
    for file in [
        "user.models.jsonc",
        "builtin.loras.jsonc",
        "user.loras.jsonc",
        "builtin.recipe-presets.jsonc",
        "user.recipe-presets.jsonc",
    ] {
        let key = if file.contains("preset") {
            "presets"
        } else if file.contains("lora") {
            "loras"
        } else {
            "models"
        };
        std::fs::write(
            config_dir.join(file),
            format!(r#"{{ "schemaVersion": 1, "{key}": [] }}"#),
        )
        .expect("empty manifest writes");
    }
    // Only the non-default q8 tier is on disk in the shared repo snapshot.
    let snapshot = temp_dir
        .path()
        .join("data/cache/huggingface/hub/models--SceneWorks--z-image-turbo-mlx/snapshots/abc123");
    std::fs::create_dir_all(snapshot.join("q8")).expect("q8 dir creates");
    std::fs::write(snapshot.join("q8/model_index.json"), "{}").expect("q8 file writes");
    // sc-9909: the real download flow ALSO writes a repo-level completion marker into the app-managed
    // dir (data/models/<repo>). It is tier-agnostic (one marker per repo, no matter which tier was
    // fetched), so the per-tier state must NOT treat its presence as "every tier installed".
    let managed = temp_dir
        .path()
        .join("data/models/SceneWorks__z-image-turbo-mlx");
    std::fs::create_dir_all(&managed).expect("managed dir creates");
    std::fs::write(
        managed.join(".sceneworks-download-complete.json"),
        r#"{ "repo": "SceneWorks/z-image-turbo-mlx" }"#,
    )
    .expect("marker writes");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(models[0]["id"], "z_image_turbo");
    assert_eq!(models[0]["hasVariantMatrix"], true);
    // Top-level card reads installed — a single valid tier is a complete install, not a repair.
    assert_eq!(models[0]["installState"], "installed");
    assert_eq!(models[0]["cacheState"], "complete");
    assert_eq!(models[0]["repairAvailable"], false);
    assert_eq!(models[0]["missingRequiredFiles"], json!([]));

    // Per-tier truth: q8 installed; q4 (default) and bf16 cleanly missing, NOT incomplete.
    let variants = models[0]["variants"].as_array().expect("variants array");
    let state_of = |name: &str| {
        variants
            .iter()
            .find(|variant| variant["variant"] == name)
            .unwrap_or_else(|| panic!("variant {name} present"))
            .clone()
    };
    let q8 = state_of("q8");
    assert_eq!(q8["installState"], "installed");
    assert_eq!(q8["cacheState"], "complete");
    for absent in ["q4", "bf16"] {
        let tier = state_of(absent);
        assert_eq!(tier["installState"], "missing", "{absent} installState");
        assert_eq!(tier["cacheState"], "missing", "{absent} cacheState");
    }
}

/// The two MiniMax-H3 catalog entries as the shipped manifest declares them: ONE repo, three tiers
/// each, disjoint per-partition `files`, the per-tier text encoder (sc-19120), the tier-agnostic
/// floor, and — since sc-19573 — the SIBLING DiT partition as a per-tier co-requisite of each entry,
/// because the engine's `load` opens both partitions on every load. Written without `platforms` so
/// the fixture is not stripped by `retain_downloads_for_os` on the candle CI lanes — the
/// download/delete logic under test is OS-independent.
#[cfg(test)]
fn minimax_h3_manifest() -> String {
    let tier_row = |partition: &str, tier: &str, co_requisite: bool| {
        format!(
            r#"{{ "provider": "huggingface", "repo": "SceneWorks/minimax-h3-mlx", "revision": "f22bc294f46894584645aec59a513ee411450c96", "variant": "{tier}"{}, "files": ["{tier}/{partition}/*"] }}"#,
            if co_requisite {
                ", \"coRequisite\": true"
            } else if tier == "q4" {
                ", \"default\": true"
            } else {
                ""
            }
        )
    };
    let tiers = |partition: &str| {
        ["q4", "q8", "bf16"]
            .iter()
            .map(|tier| tier_row(partition, tier, false))
            .collect::<Vec<_>>()
            .join(",\n")
    };
    // sc-19573: the other half of the pair. `minimax_h3` co-requires `transformer_ref` and vice
    // versa, per tier.
    let sibling = |partition: &str| {
        ["q4", "q8", "bf16"]
            .iter()
            .map(|tier| tier_row(partition, tier, true))
            .collect::<Vec<_>>()
            .join(",\n")
    };
    // sc-19120: the text encoder is TIER-SCOPED — packed beside the DiT tiers at q4/q8, dense
    // upstream at bf16. sc-19573 adds `tokenizer/` and the `FL2VA/audio_vae/` constructor documents
    // to the tier-agnostic floor.
    let co_requisites = r#"
        { "provider": "huggingface", "repo": "SceneWorks/minimax-h3-mlx", "revision": "f22bc294f46894584645aec59a513ee411450c96", "variant": "q4", "coRequisite": true, "componentId": "text_encoder", "subdir": "q4/text_encoder", "files": ["q4/text_encoder/*"] },
        { "provider": "huggingface", "repo": "SceneWorks/minimax-h3-mlx", "revision": "f22bc294f46894584645aec59a513ee411450c96", "variant": "q8", "coRequisite": true, "componentId": "text_encoder", "subdir": "q8/text_encoder", "files": ["q8/text_encoder/*"] },
        { "provider": "huggingface", "repo": "MiniMaxAI/MiniMax-H3", "revision": "939557dc319dd91227e30195a763f272ba7f8765", "variant": "bf16", "coRequisite": true, "componentId": "text_encoder", "subdir": "text_encoder", "files": ["text_encoder/config.json", "text_encoder/model.safetensors.index.json"] },
        { "provider": "huggingface", "repo": "MiniMaxAI/MiniMax-H3", "revision": "939557dc319dd91227e30195a763f272ba7f8765", "coRequisite": true, "componentId": "video_vae", "subdir": "vae", "files": ["vae/*"] },
        { "provider": "huggingface", "repo": "MiniMaxAI/MiniMax-H3", "revision": "939557dc319dd91227e30195a763f272ba7f8765", "coRequisite": true, "componentId": "audio_vae", "subdir": "audio_vae", "files": ["audio_vae/*"] },
        { "provider": "huggingface", "repo": "MiniMaxAI/MiniMax-H3", "revision": "939557dc319dd91227e30195a763f272ba7f8765", "coRequisite": true, "componentId": "tokenizer", "subdir": "tokenizer", "files": ["tokenizer/*"] },
        { "provider": "huggingface", "repo": "MiniMaxAI/MiniMax-H3", "revision": "939557dc319dd91227e30195a763f272ba7f8765", "coRequisite": true, "files": ["FL2VA/audio_vae/config.json", "FL2VA/audio_vae/config.yaml", "FL2VA/audio_vae/metadata.json"] }"#;
    format!(
        r#"
        {{
          "schemaVersion": 1,
          "models": [
            {{
              "id": "minimax_h3",
              "name": "MiniMax-H3",
              "type": "video",
              "family": "minimax-h3",
              "downloads": [
{},
{},
{}
              ]
            }},
            {{
              "id": "minimax_h3_ref",
              "name": "MiniMax-H3 References",
              "type": "video",
              "family": "minimax-h3",
              "downloads": [
{},
{},
{}
              ]
            }}
          ]
        }}
        "#,
        tiers("transformer"),
        sibling("transformer_ref"),
        co_requisites,
        tiers("transformer_ref"),
        sibling("transformer"),
        co_requisites
    )
}

/// Seed ONE MiniMax-H3 DiT partition into a repo snapshot: `config.json`, the shard index, and the
/// shards in `present`. Files are real (not blob symlinks) so the fixture is portable; the blob-level
/// semantics are covered by the unix-gated `variant_delete_tests`.
#[cfg(test)]
pub(crate) fn seed_minimax_partition(
    snapshot: &std::path::Path,
    tier: &str,
    partition: &str,
    present: &[&str],
) {
    seed_minimax_partition_dir(&snapshot.join(tier).join(partition), present);
}

/// [`seed_minimax_partition`] at an explicit component directory: the CUDA `minimax_h3` dense row's
/// upstream `transformer/` sits at the snapshot root rather than under a tier directory.
#[cfg(test)]
fn seed_minimax_partition_dir(dir: &std::path::Path, present: &[&str]) {
    std::fs::create_dir_all(dir).expect("partition dir creates");
    std::fs::write(dir.join("config.json"), "{}").expect("config writes");
    std::fs::write(
        dir.join("diffusion_pytorch_model.safetensors.index.json"),
        json!({
            "weight_map": {
                "blocks.0.weight": "diffusion_pytorch_model-00001-of-00002.safetensors",
                "blocks.1.weight": "diffusion_pytorch_model-00002-of-00002.safetensors",
            }
        })
        .to_string(),
    )
    .expect("index writes");
    for shard in present {
        std::fs::write(dir.join(shard), b"weights").expect("shard writes");
    }
}

#[cfg(test)]
pub(crate) const MINIMAX_SHARDS: [&str; 2] = [
    "diffusion_pytorch_model-00001-of-00002.safetensors",
    "diffusion_pytorch_model-00002-of-00002.safetensors",
];

/// Seed the three shared co-requisite components from `MiniMaxAI/MiniMax-H3` (the tier-agnostic
/// weights floor a render needs regardless of which DiT tier is installed).
#[cfg(test)]
fn seed_minimax_shared_floor(data_dir: &std::path::Path) {
    let snapshot =
        data_dir.join("cache/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/939557dc");
    for (dir, files) in [
        ("vae", vec!["config.json"]),
        ("audio_vae", vec!["config.json"]),
        // sc-19573 — the two paths the loader opens that the catalog used to omit.
        ("tokenizer", vec!["tokenizer.json"]),
        (
            "FL2VA/audio_vae",
            vec!["config.json", "config.yaml", "metadata.json"],
        ),
    ] {
        let component = snapshot.join(dir);
        std::fs::create_dir_all(&component).expect("component dir creates");
        for file in files {
            std::fs::write(component.join(file), "{}").expect("component file writes");
        }
    }
    // The dense bf16 encoder is the REGISTERED row this host serves (the compiled registry, not a
    // config-dir fixture, owns minimax_h3's downloads): an explicit file list on macOS, the whole
    // `text_encoder/` directory off macOS.
    for file in registered_minimax_bf16_encoder()["files"]
        .as_array()
        .unwrap()
    {
        let file = file.as_str().unwrap();
        let paths = match file.strip_suffix("/*") {
            Some(dir) => [
                "config.json",
                "model.safetensors.index.json",
                "model.safetensors",
            ]
            .map(|name| snapshot.join(dir).join(name))
            .to_vec(),
            None => vec![snapshot.join(file)],
        };
        for path in paths {
            std::fs::create_dir_all(path.parent().unwrap()).expect("encoder dir creates");
            std::fs::write(path, "{}").expect("encoder file writes");
        }
    }
}

/// `minimax_h3`'s registered dense bf16 text-encoder row as this host's catalog serves it.
#[cfg(test)]
fn registered_minimax_bf16_encoder() -> Value {
    registered_entry_for_api_host("minimax_h3")["downloads"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| {
            row["componentId"] == "text_encoder"
                && row["variant"] == "bf16"
                && row["repo"] == "MiniMaxAI/MiniMax-H3"
        })
        .expect("the registered bf16 encoder row for this host")
        .clone()
}

/// `model`'s REGISTERED `tier` primary as this host's catalog serves it (macOS: the rehost's
/// `<tier>/<partition>/`; the CUDA `minimax_h3` bf16 row: upstream `transformer/`).
#[cfg(test)]
fn registered_minimax_primary(model: &str, tier: &str) -> Value {
    sceneworks_core::model_artifacts::artifact_selection::model_download_for_variant(
        &registered_entry_for_api_host(model),
        tier,
    )
    .unwrap_or_else(|| panic!("{model} registers a {tier} primary on this host"))
}

/// Seed `model`'s registered `tier` primary partition into this module's fixture snapshot of the
/// repository that row names, and return the seeded component directory.
#[cfg(test)]
fn seed_registered_minimax_primary(
    data_dir: &std::path::Path,
    model: &str,
    tier: &str,
) -> std::path::PathBuf {
    let row = registered_minimax_primary(model, tier);
    let snapshot = match row["repo"].as_str() {
        Some("SceneWorks/minimax-h3-mlx") => {
            "models--SceneWorks--minimax-h3-mlx/snapshots/f22bc294"
        }
        Some("SceneWorks/minimax-h3-candle") => {
            "models--SceneWorks--minimax-h3-candle/snapshots/f22bc294"
        }
        Some("MiniMaxAI/MiniMax-H3") => "models--MiniMaxAI--MiniMax-H3/snapshots/939557dc",
        other => panic!("{model} {tier}: unexpected primary repository {other:?}"),
    };
    let dir = data_dir.join("cache/huggingface/hub").join(snapshot).join(
        row["files"][0]
            .as_str()
            .and_then(|file| file.strip_suffix("/*"))
            .expect("primary is one component directory"),
    );
    seed_minimax_partition_dir(&dir, &MINIMAX_SHARDS);
    dir
}

/// This module's fixture snapshot of the rehost MiniMax-H3's `tier` is served from on THIS host:
/// the MLX-affine `SceneWorks/minimax-h3-mlx` on macOS and for bf16, the Candle-native GGML
/// `SceneWorks/minimax-h3-candle` for q4/q8 off macOS — read off the registered `minimax_h3` row.
#[cfg(test)]
fn minimax_tier_snapshot(data_dir: &std::path::Path, tier: &str) -> std::path::PathBuf {
    let repo = registered_entry_for_api_host("minimax_h3")["downloads"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| {
            row["variant"] == tier
                && row["files"][0] == format!("{tier}/transformer_ref/*").as_str()
        })
        .and_then(|row| row["repo"].as_str())
        .unwrap_or("SceneWorks/minimax-h3-mlx")
        .replace('/', "--");
    data_dir.join(format!(
        "cache/huggingface/hub/models--{repo}/snapshots/f22bc294"
    ))
}

/// Seed the PACKED per-tier text encoder (sc-19120) into the rehost snapshot. Tier-scoped, so a q4
/// install's co-requisite set is only satisfied by the q4 copy.
#[cfg(test)]
fn seed_minimax_packed_text_encoder(data_dir: &std::path::Path, tier: &str) {
    let component = minimax_tier_snapshot(data_dir, tier)
        .join(tier)
        .join("text_encoder");
    std::fs::create_dir_all(&component).expect("packed text encoder dir creates");
    std::fs::write(component.join("config.json"), "{}").expect("te config writes");
}

#[tokio::test]
async fn minimax_h3_tier_download_fetches_one_partition_plus_the_whole_shared_floor() {
    let _env = isolate_hf_cache();
    // sc-19078 — the on-demand tier fetch, per entry and per tier. `SceneWorks/minimax-h3-mlx` is
    // 240.7 GB in total, so a tier install must pull exactly ONE TIER: q8 here is 70.6 GB of DiT
    // against 240.7 GB for the repo. The co-requisites are the weights FLOOR and must be queued
    // alongside it, at their own pinned revisions; without them the entry installs as a model that
    // cannot render.
    //
    // ⚠️ AMENDED BY sc-19573. This test used to assert that a `minimax_h3` install must NOT pull
    // `transformer_ref`. That was the bug: the engine's `load` opens BOTH partitions on every load,
    // so the install it was protecting could not render anything. The sibling partition is now a
    // per-tier co-requisite and IS pulled — what stays forbidden is pulling another TIER, which is
    // the per-tier-fetch property sc-19078 actually established.
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        minimax_h3_manifest(),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, primary) = request(
        app.clone(),
        "POST",
        "/api/v1/models/minimax_h3/download",
        json!({ "requestedGpu": "auto", "variant": "q8", "licenseAcknowledged": true }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);

    // The primary job fetches THIS entry's partition of THAT tier — not the tier, not the repo.
    assert_eq!(
        primary["payload"]["repo"],
        registered_minimax_primary("minimax_h3", "q8")["repo"]
    );
    assert_eq!(primary["payload"]["variant"], "q8");
    assert_eq!(primary["payload"]["files"], json!(["q8/transformer/*"]));
    // minimax_h3 is registered, so its downloads (and their pins) come from the compiled registry,
    // not the config-dir fixture: the tier fetch carries the registered row's own pin.
    // This host's row: the q8 tier is platform-split between the MLX and GGML rehosts.
    let registered_pin = registered_minimax_primary("minimax_h3", "q8")["revision"].clone();
    assert!(registered_pin.as_str().is_some_and(|pin| pin.len() == 40));
    assert_eq!(
        primary["payload"]["revision"], registered_pin,
        "the tier fetch is pinned, never main"
    );

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    let download_jobs = jobs
        .as_array()
        .expect("jobs is an array")
        .iter()
        .filter(|job| job["type"] == "model_download")
        .collect::<Vec<_>>();
    // The primary, the q8 sibling partition, the q8 packed text encoder, and the four tier-agnostic
    // floor rows (both VAEs, the tokenizer, the FL2VA constructor documents). The bf16 text encoder
    // and the other tiers' rows are `variant`-scoped away.
    let queued = download_jobs
        .iter()
        .map(|job| job["payload"]["files"].to_string())
        .collect::<Vec<_>>();
    // The registered row also declares the soft, tier-agnostic Veda predictor co-requisite, which
    // an install queues beside the floor (the config-dir fixture never declared it).
    assert_eq!(
        download_jobs.len(),
        8,
        "primary + sibling partition + packed TE + four tier-agnostic floor rows + the Veda \
         predictor: {queued:?}"
    );
    assert!(
        queued
            .iter()
            .any(|files| files.contains("veda_8nfe_600step_preview")),
        "{queued:?}"
    );
    assert!(
        queued
            .iter()
            .any(|files| files.contains("q8/transformer_ref")),
        "sc-19573: the sibling DiT partition is part of the minimum loadable set and must be \
         queued alongside the primary: {queued:?}"
    );
    assert!(
        queued.iter().any(|files| files.contains("q8/text_encoder")),
        "sc-19120: the packed text encoder for THIS tier: {queued:?}"
    );
    for probed in ["tokenizer/", "FL2VA/audio_vae/", "vae/", "audio_vae/"] {
        assert!(
            queued.iter().any(|files| files.contains(probed)),
            "{probed} is opened by the loader and must be fetched: {queued:?}"
        );
    }
    let floor = download_jobs
        .iter()
        .filter(|job| job["payload"]["repo"] == "MiniMaxAI/MiniMax-H3")
        .collect::<Vec<_>>();
    assert_eq!(
        floor.len(),
        4,
        "both VAEs, the tokenizer and the FL2VA constructor documents"
    );
    for component in floor {
        // A DIFFERENT pin than the tier row's: the shared floor comes from MiniMax's own upstream
        // snapshot, so asserting the tier's SHA here would have passed on a plain copy-through.
        assert_eq!(
            component["payload"]["revision"], "939557dc319dd91227e30195a763f272ba7f8765",
            "a co-requisite carries its OWN pinned revision, not the tier row's"
        );
        assert!(
            component["payload"]
                .get("family")
                .is_none_or(Value::is_null),
            "a shared component is a different artifact than the DiT and must not carry its family"
        );
    }
    // NOTHING pulls another TIER — the whole point of per-tier fetch, and the property the sibling
    // co-requisite must not have quietly destroyed by being declared tier-agnostic.
    for files in &queued {
        assert!(
            !files.contains("q4/") && !files.contains("bf16/"),
            "a q8 install must not pull another tier: {files}"
        );
    }
}

#[tokio::test]
async fn minimax_h3_tier_state_gates_on_every_shard_the_partition_index_names() {
    // sc-19078: `SceneWorks/minimax-h3-mlx` ships no `model_index.json`, so the coarse
    // `q4/transformer/*` glob is satisfied by a SINGLE landed file out of fourteen shards. Without the
    // family predicate a torn tier read `installed` and then died at load. Both entries require
    // both partitions, so a torn reference partition must make both entries repairable.
    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        minimax_h3_manifest(),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);

    let data_dir = temp_dir.path().join("data");
    let snapshot = |tier: &str| minimax_tier_snapshot(&data_dir, tier);
    // `minimax_h3` q4: complete. `minimax_h3_ref` q4: index + config landed, ONE of two shards missing.
    seed_minimax_partition(&snapshot("q4"), "q4", "transformer", &MINIMAX_SHARDS);
    seed_minimax_partition(
        &snapshot("q4"),
        "q4",
        "transformer_ref",
        &MINIMAX_SHARDS[..1],
    );
    seed_minimax_shared_floor(&data_dir);
    seed_minimax_packed_text_encoder(&data_dir, "q4");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);

    let entry = |id: &str| {
        models
            .as_array()
            .expect("models array")
            .iter()
            .find(|model| model["id"] == id)
            .unwrap_or_else(|| panic!("{id} present"))
            .clone()
    };
    let tier_state = |model: &Value, name: &str| {
        model["variants"]
            .as_array()
            .expect("variants array")
            .iter()
            .find(|variant| variant["variant"] == name)
            .unwrap_or_else(|| panic!("variant {name} present"))
            .clone()
    };

    let base = entry("minimax_h3");
    assert_eq!(base["hasVariantMatrix"], true);
    assert_eq!(base["installState"], "missing");
    assert_eq!(base["repairAvailable"], true);
    assert_eq!(tier_state(&base, "q4")["cacheState"], "incomplete");
    for absent in ["q8", "bf16"] {
        assert_eq!(
            tier_state(&base, absent)["installState"],
            "missing",
            "{absent} was never fetched"
        );
    }

    // The torn sibling: NOT installed, and flagged as repairable so the card offers a re-fetch rather
    // than a green badge over a tier that cannot load.
    let reference = entry("minimax_h3_ref");
    assert_eq!(reference["installState"], "missing");
    assert_eq!(reference["repairAvailable"], true);
    let torn = tier_state(&reference, "q4");
    assert_eq!(torn["installState"], "missing");
    assert_eq!(torn["cacheState"], "incomplete");
    assert!(
        torn["missingRequiredFiles"]
            .as_array()
            .expect("missing files array")
            .iter()
            .any(|file| file.as_str() == Some("q4/ (incomplete: missing model components)")),
        "the torn tier must name itself: {torn:?}"
    );

    // This fixture explicitly declares both partitions as hard co-requisites (the MLX layout).
    // Repair must clear the warning, and losing a shard in either required partition must restore
    // it on both cards. CUDA's independent layout is covered by the variant-install tests.
    for partition in ["transformer_ref", "transformer"] {
        seed_minimax_partition(&snapshot("q4"), "q4", partition, &MINIMAX_SHARDS);
        let shard = snapshot("q4")
            .join("q4")
            .join(partition)
            .join(MINIMAX_SHARDS[1]);
        for complete in [true, false, true] {
            if complete {
                std::fs::write(&shard, b"x").unwrap();
            } else {
                std::fs::remove_file(&shard).unwrap();
            }
            let app = create_app(test_settings(&temp_dir)).unwrap();
            let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;
            assert_eq!(status, StatusCode::OK);
            for model in models.as_array().unwrap() {
                assert_eq!(model["repairAvailable"], !complete, "{partition}: {model}");
                assert_eq!(
                    tier_state(model, "q4")["installed"],
                    complete,
                    "{} must follow its declared partition closure",
                    model["id"]
                );
            }
        }
    }
}

#[tokio::test]
async fn minimax_h3_missing_bf16_encoder_is_repairable_beside_complete_q4() {
    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().unwrap();
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).unwrap();
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        minimax_h3_manifest(),
    )
    .unwrap();
    write_empty_sibling_manifests(&config_dir);
    let data_dir = temp_dir.path().join("data");
    let snapshot = |tier: &str| minimax_tier_snapshot(&data_dir, tier);
    for tier in ["q4", "bf16"] {
        for partition in ["transformer", "transformer_ref"] {
            seed_minimax_partition(&snapshot(tier), tier, partition, &MINIMAX_SHARDS);
        }
    }
    // Each card's bf16 primary as this host registers it (off macOS `minimax_h3`'s is upstream
    // `transformer/`, not the rehost partition above).
    for id in ["minimax_h3", "minimax_h3_ref"] {
        seed_registered_minimax_primary(&data_dir, id, "bf16");
    }
    seed_minimax_shared_floor(&data_dir);
    seed_minimax_packed_text_encoder(&data_dir, "q4");
    let encoder = data_dir.join(
        "cache/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/939557dc/text_encoder",
    );
    std::fs::remove_dir_all(&encoder).unwrap();
    for repaired in [false, true] {
        if repaired {
            seed_minimax_shared_floor(&data_dir);
        }
        // A fresh catalog scan after the filesystem changes, without reusing its short-lived cache.
        let app = create_app(test_settings(&temp_dir)).unwrap();
        let (status, models) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        for id in ["minimax_h3", "minimax_h3_ref"] {
            let model = models
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["id"] == id)
                .unwrap();
            assert_eq!(model["installState"], "installed", "q4 remains usable");
            assert_eq!(model["repairAvailable"], !repaired, "{id}: {model}");
            let tiers = model["variants"].as_array().unwrap();
            let tier = |name: &str| tiers.iter().find(|t| t["variant"] == name).unwrap();
            assert_eq!(tier("q4")["installed"], true);
            assert_eq!(tier("q8")["cacheState"], "missing", "never downloaded");
            assert_eq!(tier("bf16")["installed"], repaired);
            assert_eq!(
                tier("bf16")["cacheState"],
                if repaired { "complete" } else { "incomplete" }
            );
            if !repaired {
                // The registered encoder row names its documents (macOS) or its directory (CUDA).
                let encoder = registered_minimax_bf16_encoder();
                let required = encoder["files"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(Value::as_str)
                    .filter(|path| {
                        path.ends_with("/*")
                            || [
                                "text_encoder/config.json",
                                "text_encoder/model.safetensors.index.json",
                            ]
                            .contains(path)
                    })
                    .collect::<Vec<_>>();
                assert!(!required.is_empty(), "{encoder}");
                for path in required {
                    let missing = json!(format!("MiniMaxAI/MiniMax-H3/{path}"));
                    assert!(tier("bf16")["missingRequiredFiles"]
                        .as_array()
                        .unwrap()
                        .contains(&missing));
                    assert!(model["missingRequiredFiles"]
                        .as_array()
                        .unwrap()
                        .contains(&missing));
                }
            }
        }
        if !repaired {
            let (status, primary) = request(
                app.clone(),
                "POST",
                "/api/v1/models/minimax_h3/download",
                json!({"variant": "bf16", "licenseAcknowledged": true}),
            )
            .await;
            assert_eq!(status, StatusCode::CREATED, "{primary}");
            let registered_primary = registered_minimax_primary("minimax_h3", "bf16");
            assert_eq!(primary["payload"]["repo"], registered_primary["repo"]);
            assert_eq!(primary["payload"]["files"], registered_primary["files"]);
            let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
            let downloads = jobs.as_array().unwrap();
            // The primary plus every co-requisite this host's registered row declares for bf16:
            // the encoder, the four shared components, the soft Veda predictor (see the tier test
            // above) and, where that host's row co-requires it, the sibling partition.
            let co_requisites =
                sceneworks_core::model_artifacts::artifact_selection::model_co_requisite_downloads_for_variant(
                    &registered_entry_for_api_host("minimax_h3"),
                    Some("bf16"),
                );
            assert_eq!(downloads.len(), 1 + co_requisites.len(), "{downloads:#?}");
            assert!(downloads.iter().any(|job| job["payload"]["files"]
                .to_string()
                .contains("veda_8nfe_600step_preview")));
            // The bf16 encoder row is the REGISTERED row's (the compiled registry, not the
            // config-dir fixture, owns minimax_h3's downloads).
            let registered_te = registered_minimax_bf16_encoder();
            assert!(
                downloads
                    .iter()
                    .any(|job| job["payload"]["repo"] == "MiniMaxAI/MiniMax-H3"
                        && job["payload"]["revision"] == registered_te["revision"]
                        && job["payload"]["files"] == registered_te["files"]),
                "{downloads:#?}"
            );
            assert!(downloads.iter().all(|job| {
                let files = job["payload"]["files"].to_string();
                !files.contains("q4/") && !files.contains("q8/")
            }));
        }
    }
}

#[tokio::test]
async fn minimax_h3_is_not_installed_without_its_shared_component_floor() {
    // A co-requisite is a WEIGHTS FLOOR, not an optional extra: the Qwen3-VL-32B text encoder and both
    // VAEs are dense in every tier and must be present before any render, whatever tier is installed.
    // A tier fetch that landed the DiT alone would otherwise advertise a model that cannot run.
    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        minimax_h3_manifest(),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);

    let data_dir = temp_dir.path().join("data");
    let snapshot = |tier: &str| minimax_tier_snapshot(&data_dir, tier);
    seed_minimax_partition(&snapshot("q4"), "q4", "transformer", &MINIMAX_SHARDS);
    // The floor is seeded, then the audio VAE is taken back out — one MISSING component of three.
    seed_minimax_shared_floor(&data_dir);
    std::fs::remove_dir_all(
        data_dir.join(
            "cache/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/939557dc/audio_vae",
        ),
    )
    .expect("audio vae removes");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let base = models
        .as_array()
        .expect("models array")
        .iter()
        .find(|model| model["id"] == "minimax_h3")
        .expect("minimax_h3 present")
        .clone();

    // The q4 primary landed, but the tier needs its required companions before it can load.
    let q4 = base["variants"]
        .as_array()
        .expect("variants array")
        .iter()
        .find(|variant| variant["variant"] == "q4")
        .expect("q4 present")
        .clone();
    assert_eq!(
        q4["installState"], "missing",
        "a primary alone does not make a usable tier"
    );
    assert_eq!(q4["cacheState"], "incomplete");
    // …yet the entry is not installed, and names the component repo it is still waiting on.
    assert_eq!(base["installState"], "missing");
    assert_eq!(base["repairAvailable"], true);
    assert!(
        base["missingRequiredFiles"]
            .as_array()
            .expect("missing files array")
            .iter()
            .any(|file| file
                .as_str()
                .is_some_and(|file| file.starts_with("MiniMaxAI/MiniMax-H3"))),
        "the missing co-requisite must be named: {:?}",
        base["missingRequiredFiles"]
    );
}

#[tokio::test]
async fn deleting_one_minimax_h3_entry_keeps_the_sibling_entrys_partitions() {
    // sc-19078 — the shared-repo trap. Both entries live in ONE repo cache dir, and a whole-model
    // delete resolves that dir, so the blanket `remove_dir_all` took `transformer_ref/` (a different
    // checkpoint, up to 66.3 GB per tier) with it.
    //
    // sc-19573 gave this test a SECOND job. Once each entry co-requires the other's partition from
    // the same repo, `model_repo_file_scopes` / `other_entries_repo_file_scopes` would — if they
    // counted co-requisite rows — have each entry claiming and retaining the whole repo, so
    // `selected && !retained` never held and the delete reclaimed NOTHING. This test is the guard on
    // that filter: it fails with a 400 ("read-only unless local files are installed") the moment
    // either helper stops excluding co-requisites.
    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        minimax_h3_manifest(),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);

    let data_dir = temp_dir.path().join("data");
    let snapshot = |tier: &str| minimax_tier_snapshot(&data_dir, tier);
    // Both entries installed: `minimax_h3` at q4 + bf16 (each at the primary this host registers),
    // `minimax_h3_ref` at q4.
    let deleted_partitions =
        ["q4", "bf16"].map(|tier| seed_registered_minimax_primary(&data_dir, "minimax_h3", tier));
    seed_minimax_partition(&snapshot("q4"), "q4", "transformer_ref", &MINIMAX_SHARDS);
    seed_minimax_shared_floor(&data_dir);
    seed_minimax_packed_text_encoder(&data_dir, "q4");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    // permanent=true keeps the assertions deterministic (the OS-trash path depends on the host).
    let (status, deleted) = request(
        app.clone(),
        "DELETE",
        "/api/v1/models/minimax_h3?permanent=true",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "delete body: {deleted}");
    assert_eq!(deleted["removedLocalArtifacts"], true);
    // A built-in entry stays catalogued; only its files go.
    assert_eq!(deleted["removedManifestEntry"], false);

    // The deleted entry's partitions are gone from EVERY tier…
    for partition in &deleted_partitions {
        assert!(!partition.exists(), "{} removed", partition.display());
    }
    // …the sibling's partition survives, file for file…
    let sibling = snapshot("q4").join("q4/transformer_ref");
    assert!(sibling.join("config.json").is_file());
    for shard in MINIMAX_SHARDS {
        assert!(sibling.join(shard).is_file(), "{shard} retained");
    }
    // …and the shared component floor is untouched (it is a co-requisite of BOTH entries).
    assert!(data_dir
        .join("cache/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/939557dc/vae/config.json")
        .is_file());

    // The catalog agrees: the reference entry still reads installed at q4, the deleted one does not.
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let state_of = |id: &str| {
        models
            .as_array()
            .expect("models array")
            .iter()
            .find(|model| model["id"] == id)
            .unwrap_or_else(|| panic!("{id} present"))["installState"]
            .clone()
    };
    assert_eq!(state_of("minimax_h3"), "missing");
    // ⚠️ AMENDED BY sc-19573. The sibling's own FILES survive — that is this test's subject and is
    // asserted above, file for file. Its catalog verdict does NOT, and must not: the engine opens
    // both partitions on every load, so deleting `minimax_h3` really does take `minimax_h3_ref` out
    // of service, and the pair is now declared that way (`transformer/` is a per-tier co-requisite of
    // the reference entry). Reporting it `installed` here would be the exact green-badge-over-an-
    // unloadable-install shape sc-19573 was filed for. `repairAvailable` is what re-fetches the half
    // that went with the delete.
    assert_eq!(state_of("minimax_h3_ref"), "missing");
    let reference = models
        .as_array()
        .expect("models array")
        .iter()
        .find(|model| model["id"] == "minimax_h3_ref")
        .expect("minimax_h3_ref present")
        .clone();
    assert_eq!(
        reference["repairAvailable"], true,
        "the user must be offered the re-fetch rather than a dead entry: {reference}"
    );
}

#[tokio::test]
async fn deleting_a_model_keeps_a_sibling_that_names_the_identical_primary_files() {
    // sc-19573 review — the flux_dev ↔ pulid_flux_dev shape, and the regression guard on the
    // co-requisite subtraction added for MiniMax-H3.
    //
    // Six catalog groups pair TWO entries on ONE repo with the IDENTICAL primary `files`:
    // flux_dev/pulid_flux_dev, z_image_turbo/z_image_edit, bernini/bernini_image,
    // realvisxl/instantid_realvisxl, qwen_image_edit_2511/_lightning, ideogram_4/ideogram_4_turbo
    // (plus the anima_* trio, which shares a text encoder and VAE the same way). Both entries in a
    // pair are `coRequisite: false` PRIMARIES — they really do load the same checkpoint.
    //
    // Subtracting the deleted entry's own scopes from the UNION of the sibling's scopes empties the
    // retained set for every one of them, and `remove_tier_artifacts`'s `selected && !retained` then
    // unlinks the snapshot entries AND the blobs with `permanent=true`. That is the sc-19078 data
    // loss, re-introduced: `DELETE /models/flux_dev` destroying an installed `pulid_flux_dev`.
    //
    // The subtraction must therefore apply to the sibling's CO-REQUISITE scopes only. This test
    // fails — every `q4/*` assertion below goes red, the files having been unlinked — against a
    // `sibling_files.retain(|file| !own_files.contains(file))` over the whole sibling set.
    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    // Verbatim from the shipped `builtin.models.jsonc`: identical `files` on both entries, no
    // co-requisite rows anywhere. NOTHING here may be subtracted.
    let tiers = r#"[
        { "provider": "huggingface", "repo": "SceneWorks/flux1-dev-mlx", "variant": "q4", "default": true, "files": ["q4/*"] },
        { "provider": "huggingface", "repo": "SceneWorks/flux1-dev-mlx", "variant": "q8", "files": ["q8/*"] },
        { "provider": "huggingface", "repo": "SceneWorks/flux1-dev-mlx", "variant": "bf16", "files": ["bf16/*"] }
    ]"#;
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        format!(
            r#"{{
              "schemaVersion": 1,
              "models": [
                {{ "id": "flux_dev", "name": "FLUX.1 dev", "type": "image", "family": "flux", "downloads": {tiers} }},
                {{ "id": "pulid_flux_dev", "name": "PuLID FLUX.1 dev", "type": "image", "family": "flux", "downloads": {tiers} }}
              ]
            }}"#
        ),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);

    let data_dir = temp_dir.path().join("data");
    // Both ids are registered, so their rows come from the compiled registry for THIS host: the
    // q4 tier is the MLX re-host on macOS and its Candle-native GGML twin off-Mac (SW-7285).
    let q4_repo = registered_entry_for_api_host("flux_dev")["downloads"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["variant"] == "q4")
        .and_then(|row| row["repo"].as_str())
        .expect("flux_dev q4 row")
        .replace('/', "--");
    let snapshot = data_dir.join(format!(
        "cache/huggingface/hub/models--{q4_repo}/snapshots/a1b2c3d4"
    ));
    // One installed tier, shared by both entries — the single copy on disk that BOTH rows name.
    let q4 = snapshot.join("q4");
    std::fs::create_dir_all(&q4).expect("tier dir creates");
    std::fs::write(q4.join("config.json"), "{}").expect("config writes");
    std::fs::write(q4.join("flux1-dev.safetensors"), b"weights").expect("weights write");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, deleted) = request(
        app.clone(),
        "DELETE",
        "/api/v1/models/flux_dev?permanent=true",
        Value::Null,
    )
    .await;

    // 🔴 THE GUARD. `pulid_flux_dev` names `q4/*` as its OWN primary download. Those bytes ARE the
    // sibling's install — one copy on disk, claimed by both rows — and a delete of the other entry
    // must not touch them. Asserted before the status so a regression reports the data loss, not the
    // status code.
    assert!(
        q4.join("flux1-dev.safetensors").is_file(),
        "the sibling's weights must survive `DELETE /models/flux_dev`: {deleted}"
    );
    assert!(
        q4.join("config.json").is_file(),
        "the sibling's config must survive too: {deleted}"
    );

    // Nothing is exclusively `flux_dev`'s, so the delete honestly reclaims nothing and the existing
    // built-in gate refuses rather than destroying a shared install. Asserted by MESSAGE, not a bare
    // status: this is the only 400 the handler can return on this path.
    assert_eq!(status, StatusCode::BAD_REQUEST, "delete body: {deleted}");
    assert_eq!(
        deleted["detail"],
        "Built-in model catalog entries are read-only unless local files are installed",
        "delete body: {deleted}"
    );

    // …and the catalog still reports the sibling installed, because it genuinely is.
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let sibling = models
        .as_array()
        .expect("models array")
        .iter()
        .find(|model| model["id"] == "pulid_flux_dev")
        .expect("pulid_flux_dev present")
        .clone();
    assert_eq!(
        sibling["installState"], "installed",
        "the sibling is untouched and must still read installed: {sibling}"
    );
}

#[tokio::test]
async fn quant_matrix_empty_cache_skeleton_reads_missing_not_incomplete() {
    // sc-9909: a tier that isn't published upstream resolves ZERO files, leaving an empty HF cache
    // skeleton (bare blobs/, no snapshots) PLUS a stale repo-level completion marker. That must read
    // as a clean not-installed model — NOT a false "installed" (from the marker) and NOT the confusing
    // "Cached files are incomplete: snapshots/<revision>" repair banner.
    let _env = isolate_hf_cache(); // resolve the HF cache under the tempdir, never a dev's real cache (sc-13835)
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "models": [{
                "id": "sdxl",
                "name": "SDXL",
                "type": "image",
                "family": "sdxl",
                "downloads": [
                  { "provider": "huggingface", "repo": "SceneWorks/sdxl-base-mlx", "variant": "q4", "default": true, "files": ["q4/*"] },
                  { "provider": "huggingface", "repo": "SceneWorks/sdxl-base-mlx", "variant": "q8", "files": ["q8/*"] },
                  { "provider": "huggingface", "repo": "SceneWorks/sdxl-base-mlx", "variant": "bf16", "files": ["bf16/*"] }
                ]
              }]
            }
            "#,
    )
    .expect("builtin models writes");
    for file in [
        "user.models.jsonc",
        "builtin.loras.jsonc",
        "user.loras.jsonc",
        "builtin.recipe-presets.jsonc",
        "user.recipe-presets.jsonc",
    ] {
        let key = if file.contains("preset") {
            "presets"
        } else if file.contains("lora") {
            "loras"
        } else {
            "models"
        };
        std::fs::write(
            config_dir.join(file),
            format!(r#"{{ "schemaVersion": 1, "{key}": [] }}"#),
        )
        .expect("empty manifest writes");
    }
    // Empty HF cache skeleton: the repo dir exists (bare blobs/) but has NO snapshot revision.
    let repo_root = temp_dir
        .path()
        .join("data/cache/huggingface/hub/models--SceneWorks--sdxl-base-mlx");
    std::fs::create_dir_all(repo_root.join("blobs")).expect("blobs dir creates");
    // ...plus a stale repo-level completion marker in the app-managed dir.
    let managed = temp_dir
        .path()
        .join("data/models/SceneWorks__sdxl-base-mlx");
    std::fs::create_dir_all(&managed).expect("managed dir creates");
    std::fs::write(
        managed.join(".sceneworks-download-complete.json"),
        r#"{ "repo": "SceneWorks/sdxl-base-mlx" }"#,
    )
    .expect("marker writes");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(models[0]["id"], "sdxl");
    // Clean not-installed — no phantom "installed" from the marker, no incomplete/repair banner.
    assert_eq!(models[0]["installState"], "missing");
    assert_eq!(models[0]["cacheState"], "missing");
    assert_eq!(models[0]["repairAvailable"], false);
    for variant in models[0]["variants"].as_array().expect("variants array") {
        assert_eq!(
            variant["installState"], "missing",
            "{} installState",
            variant["variant"]
        );
        assert_eq!(
            variant["cacheState"], "missing",
            "{} cacheState",
            variant["variant"]
        );
    }
}

#[tokio::test]
async fn downloadable_model_catalog_accepts_weightless_component_with_nonstandard_config_name() {
    // Hardening: completeness for weightless auxiliary components is keyed on
    // "the directory exists and holds a file", not a hard-coded config filename.
    // A processor that ships an unexpected config name must still read complete,
    // so future class variants can't re-trigger a permanent false "incomplete".
    let _env = isolate_hf_cache(); // resolve the HF cache under the tempdir, never a dev's real cache (sc-13835)
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    single_model_manifest(
        &temp_dir.path().join("config/manifests"),
        "weightless_model",
        "owner/weightless",
    );
    let cache_dir = temp_dir
        .path()
        .join("data/cache/huggingface/hub/models--owner--weightless/snapshots/abc123");
    std::fs::create_dir_all(&cache_dir).expect("hf cache creates");
    std::fs::write(
        cache_dir.join("model_index.json"),
        r#"{
          "_class_name": "SomePipeline",
          "processor": ["transformers", "SomeFutureProcessor"],
          "text_encoder": ["transformers", "T5EncoderModel"],
          "transformer": ["diffusers", "SomeTransformer2DModel"],
          "vae": ["diffusers", "AutoencoderKL"]
        }"#,
    )
    .expect("model index writes");
    write_complete_weight_bearing_components(&cache_dir);
    // processor dir exists with a config whose name we do NOT special-case.
    let processor_dir = cache_dir.join("processor");
    std::fs::create_dir_all(&processor_dir).expect("processor dir creates");
    std::fs::write(processor_dir.join("processor_config.json"), "{}").expect("processor config");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(models[0]["cacheState"], "complete");
    assert_eq!(models[0]["repairAvailable"], false);
    assert_eq!(models[0]["missingRequiredFiles"], json!([]));
}

#[tokio::test]
async fn downloadable_model_catalog_flags_empty_weightless_component_dir() {
    // The hardening must not silently pass everything: a genuinely absent/empty
    // weightless component directory still reports incomplete (partial download).
    let _env = isolate_hf_cache(); // resolve the HF cache under the tempdir, never a dev's real cache (sc-13835)
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    single_model_manifest(
        &temp_dir.path().join("config/manifests"),
        "partial_model",
        "owner/partial",
    );
    let cache_dir = temp_dir
        .path()
        .join("data/cache/huggingface/hub/models--owner--partial/snapshots/abc123");
    std::fs::create_dir_all(&cache_dir).expect("hf cache creates");
    std::fs::write(
        cache_dir.join("model_index.json"),
        r#"{
          "_class_name": "SomePipeline",
          "tokenizer": ["transformers", "T5Tokenizer"],
          "text_encoder": ["transformers", "T5EncoderModel"],
          "transformer": ["diffusers", "SomeTransformer2DModel"],
          "vae": ["diffusers", "AutoencoderKL"]
        }"#,
    )
    .expect("model index writes");
    write_complete_weight_bearing_components(&cache_dir);
    // tokenizer dir is created but left EMPTY (partial download).
    std::fs::create_dir_all(cache_dir.join("tokenizer")).expect("empty tokenizer dir");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(models[0]["cacheState"], "incomplete");
    assert_eq!(models[0]["repairAvailable"], true);
    assert_eq!(
        models[0]["missingRequiredFiles"],
        json!(["tokenizer/<config>"])
    );
}

#[tokio::test]
async fn model_download_job_forwards_catalog_family_for_worker_reconciliation() {
    // sc-1663: the download job must carry the catalog-declared family so the
    // worker can re-verify the downloaded weights match it (parity with import).
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "models": [{
                "id": "base_model",
                "name": "Base Model",
                "type": "image",
                "family": "z-image",
                "downloads": [{ "provider": "huggingface", "repo": "owner/model" }]
              }]
            }
            "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("builtin loras writes");
    std::fs::write(
        config_dir.join("user.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("user loras writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("builtin presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user presets writes");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, job) = request(
        app,
        "POST",
        "/api/v1/models/base_model/download",
        json!({ "requestedGpu": "auto" }),
    )
    .await;

    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(job["type"], "model_download");
    assert_eq!(job["payload"]["modelId"], "base_model");
    assert_eq!(job["payload"]["family"], "z-image");
}

#[test]
fn model_download_and_co_requisite_helpers_partition_downloads() {
    // sc-9696: a co-requisite (fetch-all dependency) must never be chosen as the primary/tier
    // download, and must be enumerable separately for the download job + install-state gating.
    let model = json!({
        "id": "pid_qwenimage",
        "downloads": [
            { "provider": "huggingface", "repo": "SceneWorks/pid-qwenimage" },
            { "provider": "huggingface", "repo": "SceneWorks/gemma-2-2b-it", "coRequisite": true }
        ]
    });
    assert_eq!(
        crate::model_download(&model).expect("primary resolves")["repo"],
        "SceneWorks/pid-qwenimage"
    );
    let co_requisites = crate::model_co_requisite_downloads(&model);
    assert_eq!(co_requisites.len(), 1);
    assert_eq!(co_requisites[0]["repo"], "SceneWorks/gemma-2-2b-it");

    // Ordering-independent: a co-requisite listed FIRST still never wins the primary slot.
    let reordered = json!({
        "id": "pid_qwenimage",
        "downloads": [
            { "provider": "huggingface", "repo": "SceneWorks/gemma-2-2b-it", "coRequisite": true },
            { "provider": "huggingface", "repo": "SceneWorks/pid-qwenimage" }
        ]
    });
    assert_eq!(
        crate::model_download(&reordered).expect("primary resolves")["repo"],
        "SceneWorks/pid-qwenimage"
    );
}

#[tokio::test]
async fn model_download_job_enqueues_co_requisite_dependencies() {
    // sc-9696: installing a model with a co-requisite download (e.g. the PiD decoder's shared
    // gemma-2-2b-it caption encoder) must queue a SECOND download job for the dependency — else it
    // is never fetched and the feature silently no-ops (PiD → native VAE). The co-requisite job
    // must NOT carry the model's family (it is a different artifact than the primary checkpoint).
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "models": [{
                "id": "pid_qwenimage",
                "name": "PiD Decoder",
                "type": "utility",
                "family": "pid",
                "downloads": [
                  { "provider": "huggingface", "repo": "SceneWorks/pid-qwenimage" },
                  { "provider": "huggingface", "repo": "SceneWorks/gemma-2-2b-it", "coRequisite": true }
                ]
              }]
            }
            "#,
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, primary) = request(
        app.clone(),
        "POST",
        "/api/v1/models/pid_qwenimage/download",
        json!({ "requestedGpu": "auto" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    // The returned job is the primary (its id is what the download UI tracks).
    assert_eq!(primary["payload"]["repo"], "SceneWorks/pid-qwenimage");
    assert_eq!(primary["payload"]["family"], "pid");

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    let download_jobs = jobs
        .as_array()
        .expect("jobs is an array")
        .iter()
        .filter(|job| job["type"] == "model_download")
        .collect::<Vec<_>>();
    assert_eq!(
        download_jobs.len(),
        2,
        "the primary and its one co-requisite must each get a download job"
    );
    let co_requisite = download_jobs
        .iter()
        .find(|job| job["payload"]["repo"] == "SceneWorks/gemma-2-2b-it")
        .expect("a co-requisite download job is enqueued");
    assert!(
        co_requisite["payload"].get("family").is_none_or(Value::is_null),
        "a co-requisite job must not carry the model family (different artifact than the checkpoint)"
    );
}

#[tokio::test]
async fn sdxl_openpose_is_one_shared_soft_component_installed_with_each_backbone() {
    const CONTROL_REPO: &str = "xinsir/controlnet-openpose-sdxl-1.0";
    const CONTROL_REVISION: &str = "23f966cd5cfdd3f7729c903e243d87152162d2b7";
    const CONTROL_FILE: &str = "diffusion_pytorch_model.safetensors";

    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        include_str!("../../../../config/manifests/builtin.models.jsonc"),
    )
    .expect("shipped model manifest writes");
    write_empty_sibling_manifests(&config_dir);

    let data_dir = temp_dir.path().join("data");
    let stage = |repo: &str, revision: &str, file: &str| {
        let path = huggingface_repo_cache_path(&data_dir, repo)
            .expect("HF cache path")
            .join("snapshots")
            .join(revision)
            .join(file);
        std::fs::create_dir_all(path.parent().expect("snapshot parent"))
            .expect("snapshot dirs create");
        std::fs::write(path, b"installed fixture").expect("snapshot file writes");
    };
    // One complete SDXL q4 base plus every hard Candle component. The optional OpenPose snapshot is
    // deliberately absent: ordinary generation must remain installed while Model Manager offers it.
    stage(
        "SceneWorks/sdxl-base-mlx",
        "36699bb8a6353e61c920e3bf19f0e6f8e4151c55",
        "q4/model.safetensors",
    );
    for (repo, revision, file) in [
        (
            "openai/clip-vit-large-patch14",
            "32bd64288804d66eefd0ccbe215aa642df71cc41",
            "tokenizer.json",
        ),
        (
            "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k",
            "743c27bd53dfe508a0ade0f50698f99b39d03bec",
            "tokenizer.json",
        ),
        (
            "madebyollin/sdxl-vae-fp16-fix",
            "207b116dae70ace3637169f1ddd2434b91b3a8cd",
            "diffusion_pytorch_model.safetensors",
        ),
    ] {
        stage(repo, revision, file);
    }

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        models
            .as_array()
            .expect("model array")
            .iter()
            .all(|model| model["id"] != "controlnet_openpose_sdxl"),
        "the optional checkpoint must not appear as a fake runnable utility model"
    );
    let sdxl = models
        .as_array()
        .expect("model array")
        .iter()
        .find(|model| model["id"] == "sdxl")
        .expect("SDXL catalog row");
    assert_eq!(sdxl["installState"], "installed");
    assert_eq!(sdxl["cacheState"], "complete");
    assert_eq!(sdxl["repairAvailable"], false);
    assert_eq!(
        sdxl["updateAvailable"], true,
        "a missing soft OpenPose component is an install/update affordance, not a base-model outage"
    );

    let (status, primary) = request(
        app.clone(),
        "POST",
        "/api/v1/models/sdxl/download",
        json!({ "requestedGpu": "auto", "variant": "q4" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(primary["payload"]["repo"], "SceneWorks/sdxl-base-mlx");

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    let control_jobs = jobs
        .as_array()
        .expect("jobs array")
        .iter()
        .filter(|job| job["type"] == "model_download")
        .filter(|job| job["payload"]["repo"] == CONTROL_REPO)
        .collect::<Vec<_>>();
    assert_eq!(
        control_jobs.len(),
        1,
        "one backbone install enqueues the shared OpenPose artifact exactly once"
    );
    let control = control_jobs[0];
    assert_eq!(control["payload"]["revision"], CONTROL_REVISION);
    assert_eq!(control["payload"]["files"], json!([CONTROL_FILE]));
    assert!(
        control["payload"].get("family").is_none_or(Value::is_null),
        "a shared conditioning component is not reconciled as the SDXL base family"
    );
}

#[tokio::test]
async fn mmaudio_repo_rename_keeps_legacy_install_ready_and_skips_duplicate_clip_download() {
    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let rename = sceneworks_core::hf_repo_renames::MMAUDIO_DFN5B_CLIP_RENAME;
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        format!(
            r#"{{
              "schemaVersion": 1,
              "models": [{{
                "id": "mmaudio_rename_fixture",
                "name": "MMAudio rename fixture",
                "type": "audio",
                "family": "mmaudio",
                "downloads": [
                  {{ "provider": "huggingface", "repo": "owner/mmaudio", "files": ["weights.bin"] }},
                  {{ "provider": "huggingface", "repo": "{}", "revision": "{}", "files": ["{}"], "coRequisite": true, "componentId": "clip" }}
                ]
              }}]
            }}"#,
            rename.current_repo, rename.revision, rename.files[0]
        ),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);
    let data_dir = temp_dir.path().join("data");

    for (repo, revision, file) in [
        ("owner/mmaudio", "primary-revision", "weights.bin"),
        (rename.legacy_repo, rename.revision, rename.files[0]),
    ] {
        let path = huggingface_repo_cache_path(&data_dir, repo)
            .unwrap()
            .join("snapshots")
            .join(revision)
            .join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"existing cached weights").unwrap();
    }

    // Mutation: the corrected cache namespace may be poisoned or unwritable even though the exact
    // immutable legacy snapshot remains valid. Catalog readiness must be based on the confined
    // legacy source the worker can load directly, and serving the catalog must never traverse or
    // populate this unsafe destination.
    #[cfg(unix)]
    let poisoned_canonical_destination = {
        use std::os::unix::fs::symlink;

        let current_repo = huggingface_repo_cache_path(&data_dir, rename.current_repo).unwrap();
        std::fs::create_dir_all(&current_repo).unwrap();
        let outside = temp_dir.path().join("outside-canonical-snapshots");
        std::fs::create_dir_all(&outside).unwrap();
        symlink(&outside, current_repo.join("snapshots")).unwrap();
        outside
    };

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let model = models
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == "mmaudio_rename_fixture")
        .expect("fixture model is cataloged");
    assert_eq!(model["installState"], "installed");
    assert_eq!(model["repairAvailable"], false);

    let (status, primary) = request(
        app.clone(),
        "POST",
        "/api/v1/models/mmaudio_rename_fixture/download",
        json!({ "requestedGpu": "auto" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(primary["payload"]["repo"], "owner/mmaudio");

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    let download_jobs = jobs
        .as_array()
        .unwrap()
        .iter()
        .filter(|job| job["type"] == "model_download")
        .collect::<Vec<_>>();
    assert_eq!(
        download_jobs.len(),
        1,
        "the exact legacy CLIP cache suppresses a duplicate fetch"
    );
    assert!(download_jobs
        .iter()
        .all(|job| job["payload"]["repo"] != rename.current_repo));
    #[cfg(unix)]
    assert!(
        !poisoned_canonical_destination.join(rename.revision).exists(),
        "catalog readiness and duplicate suppression must not write through the poisoned destination"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn mmaudio_repo_rename_does_not_suppress_repair_for_an_escaping_legacy_symlink() {
    use std::os::unix::fs::symlink;

    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let rename = sceneworks_core::hf_repo_renames::MMAUDIO_DFN5B_CLIP_RENAME;
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        format!(
            r#"{{
              "schemaVersion": 1,
              "models": [{{
                "id": "mmaudio_rename_escape_fixture",
                "name": "MMAudio rename escape fixture",
                "type": "audio",
                "family": "mmaudio",
                "downloads": [
                  {{ "provider": "huggingface", "repo": "owner/mmaudio", "files": ["weights.bin"] }},
                  {{ "provider": "huggingface", "repo": "{}", "revision": "{}", "files": ["{}"], "coRequisite": true, "componentId": "clip" }}
                ]
              }}]
            }}"#,
            rename.current_repo, rename.revision, rename.files[0]
        ),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);
    let data_dir = temp_dir.path().join("data");

    let primary = huggingface_repo_cache_path(&data_dir, "owner/mmaudio")
        .unwrap()
        .join("snapshots")
        .join("primary-revision")
        .join("weights.bin");
    std::fs::create_dir_all(primary.parent().unwrap()).unwrap();
    std::fs::write(primary, b"existing primary weights").unwrap();

    let legacy = huggingface_repo_cache_path(&data_dir, rename.legacy_repo)
        .unwrap()
        .join("snapshots")
        .join(rename.revision)
        .join(rename.files[0]);
    std::fs::create_dir_all(legacy.parent().unwrap()).unwrap();
    let outside = temp_dir.path().join("outside-clip.bin");
    std::fs::write(&outside, b"not cache owned").unwrap();
    symlink(&outside, &legacy).unwrap();

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, models) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let model = models
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == "mmaudio_rename_escape_fixture")
        .expect("fixture model is cataloged");
    assert_ne!(
        model["installState"], "installed",
        "an escaping legacy file cannot satisfy install readiness"
    );
    assert_eq!(model["repairAvailable"], true);

    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/models/mmaudio_rename_escape_fixture/download",
        json!({ "requestedGpu": "auto" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    let download_jobs = jobs
        .as_array()
        .unwrap()
        .iter()
        .filter(|job| job["type"] == "model_download")
        .collect::<Vec<_>>();
    assert!(
        download_jobs
            .iter()
            .any(|job| job["payload"]["repo"] == rename.current_repo),
        "the unusable legacy alias must not suppress the canonical repair download"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn mmaudio_repo_rename_requires_the_exact_confined_current_snapshot() {
    use std::os::unix::fs::symlink;

    async fn assert_repair_download(
        mode: &str,
        stage_current: impl FnOnce(&std::path::Path, &str),
    ) {
        let _env = isolate_hf_cache();
        std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let config_dir = temp_dir.path().join("config/manifests");
        std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
        let rename = sceneworks_core::hf_repo_renames::MMAUDIO_DFN5B_CLIP_RENAME;
        let model_id = format!("mmaudio_current_{mode}_fixture");
        std::fs::write(
            config_dir.join("builtin.models.jsonc"),
            format!(
                r#"{{
                  "schemaVersion": 1,
                  "models": [{{
                    "id": "{model_id}",
                    "name": "MMAudio current cache fixture",
                    "type": "audio",
                    "family": "mmaudio",
                    "downloads": [
                      {{ "provider": "huggingface", "repo": "owner/mmaudio", "files": ["weights.bin"] }},
                      {{ "provider": "huggingface", "repo": "{}", "revision": "{}", "files": ["{}"], "coRequisite": true, "componentId": "clip" }}
                    ]
                  }}]
                }}"#,
                rename.current_repo, rename.revision, rename.files[0]
            ),
        )
        .expect("builtin models writes");
        write_empty_sibling_manifests(&config_dir);
        let data_dir = temp_dir.path().join("data");
        let primary = huggingface_repo_cache_path(&data_dir, "owner/mmaudio")
            .unwrap()
            .join("snapshots/primary-revision/weights.bin");
        std::fs::create_dir_all(primary.parent().unwrap()).unwrap();
        std::fs::write(primary, b"primary").unwrap();
        let current_root = huggingface_repo_cache_path(&data_dir, rename.current_repo).unwrap();
        stage_current(&current_root, rename.files[0]);

        let app = create_app(test_settings(&temp_dir)).expect("app creates");
        let (status, models) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        let model = models
            .as_array()
            .unwrap()
            .iter()
            .find(|model| model["id"] == model_id)
            .expect("fixture model is cataloged");
        assert_ne!(model["installState"], "installed", "{mode}");
        assert_eq!(model["repairAvailable"], true, "{mode}");
        let (status, _) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/models/{model_id}/download"),
            json!({ "requestedGpu": "auto" }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
        assert!(jobs
            .as_array()
            .unwrap()
            .iter()
            .any(|job| job["type"] == "model_download"
                && job["payload"]["repo"] == rename.current_repo));
    }

    let rename = sceneworks_core::hf_repo_renames::MMAUDIO_DFN5B_CLIP_RENAME;
    assert_repair_download("wrong_revision", |root, file| {
        let path = root.join("snapshots/wrong-revision").join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"wrong revision").unwrap();
    })
    .await;
    assert_repair_download("escaping_symlink", |root, file| {
        let path = root.join("snapshots").join(rename.revision).join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let outside = root.parent().unwrap().join("outside-current.bin");
        std::fs::write(&outside, b"outside").unwrap();
        symlink(outside, path).unwrap();
    })
    .await;
}

#[tokio::test]
async fn model_download_job_forwards_pinned_revision_for_co_requisite() {
    let _env = isolate_hf_cache();
    // chatterbox_tts is registered and its compiled row pins its primary download, so the 'primary
    // declares no revision' half cannot be authored for it. The planner rule is model-agnostic, so
    // the same row shape is authored under an unregistered id.
    // sc-13541: a co-requisite whose weight the runtime resolves via a pinned-SHA `hf_get_pinned`
    // (chatterbox_tts's ve/perth) must have its `revision` forwarded to the download job, so the worker
    // fetches that exact commit into `snapshots/<sha>/` — where the resolver reads offline. The planner
    // historically dropped `revision` and the worker defaulted to `main`, which would populate the wrong
    // snapshot. The primary download declares NO revision and must keep the `main` default (no
    // `revision` key), so this change is additive and can't perturb the other seeded models.
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "models": [{
                "id": "pinned_corequisite_fixture",
                "name": "Chatterbox",
                "type": "audio",
                "family": "chatterbox",
                "downloads": [
                  { "provider": "huggingface", "repo": "ResembleAI/chatterbox", "files": ["t3_cfg.safetensors"] },
                  { "provider": "huggingface", "repo": "ResembleAI/chatterbox", "revision": "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18", "coRequisite": true, "files": ["ve.safetensors"] },
                  { "provider": "huggingface", "repo": "SceneWorks/perth-implicit", "revision": "80b60f9caead09b8d3b512bda0b24038f28c08ec", "coRequisite": true, "files": ["perth_implicit.safetensors"] }
                ]
              }]
            }
            "#,
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, primary) = request(
        app.clone(),
        "POST",
        "/api/v1/models/pinned_corequisite_fixture/download",
        json!({ "requestedGpu": "auto" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    // The primary download stays on main: no `revision` key is forwarded.
    assert_eq!(primary["payload"]["repo"], "ResembleAI/chatterbox");
    assert!(
        primary["payload"]
            .get("revision")
            .is_none_or(Value::is_null),
        "the primary download must not carry a pinned revision (defaults to main)"
    );

    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    let download_jobs = jobs
        .as_array()
        .expect("jobs is an array")
        .iter()
        .filter(|job| job["type"] == "model_download")
        .collect::<Vec<_>>();
    assert_eq!(
        download_jobs.len(),
        3,
        "the primary plus its two pinned companion co-requisites each get a download job"
    );
    for (repo, files, sha) in [
        (
            "ResembleAI/chatterbox",
            "ve.safetensors",
            "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
        ),
        (
            "SceneWorks/perth-implicit",
            "perth_implicit.safetensors",
            "80b60f9caead09b8d3b512bda0b24038f28c08ec",
        ),
    ] {
        let job = download_jobs
            .iter()
            .find(|job| job["payload"]["repo"] == repo && job["payload"]["files"][0] == files)
            .unwrap_or_else(|| panic!("a download job for the {repo} co-requisite is enqueued"));
        assert_eq!(
            job["payload"]["revision"], sha,
            "the {repo} co-requisite job must forward its pinned revision so the worker fetches the \
             exact snapshot the runtime resolver reads offline"
        );
    }
}

#[tokio::test]
async fn model_catalog_gates_install_state_on_co_requisite() {
    // sc-9696: the entry is "installed" only when the primary AND every co-requisite are cached.
    // Primary present but the gemma-2-2b-it caption encoder missing → not-installed + repairable, so
    // the web PiD toggle stays hidden and the user still has a path to fetch the missing dependency.
    let _env = isolate_hf_cache(); // resolve the HF cache under the tempdir, never a dev's real cache (sc-13835)
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "models": [{
                "id": "pid_qwenimage",
                "name": "PiD Decoder",
                "type": "utility",
                "family": "pid",
                "downloads": [
                  { "provider": "huggingface", "repo": "SceneWorks/pid-qwenimage" },
                  { "provider": "huggingface", "repo": "SceneWorks/gemma-2-2b-it", "coRequisite": true }
                ]
              }]
            }
            "#,
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);

    let hub = temp_dir.path().join("data/cache/huggingface/hub");
    // Primary present: a payload file makes a non-diffusers snapshot resolve as installed.
    let primary_snapshot = hub.join("models--SceneWorks--pid-qwenimage/snapshots/rev1");
    std::fs::create_dir_all(&primary_snapshot).expect("primary snapshot dir creates");
    std::fs::write(
        primary_snapshot.join("pid_qwenimage_2kto4k.safetensors"),
        "weights",
    )
    .expect("primary weights write");

    // Case A: gemma co-requisite absent → not installed, repairable, and surfaced as missing.
    let (status, models) = request(
        create_app(test_settings(&temp_dir)).expect("app creates"),
        "GET",
        "/api/v1/models",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(models[0]["id"], "pid_qwenimage");
    assert_eq!(
        models[0]["installState"], "missing",
        "primary present but co-requisite gemma missing → not installed"
    );
    assert_eq!(models[0]["cacheState"], "incomplete");
    assert_eq!(models[0]["repairAvailable"], true);
    assert!(
        models[0]["missingRequiredFiles"]
            .as_array()
            .expect("missingRequiredFiles is an array")
            .iter()
            .any(|entry| entry
                .as_str()
                .is_some_and(|value| value.contains("gemma-2-2b-it"))),
        "the missing co-requisite must be surfaced in missingRequiredFiles"
    );

    // Case B: install the gemma co-requisite too → the entry now reports installed.
    let gemma_snapshot = hub.join("models--SceneWorks--gemma-2-2b-it/snapshots/rev1");
    std::fs::create_dir_all(&gemma_snapshot).expect("gemma snapshot dir creates");
    std::fs::write(gemma_snapshot.join("config.json"), "{}").expect("gemma config write");
    std::fs::write(gemma_snapshot.join("model.safetensors"), "weights")
        .expect("gemma weights write");

    let (status, models) = request(
        create_app(test_settings(&temp_dir)).expect("app creates"),
        "GET",
        "/api/v1/models",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        models[0]["installState"], "installed",
        "primary + co-requisite both cached → installed"
    );
    assert_eq!(models[0]["cacheState"], "complete");
}

#[tokio::test]
async fn lora_catalog_uses_huggingface_cache_install_state() {
    let _env = isolate_hf_cache(); // resolve the HF cache under the tempdir, never a dev's real cache (sc-13835)
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.loras.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "loras": [{
                "id": "ltx_ic_union",
                "name": "LTX IC Union",
                "family": "ltx-video",
                "icLora": true,
                "conditioningRole": "ic_lora",
                "compatibility": { "families": ["ltx-video"] },
                "source": {
                  "provider": "huggingface",
                  "repo": "Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control",
                  "file": "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"
                }
              }]
            }
            "#,
    )
    .expect("builtin loras writes");
    std::fs::write(
        config_dir.join("user.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("user loras writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("builtin presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("user presets writes");
    let stale_revision = "1111111111111111111111111111111111111111";
    let current_revision = "2222222222222222222222222222222222222222";
    let stale_cache_file = temp_dir
            .path()
            .join("data/cache/huggingface/hub/models--Lightricks--LTX-2.3-22b-IC-LoRA-Union-Control/snapshots")
            .join(stale_revision)
            .join("ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors");
    std::fs::create_dir_all(
        stale_cache_file
            .parent()
            .expect("stale cache file has parent"),
    )
    .expect("stale hf cache creates");
    std::fs::write(&stale_cache_file, b"stale-lora").expect("stale lora cache writes");
    let cache_file = temp_dir
            .path()
            .join("data/cache/huggingface/hub/models--Lightricks--LTX-2.3-22b-IC-LoRA-Union-Control/snapshots")
            .join(current_revision)
            .join("ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors");
    std::fs::create_dir_all(cache_file.parent().expect("cache file has parent"))
        .expect("hf cache creates");
    std::fs::write(&cache_file, b"lora").expect("lora cache writes");
    let refs_main = temp_dir
            .path()
            .join("data/cache/huggingface/hub/models--Lightricks--LTX-2.3-22b-IC-LoRA-Union-Control/refs/main");
    std::fs::create_dir_all(refs_main.parent().expect("refs main has parent"))
        .expect("refs dir creates");
    std::fs::write(&refs_main, current_revision).expect("refs main writes");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, loras) = request(app, "GET", "/api/v1/loras", Value::Null).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(loras[0]["id"], "ltx_ic_union");
    assert_eq!(loras[0]["icLora"], true);
    assert_eq!(loras[0]["conditioningRole"], "ic_lora");
    assert_eq!(loras[0]["installState"], "installed");
    assert_eq!(
        std::path::PathBuf::from(loras[0]["installedPath"].as_str().expect("installed path")),
        cache_file
    );
}

#[test]
fn lora_artifact_paths_exclude_shared_huggingface_cache_files() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let cache_file = temp_dir
        .path()
        .join("data/cache/huggingface/hub/models--owner--repo/snapshots/abc123/lora.safetensors");
    let lora = json!({
        "id": "hf_lora",
        "installedPath": cache_file.display().to_string(),
        "source": {
            "provider": "huggingface",
            "repo": "owner/repo",
            "file": "lora.safetensors"
        }
    });

    assert!(lora_artifact_paths(&lora, temp_dir.path()).is_empty());
}

#[tokio::test]
async fn catalog_delete_routes_remove_manifest_entries_and_owned_artifacts() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let model_dir = temp_dir.path().join("data/models/imports/delete_me");
    let lora_dir = temp_dir.path().join("data/loras/delete_style");
    std::fs::create_dir_all(&model_dir).expect("model dir creates");
    std::fs::create_dir_all(&lora_dir).expect("lora dir creates");
    std::fs::write(model_dir.join(".sceneworks-download-complete.json"), "{}")
        .expect("marker writes");
    std::fs::write(lora_dir.join("adapter.safetensors"), b"lora").expect("lora writes");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        format!(
            r#"{{
                  "schemaVersion": 1,
                  "models": [{{
                    "id": "delete_me",
                    "name": "Delete Me",
                    "type": "image",
                    "family": "z-image",
                    "paths": {{ "model": "{}" }}
                  }}]
                }}"#,
            model_dir.display().to_string().replace('\\', "\\\\")
        ),
    )
    .expect("user models writes");
    std::fs::write(
        config_dir.join("builtin.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [] }"#,
    )
    .expect("builtin loras writes");
    std::fs::write(
        config_dir.join("user.loras.jsonc"),
        format!(
            r#"{{
                  "schemaVersion": 1,
                  "loras": [{{
                    "id": "delete_style",
                    "name": "Delete Style",
                    "family": "z-image",
                    "source": {{ "provider": "local", "path": "{}" }}
                  }}]
                }}"#,
            lora_dir.display().to_string().replace('\\', "\\\\")
        ),
    )
    .expect("user loras writes");
    std::fs::write(
        config_dir.join("builtin.recipe-presets.jsonc"),
        r#"{ "schemaVersion": 1, "presets": [] }"#,
    )
    .expect("builtin presets writes");
    std::fs::write(
        config_dir.join("user.recipe-presets.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "presets": [
                {
                  "id": "moody",
                  "name": "Moody",
                  "workflow": "text_to_image",
                  "model": "delete_me",
                  "loras": [{ "id": "delete_style" }]
                }
              ]
            }
            "#,
    )
    .expect("user presets writes");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    // permanent=true keeps the assertions deterministic (the default move-to-OS-trash
    // path depends on the host having a usable recycle bin/trash).
    crate::test_reset_catalog_build_counters();
    let (model_status, model_delete) = request(
        app.clone(),
        "DELETE",
        "/api/v1/models/delete_me?permanent=true",
        Value::Null,
    )
    .await;
    assert_eq!(model_status, StatusCode::OK);
    assert_eq!(model_delete["removedManifestEntry"], true);
    assert_eq!(model_delete["removedLocalArtifacts"], true);
    assert_eq!(
        crate::test_model_catalog_builds(),
        1,
        "one delete request must assemble the model catalog only once"
    );
    assert!(model_delete["warnings"][0]
        .as_str()
        .is_some_and(|warning| warning.contains("Moody")));
    assert!(!model_dir.exists());
    let models_manifest =
        std::fs::read_to_string(config_dir.join("user.models.jsonc")).expect("models reads");
    assert!(!models_manifest.contains("delete_me"));

    let (lora_status, lora_delete) = request(
        app.clone(),
        "DELETE",
        "/api/v1/loras/delete_style?scope=global&permanent=true",
        Value::Null,
    )
    .await;
    assert_eq!(lora_status, StatusCode::OK);
    assert_eq!(lora_delete["removedManifestEntry"], true);
    assert_eq!(lora_delete["removedLocalArtifacts"], true);
    assert!(lora_delete["warnings"][0]
        .as_str()
        .is_some_and(|warning| warning.contains("Moody")));
    assert!(!lora_dir.exists());
    let loras_manifest =
        std::fs::read_to_string(config_dir.join("user.loras.jsonc")).expect("loras reads");
    assert!(!loras_manifest.contains("delete_style"));

    let (models_status, models) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(models_status, StatusCode::OK);
    assert_eq!(models.as_array().expect("models array").len(), 0);
    let (loras_status, loras) = request(app, "GET", "/api/v1/loras", Value::Null).await;
    assert_eq!(loras_status, StatusCode::OK);
    assert_eq!(loras.as_array().expect("loras array").len(), 0);
}

/// The baseline empty catalog manifests every checkpoint-teardown test starts from, plus whatever
/// `user.models.jsonc` body the caller wants. Written as one helper so the fixtures below differ
/// only in the model entry under test.
fn write_catalog_manifests_with_models(config_dir: &std::path::Path, user_models: &str) {
    std::fs::create_dir_all(config_dir).expect("manifest dir creates");
    for (name, body) in [
        (
            "builtin.models.jsonc",
            r#"{ "schemaVersion": 1, "models": [] }"#,
        ),
        ("user.models.jsonc", user_models),
        (
            "builtin.loras.jsonc",
            r#"{ "schemaVersion": 1, "loras": [] }"#,
        ),
        ("user.loras.jsonc", r#"{ "schemaVersion": 1, "loras": [] }"#),
        (
            "builtin.recipe-presets.jsonc",
            r#"{ "schemaVersion": 1, "presets": [] }"#,
        ),
        (
            "user.recipe-presets.jsonc",
            r#"{ "schemaVersion": 1, "presets": [] }"#,
        ),
    ] {
        std::fs::write(config_dir.join(name), body).expect("manifest writes");
    }
}

/// A minimal single-file Krea 2 native DiT the checkpoint INSPECTOR accepts: the `txtfusion.` marker
/// the family detector keys on, every tensor dense bf16, and — unlike
/// `test_safetensors_bytes_with_typed_keys`, which pads every tensor to a fixed data end — tensor
/// ranges that are actually contiguous, which the inspector requires.
fn write_krea_checkpoint_file(path: &std::path::Path) {
    let mut header = serde_json::Map::new();
    let mut offset = 0_u64;
    for name in [
        "model.diffusion_model.txtfusion.projector.weight",
        "model.diffusion_model.blocks.0.attn.wq.weight",
        "model.diffusion_model.first.weight",
    ] {
        header.insert(
            name.to_owned(),
            json!({"dtype": "BF16", "shape": [1], "data_offsets": [offset, offset + 2]}),
        );
        offset += 2;
    }
    let encoded = serde_json::to_vec(&Value::Object(header)).expect("header serializes");
    let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
    bytes.extend(encoded);
    bytes.resize(bytes.len() + offset as usize, 0x21);
    std::fs::create_dir_all(path.parent().expect("file has a parent")).expect("dir creates");
    std::fs::write(path, bytes).expect("checkpoint writes");
}

fn managed_upload_provenance() -> sceneworks_core::checkpoint_import::ManagedProvenanceV1 {
    sceneworks_core::checkpoint_import::ManagedProvenanceV1 {
        source: "upload".to_owned(),
        reference: Some("krea.safetensors".to_owned()),
        url: None,
        version_id: None,
        file_id: None,
        credential_host: None,
        ..Default::default()
    }
}

/// sc-20636: `DELETE /api/v1/models/:id` removed the bytes and the manifest entry but left the
/// managed checkpoint's catalog record, plan and bindings behind. That is not a leak of disk, it is
/// a permanent poisoning of the id: the next import of the SAME id passes the route's `existing_ids`
/// check (the manifest entry is gone) and then refuses FOREVER in the worker with `InstallIdTaken`,
/// naming an install path that no longer exists.
///
/// A full import round-trip is not runnable here (the transfer is the worker's), so the delete path
/// is driven directly against a real managed install published by `ManagedIngest`, and the
/// re-importability claim is asserted the way the worker makes it: `ManagedIngest::begin` on the
/// same id must succeed afterwards.
#[tokio::test]
async fn deleting_a_managed_model_removes_its_checkpoint_so_the_id_can_be_imported_again() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let data_dir = temp_dir.path().join("data");
    let source_file = temp_dir.path().join("library/krea.safetensors");
    write_krea_checkpoint_file(&source_file);

    // A real managed install: staged, committed by the atomic rename, plan + catalog record +
    // bindings published. Exactly what a completed import leaves behind.
    let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(&data_dir);
    let ingest = sceneworks_core::checkpoint_ingest::ManagedIngest::begin(
        &store,
        "managed_model",
        managed_upload_provenance(),
    )
    .expect("ingest opens");
    ingest
        .stage_copy_file(&source_file, "krea.safetensors")
        .expect("bytes stage");
    let install = ingest
        .finalize("krea.safetensors", None)
        .expect("ingest finalizes");
    assert_eq!(install.checkpoint_id, "managed/managed_model");
    assert!(store.record("managed/managed_model").is_ok());

    write_catalog_manifests_with_models(
        &temp_dir.path().join("config/manifests"),
        &format!(
            r#"{{
                  "schemaVersion": 1,
                  "models": [{{
                    "id": "managed_model",
                    "name": "Managed Model",
                    "type": "image",
                    "family": "krea_2",
                    "paths": {{ "model": "{}" }},
                    "importPlan": {{ "checkpointId": "managed/managed_model" }}
                  }}]
                }}"#,
            install
                .install_path
                .display()
                .to_string()
                .replace('\\', "\\\\")
        ),
    );

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    // permanent=true keeps the assertions deterministic (the default move-to-OS-trash path depends
    // on the host having a usable recycle bin/trash).
    let (status, deleted) = request(
        app,
        "DELETE",
        "/api/v1/models/managed_model?permanent=true",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "delete answered {deleted:?}");
    assert_eq!(deleted["removedManifestEntry"], true);
    assert!(
        !install.install_path.exists(),
        "the managed install bytes must be gone: {}",
        install.install_path.display()
    );

    let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(&data_dir);
    assert!(
        store.record("managed/managed_model").is_err(),
        "the managed catalog record must not survive the delete: {:?}",
        store.inventory().expect("inventory reads")
    );
    // The claim that actually matters, made the way the worker makes it.
    sceneworks_core::checkpoint_ingest::ManagedIngest::begin(
        &store,
        "managed_model",
        managed_upload_provenance(),
    )
    .expect("the install id must be free for a re-import after the delete");
}

/// sc-20651 feature-end review, MAJOR 2: the derivatives-first teardown REFUSES while a derivative
/// is pinned, and that refusal must not be honoured HERE.
///
/// Everywhere else it is right — a pinned derivative's source bytes are still on disk, so holding
/// the teardown keeps it usable. By this point in the delete route the bytes are ALREADY gone
/// (`remove_whole_model_artifacts` ran) and so is the manifest entry, so honouring the refusal
/// strands the plan record with nothing under it and `ManagedIngest::begin` then refuses the install
/// id forever with `InstallIdTaken`, naming a path that no longer exists — the user can never
/// re-import the model. Strictly worse than the orphaned derivative the ordering was fixing, which
/// is orphaned either way once the bytes are gone.
///
/// So: the delete succeeds, the record is cleared regardless, and the warning NAMES both the
/// checkpoint and the derivative cache entry left behind, because a named orphan is one the user can
/// find and evict and a silent one is not.
#[tokio::test]
async fn a_pinned_derivative_does_not_strand_the_record_of_a_deleted_managed_model() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let data_dir = temp_dir.path().join("data");
    let source_file = temp_dir.path().join("library/krea.safetensors");
    write_krea_checkpoint_file(&source_file);

    let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(&data_dir);
    let ingest = sceneworks_core::checkpoint_ingest::ManagedIngest::begin(
        &store,
        "managed_model",
        managed_upload_provenance(),
    )
    .expect("ingest opens");
    ingest
        .stage_copy_file(&source_file, "krea.safetensors")
        .expect("bytes stage");
    let install = ingest
        .finalize("krea.safetensors", None)
        .expect("ingest finalizes");

    // A REAL published derivative of that install, then pinned — the same pin the cache's own
    // removal refuses on, not a mocked failure.
    let derivatives =
        sceneworks_core::checkpoint_derivative::CheckpointDerivativeStore::open(&data_dir)
            .expect("derivative store opens");
    let derivative_request =
        sceneworks_core::checkpoint_derivative::CheckpointDerivativeRequestV1 {
            kind: sceneworks_core::checkpoint_derivative::CheckpointDerivativeKindV1::DerivedIndex,
            adapter_id: "krea_2".to_owned(),
            adapter_version: "1".to_owned(),
            codec_id: "dense-bf16".to_owned(),
            codec_version: "1".to_owned(),
            backend: "mlx".to_owned(),
            outputs: vec!["index.json".to_owned()],
        };
    derivatives
        .ensure(&install.checkpoint_id, &derivative_request, |outputs| {
            use std::io::Write as _;
            let mut file = outputs.create("index.json").map_err(|e| e.to_string())?;
            file.write_all(b"{}").map_err(|error| error.to_string())
        })
        .expect("the derivative is produced and published");
    let resolved = store
        .resolve(&install.checkpoint_id)
        .expect("the managed checkpoint resolves");
    let cache_key = derivatives
        .cache_key(&resolved, &derivative_request)
        .expect("the derivative has a cache key");
    derivatives
        .cache()
        .set_artifact_pin(&cache_key, true)
        .expect("the derivative pins");
    assert!(
        derivatives.remove_managed_install("managed_model").is_err(),
        "fixture check: a pinned derivative must make the derivatives-first teardown REFUSE, or \
         this test proves nothing about the fallback"
    );

    write_catalog_manifests_with_models(
        &temp_dir.path().join("config/manifests"),
        &format!(
            r#"{{
                  "schemaVersion": 1,
                  "models": [{{
                    "id": "managed_model",
                    "name": "Managed Model",
                    "type": "image",
                    "family": "krea_2",
                    "paths": {{ "model": "{}" }},
                    "importPlan": {{ "checkpointId": "managed/managed_model" }}
                  }}]
                }}"#,
            install
                .install_path
                .display()
                .to_string()
                .replace('\\', "\\\\")
        ),
    );

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, deleted) = request(
        app,
        "DELETE",
        "/api/v1/models/managed_model?permanent=true",
        Value::Null,
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "a pinned derivative must not fail the delete: {deleted:?}"
    );
    assert_eq!(deleted["removedManifestEntry"], true);

    let warnings = deleted["warnings"].to_string();
    assert!(
        warnings.contains("managed/managed_model") && warnings.contains(&cache_key),
        "the warning must name the checkpoint AND the orphaned derivative: {warnings}"
    );

    let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(&data_dir);
    assert!(
        store.record("managed/managed_model").is_err(),
        "the record must be cleared even though the derivative teardown refused: {:?}",
        store.inventory().expect("inventory reads")
    );
    // The claim that actually matters, made the way the worker makes it.
    sceneworks_core::checkpoint_ingest::ManagedIngest::begin(
        &store,
        "managed_model",
        managed_upload_provenance(),
    )
    .expect("the install id must be free for a re-import after the delete");
}

/// The other half of the discrimination: a LINKED checkpoint's bytes are the user's own library
/// copy, which this route never owned, so deleting the model must not reach `remove_managed` at all.
///
/// sc-20635's linked plan/derivative invalidation has now landed in the seam this was written to
/// guard, so the record assertion below is the post-landing contract rather than the placeholder
/// it started as: SceneWorks forgets its OWN documents (record, plan, bindings, derivatives),
/// because leaving them behind stranded a plan nothing could reach or reclaim. The two guards this
/// test actually exists for are unchanged and still asserted — managed teardown is never run for a
/// linked entry, and the user's library file is never touched (E6).
#[tokio::test]
async fn deleting_a_linked_model_never_runs_managed_teardown_or_touches_the_library() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let data_dir = temp_dir.path().join("data");
    let library = temp_dir.path().join("library");
    write_krea_checkpoint_file(&library.join("krea.safetensors"));
    let library = std::fs::canonicalize(&library).expect("library canonicalizes");

    let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(&data_dir);
    let root = store.approve_root(&library).expect("root approves");
    let compiled = store
        .compile_linked(&root.root_id, "krea.safetensors")
        .expect("linked checkpoint compiles");
    let checkpoint_id = compiled.checkpoint_id.clone();

    // The model's own SceneWorks-owned marker directory, so the delete has artifacts to remove and
    // reaches the teardown block rather than short-circuiting on the read-only refusal.
    let model_dir = data_dir.join("models/imports/linked_model");
    std::fs::create_dir_all(&model_dir).expect("model dir creates");
    std::fs::write(model_dir.join(".sceneworks-download-complete.json"), "{}")
        .expect("marker writes");
    write_catalog_manifests_with_models(
        &temp_dir.path().join("config/manifests"),
        &format!(
            r#"{{
                  "schemaVersion": 1,
                  "models": [{{
                    "id": "linked_model",
                    "name": "Linked Model",
                    "type": "image",
                    "family": "krea_2",
                    "paths": {{ "model": "{}" }},
                    "importPlan": {{ "checkpointId": "{checkpoint_id}" }}
                  }}]
                }}"#,
            model_dir.display().to_string().replace('\\', "\\\\")
        ),
    );

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, deleted) = request(
        app,
        "DELETE",
        "/api/v1/models/linked_model?permanent=true",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "delete answered {deleted:?}");
    let warnings = deleted["warnings"].to_string();
    assert!(
        !warnings.contains(&checkpoint_id),
        "a linked checkpoint must not be run through managed teardown: {warnings}"
    );
    let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(&data_dir);
    assert!(
        matches!(
            store.record(&checkpoint_id),
            Err(
                sceneworks_core::checkpoint_plan_store::CheckpointPlanError::UnknownCheckpoint { .. }
            )
        ),
        "SceneWorks' own plan record is forgotten with the model (sc-20635): {:?}",
        store.record(&checkpoint_id)
    );
    assert!(
        store
            .approved_roots()
            .expect("approved roots load")
            .get(&root.root_id)
            .is_some(),
        "forgetting one checkpoint must never un-approve its library root"
    );
    assert!(
        library.join("krea.safetensors").is_file(),
        "the user's own library copy must survive the model delete"
    );
}

/// The files are gone before the checkpoint teardown runs, so a teardown failure cannot un-delete
/// the model and must not fail the request. It is surfaced through the delete's own `warnings`, and
/// the warning has to name the checkpoint — that id is the only handle anyone has on the record left
/// behind. Driven by a corrupt `inventory.json`, which is what `remove_managed` reads first.
#[tokio::test]
async fn a_failed_managed_checkpoint_teardown_warns_instead_of_failing_the_delete() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let data_dir = temp_dir.path().join("data");
    let model_dir = data_dir.join("models/imports/managed_model");
    std::fs::create_dir_all(&model_dir).expect("model dir creates");
    std::fs::write(model_dir.join(".sceneworks-download-complete.json"), "{}")
        .expect("marker writes");
    let checkpoints_dir = data_dir.join("checkpoints");
    std::fs::create_dir_all(&checkpoints_dir).expect("checkpoints dir creates");
    std::fs::write(checkpoints_dir.join("inventory.json"), "{ not json")
        .expect("corrupt inventory writes");

    write_catalog_manifests_with_models(
        &temp_dir.path().join("config/manifests"),
        &format!(
            r#"{{
                  "schemaVersion": 1,
                  "models": [{{
                    "id": "managed_model",
                    "name": "Managed Model",
                    "type": "image",
                    "family": "krea_2",
                    "paths": {{ "model": "{}" }},
                    "importPlan": {{ "checkpointId": "managed/managed_model" }}
                  }}]
                }}"#,
            model_dir.display().to_string().replace('\\', "\\\\")
        ),
    );

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, deleted) = request(
        app,
        "DELETE",
        "/api/v1/models/managed_model?permanent=true",
        Value::Null,
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "a teardown failure must not fail the delete: {deleted:?}"
    );
    assert_eq!(deleted["removedManifestEntry"], true);
    assert!(!model_dir.exists());
    let warnings = deleted["warnings"].to_string();
    assert!(
        warnings.contains("managed/managed_model"),
        "the warning must name the checkpoint left behind: {warnings}"
    );
}

/// Deleting a global-scope trained LoRA must also sweep the preview-sample directory the training
/// run parked under the owning project (`<project>/training/samples/<lora_id>`). Those previews live
/// outside `<data>/loras/<lora_id>` — they have to, or the Training Studio cannot render them — and
/// nothing in the global manifest entry records which project ran the training, so without the sweep
/// they would survive the LoRA forever. Also pins the confinement: only the deleted LoRA's own
/// directory goes, never a sibling's.
#[tokio::test]
async fn deleting_a_global_lora_sweeps_its_project_parked_preview_samples() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let lora_dir = temp_dir.path().join("data/loras/lora_trained");
    std::fs::create_dir_all(&lora_dir).expect("lora dir creates");
    std::fs::write(lora_dir.join("adapter.safetensors"), b"lora").expect("lora writes");

    // Global-scope run: adapter in `<data>/loras/<lora_id>`, previews under the owning project.
    let previews = temp_dir
        .path()
        .join("data/projects/char.sceneworks/training/samples/lora_trained/step-000250");
    std::fs::create_dir_all(&previews).expect("preview dir creates");
    std::fs::write(previews.join("mychar-step000250-1.png"), b"png").expect("preview writes");
    // A different LoRA's previews in the same project must be untouched.
    let sibling = temp_dir
        .path()
        .join("data/projects/char.sceneworks/training/samples/lora_other/step-000250");
    std::fs::create_dir_all(&sibling).expect("sibling dir creates");
    std::fs::write(sibling.join("other-step000250-1.png"), b"png").expect("sibling writes");

    for (name, body) in [
        (
            "builtin.models.jsonc",
            r#"{ "schemaVersion": 1, "models": [] }"#,
        ),
        (
            "user.models.jsonc",
            r#"{ "schemaVersion": 1, "models": [] }"#,
        ),
        (
            "builtin.loras.jsonc",
            r#"{ "schemaVersion": 1, "loras": [] }"#,
        ),
        (
            "builtin.recipe-presets.jsonc",
            r#"{ "schemaVersion": 1, "presets": [] }"#,
        ),
        (
            "user.recipe-presets.jsonc",
            r#"{ "schemaVersion": 1, "presets": [] }"#,
        ),
    ] {
        std::fs::write(config_dir.join(name), body).expect("manifest writes");
    }
    std::fs::write(
        config_dir.join("user.loras.jsonc"),
        format!(
            r#"{{
                  "schemaVersion": 1,
                  "loras": [{{
                    "id": "lora_trained",
                    "name": "Trained",
                    "family": "z-image",
                    "source": {{ "provider": "local", "path": "{}" }}
                  }}]
                }}"#,
            lora_dir.display().to_string().replace('\\', "\\\\")
        ),
    )
    .expect("user loras writes");

    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    crate::test_reset_catalog_build_counters();
    // permanent=true keeps this deterministic — the default move-to-trash needs a host recycle bin.
    let (status, deleted) = request(
        app,
        "DELETE",
        "/api/v1/loras/lora_trained?scope=global&permanent=true",
        Value::Null,
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(deleted["removedManifestEntry"], true);
    assert!(!lora_dir.exists(), "the adapter directory must be removed");
    assert!(
        !previews.parent().expect("samples parent").exists(),
        "the project-parked preview directory must be swept"
    );
    assert!(
        sibling.exists(),
        "another LoRA's previews in the same project must survive"
    );
    let removed = deleted["removedPaths"]
        .as_array()
        .expect("removedPaths array")
        .iter()
        .filter_map(Value::as_str)
        .any(|path| path.contains("training") && path.contains("lora_trained"));
    assert!(
        removed,
        "the swept preview directory must be reported in removedPaths, got {:?}",
        deleted["removedPaths"]
    );
}

#[tokio::test]
async fn partial_model_trash_failure_invalidates_warm_install_and_variant_state() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let _cache_root = catalog_fixture_cache_root(&settings);
    assert_eq!(
        huggingface_repo_cache_path(&settings.data_dir, "partial/model").unwrap(),
        settings
            .data_dir
            .join("cache/huggingface/hub/models--partial--model"),
    );
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{
            "schemaVersion": 1,
            "models": [{
                "id": "partial_model",
                "name": "Partial Model",
                "type": "image",
                "family": "test",
                "downloads": [{
                    "provider": "huggingface",
                    "repo": "partial/model",
                    "variant": "q4",
                    "default": true,
                    "files": ["q4/*"]
                }],
                "source": {
                    "provider": "local",
                    "path": "models/partial_trash_failure"
                }
            }]
        }"#,
    )
    .expect("user models writes");
    for (name, field) in [
        ("builtin.loras.jsonc", "loras"),
        ("user.loras.jsonc", "loras"),
        ("builtin.recipe-presets.jsonc", "presets"),
        ("user.recipe-presets.jsonc", "presets"),
    ] {
        std::fs::write(
            config_dir.join(name),
            format!(r#"{{ "schemaVersion": 1, "{field}": [] }}"#),
        )
        .expect("sibling manifest writes");
    }

    let managed_dir = temp_dir.path().join("data/models/partial__model");
    std::fs::create_dir_all(managed_dir.join("q4")).expect("managed q4 creates");
    std::fs::write(
        managed_dir.join(".sceneworks-download-complete.json"),
        r#"{ "repo": "partial/model" }"#,
    )
    .expect("managed completion marker writes");
    std::fs::write(managed_dir.join("q4/model.safetensors"), "weights")
        .expect("managed tier writes");
    let failing_dir = temp_dir.path().join("data/models/partial_trash_failure");
    std::fs::create_dir_all(&failing_dir).expect("failing source creates");
    std::fs::write(failing_dir.join("weights.safetensors"), "weights")
        .expect("failing source writes");

    let (app, state) = create_app_with_state(settings.clone()).expect("app and state create");
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(true);
    crate::test_reset_catalog_build_counters();
    let (status, warm) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(warm[0]["installState"], "installed");
    assert_eq!(warm[0]["variants"][0]["variant"], "q4");
    assert_eq!(warm[0]["variants"][0]["installState"], "installed");
    assert_eq!(crate::test_model_catalog_builds(), 1);

    // The owned managed tier moves successfully, then the later source path
    // fails to move. The route returns the recoverable confirmation response
    // after a real mutation, rather than reaching manifest deletion.
    let _trash =
        crate::test_trash_outcomes([(managed_dir.clone(), true), (failing_dir.clone(), false)]);
    let (status, partial) = request(
        app.clone(),
        "DELETE",
        "/api/v1/models/partial_model",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(partial["trashUnavailable"], true);
    assert_eq!(partial["removedManifestEntry"], false);
    assert_eq!(partial["removedLocalArtifacts"], true);
    assert!(!managed_dir.exists(), "the first artifact was removed");
    assert!(failing_dir.exists(), "the failed artifact remains");

    let (status, refreshed) = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(refreshed[0]["installState"], "missing");
    assert_eq!(refreshed[0]["variants"][0]["variant"], "q4");
    assert_eq!(refreshed[0]["variants"][0]["installState"], "missing");
    assert_eq!(
        crate::test_model_catalog_builds(),
        2,
        "the partial-error early return must invalidate the warm snapshot"
    );
}

#[test]
fn model_download_size_helpers_match_contract_shapes() {
    let siblings = json!([
        { "rfilename": "model-00001.safetensors", "size": 100 },
        { "rfilename": "model-00002.safetensors", "size": "200" },
        { "rfilename": "README.md", "size": 50 },
        { "rfilename": "unknown.bin" }
    ]);
    let siblings = siblings.as_array().expect("siblings array");
    assert_eq!(
        crate::download_size_from_siblings(siblings, &["*.safetensors".to_owned()]),
        Some(300)
    );
    assert_eq!(
        crate::download_size_from_siblings(siblings, &["*.ckpt".to_owned()]),
        None
    );
    assert_eq!(crate::json_size_to_u64(&json!("200.5")), None);
    assert_eq!(crate::format_bytes(0), "0 B");
    assert_eq!(crate::format_bytes(1024 * 1024 * 1024), "1.0 GB");
    assert_eq!(
        crate::manifest_download_size_bytes(
            &json!({ "downloads": [] }),
            &json!({ "estimatedSizeBytes": "4096" })
        ),
        Some(4096)
    );
    assert_eq!(
        crate::manifest_download_size_bytes(&json!({ "sizeBytes": 2048 }), &json!({})),
        Some(2048)
    );
    assert_eq!(
        crate::quote_huggingface_repo("owner/model name"),
        "owner/model%20name"
    );
    assert!(crate::model_download(&json!({
        "downloads": [{ "repo": "owner/model" }]
    }))
    .is_none());
    assert_eq!(
            crate::model_download(&json!({
                "downloads": [
                    { "provider": "huggingface", "repo": "owner/fallback", "estimatedSizeBytes": 1024 },
                    { "provider": "huggingface", "repo": "owner/default", "default": true, "estimatedSizeBytes": 4096 }
                ]
            }))
            .and_then(|download| download.get("repo").and_then(Value::as_str).map(str::to_owned)),
            Some("owner/default".to_owned())
        );
    let mut cache = crate::ModelSizeCache::default();
    let key = ("owner/model".to_owned(), vec!["*.safetensors".to_owned()]);
    cache.insert(key.clone(), 300);
    assert_eq!(cache.get(&key), Some(Some(300)));
    // sc-4169: failed estimates are negative-cached — `Some(None)` tells the
    // caller to skip the network — and expire after the TTL (a cache miss).
    let failed = ("owner/offline".to_owned(), vec!["*.safetensors".to_owned()]);
    cache.insert_failure(failed.clone());
    assert_eq!(cache.get(&failed), Some(None));
    cache.insert_failure_expiring_at(failed.clone(), std::time::Instant::now());
    assert_eq!(
        cache.get(&failed),
        None,
        "expired negative entry must be a miss"
    );
    // A later successful estimate replaces a cached failure.
    cache.insert_failure(failed.clone());
    cache.insert(failed.clone(), 700);
    assert_eq!(cache.get(&failed), Some(Some(700)));
    assert!(crate::allow_pattern_matches(
        "model-7.safetensors",
        &["model-[0-9].safetensors".to_owned()]
    ));
    if cfg!(windows) {
        assert!(crate::allow_pattern_matches(
            "Model.SAFETENSORS",
            &["*.safetensors".to_owned()]
        ));
    }
}

#[test]
fn platform_tagged_downloads_resolve_per_os() {
    // A video model that ships a native MLX-convert checkpoint (macOS) and a diffusers/torch
    // checkpoint (Windows/Linux) for the same model id (sc-3240).
    let model = json!({
        "downloads": [
            { "provider": "huggingface", "repo": "Wan-AI/Wan2.2-TI2V-5B", "platforms": ["macos"] },
            { "provider": "huggingface", "repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "platforms": ["windows", "linux"] }
        ]
    });
    let resolved_repo = |model: &Value| {
        crate::model_download(model).and_then(|download| {
            download
                .get("repo")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
    };

    // macOS keeps the native MLX-convert source...
    let mut mac = model.clone();
    crate::retain_downloads_for_os(&mut mac, "macos");
    assert_eq!(
        resolved_repo(&mac),
        Some("Wan-AI/Wan2.2-TI2V-5B".to_owned())
    );

    // ...Windows/Linux keep the diffusers/torch repo.
    for os in ["windows", "linux"] {
        let mut other = model.clone();
        crate::retain_downloads_for_os(&mut other, os);
        assert_eq!(
            resolved_repo(&other),
            Some("Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned()),
            "os={os}"
        );
    }

    // Untagged single-repo models are untouched on every OS.
    let mut agnostic = json!({
        "downloads": [{ "provider": "huggingface", "repo": "owner/model" }]
    });
    crate::retain_downloads_for_os(&mut agnostic, "macos");
    assert_eq!(
        agnostic["downloads"].as_array().map(Vec::len),
        Some(1),
        "agnostic downloads must not be filtered"
    );
}

#[test]
fn lora_family_filter_shapes_match_contract_fallbacks() {
    let shapes = [
        json!({ "families": ["z-image"] }),
        json!({ "compatibleFamilies": ["z-image"] }),
        json!({ "modelFamilies": ["z-image"] }),
        json!({ "compatibility": { "families": ["z-image"] } }),
        json!({ "family": "z-image" }),
    ];
    for lora in shapes {
        assert_eq!(crate::lora_families(&lora), vec!["z-image".to_owned()]);
    }
}

#[test]
fn builtin_manifest_registers_the_prompt_refine_model() {
    // sc-5605: the native prompt_refine worker (prompt_refine_jobs.rs) resolves an
    // already-cached HF snapshot via huggingface_snapshot_dir and does NOT auto-download
    // (unlike the retired Python PromptRefiner's from_pretrained). The refine LLM must
    // therefore be a provisionable catalog artifact so Model Manager can download it into
    // the HF cache the worker reads from. This guards the real manifest entry against
    // accidental removal and against the repo string drifting from the worker's
    // DEFAULT_REFINE_MODEL.
    let manifest_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../config/manifests/builtin.models.jsonc");
    let raw = std::fs::read_to_string(&manifest_path).expect("read builtin.models.jsonc");
    let manifest: Value =
        serde_json::from_str(&strip_jsonc_comments(&raw)).expect("parse builtin.models.jsonc");
    let model = manifest["models"]
        .as_array()
        .expect("models array")
        .iter()
        .find(|entry| entry["id"] == "prompt_refine_anubis_8b")
        .expect("prompt_refine_anubis_8b is registered in the catalog");
    // A non-generation utility entry (mirrors the upscalers): absent from the image/video
    // studio pickers, present + downloadable in Model Manager.
    assert_eq!(model["type"], "utility");
    let download = model["downloads"]
        .as_array()
        .and_then(|downloads| downloads.first())
        .expect("a download entry");
    assert_eq!(download["provider"], "huggingface");
    // Must match the worker's DEFAULT_REFINE_MODEL (prompt_refine_jobs.rs) — the string the
    // worker passes to huggingface_snapshot_dir.
    assert_eq!(
        download["repo"], "TheDrummer/Anubis-Mini-8B-v1",
        "manifest repo must match the worker's DEFAULT_REFINE_MODEL"
    );
    // The catalog install-state path must resolve the same HF repo the worker does.
    assert_eq!(
        model["paths"]["model"],
        "${HF_CACHE}/TheDrummer/Anubis-Mini-8B-v1"
    );
}

#[test]
fn builtin_manifest_registers_the_wan_vace_fun_model() {
    // sc-3458 (epic 3456): Wan2.2 VACE-Fun A14B is a first-class native video model. Guard the
    // catalog entry against accidental removal/drift and assert the honest, native-first shape:
    // the wan-video adapter, ONLY the validated replace_person capability (no generic T2V/I2V on
    // this control checkpoint), the diffusers-conversion download repo (NOT the raw VideoX-Fun
    // alibaba-pai repo, which does not load), an MLX block, and NO Torch GGUF quantization.
    // APPREG-4: memory facts live in the registry evidence store, not the hand-authored
    // manifest, so read the shipped entry the way every consumer does (registry projection plus
    // evidence), not the raw product file.
    let model = Value::Object(
        sceneworks_core::builtin_manifests::builtin_model_entry("wan_2_2_vace_fun_14b")
            .expect("wan_2_2_vace_fun_14b is registered in the catalog")
            .clone(),
    );
    let model = &model;
    assert_eq!(model["type"], "video");
    assert_eq!(model["family"], "wan-video");
    assert_eq!(model["adapter"], "wan_video");

    // Only the validated VACE mode is exposed; generic T2V/I2V are NOT (control checkpoint).
    let caps: Vec<&str> = model["capabilities"]
        .as_array()
        .expect("capabilities array")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(
        caps,
        vec!["replace_person"],
        "expose only the validated VACE mode"
    );

    // Every native backend pulls the dedicated VACE-Fun diffusers checkpoint. Windows/Linux must
    // not substitute the incompatible Wan2.1 VACE tree now that the Candle VACE-Fun provider is
    // registered. The raw VideoX-Fun upstream remains unsuitable for either native loader.
    let downloads = model["downloads"].as_array().expect("downloads array");
    let download_for = |os: &str| {
        downloads
            .iter()
            .find(|download| {
                download["platforms"]
                    .as_array()
                    .map(|platforms| platforms.iter().any(|p| p.as_str() == Some(os)))
                    .unwrap_or(false)
            })
            .unwrap_or_else(|| panic!("a download covering {os}"))
    };
    let macos = download_for("macos");
    assert_eq!(macos["provider"], "huggingface");
    assert_eq!(macos["repo"], "linoyts/Wan2.2-VACE-Fun-14B-diffusers");
    assert_eq!(
        macos["revision"],
        "1abfb95801b7bd8f952083ebf80b93448ddb0ce4"
    );
    let windows = download_for("windows");
    assert_eq!(windows["repo"], "linoyts/Wan2.2-VACE-Fun-14B-diffusers");
    assert_eq!(windows["revision"], macos["revision"]);
    assert_eq!(
        download_for("linux")["repo"],
        "linoyts/Wan2.2-VACE-Fun-14B-diffusers",
        "Linux rides the same dedicated VACE-Fun checkpoint as Windows"
    );
    for download in downloads {
        assert_eq!(download["provider"], "huggingface");
        assert_ne!(
            download["repo"], "alibaba-pai/Wan2.2-VACE-Fun-A14B",
            "must not point at the raw VideoX-Fun repo (it does not load via diffusers/native)"
        );
    }

    // Native-only: an MLX block, and NO Torch GGUF quantization variants.
    assert!(model["mlx"].is_object(), "native MLX engine block present");
    assert!(
        model["mlx"]["minMemoryGb"].as_u64().unwrap_or(0) >= 64,
        "dual 14B needs a substantial memory floor"
    );
    assert!(
        model.get("quantization").is_none(),
        "native-first: no Torch GGUF quantization block"
    );
}

#[test]
fn shipped_hugging_face_downloads_have_immutable_selected_revisions() {
    use sceneworks_core::model_artifacts::artifact_selection::{
        is_supported_model_download, selected_model_artifact_closure,
    };

    let manifest = sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc")
        .expect("shipped model manifest");
    let models = manifest["models"].as_array().expect("models array");
    for model in models {
        for download in model["downloads"].as_array().into_iter().flatten() {
            if !is_supported_model_download(download) || download["provider"] != "huggingface" {
                continue;
            }
            let revision = download["revision"].as_str().unwrap_or_default();
            assert!(
                revision.len() == 40 && revision.bytes().all(|byte| byte.is_ascii_hexdigit()),
                "{}/{} has no immutable publisher revision",
                model["id"],
                download["repo"]
            );
        }
    }

    for (id, platform, tier, repo, revision) in [
        (
            "svd",
            "macos",
            None,
            "stabilityai/stable-video-diffusion-img2vid-xt",
            "9e43909513c6714f1bc78bcb44d96e733cd242aa",
        ),
        (
            "wan_2_2",
            "windows",
            Some("bf16"),
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "b8fff7315c768468a5333511427288870b2e9635",
        ),
        (
            "wan_2_2_i2v_14b",
            "linux",
            Some("bf16"),
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "596658fd9ca6b7b71d5057529bbf319ecbc61d74",
        ),
        (
            "wan_2_2_vace_fun_14b",
            "macos",
            None,
            "linoyts/Wan2.2-VACE-Fun-14B-diffusers",
            "1abfb95801b7bd8f952083ebf80b93448ddb0ce4",
        ),
        (
            "wan_2_2_vace_fun_14b",
            "windows",
            None,
            "linoyts/Wan2.2-VACE-Fun-14B-diffusers",
            "1abfb95801b7bd8f952083ebf80b93448ddb0ce4",
        ),
    ] {
        let model = models
            .iter()
            .find(|model| model["id"] == id)
            .expect("shipped model");
        let selected = selected_model_artifact_closure(model, platform, tier);
        let primary = selected["downloads"]
            .as_array()
            .expect("selected downloads")
            .iter()
            .find(|row| row["coRequisite"] != true)
            .expect("selected primary");
        assert_eq!(primary["repo"], repo, "{id}/{platform}/{tier:?}");
        assert_eq!(primary["revision"], revision, "{id}/{platform}/{tier:?}");
    }
}

#[test]
fn builtin_manifest_registers_wan_a14b_lightning_corequisite() {
    // sc-10030 (epic 8506): both A14B MoE video models use the 4-step lightx2v Lightning distill by
    // default. As of sc-10047 Lightning is a DEFAULT-ON toggle (`advanced.lightning`) rather than
    // mandatory — a job can opt out and run the native multi-step CFG recipe — but the default path
    // still applies the high/low pair (wan_sampling → 4-step/CFG-off; resolve_wan_adapters prepends the
    // pair when the toggle is on). So it must still install as a macOS `coRequisite` so the model
    // manager provisions it and install_state gates on it — without this the default gen errors "not
    // downloaded — fetch it via the model manager". The subdir is per-architecture, NOT cross-compatible.
    let manifest_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../config/manifests/builtin.models.jsonc");
    let raw = std::fs::read_to_string(&manifest_path).expect("read builtin.models.jsonc");
    let manifest: Value =
        serde_json::from_str(&strip_jsonc_comments(&raw)).expect("parse builtin.models.jsonc");
    let models = manifest["models"].as_array().expect("models array");

    // (engine id, expected per-architecture Lightning subdir prefix)
    let cases = [
        (
            "wan_2_2_t2v_14b",
            "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1",
        ),
        (
            "wan_2_2_i2v_14b",
            "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1",
        ),
    ];
    for (model_id, subdir) in cases {
        let model = models
            .iter()
            .find(|entry| entry["id"] == model_id)
            .unwrap_or_else(|| panic!("{model_id} is registered in the catalog"));
        let downloads = model["downloads"].as_array().expect("downloads array");
        let lightning = downloads
            .iter()
            .find(|download| download["coRequisite"] == Value::Bool(true))
            .unwrap_or_else(|| panic!("{model_id} declares a Lightning coRequisite"));
        assert_eq!(lightning["provider"], "huggingface");
        assert_eq!(
            lightning["repo"], "lightx2v/Wan2.2-Lightning",
            "{model_id} coRequisite points at the lightx2v Lightning repo"
        );
        // macOS-only because this co-requisite is consumed by the native MLX path.
        let platforms: Vec<&str> = lightning["platforms"]
            .as_array()
            .expect("coRequisite platforms array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(
            platforms,
            vec!["macos"],
            "{model_id} Lightning is macOS-only"
        );
        // Exactly the per-architecture high/low pair — nothing cross-compatible, no preview assets.
        let files: Vec<&str> = lightning["files"]
            .as_array()
            .expect("coRequisite files array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(
            files,
            vec![
                format!("{subdir}/high_noise_model.safetensors").as_str(),
                format!("{subdir}/low_noise_model.safetensors").as_str(),
            ],
            "{model_id} fetches exactly its per-architecture Lightning pair"
        );
        // A coRequisite is never a selectable quant tier.
        assert!(
            lightning.get("variant").is_none(),
            "{model_id} Lightning coRequisite is not a quant tier"
        );
    }
}

#[test]
fn builtin_manifest_pins_chatterbox_companion_corequisites() {
    // sc-13541 (epic 13400 / E1 follow-up): the chatterbox_tts generator resolves two companion
    // weights at generate() time via pinned-SHA `hf_get_pinned` fetches, NOT from its snapshot dir —
    // the ve.safetensors speaker embedder (ResembleAI/chatterbox @ 5bb1f6ee…) and the PerTh
    // watermarker (SceneWorks/perth-implicit @ 80b60f9c…; generate() ALWAYS watermarks, so a missing
    // PerTh weight is a hard error). Both must install as `coRequisite` downloads pinned to the EXACT
    // full 40-hex commit SHA the resolver uses: `hf_get_pinned` refuses a branch/tag/short SHA and
    // reads `models--<org>--<name>/snapshots/<sha>/`, so a main-branch predownload lands in the wrong
    // snapshot and offline generation fails. This test guards both the presence AND the exact pinned
    // revisions (a SHA drift here silently reintroduces the offline gap this story closed).
    let manifest_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../config/manifests/builtin.models.jsonc");
    let raw = std::fs::read_to_string(&manifest_path).expect("read builtin.models.jsonc");
    let manifest: Value =
        serde_json::from_str(&strip_jsonc_comments(&raw)).expect("parse builtin.models.jsonc");
    let models = manifest["models"].as_array().expect("models array");
    let chatterbox = models
        .iter()
        .find(|entry| entry["id"] == "chatterbox_tts")
        .expect("chatterbox_tts is registered in the catalog");
    let downloads = chatterbox["downloads"].as_array().expect("downloads array");

    // The primary download (the three files the generator loads from its snapshot dir) is NOT a
    // co-requisite. Under the F-029 pin migration (sc-13685) it now carries the SAME pinned SHA the
    // inference runtime self-fetches — `5bb1f6ee…`, the exact commit the `voice_embedding` coReq in
    // this same ResembleAI/chatterbox repo already pins — so an offline install lands the primary in
    // the snapshot dir the resolver reads. A SHA drift here reopens the offline gap this story closed.
    let primary = downloads
        .iter()
        .find(|download| download.get("coRequisite").and_then(Value::as_bool) != Some(true))
        .expect("chatterbox_tts has a primary download");
    assert_eq!(primary["repo"], "ResembleAI/chatterbox");
    let primary_revision = primary["revision"]
        .as_str()
        .expect("the primary chatterbox download pins a revision (F-029 migration, sc-13685)");
    assert_eq!(
        primary_revision, "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
        "the primary chatterbox download must pin the F-029 revision (sc-13685) the runtime self-fetches"
    );

    // (repo, file, expected full-SHA revision) for each companion co-requisite. The SHAs are the exact
    // pins in the inference resolvers at the SceneWorks-pinned inference commit:
    //   ve   -> candle_audio_chatterbox_ve::{HUB_REPO, HUB_REVISION}      (crates/audio/candle-audio-chatterbox-ve/src/model.rs)
    //   perth-> candle_audio_chatterbox::perth::{PERTH_HUB_REPO, PERTH_HUB_REVISION} (crates/audio/candle-audio-chatterbox/src/perth.rs)
    // This test hardcodes them (it cannot link the git-dep consts), so a drift between the manifest and
    // the resolver still needs the offline DoD smoke (voiceclone_smoke.rs) to catch it end to end.
    let cases = [
        (
            "ResembleAI/chatterbox",
            "ve.safetensors",
            "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
        ),
        (
            "SceneWorks/perth-implicit",
            "perth_implicit.safetensors",
            "80b60f9caead09b8d3b512bda0b24038f28c08ec",
        ),
    ];
    let co_requisites: Vec<&Value> = downloads
        .iter()
        .filter(|download| download.get("coRequisite").and_then(Value::as_bool) == Some(true))
        .collect();
    assert_eq!(
        co_requisites.len(),
        cases.len(),
        "chatterbox_tts declares exactly the ve + PerTh companion co-requisites"
    );
    for (repo, file, sha) in cases {
        let entry = co_requisites
            .iter()
            .find(|download| download["repo"] == repo && download["files"][0] == file)
            .unwrap_or_else(|| panic!("chatterbox_tts declares the {repo} / {file} co-requisite"));
        assert_eq!(entry["provider"], "huggingface");
        let files: Vec<&str> = entry["files"]
            .as_array()
            .expect("co-requisite files array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(
            files,
            vec![file],
            "{repo} co-requisite fetches exactly the one companion weight"
        );
        let revision = entry["revision"]
            .as_str()
            .unwrap_or_else(|| panic!("{repo} co-requisite pins a revision"));
        assert_eq!(
            revision, sha,
            "{repo} co-requisite must pin the exact SHA the runtime's hf_get_pinned resolves"
        );
        // hf_get_pinned rejects anything but a full 40-hex commit SHA, so a short/branch revision would
        // resolve online but hard-fail offline — assert the shape the resolver requires.
        assert_eq!(
            revision.len(),
            40,
            "{repo} revision must be a full commit SHA"
        );
        assert!(
            revision.chars().all(|c| c.is_ascii_hexdigit()),
            "{repo} revision must be a hex commit SHA"
        );
        // A co-requisite is never a selectable quant tier, and it must be fetched on every platform the
        // model supports (candle-native everywhere), matching the primary download's platform set.
        assert!(
            entry.get("variant").is_none(),
            "{repo} co-requisite is not a quant tier"
        );
        let platforms: Vec<&str> = entry["platforms"]
            .as_array()
            .expect("co-requisite platforms array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(
            platforms,
            vec!["macos", "windows", "linux"],
            "{repo} co-requisite installs on every platform"
        );
    }
}

#[test]
fn builtin_manifest_registers_the_joycaption_model() {
    // sc-5620: the native captioner (caption_jobs.rs, the training_caption job) resolves an
    // already-cached HF snapshot via the same resolve_app_managed_model_dir seam and does NOT
    // auto-download. JoyCaption must be a provisionable catalog artifact (same gap as sc-5605's
    // prompt_refine). Guards the entry + repo == caption_jobs::JOY_CAPTION_MODEL + the cache path.
    let manifest_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../config/manifests/builtin.models.jsonc");
    let raw = std::fs::read_to_string(&manifest_path).expect("read builtin.models.jsonc");
    let manifest: Value =
        serde_json::from_str(&strip_jsonc_comments(&raw)).expect("parse builtin.models.jsonc");
    let model = manifest["models"]
        .as_array()
        .expect("models array")
        .iter()
        .find(|entry| entry["id"] == "joycaption_beta_one")
        .expect("joycaption_beta_one is registered in the catalog");
    assert_eq!(model["type"], "utility");
    let download = model["downloads"]
        .as_array()
        .and_then(|downloads| downloads.first())
        .expect("a download entry");
    assert_eq!(download["provider"], "huggingface");
    // Must match the worker's JOY_CAPTION_MODEL (caption_jobs.rs) — the string the worker passes
    // to huggingface_snapshot_dir.
    assert_eq!(
        download["repo"], "fancyfeast/llama-joycaption-beta-one-hf-llava",
        "manifest repo must match the worker's JOY_CAPTION_MODEL"
    );
    assert_eq!(
        model["paths"]["model"],
        "${HF_CACHE}/fancyfeast/llama-joycaption-beta-one-hf-llava"
    );
}

#[tokio::test]
async fn lora_import_records_trigger_words_and_notes() {
    // epic 10328: the import request carries trigger keywords + usage notes, and both
    // land on the queued manifest entry the worker later persists.
    let temp_dir = tempfile::tempdir().expect("temp dir");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, job) = request(
        app,
        "POST",
        "/api/v1/loras/import",
        json!({
            "repo": "owner/lora",
            "name": "Keyworded LoRA",
            "files": ["adapter.safetensors"],
            "triggerWords": ["sksStyle", "neon"],
            "notes": "Combine sksStyle with neon; keep weight <= 0.7."
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let entry = &job["payload"]["manifestEntry"];
    assert_eq!(entry["triggerWords"], json!(["sksStyle", "neon"]));
    assert_eq!(
        entry["notes"],
        "Combine sksStyle with neon; keep weight <= 0.7."
    );
}

#[tokio::test]
async fn update_lora_edits_trigger_words_and_notes() {
    // epic 10328: PATCH /api/v1/loras/:id edits keywords/notes after import, supports
    // partial updates, and the edit surfaces in the catalog listing.
    let temp_dir = tempfile::tempdir().expect("temp dir");
    let settings = test_settings(&temp_dir);
    let manifest_dir = settings.config_dir.join("manifests");
    std::fs::create_dir_all(&manifest_dir).expect("manifest dir");
    std::fs::write(
        manifest_dir.join("user.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [
            { "id": "my_lora", "name": "My LoRA", "family": "z-image",
              "triggerWords": ["old"], "notes": "",
              "source": { "provider": "local", "path": "loras/my_lora.safetensors" } }
        ] }"#,
    )
    .expect("seed manifest");

    let app = create_app(settings).expect("app creates");

    // Full update.
    let (status, updated) = request(
        app.clone(),
        "PATCH",
        "/api/v1/loras/my_lora?scope=global",
        json!({ "triggerWords": ["fresh", "tokens"], "notes": "use at 0.8" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(updated["triggerWords"], json!(["fresh", "tokens"]));
    assert_eq!(updated["notes"], "use at 0.8");

    // Partial update (only notes) leaves the keywords untouched.
    let (status, updated) = request(
        app.clone(),
        "PATCH",
        "/api/v1/loras/my_lora?scope=global",
        json!({ "notes": "revised note" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(updated["triggerWords"], json!(["fresh", "tokens"]));
    assert_eq!(updated["notes"], "revised note");

    // The edit is reflected in GET /api/v1/loras.
    let (status, loras) = request(app, "GET", "/api/v1/loras", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    let entry = loras
        .as_array()
        .expect("catalog is an array")
        .iter()
        .find(|item| item["id"] == "my_lora")
        .expect("seeded LoRA present");
    assert_eq!(entry["triggerWords"], json!(["fresh", "tokens"]));
    assert_eq!(entry["notes"], "revised note");
}

/// A minimal complete safetensors with the given `__metadata__` and F32 `[1]` tensors.
fn write_stamped_safetensors(path: &std::path::Path, metadata: Value, keys: &[String]) {
    let mut object = serde_json::Map::new();
    object.insert("__metadata__".to_owned(), metadata);
    for key in keys {
        object.insert(
            key.clone(),
            json!({"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}),
        );
    }
    let header = serde_json::to_vec(&Value::Object(object)).expect("header serializes");
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&[0u8; 4]);
    std::fs::write(path, bytes).expect("adapter writes");
}

/// sc-24163 (epic 24107 E10): a stored LoRA whose file does not resolve a family can be assigned
/// one in place via PATCH, and the job gate then uses it. A file that DOES resolve keeps its
/// detected family (PATCH refused, naming it), and an unknown family id is refused.
#[tokio::test]
async fn update_lora_assigns_a_family_only_when_the_header_is_unresolved() {
    let temp_dir = tempfile::tempdir().expect("temp dir");
    let settings = test_settings(&temp_dir);
    let manifest_dir = settings.config_dir.join("manifests");
    std::fs::create_dir_all(&manifest_dir).expect("manifest dir");
    // The shipped model catalog (read from disk in production), so both Qwen rows exist.
    let builtin_models = sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS
        .iter()
        .find(|(name, _)| *name == "builtin.models.jsonc")
        .map(|(_, contents)| *contents)
        .expect("builtin.models.jsonc embedded");
    std::fs::write(manifest_dir.join("builtin.models.jsonc"), builtin_models)
        .expect("seed builtin models");
    let lora_dir = temp_dir.path().join("data/loras");
    std::fs::create_dir_all(&lora_dir).expect("lora dir");
    // Bare ai-toolkit `qwen_image` stamp, attention-only keys inside 2.1's 32 blocks: unresolved.
    let attention: Vec<String> = (0..32)
        .map(|block| format!("transformer.transformer_blocks.{block}.attn.to_q.lora_A.weight"))
        .collect();
    write_stamped_safetensors(
        &lora_dir.join("unresolved.safetensors"),
        json!({ "ss_base_model_version": "qwen_image" }),
        &attention,
    );
    // The same keys stamped for 2512 explicitly: resolves to qwen-image.
    write_stamped_safetensors(
        &lora_dir.join("resolved.safetensors"),
        json!({ "ss_base_model_version": "Qwen-Image-2512" }),
        &attention,
    );
    std::fs::write(
        manifest_dir.join("user.loras.jsonc"),
        r#"{ "schemaVersion": 1, "loras": [
            { "id": "unresolved_lora", "name": "Unresolved",
              "source": { "provider": "local", "path": "loras/unresolved.safetensors" } },
            { "id": "resolved_lora", "name": "Resolved", "family": "qwen-image",
              "source": { "provider": "local", "path": "loras/resolved.safetensors" } },
            { "id": "missing_lora", "name": "Not downloaded",
              "source": { "provider": "local", "path": "loras/not-there.safetensors" } }
        ] }"#,
    )
    .expect("seed manifest");
    let app = create_app(settings).expect("app creates");

    // No inspectable header (here: not installed yet) means the family cannot be called
    // unresolved yet, so assignment is refused (typed) rather than recorded uninspected. The
    // installed-but-unreadable arm is pinned by `family_assignment_needs_an_inspected_header`.
    for (id, expect_installed) in [("missing_lora", false)] {
        let (status, loras) = request(app.clone(), "GET", "/api/v1/loras", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        let row = loras
            .as_array()
            .expect("catalog array")
            .iter()
            .find(|item| item["id"] == id)
            .unwrap_or_else(|| panic!("{id} listed"))
            .clone();
        assert_eq!(
            row["installState"] == "installed",
            expect_installed,
            "precondition for {id}: {row}"
        );
        let (status, refusal) = request(
            app.clone(),
            "PATCH",
            &format!("/api/v1/loras/{id}?scope=global"),
            json!({ "family": "qwen-image-2-1" }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{id}: {refusal}");
        assert_eq!(
            refusal["code"], "lora_family_not_inspectable",
            "{id}: {refusal}"
        );
    }

    // Unknown family id → refused, typed.
    let (status, refusal) = request(
        app.clone(),
        "PATCH",
        "/api/v1/loras/unresolved_lora?scope=global",
        json!({ "family": "not-a-family" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refusal}");
    assert_eq!(refusal["code"], "lora_family_unknown", "{refusal}");

    // Header resolves → assignment refused, naming the detected family.
    let (status, refusal) = request(
        app.clone(),
        "PATCH",
        "/api/v1/loras/resolved_lora?scope=global",
        json!({ "family": "qwen-image-2-1" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refusal}");
    assert_eq!(refusal["code"], "lora_family_detected", "{refusal}");
    assert!(
        refusal["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("a qwen-image adapter")),
        "{refusal}"
    );

    // Unresolved → assigned qwen-image-2-1 and persisted.
    let (status, updated) = request(
        app.clone(),
        "PATCH",
        "/api/v1/loras/unresolved_lora?scope=global",
        json!({ "family": "qwen-image-2-1" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{updated}");
    assert_eq!(updated["family"], "qwen-image-2-1");

    let (status, loras) = request(app.clone(), "GET", "/api/v1/loras", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let catalog = loras.as_array().expect("catalog array").clone();
    let entry = catalog
        .iter()
        .find(|item| item["id"] == "unresolved_lora")
        .expect("assigned LoRA listed");
    assert_eq!(
        crate::loras::lora_families(entry),
        vec!["qwen-image-2-1".to_owned()]
    );
    let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let models = models.as_array().expect("models array").clone();
    let attached = [json!({ "id": "unresolved_lora", "weight": 1.0 })];
    crate::validate_lora_specs_for_model(
        &models,
        &catalog,
        "qwen_image_2_1",
        &attached,
        false,
        "LoRA",
    )
    .expect("the assigned 2.1 LoRA is accepted on qwen_image_2_1");
    let error = crate::validate_lora_specs_for_model(
        &models,
        &catalog,
        "qwen_image",
        &attached,
        false,
        "LoRA",
    )
    .expect_err("the assigned 2.1 LoRA is refused on the 2512 model");
    assert!(
        error.detail.contains("a qwen-image-2-1 adapter")
            && error.detail.contains("loads qwen-image adapters"),
        "the refusal names both families: {}",
        error.detail
    );
}

/// epic 10451 / sc-10452: with an operator-configured external root, the LoRAs in a
/// ComfyUI `models/loras` tree are surfaced by `GET /api/v1/loras` — read in place,
/// never copied — and are read-only: not removable, and `DELETE` refuses them. We
/// borrowed the user's file; we must not offer to destroy it.
#[tokio::test]
async fn external_root_loras_are_listed_read_only() {
    let temp_dir = tempfile::tempdir().expect("temp dir");
    let comfy_root = temp_dir.path().join("ComfyUI").join("models");
    // Nested, like the real tree (`loras/Wan/…`).
    let adapter = comfy_root
        .join("loras")
        .join("Wan")
        .join("detailz-wan.safetensors");
    write_comfy_wan_adapter(&adapter);

    let mut settings = test_settings(&temp_dir);
    settings.external_model_roots = vec![comfy_root];
    let app = create_app(settings).expect("app creates");

    let (status, loras) = request(app.clone(), "GET", "/api/v1/loras", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let external = loras
        .as_array()
        .expect("loras array")
        .iter()
        .find(|lora| lora["scope"] == "external")
        .expect("the ComfyUI adapter is surfaced");

    assert_eq!(external["name"], "Wan/detailz-wan");
    assert_eq!(external["family"], "wan-video");
    assert_eq!(external["installState"], "installed");
    // Read in place: the catalog points at the operator's own file, not a copy.
    assert_eq!(
        external["installedPath"].as_str().expect("installedPath"),
        adapter
            .canonicalize()
            .expect("canonicalize")
            .display()
            .to_string()
    );
    // Never offer to delete a file we do not own.
    assert_eq!(external["removable"], false);

    let id = external["id"].as_str().expect("id");
    assert!(id.starts_with("external_"), "ids are namespaced: {id}");

    // sc-24163: assigning a family is refused too, and the refusal says how to get one.
    let (status, refusal) = request(
        app.clone(),
        "PATCH",
        &format!("/api/v1/loras/{id}?scope=external"),
        json!({ "family": "wan-video" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refusal}");
    assert!(
        refusal["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("Import a copy to choose its family")),
        "{refusal}"
    );

    let (status, _) = request(
        app,
        "DELETE",
        &format!("/api/v1/loras/{id}?scope=external"),
        Value::Null,
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "deleting an external LoRA must be refused"
    );
}

/// The feature is off unless an operator opts in: with no external roots configured
/// (the default), the catalog is exactly what the manifests declare.
#[tokio::test]
async fn no_external_roots_leaves_the_lora_catalog_unchanged() {
    let temp_dir = tempfile::tempdir().expect("temp dir");
    let comfy_root = temp_dir.path().join("ComfyUI").join("models");
    write_comfy_wan_adapter(&comfy_root.join("loras").join("ignored.safetensors"));

    // Settings default to no external roots; the tree above is simply not looked at.
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, loras) = request(app, "GET", "/api/v1/loras", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        !loras
            .as_array()
            .expect("loras array")
            .iter()
            .any(|lora| lora["scope"] == "external"),
        "no external rows without an operator-configured root"
    );
}

/// sc-10452: the whole point of detecting a family on a scanned adapter is that the
/// existing compatibility gate then treats it exactly like a manifest LoRA. Nothing
/// declares `families` on an external row — `families_from_value_chain` falls back to
/// the singular `family` key and normalizes it — so assert the gate end-to-end rather
/// than trusting that fallback to survive a refactor.
#[test]
fn external_lora_family_is_detected_and_gates_model_compatibility() {
    let temp_dir = tempfile::tempdir().expect("temp dir");
    let comfy_root = temp_dir.path().join("models");
    write_comfy_wan_adapter(
        &comfy_root
            .join("loras")
            .join("Wan")
            .join("detailz-wan.safetensors"),
    );

    let mut cache = crate::external_loras::ExternalLoraCache::default();
    let catalog =
        crate::external_loras::scan_external_loras(std::slice::from_ref(&comfy_root), &mut cache);
    let lora = catalog.first().expect("one scanned adapter");
    // Read from the tensor keys, not the filename or folder.
    assert_eq!(lora["family"], "wan-video");

    let lora_id = lora["id"].as_str().expect("id").to_owned();
    let attached = vec![json!({ "id": lora_id, "weight": 0.8 })];

    // A Wan model accepts it: the detected family matches `loraCompatibility.families`.
    let wan = vec![json!({
        "id": "wan_2_2",
        "loraCompatibility": { "families": ["wan-video"], "types": ["style"] }
    })];
    let accepted =
        crate::validate_lora_specs_for_model(&wan, &catalog, "wan_2_2", &attached, false, "LoRA")
            .expect("a wan-video adapter is compatible with a wan-video model");
    assert_eq!(accepted.len(), 1);

    // A Z-Image model rejects the same adapter, naming the detected family.
    let z_image = vec![json!({
        "id": "z_image_turbo",
        "loraCompatibility": { "families": ["z-image"], "types": ["style"] }
    })];
    let error = crate::validate_lora_specs_for_model(
        &z_image,
        &catalog,
        "z_image_turbo",
        &attached,
        false,
        "LoRA",
    )
    .expect_err("a wan-video adapter is not compatible with a z-image model");
    assert!(
        error.detail.contains("wan-video"),
        "the rejection names the detected family: {}",
        error.detail
    );
}

/// sc-10452: an adapter whose family the detector cannot identify (in the real tree:
/// an LLM LoRA, and the ComfyUI Qwen-Image adapters of sc-10506) is still LISTED —
/// the user pointed us at the folder and deserves to see we found the file — but the
/// API **fails closed** when one is attached to a generation. We will not guess a
/// family and load arbitrary tensors into a model.
#[test]
fn external_lora_without_a_detected_family_is_refused_at_job_create() {
    let temp_dir = tempfile::tempdir().expect("temp dir");
    let comfy_root = temp_dir.path().join("models");
    let adapter = comfy_root.join("loras").join("mystery.safetensors");
    std::fs::create_dir_all(adapter.parent().expect("parent")).expect("mkdir");
    write_test_safetensors_with_keys(&adapter, &["some.unknown.tensor".to_owned()]);

    let mut cache = crate::external_loras::ExternalLoraCache::default();
    let catalog =
        crate::external_loras::scan_external_loras(std::slice::from_ref(&comfy_root), &mut cache);

    // Listed, installed, but carrying no family.
    let lora = catalog.first().expect("the adapter is still surfaced");
    assert_eq!(lora["installState"], "installed");
    assert!(lora.get("family").is_none(), "no family could be detected");

    let attached = vec![json!({ "id": lora["id"].as_str().expect("id"), "weight": 0.8 })];
    let models = vec![json!({
        "id": "wan_2_2",
        "loraCompatibility": { "families": ["wan-video"], "types": ["style"] }
    })];

    let error = crate::validate_lora_specs_for_model(
        &models, &catalog, "wan_2_2", &attached, false, "LoRA",
    )
    .expect_err("an unidentifiable adapter must not be loaded into a model");
    assert!(
        error.detail.contains("no declared family"),
        "the refusal explains why: {}",
        error.detail
    );
}

// --------------------------------------------------------------------------------------------
// sc-17227 — the license-acknowledgment gate, enforced SERVER-SIDE.
//
// The web client refuses an unacknowledged download at `createModelDownloadJob`, but that code
// only runs in the client. This endpoint is reachable from a browser on another machine (the
// remote-access lane, epic 4484), from a workflow envelope's suggested action, and from curl —
// none of which any client-side check binds.
//
// This is newly load-bearing because MiniMax-H3 is the first model whose acknowledgment is the
// ONLY gate: every previously gated model also needed a Hugging Face credential, and HF answers
// 401 without one, so unacknowledged weights never landed. `MiniMaxAI/MiniMax-H3` is a PUBLIC
// repo. Refuse here or the weights arrive.
// --------------------------------------------------------------------------------------------

/// The OS this test process is NOT running on, so a download row tagged with it is guaranteed to
/// be stripped by `retain_downloads_for_os` on whichever host runs the suite (sc-17227). Used to
/// prove the licence-repo index reads the UNFILTERED manifest: every real MiniMax-H3 row is
/// `platforms: ["macos"]`, so an index built from the OS-filtered catalog snapshot would be empty
/// — and the gate absent — on Linux and Windows.
const FOREIGN_DOWNLOAD_OS: &str = if cfg!(target_os = "macos") {
    "linux"
} else {
    "macos"
};

/// Seed a catalog with one acknowledgment-gated entry and one ordinary one, so every assertion
/// below can be made against the SAME app instance.
///
/// Shaped like the real `minimax_h3`: the tier artifact comes from the SceneWorks re-host, while
/// the shared text-encoder/VAE floor is a CO-REQUISITE row pointing at MiniMax's own
/// `MiniMaxAI/MiniMax-H3`. That co-requisite repo is the one the review's bypass named, and it is
/// platform-tagged for the OS this process is not on — so a gate that only saw primary rows, or
/// only saw this host's rows, fails the assertions below.
///
/// `shared_repo_model` is the case the SHIPPED catalog does not currently contain and the typed
/// route's model-id gate could not see (sc-17227): an entry that does NOT declare
/// `requiresLicenseAcknowledgment` but whose primary download names the restricted repo. That is
/// the shared-co-requisite shape the manifest already uses for other families, so it is one
/// authoring decision away rather than hypothetical. Its download rows carry NO `platforms`, so
/// they survive `retain_downloads_for_os` on every host and the bypass is constructible wherever
/// the suite runs. It also carries an UNRESTRICTED co-requisite, because the route queues every
/// co-requisite job before the primary: a gate placed after that loop would refuse the primary
/// while the co-requisite was already enqueued, and the "nothing was queued" assertion is what
/// catches it.
///
/// The LoRA catalog is seeded for the same reason on the LoRA side: `restricted_lora` names the
/// restricted repo in its `source.repo`, which `POST /api/v1/loras/:id/download` resolves and
/// fetches.
fn write_license_acknowledgment_catalog(config_dir: &std::path::Path) {
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        format!(
            r#"
            {{
              "schemaVersion": 1,
              "models": [
                {{
                  "id": "minimax_h3",
                  "name": "MiniMax-H3",
                  "type": "video",
                  "family": "minimax-h3",
                  "requiresLicenseAcknowledgment": true,
                  "licenseUrl": "https://huggingface.co/MiniMaxAI/MiniMax-H3",
                  "downloads": [
                    {{ "provider": "huggingface", "repo": "SceneWorks/minimax-h3-mlx", "files": ["q4/transformer/*"] }},
                    {{ "provider": "huggingface", "repo": "MiniMaxAI/MiniMax-H3", "coRequisite": true, "componentId": "text_encoder", "subdir": "text_encoder", "files": ["text_encoder/*"], "platforms": ["{FOREIGN_DOWNLOAD_OS}"] }}
                  ]
                }},
                {{
                  "id": "shared_repo_model",
                  "name": "Shares the restricted repo",
                  "type": "video",
                  "family": "shared-repo",
                  "downloads": [
                    {{ "provider": "huggingface", "repo": "MiniMaxAI/MiniMax-H3", "files": ["*.safetensors"] }},
                    {{ "provider": "huggingface", "repo": "owner/shared-repo-companion", "coRequisite": true, "componentId": "companion", "subdir": "companion", "files": ["companion/*"] }}
                  ]
                }},
                {{
                  "id": "plain_model",
                  "name": "Plain",
                  "type": "image",
                  "family": "plain",
                  "downloads": [
                    {{ "provider": "huggingface", "repo": "owner/plain", "files": ["*.safetensors"] }}
                  ]
                }}
              ]
            }}
            "#
        ),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(config_dir);
    // Overwrites the empty `builtin.loras.jsonc` the helper above wrote.
    std::fs::write(
        config_dir.join("builtin.loras.jsonc"),
        r#"
        {
          "schemaVersion": 1,
          "loras": [
            {
              "id": "restricted_lora",
              "name": "Restricted LoRA",
              "family": "minimax-h3",
              "source": {
                "provider": "huggingface",
                "repo": "MiniMaxAI/MiniMax-H3",
                "file": "adapter_model.safetensors"
              }
            },
            {
              "id": "plain_lora",
              "name": "Plain LoRA",
              "family": "plain",
              "source": {
                "provider": "huggingface",
                "repo": "owner/plain-lora",
                "file": "adapter_model.safetensors"
              }
            }
          ]
        }
        "#,
    )
    .expect("builtin loras writes");
}

/// The raw-queue body the review used to walk past the typed route's 403. `requestedGpu` is a
/// required field of `JobCreateRequest`, so it is present here but carries no meaning for a
/// download.
fn raw_model_download_job(repo: &str) -> Value {
    json!({
        "type": "model_download",
        "requestedGpu": "auto",
        "payload": { "repo": repo, "files": ["*.safetensors"] }
    })
}

#[tokio::test]
async fn license_acknowledgment_model_download_is_refused_without_the_acknowledgment() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    write_license_acknowledgment_catalog(&config_dir);

    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    // A body that predates the field — exactly what an older client, a workflow envelope's
    // suggested action, or a bare curl sends.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/models/minimax_h3/download",
        json!({ "requestedGpu": "auto" }),
    )
    .await;
    // Assert WHICH refusal, not merely that it errored: the machine-readable code is what a client
    // keys off, and the status distinguishes "not allowed" from a 400 malformed body.
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(body["code"], "license_acknowledgment_required");
    assert!(
        body["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("requires accepting its license")),
        "the refusal must say what to do: {body:?}",
    );

    // An explicit `false` is refused the same way — the field is an assertion, and denying it is
    // not a way in.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/models/minimax_h3/download",
        json!({ "requestedGpu": "auto", "licenseAcknowledged": false }),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(body["code"], "license_acknowledgment_required");

    // Nothing was queued: the refusal happens before any job is created, so a rejected request
    // leaves no download the worker could pick up.
    let (_, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert!(
        jobs.as_array().expect("jobs is an array").is_empty(),
        "a refused download must enqueue nothing: {jobs:?}",
    );
}

#[tokio::test]
async fn license_acknowledgment_model_download_proceeds_once_asserted() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    write_license_acknowledgment_catalog(&config_dir);

    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/models/minimax_h3/download",
        json!({ "requestedGpu": "auto", "licenseAcknowledged": true }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(
        job["payload"]["repo"],
        registered_minimax_primary("minimax_h3", "q4")["repo"]
    );

    // The gate is scoped to the entries that declare it. A model with no license requirement must
    // still download from a body that says nothing about a license — otherwise this would be a
    // blanket new requirement on every download in the product.
    let (status, job) = request(
        app,
        "POST",
        "/api/v1/models/plain_model/download",
        json!({ "requestedGpu": "auto" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(job["payload"]["repo"], "owner/plain");
}

/// What the `licenseAcknowledged` STAMP on a queued payload means (sc-17227 review MINOR 3).
///
/// The stamp is keyed on `model_requires_license_acknowledgment(model) || license_acknowledged` —
/// the caller's own assertion is enough on its own, so it is written even when NO gate fired. That
/// is deliberate and load-bearing: the repo gate catches an entry with no flag whose download names
/// a repo a flagged entry declares, and a flag-keyed stamp would write nothing for exactly that
/// shape, so the RETRY of an authorized download would then be refused by the repo gate reading its
/// own stored `repo`.
///
/// The cost of that choice is that the stamp records "the caller asserted this", not "a gate fired
/// and was satisfied". Pinned here on the case that isolates the difference — an entry the gate has
/// no interest in at all, downloaded with the assertion volunteered — so the stamp's meaning cannot
/// drift into being read as evidence of a gate.
#[tokio::test]
async fn license_acknowledgment_stamp_records_the_assertion_even_when_no_gate_fired() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    write_license_acknowledgment_catalog(&config_dir);

    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    // Non-vacuity, derived from the gate's OWN input — the manifest the route reads — rather than
    // asserted about the fixture: the entry under test must neither declare the flag (the id gate)
    // nor name a repo any FLAGGED entry declares (the repo gate). If either became true the "no
    // gate fired" premise would silently evaporate and the assertion below would prove nothing.
    // Read from the manifest and not `GET /api/v1/models`, because the catalog DTO does not expose
    // `downloads` at all and the repo gate is keyed on exactly those repos.
    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(config_dir.join("builtin.models.jsonc")).expect("manifest reads"),
    )
    .expect("manifest parses");
    let models = manifest["models"].as_array().expect("models is an array");
    let repos = |entry: &Value| -> Vec<String> {
        entry["downloads"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|download| download["repo"].as_str())
            .map(str::to_owned)
            .collect()
    };
    let plain = models
        .iter()
        .find(|item| item["id"] == "plain_model")
        .expect("the unrestricted fixture entry is in the manifest");
    assert!(
        plain.get("requiresLicenseAcknowledgment").is_none(),
        "the unrestricted entry must NOT declare the flag, or the id gate fires and this test no \
         longer isolates the assertion-only path: {plain:?}",
    );
    let plain_repos = repos(plain);
    assert!(
        !plain_repos.is_empty(),
        "the fixture must actually fetch something: {plain:?}",
    );
    for other in models {
        if other["id"] == plain["id"]
            || other.get("requiresLicenseAcknowledgment") != Some(&Value::Bool(true))
        {
            continue;
        }
        for repo in repos(other) {
            assert!(
                !plain_repos.contains(&repo),
                "the unrestricted entry must not share a repo with a flagged entry, or the REPO \
                 gate fires and this is no longer the no-gate case: {repo}",
            );
        }
    }

    // Volunteered by the caller on a download nothing gates.
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/models/plain_model/download",
        json!({ "requestedGpu": "auto", "licenseAcknowledged": true }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job:?}");
    assert_eq!(
        job["payload"][crate::models::LICENSE_ACKNOWLEDGED_PAYLOAD_KEY],
        Value::Bool(true),
        "the stamp carries the caller's assertion verbatim, gate or no gate: {job:?}",
    );

    // And the control that makes the assertion above non-trivial: the SAME entry, the SAME route,
    // without the assertion, must carry no stamp at all. A stamp that appeared unconditionally
    // would satisfy the assertion above while meaning nothing.
    let (status, job) = request(
        app,
        "POST",
        "/api/v1/models/plain_model/download",
        json!({ "requestedGpu": "auto" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job:?}");
    assert!(
        job["payload"]
            .get(crate::models::LICENSE_ACKNOWLEDGED_PAYLOAD_KEY)
            .is_none(),
        "an unrestricted download with no assertion must not be stamped: {job:?}",
    );
}

/// The typed route's gate was MODEL-ID-keyed while every other door is REPO-keyed (sc-17227), so
/// the two doors disagreed about the same weights: `POST /api/v1/models/shared_repo_model/download`
/// fetched `MiniMaxAI/MiniMax-H3` with no acknowledgment, while `POST /api/v1/jobs` naming that
/// repo answered 403. Constructed here rather than argued: `shared_repo_model` carries no
/// `requiresLicenseAcknowledgment`, so the id check cannot fire, and only the repo index refuses
/// it.
#[tokio::test]
async fn license_acknowledgment_typed_download_refuses_a_repo_another_entry_declares() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    write_license_acknowledgment_catalog(&config_dir);

    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    // The entry itself declares nothing, so the model-id gate passes it through. Pinned, so this
    // test cannot start passing because someone flagged the fixture entry instead of fixing the
    // route — that would make the bypass unconstructible and the assertion below vacuous.
    let (_, catalog) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    let entry = catalog
        .as_array()
        .expect("catalog is an array")
        .iter()
        .find(|item| item["id"] == "shared_repo_model")
        .expect("the bypass fixture entry is in the catalog");
    assert!(
        entry.get("requiresLicenseAcknowledgment").is_none(),
        "the bypass entry must NOT declare the flag, or the id gate refuses it and the repo index \
         is never exercised: {entry:?}",
    );

    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/models/shared_repo_model/download",
        json!({ "requestedGpu": "auto" }),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body:?}");
    assert_eq!(
        body["code"], "license_acknowledgment_required",
        "and with the SAME machine-readable code the other doors use: {body:?}",
    );
    assert!(
        body["detail"].as_str().is_some_and(
            |detail| detail.contains("MiniMaxAI/MiniMax-H3") && detail.contains("minimax_h3")
        ),
        "the refusal must name the repo AND the entry that declares it: {body:?}",
    );

    // Nothing queued — not even `shared_repo_model`'s unrestricted co-requisite, which the route
    // enqueues BEFORE the primary. A gate placed after that loop would 403 the primary and still
    // have queued the companion fetch.
    let (_, jobs) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert!(
        jobs.as_array().expect("jobs is an array").is_empty(),
        "a refused download must enqueue nothing, co-requisites included: {jobs:?}",
    );

    // Passing controls in the SAME test, so it cannot pass by being always-red: the assertion
    // opens the restricted entry, and an unrelated entry is untouched.
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/models/shared_repo_model/download",
        json!({ "requestedGpu": "auto", "licenseAcknowledged": true }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job:?}");
    assert_eq!(job["payload"]["repo"], "MiniMaxAI/MiniMax-H3");
    // The explicit assertion permits this submission and remains visible on the queued payload.
    // A replay cannot treat the old assertion as a fresh acceptance of the source owner's terms.
    assert_eq!(
        job["payload"]["licenseAcknowledged"],
        Value::Bool(true),
        "an authorized no-flag gated download must record its acknowledgment: {job:?}",
    );

    let job_id = job["id"].as_str().expect("job id").to_owned();
    let (status, refused) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "no current owner receipt: {refused}"
    );
    assert_eq!(refused["code"], "license_acknowledgment_required");
    let (status, receipt) = request(
        app.clone(),
        "PUT",
        "/api/v1/models/minimax_h3/license-acknowledgment",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{receipt}");
    let (retry_status, retry_job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(
        retry_status,
        StatusCode::CREATED,
        "an authorized no-flag gated download must stay retryable: {retry_job:?}",
    );
    assert_eq!(retry_job["payload"]["repo"], "MiniMaxAI/MiniMax-H3");
    assert_eq!(
        retry_job["payload"]["licenseAcknowledged"],
        Value::Bool(true),
        "and the retry must carry the stamp forward: {retry_job:?}",
    );

    let (status, job) = request(
        app,
        "POST",
        "/api/v1/models/plain_model/download",
        json!({ "requestedGpu": "auto" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job:?}");
    assert_eq!(job["payload"]["repo"], "owner/plain");
    // The stamp is not blanket: an unrestricted download whose caller asserted nothing carries no
    // acknowledgment key, so a future gate cannot read one that was never made.
    assert!(
        job["payload"].get("licenseAcknowledged").is_none(),
        "an unasserted, unrestricted download must not be stamped: {job:?}",
    );
}

#[test]
fn model_download_request_defaults_the_license_acknowledgment_to_false() {
    // sc-17227: the field must default to NOT acknowledged. A `#[serde(default)]` on a `bool` is
    // `false`, and this pins that direction — a default of `true` would let every client that has
    // never heard of the field straight through the gate, which is the failure mode the gate
    // exists to prevent.
    let bare: crate::ModelDownloadRequest = serde_json::from_value(json!({})).expect("bare body");
    assert!(!bare.license_acknowledged);

    let asserted: crate::ModelDownloadRequest =
        serde_json::from_value(json!({ "licenseAcknowledged": true })).expect("acknowledged body");
    assert!(asserted.license_acknowledged);
}

// --------------------------------------------------------------------------------------------
// sc-17227 review — the typed route's 403 was BYPASSABLE, proven live: against one `create_app`
// instance, `POST /api/v1/models/minimax_h3/download` answered 403 while
// `POST /api/v1/jobs {"type":"model_download","payload":{"repo":"MiniMaxAI/MiniMax-H3", …}}`
// answered 201 and queued a job carrying that repo. `run_model_download_job` reads `repo`/`files`/
// `revision` verbatim with no catalog lookup, so the weights would have landed.
//
// The fix enforces where the JOB is created, keyed on the payload's REPO rather than a model id,
// which is the one mechanism that also closes `POST /api/v1/models/import`.
// --------------------------------------------------------------------------------------------

#[tokio::test]
async fn license_acknowledgment_generic_jobs_route_refuses_what_the_typed_route_refuses() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    write_license_acknowledgment_catalog(&config_dir);

    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    // Request 1 — the typed route, as before.
    let (typed_status, typed_body) = request(
        app.clone(),
        "POST",
        "/api/v1/models/minimax_h3/download",
        json!({ "requestedGpu": "auto" }),
    )
    .await;
    assert_eq!(typed_status, StatusCode::FORBIDDEN);
    assert_eq!(typed_body["code"], "license_acknowledgment_required");

    // Request 2 — the generic queue primitive, same app instance, naming MiniMax's own upstream
    // repo. This is the request that returned 201.
    let (raw_status, raw_body) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        raw_model_download_job("MiniMaxAI/MiniMax-H3"),
    )
    .await;
    assert_eq!(
        raw_status,
        StatusCode::FORBIDDEN,
        "the generic jobs route must refuse the repo the typed route refuses: {raw_body:?}",
    );
    assert_eq!(
        raw_body["code"], "license_acknowledgment_required",
        "and refuse it with the SAME machine-readable code, not some incidental 4xx: {raw_body:?}",
    );
    assert!(
        raw_body["detail"].as_str().is_some_and(
            |detail| detail.contains("MiniMaxAI/MiniMax-H3") && detail.contains("minimax_h3")
        ),
        "the refusal must name the repo AND the catalog entry it supplies: {raw_body:?}",
    );

    // The re-hosted tier repo is the same weights under a different name, so it is refused too.
    let (rehost_status, rehost_body) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        raw_model_download_job("SceneWorks/minimax-h3-mlx"),
    )
    .await;
    assert_eq!(rehost_status, StatusCode::FORBIDDEN, "{rehost_body:?}");
    assert_eq!(rehost_body["code"], "license_acknowledgment_required");

    // Case is not a way in: the hub resolves `owner/Name` and `owner/name` to one repository.
    let (case_status, case_body) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        raw_model_download_job("minimaxai/minimax-h3"),
    )
    .await;
    assert_eq!(case_status, StatusCode::FORBIDDEN, "{case_body:?}");
    assert_eq!(case_body["code"], "license_acknowledgment_required");

    // Neither refusal queued anything — the whole point is that no worker picks the fetch up.
    let (_, jobs) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert!(
        jobs.as_array().expect("jobs is an array").is_empty(),
        "a refused download must enqueue nothing: {jobs:?}",
    );

    // An UNRELATED repo through the same door is untouched — this is a licence gate, not a new
    // blanket restriction on the raw queue.
    let (plain_status, plain_job) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        raw_model_download_job("owner/plain"),
    )
    .await;
    assert_eq!(
        plain_status,
        StatusCode::CREATED,
        "an unrestricted repo must still queue: {plain_job:?}",
    );

    // And the assertion is what opens it, exactly as on the typed route.
    let (asserted_status, asserted_job) = request(
        app,
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "model_download",
            "requestedGpu": "auto",
            "payload": {
                "repo": "MiniMaxAI/MiniMax-H3",
                "files": ["*.safetensors"],
                "licenseAcknowledged": true
            }
        }),
    )
    .await;
    assert_eq!(asserted_status, StatusCode::CREATED, "{asserted_job:?}");
    assert_eq!(asserted_job["payload"]["repo"], "MiniMaxAI/MiniMax-H3");
}

#[tokio::test]
async fn license_acknowledgment_model_import_is_refused_for_a_restricted_repo() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    write_license_acknowledgment_catalog(&config_dir);

    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    // `POST /api/v1/models/import` had NO licence logic at all — `model_import_enabled()` returns
    // a hard `true` and nothing between the request and `run_model_import_job` reads the catalog.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/models/import",
        json!({ "repo": "MiniMaxAI/MiniMax-H3", "type": "video" }),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body:?}");
    assert_eq!(body["code"], "license_acknowledgment_required");

    // A `sourceUrl` addressing the same repo fetches the same bytes, so reading only `repo` would
    // have left the equivalent request open.
    let (url_status, url_body) = request(
        app.clone(),
        "POST",
        "/api/v1/models/import",
        json!({
            "sourceUrl": "https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/main/vae/model.safetensors",
            "type": "video"
        }),
    )
    .await;
    assert_eq!(url_status, StatusCode::FORBIDDEN, "{url_body:?}");
    assert_eq!(url_body["code"], "license_acknowledgment_required");

    // An unrestricted remote import is unaffected.
    let (plain_status, plain_job) = request(
        app.clone(),
        "POST",
        "/api/v1/models/import",
        json!({ "sourceUrl": "https://example.com/models/custom.safetensors", "type": "image" }),
    )
    .await;
    assert_eq!(plain_status, StatusCode::CREATED, "{plain_job:?}");

    // A fresh explicit assertion opens this submission and is retained in its payload. Replay
    // separately requires a current server receipt rather than trusting the old assertion.
    let (asserted_status, asserted_job) = request(
        app,
        "POST",
        "/api/v1/models/import",
        json!({
            "repo": "MiniMaxAI/MiniMax-H3",
            "type": "video",
            "licenseAcknowledged": true
        }),
    )
    .await;
    assert_eq!(asserted_status, StatusCode::CREATED, "{asserted_job:?}");
    assert_eq!(
        asserted_job["payload"]["licenseAcknowledged"],
        Value::Bool(true),
        "the queued import must carry the assertion: {asserted_job:?}",
    );
}

/// `POST /api/v1/loras/import` fetches a caller-supplied repo and never consults the LoRA catalog
/// for it — `run_lora_import_job` takes the payload's `repo` verbatim and, with an empty `files`,
/// downloads the WHOLE repo. It was 201 for `MiniMaxAI/MiniMax-H3` while the identical `lora_import`
/// job posted to `/api/v1/jobs` was 403. That the LoRA catalog declares no licence flag is beside
/// the point: the catalog is not what this route reads.
#[tokio::test]
async fn license_acknowledgment_lora_import_is_refused_for_a_restricted_repo() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    write_license_acknowledgment_catalog(&config_dir);

    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/loras/import",
        json!({ "repo": "MiniMaxAI/MiniMax-H3", "name": "x" }),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body:?}");
    assert_eq!(body["code"], "license_acknowledgment_required");

    // The re-host row carries the same flag through the same index, so it is refused too.
    let (rehost_status, rehost_body) = request(
        app.clone(),
        "POST",
        "/api/v1/loras/import",
        json!({ "repo": "SceneWorks/minimax-h3-mlx", "name": "x" }),
    )
    .await;
    assert_eq!(rehost_status, StatusCode::FORBIDDEN, "{rehost_body:?}");
    assert_eq!(rehost_body["code"], "license_acknowledgment_required");

    // A huggingface.co `sourceUrl` addressing the same repo fetches the same bytes.
    let (url_status, url_body) = request(
        app.clone(),
        "POST",
        "/api/v1/loras/import",
        json!({
            "sourceUrl": "https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/main/adapter.safetensors",
            "name": "x"
        }),
    )
    .await;
    assert_eq!(url_status, StatusCode::FORBIDDEN, "{url_body:?}");
    assert_eq!(url_body["code"], "license_acknowledgment_required");

    // Control: an ordinary LoRA import is untouched by the gate.
    let (plain_status, plain_job) = request(
        app.clone(),
        "POST",
        "/api/v1/loras/import",
        json!({ "repo": "owner/some-lora", "name": "ordinary" }),
    )
    .await;
    assert_eq!(plain_status, StatusCode::CREATED, "{plain_job:?}");

    // A fresh explicit assertion opens this submission and is retained in its payload. Replay
    // separately requires a current server receipt rather than trusting the old assertion.
    let (asserted_status, asserted_job) = request(
        app,
        "POST",
        "/api/v1/loras/import",
        json!({
            "repo": "MiniMaxAI/MiniMax-H3",
            "name": "x",
            "licenseAcknowledged": true
        }),
    )
    .await;
    assert_eq!(asserted_status, StatusCode::CREATED, "{asserted_job:?}");
    assert_eq!(
        asserted_job["payload"]["licenseAcknowledged"],
        Value::Bool(true),
        "the queued LoRA import must carry the assertion: {asserted_job:?}",
    );
}

/// `POST /api/v1/loras/:id/download` had NO licence check at all (sc-17227), asymmetric with
/// `create_model_download_job`, which gates on its catalog entry.
///
/// What stood here before asserted only that a caller cannot SUPPLY a repo — unknown ids 404, a
/// body `repo` is inert — and read as coverage while the route was ungated. That is a claim about
/// who CHOOSES the repo, not about whether the chosen repo is restricted: a catalog LoRA whose
/// `source.repo` names a repo a `requiresLicenseAcknowledgment` model declares was fetched here
/// with no acknowledgment. The weaker claim is kept, because it is true and worth pinning, but the
/// STRONGER one is now asserted first: a catalog-named restricted repo is refused, with the same
/// code every other door uses, queueing nothing.
#[tokio::test]
async fn license_acknowledgment_lora_download_refuses_a_catalog_named_restricted_repo() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    write_license_acknowledgment_catalog(&config_dir);

    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    // The fixture LoRA must actually resolve to the restricted repo, or the refusal below could be
    // a 404 wearing a 403's clothes.
    let (_, loras) = request(app.clone(), "GET", "/api/v1/loras", Value::Null).await;
    let restricted = loras
        .as_array()
        .expect("loras is an array")
        .iter()
        .find(|item| item["id"] == "restricted_lora")
        .expect("the restricted LoRA fixture is in the catalog");
    assert_eq!(restricted["source"]["repo"], "MiniMaxAI/MiniMax-H3");
    // The row must SAY it is gated, and name the model whose card takes the acknowledgment. This is
    // the client's only route to the assertion the refusal below demands: a LoRA row renders no
    // licence copy and no checkbox, so without this stamp the 403 is unclearable from every shipped
    // surface and the gate is a dead end rather than a gate.
    assert_eq!(
        restricted["licenseAcknowledgmentModelId"], "minimax_h3",
        "the gated LoRA row must name the model that gates it: {restricted:?}",
    );
    assert_eq!(
        restricted["licenseAcknowledgmentModelName"], "MiniMax-H3",
        "and the name the refusal copy points the user at: {restricted:?}",
    );
    // Not blanket: an unrestricted LoRA is untouched, so a client cannot read a requirement onto
    // every row.
    let plain = loras
        .as_array()
        .expect("loras is an array")
        .iter()
        .find(|item| item["id"] == "plain_lora")
        .expect("the unrestricted LoRA fixture is in the catalog");
    assert!(
        plain.get("licenseAcknowledgmentModelId").is_none(),
        "an unrestricted LoRA must carry no acknowledgment source: {plain:?}",
    );

    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/loras/restricted_lora/download",
        json!({ "requestedGpu": "auto" }),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body:?}");
    assert_eq!(
        body["code"], "license_acknowledgment_required",
        "and refuse it with the SAME machine-readable code, not some incidental 4xx: {body:?}",
    );
    assert!(
        body["detail"].as_str().is_some_and(
            |detail| detail.contains("MiniMaxAI/MiniMax-H3") && detail.contains("minimax_h3")
        ),
        "the refusal must name the repo AND the entry that declares it: {body:?}",
    );

    let (_, jobs) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert!(
        jobs.as_array().expect("jobs is an array").is_empty(),
        "a refused LoRA download must enqueue nothing: {jobs:?}",
    );

    // Passing controls in the SAME test, so it cannot pass by being always-red.
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/loras/plain_lora/download",
        json!({ "requestedGpu": "auto" }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "an unrestricted catalog LoRA must still download: {job:?}",
    );
    assert_eq!(job["payload"]["repo"], "owner/plain-lora");

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/loras/restricted_lora/download",
        json!({ "requestedGpu": "auto", "licenseAcknowledged": true }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job:?}");
    assert_eq!(job["payload"]["repo"], "MiniMaxAI/MiniMax-H3");
    assert_eq!(
        job["payload"]["licenseAcknowledged"],
        Value::Bool(true),
        "the queued LoRA download must carry the assertion so RETRY re-validates rather than \
         refusing what was just authorized: {job:?}",
    );

    // The weaker claim, still true and still worth pinning: the repo comes from the catalog entry
    // the path id names, so an unknown id is a 404 and a body-supplied repo is inert.
    for id in ["MiniMaxAI%2FMiniMax-H3", "minimax_h3", "not_a_lora"] {
        let (status, body) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/loras/{id}/download"),
            json!({ "requestedGpu": "auto" }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "a non-catalog LoRA id must 404 rather than fetch anything: {id} -> {body:?}"
        );
    }

    let (status, body) = request(
        app,
        "POST",
        "/api/v1/loras/not_a_lora/download",
        json!({ "requestedGpu": "auto", "repo": "MiniMaxAI/MiniMax-H3" }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body:?}");
}

/// `model_convert` names no `repo`, which is why it was missed — but `resolve_convert_plan`'s LTX
/// arm hands the payload's `baseRepo` to `ensure_ltx_upscaler_cached` → `ensure_hf_files_cached`,
/// and `upscalerFile` is a GLOB, so `"**"` downloads the whole named repo. Adding the job type to
/// the gate alone would have been INERT: the shared predicate read only `repo`/`sourceUrl`. This
/// asserts the pair — the job type is gated AND `baseRepo` is one of the keys it reads.
#[tokio::test]
async fn license_acknowledgment_model_convert_is_refused_for_a_restricted_base_repo() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    write_license_acknowledgment_catalog(&config_dir);

    let settings = test_settings(&temp_dir);
    let output_dir = settings.data_dir.join("models/mlx/converted-1");
    let (app, state) = create_app_with_state(settings).expect("app creates");
    pin_catalog_convert_metadata(&state);

    let convert_payload = |base_repo: &str, acknowledged: bool| {
        let mut payload = json!({
            "modelId": "ltx_local",
            "converter": "ltx_video",
            "sourceRepo": "owner/plain",
            "sourceFile": "ltx.safetensors",
            "baseRepo": base_repo,
            "upscalerFile": "**",
            "outputDir": output_dir.display().to_string(),
        });
        if acknowledged {
            payload["licenseAcknowledged"] = Value::Bool(true);
        }
        json!({ "type": "model_convert", "requestedGpu": "auto", "payload": payload })
    };

    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        convert_payload("MiniMaxAI/MiniMax-H3", false),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body:?}");
    assert_eq!(body["code"], "license_acknowledgment_required");
    assert!(
        body["detail"]
            .as_str()
            .expect("detail")
            .contains("MiniMaxAI/MiniMax-H3"),
        "the refusal names the repo the CONVERT would have fetched: {body:?}"
    );

    // `sourceRepo` is the other repo a convert payload names, and it is in the same key list.
    // Refused for the same reason and with the same code — asserted so the key is covered rather
    // than merely declared.
    let (source_status, source_body) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "model_convert",
            "requestedGpu": "auto",
            "payload": {
                "modelId": "ltx_local",
                "converter": "ltx_video",
                "sourceRepo": "MiniMaxAI/MiniMax-H3",
                "sourceFile": "ltx.safetensors",
                "baseRepo": "Lightricks/LTX-Video",
                "upscalerFile": "**",
                "outputDir": output_dir.display().to_string(),
            },
        }),
    )
    .await;
    assert_eq!(source_status, StatusCode::FORBIDDEN, "{source_body:?}");
    assert_eq!(source_body["code"], "license_acknowledgment_required");

    // Control: an unrestricted `baseRepo` still enqueues, so the gate is keyed on the repo and not
    // on the job type being refused wholesale (which would break every real conversion).
    let (plain_status, plain_job) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        convert_payload("Lightricks/LTX-Video", false),
    )
    .await;
    assert_eq!(plain_status, StatusCode::CREATED, "{plain_job:?}");

    let (asserted_status, asserted_job) = request(
        app,
        "POST",
        "/api/v1/jobs",
        convert_payload("MiniMaxAI/MiniMax-H3", true),
    )
    .await;
    assert_eq!(asserted_status, StatusCode::CREATED, "{asserted_job:?}");
    assert_eq!(asserted_job["payload"]["baseRepo"], "MiniMaxAI/MiniMax-H3");
}

/// `MiniMaxAI/MiniMax-H3.git` is the git-remote spelling of the same repository. It passes the
/// worker's `validate_hf_repo_id`, so before the `.git` strip it missed the index and was answered
/// 201 — the one spelling nothing on our side refused, leaving Hugging Face's own 401 as the only
/// backstop. Exercised through the ROUTES rather than the private key helper, so the strip is
/// pinned where it matters.
#[tokio::test]
async fn license_acknowledgment_is_not_bypassed_by_a_git_suffix() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    write_license_acknowledgment_catalog(&config_dir);

    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    for repo in [
        "MiniMaxAI/MiniMax-H3.git",
        "MiniMaxAI/MiniMax-H3.git/",
        "MiniMaxAI/MiniMax-H3.GIT",
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            raw_model_download_job(repo),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{repo} -> {body:?}");
        assert_eq!(body["code"], "license_acknowledgment_required");
    }

    // `/models/import` runs `validate_huggingface_repo` first, which splits on `/` and demands
    // exactly two parts — so the trailing-slash spelling is refused THERE, with a 400 and no
    // licence code, before the gate is reached. Asserted as the 400 it actually is rather than
    // folded into the 403s above: both are refusals, but they are different refusals.
    for repo in ["MiniMaxAI/MiniMax-H3.git", "MiniMaxAI/MiniMax-H3.GIT"] {
        let (import_status, import_body) = request(
            app.clone(),
            "POST",
            "/api/v1/models/import",
            json!({ "repo": repo, "type": "video" }),
        )
        .await;
        assert_eq!(
            import_status,
            StatusCode::FORBIDDEN,
            "{repo} -> {import_body:?}"
        );
        assert_eq!(import_body["code"], "license_acknowledgment_required");
    }
    let (slashed_status, slashed_body) = request(
        app.clone(),
        "POST",
        "/api/v1/models/import",
        json!({ "repo": "MiniMaxAI/MiniMax-H3.git/", "type": "video" }),
    )
    .await;
    assert_eq!(slashed_status, StatusCode::BAD_REQUEST, "{slashed_body:?}");
    assert!(
        slashed_body["detail"]
            .as_str()
            .expect("detail")
            .contains("Hugging Face repo components"),
        "the earlier refusal is the repo-form validator, not the licence gate: {slashed_body:?}"
    );

    // The strip must not swallow a DIFFERENT repo that merely ends in a dotted segment.
    let (plain_status, plain_job) = request(
        app,
        "POST",
        "/api/v1/jobs",
        raw_model_download_job("owner/plain.git"),
    )
    .await;
    assert_eq!(
        plain_status,
        StatusCode::CREATED,
        "an unrestricted repo is unaffected by the suffix strip: {plain_job:?}"
    );
}

#[tokio::test]
async fn license_acknowledgment_survives_a_typed_download_retry() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    write_license_acknowledgment_catalog(&config_dir);

    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/models/minimax_h3/download",
        json!({ "requestedGpu": "auto", "licenseAcknowledged": true }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    // The typed route stamps the assertion onto the job. Without this the repo-keyed gate would
    // refuse the RETRY of a download the same server had just authorized.
    assert_eq!(
        job["payload"]["licenseAcknowledged"],
        Value::Bool(true),
        "the authorized download must record its acknowledgment: {job:?}",
    );

    // Retry re-validates the stored payload through the same raw-payload validator.
    let job_id = job["id"].as_str().expect("job id").to_owned();
    let (retry_status, retry_job) = request(
        app,
        "POST",
        &format!("/api/v1/jobs/{job_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(
        retry_status,
        StatusCode::CREATED,
        "an authorized download must stay retryable: {retry_job:?}",
    );
    assert_eq!(
        retry_job["payload"]["repo"],
        registered_minimax_primary("minimax_h3", "q4")["repo"]
    );
}

/// Deleting a model must reconcile the resolved-model hot cache (sc-19710). Without this the
/// entry survives its own source: automatic retention refuses to evict anything it cannot
/// re-verify as a second copy, so an orphaned entry would be held forever rather than reclaimed.
#[tokio::test]
async fn deleting_a_model_reconciles_its_resolved_cache_entries() {
    use sceneworks_core::model_artifacts::resolved_cache::{
        MaterializationCancellation, MaterializationOutcome, ResolvedCacheMaterializer,
        ResolvedCacheStore,
    };
    use sceneworks_core::model_artifacts::{
        ArtifactAvailability, ArtifactCompleteness, ArtifactFile, ArtifactIdentity,
        ArtifactLocation, ArtifactMemberRole, ArtifactProvenance, ArtifactSourceLibrary,
        PromotionCandidate, ResolvedBundleClosure, ResolvedBundleMember, ResolvedModelArtifact,
        MODEL_ARTIFACT_CONTRACT_VERSION,
    };

    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let _cache_root = catalog_fixture_cache_root(&settings);
    let data_dir = settings.data_dir.clone();
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let model_dir = data_dir.join("models/imports/cached_model");
    std::fs::create_dir_all(&model_dir).expect("model dir creates");
    std::fs::write(model_dir.join(".sceneworks-download-complete.json"), "{}")
        .expect("marker writes");

    // Materialize a real resolved-cache entry for the model's source repository.
    let revision = "a".repeat(40);
    let library = sceneworks_core::hf_home::model_source_library(&data_dir)
        .root()
        .to_owned();
    assert_eq!(library, data_dir.join("cache/huggingface/hub"));
    let snapshot = ArtifactSourceLibrary::new(&library)
        .expect("library root")
        .repository_root("owner/cached-model")
        .expect("repository root")
        .join("snapshots")
        .join(&revision);
    assert_eq!(
        snapshot,
        library
            .join("models--owner--cached-model")
            .join("snapshots")
            .join(&revision)
    );
    std::fs::create_dir_all(&snapshot).expect("snapshot dir creates");
    std::fs::write(snapshot.join("model.safetensors"), b"weights").expect("weights write");
    let identity =
        ArtifactIdentity::pinned("owner/cached-model", &revision, "default").expect("identity");
    let closure = ResolvedBundleClosure::new(vec![ResolvedBundleMember {
        role: ArtifactMemberRole::Primary,
        component_id: None,
        source: identity.clone(),
        tier: Some("q8".to_owned()),
        source_subpath: std::path::PathBuf::new(),
        destination: std::path::PathBuf::new(),
        files: vec![ArtifactFile::new("model.safetensors").expect("file")],
    }])
    .expect("closure");
    let artifact = ResolvedModelArtifact {
        schema_version: MODEL_ARTIFACT_CONTRACT_VERSION,
        identity: identity.clone(),
        location: ArtifactLocation::SourceLibrary { root: snapshot },
        closure,
        provenance: ArtifactProvenance {
            identity,
            fixed_artifact_tier: Some("q8".to_owned()),
        },
        completeness: ArtifactCompleteness::Complete,
        availability: ArtifactAvailability::Available,
    };
    let candidate = PromotionCandidate {
        cache_key: artifact.cache_key().expect("cache key"),
        artifact,
    };
    let store = ResolvedCacheStore::open(&data_dir).expect("store opens");
    let entry = store.entry_path(&candidate.cache_key).expect("entry path");
    match ResolvedCacheMaterializer::new(store.clone())
        .materialize(
            &candidate,
            &library,
            "test:cached_model",
            &MaterializationCancellation::default(),
        )
        .expect("materialization runs")
    {
        MaterializationOutcome::Published(_) => {}
        other => panic!("fixture must publish, got {other:?}"),
    }
    assert!(entry.join("bundle").join("model.safetensors").is_file());
    // Pinned on purpose: an explicit uninstall must reclaim the copy anyway, because the model it
    // belonged to no longer exists.
    store
        .set_artifact_pin(&candidate.cache_key, true)
        .expect("pin applies");

    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        format!(
            r#"{{
                  "schemaVersion": 1,
                  "models": [{{
                    "id": "cached_model",
                    "name": "Cached Model",
                    "type": "image",
                    "family": "z-image",
                    "downloads": [{{ "repo": "owner/cached-model", "variant": "q8" }}],
                    "paths": {{ "model": "{}" }}
                  }}]
                }}"#,
            model_dir.display().to_string().replace('\\', "\\\\")
        ),
    )
    .expect("user models writes");

    let app = create_app(settings.clone()).expect("app creates");
    let (status, body) = request(
        app,
        "DELETE",
        "/api/v1/models/cached_model?permanent=true",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["removedManifestEntry"], true);
    assert!(
        !entry.exists(),
        "the resolved-cache entry must be reconciled away with its deleted source"
    );
    assert!(
        store
            .lookup_complete(&candidate.cache_key)
            .expect("lookup succeeds")
            .is_none(),
        "the reconciled entry must no longer be loadable"
    );
}

/// Deleting ONE quant tier must reconcile only that tier's resolved-cache entries (sc-19710).
/// The sibling tier's entry stays valid, and the tier match is case-insensitive because routes
/// lowercase the variant while a stored artifact tier keeps whatever case the catalog used — a
/// mismatch there would silently strand exactly the orphan this story exists to prevent.
#[tokio::test]
async fn deleting_one_tier_reconciles_only_that_tiers_resolved_cache_entries() {
    use sceneworks_core::model_artifacts::resolved_cache::{
        MaterializationCancellation, MaterializationOutcome, ResolvedCacheMaterializer,
        ResolvedCacheStore,
    };
    use sceneworks_core::model_artifacts::{
        ArtifactAvailability, ArtifactCompleteness, ArtifactFile, ArtifactIdentity,
        ArtifactLocation, ArtifactMemberRole, ArtifactProvenance, ArtifactSourceLibrary,
        PromotionCandidate, ResolvedBundleClosure, ResolvedBundleMember, ResolvedModelArtifact,
        MODEL_ARTIFACT_CONTRACT_VERSION,
    };

    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let _cache_root = catalog_fixture_cache_root(&settings);
    let data_dir = settings.data_dir.clone();
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");

    let revision = "b".repeat(40);
    let library = sceneworks_core::hf_home::model_source_library(&data_dir)
        .root()
        .to_owned();
    assert_eq!(library, data_dir.join("cache/huggingface/hub"));
    let snapshot = ArtifactSourceLibrary::new(&library)
        .expect("library root")
        .repository_root("owner/tiered-model")
        .expect("repository root")
        .join("snapshots")
        .join(&revision);
    assert_eq!(
        snapshot,
        library
            .join("models--owner--tiered-model")
            .join("snapshots")
            .join(&revision)
    );
    std::fs::create_dir_all(&snapshot).expect("snapshot dir creates");
    std::fs::write(snapshot.join("q8.safetensors"), b"q8-weights").expect("q8 writes");
    std::fs::write(snapshot.join("q4.safetensors"), b"q4-weights").expect("q4 writes");

    let store = ResolvedCacheStore::open(&data_dir).expect("store opens");
    let materializer = ResolvedCacheMaterializer::new(store.clone());
    // `Q8` is stored upper-case on purpose: the route will ask to reconcile `q8`.
    let mut keys = Vec::new();
    for (tier, file) in [("Q8", "q8.safetensors"), ("q4", "q4.safetensors")] {
        let identity =
            ArtifactIdentity::pinned("owner/tiered-model", &revision, tier).expect("identity");
        let closure = ResolvedBundleClosure::new(vec![ResolvedBundleMember {
            role: ArtifactMemberRole::Primary,
            component_id: None,
            source: identity.clone(),
            tier: Some(tier.to_owned()),
            source_subpath: std::path::PathBuf::new(),
            destination: std::path::PathBuf::new(),
            files: vec![ArtifactFile::new(file).expect("file")],
        }])
        .expect("closure");
        let artifact = ResolvedModelArtifact {
            schema_version: MODEL_ARTIFACT_CONTRACT_VERSION,
            identity: identity.clone(),
            location: ArtifactLocation::SourceLibrary {
                root: snapshot.clone(),
            },
            closure,
            provenance: ArtifactProvenance {
                identity,
                fixed_artifact_tier: Some(tier.to_owned()),
            },
            completeness: ArtifactCompleteness::Complete,
            availability: ArtifactAvailability::Available,
        };
        let candidate = PromotionCandidate {
            cache_key: artifact.cache_key().expect("cache key"),
            artifact,
        };
        match materializer
            .materialize(
                &candidate,
                &library,
                "test:tiered_model",
                &MaterializationCancellation::default(),
            )
            .expect("materialization runs")
        {
            MaterializationOutcome::Published(_) => {}
            other => panic!("fixture must publish, got {other:?}"),
        }
        keys.push(candidate.cache_key);
    }
    let q8_entry = store.entry_path(&keys[0]).expect("q8 entry path");
    let q4_entry = store.entry_path(&keys[1]).expect("q4 entry path");
    assert!(q8_entry.exists() && q4_entry.exists());

    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{
              "schemaVersion": 1,
              "models": [{
                "id": "tiered_model",
                "name": "Tiered Model",
                "type": "image",
                "family": "z-image",
                "downloads": [
                  { "provider": "huggingface", "repo": "owner/tiered-model", "variant": "q8", "files": ["q8.safetensors"] },
                  { "provider": "huggingface", "repo": "owner/tiered-model", "variant": "q4", "files": ["q4.safetensors"] }
                ]
              }]
            }"#,
    )
    .expect("user models writes");

    let app = create_app(settings.clone()).expect("app creates");
    let (status, _body) = request(
        app,
        "DELETE",
        "/api/v1/models/tiered_model/variants/q8",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        !q8_entry.exists(),
        "the deleted tier's cached copy must be reconciled away even though its stored tier is \
         upper-case and the route asked for the lower-case one"
    );
    assert!(
        q4_entry.exists(),
        "a sibling tier's cached copy must stay valid"
    );
    assert!(store
        .lookup_complete(&keys[1])
        .expect("sibling lookup succeeds")
        .is_some());
}

/// `POST /api/v1/models/import` accepts linked (in-place) ownership: an approved library root id
/// plus a confined relative path (sc-20635, AC1/AC2).
///
/// This is the API half of the reachability chain — without it, `approve_root`/`compile_linked`
/// have no caller and a linked checkpoint can never become a manifest entry. What it pins: both
/// halves are required, the pair excludes the fetch sources, an unapproved root and a traversal
/// path are refused BEFORE a job is queued, and an accepted request carries no install directory.
#[tokio::test]
async fn model_import_accepts_a_linked_library_root_and_refuses_unconfined_ones() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    for name in [
        "builtin.models.jsonc",
        "user.models.jsonc",
        "builtin.loras.jsonc",
        "user.loras.jsonc",
    ] {
        let field = if name.ends_with("models.jsonc") {
            "models"
        } else {
            "loras"
        };
        std::fs::write(
            config_dir.join(name),
            format!("{{ \"schemaVersion\": 1, \"{field}\": [] }}"),
        )
        .expect("manifest writes");
    }

    let settings = test_settings(&temp_dir);
    let data_dir = settings.data_dir.clone();
    std::fs::create_dir_all(&data_dir).expect("data dir creates");
    let library = temp_dir.path().join("comfy-library");
    std::fs::create_dir_all(library.join("checkpoints")).expect("library creates");
    std::fs::write(
        library.join("checkpoints/dit.safetensors"),
        b"not-inspected-here",
    )
    .expect("checkpoint writes");
    let library = std::fs::canonicalize(&library).expect("library canonicalizes");
    let root = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(&data_dir)
        .approve_root(&library)
        .expect("root approves");

    let app = create_app(settings).expect("app creates");

    // Half a pair names no checkpoint.
    for half in [
        json!({ "linkedRootId": root.root_id, "type": "image" }),
        json!({ "linkedRelativePath": "checkpoints/dit.safetensors", "type": "image" }),
    ] {
        let (status, body) = request(app.clone(), "POST", "/api/v1/models/import", half).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body:?}");
    }

    // Linked ownership excludes the fetch sources: one import, one ownership mode.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/models/import",
        json!({
            "linkedRootId": root.root_id,
            "linkedRelativePath": "checkpoints/dit.safetensors",
            "sourceUrl": "https://example.com/models/custom.safetensors",
            "type": "image"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body:?}");

    // An unapproved root is refused before anything is queued.
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/models/import",
        json!({
            "linkedRootId": "root-0000000000000000",
            "linkedRelativePath": "checkpoints/dit.safetensors",
            "type": "image"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body:?}");
    assert!(
        body["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("[checkpoint-plan:unknown-root]"),
        "the typed refusal reaches the caller: {body:?}"
    );

    // Traversal, absolute and non-portable paths are refused by the SAME validator `compile_linked`
    // applies, so the API and the store cannot disagree about what is confined (AC2).
    for bad in [
        "../../etc/passwd",
        "/etc/passwd",
        "checkpoints/../../escape.safetensors",
        "checkpoints\\dit.safetensors",
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/models/import",
            json!({
                "linkedRootId": root.root_id,
                "linkedRelativePath": bad,
                "type": "image"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad:?} -> {body:?}");
        assert!(
            body["detail"]
                .as_str()
                .unwrap_or_default()
                .contains("[checkpoint-plan:invalid-relative-path]"),
            "{bad:?} -> {body:?}"
        );
    }

    // The accepted request queues an import that carries the durable identity and NO install
    // directory: a linked checkpoint is referenced in place, never copied.
    let (status, job) = request(
        app,
        "POST",
        "/api/v1/models/import",
        json!({
            "linkedRootId": root.root_id,
            "linkedRelativePath": "checkpoints/dit.safetensors",
            "type": "image"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job:?}");
    assert_eq!(job["type"], "model_import");
    assert_eq!(job["payload"]["linkedRootId"], json!(root.root_id));
    assert_eq!(
        job["payload"]["linkedRelativePath"],
        json!("checkpoints/dit.safetensors")
    );
    assert!(
        job["payload"].get("targetDir").is_none(),
        "a linked import publishes no install directory: {job:?}"
    );
    let entry = &job["payload"]["manifestEntry"];
    assert_eq!(entry["source"]["provider"], json!("linked-library"));
    assert_eq!(entry["source"]["rootId"], json!(root.root_id));
    assert_eq!(
        entry["paths"],
        Value::Null,
        "no install path is written for a linked entry: {entry:?}"
    );
    let serialized = serde_json::to_string(entry).expect("entry serializes");
    assert!(
        !serialized.contains(library.to_str().expect("utf-8 library path")),
        "the queued entry must carry rootId + relativePath, never an absolute path: {serialized}"
    );
}

/// Stage a superseded Qwen-Image 2.1 re-host tier the way a v0.9.0 download left it: every carried
/// file at its exact declared size (sparse) under `snapshots/<legacy>/`, plus the install receipt
/// that download wrote. Returns the legacy snapshot.
/// Only caller is the macOS supersession-health test below, so gate it the same way —
/// ungated it is dead code on win32/Linux clippy (`-D warnings`).
#[cfg(target_os = "macos")]
fn stage_superseded_qwen_image_2_1_tier(
    data_dir: &std::path::Path,
    supersession: &sceneworks_core::hf_revision_supersessions::HuggingFaceRevisionSupersession,
) -> std::path::PathBuf {
    let snapshot = huggingface_repo_cache_path(data_dir, supersession.repo)
        .unwrap()
        .join("snapshots")
        .join(supersession.legacy_revision);
    for file in supersession.carried {
        let path = snapshot.join(file.path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut bytes = Vec::new();
        if file.path.ends_with("/model_index.json") {
            bytes.extend_from_slice(br#"{"_class_name":"QwenImagePipeline"}"#);
        } else if file.path.ends_with("config.json") {
            bytes.extend_from_slice(b"{}");
        }
        if file.size <= 1 << 20 {
            bytes.resize(file.size as usize, b' ');
        }
        std::fs::write(&path, &bytes).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(file.size)
            .unwrap();
    }
    let marker = data_dir
        .join("models")
        .join(crate::safe_download_dir(supersession.repo));
    std::fs::create_dir_all(&marker).unwrap();
    let resolved: Vec<&str> = supersession.carried.iter().map(|file| file.path).collect();
    std::fs::write(
        marker.join(".sceneworks-download-complete.json"),
        serde_json::to_vec(&json!({
            "schemaVersion": 2,
            "repo": supersession.repo,
            "modelId": "qwen_image_2_1",
            "variant": sceneworks_core::hf_revision_supersessions::supersession_tier(supersession),
            "snapshotRevision": supersession.legacy_revision,
            "resolvedFiles": resolved,
        }))
        .unwrap(),
    )
    .unwrap();
    snapshot
}

/// sc-25909 — after the re-host pin moved from `1691de01…` to `ef03535e…` (which only adds each
/// tier's NOTICE), the Model Manager reports a v0.9.0 tier exactly as the worker will resolve it: a
/// legacy tier holding every carried file is installed (the worker carries it to the new pin
/// cache-only, so no update or repair is offered), while a PARTIAL legacy tier — which the worker
/// refuses to carry — is a repairable incomplete install rather than a green badge over a render
/// that fails "not installed".
///
/// *Mutation that reds this:* dropping `superseded_revision_tier_cache_health` from
/// `model_variant_states` (the revision-agnostic probe calls the partial tier installed).
// SW-7285: the superseded revision is the MLX re-host's; off-Mac the q4 row is the Candle twin
// (`qwen-image-2-1-candle@2add6a63`), so the supersession applies only where macOS installs it.
#[cfg(target_os = "macos")]
#[tokio::test]
async fn qwen_image_2_1_tier_at_the_superseded_rehost_revision_reads_as_the_worker_resolves_it() {
    let _env = isolate_hf_cache();
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let supersession =
        sceneworks_core::hf_revision_supersessions::QWEN_IMAGE_2_1_Q4_NOTICE_SUPERSESSION;
    for partial in [false, true] {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let settings = test_settings(&temp_dir);
        sceneworks_core::builtin_manifests::seed_builtin_manifests(
            &settings.config_dir,
            sceneworks_core::builtin_manifests::SeedMode::Overwrite,
        )
        .expect("builtin manifests seed");
        let legacy = stage_superseded_qwen_image_2_1_tier(&settings.data_dir, &supersession);
        if partial {
            std::fs::remove_file(legacy.join("q4/processor/vocab.json")).unwrap();
        }
        let app = create_app(settings).expect("app creates");
        let (status, models) = request(app, "GET", "/api/v1/models", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        let model = models
            .as_array()
            .unwrap()
            .iter()
            .find(|model| model["id"] == "qwen_image_2_1")
            .expect("qwen_image_2_1 is cataloged");
        let q4 = model["variants"]
            .as_array()
            .unwrap()
            .iter()
            .find(|variant| variant["variant"] == "q4")
            .expect("q4 variant");
        if partial {
            assert_eq!(q4["installed"], false, "{q4}");
            assert_ne!(model["installState"], "installed", "{model}");
            assert_eq!(model["repairAvailable"], true, "{model}");
            assert!(
                model["missingRequiredFiles"]
                    .as_array()
                    .is_some_and(|missing| missing.contains(&json!("q4/processor/vocab.json"))),
                "{model}"
            );
        } else {
            assert_eq!(q4["installed"], true, "{q4}");
            assert_eq!(model["installState"], "installed", "{model}");
            assert_eq!(model["repairAvailable"], false, "{model}");
            assert_eq!(model["updateAvailable"], false, "{model}");
            assert!(
                !huggingface_repo_cache_path(&temp_dir.path().join("data"), supersession.repo)
                    .unwrap()
                    .join("snapshots")
                    .join(supersession.current_revision)
                    .exists(),
                "serving the catalog never writes the cache"
            );
        }
    }
}

#[tokio::test]
async fn managed_predictor_raw_queue_stamps_digest_and_refuses_retry_overrides() {
    let temp = tempfile::tempdir().unwrap();
    let app = create_app(test_settings(&temp)).unwrap();
    // The H3 Veda predictor by repo, not "the first" managed pin (sc-24213 adds Supra2-IMG's).
    let pin = sceneworks_core::managed_file::builtin_identities()
        .unwrap()
        .iter()
        .find(|identity| identity.repo == "Veda-Sparse/Minimax-H3-T2VA-Veda-8NFE-600Step-Preview")
        .unwrap();
    let payload = json!({"repo":pin.repo,"revision":pin.revision,"files":[pin.file],"licenseAcknowledged":true});
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({"type":"model_download","requestedGpu":"auto","payload":payload}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job:?}");
    assert_eq!(job["payload"]["expectedSha256"], pin.sha256);
    assert_eq!(job["payload"]["expectedSizeBytes"], pin.bytes);
    let mut bad = payload.clone();
    bad["expectedSha256"] = json!("0".repeat(64));
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({"type":"model_download","requestedGpu":"auto","payload":bad}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let mut alias = payload;
    alias["repo"] = json!(pin.repo.to_ascii_lowercase());
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({"type":"model_download","requestedGpu":"auto","payload":alias}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, body) = request(
        app,
        "POST",
        &format!("/api/v1/jobs/{}/duplicate", job["id"].as_str().unwrap()),
        json!({"payloadChanges":{"expectedSha256":"0".repeat(64)}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body:?}");
}

#[tokio::test]
async fn fetching_job_replays_require_current_receipts_for_every_source_type() {
    let temp = tempfile::tempdir().unwrap();
    let settings = test_settings(&temp);
    let _cache = catalog_fixture_cache_root(&settings);
    let config_dir = temp.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).unwrap();
    write_license_acknowledgment_catalog(&config_dir);
    let (app, state) = create_app_with_state(settings.clone()).unwrap();
    pin_catalog_convert_metadata(&state);
    let ack = "/api/v1/models/minimax_h3/license-acknowledgment";
    let (status, accepted) = request(app.clone(), "PUT", ack, Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{accepted}");
    let output = settings.data_dir.join("models/mlx/convert-fixture");
    let cases = [
        (
            "model_import",
            "/api/v1/models/import",
            json!({"repo":"MiniMaxAI/MiniMax-H3","type":"video","licenseAcknowledged":true}),
        ),
        (
            "lora_import",
            "/api/v1/loras/import",
            json!({"repo":"MiniMaxAI/MiniMax-H3","name":"fixture","licenseAcknowledged":true}),
        ),
        (
            "lora_download",
            "/api/v1/loras/restricted_lora/download",
            json!({"licenseAcknowledged":true}),
        ),
        (
            "model_convert",
            "/api/v1/jobs",
            json!({"type":"model_convert","requestedGpu":"auto","payload":{
            "modelId":"ltx_local","converter":"ltx_video","sourceRepo":"owner/plain","sourceFile":"ltx.safetensors",
            "baseRepo":"MiniMaxAI/MiniMax-H3","upscalerFile":"**","outputDir":output.display().to_string(),"licenseAcknowledged":true}}),
        ),
    ];
    let mut jobs = Vec::new();
    for (kind, route, body) in cases {
        let (status, job) = request(app.clone(), "POST", route, body).await;
        assert_eq!(status, StatusCode::CREATED, "{kind}: {job}");
        assert_eq!(job["type"], kind);
        assert_eq!(job["payload"]["licenseAcknowledged"], true);
        let id = job["id"].as_str().unwrap().to_owned();
        for operation in ["retry", "duplicate"] {
            let (status, replay) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{id}/{operation}"),
                json!({"payloadChanges":{}}),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::CREATED,
                "current receipt {kind}/{operation}: {replay}"
            );
            assert_eq!(
                replay["payload"]["licenseAcknowledged"], job["payload"]["licenseAcknowledged"],
                "authorization must preserve the saved request: {replay}"
            );
        }
        jobs.push((kind, id));
    }
    let (status, _) = request(app.clone(), "DELETE", ack, Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let mut violations = Vec::new();
    for (kind, id) in &jobs {
        for operation in ["retry", "duplicate"] {
            let (status, replay) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{id}/{operation}"),
                json!({"payloadChanges":{}}),
            )
            .await;
            if status != StatusCode::FORBIDDEN
                || replay["code"] != "license_acknowledgment_required"
            {
                violations.push(format!("withdrawn {kind}/{operation}: {status} {replay}"));
            }
        }
    }
    let (status, body) = request(
        app.clone(),
        "POST",
        "/api/v1/models/import",
        json!({"repo":"MiniMaxAI/MiniMax-H3","type":"video","licenseAcknowledged":false}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "false assertion: {body}");
    let (status, explicit) = request(
        app.clone(),
        "POST",
        "/api/v1/models/import",
        json!({"repo":"MiniMaxAI/MiniMax-H3","type":"video","licenseAcknowledged":true}),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "fresh explicit assertion: {explicit}"
    );
    let (_, view) = request(app.clone(), "GET", ack, Value::Null).await;
    assert_eq!(
        view["acknowledged"], false,
        "assertion must not mint a stored receipt: {view}"
    );
    let explicit_id = explicit["id"].as_str().unwrap();
    for operation in ["retry", "duplicate"] {
        let (status, replay) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{explicit_id}/{operation}"),
            json!({"payloadChanges":{"licenseAcknowledged":true}}),
        )
        .await;
        if status != StatusCode::FORBIDDEN || replay["code"] != "license_acknowledgment_required" {
            violations.push(format!("assertion override {operation}: {status} {replay}"));
        }
    }
    let (status, _) = request(app.clone(), "PUT", ack, Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    // minimax_h3's terms come from the compiled registry, so they change only with a release; a
    // config-dir edit cannot change them. Recreate the state a release leaves behind: the stored
    // acceptance names the previous terms.
    super::yue2_catalog::age_stored_license_acceptance(
        &temp,
        "minimax_h3",
        &Value::Object(
            sceneworks_core::builtin_manifests::builtin_model_entry("minimax_h3")
                .expect("minimax_h3 is registered")
                .clone(),
        ),
    );
    let changed = create_app(settings).unwrap();
    for (kind, id) in &jobs {
        for operation in ["retry", "duplicate"] {
            let (status, replay) = request(
                changed.clone(),
                "POST",
                &format!("/api/v1/jobs/{id}/{operation}"),
                json!({"payloadChanges":{}}),
            )
            .await;
            if status != StatusCode::FORBIDDEN
                || replay["code"] != "license_acknowledgment_required"
            {
                violations.push(format!(
                    "changed terms {kind}/{operation}: {status} {replay}"
                ));
            }
        }
    }
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

/// The merged-manifest memo is addressed by manifest CONTENT, so it can never serve a stale merge:
/// a same-length rewrite that even restores the original mtime is seen on the next read, and so is
/// a deleted manifest. Two states serving the same text share one equal merge.
#[tokio::test]
async fn merged_model_manifest_memo_follows_manifest_content_not_file_identity() {
    let _env = isolate_hf_cache();
    let temp = tempfile::tempdir().expect("temp dir");
    let config = temp.path().join("config/manifests");
    std::fs::create_dir_all(&config).expect("manifest dir");
    write_empty_sibling_manifests(&config);
    std::fs::write(
        config.join("builtin.models.jsonc"),
        r#"{"schemaVersion":1,"models":[]}"#,
    )
    .expect("builtin manifest");
    let user_path = config.join("user.models.jsonc");
    let user_manifest = |name: &str| {
        format!(
            r#"{{"schemaVersion":1,"models":[{{"id":"memo_probe_7f3c","name":"{name}","type":"image"}}]}}"#
        )
    };
    std::fs::write(&user_path, user_manifest("Alpha")).expect("user manifest");
    let (_, state) = create_app_with_state(test_settings(&temp)).expect("app");
    let names = |rows: &[Value]| {
        rows.iter()
            .filter(|row| row["id"] == "memo_probe_7f3c")
            .map(|row| row["name"].as_str().unwrap_or_default().to_owned())
            .collect::<Vec<_>>()
    };

    let (rows, user_ids) = crate::models::merged_model_manifest_entries(&state)
        .await
        .expect("merged rows");
    assert_eq!(names(&rows), ["Alpha"]);
    assert!(user_ids.contains("memo_probe_7f3c"));

    // A second state over identical text (another directory) reads the same merge.
    let other = tempfile::tempdir().expect("temp dir");
    let other_config = other.path().join("config/manifests");
    std::fs::create_dir_all(&other_config).expect("manifest dir");
    for name in ["builtin.models.jsonc", "user.models.jsonc"] {
        std::fs::copy(config.join(name), other_config.join(name)).expect("copy manifest");
    }
    let (_, other_state) = create_app_with_state(test_settings(&other)).expect("app");
    let (other_rows, _) = crate::models::merged_model_manifest_entries(&other_state)
        .await
        .expect("merged rows");
    assert_eq!(other_rows, rows);

    // Same length, original mtime restored: a file-identity key would call this unchanged.
    let modified = std::fs::metadata(&user_path)
        .and_then(|metadata| metadata.modified())
        .expect("mtime");
    std::fs::write(&user_path, user_manifest("Bravo")).expect("rewrite user manifest");
    std::fs::File::options()
        .write(true)
        .open(&user_path)
        .and_then(|file| file.set_times(std::fs::FileTimes::new().set_modified(modified)))
        .expect("restore mtime");
    assert_eq!(
        std::fs::metadata(&user_path).expect("metadata").len() as usize,
        user_manifest("Alpha").len()
    );
    let (rows, _) = crate::models::merged_model_manifest_entries(&state)
        .await
        .expect("merged rows");
    assert_eq!(names(&rows), ["Bravo"]);

    std::fs::remove_file(&user_path).expect("remove user manifest");
    let (rows, user_ids) = crate::models::merged_model_manifest_entries(&state)
        .await
        .expect("merged rows");
    assert!(names(&rows).is_empty());
    assert!(user_ids.is_empty());
}
