//! SW-7415 / SW-F397 API acceptance tests for Gemma 4 31B and Gemma 4 26B-A4B image describers:
//! - E10: Offered in Create Prompt Batch from Dataset and Prompt from image (single reference,
//!   multi-reference mood board, and Ideogram structured caption).
//! - E11 / D5: Refine prompt, film planner, magic prompt, and MiniMax-H3-Image expander refuse
//!   both Gemma 4 describers and remain on Qwen3.8.
//! - E12 / D4: Existing 8B Vision Captioner remains default; Qwen3.8 and Qwen4 remain available.
//! - E13: Optional downloads with pinned revisions, single-tier download isolation (installing q4
//!   of 31B never downloads q8/bf16 or 26B-A4B; installing q4 of 26B-A4B never downloads q8/bf16,
//!   31B, or a draft), uninstalled tier refused before queueing, and catalog copy states reduced
//!   refusals and per-tier memory floors.

use super::support::*;
use sceneworks_core::dataset_batch_describe::{
    GEMMA4_26B_A4B_DESCRIBER, GEMMA4_31B_ASSISTANT_DRAFT_REPO, GEMMA4_31B_DESCRIBER,
    QWEN38_27B_DESCRIBER, QWEN4_35B_A3B_DESCRIBER, VISION_CAPTIONER_REPO,
};

fn png_rgb(w: u32, h: u32, shade: u8) -> Vec<u8> {
    let mut out = Vec::new();
    image::RgbImage::from_pixel(w, h, image::Rgb([shade, 80, 140]))
        .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .expect("encode image");
    out
}

fn private_hub(state: &crate::AppState) -> sceneworks_core::hf_home::test_support::CacheRootGuard {
    let data = state.settings.data_dir.clone();
    sceneworks_core::hf_home::test_support::CacheRootGuard::new(data.clone(), data.join("hub"))
}

fn describer_tier_row(model_id: &str, platform: &str, tier: &str) -> Value {
    let entry = sceneworks_core::builtin_manifests::builtin_model_entry(model_id)
        .unwrap_or_else(|| panic!("{model_id} is a builtin"));
    entry["downloads"]
        .as_array()
        .expect("downloads")
        .iter()
        .find(|row| {
            row.get("variant").and_then(Value::as_str) == Some(tier)
                && row
                    .get("platforms")
                    .and_then(Value::as_array)
                    .is_some_and(|platforms| platforms.iter().any(|p| p.as_str() == Some(platform)))
        })
        .unwrap_or_else(|| panic!("{model_id} {tier} row for {platform}"))
        .clone()
}

fn seed_describer_tier(model_id: &str, data_dir: &std::path::Path, tier: &str) {
    let row = describer_tier_row(model_id, std::env::consts::OS, tier);
    let repo = row["repo"].as_str().expect("repo");
    let revision = row["revision"].as_str().expect("revision");
    let snapshot = huggingface_repo_cache_path(data_dir, repo)
        .expect("valid repo")
        .join("snapshots")
        .join(revision);
    for selector in row["files"].as_array().expect("files") {
        let file = selector.as_str().expect("selector").replace('*', "fixture");
        let path = snapshot.join(&file);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("tier dir");
        let body = if file.ends_with(".safetensors.index.json") {
            json!({ "weight_map": { "w": "model-fixture.safetensors" } }).to_string()
        } else {
            "fixture".to_owned()
        };
        std::fs::write(path, body).expect("tier file");
    }
}

async fn fixture_with_dataset_and_assets(
    temp_dir: &tempfile::TempDir,
) -> (axum::Router, String, String, Vec<String>, crate::AppState) {
    let (app, state) = create_app_with_state(test_settings(temp_dir)).expect("app creates");
    let (_, project) = create_project(app.clone(), &"Gemma 4 describer project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (status, upload) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/training/uploads"),
        "sample.png",
        "image/png",
        &png_rgb(16, 8, 90),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{upload}");

    let (status, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Gemma 4 dataset",
            "items": [{ "path": upload["file"]["path"], "displayName": "sample.png" }],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{dataset}");
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();

    let mut asset_ids = Vec::new();
    for index in 0..2u8 {
        let (status, asset) = request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{project_id}/assets"),
            &format!("ref_{index}.png"),
            "image/png",
            &png_rgb(16, 12, 40 + index * 80),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{asset}");
        asset_ids.push(asset["id"].as_str().expect("asset id").to_owned());
    }

    (app, project_id, dataset_id, asset_ids, state)
}

/// E10 & E11: Both Gemma 4 31B and Gemma 4 26B-A4B are accepted in Create Prompt Batch from
/// Dataset and Prompt from image (single reference, multi-reference mood board, and Ideogram
/// structured caption) once the requested tier is installed, while uninstalled tiers are refused
/// before queueing.
#[tokio::test]
async fn gemma4_describers_accept_batch_describe_multi_reference_and_ideogram_caption() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, asset_ids, state) =
        fixture_with_dataset_and_assets(&temp_dir).await;
    let _hub = private_hub(&state);
    let batch_route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");

    // Seed ONLY q4 of Gemma 4 31B: q8/bf16 of 31B and every tier of 26B-A4B remain refused.
    seed_describer_tier(
        GEMMA4_31B_DESCRIBER.model_id,
        &state.settings.data_dir,
        "q4",
    );

    for (describer, tier) in [
        (&GEMMA4_31B_DESCRIBER, "q8"),
        (&GEMMA4_31B_DESCRIBER, "bf16"),
        (&GEMMA4_26B_A4B_DESCRIBER, "q4"),
    ] {
        let (status, refused) = request(
            app.clone(),
            "POST",
            &batch_route,
            json!({ "model": describer.repo, "variant": tier }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::CONFLICT,
            "{} {tier}: {refused}",
            describer.model_id
        );
        let (status, refused) = request(
            app.clone(),
            "POST",
            "/api/v1/prompts/refine",
            json!({
                "task": "image_describe",
                "sourceAssetIds": asset_ids,
                "projectId": project_id,
                "model": describer.repo,
                "variant": tier,
            }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::CONFLICT,
            "{} {tier}: {refused}",
            describer.model_id
        );
    }

    // Seed q4 of 26B-A4B too and verify both Gemma 4 models on all image-to-prompt paths.
    seed_describer_tier(
        GEMMA4_26B_A4B_DESCRIBER.model_id,
        &state.settings.data_dir,
        "q4",
    );

    for describer in [&GEMMA4_31B_DESCRIBER, &GEMMA4_26B_A4B_DESCRIBER] {
        // Dataset batch describe (defaults to q4 when variant omitted, and accepts explicit q4).
        for variant in [None, Some("q4")] {
            let mut body = json!({
                "model": describer.repo,
                "reviewMode": "thorough",
                "promptExclusions": ["textAndWatermarks"],
            });
            if let Some(v) = variant {
                body["variant"] = json!(v);
            }
            let (status, job) = request(app.clone(), "POST", &batch_route, body).await;
            assert_eq!(
                status,
                StatusCode::CREATED,
                "{} {variant:?}: {job}",
                describer.model_id
            );
            assert_eq!(job["payload"]["model"], describer.repo);
            assert_eq!(job["payload"]["variant"], "q4");
            assert_eq!(job["payload"]["reviewMode"], "thorough");
        }

        // Prompt from image: multi-reference mood board (`image_describe`) and Ideogram structured
        // caption (`image_caption`, both single-ref and mood board).
        for (task, payload_assets) in [
            ("image_describe", json!({ "sourceAssetIds": asset_ids })),
            ("image_caption", json!({ "sourceAssetId": asset_ids[0] })),
            ("image_caption", json!({ "sourceAssetIds": asset_ids })),
        ] {
            let mut body = payload_assets;
            body["task"] = json!(task);
            body["projectId"] = json!(project_id);
            body["model"] = json!(describer.repo);
            body["variant"] = json!("q4");
            let (status, job) = request(app.clone(), "POST", "/api/v1/prompts/refine", body).await;
            assert_eq!(
                status,
                StatusCode::CREATED,
                "{} {task}: {job}",
                describer.model_id
            );
            assert_eq!(job["payload"]["model"], describer.repo);
            assert_eq!(job["payload"]["variant"], "q4");
        }
    }
}

struct EnvRestore {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}

impl EnvRestore {
    fn set(key: &'static str, val: &str) -> Self {
        let prev = std::env::var_os(key);
        std::env::set_var(key, val);
        Self { key, prev }
    }
}

impl Drop for EnvRestore {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

/// E13: Single-tier download isolation — downloading q4 of Gemma 4 31B downloads only q4 files
/// (plus its soft assistant co-requisite) and never q8/bf16 or 26B-A4B; downloading q4 of Gemma 4
/// 26B-A4B downloads only q4 files and never q8/bf16, 31B, or a draft.
#[tokio::test]
async fn gemma4_single_tier_download_isolates_tiers_and_models() {
    let _size_guard = EnvRestore::set("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let models: Vec<_> = [
        GEMMA4_31B_DESCRIBER.model_id,
        GEMMA4_26B_A4B_DESCRIBER.model_id,
    ]
    .iter()
    .map(|id| {
        sceneworks_core::builtin_manifests::builtin_model_entry(id)
            .unwrap_or_else(|| panic!("{id} is a builtin"))
            .clone()
    })
    .collect();
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        json!({ "schemaVersion": 1, "models": models }).to_string(),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);

    let (app, _, _, _, state) = fixture_with_dataset_and_assets(&temp_dir).await;
    let _hub = private_hub(&state);

    for (describer, expect_assistant) in [
        (&GEMMA4_31B_DESCRIBER, true),
        (&GEMMA4_26B_A4B_DESCRIBER, false),
    ] {
        let (_, before_jobs) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
        let before_ids: std::collections::HashSet<String> = before_jobs
            .as_array()
            .expect("jobs list")
            .iter()
            .filter_map(|j| j["id"].as_str().map(str::to_owned))
            .collect();

        let (status, download) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/models/{}/download", describer.model_id),
            json!({ "variant": "q4" }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::CREATED,
            "{}: {download}",
            describer.model_id
        );
        let payload = &download["payload"];
        let expected_row = describer_tier_row(describer.model_id, std::env::consts::OS, "q4");
        assert_eq!(payload["repo"], expected_row["repo"]);
        assert_ne!(payload["repo"], describer.repo);
        assert_eq!(payload["revision"], expected_row["revision"]);
        assert_eq!(payload["files"], expected_row["files"]);
        assert_eq!(payload["variant"], "q4");
        let files = payload["files"].as_array().expect("files");
        assert!(
            files
                .iter()
                .all(|f| f.as_str().is_some_and(|s| s.starts_with("q4/"))),
            "{}: q4 download must never include sibling tier files: {files:?}",
            describer.model_id
        );

        // Verify the exact set of queued ModelDownload jobs via GET /api/v1/jobs.
        let (jobs_status, after_jobs) =
            request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
        assert_eq!(jobs_status, StatusCode::OK);
        let new_jobs: Vec<&Value> = after_jobs
            .as_array()
            .expect("jobs list")
            .iter()
            .filter(|j| j["id"].as_str().is_some_and(|id| !before_ids.contains(id)))
            .collect();
        let new_repos: Vec<&str> = new_jobs
            .iter()
            .filter_map(|j| j["payload"]["repo"].as_str())
            .collect();
        if expect_assistant {
            assert_eq!(
                new_jobs.len(),
                2,
                "31B q4 download must queue primary q4 + soft assistant only: {new_repos:?}"
            );
            assert!(
                new_repos.contains(&expected_row["repo"].as_str().unwrap()),
                "{new_repos:?}"
            );
            assert!(
                new_repos.contains(&GEMMA4_31B_ASSISTANT_DRAFT_REPO),
                "31B q4 download must queue assistant co-requisite: {new_repos:?}"
            );
        } else {
            assert_eq!(
                new_jobs.len(),
                1,
                "26B-A4B q4 download must queue primary q4 only (no draft, no sibling tiers): {new_repos:?}"
            );
            assert_eq!(new_repos, vec![expected_row["repo"].as_str().unwrap()]);
        }
    }
}

/// E13, D4, D5: Catalog entries disclose reduced refusals and per-tier memory floors, 8B Vision
/// Captioner stays the default, Qwen3.8/Qwen4 remain available, and text-only prompt tasks stay
/// strictly off Gemma 4.
#[tokio::test]
async fn gemma4_catalog_copy_floors_defaults_and_task_restrictions() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let shipped_models: Vec<_> = [
        "vision_caption_qwen3vl_8b",
        QWEN38_27B_DESCRIBER.model_id,
        QWEN4_35B_A3B_DESCRIBER.model_id,
        GEMMA4_31B_DESCRIBER.model_id,
        GEMMA4_26B_A4B_DESCRIBER.model_id,
    ]
    .iter()
    .map(|id| {
        sceneworks_core::builtin_manifests::builtin_model_entry(id)
            .unwrap_or_else(|| panic!("{id} is a builtin"))
            .clone()
    })
    .collect();
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        json!({ "schemaVersion": 1, "models": shipped_models }).to_string(),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);

    let (app, project_id, dataset_id, _, state) = fixture_with_dataset_and_assets(&temp_dir).await;
    let _hub = private_hub(&state);

    // 1. Catalog entries carry reduced-refusals copy and exact per-tier memory floors.
    let (status, catalog) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let models = catalog.as_array().expect("catalog array");

    for (model_id, expected_candle, expected_mlx) in [
        (
            GEMMA4_31B_DESCRIBER.model_id,
            json!({ "q4": 24, "q8": 40, "bf16": 80 }),
            json!({ "q4": 32, "q8": 48, "bf16": 96 }),
        ),
        (
            GEMMA4_26B_A4B_DESCRIBER.model_id,
            json!({ "q4": 20, "q8": 32, "bf16": 64 }),
            json!({ "q4": 24, "q8": 48, "bf16": 64 }),
        ),
    ] {
        let entry = models
            .iter()
            .find(|m| m["id"] == model_id)
            .unwrap_or_else(|| panic!("{model_id} missing from /api/v1/models"));
        assert_eq!(entry["autoDownload"], false, "{model_id}");
        let desc = entry["ui"]["description"]
            .as_str()
            .expect("ui.description")
            .to_lowercase();
        assert!(
            desc.contains("reduced refusals"),
            "{model_id} description must mention reduced refusals: {desc}"
        );
        assert_eq!(
            entry["candle"]["minMemoryGbByTier"], expected_candle,
            "{model_id}"
        );
        assert_eq!(
            entry["mlx"]["minMemoryGbByTier"], expected_mlx,
            "{model_id}"
        );
    }

    // Qwen3.8 and Qwen4 remain present in the catalog.
    for existing_id in [
        QWEN38_27B_DESCRIBER.model_id,
        QWEN4_35B_A3B_DESCRIBER.model_id,
    ] {
        assert!(
            models.iter().any(|m| m["id"] == existing_id),
            "{existing_id} must remain in catalog"
        );
    }

    // 2. D4: Omitting `model` in Dataset Batch Describe still defaults to 8B Vision Captioner.
    let batch_route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");
    let (status, job) = request(app.clone(), "POST", &batch_route, json!({})).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["model"], VISION_CAPTIONER_REPO);

    // 3. D5: Refine prompt, film planner, and magic_prompt refuse both Gemma 4 models even when
    // every tier is installed.
    for describer in [&GEMMA4_31B_DESCRIBER, &GEMMA4_26B_A4B_DESCRIBER] {
        for tier in describer.tiers {
            seed_describer_tier(describer.model_id, &state.settings.data_dir, tier);
        }
        for task in [
            None,
            Some("refine"),
            Some("film_plan"),
            Some("magic_prompt"),
        ] {
            for variant in [Some("q4"), None] {
                let mut body = json!({
                    "prompt": "a quiet street at dusk",
                    "workflow": "image",
                    "model": describer.repo,
                });
                if let Some(task) = task {
                    body["task"] = json!(task);
                }
                if let Some(variant) = variant {
                    body["variant"] = json!(variant);
                }
                let (status, refused) =
                    request(app.clone(), "POST", "/api/v1/prompts/refine", body).await;
                assert_eq!(
                    status,
                    StatusCode::BAD_REQUEST,
                    "{} {task:?} {variant:?}: {refused}",
                    describer.model_id
                );
                assert_eq!(
                    refused["detail"],
                    format!(
                        "This prompt task cannot use the {}.",
                        describer.display_name()
                    ),
                    "{} {task:?} {variant:?}",
                    describer.model_id
                );
            }
        }
    }
}
