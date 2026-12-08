//! rust-api dataset batch describe tests (SW-7082, SW-7083): job enqueue, item subset in dataset
//! order, default/custom prompt carriage, JoyCaption as the second describer, and the 400s for an
//! unsupported model, an unknown item and an oversized prompt.
use super::support::*;
use sceneworks_core::dataset_batch_describe::{
    JOYCAPTION_REPO, MAX_DESCRIBE_PROMPT_CHARS, MAX_JOYCAPTION_DESCRIBE_PROMPT_CHARS,
    QWEN38_27B_DESCRIBER_MODEL_ID, QWEN38_27B_DESCRIBER_REPO, VISION_CAPTIONER_REPO,
};

fn png_rgb(w: u32, h: u32, shade: u8) -> Vec<u8> {
    let mut out = Vec::new();
    image::RgbImage::from_pixel(w, h, image::Rgb([shade, 64, 128]))
        .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .expect("encode image");
    out
}

/// A project with one dataset of three images. Returns (app, project id, dataset id, item ids,
/// item relative paths, app state).
async fn dataset_fixture(
    temp_dir: &tempfile::TempDir,
) -> (
    axum::Router,
    String,
    String,
    Vec<String>,
    Vec<String>,
    crate::AppState,
) {
    let (app, state) = create_app_with_state(test_settings(temp_dir)).expect("app creates");
    let (_, project) = create_project(app.clone(), &"Batch describe project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let mut items = Vec::new();
    for index in 0..3u8 {
        let (status, upload) = request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{project_id}/training/uploads"),
            &format!("image_{index}.png"),
            "image/png",
            &png_rgb(16, 8, index * 60),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{upload}");
        items.push(json!({
            "path": upload["file"]["path"],
            "displayName": format!("image_{index}.png"),
        }));
    }
    let (status, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({ "name": "Describe set", "items": items }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{dataset}");
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let field = |key: &str| -> Vec<String> {
        dataset["items"]
            .as_array()
            .expect("items")
            .iter()
            .map(|item| item[key].as_str().expect("item field").to_owned())
            .collect()
    };
    (
        app,
        project_id,
        dataset_id,
        field("id"),
        field("path"),
        state,
    )
}

#[tokio::test]
async fn batch_describe_forwards_content_exclusions_without_replacing_the_prompt() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, _, _, _) = dataset_fixture(&temp_dir).await;
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");
    let exclusions = json!([
        "identifyingCharacteristics",
        "clothingAndAccessories",
        "colorMode",
        "style",
        "textAndWatermarks"
    ]);
    let (status, job) = request(
        app.clone(),
        "POST",
        &route,
        json!({"promptExclusions": exclusions}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["promptExclusions"], exclusions);
    assert!(job["payload"].get("prompt").is_none());
    let (status, _) = request(
        app,
        "POST",
        &route,
        json!({"promptExclusions": ["unknown"]}),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn batch_describe_job_enqueues_every_image_with_the_vision_captioner_by_default() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, item_ids, paths, _) = dataset_fixture(&temp_dir).await;
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");

    let (status, job) = request(app.clone(), "POST", &route, json!({})).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "dataset_batch_describe");
    assert_eq!(job["title"], "Describe Dataset Images — Describe set");
    let payload = &job["payload"];
    assert_eq!(payload["kind"], "dataset_batch_describe");
    assert_eq!(payload["model"], VISION_CAPTIONER_REPO);
    assert_eq!(payload["reviewMode"], "fast");
    assert_eq!(payload["resetPreviousResults"], true);
    assert_eq!(payload["datasetId"], dataset_id.as_str());
    assert_eq!(payload["datasetName"], "Describe set");
    assert!(
        payload.get("prompt").is_none(),
        "no prompt means the worker's default instruction"
    );
    let job_items = payload["items"].as_array().expect("job items");
    assert_eq!(job_items.len(), 3);
    for ((job_item, item_id), path) in job_items.iter().zip(&item_ids).zip(&paths) {
        assert_eq!(job_item["itemId"], item_id.as_str());
        assert_eq!(job_item["relativePath"], path.as_str());
        assert!(job_item["imagePath"]
            .as_str()
            .unwrap()
            .ends_with(path.as_str()));
    }
}

#[tokio::test]
async fn batch_describe_freezes_explicit_thorough_review_and_refuses_invalid_modes() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, _, _, _) = dataset_fixture(&temp_dir).await;
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");
    let (status, job) = request(
        app.clone(),
        "POST",
        &route,
        json!({"reviewMode":"thorough"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["reviewMode"], "thorough");
    let (status, _) = request(
        app.clone(),
        "POST",
        &route,
        json!({"model":JOYCAPTION_REPO,"reviewMode":"thorough"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    for invalid in [json!("unknown"), json!(false), Value::Null] {
        let (status, _) = request(app.clone(), "POST", &route, json!({"reviewMode":invalid})).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }
}

#[tokio::test]
async fn batch_describe_subset_keeps_dataset_order_and_carries_the_custom_prompt() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, item_ids, _, _) = dataset_fixture(&temp_dir).await;
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");

    let (status, job) = request(
        app.clone(),
        "POST",
        &route,
        json!({
            "model": VISION_CAPTIONER_REPO,
            "prompt": "  Describe only the clothing.  ",
            // Asked for out of order: the job still describes them in dataset order.
            "itemIds": [item_ids[2], item_ids[0]],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["prompt"], "Describe only the clothing.");
    assert!(job["payload"].get("resetPreviousResults").is_none());
    let ids: Vec<_> = job["payload"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["itemId"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(ids, vec![item_ids[0].clone(), item_ids[2].clone()]);

    // A blank prompt is the default instruction, not an empty one.
    let (status, job) = request(
        app.clone(),
        "POST",
        &route,
        json!({ "prompt": "   ", "itemIds": [item_ids[1]] }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert!(job["payload"].get("prompt").is_none());
    assert_eq!(job["payload"]["items"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn batch_describe_refuses_other_models_unknown_items_and_oversized_prompts() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, _, _, _) = dataset_fixture(&temp_dir).await;
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");
    for (body, field, expect) in [
        (
            json!({ "model": "someone/other-vlm" }),
            "model",
            "Unsupported describe model",
        ),
        (
            json!({ "model": "fancyfeast/llama-joycaption-alpha-two-hf-llava" }),
            "model",
            "Unsupported describe model",
        ),
        (
            json!({ "model": QWEN38_27B_DESCRIBER_REPO, "variant": "q2" }),
            "variant",
            "Unsupported describe tier",
        ),
        (
            json!({ "variant": "q4" }),
            "variant",
            "not available for this model",
        ),
        (
            json!({ "itemIds": ["not_an_item"] }),
            "itemIds",
            "Unknown dataset item id(s): not_an_item.",
        ),
        (
            json!({ "itemIds": [] }),
            "itemIds",
            "at least one dataset item",
        ),
        (
            json!({ "prompt": "x".repeat(MAX_DESCRIBE_PROMPT_CHARS + 1) }),
            "prompt",
            "at most",
        ),
        (
            json!({
                "model": JOYCAPTION_REPO,
                "prompt": "x".repeat(MAX_JOYCAPTION_DESCRIBE_PROMPT_CHARS + 1),
            }),
            "prompt",
            "at most 3000 characters",
        ),
    ] {
        let (status, error) = request(app.clone(), "POST", &route, body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {error}");
        assert_eq!(error["context"]["field"], field, "{error}");
        assert!(
            error["detail"]
                .as_str()
                .unwrap_or_default()
                .contains(expect)
                || error["message"]
                    .as_str()
                    .unwrap_or_default()
                    .contains(expect)
                || error.to_string().contains(expect),
            "{error}"
        );
    }
}

#[tokio::test]
async fn batch_describe_accepts_joycaption_with_its_own_prompt_limit() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, item_ids, _, _) = dataset_fixture(&temp_dir).await;
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");

    let (status, job) = request(
        app.clone(),
        "POST",
        &route,
        json!({ "model": format!("  {JOYCAPTION_REPO} "), "itemIds": [item_ids[1]] }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "dataset_batch_describe");
    assert_eq!(job["payload"]["model"], JOYCAPTION_REPO);
    assert!(job["payload"].get("prompt").is_none());
    assert_eq!(job["payload"]["items"].as_array().unwrap().len(), 1);

    // An instruction exactly at JoyCaption's limit is accepted.
    let at_limit = "x".repeat(MAX_JOYCAPTION_DESCRIBE_PROMPT_CHARS);
    let (status, job) = request(
        app.clone(),
        "POST",
        &route,
        json!({ "model": JOYCAPTION_REPO, "prompt": at_limit }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(
        job["payload"]["prompt"].as_str().unwrap().chars().count(),
        MAX_JOYCAPTION_DESCRIBE_PROMPT_CHARS
    );
}

/// SW-7119: the Qwen3.8 27B describer is the third accepted model. Its job carries the tier (the
/// default when the request names none) and it takes the Vision Captioner's prompt limit.
#[tokio::test]
async fn batch_describe_accepts_the_qwen38_27b_describer_with_a_tier() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, _, _, state) = dataset_fixture(&temp_dir).await;
    let _hub = private_hub(&state);
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");
    for tier in ["q4", "q8", "bf16"] {
        seed_qwen38_tier(&state.settings.data_dir, tier);
    }
    for (tier, expect) in [(None, "q4"), (Some("q8"), "q8"), (Some("bf16"), "bf16")] {
        let mut body = json!({ "model": QWEN38_27B_DESCRIBER_REPO });
        if let Some(tier) = tier {
            body["variant"] = json!(tier);
        }
        let (status, job) = request(app.clone(), "POST", &route, body).await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        assert_eq!(job["payload"]["model"], QWEN38_27B_DESCRIBER_REPO);
        assert_eq!(job["payload"]["variant"], expect);
    }
    // The other describers have no tier, so their jobs carry none.
    let (status, job) = request(app.clone(), "POST", &route, json!({})).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert!(job["payload"].get("variant").is_none());

    let (status, body) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/training/describe-prompt/default?model={QWEN38_27B_DESCRIBER_REPO}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["maxChars"], MAX_DESCRIBE_PROMPT_CHARS);
}

/// SW-7082: the describe worker appends each finished image to `/result-items` (its progress
/// result carries only counts), and the dialog pages them back in dataset order. Only the owning
/// worker may append, and a canceled job still serves the images it finished.
///
/// The describer is served on both native lanes (typed_registry_contract_tests pins the
/// `dataset_batch_describe` cells), so the claim runs once per worker host shape whatever OS
/// runs the test: the MLX/macOS worker and the Candle worker on Linux and Windows. A Candle
/// worker advertises its `candle` lane capability, as the shipped Candle worker does.
#[tokio::test]
async fn batch_describe_items_are_appended_by_the_owner_and_paged_back_in_order() {
    for (route, lane) in [
        (TestPortableRoute::MlxMacos, "mlx"),
        (TestPortableRoute::CandleLinux, "candle"),
        (TestPortableRoute::CandleWindows, "candle"),
    ] {
        batch_describe_items_round_trip_on(route, lane).await;
    }
}

async fn batch_describe_items_round_trip_on(worker_route: TestPortableRoute, lane: &str) {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, item_ids, _, state) = dataset_fixture(&temp_dir).await;
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");
    let (status, job) = request(app.clone(), "POST", &route, json!({})).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let job_id = job["id"].as_str().expect("job id").to_owned();
    const WORKER: &str = "test-describe-worker";
    // Admission froze every native route at creation; the claim runs on the one this worker is.
    assert!(
        state
            .jobs_store
            .portable_model_binding(&job_id)
            .expect("binding reads")
            .is_some(),
        "the describe job is bound when it is created"
    );
    let claim = claim_job_as_worker_on_route(
        &app,
        &job_id,
        WORKER,
        &["gpu", "prompt_refine", lane],
        worker_route,
    )
    .await;

    let items_route = format!("/api/v1/jobs/{job_id}/result-items");
    let item = |index: usize| {
        json!({
            "position": index,
            "item": { "itemId": item_ids[index], "description": format!("image {index}") },
        })
    };
    // Appended out of order; read back by position.
    for index in [1, 0] {
        let (status, body) = request(
            app.clone(),
            "POST",
            &items_route,
            json!({ "workerId": WORKER, "items": [item(index)] }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }
    let (status, body) = request(
        app.clone(),
        "POST",
        &items_route,
        json!({ "workerId": "someone-else", "items": [item(2)] }),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    let (status, body) = request(
        app.clone(),
        "POST",
        &items_route,
        json!({ "workerId": WORKER, "items": [{ "position": 2, "item": { "description": "x" } }] }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "an item needs an id: {body}"
    );

    let (status, body) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "workerId": WORKER, "status": "canceled", "stage": "canceled", "progress": 1.0,
                "message": "canceled", "result": { "processedCount": 2, "itemCount": 3 },
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, page) = request(
        app.clone(),
        "GET",
        &format!("{items_route}?offset=0&limit=1"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{page}");
    assert_eq!(page["total"], 2);
    assert_eq!(page["nextOffset"], 1);
    assert_eq!(page["items"][0]["itemId"], item_ids[0].as_str());
    let (_, page) = request(
        app.clone(),
        "GET",
        &format!("{items_route}?offset=1"),
        Value::Null,
    )
    .await;
    assert_eq!(page["items"][0]["itemId"], item_ids[1].as_str());
    assert_eq!(page["items"][0]["description"], "image 1");
    assert_eq!(page["nextOffset"], Value::Null);

    let (status, _) = request(
        app.clone(),
        "GET",
        "/api/v1/jobs/missing-job/result-items",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn batch_describe_jobs_list_the_datasets_runs_newest_first() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, item_ids, _, _) = dataset_fixture(&temp_dir).await;
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");

    let (status, empty) = request(app.clone(), "GET", &route, Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{empty}");
    assert_eq!(empty, json!([]));

    let (status, first) = request(
        app.clone(),
        "POST",
        &route,
        json!({ "itemIds": [item_ids[0]] }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{first}");
    // Each payload item records the image's identity when it was described.
    assert!(first["payload"]["items"][0]
        .as_object()
        .expect("payload item")
        .contains_key("contentHash"));
    let (status, second) = request(app.clone(), "POST", &route, json!({})).await;
    assert_eq!(status, StatusCode::CREATED, "{second}");
    // A canceled run still lists: its stored descriptions are the user's work.
    let (status, canceled) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{}/cancel", first["id"].as_str().unwrap()),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{canceled}");

    let (status, jobs) = request(app.clone(), "GET", &route, Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{jobs}");
    let ids: Vec<_> = jobs
        .as_array()
        .expect("job list")
        .iter()
        .map(|job| job["id"].clone())
        .collect();
    assert_eq!(ids, vec![second["id"].clone(), first["id"].clone()]);
    assert_eq!(jobs[0]["payload"]["resetPreviousResults"], true);
    assert!(jobs[1]["payload"].get("resetPreviousResults").is_none());

    // Only the unfinished job: the canceled one is left out.
    let (status, unfinished) = request(
        app.clone(),
        "GET",
        &format!("{route}?unfinished=true"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{unfinished}");
    assert_eq!(unfinished.as_array().map(|jobs| jobs.len()), Some(1));
    assert_eq!(unfinished[0]["id"], second["id"]);

    // Paged: offset skips the newest jobs, limit caps the page.
    let (status, page) = request(
        app.clone(),
        "GET",
        &format!("{route}?offset=1&limit=1"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{page}");
    assert_eq!(page.as_array().map(|jobs| jobs.len()), Some(1));
    assert_eq!(page[0]["id"], first["id"]);

    // Another dataset's history is separate.
    let other = format!(
        "/api/v1/projects/{project_id}/training/datasets/other-dataset/batch-describe-jobs"
    );
    let (status, none) = request(app.clone(), "GET", &other, Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{none}");
    assert_eq!(none, json!([]));
}

// ── Qwen3.8 27B tiers: install, source binding, routing and refusal (SW-7121) ───────────────

/// The catalog row of the 27B's `tier` on `platform`.
fn qwen38_tier_row(platform: &str, tier: &str) -> Value {
    describer_tier_row(QWEN38_27B_DESCRIBER_MODEL_ID, platform, tier)
}

/// The catalog row of the `model_id` describer's `tier` on `platform`.
fn describer_tier_row(model_id: &str, platform: &str, tier: &str) -> Value {
    let mut entry = Value::Object(
        sceneworks_core::builtin_manifests::builtin_model_entry(model_id)
            .expect("the describer is a builtin")
            .clone(),
    );
    crate::models::retain_downloads_for_os(&mut entry, platform);
    entry["downloads"]
        .as_array()
        .expect("downloads")
        .iter()
        .find(|row| row["variant"] == tier)
        .cloned()
        .unwrap_or_else(|| panic!("{platform} has a {tier} row"))
}

/// The folder `platform`'s `tier` row names in its re-host snapshot (`q4-full/...` gives `q4-full/`).
fn qwen38_tier_folder(platform: &str, tier: &str) -> String {
    let row = qwen38_tier_row(platform, tier);
    let first = row["files"][0].as_str().expect("a file");
    format!("{}/", first.split_once('/').expect("a tier folder").0)
}

/// Give this app its own Hugging Face cache, so tiers staged by a test running alongside never
/// read as installed here. Hold the guard for the whole test.
fn private_hub(state: &crate::AppState) -> sceneworks_core::hf_home::test_support::CacheRootGuard {
    sceneworks_core::hf_home::test_support::CacheRootGuard::new(
        state.settings.data_dir.clone(),
        state.settings.data_dir.join("cache/huggingface/hub"),
    )
}

/// Stage `tier` of the 27B in this host's Hugging Face cache, one file per selector of its row,
/// exactly where a finished download of that tier leaves it.
fn seed_qwen38_tier(data_dir: &std::path::Path, tier: &str) {
    seed_describer_tier(QWEN38_27B_DESCRIBER_MODEL_ID, data_dir, tier);
}

/// [`seed_qwen38_tier`] for the `model_id` describer.
fn seed_describer_tier(model_id: &str, data_dir: &std::path::Path, tier: &str) {
    let row = describer_tier_row(model_id, std::env::consts::OS, tier);
    let repo = row["repo"].as_str().expect("repo");
    let revision = row["revision"].as_str().expect("revision");
    let cache = huggingface_repo_cache_path(data_dir, repo).expect("cache path");
    std::fs::create_dir_all(cache.join("refs")).expect("refs dir");
    std::fs::write(cache.join("refs/main"), revision).expect("ref");
    for selector in row["files"].as_array().expect("files") {
        let file = selector.as_str().expect("selector").replace('*', "fixture");
        let path = cache.join("snapshots").join(revision).join(&file);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("snapshot dir");
        // A shard index names the one staged shard, so the sharded tier reads complete.
        let body = if file.ends_with(".safetensors.index.json") {
            json!({ "weight_map": { "w": "model-fixture.safetensors" } }).to_string()
        } else {
            "fixture".to_owned()
        };
        std::fs::write(path, body).expect("fixture file");
    }
}

/// The pinned source the job's binding froze for the 27B on `backend:platform`:
/// (repository, revision, variant, every frozen file).
fn bound_describer_source(
    state: &crate::AppState,
    job_id: &str,
    backend: &str,
    platform: &str,
) -> (String, String, String, Vec<String>) {
    bound_source(
        state,
        job_id,
        backend,
        platform,
        QWEN38_27B_DESCRIBER_MODEL_ID,
    )
}

/// [`bound_describer_source`] for the `model_id` describer.
fn bound_source(
    state: &crate::AppState,
    job_id: &str,
    backend: &str,
    platform: &str,
    model_id: &str,
) -> (String, String, String, Vec<String>) {
    use sceneworks_core::model_artifacts::portable_binding::{
        PortableJobBinding, PortableSourceIdentity,
    };
    let binding: PortableJobBinding = serde_json::from_value(
        state
            .jobs_store
            .portable_model_binding(job_id)
            .expect("binding reads")
            .expect("the job is bound at creation"),
    )
    .expect("binding parses");
    let route = binding
        .select_route(backend, platform)
        .unwrap_or_else(|error| panic!("{backend}:{platform} is admitted: {error}"));
    assert_eq!(route.models.len(), 1, "{backend}:{platform}");
    let model = &route.models[0];
    assert_eq!(model.model_id, model_id);
    assert_eq!(model.members.len(), 1, "one source: the tier's own row");
    let member = &model.members[0];
    let PortableSourceIdentity::Revision { identity } = &member.source else {
        panic!("a catalog tier is a pinned revision: {:?}", member.source);
    };
    (
        identity.repository.clone(),
        identity.revision.clone(),
        identity.variant.clone(),
        member
            .files
            .iter()
            .map(|file| file.relative_path.to_string_lossy().into_owned())
            .collect(),
    )
}

/// The recorded defect: a q4/q8 job bound the full-precision upstream row on every tier, so the
/// re-host folder the worker actually loads was verified by nothing. Each route of a job now
/// freezes the row of the job's tier on that route's platform: the MLX re-host on macOS, the Candle
/// re-host on Linux and Windows, and the upstream repository for full precision.
#[tokio::test]
async fn a_qwen38_job_binds_its_tiers_row_on_every_route() {
    use sceneworks_core::dataset_batch_describe::{
        QWEN38_27B_DESCRIBER_CANDLE_REPO, QWEN38_27B_DESCRIBER_MLX_REPO,
    };
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, _, _, state) = dataset_fixture(&temp_dir).await;
    let _hub = private_hub(&state);
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");
    for tier in ["q4", "q8", "bf16"] {
        seed_qwen38_tier(&state.settings.data_dir, tier);
        let (status, job) = request(
            app.clone(),
            "POST",
            &route,
            json!({ "model": QWEN38_27B_DESCRIBER_REPO, "variant": tier }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{tier}: {job}");
        let job_id = job["id"].as_str().expect("job id");
        for (backend, platform, repo) in [
            ("mlx", "macos", QWEN38_27B_DESCRIBER_MLX_REPO),
            ("candle", "linux", QWEN38_27B_DESCRIBER_CANDLE_REPO),
            ("candle", "windows", QWEN38_27B_DESCRIBER_CANDLE_REPO),
        ] {
            let (bound_repo, revision, variant, files) =
                bound_describer_source(&state, job_id, backend, platform);
            let row = qwen38_tier_row(platform, tier);
            assert_eq!(variant, tier, "{backend}:{platform}");
            assert_eq!(revision, row["revision"], "{backend}:{platform} {tier}");
            if tier == "bf16" {
                assert_eq!(bound_repo, QWEN38_27B_DESCRIBER_REPO, "{platform}");
            } else {
                assert_eq!(bound_repo, repo, "{platform} {tier}");
                let folder = qwen38_tier_folder(platform, tier);
                assert!(
                    !files.is_empty() && files.iter().all(|file| file.starts_with(&folder)),
                    "{platform} {tier} freezes only its own folder: {files:?}"
                );
            }
        }
    }
}

/// AC2: the job routes to a capable worker on each lane, through the binding admission froze
/// (no fixture binding): the MLX worker on macOS and the Candle worker on Linux and Windows.
#[tokio::test]
async fn a_qwen38_job_is_claimed_by_a_capable_worker_on_each_lane() {
    for (worker_route, lane) in [
        (TestPortableRoute::MlxMacos, "mlx"),
        (TestPortableRoute::CandleLinux, "candle"),
        (TestPortableRoute::CandleWindows, "candle"),
    ] {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let (app, project_id, dataset_id, _, _, state) = dataset_fixture(&temp_dir).await;
        let _hub = private_hub(&state);
        seed_qwen38_tier(&state.settings.data_dir, "q4");
        let (status, job) = request(
            app.clone(),
            "POST",
            &format!(
                "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs"
            ),
            json!({ "model": QWEN38_27B_DESCRIBER_REPO }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        claim_job_as_worker_on_route(
            &app,
            job["id"].as_str().expect("job id"),
            "test-27b-describe-worker",
            &["gpu", "prompt_refine", lane],
            worker_route,
        )
        .await;
    }
}

/// A partial tier (a cancelled download: every pinned file but the weights) is not installed:
/// the catalog reports it missing, so the dialog's tier radio shows it unavailable, and the POST
/// is refused with the same 409.
#[tokio::test]
async fn a_partial_qwen38_tier_reads_not_installed_and_is_refused() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    serve_builtin_models(&temp_dir, &[QWEN38_27B_DESCRIBER_MODEL_ID]);
    let (app, project_id, dataset_id, _, _, state) = dataset_fixture(&temp_dir).await;
    let _hub = private_hub(&state);
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");
    seed_qwen38_tier(&state.settings.data_dir, "q4");
    let row = qwen38_tier_row(std::env::consts::OS, "q4");
    let cache =
        huggingface_repo_cache_path(&state.settings.data_dir, row["repo"].as_str().unwrap())
            .unwrap();
    // The MLX folder's one weights file, or the Candle folder's indexed shard (its index stays,
    // naming the shard that is gone).
    let weights = if cfg!(target_os = "macos") {
        "model.safetensors"
    } else {
        "model-fixture.safetensors"
    };
    std::fs::remove_file(
        cache
            .join("snapshots")
            .join(row["revision"].as_str().unwrap())
            .join(format!(
                "{}{weights}",
                qwen38_tier_folder(std::env::consts::OS, "q4")
            )),
    )
    .expect("drop the q4 weights");

    let (status, catalog) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let entry = catalog
        .as_array()
        .expect("catalog rows")
        .iter()
        .find(|entry| entry["id"] == QWEN38_27B_DESCRIBER_MODEL_ID)
        .expect("the 27B is listed");
    let q4 = entry["variants"]
        .as_array()
        .expect("tier states")
        .iter()
        .find(|variant| variant["variant"] == "q4")
        .expect("a q4 state");
    assert_ne!(q4["installState"], "installed", "{q4}");

    let (status, body) = request(
        app.clone(),
        "POST",
        &route,
        json!({ "model": QWEN38_27B_DESCRIBER_REPO, "variant": "q4" }),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert!(
        body["detail"]
            .as_str()
            .expect("detail")
            .starts_with("The q4 tier of Vision Describer (Qwen3.8-27B) is not installed."),
        "{body}"
    );
}

/// Installing one tier leaves the others never downloaded, not torn: with only q4 cached (the
/// bf16 row's pinned snapshot never fetched), the model reads installed with nothing to repair, so
/// Model Manager offers no Fix that would fetch an unselected tier. A genuinely partial q4 (its
/// weights gone) is still a repairable cache.
#[tokio::test]
async fn an_uninstalled_sibling_qwen38_tier_is_not_a_repairable_cache() {
    for partial in [false, true] {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        serve_builtin_models(&temp_dir, &[QWEN38_27B_DESCRIBER_MODEL_ID]);
        let (app, _, _, _, _, state) = dataset_fixture(&temp_dir).await;
        let _hub = private_hub(&state);
        seed_qwen38_tier(&state.settings.data_dir, "q4");
        if partial {
            let row = qwen38_tier_row(std::env::consts::OS, "q4");
            let cache = huggingface_repo_cache_path(
                &state.settings.data_dir,
                row["repo"].as_str().unwrap(),
            )
            .unwrap();
            let weights = if cfg!(target_os = "macos") {
                "model.safetensors"
            } else {
                "model-fixture.safetensors"
            };
            std::fs::remove_file(
                cache
                    .join("snapshots")
                    .join(row["revision"].as_str().unwrap())
                    .join(format!(
                        "{}{weights}",
                        qwen38_tier_folder(std::env::consts::OS, "q4")
                    )),
            )
            .expect("drop the q4 weights");
        }

        let (status, catalog) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        let entry = catalog
            .as_array()
            .expect("catalog rows")
            .iter()
            .find(|entry| entry["id"] == QWEN38_27B_DESCRIBER_MODEL_ID)
            .cloned()
            .expect("the 27B is listed");
        if partial {
            assert_ne!(entry["installState"], "installed", "{entry}");
            assert_eq!(entry["repairAvailable"], true, "{entry}");
        } else {
            assert_eq!(entry["installState"], "installed", "{entry}");
            assert_eq!(entry["repairAvailable"], false, "{entry}");
            assert_eq!(entry["missingRequiredFiles"], json!([]), "{entry}");
        }
    }
}

/// A tier is installed only at the revision its row pins. An older revision of the re-host that
/// `refs/main` names and that holds MORE files (every file of the tier's folder plus a plain
/// twelve-file `q4/` folder of a superseded pin) does not install the tier: the request is refused
/// until the pinned revision is present, then accepted.
#[tokio::test]
async fn a_qwen38_tier_in_an_older_revision_is_not_installed() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, _, _, state) = dataset_fixture(&temp_dir).await;
    let _hub = private_hub(&state);
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");
    let row = qwen38_tier_row(std::env::consts::OS, "q4");
    let cache =
        huggingface_repo_cache_path(&state.settings.data_dir, row["repo"].as_str().unwrap())
            .unwrap();
    let older = cache
        .join("snapshots")
        .join("0123456789abcdef0123456789abcdef01234567");
    for selector in row["files"].as_array().expect("files") {
        let file = selector.as_str().expect("selector").replace('*', "fixture");
        let path = older.join(&file);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("older dir");
        let body = if file.ends_with(".safetensors.index.json") {
            json!({ "weight_map": { "w": "model-fixture.safetensors" } }).to_string()
        } else {
            "fixture".to_owned()
        };
        std::fs::write(path, body).expect("older tier file");
    }
    for index in 0..12 {
        let path = older.join("q4").join(format!("file-{index}.json"));
        std::fs::create_dir_all(path.parent().expect("parent")).expect("older q4 dir");
        std::fs::write(path, "{}").expect("older q4 file");
    }
    std::fs::create_dir_all(cache.join("refs")).expect("refs dir");
    std::fs::write(
        cache.join("refs/main"),
        "0123456789abcdef0123456789abcdef01234567",
    )
    .expect("ref");

    let body = json!({ "model": QWEN38_27B_DESCRIBER_REPO, "variant": "q4" });
    let (status, refused) = request(app.clone(), "POST", &route, body.clone()).await;
    assert_eq!(status, StatusCode::CONFLICT, "{refused}");
    assert!(
        refused["detail"]
            .as_str()
            .expect("detail")
            .starts_with("The q4 tier of Vision Describer (Qwen3.8-27B) is not installed."),
        "{refused}"
    );

    seed_qwen38_tier(&state.settings.data_dir, "q4");
    let (status, job) = request(app.clone(), "POST", &route, body).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
}

/// The Model Manager badge agrees with the job: with an older, fuller revision of the re-host
/// cached (and recorded by a download receipt) but the pinned revision absent, the 27B and its q4
/// tier do not read installed, and the card offers the update to the pinned revision instead.
#[tokio::test]
async fn an_older_fuller_revision_badges_the_qwen38_tier_as_an_update_not_installed() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    serve_builtin_models(&temp_dir, &[QWEN38_27B_DESCRIBER_MODEL_ID]);
    let (app, _, _, _, _, state) = dataset_fixture(&temp_dir).await;
    let _hub = private_hub(&state);
    let row = qwen38_tier_row(std::env::consts::OS, "q4");
    let repo = row["repo"].as_str().expect("repo");
    let older_revision = "0123456789abcdef0123456789abcdef01234567";
    let cache = huggingface_repo_cache_path(&state.settings.data_dir, repo).unwrap();
    let older = cache.join("snapshots").join(older_revision);
    let mut resolved = Vec::new();
    for selector in row["files"].as_array().expect("files") {
        let file = selector.as_str().expect("selector").replace('*', "fixture");
        let path = older.join(&file);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("older dir");
        let body = if file.ends_with(".safetensors.index.json") {
            json!({ "weight_map": { "w": "model-fixture.safetensors" } }).to_string()
        } else {
            "fixture".to_owned()
        };
        std::fs::write(path, body).expect("older tier file");
        resolved.push(file);
    }
    for index in 0..12 {
        let file = format!("q4/file-{index}.json");
        let path = older.join(&file);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("older q4 dir");
        std::fs::write(path, "{}").expect("older q4 file");
        resolved.push(file);
    }
    std::fs::create_dir_all(cache.join("refs")).expect("refs dir");
    std::fs::write(cache.join("refs/main"), older_revision).expect("ref");
    let managed = state
        .settings
        .data_dir
        .join("models")
        .join(sceneworks_core::model_artifacts::artifact_selection::safe_download_dir(repo));
    std::fs::create_dir_all(&managed).expect("managed dir");
    std::fs::write(
        managed.join(".sceneworks-download-complete.json"),
        json!({ "receipts": [{
            "repo": repo,
            "modelId": QWEN38_27B_DESCRIBER_MODEL_ID,
            "variant": "q4",
            "snapshotRevision": older_revision,
            "resolvedFiles": resolved,
        }]})
        .to_string(),
    )
    .expect("receipt");

    let (status, catalog) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let entry = catalog
        .as_array()
        .expect("catalog rows")
        .iter()
        .find(|entry| entry["id"] == QWEN38_27B_DESCRIBER_MODEL_ID)
        .expect("the 27B is listed")
        .clone();
    let q4 = entry["variants"]
        .as_array()
        .expect("tier states")
        .iter()
        .find(|variant| variant["variant"] == "q4")
        .expect("a q4 state")
        .clone();
    assert_ne!(q4["installState"], "installed", "{q4}");
    assert_ne!(entry["installState"], "installed", "{entry}");
    assert_eq!(entry["updateAvailable"], true, "{entry}");
}

/// The Video Editor's native film planner runs the SAME 27B download, never a second 27B model: a
/// film-plan refine job names the describer's repository, freezes the tier this host installed as
/// `variant` (here q8, the only one), and binds that tier's row on every route. With no tier
/// installed it freezes none, leaving the worker's "not installed" refusal to explain it.
#[tokio::test]
async fn the_native_film_planner_runs_on_the_installed_qwen38_tier() {
    use sceneworks_core::dataset_batch_describe::{
        QWEN38_27B_DESCRIBER_CANDLE_REPO, QWEN38_27B_DESCRIBER_MLX_REPO,
    };
    use sceneworks_core::film_workspace::NATIVE_FILM_PLANNER_REPO;
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, state) = create_app_with_state(test_settings(&temp_dir)).expect("app creates");
    let _hub = private_hub(&state);
    let plan = json!({
        "prompt": "Return a film plan JSON object.",
        "task": "film_plan",
        "workflow": "video",
        "model": NATIVE_FILM_PLANNER_REPO,
        "modelId": "minimax_h3",
        "thinkingMode": "enabled"
    });
    assert_eq!(NATIVE_FILM_PLANNER_REPO, QWEN38_27B_DESCRIBER_REPO);

    let (status, job) = request(app.clone(), "POST", "/api/v1/prompts/refine", plan.clone()).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert!(job["payload"].get("variant").is_none(), "{job}");

    seed_qwen38_tier(&state.settings.data_dir, "q8");
    let (status, job) = request(app.clone(), "POST", "/api/v1/prompts/refine", plan).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["variant"], "q8");
    assert_eq!(job["payload"]["model"], NATIVE_FILM_PLANNER_REPO);
    let job_id = job["id"].as_str().expect("job id");
    for (backend, platform, repo) in [
        ("mlx", "macos", QWEN38_27B_DESCRIBER_MLX_REPO),
        ("candle", "linux", QWEN38_27B_DESCRIBER_CANDLE_REPO),
        ("candle", "windows", QWEN38_27B_DESCRIBER_CANDLE_REPO),
    ] {
        let (bound_repo, revision, variant, files) =
            bound_describer_source(&state, job_id, backend, platform);
        assert_eq!(
            (bound_repo.as_str(), variant.as_str()),
            (repo, "q8"),
            "{backend}:{platform}"
        );
        assert_eq!(revision, qwen38_tier_row(platform, "q8")["revision"]);
        assert!(
            !files.is_empty() && files.iter().all(|file| file.starts_with("q8-full/")),
            "{backend}:{platform} {files:?}"
        );
    }
}

#[tokio::test]
async fn qwen38_refinement_binds_each_selected_installed_tier_and_preserves_exclusions() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, _, _, _, _, state) = dataset_fixture(&temp_dir).await;
    let _hub = private_hub(&state);
    for tier in ["q4", "q8", "bf16"] {
        seed_qwen38_tier(&state.settings.data_dir, tier);
        let (status, job) = request(
            app.clone(),
            "POST",
            "/api/v1/prompts/refine",
            json!({
                "prompt": "a posed subject in a room", "workflow": "image",
                "model": QWEN38_27B_DESCRIBER_REPO, "variant": tier,
                "promptExclusions": ["clothingAndAccessories", "style"]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{tier}: {job}");
        assert_eq!(job["payload"]["model"], QWEN38_27B_DESCRIBER_REPO);
        assert_eq!(job["payload"]["variant"], tier);
        assert_eq!(
            job["payload"]["promptExclusions"],
            json!(["clothingAndAccessories", "style"])
        );
        let (repo, _, bound_tier, files) =
            bound_describer_source(&state, job["id"].as_str().unwrap(), "candle", "windows");
        assert_eq!(bound_tier, tier);
        assert_eq!(
            repo,
            if tier == "bf16" {
                QWEN38_27B_DESCRIBER_REPO
            } else {
                sceneworks_core::dataset_batch_describe::QWEN38_27B_DESCRIBER_CANDLE_REPO
            }
        );
        assert!(!files.is_empty());
    }
}

#[tokio::test]
async fn qwen38_refinement_refuses_missing_or_unknown_tiers_before_queueing() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, _, _, _, _, state) = dataset_fixture(&temp_dir).await;
    let _hub = private_hub(&state);
    seed_qwen38_tier(&state.settings.data_dir, "q4");
    for (tier, expected) in [
        ("q8", StatusCode::CONFLICT),
        ("unknown", StatusCode::BAD_REQUEST),
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/prompts/refine",
            json!({"prompt":"a scene", "model":QWEN38_27B_DESCRIBER_REPO, "variant":tier}),
        )
        .await;
        assert_eq!(status, expected, "{body}");
    }
}

#[tokio::test]
async fn qwen38_image_describe_preserves_the_selected_installed_tier() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, _, _, _, state) = dataset_fixture(&temp_dir).await;
    let _hub = private_hub(&state);
    let (status, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "photo.png",
        "image/png",
        &png_rgb(16, 8, 80),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    for tier in ["q4", "q8", "bf16"] {
        seed_qwen38_tier(&state.settings.data_dir, tier);
        let (status, job) = request(
            app.clone(),
            "POST",
            "/api/v1/prompts/refine",
            json!({
                "task":"image_describe", "sourceAssetId":asset["id"], "projectId":project_id,
                "model":QWEN38_27B_DESCRIBER_REPO,"variant":tier,"promptExclusions":["style"]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{tier}: {job}");
        assert_eq!(job["payload"]["variant"], tier);
        assert_eq!(job["payload"]["promptExclusions"], json!(["style"]));
        assert!(job["payload"]["imagePath"].is_string());
        let (_, _, selected, _) =
            bound_describer_source(&state, job["id"].as_str().unwrap(), "candle", "windows");
        assert_eq!(selected, tier);
    }
}

/// AC3 (install half): a tier this host has not installed is refused before a job exists, with a
/// message that names the tier and what to do. Another installed tier does not stand in for it.
#[tokio::test]
async fn a_qwen38_tier_that_is_not_installed_is_refused_before_queueing() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, _, _, state) = dataset_fixture(&temp_dir).await;
    let _hub = private_hub(&state);
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");
    seed_qwen38_tier(&state.settings.data_dir, "q4");
    for tier in ["q8", "bf16"] {
        let (status, body) = request(
            app.clone(),
            "POST",
            &route,
            json!({ "model": QWEN38_27B_DESCRIBER_REPO, "variant": tier }),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{tier}: {body}");
        let detail = body["detail"].as_str().expect("detail");
        assert!(
            detail.starts_with(&format!(
                "The {tier} tier of Vision Describer (Qwen3.8-27B) is not installed."
            )),
            "{detail}"
        );
        assert!(detail.contains("Model Manager"), "{detail}");
    }
    let (status, jobs) = request(app.clone(), "GET", &route, Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{jobs}");
    assert_eq!(jobs, json!([]), "a refused request queues nothing");
    // The installed tier (the default) is accepted.
    let (status, job) = request(
        app.clone(),
        "POST",
        &route,
        json!({ "model": QWEN38_27B_DESCRIBER_REPO }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
}

/// A 27B row condenses with the tier it was described with: a condense-only job carries that tier
/// as `variant`, the 27B's own catalog entry as its only source, and that tier's row bound on
/// every route, and it is refused plainly when the tier is not installed (it loads the model). A
/// measure-only job is model-free: it carries and binds no source, so an uninstalled tier does
/// not matter; it still records the tier the row was described with.
#[tokio::test]
async fn a_qwen38_condense_only_job_carries_its_tier_and_needs_it_installed() {
    use sceneworks_core::contracts::JobType;
    use sceneworks_core::dataset_batch_describe::QWEN38_27B_DESCRIBER_CANDLE_REPO;
    use sceneworks_core::model_artifacts::portable_binding::model_free_job;
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, item_ids, _, state) = dataset_fixture(&temp_dir).await;
    let _hub = private_hub(&state);
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");
    seed_qwen38_tier(&state.settings.data_dir, "q4");
    let rows = json!([{ "itemId": item_ids[0], "width": 640, "height": 480,
        "fields": { "description": "A woman, woman_1." }, "condensedText": "woman_1." }]);
    let exclusions = json!([
        "identifyingCharacteristics",
        "clothingAndAccessories",
        "colorMode",
        "style"
    ]);
    let condense = |tier: &str, measure: bool| {
        json!({ "model": QWEN38_27B_DESCRIBER_REPO, "variant": tier, "fitTo": "krea_2_turbo",
                "condenseRows": rows, "measureOnly": measure, "promptExclusions": exclusions })
    };

    let (status, job) = request(app.clone(), "POST", &route, condense("q4", false)).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["variant"], "q4");
    assert_eq!(job["payload"]["condenseOnly"], true);
    assert_eq!(job["payload"]["promptExclusions"], exclusions);
    assert_eq!(job["payload"]["model"], QWEN38_27B_DESCRIBER_REPO);
    let entries: Vec<&str> = job["payload"]["modelManifestEntries"]
        .as_array()
        .expect("condense-only carries its describer's source")
        .iter()
        .filter_map(|entry| entry["id"].as_str())
        .collect();
    assert_eq!(entries, vec!["vision_describe_qwen3_8_27b"]);
    let job_id = job["id"].as_str().expect("job id");
    for platform in ["linux", "windows"] {
        let (repo, revision, variant, files) =
            bound_describer_source(&state, job_id, "candle", platform);
        assert_eq!(
            (repo.as_str(), variant.as_str()),
            (QWEN38_27B_DESCRIBER_CANDLE_REPO, "q4")
        );
        assert_eq!(revision, qwen38_tier_row(platform, "q4")["revision"]);
        let folder = qwen38_tier_folder(platform, "q4");
        assert!(
            files.iter().all(|file| file.starts_with(&folder)),
            "{files:?}"
        );
    }

    let (status, body) = request(app.clone(), "POST", &route, condense("q8", false)).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    let detail = body["detail"].as_str().expect("detail");
    assert!(
        detail.starts_with("The q8 tier of Vision Describer (Qwen3.8-27B) is not installed."),
        "{detail}"
    );

    // Measure-only on the uninstalled q8 tier: admitted because it is model-free, with no source
    // carried and none bound, not because the tier check passed.
    let (status, job) = request(app.clone(), "POST", &route, condense("q8", true)).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let payload = job["payload"].as_object().expect("payload");
    assert_eq!(payload["measureOnly"], true);
    assert_eq!(payload["promptExclusions"], exclusions);
    assert_eq!(payload["variant"], "q8");
    assert!(model_free_job(&JobType::DatasetBatchDescribe, payload));
    for carrier in [
        "modelManifestEntry",
        "modelManifestEntries",
        "baseModelManifestEntry",
    ] {
        assert!(payload.get(carrier).is_none(), "{carrier}: {job}");
    }
    assert_eq!(
        crate::portable_admission::capture_portable_model_binding(
            &state,
            &JobType::DatasetBatchDescribe,
            payload,
            "auto",
        )
        .await
        .expect("a model-free job captures no binding"),
        None
    );
}

// ── Every tiered describer, in both image-to-prompt features (SW-7384) ──────────────────────

/// Create Prompt Batch from Dataset, Prompt from image and Ideogram's caption run every tier of
/// every tiered describer: each job names the describer and tier, and binds that tier's own row on
/// each platform. Qwen4's `model` value is no download repository, so this is also where its
/// catalog entry must be found through the describer table.
#[tokio::test]
async fn every_tiered_describer_runs_in_both_image_to_prompt_features() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, _, _, state) = dataset_fixture(&temp_dir).await;
    let _hub = private_hub(&state);
    let (status, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "photo.png",
        "image/png",
        &png_rgb(16, 8, 80),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let batch =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");
    for describer in sceneworks_core::dataset_batch_describe::TIERED_DESCRIBERS {
        for tier in describer.tiers {
            let source = json!({ "model": describer.repo, "variant": tier });
            let from_image = |task: &str| {
                let mut body = source.clone();
                body["task"] = json!(task);
                body["sourceAssetId"] = asset["id"].clone();
                body["projectId"] = json!(project_id);
                body
            };
            let requests = [
                (batch.as_str(), source.clone()),
                ("/api/v1/prompts/refine", from_image("image_describe")),
                ("/api/v1/prompts/refine", from_image("image_caption")),
            ];
            // Not installed: refused before a job exists, whatever other tiers are installed.
            for (route, body) in &requests {
                let (status, refused) = request(app.clone(), "POST", route, body.clone()).await;
                assert_eq!(status, StatusCode::CONFLICT, "{body}: {refused}");
                let detail = refused["detail"].as_str().expect("detail");
                assert!(
                    detail.starts_with(&format!("The {tier} tier of Vision Describer ("))
                        && detail.contains("is not installed. Download that tier"),
                    "{detail}"
                );
            }
            seed_describer_tier(describer.model_id, &state.settings.data_dir, tier);
            for (route, body) in &requests {
                let (status, job) = request(app.clone(), "POST", route, body.clone()).await;
                assert_eq!(status, StatusCode::CREATED, "{body}: {job}");
                assert_eq!(job["payload"]["model"], describer.repo);
                assert_eq!(job["payload"]["variant"], *tier);
                // The worker reads the tier's memory floor from the entry the job carries.
                let stored = state
                    .jobs_store
                    .get_job(job["id"].as_str().expect("job id"))
                    .expect("job reads");
                let carried = stored.payload["modelManifestEntries"]
                    .as_array()
                    .expect("entries")
                    .iter()
                    .find(|entry| entry["id"] == describer.model_id)
                    .unwrap_or_else(|| panic!("{body} carries {}", describer.model_id));
                for lane in ["mlx", "candle"] {
                    assert!(
                        carried[lane]["minMemoryGbByTier"][*tier].is_number(),
                        "{body}: {lane}"
                    );
                }
                for (backend, platform) in
                    [("mlx", "macos"), ("candle", "linux"), ("candle", "windows")]
                {
                    let (repo, revision, variant, _) = bound_source(
                        &state,
                        job["id"].as_str().expect("job id"),
                        backend,
                        platform,
                        describer.model_id,
                    );
                    let row = describer_tier_row(describer.model_id, platform, tier);
                    assert_eq!(repo, row["repo"], "{body} on {platform}");
                    assert_eq!(revision, row["revision"], "{body} on {platform}");
                    assert_eq!(variant, *tier, "{body} on {platform}");
                }
            }
        }
    }
}

/// D5: Refine prompt, the film planner and the MiniMax-H3-Image expander stay on Qwen3.8, even with
/// every Qwen4 and Gemma 4 tier installed.
#[tokio::test]
async fn qwen4_only_describes_images() {
    use sceneworks_core::dataset_batch_describe::{
        GEMMA4_26B_A4B_DESCRIBER, GEMMA4_31B_DESCRIBER, QWEN4_35B_A3B_DESCRIBER,
    };
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, _, _, _, _, state) = dataset_fixture(&temp_dir).await;
    let _hub = private_hub(&state);
    for describer in [
        &QWEN4_35B_A3B_DESCRIBER,
        &GEMMA4_31B_DESCRIBER,
        &GEMMA4_26B_A4B_DESCRIBER,
    ] {
        for tier in describer.tiers {
            seed_describer_tier(describer.model_id, &state.settings.data_dir, tier);
        }
        for task in [
            None,
            Some("refine"),
            Some("film_plan"),
            Some("magic_prompt"),
        ] {
            // With no tier named, the request was once accepted and ran another model, or failed later.
            for variant in [Some("q4"), None] {
                let mut body = json!({
                    "prompt": "a scene", "workflow": "image", "model": describer.repo,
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

/// Serve exactly these shipped builtin entries as this app's model catalog.
fn serve_builtin_models(temp_dir: &tempfile::TempDir, ids: &[&str]) {
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let models: Vec<_> = ids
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
}

/// AC1: installing the q4 tier downloads the q4 folder of this platform's re-host and nothing
/// else (never the full-precision files), and it is the same pinned source a q4 describe job binds
/// for this platform's worker, so the installed tier is the one the worker loads.
#[tokio::test]
async fn installing_the_q4_tier_downloads_only_the_q4_files_the_q4_job_loads() {
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    // The catalog this app serves holds the shipped 27B row (its tiers come from the registry).
    let config_dir = temp_dir.path().join("config/manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    let entry =
        sceneworks_core::builtin_manifests::builtin_model_entry(QWEN38_27B_DESCRIBER_MODEL_ID)
            .expect("the 27B describer is a builtin");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        json!({ "schemaVersion": 1, "models": [entry] }).to_string(),
    )
    .expect("builtin models writes");
    write_empty_sibling_manifests(&config_dir);
    let (app, project_id, dataset_id, _, _, state) = dataset_fixture(&temp_dir).await;
    let _hub = private_hub(&state);
    let (status, download) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/models/{QWEN38_27B_DESCRIBER_MODEL_ID}/download"),
        json!({ "variant": "q4" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{download}");
    let payload = &download["payload"];
    let row = qwen38_tier_row(std::env::consts::OS, "q4");
    assert_eq!(payload["repo"], row["repo"]);
    assert_ne!(payload["repo"], QWEN38_27B_DESCRIBER_REPO);
    assert_eq!(payload["revision"], row["revision"]);
    assert_eq!(payload["files"], row["files"]);
    assert_eq!(payload["variant"], "q4");

    seed_qwen38_tier(&state.settings.data_dir, "q4");
    let (status, job) = request(
        app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs"
        ),
        json!({ "model": QWEN38_27B_DESCRIBER_REPO, "variant": "q4" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let (backend, platform) = if cfg!(target_os = "macos") {
        ("mlx", "macos")
    } else {
        ("candle", std::env::consts::OS)
    };
    let (repo, revision, variant, files) = bound_describer_source(
        &state,
        job["id"].as_str().expect("job id"),
        backend,
        platform,
    );
    assert_eq!(repo, payload["repo"].as_str().expect("repo"));
    assert_eq!(revision, payload["revision"].as_str().expect("revision"));
    assert_eq!(variant, "q4");
    let folder = qwen38_tier_folder(platform, "q4");
    assert!(
        files.iter().all(|file| file.starts_with(&folder)),
        "{files:?}"
    );
}

/// SW-7163: "Fit to" carries the target's own catalog entry (the worker reads the limit from it),
/// and a condense-only request carries each row's fields and size on its job items.
#[tokio::test]
async fn batch_describe_fit_to_carries_the_targets_catalog_entry() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, item_ids, _, _) = dataset_fixture(&temp_dir).await;
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");

    let (status, job) = request(
        app.clone(),
        "POST",
        &route,
        json!({ "fitTo": " krea_2_turbo ", "maxPromptTokens": 50_000 }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let payload = &job["payload"];
    assert_eq!(payload["fitTo"], "krea_2_turbo");
    assert_eq!(payload["fitToManifestEntry"]["id"], "krea_2_turbo");
    assert_eq!(
        payload["fitToManifestEntry"]["image"]["maxPromptTokens"],
        1024
    );
    assert!(payload.get("condenseOnly").is_none());
    assert_eq!(payload["items"].as_array().unwrap().len(), 3);

    let (status, job) = request(
        app.clone(),
        "POST",
        &route,
        json!({
            "fitTo": "krea_2_raw",
            "prompt": "not sent for a condense-only job",
            "condenseRows": [
                { "itemId": item_ids[2], "width": 640, "height": 480,
                  "fields": { "description": "An edited woman, woman_1.", "pose": "woman_1 — seated" } },
                { "itemId": item_ids[0], "fields": { "style": "A photograph." }, "notice": "Cut off." },
            ],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let payload = &job["payload"];
    assert_eq!(payload["condenseOnly"], true);
    assert!(payload.get("resetPreviousResults").is_none());
    assert_eq!(payload["fitTo"], "krea_2_raw");
    assert!(payload.get("prompt").is_none());
    let items = payload["items"].as_array().unwrap();
    let ids: Vec<_> = items.iter().map(|item| item["itemId"].clone()).collect();
    assert_eq!(
        ids,
        vec![json!(item_ids[0]), json!(item_ids[2])],
        "dataset order"
    );
    assert_eq!(
        items[1]["fields"]["description"],
        "An edited woman, woman_1."
    );
    assert_eq!(
        (items[1]["width"].clone(), items[1]["height"].clone()),
        (json!(640), json!(480))
    );
    assert_eq!(items[0]["width"], Value::Null);
    assert_eq!(items[0]["notice"], "Cut off.");
    // Job listings carry the target's prompt facts and tokenizer sources, not its whole entry.
    let entry = &payload["fitToManifestEntry"];
    assert_eq!(entry["image"]["maxPromptTokens"], 1024);
    assert_eq!(entry["image"]["promptOverflow"], "refuse");
    assert_eq!(entry["adapter"], "mlx_krea");
    assert!(entry["downloads"][0]["repo"].is_string());
    assert!(entry.get("licenseNotice").is_none() && entry.get("ui").is_none());

    let (status, job) = request(
        app.clone(),
        "POST",
        &route,
        json!({
            "fitTo": "krea_2_turbo",
            "measureOnly": true,
            "condenseRows": [{ "itemId": item_ids[1], "fields": { "description": "woman_1" },
                               "condensedText": "woman_1 sits." }],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["measureOnly"], true);
    assert!(job["payload"].get("resetPreviousResults").is_none());
    assert!(job["payload"].get("condenseOnly").is_none());
    assert_eq!(job["payload"]["items"][0]["condensedText"], "woman_1 sits.");
}

#[tokio::test]
async fn batch_describe_refuses_an_unusable_fit_to_target_or_condense_rows() {
    use sceneworks_core::dataset_batch_describe::MAX_DESCRIBE_FIELD_CHARS;
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, item_ids, _, _) = dataset_fixture(&temp_dir).await;
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");
    let row = |fields: Value| json!({ "itemId": item_ids[0], "fields": fields });
    for (body, field, expect) in [
        (
            json!({ "fitTo": "no_such_model" }),
            "fitTo",
            "Unknown Fit to model",
        ),
        (
            json!({ "fitTo": "supra2_img" }),
            "fitTo",
            "reads only 128 prompt tokens",
        ),
        (
            json!({ "fitTo": "krea_2_turbo", "condenseRows": [row(json!({ "style": " ", "pose": "" }))] }),
            "condenseRows",
            "no text in any field",
        ),
        (
            json!({ "fitTo": "krea_2_turbo", "condenseRows": [row(json!({
                "style": "x".repeat(MAX_DESCRIBE_FIELD_CHARS),
                "pose": "x".repeat(MAX_DESCRIBE_FIELD_CHARS),
                "camera": "x",
            }))] }),
            "condenseRows",
            "at most 32000 can be condensed",
        ),
        (
            json!({ "fitTo": "krea_2_turbo", "measureOnly": true, "condenseRows": [row(json!({ "style": "a" }))] }),
            "condenseRows",
            "no condensed prompt to measure",
        ),
        (
            json!({ "fitTo": "z_image_turbo" }),
            "fitTo",
            "declares no prompt token limit",
        ),
        (
            json!({ "model": JOYCAPTION_REPO, "fitTo": "krea_2_turbo" }),
            "fitTo",
            "JoyCaption rows are not condensed",
        ),
        (
            json!({ "condenseRows": [row(json!({ "style": "A photograph." }))] }),
            "condenseRows",
            "needs a fitTo target",
        ),
        (
            json!({ "fitTo": "krea_2_turbo", "condenseRows": [] }),
            "condenseRows",
            "at least one row",
        ),
        (
            json!({ "fitTo": "krea_2_turbo", "itemIds": [item_ids[0]], "condenseRows": [row(json!({ "style": "A photograph." }))] }),
            "condenseRows",
            "not both",
        ),
        (
            json!({ "fitTo": "krea_2_turbo", "condenseRows": [row(json!({ "mood": "calm" }))] }),
            "condenseRows",
            "unknown field \"mood\"",
        ),
        (
            json!({ "fitTo": "krea_2_turbo", "condenseRows": [
                row(json!({ "style": "x".repeat(MAX_DESCRIBE_FIELD_CHARS + 1) }))
            ] }),
            "condenseRows",
            "longer than 16000 characters",
        ),
        (
            json!({ "fitTo": "krea_2_turbo", "condenseRows": [row(json!({ "style": "a" })), row(json!({ "style": "b" }))] }),
            "condenseRows",
            "appears twice",
        ),
        (
            json!({ "fitTo": "krea_2_turbo", "condenseRows": [{ "itemId": "not_an_item", "fields": { "style": "a" } }] }),
            "itemIds",
            "Unknown dataset item id(s): not_an_item.",
        ),
    ] {
        let (status, error) = request(app.clone(), "POST", &route, body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {error}");
        assert_eq!(error["context"]["field"], field, "{error}");
        assert!(
            error["detail"]
                .as_str()
                .unwrap_or_default()
                .contains(expect),
            "{expect}: {error}"
        );
    }
}

/// SW-7163: a measure-only job for a row whose describer is not installed is admitted with no
/// describer source attached and none bound (it is model-free); a condense-only job runs its
/// describer, so it carries the describer's source and nothing for the target image model.
#[tokio::test]
async fn a_measure_only_job_prepares_no_describer_source_and_condense_only_prepares_only_it() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let (app, project_id, dataset_id, item_ids, _, state) = dataset_fixture(&temp_dir).await;
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");
    let row = json!({ "itemId": item_ids[0], "fields": { "description": "woman_1" },
                      "condensedText": "woman_1 sits." });

    let (status, job) = request(
        app.clone(),
        "POST",
        &route,
        json!({ "fitTo": "krea_2_turbo", "measureOnly": true, "condenseRows": [row.clone()] }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let payload = job["payload"].as_object().expect("payload");
    for carrier in [
        "modelManifestEntry",
        "modelManifestEntries",
        "baseModelManifestEntry",
    ] {
        assert!(payload.get(carrier).is_none(), "{carrier}: {job}");
    }
    assert!(
        sceneworks_core::model_artifacts::portable_binding::model_free_job(
            &sceneworks_core::contracts::JobType::DatasetBatchDescribe,
            payload
        )
    );
    assert_eq!(
        crate::portable_admission::capture_portable_model_binding(
            &state,
            &sceneworks_core::contracts::JobType::DatasetBatchDescribe,
            payload,
            "auto",
        )
        .await
        .expect("a model-free job captures no binding"),
        None
    );

    let (status, job) = request(
        app.clone(),
        "POST",
        &route,
        json!({ "fitTo": "krea_2_turbo", "condenseRows": [row] }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let entries: Vec<&str> = job["payload"]["modelManifestEntries"]
        .as_array()
        .expect("condense-only carries its describer's source")
        .iter()
        .filter_map(|entry| entry["id"].as_str())
        .collect();
    assert_eq!(entries, vec!["vision_caption_qwen3vl_8b"]);
}

/// Offline admission of an installed describer. With the hub unreachable and no trusted file
/// ledger on this host, a describe job cannot bind its source and is refused up front (on `main`
/// the job was queued unbound and then could not be bound to run either). A model download made
/// while online records that ledger, so after a restart the same describe job is admitted
/// offline from it without a network request.
#[tokio::test]
async fn an_installed_describer_is_admitted_offline_once_its_download_recorded_the_ledger() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    serve_builtin_models(&temp_dir, &["vision_caption_qwen3vl_8b"]);
    let (app, project_id, dataset_id, _, _, state) = dataset_fixture(&temp_dir).await;
    let _hub = private_hub(&state);
    // A base URL of this test's own keeps its pinned-metadata cache keys apart from other tests'.
    *state.test_hooks.huggingface_base_url.lock() =
        Some("https://hub.offline-describer.invalid".to_owned());
    let route =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs");
    let mut entry = Value::Object(
        sceneworks_core::builtin_manifests::builtin_model_entry("vision_caption_qwen3vl_8b")
            .expect("the 8B is a builtin")
            .clone(),
    );
    crate::models::retain_downloads_for_os(&mut entry, std::env::consts::OS);
    let row = entry["downloads"][0].clone();
    let offline = || {
        *state.test_hooks.pinned_metadata_remote.lock() = Some(std::sync::Arc::new(|_, _, _| {
            Err("network unreachable".to_owned())
        }));
    };

    offline();
    let (status, body) = request(app.clone(), "POST", &route, json!({})).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert!(
        body["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("pinned metadata could not be fetched"),
        "{body}"
    );

    // Online: the download records the row's trusted ledger in the background.
    *state.test_hooks.pinned_metadata_remote.lock() =
        Some(std::sync::Arc::new(|repo, revision, selectors| {
            crate::portable_admission::test_network::offline_pinned_files(repo, revision, selectors)
        }));
    let (status, job) = request(
        app.clone(),
        "POST",
        "/api/v1/models/vision_caption_qwen3vl_8b/download",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let mut recorded = false;
    for _ in 0..100 {
        if crate::portable_admission::trusted_pinned_ledger_recorded(&state, &row) {
            recorded = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert!(recorded, "the download recorded the trusted ledger");

    // Restart offline: the process cache is gone, the ledger answers.
    crate::portable_admission::forget_pinned_metadata_for_test(row["repo"].as_str().unwrap());
    offline();
    let (status, job) = request(app.clone(), "POST", &route, json!({})).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
}

#[tokio::test]
async fn loop_utility_routes_bind_only_the_selected_installed_snapshot() {
    use sceneworks_core::loop_utility::{CAPTIONER, MODEL_ID, MODEL_REPO};
    use sceneworks_core::model_artifacts::portable_binding::{
        PortableJobBinding, PortableSourceIdentity,
    };
    const REV: &str = "3e1ba6e8ac98090f9f7c03a55f26269eb3850fb6";
    let temp_dir = tempfile::tempdir().unwrap();
    serve_builtin_models(&temp_dir, &[MODEL_ID]);
    let (app, project, dataset, _, _, state) = dataset_fixture(&temp_dir).await;
    let _hub = private_hub(&state);
    let batch =
        format!("/api/v1/projects/{project}/training/datasets/{dataset}/batch-describe-jobs");
    let captions = format!("/api/v1/projects/{project}/training/datasets/{dataset}/caption-jobs");

    let entry = Value::Object(
        sceneworks_core::builtin_manifests::builtin_model_entry(MODEL_ID)
            .unwrap()
            .clone(),
    );
    let row = sceneworks_core::loop_utility::download(&entry, "macos", "bf16").unwrap();
    let mut files = row["files"].as_array().unwrap().clone();
    files.push(json!("mtp.safetensors"));
    let hub = huggingface_repo_cache_path(&state.settings.data_dir, MODEL_REPO).unwrap();
    let stale_revision = "dddddddddddddddddddddddddddddddddddddddd";
    let stale = hub.join("snapshots").join(stale_revision);
    std::fs::create_dir_all(hub.join("refs")).unwrap();
    std::fs::write(hub.join("refs/main"), stale_revision).unwrap();
    let managed =
        state.settings.data_dir.join("models").join(
            sceneworks_core::model_artifacts::artifact_selection::safe_download_dir(MODEL_REPO),
        );
    for root in [&stale, &managed] {
        std::fs::create_dir_all(root).unwrap();
        for file in &files {
            std::fs::write(root.join(file.as_str().unwrap()), "fixture").unwrap();
        }
    }
    std::fs::write(managed.join(".sceneworks-download-complete.json"), "{}").unwrap();
    assert!(crate::models::installed_variant_keys(&entry, &state.settings.data_dir).is_empty());
    #[cfg(target_os = "macos")]
    {
        let (status, catalog) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{catalog}");
        let model = catalog
            .as_array()
            .unwrap()
            .iter()
            .find(|model| model["id"] == MODEL_ID)
            .unwrap();
        let variant = model["variants"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["variant"] == "bf16")
            .unwrap();
        assert_eq!(model["installState"], "missing");
        assert_eq!(variant["installState"], "missing");
    }
    let (status, refusal) = request(
        app.clone(),
        "POST",
        &batch,
        json!({
            "model": MODEL_REPO, "variant": "bf16"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{refusal}");
    let (status, refusal) = request(
        app.clone(),
        "POST",
        &batch,
        json!({"model": MODEL_REPO, "variant": "unsupported"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refusal}");
    let (status, refusal) = request(
        app.clone(),
        "POST",
        "/api/v1/prompts/refine",
        json!({
            "model": MODEL_REPO, "prompt": "The fox in snow"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refusal}");

    let (status, model_free) = request(
        app.clone(),
        "POST",
        &captions,
        json!({
            "captioner": CAPTIONER, "modelNameOrPath": MODEL_REPO, "mode": "triggerOnly",
            "triggerWords": ["sample-trigger"]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{model_free}");
    assert!(model_free["payload"].get("variant").is_none());
    assert!(state
        .jobs_store
        .portable_model_binding(model_free["id"].as_str().unwrap())
        .unwrap()
        .is_none());

    let snapshot = hub.join("snapshots").join(REV);
    std::fs::create_dir_all(&snapshot).unwrap();
    for file in &files {
        std::fs::write(snapshot.join(file.as_str().unwrap()), "fixture").unwrap();
    }
    let required = snapshot.join("config.json");
    std::fs::write(&required, "").unwrap();
    assert!(crate::models::installed_variant_keys(&entry, &state.settings.data_dir).is_empty());
    let (status, refusal) = request(
        app.clone(),
        "POST",
        &batch,
        json!({
            "model": MODEL_REPO, "variant": "bf16"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{refusal}");
    std::fs::write(required, "fixture").unwrap();
    assert_eq!(
        crate::models::installed_variant_keys(&entry, &state.settings.data_dir),
        ["bf16"]
    );
    #[cfg(target_os = "macos")]
    {
        // A real model-download job invalidates the catalog when the worker reports completion.
        state.model_catalog_cache.invalidate();
        let (status, catalog) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{catalog}");
        let model = catalog
            .as_array()
            .unwrap()
            .iter()
            .find(|model| model["id"] == MODEL_ID)
            .unwrap();
        let variant = model["variants"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["variant"] == "bf16")
            .unwrap();
        assert_eq!(model["installState"], "installed");
        assert_eq!(variant["installState"], "installed");
        assert_eq!(
            std::fs::canonicalize(variant["installedPath"].as_str().unwrap()).unwrap(),
            snapshot.canonicalize().unwrap(),
        );
    }
    let (status, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project}/assets"),
        "Reference.png",
        "image/png",
        &png_rgb(16, 8, 42),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{asset}");

    for (route, body) in [
        (
            batch.as_str(),
            json!({"model": MODEL_REPO, "variant": "bf16"}),
        ),
        (
            captions.as_str(),
            json!({"captioner": CAPTIONER, "modelNameOrPath": MODEL_REPO,
            "variant": "bf16", "mode": "subjectOnly", "triggerWords": ["example"]}),
        ),
        (
            "/api/v1/prompts/refine",
            json!({"model": MODEL_REPO, "variant": "bf16",
            "task": "image_caption", "sourceAssetId": asset["id"], "projectId": project}),
        ),
        (
            "/api/v1/prompts/refine",
            json!({"model": MODEL_REPO, "variant": "bf16",
            "task": "image_describe", "captionStyle": "tags", "sourceAssetId": asset["id"], "projectId": project}),
        ),
        (
            "/api/v1/prompts/refine",
            json!({"model": MODEL_REPO, "variant": "bf16",
            "modelId": "target-render-model", "workflow": "video", "prompt": "The fox in snow"}),
        ),
    ] {
        let (status, job) = request(app.clone(), "POST", route, body.clone()).await;
        assert_eq!(status, StatusCode::CREATED, "{route} {body}: {job}");
        let source_key = if route == captions {
            "modelNameOrPath"
        } else {
            "model"
        };
        assert_eq!(job["payload"][source_key], MODEL_REPO);
        assert_eq!(job["payload"]["variant"], "bf16");
        let binding: PortableJobBinding = serde_json::from_value(
            state
                .jobs_store
                .portable_model_binding(job["id"].as_str().unwrap())
                .unwrap()
                .unwrap(),
        )
        .unwrap();
        let model = &binding.select_route("mlx", "macos").unwrap().models[0];
        assert_eq!(model.model_id, MODEL_ID);
        assert_eq!(model.members.len(), 2);
        let head = entry["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| {
                row["coRequisite"] == true
                    && row["componentId"] == "mtp_head"
                    && row["variant"] == "bf16"
            })
            .unwrap();
        let selected_head = json!({"downloads": [head]});
        assert!(model.members.iter().any(|member| {
            member.role == sceneworks_core::model_artifacts::ArtifactMemberRole::CoRequisite
                && sceneworks_core::model_artifacts::artifact_selection::selected_manifest_row_covers_member(
                    member, &selected_head, false,
                )
                && member
                    .files
                    .iter()
                    .any(|file| file.relative_path == std::path::Path::new("mtp.safetensors"))
        }));
        assert_eq!(
            binding.select_route("candle", "windows").is_ok(),
            sceneworks_core::loop_utility::download(&entry, "windows", "bf16").is_some(),
        );
        let PortableSourceIdentity::Revision { identity } = &model.members[0].source else {
            panic!("utility source did not freeze the exact tier");
        };
        assert_eq!(
            (
                &*identity.repository,
                &*identity.revision,
                &*identity.variant
            ),
            (MODEL_REPO, REV, "bf16")
        );
    }
}
