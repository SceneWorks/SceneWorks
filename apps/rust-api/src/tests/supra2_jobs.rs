//! sc-24215 (epic 24212): Supra2-IMG's published interface at the API — the shipped catalog row
//! accepts prompt / seed / guidance / steps / image count at 256x256 and refuses everything else
//! with a 400 BEFORE a job exists.
use super::support::*;

fn shipped_supra2_entry() -> Value {
    let text = sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS
        .iter()
        .find(|(name, _)| *name == "builtin.models.jsonc")
        .expect("builtin.models.jsonc embedded")
        .1;
    let manifest: Value =
        serde_json::from_str(&sceneworks_core::jsonc::strip_jsonc_comments(text)).unwrap();
    manifest["models"]
        .as_array()
        .and_then(|models| models.iter().find(|model| model["id"] == "supra2_img"))
        .cloned()
        .expect("supra2_img is in the builtin catalog")
}

fn setup(temp: &tempfile::TempDir) {
    let config = temp.path().join("config/manifests");
    single_model_manifest(&config, "supra2_img", "SupraLabs/Supra2-IMG");
    std::fs::write(
        config.join("builtin.models.jsonc"),
        json!({ "schemaVersion": 1, "models": [shipped_supra2_entry()] }).to_string(),
    )
    .unwrap();
}

#[tokio::test]
async fn supra2_accepts_the_published_controls_and_refuses_the_rest_before_enqueue() {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    let app = create_app(test_settings(&temp)).unwrap();
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Supra2").await;
    let job = |extra: Value| {
        let mut body =
            json!({ "projectId": project["id"], "model": "supra2_img", "prompt": "a red fox" });
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        body
    };

    // A bare call renders the release defaults at the native size; every control is carried.
    let (status, bare) = request(app.clone(), "POST", "/api/v1/image/jobs", job(json!({}))).await;
    assert_eq!(status, StatusCode::CREATED, "{bare}");
    assert_eq!(
        (
            &bare["payload"]["width"],
            &bare["payload"]["height"],
            &bare["payload"]["count"]
        ),
        (&json!(256), &json!(256), &json!(1)),
        "{bare}"
    );
    let (status, batch) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        job(json!({ "count": 3 })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{batch}");
    // An unseeded native count batch records the seeds the ONE engine call uses: base, base+1, ….
    let seeds: Vec<i64> = batch["payload"]["seeds"]
        .as_array()
        .expect("unseeded jobs carry a seed batch")
        .iter()
        .map(|seed| seed.as_i64().unwrap())
        .collect();
    assert_eq!(seeds, vec![seeds[0], seeds[0] + 1, seeds[0] + 2], "{batch}");
    let (status, full) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        job(json!({
            "width": 256, "height": 256, "count": 8, "seed": 7,
            "advanced": { "steps": 2_048, "guidanceScale": 1.0 }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{full}");
    assert_eq!(full["payload"]["count"], 8, "{full}");
    assert_eq!(full["payload"]["seed"], 7, "{full}");
    // Whole-job work ceiling (8 * 2_048 = 16_384 outer steps) is accepted as-is, never clamped to 80.
    assert_eq!(full["payload"]["advanced"]["steps"], 2_048, "{full}");
    assert_eq!(full["payload"]["advanced"]["guidanceScale"], 1.0, "{full}");

    // Above WholeJobWorkLimits::v1 (8 * 100_000 > 16_384) fails closed with typed work refusal.
    let (status, over_work) = request(
        app.clone(),
        "POST",
        "/api/v1/image/jobs",
        job(json!({
            "width": 256, "height": 256, "count": 8, "seed": 7,
            "advanced": { "steps": 100_000, "guidanceScale": 1.0 }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{over_work}");
    assert_eq!(
        over_work["code"], "whole_job_executed_steps_exceeded",
        "{over_work}"
    );

    for (extra, needle) in [
        (json!({ "width": 512, "height": 512 }), "256"),
        (json!({ "negativePrompt": "blurry" }), "negative prompt"),
        (
            json!({ "mode": "edit_image", "sourceAssetId": "asset_1" }),
            "text-to-image",
        ),
        (
            json!({ "referenceAssetIds": ["asset_1"] }),
            "referenceAssetIds",
        ),
        (json!({ "maskAssetId": "asset_1" }), "maskAssetId"),
        (json!({ "advanced": { "steps": 100_001 } }), "100000"),
        (json!({ "advanced": { "steps": 0 } }), "steps"),
        (json!({ "advanced": { "sampler": "dpmpp_2m" } }), "sampler"),
        (json!({ "advanced": { "quantTier": "q4" } }), "quantTier"),
        (json!({ "advanced": { "poses": [{ "id": "p" }] } }), "poses"),
    ] {
        let (status, body) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            job(extra.clone()),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{extra}: {body}");
        assert!(body.to_string().contains(needle), "{extra}: {body}");
    }
    // Replay validates the merged request through the shared admission rules, so an oversized
    // count is refused before the worker could clamp it to 8 and silently under-render.
    let duplicate = format!("/api/v1/jobs/{}/duplicate", full["id"].as_str().unwrap());
    let (status, body) = request(
        app.clone(),
        "POST",
        &duplicate,
        json!({ "payloadChanges": { "count": 12 } }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["code"], "invalid_generation_option", "{body}");
    assert_eq!(body["field"], "count", "{body}");
    assert_eq!(
        body["context"],
        json!({
            "kind": "image",
            "model": "supra2_img",
            "mode": "text_to_image",
            "field": "count",
        }),
        "{body}"
    );
    let (_, jobs) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(
        jobs.as_array().unwrap().len(),
        3,
        "only the three honourable jobs exist: {jobs}"
    );
}
