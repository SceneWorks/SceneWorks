//! rust-api projects tests (split from tests.rs, sc-11217 F-030).
use super::support::*;

fn jpeg_fixture(rgb: [u8; 3]) -> Vec<u8> {
    let mut bytes = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 90)
        .encode(&rgb, 1, 1, image::ExtendedColorType::Rgb8)
        .expect("test JPEG encodes");
    bytes
}

#[tokio::test]
async fn advertised_asset_poster_route_serves_the_indexed_blob() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let store =
        sceneworks_core::project_store::ProjectStore::new(&settings.data_dir, "test-version");
    let project = store.create_project("Poster endpoint").unwrap();
    let other_project = store.create_project("Other poster endpoint").unwrap();
    let project_path = std::path::PathBuf::from(&project.path);
    let media = project_path.join("assets/videos/set/video.mp4");
    let poster_bytes = jpeg_fixture([21, 43, 65]);
    std::fs::create_dir_all(media.parent().unwrap()).unwrap();
    std::fs::write(&media, b"video").unwrap();
    std::fs::write(media.with_extension("poster.jpg"), &poster_bytes).unwrap();
    store
        .persist_generated_asset(
            &project.id,
            "job",
            "set",
            &json!({
                "assetId": "video",
                "mediaPath": "assets/videos/set/video.mp4",
                "mimeType": "video/mp4",
                "type": "video",
                "displayName": "Video",
                "createdAt": "2026-05-25T00:00:00Z",
                "mode": "image_to_video",
                "model": "wan",
                "adapter": "wan",
                "prompt": "x",
            }),
        )
        .unwrap();

    let app = create_app(settings).expect("app creates");
    let (status, listed) = request(
        app.clone(),
        "GET",
        &format!(
            "/api/v1/projects/{}/assets?includeRejected=true&includeTrashed=true",
            project.id
        ),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let poster_url = listed[0]["posterUrl"].as_str().unwrap();
    let (status, headers, bytes) =
        request_raw(app.clone(), "GET", poster_url, Body::empty(), &[]).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers["content-type"], "image/jpeg");
    assert_eq!(headers["x-content-type-options"], "nosniff");
    assert_eq!(bytes, poster_bytes);

    let wrong_url = poster_url
        .rsplit_once('/')
        .map(|(prefix, _)| format!("{prefix}/{}", "0".repeat(64)))
        .unwrap();
    assert_eq!(
        request_raw(app.clone(), "GET", &wrong_url, Body::empty(), &[])
            .await
            .0,
        StatusCode::NOT_FOUND,
        "a valid-shaped digest cannot select bytes from a different indexed version"
    );

    let wrong_project_url = poster_url.replacen(&project.id, &other_project.id, 1);
    assert_eq!(
        request_raw(app.clone(), "GET", &wrong_project_url, Body::empty(), &[])
            .await
            .0,
        StatusCode::NOT_FOUND,
        "a digest is scoped to the authoritative project"
    );
    let wrong_asset_url = poster_url.replacen("/assets/video/", "/assets/another-video/", 1);
    assert_eq!(
        request_raw(app, "GET", &wrong_asset_url, Body::empty(), &[])
            .await
            .0,
        StatusCode::NOT_FOUND,
        "a digest is scoped to the authoritative asset row"
    );
}

#[tokio::test]
async fn project_and_asset_routes_persist_contract_state() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (status, created) = crate::tests::support::create_project(app.clone(), &"My Project").await;
    assert_eq!(status, StatusCode::CREATED);
    assert!(created["id"]
        .as_str()
        .is_some_and(|value| value.starts_with("project_")));
    assert!(created["path"]
        .as_str()
        .unwrap()
        .ends_with("my-project.sceneworks"));

    let project_id = created["id"].as_str().expect("project id").to_owned();
    let (status, projects) = request(app.clone(), "GET", "/api/v1/projects", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(projects[0]["id"], project_id);

    let (status, uploaded) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "Hero Image.PNG",
        "image/png",
        b"png-bytes",
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(uploaded["projectId"], project_id);
    assert_eq!(uploaded["type"], "image");
    assert_eq!(uploaded["status"]["trashed"], false);
    assert!(uploaded["url"]
        .as_str()
        .unwrap()
        .contains("/files/assets/uploads/"));

    let (status, heic_upload) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "Plate.HEIC",
        "application/octet-stream",
        b"heic-bytes",
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(heic_upload["type"], "image");
    assert_eq!(heic_upload["file"]["mimeType"], "image/heic");

    let asset_id = uploaded["id"].as_str().expect("asset id").to_owned();
    let (status, assets) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/assets?includeRejected=true&includeTrashed=true"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(assets.as_array().unwrap().len(), 2);

    let (status, detail) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/assets/{asset_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(detail["id"], asset_id);

    let (status, updated) = request(
        app.clone(),
        "PATCH",
        &format!("/api/v1/projects/{project_id}/assets/{asset_id}/status"),
        json!({ "favorite": true, "rating": 4, "rejected": true }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(updated["status"]["favorite"], true);
    assert_eq!(updated["status"]["rating"], 4);
    assert_eq!(updated["status"]["rejected"], true);

    // Status must already be present in the DB-backed list before any later
    // mutation gets a chance to refresh the same indexed envelope.
    let (status, assets) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/assets?includeRejected=true"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let indexed = assets
        .as_array()
        .unwrap()
        .iter()
        .find(|asset| asset["id"] == asset_id)
        .expect("status-mutated asset remains indexed");
    assert_eq!(indexed["status"]["favorite"], true);
    assert_eq!(indexed["status"]["rating"], 4);
    assert_eq!(indexed["status"]["rejected"], true);

    let (status, tagged) = request(
        app.clone(),
        "PATCH",
        &format!("/api/v1/projects/{project_id}/assets/{asset_id}/tags"),
        json!({ "tags": [" Portrait ", "portrait", "Reference"] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(tagged["tags"], json!(["portrait", "reference"]));

    // Tags independently update the same indexed envelope before returning.
    let (status, assets) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/assets?includeRejected=true"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let indexed = assets
        .as_array()
        .unwrap()
        .iter()
        .find(|asset| asset["id"] == asset_id)
        .expect("mutated asset remains indexed");
    assert_eq!(indexed["tags"], json!(["portrait", "reference"]));

    let (status, deleted) = request(
        app.clone(),
        "DELETE",
        &format!("/api/v1/projects/{project_id}/assets/{asset_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(deleted, json!({ "id": asset_id, "status": "trashed" }));

    let (status, reindex) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/reindex"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reindex["assets"], 2);

    // permanent=true exercises the deterministic hard-delete path; the default
    // (move-to-OS-trash) is environment-dependent and validated manually.
    let (status, purged) = request(
        app,
        "DELETE",
        &format!("/api/v1/projects/{project_id}/assets/{asset_id}/purge?permanent=true"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(purged, json!({ "id": asset_id, "status": "purged" }));
}

#[tokio::test]
async fn batch_asset_purge_route_reports_an_outcome_per_asset() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, created) = crate::tests::support::create_project(app.clone(), &"Empty Trash").await;
    let project_id = created["id"].as_str().expect("project id").to_owned();
    let mut asset_ids = Vec::new();
    for name in ["first.png", "second.png"] {
        let (status, uploaded) = request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{project_id}/assets"),
            name,
            "image/png",
            b"png-bytes",
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        let asset_id = uploaded["id"].as_str().expect("asset id").to_owned();
        let (status, _) = request(
            app.clone(),
            "DELETE",
            &format!("/api/v1/projects/{project_id}/assets/{asset_id}"),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        asset_ids.push(asset_id);
    }

    // permanent=true is the deterministic path; the OS-trash default is covered by
    // the core tests through the trash hook.
    let (status, purged) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/assets/purge"),
        json!({
            "assetIds": [asset_ids[0], "asset_missing", asset_ids[1], "../escape"],
            "permanent": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        purged,
        json!({ "results": [
            { "id": asset_ids[0], "status": "purged" },
            { "id": "asset_missing", "status": "not_found" },
            { "id": asset_ids[1], "status": "purged" },
            { "id": "../escape", "status": "failed", "detail": "Invalid asset id" },
        ] })
    );
    let (status, assets) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/assets?includeRejected=true&includeTrashed=true"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(assets, json!([]));

    let too_many: Vec<String> = (0..=sceneworks_core::project_store::MAX_ASSET_PURGE_BATCH)
        .map(|index| format!("asset_{index}"))
        .collect();
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/assets/purge"),
        json!({ "assetIds": too_many }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (status, _) = request(
        app,
        "POST",
        "/api/v1/projects/project_missing/assets/purge",
        json!({ "assetIds": [] }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn timeline_routes_persist_and_create_worker_jobs() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, created_project) =
        crate::tests::support::create_project(app.clone(), &"Timeline Project").await;
    let project_id = created_project["id"]
        .as_str()
        .expect("project id")
        .to_owned();

    let (status, mut timeline) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/timelines"),
        json!({ "name": "Main timeline", "aspectRatio": "16:9", "fps": 30 }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(timeline["projectId"], project_id);
    assert_eq!(timeline["tracks"].as_array().unwrap().len(), 3);
    // Every track ships with a role and a bus fader (sc-22712). A new timeline is at unity, which
    // is what "the editor has not changed anything" has to sound like.
    let roles: Vec<&str> = timeline["tracks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|track| track["role"].as_str().unwrap_or("?"))
        .collect();
    assert_eq!(roles, vec!["picture", "overlay", "sound"]);
    for track in timeline["tracks"].as_array().unwrap() {
        assert_eq!(track["gain"], json!(1.0), "{track}");
        assert_eq!(track["muted"], json!(false), "{track}");
    }

    let timeline_id = timeline["id"].as_str().expect("timeline id").to_owned();
    timeline["tracks"][0]["items"] = json!([
        {
            "id": "item-1",
            "trackId": "track_main",
            "assetId": "asset-1",
            "type": "video",
            "displayName": "Clip",
            "sourceIn": 2,
            "sourceOut": 6,
            "timelineStart": 10,
            "timelineEnd": 14,
            "speed": 1,
            "fit": "fit",
            "volume": 1
        }
    ]);
    let (status, saved) = request(
        app.clone(),
        "PUT",
        &format!("/api/v1/projects/{project_id}/timelines/{timeline_id}"),
        json!({ "timeline": timeline }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(saved["duration"].as_f64(), Some(14.0));
    assert_eq!(
        saved["tracks"][0]["items"][0]["currentVersionAssetId"],
        "asset-1"
    );
    assert_eq!(
        saved["tracks"][0]["items"][0]["versionHistory"][0]["source"],
        "original"
    );
    // An item that says nothing about its own audio gets the defaults that keep an existing
    // project sounding exactly as it did: no fades, and its generated audio out of the mix.
    assert_eq!(saved["tracks"][0]["items"][0]["fadeInSeconds"], json!(0.0));
    assert_eq!(saved["tracks"][0]["items"][0]["fadeOutSeconds"], json!(0.0));
    assert_eq!(saved["tracks"][0]["items"][0]["generatedAudio"], "mute");

    let (status, timelines) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/timelines"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(timelines[0]["id"], timeline_id);
    assert_eq!(
        timelines[0]["filePath"],
        format!(
            "timelines/main-timeline-{}.sceneworks.timeline.json",
            &timeline_id[timeline_id.len() - 8..]
        )
    );

    let (status, export_job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/timelines/{timeline_id}/exports"),
        json!({ "resolution": 720, "fps": 30, "requestedGpu": "auto" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(export_job["type"], "timeline_export");
    assert_eq!(export_job["payload"]["timelineId"], timeline_id);

    let (status, frame_job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/timelines/{timeline_id}/items/item-1/frames"),
        json!({ "playheadSeconds": 12.5, "intendedUse": "first_frame" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(frame_job["type"], "frame_extract");
    assert_eq!(frame_job["payload"]["sourceAssetId"], "asset-1");
    assert_eq!(frame_job["payload"]["sourceTimestamp"], 4.5);

    let (status, queue) = request(app, "GET", "/api/v1/queue", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(queue["counts"]["queued"], 2);
}

/// sc-22715 (H): the audio bus and item fields (`gain`, `muted`, `role` on a track;
/// `generatedAudio`, `fadeInSeconds`, `fadeOutSeconds`, `volume` on an item) round-trip through
/// PUT → GET at NON-default values. The sibling test above proves only the defaults — a store that
/// re-wrote every fader to 1.0 on save would pass it. No ffmpeg: nothing here renders.
#[tokio::test]
async fn timeline_audio_bus_and_item_fields_round_trip_at_non_default_values() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Bus Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let (status, mut timeline) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/timelines"),
        json!({ "name": "Buses", "aspectRatio": "16:9", "fps": 24 }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let timeline_id = timeline["id"].as_str().expect("timeline id").to_owned();

    timeline["tracks"][0]["items"] = json!([{
        "id": "item-picture",
        "trackId": "track_main",
        "assetId": "asset-take",
        "type": "video",
        "displayName": "Take",
        "sourceIn": 0.0,
        "sourceOut": 4.0,
        "timelineStart": 0.0,
        "timelineEnd": 4.0,
        "speed": 1,
        "fit": "fit",
        "volume": 0.8,
        "generatedAudio": "include",
        "fadeInSeconds": 0.25,
        "fadeOutSeconds": 0.5
    }]);
    timeline["tracks"][2]["gain"] = json!(0.35);
    timeline["tracks"][2]["muted"] = json!(true);
    timeline["tracks"][2]["role"] = json!("ambience");
    timeline["tracks"][2]["items"] = json!([{
        "id": "item-bed",
        "trackId": "track_audio",
        "assetId": "asset-bed",
        "type": "audio",
        "displayName": "Bed",
        "sourceIn": 1.5,
        "sourceOut": 5.5,
        "timelineStart": 0.0,
        "timelineEnd": 4.0,
        "speed": 1,
        "fit": "fit",
        "volume": 1.6,
        "fadeInSeconds": 1.0,
        "fadeOutSeconds": 1.5
    }]);
    let (status, saved) = request(
        app.clone(),
        "PUT",
        &format!("/api/v1/projects/{project_id}/timelines/{timeline_id}"),
        json!({ "timeline": timeline }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{saved}");

    let (status, read_back) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/timelines/{timeline_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{read_back}");
    for (label, document) in [("PUT response", &saved), ("GET", &read_back)] {
        let picture = &document["tracks"][0]["items"][0];
        assert_eq!(picture["generatedAudio"], "include", "{label}: {picture}");
        assert_eq!(picture["fadeInSeconds"], json!(0.25), "{label}: {picture}");
        assert_eq!(picture["fadeOutSeconds"], json!(0.5), "{label}: {picture}");
        assert_eq!(picture["volume"], json!(0.8), "{label}: {picture}");
        let bus = &document["tracks"][2];
        assert_eq!(bus["gain"], json!(0.35), "{label}: {bus}");
        assert_eq!(bus["muted"], json!(true), "{label}: {bus}");
        assert_eq!(bus["role"], "ambience", "{label}: {bus}");
        let bed = &bus["items"][0];
        assert_eq!(bed["volume"], json!(1.6), "{label}: {bed}");
        assert_eq!(bed["fadeInSeconds"], json!(1.0), "{label}: {bed}");
        assert_eq!(bed["fadeOutSeconds"], json!(1.5), "{label}: {bed}");
        assert_eq!(bed["sourceIn"], json!(1.5), "{label}: {bed}");
        assert_eq!(bed["sourceOut"], json!(5.5), "{label}: {bed}");
        assert_eq!(
            bed["generatedAudio"], "mute",
            "an audio item keeps the default: {bed}"
        );
    }
    assert_eq!(saved["duration"].as_f64(), Some(4.0));
}

#[tokio::test]
async fn timeline_routes_reject_invalid_payloads() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, created_project) =
        crate::tests::support::create_project(app.clone(), &"Invalid Timeline Project").await;
    let project_id = created_project["id"]
        .as_str()
        .expect("project id")
        .to_owned();

    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/timelines"),
        json!({ "name": "Main timeline", "aspectRatio": "4:3", "fps": 30 }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (_, mut timeline) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/timelines"),
        json!({ "name": "Main timeline" }),
    )
    .await;
    let timeline_id = timeline["id"].as_str().expect("timeline id").to_owned();
    timeline["tracks"][0]["items"] = json!([
        {
            "id": "item-1",
            "trackId": "track_main",
            "assetId": "asset-1",
            "type": "video",
            "displayName": "Clip",
            "sourceIn": 4,
            "sourceOut": 2,
            "timelineStart": 0,
            "timelineEnd": 4
        }
    ]);
    let (status, _) = request(
        app.clone(),
        "PUT",
        &format!("/api/v1/projects/{project_id}/timelines/{timeline_id}"),
        json!({ "timeline": timeline.clone() }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    timeline["tracks"][0]["items"][0]["sourceOut"] = json!(6);
    timeline["tracks"][0]["kind"] = json!("audio_v2");
    let (status, _) = request(
        app,
        "PUT",
        &format!("/api/v1/projects/{project_id}/timelines/{timeline_id}"),
        json!({ "timeline": timeline }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn character_studio_routes_manage_references_loras_and_test_jobs() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let data_dir = settings.data_dir.clone();
    let config_dir = settings.config_dir.join("manifests");
    std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        r#"
            {
              "schemaVersion": 1,
              "models": [
                {
                  "id": "realvisxl",
                  "name": "RealVisXL",
                  "family": "sdxl",
                  "type": "image",
                  "adapter": "sdxl_diffusers",
                  "capabilities": ["text_to_image", "character_image"],
                  "downloads": [{ "provider": "huggingface", "repo": "SceneWorks/realvisxl-mlx", "revision": "e40202d63baef826c7df95a639a811698c1178d2", "variant": "q4", "default": true, "files": ["q4/*"] }],
                  "paths": {},
                  "defaults": {},
                  "limits": {},
                  "loraCompatibility": { "families": ["sdxl"] },
                  "ui": {}
                }
              ]
            }
            "#,
    )
    .expect("builtin models writes");
    std::fs::write(
        config_dir.join("user.models.jsonc"),
        r#"{ "schemaVersion": 1, "models": [] }"#,
    )
    .expect("user models writes");
    let (app, state) = create_app_with_state(settings).expect("app creates");
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Characters").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let project_path = std::path::PathBuf::from(project["path"].as_str().unwrap());

    let (status, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "reference.png",
        "image/png",
        b"png-bytes",
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let asset_id = asset["id"].as_str().expect("asset id").to_owned();

    let (status, character) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/characters"),
        json!({ "name": "Mira", "type": "person" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(character["name"], "Mira");
    let character_id = character["id"].as_str().expect("character id").to_owned();

    let (status, with_reference) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/characters/{character_id}/references"),
        json!({ "assetId": asset_id, "approved": false }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(
        with_reference["references"][0]["asset"]["displayName"],
        "reference.png"
    );

    let (status, updated) = request(
        app.clone(),
        "PATCH",
        &format!("/api/v1/projects/{project_id}/characters/{character_id}/references/{asset_id}"),
        json!({ "approved": true, "role": "hero" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(updated["approvedReferences"][0]["assetId"], asset_id);

    let sidecar_path = project_path.join(
        asset["sidecarPath"]
            .as_str()
            .expect("asset sidecar path")
            .replace('/', std::path::MAIN_SEPARATOR_STR),
    );
    let asset_sidecar: Value =
        serde_json::from_str(&std::fs::read_to_string(sidecar_path).expect("asset sidecar reads"))
            .expect("asset sidecar parses");
    assert_eq!(
        asset_sidecar["metadata"]["characterReferences"][0]["characterId"],
        character_id
    );
    assert_eq!(
        asset_sidecar["metadata"]["characterReferences"][0]["approved"],
        true
    );

    let (status, with_look) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/projects/{project_id}/characters/{character_id}/looks"),
            json!({ "name": "Rain coat", "approvedReferenceIds": [asset_id], "recipeSettings": { "style": "noir" } }),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(with_look["looks"][0]["recipeSettings"]["style"], "noir");
    let look_id = with_look["looks"][0]["id"]
        .as_str()
        .expect("look id")
        .to_owned();

    let lora_dir = data_dir.join("loras");
    std::fs::create_dir_all(&lora_dir).expect("lora dir creates");
    let lora_source = lora_dir.join("mira.safetensors");
    write_test_safetensors(&lora_source);
    let (status, with_lora) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/characters/{character_id}/loras"),
        json!({
            "name": "Mira LoRA",
            "sourcePath": lora_source.display().to_string(),
            "compatibility": { "families": ["sdxl"] },
            "triggerWords": ["mira"]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(with_lora["loras"][0]["copiedIntoProject"], true);
    let project_lora_path = project_path.join(
        with_lora["loras"][0]["projectPath"]
            .as_str()
            .expect("project lora path")
            .replace('/', std::path::MAIN_SEPARATOR_STR),
    );
    assert_eq!(
        std::fs::read(&project_lora_path).expect("lora copied"),
        test_safetensors_bytes()
    );

    let lora_bytes = std::fs::read(&project_lora_path).unwrap();
    let lora_files = vec![
        sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile {
            relative_path: project_lora_path.file_name().unwrap().into(),
            size_bytes: lora_bytes.len() as u64,
            sha256: format!(
                "sha256:{}",
                sceneworks_core::hashing::sha256_bytes(&lora_bytes)
            ),
        },
    ];
    let lora_id = with_lora["loras"][0]["id"].as_str().unwrap();
    let source_id = sceneworks_core::portable_sources::registered_digest_claim_id(
        "lora",
        lora_id,
        None,
        &sceneworks_core::model_artifacts::portable_binding::portable_file_ledger_sha256(
            &lora_files,
        )
        .unwrap(),
    )
    .unwrap();
    let claim = sceneworks_core::model_artifacts::portable_binding::PortableSourceClaim::new(
        source_id,
        sceneworks_core::model_artifacts::portable_binding::PortableSourceProvenance::OperatorOverride,
        lora_files,
    )
    .unwrap();
    for (worker_id, gpu_id, platform, candle) in [
        ("character-mlx-worker", "mlx", "macos", false),
        ("character-candle-worker", "cuda:0", "windows", true),
    ] {
        let mut capabilities = vec![
            sceneworks_core::contracts::WorkerCapability::Gpu,
            sceneworks_core::contracts::WorkerCapability::ImageGenerate,
        ];
        if candle {
            capabilities.push(sceneworks_core::contracts::WorkerCapability::Unknown(
                "candle".into(),
            ));
        }
        state
            .jobs_store
            .register_worker_with_portable_sources(
                sceneworks_core::jobs_store::RegisterWorker {
                    worker_id: worker_id.into(),
                    gpu_id: gpu_id.into(),
                    gpu_name: None,
                    capabilities,
                    loaded_models: vec![],
                    utilization: None,
                },
                Some(platform),
                Some(std::slice::from_ref(&claim)),
            )
            .unwrap();
    }

    let (status, test_job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/characters/{character_id}/test-jobs"),
        json!({ "prompt": "portrait", "model": "realvisxl", "lookId": look_id, "count": 2 }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{test_job}");
    assert_eq!(test_job["type"], "image_generate");
    assert_eq!(test_job["payload"]["mode"], "character_image");
    assert_eq!(test_job["payload"]["characterId"], character_id);
    // Regression (sc-2074): the worker's image_request_from_job requires payload.projectId;
    // the test-job handler must inject it (it isn't carried by the column alone).
    assert_eq!(test_job["payload"]["projectId"], project_id);
    assert_eq!(
        test_job["payload"]["advanced"]["approvedReferenceIds"][0],
        asset_id
    );

    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/characters/{character_id}/archive"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, visible) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/characters"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(visible.as_array().unwrap().len(), 0);
    let (status, archived) = request(
        app,
        "GET",
        &format!("/api/v1/projects/{project_id}/characters?includeArchived=true"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(archived.as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn move_asset_to_character_uses_the_shaped_json_error_contract() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (status, _, body) = request_raw(
        app,
        "POST",
        "/api/v1/projects/project-1/assets/asset-1/move-to-character",
        Body::from(r#"{"characterId":"#),
        &[("content-type", "application/json")],
    )
    .await;

    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    let body: Value = serde_json::from_slice(&body).expect("json error body");
    assert_eq!(body["detail"][0]["type"], "json_invalid");
    assert_eq!(body["detail"][0]["loc"], json!(["body", 0]));
}

#[tokio::test]
async fn timeline_revision_conflicts_are_typed_and_exports_freeze_the_saved_revision() {
    let temp = tempfile::tempdir().unwrap();
    let app = create_app(test_settings(&temp)).unwrap();
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Concurrent film").await;
    let project_id = project["id"].as_str().unwrap();
    let (_, cut) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/timelines"),
        json!({"name":"Film", "aspectRatio":"16:9","fps":24}),
    )
    .await;
    let timeline_id = cut["id"].as_str().unwrap();
    let path = format!("/api/v1/projects/{project_id}/timelines/{timeline_id}");
    assert_eq!(cut["revision"], 1);
    let (status, saved) = request(
        app.clone(),
        "PUT",
        &path,
        json!({"timeline":cut,"expectedRevision":1}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(saved["revision"], 2);
    let (status, conflict) = request(
        app.clone(),
        "PUT",
        &path,
        json!({"timeline":cut,"expectedRevision":1}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(conflict["code"], "timeline_revision_conflict");
    assert_eq!(
        conflict["context"],
        json!({"timelineId":timeline_id,"expectedRevision":1,"currentRevision":2})
    );
    let (status, export) = request(
        app.clone(),
        "POST",
        &format!("{path}/exports"),
        json!({"resolution":720,"fps":24}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(export["payload"]["timelineRevision"], 2);
    assert!(export["payload"]["timelinePath"]
        .as_str()
        .unwrap()
        .starts_with("timeline-exports/"));
    let mut edited = saved;
    edited["name"] = json!("Edited after export");
    let (status, _) = request(
        app.clone(),
        "PUT",
        &path,
        json!({"timeline":edited,"expectedRevision":2}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (_, stored) = request(app, "GET", &path, Value::Null).await;
    assert_eq!(stored["revision"], 3);
    assert_ne!(stored["revision"], export["payload"]["timelineRevision"]);
}
