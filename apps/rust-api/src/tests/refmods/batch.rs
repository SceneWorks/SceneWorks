//! SW-6061 — batch RefMod creation through the API: the per-dataset preview, the
//! `ref_mod_batch_create` route (shape rules, per-item refusals, minted ids, shared recipe with
//! per-item names), replay rules, and the result-items registrar that catalogs each finished item
//! before its record is stored (digest-verified, idempotent) and reads unfinished items of a
//! finished batch back as canceled.

use super::*;

async fn dataset(fixture: &Fixture, name: &str, asset_id: &str) -> String {
    let (status, dataset) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/projects/{}/training/datasets", fixture.project_id),
        json!({"name": name, "items": [{"assetId": asset_id}]}),
    )
    .await;
    assert!(status.is_success(), "{status}: {dataset}");
    dataset["id"].as_str().unwrap().to_owned()
}

async fn batch_preview(fixture: &Fixture, body: Value) -> (StatusCode, Value) {
    request(
        fixture.app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{}/ref-mods/batch/preview",
            fixture.project_id
        ),
        body,
    )
    .await
}

async fn batch_create(fixture: &Fixture, body: Value) -> (StatusCode, Value) {
    request(
        fixture.app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{}/ref-mods/batch/jobs",
            fixture.project_id
        ),
        body,
    )
    .await
}

#[tokio::test]
async fn the_batch_preview_plans_each_dataset_and_names_each_refusal() {
    let fixture = fixture().await;
    let ada = dataset(&fixture, "Ada set", "img_a").await;
    let bea = dataset(&fixture, "Bea set", "img_b").await;
    let (status, body) = batch_preview(
        &fixture,
        json!({
            "items": [{"datasetId": ada}, {"datasetId": bea, "name": "Bea"},
                      {"datasetId": "dataset_gone"}],
            "recipe": {"name": "ignored", "shortEdge": 512},
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["planned"], 2);
    assert_eq!(body["refused"], 1);
    assert_eq!(body["maxItems"], 64);
    let items = body["items"].as_array().unwrap();
    assert_eq!(items[0]["status"], "planned");
    assert_eq!(items[0]["name"], "Ada set", "a dataset's name by default");
    assert_eq!(items[0]["datasetName"], "Ada set");
    assert_eq!(
        items[0]["preview"]["sources"][0]["origin"]["kind"],
        "datasetItem"
    );
    assert_eq!(items[0]["preview"]["plan"]["stackedFrames"], 1);
    assert_eq!(items[1]["name"], "Bea");
    assert_eq!(items[2]["status"], "refused");
    assert!(items[2]["error"]
        .as_str()
        .unwrap()
        .contains("dataset_gone was not found"));

    // Shape errors refuse the request.
    for (body, expected) in [
        (json!({"items": []}), "at least one training dataset"),
        (
            json!({"items": [{"datasetId": ada}, {"datasetId": ada}]}),
            "more than once",
        ),
        (
            json!({"items": [{"datasetId": ada}],
                   "mask": {"kind": "perSource", "assetIds": ["mask_m"]}}),
            "perSource",
        ),
        (
            json!({"items": [{"datasetId": ada}], "recipe": {"shortEdge": 7}}),
            "recipe",
        ),
    ] {
        let (status, error) = batch_preview(&fixture, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(
            error["detail"].as_str().unwrap().contains(expected),
            "{expected}: {error}"
        );
    }
    let (status, _) = batch_preview(
        &fixture,
        json!({"items": [{"datasetId": ada, "unknown": 1}]}),
    )
    .await;
    assert!(status.is_client_error());
}

/// Each dataset of a batch can use only some of its items; the queued item carries the choice.
#[tokio::test]
async fn a_batch_item_can_use_only_chosen_dataset_items() {
    let fixture = fixture().await;
    let (status, dataset) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/projects/{}/training/datasets", fixture.project_id),
        json!({"name": "Ada set", "items": [{"assetId": "img_a"}, {"assetId": "img_b"}]}),
    )
    .await;
    assert!(status.is_success(), "{status}: {dataset}");
    let item =
        |item_ids: Value| json!({"items": [{"datasetId": dataset["id"], "itemIds": item_ids}]});
    let second = &dataset["items"][1]["id"];
    let (status, body) = batch_preview(&fixture, item(json!([second]))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let sources = body["items"][0]["preview"]["sources"].as_array().unwrap();
    assert_eq!(sources.len(), 1);
    assert_eq!(&sources[0]["origin"]["itemId"], second);
    let (status, job) = batch_create(&fixture, item(json!([second]))).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["items"][0]["itemIds"], json!([second]));
    // An empty choice is that item's refusal.
    let (status, body) = batch_preview(&fixture, item(json!([]))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["items"][0]["status"], "refused");
}

#[tokio::test]
async fn submission_refuses_any_refused_item_and_queues_one_job_with_minted_ids() {
    let fixture = fixture().await;
    let ada = dataset(&fixture, "Ada set", "img_a").await;
    let bea = dataset(&fixture, "Bea set", "img_b").await;
    let (status, error) = batch_create(
        &fixture,
        json!({"items": [{"datasetId": ada}, {"datasetId": "dataset_gone"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    let detail = error["detail"].as_str().unwrap();
    assert!(detail.contains("1 of 2 datasets"), "{detail}");
    assert!(detail.contains("dataset_gone"), "{detail}");
    assert!(fixture
        .state
        .jobs_store
        .list_jobs(None, None, 10)
        .unwrap()
        .is_empty());

    let (status, job) = batch_create(
        &fixture,
        json!({
            "items": [{"datasetId": ada}, {"datasetId": bea, "name": "Bea"}],
            "mask": {"kind": "broadcast", "assetId": "mask_m"},
            "recipe": {"shortEdge": 512, "tags": ["face"]},
            "scope": "project",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "ref_mod_batch_create");
    assert_eq!(job["status"], "queued");
    let payload = &job["payload"];
    assert_eq!(payload["scope"], "project");
    assert_eq!(payload["model"], "minimax_h3_ref");
    assert_eq!(payload["vae"]["repo"], "MiniMaxAI/MiniMax-H3");
    assert_eq!(payload["mask"]["kind"], "broadcast");
    let items = payload["items"].as_array().unwrap();
    assert_eq!(items.len(), 2);
    let ids: Vec<&str> = items
        .iter()
        .map(|item| item["refModId"].as_str().unwrap())
        .collect();
    assert!(ids.iter().all(|id| id.starts_with("refmod_")));
    assert_ne!(ids[0], ids[1]);
    assert_eq!(items[0]["recipe"]["name"], "Ada set");
    assert_eq!(items[1]["recipe"]["name"], "Bea");
    assert_eq!(items[1]["recipe"]["shortEdge"], 512);
    assert_eq!(items[1]["recipe"]["tags"], json!(["face"]));
    assert_eq!(items[0]["plan"]["sources"], 1);
    assert!(job["title"]
        .as_str()
        .unwrap_or_default()
        .contains("Ada set and 1 more"));

    // Replays: a retry keeps the ids (and refuses changes); a duplicate mints fresh ones.
    let job_id = job["id"].as_str().unwrap();
    let (status, _) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    assert!(status.is_success());
    let (status, retried) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/retry"),
        json!({}),
    )
    .await;
    assert!(status.is_success(), "{retried}");
    assert_eq!(retried["payload"]["items"], payload["items"]);
    assert_eq!(retried["sourceJobId"], job_id);
    let (status, refused) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/retry"),
        json!({"payloadChanges": {"items": []}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
    let (status, duplicate) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({"payloadChanges": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{duplicate}");
    let fresh = duplicate["payload"]["items"].as_array().unwrap();
    assert_ne!(fresh[0]["refModId"], items[0]["refModId"]);
    assert_eq!(fresh[0]["recipe"]["name"], "Ada set");

    // The raw queue route never creates one.
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({"type": "ref_mod_batch_create", "projectId": fixture.project_id,
               "requestedGpu": "auto", "payload": {"items": []}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error["detail"]
        .as_str()
        .unwrap()
        .contains("ref-mods/batch/jobs"));
}

/// The succeeded record a worker appends for item `index`: the completion result plus its state.
fn succeeded(job: &Value, index: usize, sha: &str) -> Value {
    let item = &job["payload"]["items"][index];
    json!({
        "position": index,
        "item": {
            "itemId": item["refModId"], "refModId": item["refModId"],
            "datasetId": item["datasetId"], "name": item["recipe"]["name"],
            "status": "succeeded", "progress": 1.0, "fingerprint": "f".repeat(64),
            "artifactSha256": sha, "artifactBytes": 11,
            "kind": "image", "latentT": 1, "latentH": 20, "latentW": 20, "tokenCount": 100,
            "extraction": {"latentShape": [24, 1, 20, 20], "tokens": 100, "sources": 1,
                           "stackedFrames": 1, "keptFrames": [0]},
            "provenance": {"sources": [], "engineRevision": "e".repeat(40), "backend": "mlx"},
        }
    })
}

#[tokio::test]
async fn each_finished_item_registers_as_it_is_recorded_and_survives_a_cancel() {
    let fixture = fixture().await;
    let ada = dataset(&fixture, "Ada set", "img_a").await;
    let bea = dataset(&fixture, "Bea set", "img_b").await;
    let cy = dataset(&fixture, "Cy set", "img_a").await;
    let (_, job) = batch_create(
        &fixture,
        json!({"items": [{"datasetId": ada}, {"datasetId": bea}, {"datasetId": cy}]}),
    )
    .await;
    let job_id = job["id"].as_str().unwrap().to_owned();
    const WORKER: &str = "test-refmod-worker";
    let route = if cfg!(target_os = "macos") {
        TestPortableRoute::MlxMacos
    } else {
        TestPortableRoute::CandleLinux
    };
    let lane = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };
    let claim = claim_job_as_worker_on_route(
        &fixture.app,
        &job_id,
        WORKER,
        &["gpu", "ref_mod_create", lane],
        route,
    )
    .await;
    let items_route = format!("/api/v1/jobs/{job_id}/result-items");
    let ada_id = job["payload"]["items"][0]["refModId"]
        .as_str()
        .unwrap()
        .to_owned();
    let bea_id = job["payload"]["items"][1]["refModId"]
        .as_str()
        .unwrap()
        .to_owned();
    let ada_sha = publish(&fixture, &ada_id, b"RMOD-ada");
    publish(&fixture, &bea_id, b"RMOD-bea");

    // Another worker's record registers nothing (and is refused).
    let (status, _) = request(
        fixture.app.clone(),
        "POST",
        &items_route,
        json!({"workerId": "someone-else", "items": [succeeded(&job, 0, &ada_sha)]}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    let (_, list) = request(fixture.app.clone(), "GET", "/api/v1/ref-mods", Value::Null).await;
    assert_eq!(list, json!([]));

    // The owner's succeeded record is catalogued before it is stored; a replay upserts in place.
    let (status, answer) = request(
        fixture.app.clone(),
        "POST",
        &items_route,
        json!({"workerId": WORKER, "items": [succeeded(&job, 0, &ada_sha)]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert!(answer.get("registrationErrors").is_none(), "{answer}");
    let (_, entry) = request(
        fixture.app.clone(),
        "GET",
        &format!("/api/v1/ref-mods/{ada_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(entry["name"], "Ada set");
    assert_eq!(entry["installState"], "installed");
    assert_eq!(entry["artifactSha256"], ada_sha.as_str());
    assert_eq!(entry["provenance"]["jobId"], job_id.as_str());
    let created_at = entry["createdAt"].clone();
    request(
        fixture.app.clone(),
        "POST",
        &items_route,
        json!({"workerId": WORKER, "items": [succeeded(&job, 0, &ada_sha)]}),
    )
    .await;
    let (_, list) = request(fixture.app.clone(), "GET", "/api/v1/ref-mods", Value::Null).await;
    assert_eq!(list.as_array().unwrap().len(), 1, "one entry per RefMod id");
    assert_eq!(list[0]["createdAt"], created_at);

    // A record whose artifact does not match its digest is stored failed with the reason.
    let (status, answer) = request(
        fixture.app.clone(),
        "POST",
        &items_route,
        json!({"workerId": WORKER, "items": [succeeded(&job, 1, &"0".repeat(64))]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert!(answer["registrationErrors"][&bea_id]
        .as_str()
        .unwrap()
        .contains("does not match the digest"));
    // Cy is running when the batch is canceled.
    let cy_item = &job["payload"]["items"][2];
    request(
        fixture.app.clone(),
        "POST",
        &items_route,
        json!({"workerId": WORKER, "items": [{"position": 2, "item": {
            "itemId": cy_item["refModId"], "status": "running", "progress": 0.4}}]}),
    )
    .await;
    let (status, body) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({"workerId": WORKER, "status": "canceled", "stage": "canceled", "progress": 1.0,
                   "message": "RefMod batch canceled."}),
            &claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, page) = request(fixture.app.clone(), "GET", &items_route, Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{page}");
    let statuses: Vec<&str> = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["status"].as_str().unwrap())
        .collect();
    assert_eq!(statuses, ["succeeded", "failed", "canceled"]);
    assert_eq!(page["items"][0]["registered"], true);
    assert_eq!(page["items"][1]["registered"], false);
    // The finished RefMod outlives the canceled batch.
    let (status, entry) = request(
        fixture.app.clone(),
        "GET",
        &format!("/api/v1/ref-mods/{ada_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{entry}");
    assert!(
        refmod_artifact_path(&fixture.state.settings.data_dir, &ada_id)
            .unwrap()
            .is_file()
    );
}

/// Review fix: a retry replays the same RefMod ids, so it is refused while any queued or running
/// job still owns one of them — the original, or an earlier retry — and two concurrent retries
/// cannot both pass. The single `ref_mod_create` path follows the same rule.
#[tokio::test]
async fn a_retry_is_refused_while_another_job_still_owns_its_ref_mods() {
    let fixture = fixture().await;
    let ada = dataset(&fixture, "Ada set", "img_a").await;
    let (_, batch) = batch_create(&fixture, json!({"items": [{"datasetId": ada}]})).await;
    let (_, single) = create_job(
        &fixture,
        json!({"inputs": [{"kind": "asset", "assetId": "img_a"}], "recipe": {"name": "Ada"}}),
    )
    .await;
    for job in [&batch, &single] {
        let job_id = job["id"].as_str().unwrap().to_owned();
        let retry_route = format!("/api/v1/jobs/{job_id}/retry");
        let retry = || request(fixture.app.clone(), "POST", &retry_route, json!({}));
        // The original is still queued: a retry would run the same RefMods twice.
        let (status, refused) = retry().await;
        assert_eq!(status, StatusCode::CONFLICT, "{refused}");
        assert!(
            refused["detail"].as_str().unwrap().contains(&job_id),
            "{refused}"
        );
        let (status, _) = request(
            fixture.app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/cancel"),
            Value::Null,
        )
        .await;
        assert!(status.is_success());
        // Two concurrent retries of the canceled job: exactly one is queued.
        let ((first, a), (second, b)) = tokio::join!(retry(), retry());
        let statuses = [first, second];
        assert!(
            statuses.contains(&StatusCode::CREATED) && statuses.contains(&StatusCode::CONFLICT),
            "{first} {a} / {second} {b}"
        );
        let queued = if first == StatusCode::CREATED { a } else { b };
        // While that retry is queued, the original cannot be retried again.
        let (status, refused) = retry().await;
        assert_eq!(status, StatusCode::CONFLICT, "{refused}");
        assert!(refused["detail"]
            .as_str()
            .unwrap()
            .contains(queued["id"].as_str().unwrap()));
        // A duplicate creates fresh RefMods, so it is never refused.
        let (status, duplicate) = request(
            fixture.app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/duplicate"),
            json!({"payloadChanges": {}}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{duplicate}");
    }
}

/// Review fix: a registration whose record the store then refuses is taken back — the catalog
/// entry returns to what it was (the earlier entry, or none).
#[tokio::test]
async fn registrations_are_undone_when_their_records_are_refused() {
    use sceneworks_core::jobs_store::JobResultItemWrite;
    let fixture = fixture().await;
    let ada = dataset(&fixture, "Ada set", "img_a").await;
    let bea = dataset(&fixture, "Bea set", "img_b").await;
    let (_, job) = batch_create(
        &fixture,
        json!({"items": [{"datasetId": ada}, {"datasetId": bea}]}),
    )
    .await;
    let job_id = job["id"].as_str().unwrap().to_owned();
    const WORKER: &str = "test-refmod-worker";
    let (route, lane) = if cfg!(target_os = "macos") {
        (TestPortableRoute::MlxMacos, "mlx")
    } else {
        (TestPortableRoute::CandleLinux, "candle")
    };
    let _ = claim_job_as_worker_on_route(
        &fixture.app,
        &job_id,
        WORKER,
        &["gpu", "ref_mod_create", lane],
        route,
    )
    .await;
    let ada_id = job["payload"]["items"][0]["refModId"]
        .as_str()
        .unwrap()
        .to_owned();
    let bea_id = job["payload"]["items"][1]["refModId"]
        .as_str()
        .unwrap()
        .to_owned();
    let first_sha = publish(&fixture, &ada_id, b"RMOD-ada-1");
    let (status, _) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/result-items"),
        json!({"workerId": WORKER, "items": [succeeded(&job, 0, &first_sha)]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // A second registration of Ada (other bytes) and a first of Bea, then the store refuses.
    let second_sha = publish(&fixture, &ada_id, b"RMOD-ada-2");
    let bea_sha = publish(&fixture, &bea_id, b"RMOD-bea");
    let write = |index: usize, sha: &str| {
        let body = succeeded(&job, index, sha);
        JobResultItemWrite {
            position: body["position"].as_u64().unwrap(),
            item: body["item"].as_object().unwrap().clone(),
        }
    };
    let mut writes = vec![write(0, &second_sha), write(1, &bea_sha)];
    let registrations = crate::refmods::register_batch_result_items(
        &fixture.state,
        &job_id,
        Some(WORKER),
        &mut writes,
    )
    .await
    .unwrap();
    assert!(registrations.errors.is_empty());
    let entry = |id: String| {
        let app = fixture.app.clone();
        async move { request(app, "GET", &format!("/api/v1/ref-mods/{id}"), Value::Null).await }
    };
    assert_eq!(
        entry(ada_id.clone()).await.1["artifactSha256"],
        second_sha.as_str()
    );
    assert_eq!(entry(bea_id.clone()).await.0, StatusCode::OK);
    crate::refmods::undo_batch_registrations(&fixture.state, registrations).await;
    // Ada is back to its earlier entry; Bea is not catalogued.
    assert_eq!(entry(ada_id).await.1["artifactSha256"], first_sha.as_str());
    assert_eq!(entry(bea_id).await.0, StatusCode::NOT_FOUND);
}

/// SW-6062: a retry that re-extracts a registered RefMod stages its bytes. The registrar verifies
/// the staged bytes; they replace the artifact only once the record is stored. A refused store or a
/// refused registrar leaves the published artifact — and so the catalog digest — exactly as it was.
#[tokio::test]
async fn staged_re_extractions_replace_the_artifact_only_after_the_record_is_stored() {
    use sceneworks_core::jobs_store::JobResultItemWrite;
    let fixture = fixture().await;
    let ada = dataset(&fixture, "Ada set", "img_a").await;
    let (_, job) = batch_create(&fixture, json!({"items": [{"datasetId": ada}]})).await;
    let job_id = job["id"].as_str().unwrap().to_owned();
    const WORKER: &str = "test-refmod-worker";
    let (route, lane) = if cfg!(target_os = "macos") {
        (TestPortableRoute::MlxMacos, "mlx")
    } else {
        (TestPortableRoute::CandleLinux, "candle")
    };
    let _ = claim_job_as_worker_on_route(
        &fixture.app,
        &job_id,
        WORKER,
        &["gpu", "ref_mod_create", lane],
        route,
    )
    .await;
    let ada_id = job["payload"]["items"][0]["refModId"]
        .as_str()
        .unwrap()
        .to_owned();
    let data_dir = fixture.state.settings.data_dir.clone();
    let artifact = refmod_artifact_path(&data_dir, &ada_id).unwrap();
    let staged_path =
        sceneworks_core::refmod::refmod_staged_artifact_path(&data_dir, &ada_id).unwrap();
    let first_sha = publish(&fixture, &ada_id, b"RMOD-ada-1");
    let (status, _) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/result-items"),
        json!({"workerId": WORKER, "items": [succeeded(&job, 0, &first_sha)]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let engine = crate::refmods::refmod_engine(&fixture.state);
    let stage = |bytes: &'static [u8]| {
        let published = sceneworks_core::refmod::publish_refmod_artifact_staged(
            engine.as_ref(),
            &data_dir,
            &ada_id,
            bytes,
            &|| false,
        )
        .unwrap();
        assert!(published.staged);
        published.sha256
    };
    let staged_item = |sha: &str| {
        let mut body = succeeded(&job, 0, sha);
        body["item"]["staged"] = json!(true);
        body
    };
    let catalog_sha = || {
        let app = fixture.app.clone();
        let id = ada_id.clone();
        async move {
            request(app, "GET", &format!("/api/v1/ref-mods/{id}"), Value::Null)
                .await
                .1["artifactSha256"]
                .as_str()
                .unwrap()
                .to_owned()
        }
    };
    let disk_sha = || sceneworks_core::hashing::sha256_file(&artifact).unwrap();

    // The store refuses the record: the registration is undone and nothing was swapped in.
    let second_sha = stage(b"RMOD-ada-2");
    let body = staged_item(&second_sha);
    let mut writes = vec![JobResultItemWrite {
        position: 0,
        item: body["item"].as_object().unwrap().clone(),
    }];
    let registrations = crate::refmods::register_batch_result_items(
        &fixture.state,
        &job_id,
        Some(WORKER),
        &mut writes,
    )
    .await
    .unwrap();
    assert!(
        registrations.errors.is_empty(),
        "{:?}",
        registrations.errors
    );
    assert_eq!(disk_sha(), first_sha, "registration alone swaps nothing");
    crate::refmods::undo_batch_registrations(&fixture.state, registrations).await;
    assert_eq!(catalog_sha().await, first_sha);
    assert_eq!(disk_sha(), first_sha, "the catalog digest matches the disk");

    // The registrar refuses staged bytes whose digest is not the reported one.
    let (status, answer) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/result-items"),
        json!({"workerId": WORKER, "items": [staged_item(&"0".repeat(64))]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert!(
        answer["registrationErrors"][&ada_id].is_string(),
        "{answer}"
    );
    assert_eq!(catalog_sha().await, first_sha);
    assert_eq!(disk_sha(), first_sha);

    // A crash after the record was stored but before the swap (registered, never committed):
    // the startup sweep completes the swap, so the RefMod is installed with matching bytes.
    let crash_sha = stage(b"RMOD-ada-crash");
    let body = staged_item(&crash_sha);
    let mut writes = vec![JobResultItemWrite {
        position: 0,
        item: body["item"].as_object().unwrap().clone(),
    }];
    let registrations = crate::refmods::register_batch_result_items(
        &fixture.state,
        &job_id,
        Some(WORKER),
        &mut writes,
    )
    .await
    .unwrap();
    assert!(registrations.errors.is_empty());
    drop(registrations);
    assert_eq!(catalog_sha().await, crash_sha);
    assert_eq!(disk_sha(), first_sha, "the crash left the swap undone");
    let report = crate::refmods::sweep_refmod_artifacts_once(
        &fixture.state,
        crate::refmods::REFMOD_SWEEP_MIN_AGE,
    )
    .await
    .unwrap();
    assert_eq!(report.rolled_forward, 1);
    assert_eq!(disk_sha(), crash_sha, "the sweep finished the swap");
    let (_, entry) = request(
        fixture.app.clone(),
        "GET",
        &format!("/api/v1/ref-mods/{ada_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(entry["installState"], "installed", "{entry}");
    // The RefMod is still owned by the running batch, so it cannot be deleted in this window.
    let (status, refused) = request(
        fixture.app.clone(),
        "DELETE",
        &format!("/api/v1/ref-mods/{ada_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{refused}");
    assert!(
        refused["detail"].as_str().unwrap().contains(&job_id),
        "{refused}"
    );

    // Accepted and stored: the staged bytes replace the artifact, and the catalog names them.
    let second_sha = stage(b"RMOD-ada-2");
    let (status, answer) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/result-items"),
        json!({"workerId": WORKER, "items": [staged_item(&second_sha)]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert_eq!(catalog_sha().await, second_sha);
    assert_eq!(disk_sha(), second_sha);
    assert!(!staged_path.exists(), "the staged file was swapped in");

    // A render submitted between the registration and the swap waits for the swap, then pins the new
    // file.
    let swapping_sha = stage(b"RMOD-ada-swapping");
    let body = staged_item(&swapping_sha);
    let mut writes = vec![JobResultItemWrite {
        position: 0,
        item: body["item"].as_object().unwrap().clone(),
    }];
    let registrations = crate::refmods::register_batch_result_items(
        &fixture.state,
        &job_id,
        Some(WORKER),
        &mut writes,
    )
    .await
    .unwrap();
    let mut submit = Box::pin(request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": fixture.project_id, "model": "minimax_h3_ref",
            "mode": "reference_to_video", "prompt": "rain", "refModIds": [{"id": ada_id}],
        }),
    ));
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(300), &mut submit)
            .await
            .is_err(),
        "the render waits for the swap"
    );
    let errors = crate::refmods::commit_batch_registrations(
        &fixture.state,
        &job_id,
        Some(WORKER),
        registrations,
        writes,
    )
    .await;
    assert!(errors.is_empty(), "{errors:?}");
    let (status, render) = submit.await;
    assert_eq!(status, StatusCode::CREATED, "{render}");
    assert_eq!(
        render["payload"]["refModIds"][0]["artifactSha256"],
        swapping_sha.as_str(),
        "{render}"
    );
    assert_eq!(disk_sha(), swapping_sha);
    end_creation_job(&fixture, render["id"].as_str().unwrap()).await;
    let second_sha = swapping_sha;

    // The swap itself fails (a directory is in the artifact's place, so the rename is refused): the
    // earlier entry comes back, and both the answer and the stored record say the item failed.
    let failed_sha = stage(b"RMOD-ada-swap-fails");
    let aside = data_dir.join("ada-aside.safetensors");
    std::fs::rename(&artifact, &aside).unwrap();
    std::fs::create_dir_all(artifact.join("in-the-way")).unwrap();
    let (status, answer) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/result-items"),
        json!({"workerId": WORKER, "items": [staged_item(&failed_sha)]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    let reason = answer["registrationErrors"][&ada_id].as_str().unwrap();
    assert!(reason.contains("could not replace"), "{reason}");
    let (_, page) = request(
        fixture.app.clone(),
        "GET",
        &format!("/api/v1/jobs/{job_id}/result-items"),
        Value::Null,
    )
    .await;
    assert_eq!(page["items"][0]["status"], "failed", "{page}");
    assert_eq!(page["items"][0]["registered"], false, "{page}");
    assert_eq!(page["items"][0]["error"], reason, "{page}");
    std::fs::remove_dir_all(&artifact).unwrap();
    std::fs::rename(&aside, &artifact).unwrap();
    assert_eq!(catalog_sha().await, second_sha);
    assert_eq!(disk_sha(), second_sha);

    // A queued render pinning the RefMod's current file blocks the swap: the item fails with an
    // actionable message and the file the render pinned stays.
    let (status, render) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": fixture.project_id, "model": "minimax_h3_ref",
            "mode": "reference_to_video", "prompt": "rain", "refModIds": [{"id": ada_id}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{render}");
    let third_sha = stage(b"RMOD-ada-3");
    let (status, answer) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/result-items"),
        json!({"workerId": WORKER, "items": [staged_item(&third_sha)]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    let refusal = answer["registrationErrors"][&ada_id].as_str().unwrap();
    assert!(
        refusal.contains(render["id"].as_str().unwrap()) && refusal.contains("Retry the batch"),
        "{refusal}"
    );
    assert_eq!(catalog_sha().await, second_sha);
    assert_eq!(disk_sha(), second_sha, "the pinned file stays");
}
