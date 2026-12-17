//! SW-7367 — saved RefMods on MiniMax-H3-Image: which submissions the image route accepts and
//! refuses, the reference slots they share with native references, retry and duplicate, and the
//! refusal of every other image model and image-job route.
use super::*;

/// A fixture with a one-frame RefMod "Ada" and a 13-frame RefMod "Shaped".
async fn image_fixture() -> (Fixture, String, String) {
    let fixture = fixture().await;
    let still = registered_ref_mod(&fixture, b"RMOD-still").await;
    let video = registered_ref_mod_shaped(&fixture, b"RMOD-13f", [13, 20, 20], "a dance").await;
    (fixture, still, video)
}

fn queued_images(fixture: &Fixture) -> usize {
    let jobs = fixture.state.jobs_store.list_jobs(None, None, 100).unwrap();
    jobs.iter()
        .filter(|job| matches!(job.job_type, JobType::ImageGenerate | JobType::ImageEdit))
        .count()
}

#[tokio::test]
async fn a_ref_mod_alone_is_a_text_to_image_request_pinned_and_typed_like_video() {
    let (fixture, still, video) = image_fixture().await;
    let composition = json!({"retention": 0.5, "axes": [{"id": "look", "value": 0.5}]});
    let (status, job) = submit_image(
        &fixture,
        json!({
            "refModIds": [
                {"id": still, "strength": 0.6},
                {"id": video, "options": {"axis": {"axis": "look", "side": "b"}}}
            ],
            "refModComposition": composition,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "image_generate");
    assert_eq!(
        job["payload"]["refModIds"],
        json!([
            {"id": still, "strength": 0.6,
             "artifactSha256": sceneworks_core::hashing::sha256_bytes(b"RMOD-still"), "name": "Ada"},
            {"id": video, "strength": 1.0, "options": {"axis": {"axis": "look", "side": "b"}},
             "artifactSha256": sceneworks_core::hashing::sha256_bytes(b"RMOD-13f"), "name": "Shaped"},
        ])
    );
    assert_eq!(job["payload"]["refModComposition"], composition);
    assert_eq!(
        (&job["payload"]["width"], &job["payload"]["height"]),
        (&json!(1024), &json!(768)),
        "the output size is the request's"
    );
    // The worker reads the same typed request.
    let stored = fixture
        .state
        .jobs_store
        .get_job(job["id"].as_str().unwrap())
        .unwrap();
    let parsed = sceneworks_core::image_request::ImageRequest::from_payload(&stored.payload);
    assert_eq!(parsed.ref_mod_ids.len(), 2);
    assert_eq!(parsed.ref_mod_ids[0].id, still);
    assert_eq!(parsed.ref_mod_composition.as_ref(), composition.as_object());
}

#[tokio::test]
async fn ref_mods_share_the_reference_slots_with_native_references() {
    let (fixture, still, video) = image_fixture().await;
    let natives = |n: usize| json!(["img_a", "img_b", "mask_m", "img_huge"][..n].to_vec());
    let edit = |native: usize, ref_mods: Value| json!({"mode": "edit_image", "referenceAssetIds": natives(native), "refModIds": ref_mods});
    // 2 references and 13 + 1 frames fill the 16 slots.
    let (status, job) =
        submit_image(&fixture, edit(2, json!([{"id": video}, {"id": still}]))).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "image_edit");
    let queued = queued_images(&fixture);

    for (body, needles) in [
        // The refusal names the RefMod that goes over by its name, and who took the slots.
        (
            edit(
                2,
                json!([{"id": video}, {"id": still, "options": {"copies": 2}}]),
            ),
            vec![
                "Ada",
                still.as_str(),
                "16 reference slots",
                "2 by reference images",
            ],
        ),
        (
            edit(
                2,
                json!([{"id": still, "options": {"copies": 2}}, {"id": video}]),
            ),
            vec!["Shaped", video.as_str(), "needs 13"],
        ),
        (
            json!({"refModIds": [{"id": video, "options": {"copies": 2}}]}),
            vec!["Shaped", "0 by reference images"],
        ),
    ] {
        let (status, error) = submit_image(&fixture, body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {error}");
        for needle in needles {
            assert!(
                error["detail"].as_str().unwrap().contains(needle),
                "{needle}: {error}"
            );
        }
    }
    assert_eq!(queued_images(&fixture), queued, "nothing was queued");

    // A RefMod at zero strength, or removed by retention, takes no slot.
    let off = json!([{"id": video, "strength": 0}, {"id": still, "options": {"copies": 10}}]);
    let (status, job) = submit_image(&fixture, edit(4, off)).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let (status, job) = submit_image(
        &fixture,
        json!({"refModIds": [{"id": video, "options": {"copies": 10}}],
               "refModComposition": {"retention": 0}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
}

#[tokio::test]
async fn invalid_ref_mods_are_refused_before_an_image_job_is_queued() {
    let (fixture, good, _) = image_fixture().await;
    let bad = registered_ref_mod(&fixture, b"garbage").await;
    let gone = registered_ref_mod(&fixture, b"RMOD-gone").await;
    std::fs::remove_file(refmod_artifact_path(&fixture.state.settings.data_dir, &gone).unwrap())
        .unwrap();
    let changed = registered_ref_mod(&fixture, b"RMOD-before").await;
    publish(&fixture, &changed, b"RMOD-after");
    for (body, needle) in [
        (
            json!({"refModIds": [{"id": "refmod_unknown"}]}),
            "RefMod 'refmod_unknown' was not found",
        ),
        // A replay of a deleted RefMod names it by the name the request recorded.
        (
            json!({"refModIds": [{"id": "refmod_unknown", "name": "Blue coat"}]}),
            "RefMod “Blue coat” (refmod_unknown) was not found",
        ),
        (json!({"refModIds": [{"id": bad}]}), "failed validation"),
        (json!({"refModIds": [{"id": gone}]}), "missing"),
        (json!({"refModIds": [{"id": changed}]}), "changed"),
        (
            json!({"refModIds": [{"id": good, "artifactSha256": "ab".repeat(32)}]}),
            ") changed since this request was saved",
        ),
        (
            json!({"refModIds": [{"id": good, "strength": 1.5}]}),
            "between 0 and 1",
        ),
        (
            json!({"refModIds": [{"id": good}, {"id": good}]}),
            "more than once",
        ),
        (
            json!({"refModIds": [{"id": good, "weight": 1}]}),
            "must be an object",
        ),
        (
            json!({"refModIds": [{"id": good, "options": {"copies": 11}}]}),
            "copies",
        ),
        (
            json!({"refModIds": [{"id": good}], "refModComposition": {"retention": 4}}),
            "retention",
        ),
        (
            json!({"refModIds": [{"id": good}], "refModComposition":
                {"stepCurve": {"direction": "concept_at_start", "shape": "linear", "value": 7}}}),
            "the step curve value 7",
        ),
    ] {
        let (status, error) = submit_image(&fixture, body.clone()).await;
        assert!(status.is_client_error(), "{body}: {status} {error}");
        assert!(error.to_string().contains(needle), "{body}: {error}");
        let data_dir = fixture.state.settings.data_dir.to_string_lossy();
        assert!(!error.to_string().contains(&*data_dir), "{body}: {error}");
    }
    assert_eq!(queued_images(&fixture), 0);
    // SW-7368: the denoising-step curve, beside a RefMod or native references alone.
    let curve =
        json!({"stepCurve": {"direction": "concept_at_end", "shape": "linear", "value": 1}});
    for mut body in [
        json!({"refModIds": [{"id": good}]}),
        json!({"mode": "edit_image", "referenceAssetIds": ["img_a"]}),
    ] {
        body["refModComposition"] = curve.clone();
        let (status, job) = submit_image(&fixture, body).await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        assert_eq!(job["payload"]["refModComposition"], curve);
    }

    *fixture.state.test_hooks.refmod_engine_override.lock() = unavailable_engine();
    let (status, error) = submit_image(&fixture, json!({"refModIds": [{"id": good}]})).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{error}");
    assert_eq!(error["code"], "refmod_engine_unavailable");
}

/// SW-7369: the workflow an image carries finds its RefMods on the install that opens it by file
/// digest alone, and says so when one is not there.
#[tokio::test]
async fn a_shared_image_workflow_finds_its_ref_mods_by_file_digest() {
    let (fixture, still, _) = image_fixture().await;
    let composition = json!({"retention": 0.5});
    let (status, job) = submit_image(
        &fixture,
        json!({"refModIds": [{"id": still, "strength": 0.6, "options": {"copies": 2}}],
               "refModComposition": composition}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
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
    let png = crate::tests::workflows::sceneworks_png(&scratch, Some(&share));
    for private in [still.as_str(), "Ada"] {
        assert!(
            !png.windows(private.len())
                .any(|window| window == private.as_bytes()),
            "{private} is in the file"
        );
    }
    let project = fixture.project_id.clone();
    let open = || async {
        crate::tests::workflows::inspect(
            fixture.app.clone(),
            "shared.png",
            &png,
            &[("projectId", project.as_str())],
        )
        .await
    };
    let (status, body) = open().await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let found = &body["resolution"]["refMods"][0];
    assert_eq!(
        (&found["state"], &found["catalogId"], &found["name"]),
        (&json!("resolved"), &json!(still), &json!("Ada")),
        "{body}"
    );
    assert_eq!(found["strength"], 0.6);
    assert_eq!(found["options"], json!({"copies": 2}));
    assert_eq!(body["workflow"]["refModComposition"], composition);
    assert_eq!(body["resolution"]["inputImagesRequired"], 0);

    // The same id with another file is not the RefMod the image used.
    publish(&fixture, &still, b"RMOD-recreated");
    let (_, body) = open().await;
    let missing = &body["resolution"]["refMods"][0];
    assert_eq!(missing["state"], "missing", "{body}");
    assert_eq!(missing.get("catalogId"), None);
    assert_eq!(body["resolution"]["runnable"], false);
}

#[tokio::test]
async fn every_other_image_model_and_route_refuses_ref_mods() {
    let (fixture, good, _) = image_fixture().await;
    let other_models: Vec<String> = {
        let manifest =
            sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
        let mut with_ref_mods = Vec::new();
        let mut without = Vec::new();
        for model in manifest["models"].as_array().unwrap() {
            let id = model["id"].as_str().unwrap().to_owned();
            if model["type"] != "image" {
                continue;
            }
            if model["limits"]["maxRefMods"].as_u64().unwrap_or(0) > 0 {
                with_ref_mods.push(id);
            } else {
                without.push(id);
            }
        }
        assert_eq!(with_ref_mods, ["minimax_h3_image"]);
        assert!(without.len() > 10, "{without:?}");
        without
    };
    let entry = |id: &str| binding::catalog_entry(id).as_object().unwrap().clone();
    for model in &other_models {
        for mut payload in [
            json!({"refModIds": [{"id": good}]}),
            json!({"refModComposition": {"retention": 0.5}}),
        ] {
            let error = crate::refmods::validate_image_ref_mods(
                &fixture.state,
                payload.as_object_mut().unwrap(),
                model,
                &entry(model),
            )
            .await
            .expect_err(model);
            let message = format!("{error:?}");
            assert!(message.contains(model.as_str()), "{model}: {message}");
            assert!(message.contains("minimax_h3_image"), "{model}: {message}");
        }
    }
    // Through the route: the default model, a named one, and a model the catalog does not know.
    for model in [
        None,
        Some("z_image_turbo"),
        Some("qwen_image_2_1_turbo"),
        Some("no_such_model"),
    ] {
        let mut body = json!({
            "projectId": fixture.project_id, "prompt": "a fox", "refModIds": [{"id": good}],
        });
        if let Some(model) = model {
            body["model"] = json!(model);
        }
        let (status, error) =
            request(fixture.app.clone(), "POST", "/api/v1/image/jobs", body).await;
        assert!(status.is_client_error(), "{model:?}: {status} {error}");
        if model != Some("no_such_model") {
            assert!(
                error.to_string().contains("takes no RefMods"),
                "{model:?}: {error}"
            );
        }
    }
    // The routes that build their own image jobs render no RefMods and say so.
    let (status, character) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/projects/{}/characters", fixture.project_id),
        json!({"name": "Ada", "type": "person"}),
    )
    .await;
    assert!(status.is_success(), "{character}");
    let character_route = format!(
        "/api/v1/projects/{}/characters/{}/test-jobs",
        fixture.project_id,
        character["id"].as_str().unwrap()
    );
    for (route, mut body) in [
        (character_route.as_str(), json!({"prompt": "a fox"})),
        (
            "/api/v1/image/interleave/jobs",
            json!({"projectId": fixture.project_id, "prompt": "a fox", "model": "sensenova_u1_8b_infographic_v3"}),
        ),
    ] {
        body["refModIds"] = json!([{"id": good}]);
        let (status, error) = request(fixture.app.clone(), "POST", route, body).await;
        assert!(status.is_client_error(), "{route}: {status} {error}");
        assert!(
            error.to_string().contains("renders no RefMods"),
            "{route}: {error}"
        );
    }
    assert_eq!(queued_images(&fixture), 0);
}

#[tokio::test]
async fn image_retry_and_duplicate_pass_the_same_ref_mod_gate() {
    let (fixture, still, video) = image_fixture().await;
    let (status, job) = submit_image(
        &fixture,
        json!({"mode": "edit_image", "referenceAssetIds": ["img_a", "img_b"],
               "refModIds": [{"id": video, "strength": 0.5}],
               "refModComposition": {"retention": 0.7}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let job_id = job["id"].as_str().unwrap().to_owned();
    let replay = |action: &'static str, changes: Value| {
        let (app, route) = (
            fixture.app.clone(),
            format!("/api/v1/jobs/{job_id}/{action}"),
        );
        async move { request(app, "POST", &route, json!({"payloadChanges": changes})).await }
    };
    end_creation_job(&fixture, &job_id).await;
    for action in ["retry", "duplicate"] {
        let (status, replayed) = replay(action, json!({})).await;
        assert_eq!(status, StatusCode::CREATED, "{action}: {replayed}");
        for field in ["refModIds", "refModComposition"] {
            assert_eq!(
                replayed["payload"][field], job["payload"][field],
                "{action}"
            );
        }
        end_creation_job(&fixture, replayed["id"].as_str().unwrap()).await;
        for (changes, needle) in [
            (
                json!({"refModIds": [{"id": "refmod_gone"}]}),
                "was not found",
            ),
            // The slots are counted against the references the replay will render.
            (
                json!({"referenceAssetIds": ["img_a", "img_b", "mask_m", "img_huge"]}),
                "4 by reference images",
            ),
            (
                json!({"refModIds": [{"id": still, "options": {"copies": 2}}, {"id": video}]}),
                "Shaped",
            ),
            // A model switched in under the stored selection refuses it; nothing is dropped.
            (
                json!({"model": "z_image_turbo", "mode": "text_to_image", "referenceAssetIds": []}),
                "takes no RefMods",
            ),
        ] {
            let (status, error) = replay(action, changes.clone()).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{action} {changes}: {error}"
            );
            assert!(
                error.to_string().contains(needle),
                "{action} {changes}: {error}"
            );
        }
    }
    // The stored pin binds a replay to the file that was rendered.
    publish(&fixture, &video, b"RMOD-13f-recreated");
    for action in ["retry", "duplicate"] {
        let (status, error) = replay(action, json!({})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{action}: {error}");
        assert!(error.to_string().contains("changed"), "{action}: {error}");
    }
}

#[tokio::test]
async fn a_ref_mod_a_queued_image_render_uses_cannot_be_deleted() {
    let (fixture, still, _) = image_fixture().await;
    let (status, job) = submit_image(&fixture, json!({"refModIds": [{"id": still}]})).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let route = format!("/api/v1/ref-mods/{still}");
    let (status, error) = request(fixture.app.clone(), "DELETE", &route, Value::Null).await;
    assert_eq!(status, StatusCode::CONFLICT, "{error}");
    assert!(error["detail"]
        .as_str()
        .unwrap()
        .contains(job["id"].as_str().unwrap()));
    end_creation_job(&fixture, job["id"].as_str().unwrap()).await;
    let (status, _) = request(fixture.app.clone(), "DELETE", &route, Value::Null).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
}

/// SW-7368: the composition preview answers for an image draft with the slots the image packs, and
/// refuses with the words submission refuses with.
#[tokio::test]
async fn the_preview_and_the_image_submission_agree() {
    let (fixture, still, video) = image_fixture().await;
    let draft = |extra: Value| {
        let mut body = json!({
            "projectId": fixture.project_id, "model": "minimax_h3_image", "prompt": "a fox",
            "width": 1024, "height": 768,
        });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        body
    };
    let curve = json!({"direction": "concept_at_end", "shape": "linear", "value": 1});
    let (status, preview) = compose(
        &fixture,
        draft(json!({
            "referenceAssetIds": ["img_a"],
            "refModIds": [{"id": video}, {"id": still, "options": {"copies": 2}}],
            "refModComposition": {"retention": 0.5, "stepCurve": curve},
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    let slots = &preview["imageSlots"];
    assert_eq!(
        (&slots["total"], &slots["cap"], &slots["native"]),
        (&json!(16), &json!(16), &json!(1))
    );
    assert_eq!(slots["perRefMod"], json!([13, 2]));
    assert_eq!(slots["stepMixes"].as_array().unwrap().len(), 6);
    let tokens = preview["refModTokens"].as_u64().unwrap();
    // 13 frames of 20x20 latents, then two copies of the still.
    assert!(tokens > 13 * 100, "{preview}");
    // The reference records no size, like an upload: its file is measured.
    let native = preview["nativeConditionTokens"].as_u64().unwrap();
    assert!(native > 0, "{preview}");
    assert_eq!(preview["totalTokens"].as_u64().unwrap(), tokens + native);

    // A step curve over native references alone.
    let (status, preview) = compose(
        &fixture,
        draft(json!({"sourceAssetId": "img_a", "refModComposition": {"stepCurve": curve}})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    assert_eq!(preview["imageSlots"]["total"], 1);
    assert_eq!(
        preview["imageSlots"]["stepMixes"].as_array().unwrap().len(),
        6
    );

    for refused in [
        json!({"mode": "edit_image", "referenceAssetIds": ["img_a", "img_b", "mask_m"],
               "refModIds": [{"id": still}, {"id": video}]}),
        json!({"refModIds": [{"id": video, "options": {"copies": 2}}]}),
        json!({"refModIds": [{"id": still, "options": {"axis": {"axis": "look", "side": "a"}}}]}),
        json!({"refModIds": [{"id": video, "options":
            {"frameCurve": {"type": "perFrame", "values": [1, 0]}}}]}),
        json!({"refModIds": [{"id": still}], "refModComposition": {"retention": 4}}),
        json!({"refModIds": [{"id": "refmod_unknown"}]}),
    ] {
        let (status, submitted) = submit_image(&fixture, refused.clone()).await;
        assert!(status.is_client_error(), "{refused}: {submitted}");
        let (status, previewed) = compose(&fixture, draft(refused.clone())).await;
        assert!(status.is_client_error(), "{refused}: {previewed}");
        assert_eq!(previewed["detail"], submitted["detail"], "{refused}");
    }
    let (_, over) = compose(
        &fixture,
        draft(json!({"refModIds": [{"id": video, "options": {"copies": 2}}]})),
    )
    .await;
    assert!(
        over["detail"].as_str().unwrap().contains("Shaped"),
        "{over}"
    );
}
