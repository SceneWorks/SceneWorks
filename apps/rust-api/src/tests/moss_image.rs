use super::support::*;
fn setup(temp: &tempfile::TempDir) {
    let config = temp.path().join("config/manifests");
    single_model_manifest(&config, "moss_image_sft", "OpenMOSS-Team/MOSS-Image-SFT");
    let mut model = json!({"id":"moss_image_sft","name":"MOSS SFT","type":"image","family":"moss_image","capabilities":["text_to_image"],"downloads":[{"provider":"huggingface","repo":"OpenMOSS-Team/MOSS-Image-SFT","revision":"fc5de0d56fc910cbca6f6625a70f5f582b26deb1","files":["transformer/config.json"]}],"image":{"supportsSchedulerShift":true,"maxPromptBatchImages":8},"defaults":{"resolution":"1024x1024","count":1,"steps":50,"guidanceScale":3,"schedulerShift":5},"limits":{"minDimension":16,"maxDimension":4096,"requiresDimensionsMultipleOf":16},"conditionalComponents":[{"provider":"huggingface","repo":"lodestones/MOSS-Image-SFT-8-steps-dmd","revision":"5ff314b4c1470876b114b810146085db8a181a6e","componentId":"moss-dmd-dataspace","files":["dataspace.safetensors"],"requiredFor":["moss_dmd_unmerged_bf16","moss_dmd_full_fp32"]}]});
    model["conditionalComponents"].as_array_mut().unwrap().push(json!({"provider":"huggingface","repo":"chinoll/Moss-Image-Edit","revision":"3be9c40037e1b89b17aa85ff6f8ee805872aa558","componentId":"moss-image-edit","files":["adapter_config.json","adapter_model.safetensors"],"license":"unspecified","requiredFor":["moss_image_edit"]}));
    let mut base = model.clone();
    base["id"] = json!("moss_image_base");
    std::fs::write(
        config.join("builtin.models.jsonc"),
        json!({"schemaVersion":1,"models":[model,base]}).to_string(),
    )
    .unwrap();
}

/// The download response's status for the component under test. The real registered row lists the
/// mode's whole DMD closure, so the dataspace is no longer necessarily the first component.
fn dataspace_status(response: &Value) -> Value {
    response["components"]
        .as_array()
        .unwrap()
        .iter()
        .find(|component| component["componentId"] == "moss-dmd-dataspace")
        .unwrap_or_else(|| panic!("the dataspace component is reported: {response}"))["status"]
        .clone()
}

/// The DMD acceleration closure of the REAL registered `moss_image_sft` row. The registry owns a
/// registered builtin's components (APPREG-1), so the config-dir `setup` row's single dataspace
/// component no longer describes the closure: bf16 also needs the DMD LoRA and time embedding, and
/// fp32 the DMD transformer. Seed every DMD component except `except` at its frozen revision.
fn seed_moss_dmd_closure(temp: &tempfile::TempDir, except: Option<&str>) {
    let entry = sceneworks_core::builtin_manifests::builtin_model_entry("moss_image_sft")
        .expect("moss_image_sft is registered");
    for component in entry["conditionalComponents"].as_array().unwrap() {
        let dmd = component["requiredFor"]
            .as_array()
            .unwrap()
            .iter()
            .any(|purpose| purpose.as_str().is_some_and(|p| p.starts_with("moss_dmd_")));
        if dmd && component["componentId"].as_str() != except {
            super::yue2_catalog::seed_snapshot(temp, component);
        }
    }
}

#[tokio::test]
async fn moss_edit_catalog_projection_tracks_actual_backend_even_with_a_shared_snapshot_cache() {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    let path = temp.path().join("config/manifests/builtin.models.jsonc");
    let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    manifest["models"].as_array_mut().unwrap().push(json!({"id":"krea_2_raw","name":"Krea","type":"image","family":"krea","capabilities":["text_to_image","edit_image"],"downloads":[],"paths":{}}));
    std::fs::write(path, manifest.to_string()).unwrap();
    let (_, mut state) = create_app_with_state(test_settings(&temp)).unwrap();
    let mut previous: Option<(&str, std::sync::Arc<Vec<Value>>)> = None;
    for candle_required in [false, true, false] {
        state.settings.candle_required = candle_required;
        let backend = crate::generation::enqueue_backend(&state);
        let models = crate::models::model_catalog_snapshot(&state).await.unwrap();
        let same_backend = crate::models::model_catalog_snapshot(&state).await.unwrap();
        assert!(std::sync::Arc::ptr_eq(&models, &same_backend));
        if let Some((previous_backend, previous_models)) = previous.as_ref() {
            assert_eq!(
                std::sync::Arc::ptr_eq(previous_models, &models),
                *previous_backend == backend,
                "a backend transition must rebuild the shared catalog snapshot"
            );
        }
        previous = Some((backend, models.clone()));
        for model in models.iter().filter(|model| {
            sceneworks_core::moss_image::is_moss(model["id"].as_str().unwrap_or(""))
        }) {
            let caps = model["capabilities"].as_array().unwrap();
            assert!(caps.contains(&json!("text_to_image")));
            assert!(caps.contains(&json!("edit_image")));
            assert_eq!(model["defaults"]["steps"], 50);
            assert_eq!(model["defaults"]["guidanceScale"], 3);
        }
        let krea = models
            .iter()
            .find(|model| model["id"] == "krea_2_raw")
            .unwrap();
        assert_eq!(krea["capabilities"], json!(["text_to_image", "edit_image"]));
        assert_eq!(
            backend,
            if !cfg!(target_os = "macos") || candle_required {
                "candle"
            } else {
                "mlx"
            }
        );
    }
}
#[tokio::test]
async fn moss_component_download_repairs_wrong_revision_and_skips_exact_cached_revision() {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    let selected = json!({"repo":"lodestones/MOSS-Image-SFT-8-steps-dmd","revision":"5ff314b4c1470876b114b810146085db8a181a6e","files":["dataspace.safetensors"]});
    let mut sibling = selected.clone();
    sibling["revision"] = json!("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
    super::yue2_catalog::seed_snapshot(&temp, &sibling);
    // The rest of each mode's DMD closure is already exact, so only the dataspace is the subject.
    seed_moss_dmd_closure(&temp, Some("moss-dmd-dataspace"));
    let app = create_app(test_settings(&temp)).unwrap();
    for mode in ["unmerged_bf16", "full_fp32"] {
        let route = format!(
            "/api/v1/models/moss_image_sft/conditional-components/moss_dmd_{mode}/download"
        );
        let (status, response) = request(
            app.clone(),
            "POST",
            &route,
            json!({"licenseAcknowledged":true}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{response}");
        let jobs = response["jobs"].as_array().unwrap();
        assert_eq!(jobs.len(), 1, "{response}");
        for key in ["repo", "revision", "files"] {
            assert_eq!(jobs[0]["payload"][key], selected[key], "{response}");
        }
        assert_eq!(dataspace_status(&response), "queued", "{response}");
    }
    super::yue2_catalog::seed_snapshot(&temp, &selected);
    for mode in ["unmerged_bf16", "full_fp32"] {
        let route = format!(
            "/api/v1/models/moss_image_sft/conditional-components/moss_dmd_{mode}/download"
        );
        let (status, response) = request(
            app.clone(),
            "POST",
            &route,
            json!({"licenseAcknowledged":true}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{response}");
        assert!(
            response["jobs"].as_array().unwrap().is_empty(),
            "{response}"
        );
        assert_eq!(dataspace_status(&response), "installed", "{response}");
    }
}
#[tokio::test]
async fn moss_enhancer_head_download_repairs_a_cached_sibling_revision() {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    let entry = sceneworks_core::builtin_manifests::builtin_model_entry("moss_image_sft")
        .expect("moss_image_sft is registered");
    let head = entry["conditionalComponents"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["componentId"] == "moss-prompt-enhancer-head")
        .expect("the enhancer head is registered")
        .clone();
    let mut sibling = head.clone();
    sibling["revision"] = json!("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
    super::yue2_catalog::seed_snapshot(&temp, &sibling);
    let route =
        "/api/v1/models/moss_image_sft/conditional-components/moss_prompt_enhancer/download";
    for (installed, status_text) in [(false, "queued"), (true, "installed")] {
        if installed {
            super::yue2_catalog::seed_snapshot(&temp, &head);
        }
        // A fresh app, because the catalog snapshot is cached and seeding bypasses invalidation.
        let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
        let models = crate::models::model_catalog_snapshot(&state).await.unwrap();
        let sft = models
            .iter()
            .find(|model| model["id"] == "moss_image_sft")
            .unwrap();
        assert_eq!(
            sft["conditionalPurposes"]["moss_prompt_enhancer"]["installState"],
            if installed { "installed" } else { "missing" }
        );
        let (status, response) = request(
            app.clone(),
            "POST",
            route,
            json!({"licenseAcknowledged":true}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{response}");
        assert_eq!(
            response["components"][0]["status"], status_text,
            "{response}"
        );
        let jobs = response["jobs"].as_array().unwrap();
        assert_eq!(jobs.is_empty(), installed, "{response}");
        if let Some(job) = jobs.first() {
            assert_eq!(job["payload"]["revision"], head["revision"], "{response}");
        }
    }
}
#[tokio::test]
async fn moss_typed_enqueue_defaults_off_preserves_prompt_and_scrubs_reports() {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    let app = create_app(test_settings(&temp)).unwrap();
    let (_, project) = crate::tests::support::create_project(app.clone(), &"MOSS").await;
    for advanced in [
        json!({"mossImageExecutionReport":{"forged":true}}),
        json!({"mossImage":{"acceleration":"off","uncond_skip_layers":[]}}),
    ] {
        let (status,job)=request(app.clone(),"POST","/api/v1/image/jobs",json!({"projectId":project["id"],"model":"moss_image_sft","prompt":"日本語 <tag> {\"items\":[]}","width":16,"height":16,"advanced":advanced})).await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        assert_eq!(job["payload"]["prompt"], "日本語 <tag> {\"items\":[]}");
        assert_eq!(
            job["payload"]["advanced"]["mossImage"]["acceleration"],
            "off"
        );
        assert!(job["payload"]["advanced"]
            .get("mossImageExecutionReport")
            .is_none());
    }
}
#[tokio::test]
async fn moss_typed_and_generic_refuse_unsupported_controls_before_job_creation() {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    let app = create_app(test_settings(&temp)).unwrap();
    let (_, project) = crate::tests::support::create_project(app.clone(), &"MOSS").await;
    for advanced in [
        json!({"mossImage":{"acceleration":"full_fp32"},"guidanceScale":3}),
        json!({"mossImage":{"acceleration":"unmerged_bf16"},"steps":9}),
        json!({"mossImage":{"unknown":1}}),
        json!({"controlImage":"asset"}),
    ] {
        let (status,body)=request(app.clone(),"POST","/api/v1/image/jobs",json!({"projectId":project["id"],"model":"moss_image_sft","prompt":"subject","advanced":advanced})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    }
    for model in ["moss_image_sft", "flux_schnell"] {
        for kind in ["image_generate", "image_edit"] {
            let (status,body)=request(app.clone(),"POST","/api/v1/jobs",json!({"type":kind,"requestedGpu":"auto","projectId":project["id"],"payload":{"model":model,"prompt":"subject"}})).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert!(
                body.to_string().contains("must be created via POST"),
                "{body}"
            );
        }
    }
    let (_, jobs) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(jobs.as_array().unwrap().len(), 0, "{jobs}");
    let (status,body)=request(app.clone(),"POST","/api/v1/jobs",json!({"type":"image_detail","requestedGpu":"auto","projectId":project["id"],"payload":{"model":"moss_image_sft","prompt":"subject"}})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.to_string().contains("text-to-image"), "{body}");
}
#[tokio::test]
async fn moss_both_optional_precision_modes_fail_before_enqueue_with_install_action() {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    let app = create_app(test_settings(&temp)).unwrap();
    let (_, project) = crate::tests::support::create_project(app.clone(), &"MOSS").await;
    for mode in ["unmerged_bf16", "full_fp32"] {
        let (status,body)=request(app.clone(),"POST","/api/v1/image/jobs",json!({"projectId":project["id"],"model":"moss_image_sft","prompt":"subject","advanced":{"mossImage":{"acceleration":mode}}})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body.to_string().contains("conditional-components"),
            "{body}"
        );
    }
}
#[tokio::test]
async fn moss_duplicate_revalidates_merged_controls_and_resets_inherited_mode() {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
    let (_, project) = crate::tests::support::create_project(app.clone(), &"MOSS").await;
    let (status,job)=request(app.clone(),"POST","/api/v1/image/jobs",json!({"projectId":project["id"],"model":"moss_image_sft","prompt":"subject","advanced":{"mossImage":{"acceleration":"off"}}})).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let original_binding = state
        .jobs_store
        .portable_model_binding(job["id"].as_str().unwrap())
        .unwrap()
        .expect("original binding");
    let route = format!("/api/v1/jobs/{}/duplicate", job["id"].as_str().unwrap());
    let (status,body)=request(app.clone(),"POST",&route,json!({"payloadChanges":{"advanced":{"mossImage":{"acceleration":"full_fp32"},"schedulerShift":5}}})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let (status, body) = request(
        app.clone(),
        "POST",
        &route,
        json!({"payloadChanges":{"model":"moss_image_base"}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let duplicate_binding = state
        .jobs_store
        .portable_model_binding(body["id"].as_str().unwrap())
        .unwrap()
        .expect("new model binding");
    assert_ne!(duplicate_binding, original_binding);
    assert_eq!(
        duplicate_binding["authoredOptions"]["model"],
        "moss_image_base"
    );
    assert_eq!(
        body["payload"]["advanced"]["mossImage"]["acceleration"],
        "off"
    );
    // Caller-supplied source metadata cannot authorize a missing accelerator component.
    let (status, refused) = request(
        app,
        "POST",
        &route,
        json!({"payloadChanges":{
            "model":"moss_image_base",
            "modelManifestEntry":{"id":"forged", "downloads":[{"repo":"attacker/model"}]},
            "advanced":{"mossImage":{"acceleration":"unmerged_bf16"}}
        }}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
}

#[tokio::test]
async fn moss_prompt_only_duplicate_keeps_frozen_source_after_catalog_drift() {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
    let (_, project) = crate::tests::support::create_project(app.clone(), &"MOSS").await;
    let (status, original) = request(
        app,
        "POST",
        "/api/v1/image/jobs",
        json!({"projectId":project["id"], "model":"moss_image_sft", "prompt":"first"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{original}");
    let original_id = original["id"].as_str().unwrap();
    let frozen = state
        .jobs_store
        .portable_model_binding(original_id)
        .unwrap()
        .expect("original binding");

    let manifest_path = temp.path().join("config/manifests/builtin.models.jsonc");
    let mut catalog: Value =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    catalog["models"][0]["downloads"][0]["revision"] = json!("1".repeat(40));
    std::fs::write(manifest_path, catalog.to_string()).unwrap();
    let (reloaded, reloaded_state) = create_app_with_state(test_settings(&temp)).unwrap();
    let (status, duplicate) = request(
        reloaded,
        "POST",
        &format!("/api/v1/jobs/{original_id}/duplicate"),
        json!({"payloadChanges":{"prompt":"second"}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{duplicate}");
    assert_eq!(duplicate["payload"]["prompt"], "second");
    let replayed = reloaded_state
        .jobs_store
        .portable_model_binding(duplicate["id"].as_str().unwrap())
        .unwrap()
        .expect("replayed binding");
    assert_eq!(replayed, frozen);
}

#[tokio::test]
async fn moss_bare_dmd_real_enqueue_and_replay_keep_omitted_generic_controls_omitted() {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    // Tiny CPU fixture proves catalog availability only; the native worker separately authenticates
    // real frozen bytes and cannot execute this fixture as model weights.
    super::yue2_catalog::seed_snapshot(
        &temp,
        &json!({"repo":"lodestones/MOSS-Image-SFT-8-steps-dmd","revision":"5ff314b4c1470876b114b810146085db8a181a6e","files":["dataspace.safetensors"]}),
    );
    seed_moss_dmd_closure(&temp, None);
    let app = create_app(test_settings(&temp)).unwrap();
    let (_, project) = crate::tests::support::create_project(app.clone(), &"MOSS").await;
    for mode in ["unmerged_bf16", "full_fp32"] {
        let (status,job)=request(app.clone(),"POST","/api/v1/image/jobs",json!({"projectId":project["id"],"model":"moss_image_sft","prompt":"subject","advanced":{"mossImage":{"acceleration":mode}}})).await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        let payload = &job["payload"];
        assert_eq!(payload["advanced"]["mossImage"]["acceleration"], mode);
        for key in [
            "steps",
            "guidanceScale",
            "schedulerShift",
            "sampler",
            "scheduler",
        ] {
            assert!(payload["advanced"].get(key).is_none(), "{key}: {payload}");
        }
        let route = format!("/api/v1/jobs/{}/duplicate", job["id"].as_str().unwrap());
        let (status, replay) =
            request(app.clone(), "POST", &route, json!({"payloadChanges":{}})).await;
        assert_eq!(status, StatusCode::CREATED, "{replay}");
        assert_eq!(
            replay["payload"]["advanced"]["mossImage"]["acceleration"],
            mode
        );
        let (status, ordinary) = request(
            app.clone(),
            "POST",
            &route,
            json!({"payloadChanges":{"advanced":{"mossImage":{"acceleration":"off"}}}}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{ordinary}");
        assert_eq!(
            ordinary["payload"]["advanced"]["mossImage"]["acceleration"],
            "off"
        );
    }
}

#[tokio::test]
async fn moss_post_preset_expansion_and_retry_use_the_same_canonical_validator() {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    super::yue2_catalog::seed_snapshot(
        &temp,
        &json!({"repo":"lodestones/MOSS-Image-SFT-8-steps-dmd","revision":"5ff314b4c1470876b114b810146085db8a181a6e","files":["dataspace.safetensors"]}),
    );
    seed_moss_dmd_closure(&temp, None);
    let app = create_app(test_settings(&temp)).unwrap();
    let (_, project) = crate::tests::support::create_project(app.clone(), &"MOSS presets").await;
    for mode in ["unmerged_bf16", "full_fp32"] {
        let (status,preset)=request(app.clone(),"POST","/api/v1/recipe-presets",json!({"name":format!("Moss {mode}"),"model":"moss_image_sft","workflow":"text_to_image","defaults":{"mossImage":{"acceleration":mode}}})).await;
        assert_eq!(status, StatusCode::CREATED, "{preset}");
        let body = json!({"projectId":project["id"],"model":"moss_image_sft","prompt":"日本語 <tag> {\"items\":[]}","recipePresetId":preset["id"]});
        let (status, job) = request(app.clone(), "POST", "/api/v1/image/jobs", body.clone()).await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        assert_eq!(
            job["payload"]["advanced"]["mossImage"]["acceleration"],
            mode
        );
        assert!(job["payload"]["advanced"].get("guidanceScale").is_none());
        let (status, retry) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{}/retry", job["id"].as_str().unwrap()),
            json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{retry}");
        assert_eq!(
            retry["payload"]["advanced"]["mossImage"]["acceleration"],
            mode
        );
        let mut ordinary = body.clone();
        ordinary["advanced"] = json!({"mossImage":{"acceleration":"off","uncond_skip_layers":[],"slg":{"layers":[],"scale":0.5,"start":0,"stop":1}},"guidanceScale":0});
        ordinary["negativePrompt"] = json!("unconditional-only negative 日本語");
        let (status, off) = request(app.clone(), "POST", "/api/v1/image/jobs", ordinary).await;
        assert_eq!(status, StatusCode::CREATED, "{off}");
        assert_eq!(
            off["payload"]["advanced"]["mossImage"]["acceleration"],
            "off"
        );
        assert_eq!(
            off["payload"]["advanced"]["mossImage"]["uncond_skip_layers"],
            json!([])
        );
        assert_eq!(
            off["payload"]["advanced"]["mossImage"]["slg"]["layers"],
            json!([])
        );
        assert_eq!(
            off["payload"]["negativePrompt"],
            "unconditional-only negative 日本語"
        );
        for advanced in [
            json!({"guidanceScale":3}),
            json!({"schedulerShift":5}),
            json!({"mossImage":{"acceleration":mode,"slg":{"layers":[22],"scale":1,"start":0,"stop":1}}}),
        ] {
            let mut conflict = body.clone();
            conflict["advanced"] = advanced;
            let (status, error) =
                request(app.clone(), "POST", "/api/v1/image/jobs", conflict).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        }
        let mut negative = body;
        negative["negativePrompt"] = json!("explicit conflict");
        let (status, error) = request(app.clone(), "POST", "/api/v1/image/jobs", negative).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    }
}

#[tokio::test]
async fn moss_batch_prompts_are_verbatim_and_wrong_optional_revision_cannot_satisfy_availability() {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    super::yue2_catalog::seed_snapshot(
        &temp,
        &json!({"repo":"lodestones/MOSS-Image-SFT-8-steps-dmd","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","files":["dataspace.safetensors"]}),
    );
    let app = create_app(test_settings(&temp)).unwrap();
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"MOSS exact source").await;
    let prompts = json!([
        "日本語 <tag>",
        "{\"summary\":{\"caption\":\"scene\"},\"items\":[]}"
    ]);
    let (status,job)=request(app.clone(),"POST","/api/v1/image/jobs",json!({"projectId":project["id"],"model":"moss_image_sft","prompt":prompts[0],"prompts":prompts,"count":2,"width":16,"height":16,"advanced":{"mossImage":{"uncond_skip_layers":null}}})).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["prompts"], prompts);
    assert_eq!(job["payload"]["count"], 2);
    for mode in ["unmerged_bf16", "full_fp32"] {
        let (status,error)=request(app.clone(),"POST","/api/v1/image/jobs",json!({"projectId":project["id"],"model":"moss_image_sft","prompt":"subject","advanced":{"mossImage":{"acceleration":mode}}})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(
            error.to_string().contains("conditional-components"),
            "{error}"
        );
    }
}

#[tokio::test]
async fn moss_edit_candle_enqueue_requires_exact_package_and_is_actually_claimable() {
    let _hf = isolate_hf_cache();
    for model in ["moss_image_base", "moss_image_sft"] {
        let temp = tempfile::tempdir().unwrap();
        setup(&temp);
        let mut settings = test_settings(&temp);
        settings.candle_required = true;
        let (app, state) = create_app_with_state(settings).unwrap();
        assert_eq!(crate::generation::enqueue_backend(&state), "candle");
        let (_, project) = crate::tests::support::create_project(app.clone(), &"Candle edit").await;
        let route = format!(
            "/api/v1/projects/{}/assets",
            project["id"].as_str().unwrap()
        );
        let (_, asset) =
            request_multipart_upload(app.clone(), &route, "ref.png", "image/png", b"png-bytes")
                .await;
        let body = json!({"projectId":project["id"],"model":model,"mode":"edit_image","prompt":"blue cup","referenceAssetIds":[asset["id"]]});
        let mut selected = json!({"repo":"chinoll/Moss-Image-Edit","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","files":["adapter_config.json","adapter_model.safetensors"]});
        for seed_wrong_revision in [false, true] {
            if seed_wrong_revision {
                super::yue2_catalog::seed_snapshot(&temp, &selected);
            }
            let (status, error) =
                request(app.clone(), "POST", "/api/v1/image/jobs", body.clone()).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(error.to_string().contains("moss_image_edit"), "{error}");
        }
        selected["revision"] = json!("3be9c40037e1b89b17aa85ff6f8ee805872aa558");
        super::yue2_catalog::seed_snapshot(&temp, &selected);
        let (status, job) = request(app.clone(), "POST", "/api/v1/image/jobs", body).await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        let downloads = job["payload"]["modelManifestEntry"]["downloads"]
            .as_array()
            .unwrap();
        assert!(downloads
            .iter()
            .any(|row| row["repo"] == selected["repo"] && row["revision"] == selected["revision"]));
        assert!(!downloads
            .iter()
            .any(|row| row["repo"] == "lodestones/MOSS-Image-SFT-8-steps-dmd"));
        claim_job_as_worker_on_route(
            &app,
            job["id"].as_str().unwrap(),
            "candle-edit-fixture",
            &["gpu", "image_generate", "image_edit", "candle"],
            TestPortableRoute::CandleLinux,
        )
        .await;
        let claimed = state
            .jobs_store
            .get_job(job["id"].as_str().unwrap())
            .expect("Candle worker claims typed edit");
        assert_eq!(claimed.id, job["id"].as_str().unwrap());
        assert_eq!(claimed.payload["referenceAssetIds"], json!([asset["id"]]));
        assert_eq!(
            claimed.job_type,
            sceneworks_core::contracts::JobType::ImageEdit
        );
        let (status, ordinary) = request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            json!({"projectId":project["id"],"model":model,"prompt":"ordinary cup"}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{ordinary}");
        assert!(ordinary["payload"]["modelManifestEntry"]["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .all(|row| row["repo"] != "chinoll/Moss-Image-Edit"
                && row["repo"] != "lodestones/MOSS-Image-SFT-8-steps-dmd"));
    }
}

#[tokio::test]
async fn moss_edit_typed_api_defaults_receipt_scrubbing_reference_ownership_and_replay() {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    let selected = json!({"repo":"chinoll/Moss-Image-Edit","revision":"3be9c40037e1b89b17aa85ff6f8ee805872aa558","files":["adapter_config.json","adapter_model.safetensors"]});
    super::yue2_catalog::seed_snapshot(&temp, &selected);
    let app = create_app(test_settings(&temp)).unwrap();
    let (_, project) = crate::tests::support::create_project(app.clone(), &"Edit").await;
    let route = format!(
        "/api/v1/projects/{}/assets",
        project["id"].as_str().unwrap()
    );
    let (status, asset) =
        request_multipart_upload(app.clone(), &route, "ref.png", "image/png", b"png-bytes").await;
    assert_eq!(status, StatusCode::CREATED, "{asset}");
    for model in ["moss_image_base", "moss_image_sft"] {
        let body = json!({"projectId":project["id"],"model":model,"mode":"edit_image","prompt":"make it blue","negativePrompt":"blur","referenceAssetIds":[asset["id"]],"advanced":{"mossImageEdit":{"reference_max_edge":256,"use_kv_cache":false},"mossImageEditExecutionReport":{"forged":true}}});
        let (status, job) = request(app.clone(), "POST", "/api/v1/image/jobs", body.clone()).await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        assert_eq!(job["type"], "image_edit");
        assert_eq!(job["payload"]["referenceAssetIds"], json!([asset["id"]]));
        assert_eq!(job["payload"]["width"], 512);
        assert_eq!(job["payload"]["height"], 512);
        assert_eq!(
            job["payload"]["advanced"]["mossImage"]["uncond_skip_layers"],
            json!([])
        );
        assert_eq!(
            job["payload"]["advanced"]["mossImageEdit"]["use_kv_cache"],
            false
        );
        assert!(job["payload"]["advanced"]
            .get("mossImageEditExecutionReport")
            .is_none());
        assert!(job["payload"]["modelManifestEntry"]["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["componentId"] == "moss-image-edit"));
        for action in ["duplicate", "retry"] {
            let route = format!("/api/v1/jobs/{}/{action}", job["id"].as_str().unwrap());
            let (status, replay) =
                request(app.clone(), "POST", &route, json!({"payloadChanges":{}})).await;
            assert_eq!(status, StatusCode::CREATED, "{replay}");
            assert_eq!(replay["payload"]["referenceAssetIds"], json!([asset["id"]]));
            let (status,error)=request(app.clone(),"POST",&route,json!({"payloadChanges":{"advanced":{"mossImage":{"acceleration":"unmerged_bf16"}}}})).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        }
        let mut foreign = body.clone();
        foreign["referenceAssetIds"] = json!(["foreign-reference"]);
        let (status, error) = request(app.clone(), "POST", "/api/v1/image/jobs", foreign).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    }
}

async fn assert_moss_edit_replay_transitions(action: &str) {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    let manifest_path = temp.path().join("config/manifests/builtin.models.jsonc");
    let mut manifest: Value =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    let flux2_q4_download = sceneworks_core::builtin_manifests::builtin_model_entries()
        .iter()
        .find(|model| model["id"] == "flux2_dev")
        .and_then(|model| model["downloads"].as_array())
        .and_then(|downloads| downloads.iter().find(|row| row["variant"] == "q4"))
        .expect("shipped FLUX.2 Dev q4 download")
        .clone();
    manifest["models"].as_array_mut().unwrap().push(json!({
        "id":"flux2_dev", "name":"FLUX.2 Dev", "type":"image", "family":"flux2",
        "adapter":"flux2_diffusers", "capabilities":["text_to_image","edit_image"],
        "downloads":[flux2_q4_download], "paths":{}, "defaults":{"resolution":"512x512","count":1},
        "limits":{"minDimension":16,"maxDimension":4096,"requiresDimensionsMultipleOf":16}, "ui":{}
    }));
    std::fs::write(&manifest_path, manifest.to_string()).unwrap();
    super::yue2_catalog::seed_snapshot(
        &temp,
        &json!({"repo":"chinoll/Moss-Image-Edit","revision":"3be9c40037e1b89b17aa85ff6f8ee805872aa558","files":["adapter_config.json","adapter_model.safetensors"]}),
    );
    let app = create_app(test_settings(&temp)).unwrap();
    let (status, project) =
        crate::tests::support::create_project(app.clone(), &"MOSS replay transitions").await;
    assert_eq!(status, StatusCode::CREATED, "{project}");
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::new_rgb8(16, 16)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let (status, asset) = request_multipart_upload(
        app.clone(),
        &format!(
            "/api/v1/projects/{}/assets",
            project["id"].as_str().unwrap()
        ),
        "reference.png",
        "image/png",
        png.get_ref(),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{asset}");
    let body = json!({"projectId":project["id"],"model":"flux2_dev","mode":"edit_image","prompt":"make it blue","width":512,"height":512,"referenceAssetIds":[asset["id"]]});
    // A fresh equivalent target edit must succeed: an unrelated target-model validation error
    // cannot masquerade as a regression test for inherited MOSS options.
    let (status, fresh_target) =
        request(app.clone(), "POST", "/api/v1/image/jobs", body.clone()).await;
    assert_eq!(status, StatusCode::CREATED, "{fresh_target}");
    for model in ["moss_image_base", "moss_image_sft"] {
        for authored_options in [
            None,
            Some(json!({"reference_max_edge":256,"use_kv_cache":false})),
        ] {
            let mut moss_body = body.clone();
            moss_body["model"] = json!(model);
            let expected_options = authored_options
                .clone()
                .unwrap_or_else(|| json!({"reference_max_edge":512,"use_kv_cache":true}));
            if let Some(options) = authored_options {
                moss_body["advanced"] = json!({"mossImageEdit":options});
            }
            let (status, original) =
                request(app.clone(), "POST", "/api/v1/image/jobs", moss_body).await;
            assert_eq!(status, StatusCode::CREATED, "{original}");
            let options = &original["payload"]["advanced"]["mossImageEdit"];
            assert_eq!(
                *options, expected_options,
                "server must preserve authored options or insert defaults"
            );
            let route = format!("/api/v1/jobs/{}/{action}", original["id"].as_str().unwrap());
            if action == "retry" {
                let (status, replayed) = request(
                    app.clone(),
                    "POST",
                    &route,
                    json!({"payloadChanges":{"prompt":"a brighter blue cup"}}),
                )
                .await;
                assert_eq!(status, StatusCode::CREATED, "{replayed}");
                assert_eq!(replayed["payload"]["advanced"]["mossImageEdit"], *options);
                for changes in [
                    json!({"model":"flux2_dev"}),
                    json!({"mode":"text_to_image","referenceAssetIds":[]}),
                ] {
                    let (status, rejected) = request(
                        app.clone(),
                        "POST",
                        &route,
                        json!({"payloadChanges":changes}),
                    )
                    .await;
                    assert_eq!(status, StatusCode::CONFLICT, "{rejected}");
                    assert_eq!(rejected["code"], "model_artifact_incomplete");
                }
                continue;
            }
            let (status, switched) = request(
                app.clone(),
                "POST",
                &route,
                json!({"payloadChanges":{"model":"flux2_dev","mossImageEditExecutionReport":{"forged":true},"moss_image_edit_execution_report":{"forged":true}}}),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::CREATED,
                "{action} to a valid target: {switched}"
            );
            assert_eq!(switched["payload"]["model"], "flux2_dev");
            assert_eq!(switched["payload"]["modelManifestEntry"]["id"], "flux2_dev");
            assert_eq!(
                switched["payload"]["referenceAssetIds"],
                json!([asset["id"]])
            );
            for key in ["mossImage", "mossImageEdit"] {
                assert!(
                    switched["payload"]["advanced"].get(key).is_none(),
                    "{switched}"
                );
            }
            for key in [
                "mossImageEditExecutionReport",
                "moss_image_edit_execution_report",
            ] {
                assert!(switched["payload"].get(key).is_none(), "{switched}");
            }
            for target in [
                model,
                if model == "moss_image_base" {
                    "moss_image_sft"
                } else {
                    "moss_image_base"
                },
            ] {
                let (status, preserved) = request(
                    app.clone(),
                    "POST",
                    &route,
                    json!({"payloadChanges":{"model":target}}),
                )
                .await;
                assert_eq!(status, StatusCode::CREATED, "{preserved}");
                assert_eq!(preserved["payload"]["advanced"]["mossImageEdit"], *options);
                assert_eq!(
                    preserved["payload"]["referenceAssetIds"],
                    json!([asset["id"]])
                );
            }
            let clear_references = json!({"mode":"text_to_image","sourceAssetId":null,"referenceAssetId":null,"referenceAssetIds":[],"maskAssetId":null});
            let (status, ordinary) = request(
                app.clone(),
                "POST",
                &route,
                json!({"payloadChanges":clear_references}),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::CREATED,
                "{action} to ordinary MOSS: {ordinary}"
            );
            assert_eq!(ordinary["payload"]["model"], model);
            assert_eq!(ordinary["payload"]["mode"], "text_to_image");
            assert_eq!(ordinary["payload"]["referenceAssetIds"], json!([]));
            assert!(ordinary["payload"]["advanced"]
                .get("mossImageEdit")
                .is_none());
            let (status, returned) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{}/{action}", ordinary["id"].as_str().unwrap()),
                json!({"payloadChanges":{"mode":"edit_image","referenceAssetIds":[asset["id"]]}}),
            )
            .await;
            assert_eq!(status, StatusCode::CREATED, "{returned}");
            assert_eq!(
                returned["payload"]["advanced"]["mossImageEdit"],
                json!({"reference_max_edge":512,"use_kv_cache":true})
            );
            for (changes, expected_detail) in [
                (
                    json!({"model":"flux2_dev","advanced":{"mossImageEdit":options}}),
                    "only supported by MOSS-Image",
                ),
                (
                    json!({"mode":"text_to_image","sourceAssetId":null,"referenceAssetId":null,"referenceAssetIds":[],"maskAssetId":null,"advanced":{"mossImageEdit":options}}),
                    "mossImageEdit requires edit_image",
                ),
            ] {
                let (status, rejected) = request(
                    app.clone(),
                    "POST",
                    &route,
                    json!({"payloadChanges":changes}),
                )
                .await;
                assert_eq!(
                    status,
                    StatusCode::BAD_REQUEST,
                    "explicit options must remain validated: {rejected}"
                );
                assert!(
                    rejected["detail"]
                        .as_str()
                        .unwrap()
                        .contains(expected_detail),
                    "{rejected}"
                );
            }
            let (status, explicit_target) = request(
                app.clone(),
                "POST",
                &route,
                json!({"payloadChanges":{"model":"flux2_dev","advanced":{}}}),
            )
            .await;
            assert_eq!(status, StatusCode::CREATED, "{explicit_target}");
            assert!(explicit_target["payload"]["advanced"]
                .get("mossImageEdit")
                .is_none());
        }
    }
}

#[tokio::test]
async fn moss_edit_retry_preserves_options_and_rejects_source_changes() {
    assert_moss_edit_replay_transitions("retry").await;
}

#[tokio::test]
async fn moss_edit_duplicate_clears_only_inherited_options_when_leaving_moss_edit() {
    assert_moss_edit_replay_transitions("duplicate").await;
}

async fn moss_edit_mcp_round_trip(reference_count: usize) {
    use rmcp::model::CallToolRequestParams;
    use rmcp::transport::{
        streamable_http_client::StreamableHttpClientTransportConfig, StreamableHttpClientTransport,
    };
    use rmcp::ServiceExt;
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    super::yue2_catalog::seed_snapshot(
        &temp,
        &json!({"repo":"chinoll/Moss-Image-Edit","revision":"3be9c40037e1b89b17aa85ff6f8ee805872aa558","files":["adapter_config.json","adapter_model.safetensors"]}),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let mut settings = test_settings(&temp);
    settings.trust_loopback = true;
    settings.mcp_api_url = format!("http://{addr}");
    let (app, state) = create_app_with_state(settings).unwrap();
    let (_, project) = crate::tests::support::create_project(app.clone(), &"MOSS MCP").await;
    let project_id = project["id"].as_str().unwrap();
    let mut ids = Vec::new();
    for (index, (width, height)) in [(16, 32), (48, 16), (32, 32)].into_iter().enumerate() {
        let mut bytes = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(width, height)
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        let (status, asset) = request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{project_id}/assets"),
            &format!("ref-{index}.png"),
            "image/png",
            bytes.get_ref(),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{asset}");
        ids.push(asset["id"].as_str().unwrap().to_owned());
    }
    let references = if reference_count == 1 {
        vec![ids[0].clone()]
    } else {
        vec![
            ids[0].clone(),
            ids[1].clone(),
            ids[0].clone(),
            ids[2].clone(),
        ]
    };
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap();
    });
    let client = rmcp::model::ClientConfig::default()
        .serve(StreamableHttpClientTransport::from_config(
            StreamableHttpClientTransportConfig::with_uri(format!("http://{addr}/mcp")),
        ))
        .await
        .unwrap();
    for model in ["moss_image_base", "moss_image_sft"] {
        for custom in [false, true] {
            let mut args = json!({"projectId":project_id,"mode":"edit_image","model":model,"prompt":"make image 1 blue 日本語","negativePrompt":"blur","referenceAssetIds":references,"seed":0,"width":512,"height":768,"steps":41,"guidanceScale":4.5,"schedulerShift":6,"mossImageEdit":{"reference_max_edge":1024,"use_kv_cache":false},"mossImageEditExecutionReport":{"forged":true}});
            if !custom {
                for key in [
                    "width",
                    "height",
                    "steps",
                    "guidanceScale",
                    "schedulerShift",
                    "mossImageEdit",
                ] {
                    args.as_object_mut().unwrap().remove(key);
                }
            }
            let call = client.call_tool(
                CallToolRequestParams::new("generate_image")
                    .with_arguments(args.as_object().unwrap().clone()),
            );
            let observe = async {
                for _ in 0..100 {
                    let jobs = state
                        .jobs_store
                        .list_jobs(Some(project_id), None, 100)
                        .unwrap();
                    if let Some(job) = jobs.iter().find(|job| {
                        job.payload.get("model").and_then(Value::as_str) == Some(model)
                            && job.status.as_str() != "canceled"
                    }) {
                        let payload = job.payload.clone();
                        state.jobs_store.cancel_job(&job.id).unwrap();
                        return Some(payload);
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                }
                None
            };
            let (result, payload) =
                tokio::time::timeout(std::time::Duration::from_secs(10), async {
                    tokio::join!(call, observe)
                })
                .await
                .unwrap();
            let payload=payload.unwrap_or_else(||panic!("MCP must enqueue {reference_count} references through the real REST route; response: {result:?}"));
            assert_eq!(payload["referenceAssetIds"], json!(references));
            assert_eq!(payload["seed"], 0);
            assert_eq!(payload["width"], 512);
            assert_eq!(payload["height"], if custom { 768 } else { 512 });
            assert_eq!(
                payload["advanced"]["mossImageEdit"],
                if custom {
                    json!({"reference_max_edge":1024,"use_kv_cache":false})
                } else {
                    json!({"reference_max_edge":512,"use_kv_cache":true})
                }
            );
            assert_eq!(payload["advanced"]["steps"], if custom { 41 } else { 30 });
            assert_eq!(
                payload["advanced"]["guidanceScale"].as_f64(),
                Some(if custom { 4.5 } else { 4.0 })
            );
            assert_eq!(
                payload["advanced"]["schedulerShift"].as_f64(),
                Some(if custom { 6.0 } else { 5.0 })
            );
            assert!(payload["advanced"]
                .get("mossImageEditExecutionReport")
                .is_none());
            let facts = sceneworks_core::workflow_share::WorkflowAssetFacts {
                mode: "edit_image".into(),
                model: model.into(),
                prompt: payload["prompt"].as_str().unwrap().into(),
                negative_prompt: "blur".into(),
                seed: 0,
                width: Some(512),
                height: Some(if custom { 768 } else { 512 }),
            };
            let share =
                sceneworks_core::workflow_share::build_workflow_share_from(&facts, &payload);
            for key in [
                "steps",
                "guidanceScale",
                "schedulerShift",
                "mossImage",
                "mossImageEdit",
            ] {
                assert_eq!(
                    share.advanced[key], payload["advanced"][key],
                    "durable MCP replay {key}"
                );
            }
            assert_eq!(
                result.unwrap().is_error,
                Some(true),
                "the owned CPU test cancels after observing enqueue; no native worker runs"
            );
        }
    }
    for changes in [
        json!({"mossImageEdit":{"reference_max_edge":15}}),
        json!({"mossImageEdit":{"use_kv_cache":"false"}}),
        json!({"mossImageEdit":{"report":{}}}),
        json!({"mode":"generate","mossImageEdit":{}}),
        json!({"model":"flux2_dev","mossImageEdit":{}}),
        json!({"mossImage":{"acceleration":"unmerged_bf16"},"mossImageEdit":{}}),
    ] {
        let mut args = json!({"projectId":project_id,"mode":"edit_image","model":"moss_image_sft","prompt":"edit","referenceAssetIds":[ids[0]]});
        args.as_object_mut()
            .unwrap()
            .extend(changes.as_object().unwrap().clone());
        let result = client
            .call_tool(
                CallToolRequestParams::new("generate_image")
                    .with_arguments(args.as_object().unwrap().clone()),
            )
            .await;
        assert!(
            result.is_err(),
            "incompatible controls must fail strict MCP/shared parsing: {result:?}"
        );
    }
    let _ = client.cancel().await;
    server.abort();
    let _ = server.await;
}

#[tokio::test]
async fn moss_edit_mcp_to_real_rest_preserves_one_reference_and_controls() {
    moss_edit_mcp_round_trip(1).await;
}

#[tokio::test]
async fn moss_edit_mcp_to_real_rest_preserves_four_ordered_reference_slots_and_controls() {
    moss_edit_mcp_round_trip(4).await;
}

async fn moss_edit_stored_payload_workflow_round_trip(count: usize) {
    use sceneworks_core::workflow_share::{build_workflow_share_from, WorkflowAssetFacts};
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    super::yue2_catalog::seed_snapshot(
        &temp,
        &json!({"repo":"chinoll/Moss-Image-Edit","revision":"3be9c40037e1b89b17aa85ff6f8ee805872aa558","files":["adapter_config.json","adapter_model.safetensors"]}),
    );
    let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"MOSS semantic replay").await;
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::new_rgb8(16, 32)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let (status, asset) = request_multipart_upload(
        app.clone(),
        &format!(
            "/api/v1/projects/{}/assets",
            project["id"].as_str().unwrap()
        ),
        "owned-reference.png",
        "image/png",
        png.get_ref(),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{asset}");
    let ids = vec![asset["id"].clone(); count];
    let (status,queued)=request(app.clone(),"POST","/api/v1/image/jobs",json!({"projectId":project["id"],"model":"moss_image_sft","mode":"edit_image","prompt":"blue cup","sourceAssetId":asset["id"],"referenceAssetId":asset["id"],"referenceAssetIds":ids,"advanced":{"mossImageEdit":{"reference_max_edge":768,"use_kv_cache":false}}})).await;
    assert_eq!(status, StatusCode::CREATED, "{queued}");
    let stored = state
        .jobs_store
        .get_job(queued["id"].as_str().unwrap())
        .unwrap();
    assert_eq!(stored.payload["width"], 512);
    assert_eq!(stored.payload["height"], 512);
    assert_eq!(stored.payload["negativePrompt"], "");
    assert_eq!(stored.payload.get("seed"), Some(&Value::Null));
    let facts = WorkflowAssetFacts {
        mode: "edit_image".into(),
        model: "moss_image_sft".into(),
        prompt: "blue cup".into(),
        negative_prompt: String::new(),
        seed: 7,
        width: Some(512),
        height: Some(512),
    };
    let share = build_workflow_share_from(&facts, &stored.payload);
    assert_eq!(share.inputs.len(), 1);
    assert_eq!(share.inputs[0].kind, "reference");
    assert_eq!(share.inputs[0].count as usize, count);
    let export = temp.path().join("exported-workflow.png");
    sceneworks_core::workflow_png::write_workflow_chunk(
        &image::RgbImage::new(2, 2),
        &export,
        Some(&share),
    )
    .unwrap();
    let bytes = std::fs::read(export).unwrap();
    let (status, inspected) = request_multipart_upload(
        app.clone(),
        "/api/v1/workflows/inspect",
        "shared.png",
        "image/png",
        &bytes,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{inspected}");
    assert_eq!(inspected["resolution"]["inputImagesRequired"], count);
    assert_eq!(
        inspected["resolution"]["components"][0]["state"],
        "resolved"
    );
    assert_eq!(
        inspected["workflow"]["advanced"]["mossImageEdit"],
        json!({"reference_max_edge":768,"use_kv_cache":false})
    );
    assert_eq!(inspected["workflow"]["advanced"]["steps"], 30);
    assert_eq!(
        inspected["workflow"]["advanced"]["guidanceScale"].as_f64(),
        Some(4.0)
    );
    assert_eq!(
        inspected["workflow"]["advanced"]["schedulerShift"].as_f64(),
        Some(5.0)
    );
    assert!(inspected["workflow"].get("sourceAssetId").is_none());
    assert!(inspected["workflow"].get("referenceAssetIds").is_none());
    state.jobs_store.cancel_job(&stored.id).unwrap();
}

#[tokio::test]
async fn moss_edit_stored_payload_share_and_inspect_count_matching_aliases_once() {
    moss_edit_stored_payload_workflow_round_trip(1).await;
}

#[tokio::test]
async fn moss_edit_stored_payload_share_and_inspect_preserve_four_repeated_slots() {
    moss_edit_stored_payload_workflow_round_trip(4).await;
}

#[tokio::test]
async fn moss_advanced_owned_npy_mcp_rest_and_portable_reacquisition_preserve_native_batch() {
    use rmcp::{
        model::CallToolRequestParams,
        transport::{
            streamable_http_client::StreamableHttpClientTransportConfig,
            StreamableHttpClientTransport,
        },
        ServiceExt,
    };
    use sceneworks_core::{moss_image_advanced::OwnedInputs, tensor_artifact};
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    super::yue2_catalog::seed_snapshot(
        &temp,
        &json!({"repo":"chinoll/Moss-Image-Edit","revision":"3be9c40037e1b89b17aa85ff6f8ee805872aa558","files":["adapter_config.json","adapter_model.safetensors"]}),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let mut settings = test_settings(&temp);
    settings.trust_loopback = true;
    settings.mcp_api_url = format!("http://{address}");
    let (app, state) = create_app_with_state(settings).unwrap();
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"advanced native edit").await;
    let project_id = project["id"].as_str().unwrap();
    let route = format!("/api/v1/projects/{project_id}/assets");
    let mut rgb = std::io::Cursor::new(Vec::new());
    image::DynamicImage::new_rgb8(16, 32)
        .write_to(&mut rgb, image::ImageFormat::Png)
        .unwrap();
    let (status, image) = request_multipart_upload(
        app.clone(),
        &route,
        "reference.png",
        "image/png",
        rgb.get_ref(),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{image}");
    let mut noise = vec![0f32; 4 * 128];
    noise[0] = -0.;
    noise[1] = f32::from_bits(1);
    noise[128] = 0.25;
    let positive = tensor_artifact::encode_f32(&[2, 2, 4096], &vec![0.; 2 * 2 * 4096]).unwrap();
    let noise_bytes = tensor_artifact::encode_f32(&[4, 128, 1, 1], &noise).unwrap();
    let mut references = Vec::new();
    for (name, bytes) in [("positive.npy", positive), ("noise.npy", noise_bytes)] {
        let (status, asset) =
            request_multipart_upload(app.clone(), &route, name, tensor_artifact::MIME, &bytes)
                .await;
        assert_eq!(status, StatusCode::CREATED, "{asset}");
        assert_eq!(asset["type"], "tensor");
        references.push(json!({"assetId":asset["id"],"sha256":asset["tensor"]["sha256"]}));
    }
    let advanced = json!({"positive":{"values":references[0]},"noise":references[1],"negativePrompts":["blur","text"],"output":"latents"});
    let body = json!({"projectId":project_id,"model":"moss_image_sft","mode":"edit_image","referenceAssetIds":[image["id"]],"count":2,"width":16,"height":16,"seed":99,"mossImageAdvanced":advanced,"advanced":{"mossImage":{"max_sequence_length":2,"training_shift":2.5}}});
    let (status, job) = request(app.clone(), "POST", "/api/v1/image/jobs", body.clone()).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let stored = state
        .jobs_store
        .get_job(job["id"].as_str().unwrap())
        .unwrap();
    assert_eq!(stored.payload["seed"], Value::Null);
    assert_eq!(
        stored.payload["advanced"]["mossImageAdvanced"]["positive"]["values"]["metadata"]["shape"],
        json!([2, 2, 4096])
    );
    let model = stored.payload["modelManifestEntry"].as_object().unwrap();
    let store =
        sceneworks_core::project_store::ProjectStore::new(state.settings.data_dir.clone(), "test");
    let owned = OwnedInputs::load(&store, &stored.payload, model).unwrap();
    assert_eq!(
        owned
            .inputs()
            .noise
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        noise.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let native = sceneworks_core::moss_image::native_request(&stored.payload, model)
        .unwrap()
        .unwrap();
    assert!(native.negative_prompt.is_none());
    assert_eq!(native.count, 2);
    assert_eq!(owned.inputs().positive.unwrap().batch, 2);
    assert_eq!(
        sceneworks_core::image_request::ImageRequest::from_payload(&stored.payload).image_count(),
        2,
        "the authored parser has no verified tensor shape; the native request above carries its batch"
    );
    let facts = sceneworks_core::workflow_share::WorkflowAssetFacts {
        mode: "edit_image".into(),
        model: "moss_image_sft".into(),
        prompt: "".into(),
        negative_prompt: "".into(),
        seed: 0,
        width: Some(16),
        height: Some(16),
    };
    let share = sceneworks_core::workflow_share::build_workflow_share_from(&facts, &stored.payload);
    assert_eq!(share.seed, None);
    assert_eq!(share.count, Some(2));
    let bytes = serde_json::to_vec(&share).unwrap();
    let (status, inspected) = request_multipart_upload(
        app.clone(),
        "/api/v1/workflows/inspect",
        "output.sceneworks-workflow.json",
        "application/json",
        &bytes,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{inspected}");
    assert_eq!(
        inspected["resolution"]["tensors"].as_array().unwrap().len(),
        2
    );
    assert!(
        inspected["workflow"]["advanced"]["mossImageAdvanced"]["noise"]
            .get("assetId")
            .is_none()
    );
    let mut replay = body.clone();
    replay["mossImageAdvanced"] = inspected["workflow"]["advanced"]["mossImageAdvanced"].clone();
    let (status, missing) =
        request(app.clone(), "POST", "/api/v1/image/jobs", replay.clone()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{missing}");
    replay["mossImageAdvanced"]["positive"]["values"]["assetId"] = references[0]["assetId"].clone();
    replay["mossImageAdvanced"]["noise"]["assetId"] = references[1]["assetId"].clone();
    let (status, requeued) =
        request(app.clone(), "POST", "/api/v1/image/jobs", replay.clone()).await;
    assert_eq!(status, StatusCode::CREATED, "{requeued}");
    assert_eq!(requeued["payload"]["count"], 2);
    assert_eq!(requeued["payload"]["seed"], Value::Null);
    replay["mossImageAdvanced"]["noise"]["sha256"] = json!("f".repeat(64));
    let (status, mismatch) = request(app.clone(), "POST", "/api/v1/image/jobs", replay).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{mismatch}");
    for job in state
        .jobs_store
        .list_jobs(Some(project_id), None, 100)
        .unwrap()
    {
        state.jobs_store.cancel_job(&job.id).unwrap();
    }
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap();
    });
    let client = rmcp::model::ClientConfig::default()
        .serve(StreamableHttpClientTransport::from_config(
            StreamableHttpClientTransportConfig::with_uri(format!("http://{address}/mcp")),
        ))
        .await
        .unwrap();
    let discovery = client
        .call_tool(
            CallToolRequestParams::new("list_tensor_assets")
                .with_arguments(json!({"projectId":project_id}).as_object().unwrap().clone()),
        )
        .await
        .unwrap();
    assert_ne!(discovery.is_error, Some(true));
    let text = serde_json::to_string(&discovery).unwrap();
    assert!(text.contains(references[0]["sha256"].as_str().unwrap()));
    let args = json!({"projectId":project_id,"model":"moss_image_sft","mode":"edit_image","referenceAssetIds":[image["id"]],"count":2,"width":16,"height":16,"seed":99,"mossImage":{"max_sequence_length":2,"training_shift":2.5},"mossImageAdvanced":advanced});
    let call = client.call_tool(
        CallToolRequestParams::new("generate_image")
            .with_arguments(args.as_object().unwrap().clone()),
    );
    let observe = async {
        for _ in 0..100 {
            if let Some(job) = state
                .jobs_store
                .list_jobs(Some(project_id), None, 100)
                .unwrap()
                .into_iter()
                .find(|job| job.status.as_str() == "queued")
            {
                state.jobs_store.cancel_job(&job.id).unwrap();
                return job.payload;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        panic!("MCP advanced request never reached real REST enqueue")
    };
    let (result, payload) = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        tokio::join!(call, observe)
    })
    .await
    .unwrap();
    assert_eq!(payload["count"], 2);
    assert_eq!(payload["seed"], Value::Null);
    assert_eq!(
        payload["advanced"]["mossImageAdvanced"],
        stored.payload["advanced"]["mossImageAdvanced"]
    );
    assert_eq!(
        result.unwrap().is_error,
        Some(true),
        "CPU fixture cancels after enqueue; no native worker runs"
    );
    let _ = client.cancel().await;
    server.abort();
    let _ = server.await;
}

// Exercise the shared completed-progress writer: every output retains lineage consumed by
// commercial exports, including references removed after the worker decoded them.
async fn assert_moss_shared_asset_usage_policy(parent_removed_after_decode: bool) {
    use sceneworks_core::{contracts::JobType, jobs_store::CreateJob};
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
    let project = state
        .project_store
        .create_project("MOSS policy lineage")
        .unwrap();
    let root = std::path::Path::new(&project.path);
    let source = root.join("assets/images/source.png");
    std::fs::create_dir_all(source.parent().unwrap()).unwrap();
    image::RgbImage::from_pixel(16, 16, image::Rgb([73; 3]))
        .save(&source)
        .unwrap();
    let parent = state.project_store.persist_generated_asset(&project.id, "source-job", "source-set", &json!({
        "assetId":"policy-parent", "displayName":"Policy-bearing reference", "type":"image", "createdAt":"2026-10-24T00:00:00Z",
        "mediaPath":"assets/images/source.png", "mimeType":"image/png",
        "extra":{"usagePolicy":{"modelId":"restricted-fixture", "commercialUse":{"verdict":"refused", "reason":"noncommercial fixture"}}}
    })).unwrap();
    let job = state.jobs_store.create_job(CreateJob {
        job_type: JobType::ImageEdit, project_id: Some(project.id.clone()), project_name: None,
        payload: json!({"model":"moss_image_sft", "mode":"edit_image", "prompt":"edit", "referenceAssetIds":[parent["id"]], "count":2, "width":16, "height":16}).as_object().unwrap().clone(),
        requested_gpu: "auto".into(), source_job_id: None, duplicate_of_job_id: None,
        attempts: 1, initial_status: None,
        memory_warning: None,
    }).unwrap();
    let claim = claim_job_as_worker(
        &app,
        &state,
        &job.id,
        "policy-publisher",
        &[
            "image_edit",
            "gpu",
            if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            },
        ],
    )
    .await;
    // The worker already owns decoded pixels when an input can disappear from the library.
    let decoded = image::open(&source).unwrap().to_rgb8();
    if parent_removed_after_decode {
        state
            .project_store
            .delete_asset(&project.id, "policy-parent")
            .unwrap();
        state
            .project_store
            .purge_asset(&project.id, "policy-parent", true)
            .unwrap();
        assert!(state
            .project_store
            .get_asset(&project.id, "policy-parent")
            .is_err());
    }
    let set = "genset_policy";
    let directory = root.join(format!("assets/images/{set}"));
    std::fs::create_dir_all(&directory).unwrap();
    let mut facts = Vec::new();
    for index in 0..2 {
        let relative = format!("assets/images/{set}/{index:04}.png");
        decoded.save(root.join(&relative)).unwrap();
        facts.push(json!({"assetId":format!("policy-output-{index}"), "displayName":"MOSS edit", "type":"image", "createdAt":"2026-10-24T00:00:00Z", "mimeType":"image/png", "mediaPath":relative, "parents":[parent["id"]], "model":"moss_image_sft", "mode":"edit_image", "seed":index, "width":16, "height":16}));
    }
    let completion = with_attempt_claim(
        json!({"status":"completed", "stage":"completed", "progress":1, "message":"Done", "workerId":"policy-publisher", "result":{"generationSetId":set, "expectedCount":2, "generationSet":{"id":set, "model":"moss_image_sft", "mode":"edit_image", "count":2}, "assetWrites":facts}}),
        &claim,
    );
    let (status, response) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{}/progress", job.id),
        completion.clone(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let saved = state.jobs_store.get_job(&job.id).unwrap();
    assert!(state
        .jobs_store
        .pending_terminal_progress_side_effects(
            &job.id,
            saved.worker_id.as_deref(),
            saved.status.clone()
        )
        .unwrap()
        .is_none());
    assert_eq!(saved.result["assets"].as_array().unwrap().len(), 2);
    assert_eq!(saved.result["assetIds"].as_array().unwrap().len(), 2);
    assert!(!saved.result.contains_key("assetWrites"));
    let expected = if parent_removed_after_decode {
        json!({"assetId":"policy-parent", "policy":null, "unresolved":"not_found"})
    } else {
        json!({"assetId":"policy-parent", "policy":parent["extra"]["usagePolicy"]})
    };
    for index in 0..2 {
        let id = format!("policy-output-{index}");
        let asset = state.project_store.get_asset(&project.id, &id).unwrap();
        assert_eq!(
            asset["extra"]["usagePolicies"],
            json!([expected]),
            "{asset}"
        );
        assert_eq!(asset["lineage"]["jobId"], job.id);
        assert!(asset["extra"].get("mossPublication").is_none());
        let (status, mut timeline) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/projects/{}/timelines", project.id),
            json!({"name":"Policy export", "aspectRatio":"16:9", "fps":30}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{timeline}");
        let timeline_id = timeline["id"].as_str().unwrap().to_owned();
        let track_id = timeline["tracks"][0]["id"].clone();
        timeline["tracks"][0]["items"] = json!([{"id":"image-item", "trackId":track_id, "assetId":id, "type":"image", "displayName":"MOSS", "sourceIn":0, "sourceOut":1, "timelineStart":0, "timelineEnd":1, "speed":1, "fit":"fit"}]);
        let route = format!("/api/v1/projects/{}/timelines/{timeline_id}", project.id);
        let (status, response) =
            request(app.clone(), "PUT", &route, json!({"timeline":timeline})).await;
        assert_eq!(status, StatusCode::OK, "{response}");
        let (status, response) = request(
            app.clone(),
            "POST",
            &format!("{route}/exports"),
            json!({"commercialUse":true}),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{response}");
        assert_eq!(
            response["code"],
            if parent_removed_after_decode {
                "commercial_use_lineage_unknown"
            } else {
                "commercial_use_refused"
            }
        );
    }
    // Repeated completion keeps the same shared asset batch and policies.
    let (status, response) = request(
        app,
        "POST",
        &format!("/api/v1/jobs/{}/progress", job.id),
        completion,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(
        state.jobs_store.get_job(&job.id).unwrap().result,
        saved.result
    );
}

#[tokio::test]
async fn moss_shared_assets_inherit_parent_policies_and_refuse_commercial_export() {
    assert_moss_shared_asset_usage_policy(false).await;
}

#[tokio::test]
async fn moss_shared_assets_record_deleted_decoded_parent_and_refuse_commercial_export() {
    assert_moss_shared_asset_usage_policy(true).await;
}

// CI_IMPACT: one uploaded-photo routing check in the existing API suite; CPU/file I/O only.
// Shares the exact request/photo with UI and worker boundary tests; no weights or inference.
#[tokio::test]
async fn water_bottle_edit_survives_api_enqueue_and_candle_claim_with_its_reference() {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    super::yue2_catalog::seed_snapshot(
        &temp,
        &json!({"repo":"chinoll/Moss-Image-Edit","revision":"3be9c40037e1b89b17aa85ff6f8ee805872aa558","files":["adapter_config.json","adapter_model.safetensors"]}),
    );
    let mut settings = test_settings(&temp);
    settings.candle_required = true; // Exercise Windows routing on every test host.
    let (app, state) = create_app_with_state(settings).unwrap();
    let (status, project) =
        crate::tests::support::create_project(app.clone(), &"Bottle edit").await;
    assert_eq!(status, StatusCode::CREATED, "{project}");
    let photo = include_bytes!("../../../../tests/fixtures/images/water-bottle.png");
    let (status, asset) = request_multipart_upload(
        app.clone(),
        &format!(
            "/api/v1/projects/{}/assets",
            project["id"].as_str().unwrap()
        ),
        "water-bottle.png",
        "image/png",
        photo,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{asset}");
    let mut body: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/water-bottle-edit-request.json"
    ))
    .unwrap();
    body["projectId"] = project["id"].clone();
    body["referenceAssetIds"] = json!([asset["id"]]);
    let (status, job) = request(app.clone(), "POST", "/api/v1/image/jobs", body.clone()).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "image_edit");
    claim_job_as_worker_on_route(
        &app,
        job["id"].as_str().unwrap(),
        "bottle-recorder",
        &["gpu", "image_edit", "candle"],
        TestPortableRoute::CandleLinux,
    )
    .await;
    let claimed = state
        .jobs_store
        .get_job(job["id"].as_str().unwrap())
        .unwrap();
    for key in [
        "model",
        "mode",
        "prompt",
        "width",
        "height",
        "count",
        "seed",
        "referenceAssetIds",
    ] {
        assert_eq!(claimed.payload[key], body[key], "API/claim changed {key}");
    }
    let expected_options =
        sceneworks_core::moss_image::options(body["advanced"].as_object().unwrap()).unwrap();
    let actual_options =
        sceneworks_core::moss_image::options(claimed.payload["advanced"].as_object().unwrap())
            .unwrap();
    assert_eq!(
        serde_json::to_value(actual_options).unwrap(),
        serde_json::to_value(expected_options).unwrap()
    );
    for key in ["steps", "guidanceScale", "schedulerShift", "mossImageEdit"] {
        assert_eq!(
            claimed.payload["advanced"][key], body["advanced"][key],
            "API/claim changed advanced.{key}"
        );
    }
    assert!(claimed.payload["modelManifestEntry"]["downloads"]
        .as_array()
        .unwrap()
        .iter()
        .any(|entry| entry["repo"] == "chinoll/Moss-Image-Edit"));
    let (status, _, stored_photo) = request_raw(
        app.clone(),
        "GET",
        &format!(
            "/api/v1/projects/{}/files/{}",
            project["id"].as_str().unwrap(),
            asset["file"]["path"].as_str().unwrap()
        ),
        Body::empty(),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(stored_photo, photo.as_slice());
    body["referenceAssetIds"] = json!([]);
    let (status, refused) = request(app, "POST", "/api/v1/image/jobs", body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
}

async fn moss_consumer_reference_assets(app: axum::Router, project: &str) -> Vec<String> {
    let mut ids = Vec::new();
    for (index, (width, height, pixel)) in [(48, 16, 73), (16, 48, 127), (32, 32, 211)]
        .into_iter()
        .enumerate()
    {
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            width,
            height,
            image::Rgb([pixel; 3]),
        ))
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
        let (status, asset) = request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{project}/assets"),
            &format!("slot-{index}.png"),
            "image/png",
            png.get_ref(),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{asset}");
        ids.push(asset["id"].as_str().unwrap().to_owned());
    }
    ids
}

#[tokio::test]
async fn moss_consumer_typed_replay_preserves_mixed_aspect_duplicate_slots_and_refuses_bad_later_slots(
) {
    let _hf = isolate_hf_cache();
    for candle_required in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        setup(&temp);
        super::yue2_catalog::seed_snapshot(
            &temp,
            &json!({"repo":"chinoll/Moss-Image-Edit","revision":"3be9c40037e1b89b17aa85ff6f8ee805872aa558","files":["adapter_config.json","adapter_model.safetensors"]}),
        );
        let mut settings = test_settings(&temp);
        settings.candle_required = candle_required;
        let (app, state) = create_app_with_state(settings).unwrap();
        let (_, project) =
            crate::tests::support::create_project(app.clone(), &"MOSS semantic slots").await;
        let project_id = project["id"].as_str().unwrap();
        let ids = moss_consumer_reference_assets(app.clone(), project_id).await;
        let (_, foreign_project) =
            crate::tests::support::create_project(app.clone(), &"Other project").await;
        let foreign =
            moss_consumer_reference_assets(app.clone(), foreign_project["id"].as_str().unwrap())
                .await;
        let slots = [&ids[0], &ids[1], &ids[0], &ids[2]];
        for model in ["moss_image_base", "moss_image_sft"] {
            for count in 1..=4 {
                for use_kv_cache in [false, true] {
                    let references = &slots[..count];
                    let body = json!({"projectId":project_id,"model":model,"mode":"edit_image","prompt":"make image 1 blue 日本語","negativePrompt":"blur",
                        "referenceAssetIds":references,"sourceAssetId":references[0],"referenceAssetId":references[0],
                        "advanced":{"mossImageEdit":{"reference_max_edge":32,"use_kv_cache":use_kv_cache},"mossImageEditExecutionReport":{"forged":true}}});
                    let (status, job) =
                        request(app.clone(), "POST", "/api/v1/image/jobs", body).await;
                    assert_eq!(status, StatusCode::CREATED, "{model} {count}: {job}");
                    assert_eq!(job["payload"]["referenceAssetIds"], json!(references));
                    assert_eq!(
                        job["payload"]["advanced"]["mossImageEdit"]["use_kv_cache"],
                        use_kv_cache
                    );
                    assert!(job["payload"]["advanced"]
                        .get("mossImageEditExecutionReport")
                        .is_none());
                    let (status, stored) = request(
                        app.clone(),
                        "GET",
                        &format!("/api/v1/jobs/{}", job["id"].as_str().unwrap()),
                        Value::Null,
                    )
                    .await;
                    assert_eq!(status, StatusCode::OK, "{stored}");
                    assert_eq!(stored["payload"]["referenceAssetIds"], json!(references));
                    for action in ["duplicate", "retry"] {
                        let route =
                            format!("/api/v1/jobs/{}/{action}", job["id"].as_str().unwrap());
                        let (status, replay) =
                            request(app.clone(), "POST", &route, json!({"payloadChanges":{}}))
                                .await;
                        assert_eq!(status, StatusCode::CREATED, "{replay}");
                        assert_eq!(replay["payload"]["referenceAssetIds"], json!(references));
                        let reversed = references.iter().rev().collect::<Vec<_>>();
                        let (status, replay) = request(app.clone(), "POST", &route,
                            json!({"payloadChanges":{"referenceAssetIds":reversed,"sourceAssetId":reversed[0],"referenceAssetId":reversed[0]}})).await;
                        assert_eq!(status, StatusCode::CREATED, "{replay}");
                        assert_eq!(replay["payload"]["referenceAssetIds"], json!(reversed));
                        let before = state
                            .jobs_store
                            .list_jobs(Some(project_id), None, 500)
                            .unwrap()
                            .len();
                        let (status, error) = request(app.clone(), "POST", &route,
                            json!({"payloadChanges":{"referenceAssetIds":[ids[0],ids[0],ids[0],ids[0],ids[0]]}})).await;
                        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
                        assert_eq!(
                            state
                                .jobs_store
                                .list_jobs(Some(project_id), None, 500)
                                .unwrap()
                                .len(),
                            before
                        );
                    }
                }
            }
            for (references, expected_status) in [
                (json!([]), StatusCode::BAD_REQUEST),
                (
                    json!([ids[0], ids[0], ids[0], ids[0], ids[0]]),
                    StatusCode::BAD_REQUEST,
                ),
                (json!([ids[0], null]), StatusCode::BAD_REQUEST),
                (json!([ids[0], 42]), StatusCode::BAD_REQUEST),
                (json!([ids[0], " bad"]), StatusCode::BAD_REQUEST),
                (
                    json!([ids[0], ids[1], "missing-reference"]),
                    StatusCode::BAD_REQUEST,
                ),
                (json!([ids[0], ids[1], foreign[0]]), StatusCode::BAD_REQUEST),
            ] {
                let before = state
                    .jobs_store
                    .list_jobs(Some(project_id), None, 500)
                    .unwrap()
                    .len();
                let (status, error) = request(app.clone(), "POST", "/api/v1/image/jobs",
                    json!({"projectId":project_id,"model":model,"mode":"edit_image","prompt":"edit","referenceAssetIds":references})).await;
                assert_eq!(status, expected_status, "{references}: {error}");
                if references
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|value| !value.is_string())
                {
                    assert_eq!(error["code"], "invalid_generation_option");
                    assert_eq!(error["field"], "referenceAssetIds");
                    assert_eq!(
                        error["context"],
                        json!({"kind":"image","model":model,"mode":"edit_image","field":"referenceAssetIds"})
                    );
                }
                assert_eq!(
                    state
                        .jobs_store
                        .list_jobs(Some(project_id), None, 500)
                        .unwrap()
                        .len(),
                    before
                );
            }
            // Generic image creation remains forbidden; it must not bypass the typed validator.
            let (status, error) = request(app.clone(), "POST", "/api/v1/jobs",
                json!({"type":"image_edit","requestedGpu":"auto","projectId":project_id,
                    "payload":{"model":model,"mode":"edit_image","prompt":"edit","referenceAssetIds":slots}})).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            assert!(
                error.to_string().contains("must be created via POST"),
                "{error}"
            );
        }
    }
}

// Adapted from the accepted Studio56 MCP/real-REST fixture, restricted to existing55
// reference transport. No advanced56 API, workflow/history implementation or worker is imported.
#[tokio::test]
async fn moss_consumer_mcp_to_real_api_persists_ordered_slots_without_rendering() {
    use rmcp::model::CallToolRequestParams;
    use rmcp::transport::{
        streamable_http_client::StreamableHttpClientTransportConfig, StreamableHttpClientTransport,
    };
    use rmcp::ServiceExt;
    let _hf = isolate_hf_cache();
    for candle_required in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        setup(&temp);
        super::yue2_catalog::seed_snapshot(
            &temp,
            &json!({"repo":"chinoll/Moss-Image-Edit","revision":"3be9c40037e1b89b17aa85ff6f8ee805872aa558","files":["adapter_config.json","adapter_model.safetensors"]}),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mut settings = test_settings(&temp);
        settings.trust_loopback = true;
        settings.candle_required = candle_required;
        settings.mcp_api_url = format!("http://{addr}");
        let (app, state) = create_app_with_state(settings).unwrap();
        let (_, project) =
            crate::tests::support::create_project(app.clone(), &"MOSS MCP slots").await;
        let project_id = project["id"].as_str().unwrap();
        let ids = moss_consumer_reference_assets(app.clone(), project_id).await;
        let slots = [
            ids[0].clone(),
            ids[1].clone(),
            ids[0].clone(),
            ids[2].clone(),
        ];
        let server = tokio::spawn(async move {
            axum::serve(
                listener,
                app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
            )
            .await
            .unwrap();
        });
        let client = rmcp::model::ClientConfig::default()
            .serve(StreamableHttpClientTransport::from_config(
                StreamableHttpClientTransportConfig::with_uri(format!("http://{addr}/mcp")),
            ))
            .await
            .unwrap();
        for model in ["moss_image_base", "moss_image_sft"] {
            for count in 1..=4 {
                for reverse in [false, true] {
                    let mut references = slots[..count].to_vec();
                    if reverse {
                        references.reverse();
                    }
                    let prompt = format!("{model} {count} {reverse}: make image 1 blue 日本語");
                    let args = json!({"projectId":project_id,"mode":"edit_image","model":model,"prompt":prompt,"negativePrompt":"blur",
                        "referenceAssetIds":references,"sourceAssetId":references[0],"referenceAssetId":references[0],"seed":0});
                    let call = client.call_tool(
                        CallToolRequestParams::new("generate_image")
                            .with_arguments(args.as_object().unwrap().clone()),
                    );
                    let observe = async {
                        for _ in 0..100 {
                            let jobs = state
                                .jobs_store
                                .list_jobs(Some(project_id), None, 500)
                                .unwrap();
                            if let Some(job) = jobs.iter().find(|job| {
                                job.payload.get("prompt").and_then(Value::as_str)
                                    == Some(prompt.as_str())
                                    && job.status.as_str() != "canceled"
                            }) {
                                let payload = job.payload.clone();
                                state.jobs_store.cancel_job(&job.id).unwrap();
                                return Some(payload);
                            }
                            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                        }
                        None
                    };
                    let (result, payload) =
                        tokio::time::timeout(std::time::Duration::from_secs(10), async {
                            tokio::join!(call, observe)
                        })
                        .await
                        .unwrap();
                    let payload = payload.unwrap_or_else(|| {
                        panic!("real MCP must persist ordered slots: {result:?}")
                    });
                    assert_eq!(payload["referenceAssetIds"], json!(references));
                    assert_eq!(payload["prompt"], prompt);
                    assert_eq!(payload["negativePrompt"], "blur");
                    assert_eq!(payload["count"], 1);
                    assert_eq!(payload["seed"], 0);
                    assert_eq!(
                        payload["advanced"]["mossImageEdit"],
                        json!({"reference_max_edge":512,"use_kv_cache":true})
                    );
                    assert_eq!(
                        result.unwrap().is_error,
                        Some(true),
                        "owned test cancels after enqueue; no native render"
                    );
                }
            }
            for references in [
                json!([]),
                json!([ids[0], ids[0], ids[0], ids[0], ids[0]]),
                json!([ids[0], ids[1], "missing-reference"]),
            ] {
                let before = state
                    .jobs_store
                    .list_jobs(Some(project_id), None, 500)
                    .unwrap()
                    .len();
                let args = json!({"projectId":project_id,"mode":"edit_image","model":model,"prompt":"refuse","referenceAssetIds":references});
                let result = tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    client.call_tool(
                        CallToolRequestParams::new("generate_image")
                            .with_arguments(args.as_object().unwrap().clone()),
                    ),
                )
                .await
                .unwrap();
                assert!(match result {
                    Err(_) => true,
                    Ok(ref value) => value.is_error == Some(true),
                });
                assert_eq!(
                    state
                        .jobs_store
                        .list_jobs(Some(project_id), None, 500)
                        .unwrap()
                        .len(),
                    before
                );
            }
        }
        let _ = client.cancel().await;
        server.abort();
        let _ = server.await;
    }
}

// CI_IMPACT: two literal 16x16 PNGs and real API/store transitions only; no model or device.
#[tokio::test]
async fn terminal_image_side_effect_failure_preserves_published_assets_until_idempotent_recovery() {
    use sceneworks_core::{contracts::JobType, jobs_store::CreateJob};
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
    let project = state
        .project_store
        .create_project("Published terminal assets")
        .unwrap();
    let relative = "assets/images/terminal-output.png";
    let media = std::path::Path::new(&project.path).join(relative);
    std::fs::create_dir_all(media.parent().unwrap()).unwrap();
    image::RgbImage::from_pixel(16, 16, image::Rgb([31; 3]))
        .save(&media)
        .unwrap();
    let original_pixels = std::fs::read(&media).unwrap();
    let second_relative = "assets/images/terminal-output-2.png";
    let second_media = std::path::Path::new(&project.path).join(second_relative);
    image::RgbImage::from_pixel(16, 16, image::Rgb([63; 3]))
        .save(&second_media)
        .unwrap();
    let second_pixels = std::fs::read(&second_media).unwrap();
    let job = state
        .jobs_store
        .create_job(CreateJob {
            job_type: JobType::ImageGenerate,
            project_id: Some(project.id.clone()),
            project_name: None,
            payload:
                json!({"model":"moss_image_sft","prompt":"literal","count":2,"width":16,"height":16})
                    .as_object()
                    .unwrap()
                    .clone(),
            requested_gpu: "auto".into(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .unwrap();
    let claim = claim_job_as_worker(
        &app,
        &state,
        &job.id,
        "terminal-publisher",
        &[
            "image_generate",
            "gpu",
            if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            },
        ],
    )
    .await;
    let first_result = json!({"generationSetId":"genset_terminal", "expectedCount":2,
        "generationSet":{"id":"genset_terminal","model":"moss_image_sft","mode":"text_to_image","count":2},
        "assetWrites":[{"assetId":"published-output","displayName":"Literal image","type":"image",
            "createdAt":"2026-10-28T00:00:00Z","mimeType":"image/png","mediaPath":relative,"width":16,"height":16,
            "rawAdapterSettings":{"literalProviderWitness":"retained"}}]});
    let mut result = first_result.clone();
    result["assetWrites"].as_array_mut().unwrap().push(json!({
        "assetId":"published-output-2","displayName":"Second literal image","type":"image",
        "createdAt":"2026-10-28T00:00:00Z","mimeType":"image/png","mediaPath":second_relative,"width":16,"height":16
    }));
    let progress = |status: &str| {
        with_attempt_claim(
            json!({"status":status,"stage":if status=="completed"{"completed"}else{"generating"},"progress":1,
            "message":"Literal output published","workerId":"terminal-publisher","result":if status=="running"{&first_result}else{&result}}),
            &claim,
        )
    };
    let endpoint = format!("/api/v1/jobs/{}/progress", job.id);
    // SW-7059 (§4.4): generation-lane jobs NEVER persist or expose `assets`/`assetIds`
    // during `Running`; outputs publish only on authoritative terminal `Completed` acceptance.
    let (status, running) = request(app.clone(), "POST", &endpoint, progress("running")).await;
    assert_eq!(status, StatusCode::OK, "{running}");
    assert!(
        running["result"].get("assets").is_none(),
        "running generation progress must not eagerly persist assets: {running}"
    );
    assert!(
        running["result"].get("assetIds").is_none(),
        "running generation progress must not eagerly expose assetIds: {running}"
    );
    let mut completion_events = state.events.subscribe();
    *state.test_hooks.progress_side_effects_fail_once.lock() = true;
    let (status, failed) = request(app.clone(), "POST", &endpoint, progress("completed")).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{failed}");
    let premature = drain_event_names(&mut completion_events).await;
    assert!(
        !premature.iter().any(|name| name == "job.updated"),
        "generation completion must not emit premature job.updated before promotion/indexing: {premature:?}"
    );
    let (status, pending) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{}", job.id),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // SW-7481: while the terminal tail is pending, a poller sees the job still saving, the same
    // as the deferred SSE completion event; the accepted result is already stored.
    assert_eq!(pending["status"], "running");
    assert_eq!(pending["stage"], "saving");
    assert_eq!(pending["completedAt"], Value::Null);
    assert_eq!(
        pending["result"]["assetWrites"].as_array().unwrap().len(),
        2
    );
    let saved = state.jobs_store.get_job(&job.id).unwrap();
    assert!(state
        .jobs_store
        .pending_terminal_progress_side_effects(&job.id, saved.worker_id.as_deref(), saved.status)
        .unwrap()
        .is_some());
    assert_eq!(
        crate::jobs::recover_pending_terminal_progress_side_effects_once(&state)
            .await
            .unwrap(),
        1
    );
    let recovered_events = drain_event_names(&mut completion_events).await;
    assert_eq!(
        recovered_events
            .iter()
            .filter(|name| name.as_str() == "job.updated")
            .count(),
        1,
        "recovery must emit exactly one terminal job.updated after indexing: {recovered_events:?}"
    );
    let (status, retry) = request(app.clone(), "POST", &endpoint, progress("completed")).await;
    assert_eq!(status, StatusCode::OK, "{retry}");
    let recovered_assets = retry["result"]["assets"].as_array().unwrap();
    assert_eq!(recovered_assets.len(), 2);
    assert_eq!(
        recovered_assets[0]["recipe"]["rawAdapterSettings"]["literalProviderWitness"],
        "retained"
    );
    assert_eq!(
        retry["result"]["assetIds"],
        json!(["published-output", "published-output-2"])
    );
    let (status, recovered) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{}", job.id),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(recovered["status"], "completed", "{recovered}");
    let (status, repeated) = request(app.clone(), "POST", &endpoint, progress("completed")).await;
    assert_eq!(status, StatusCode::OK, "{repeated}");
    assert_eq!(repeated["result"]["assets"], retry["result"]["assets"]);
    assert_eq!(repeated["result"]["assetIds"], retry["result"]["assetIds"]);
    assert!(retry["result"].get("assetWrites").is_none());
    let duplicate_events = drain_event_names(&mut completion_events).await;
    assert!(
        !duplicate_events.iter().any(|name| name == "job.updated"),
        "idempotent redelivery must not emit duplicate terminal job.updated: {duplicate_events:?}"
    );
    let saved = state.jobs_store.get_job(&job.id).unwrap();
    assert!(state
        .jobs_store
        .pending_terminal_progress_side_effects(&job.id, saved.worker_id.as_deref(), saved.status)
        .unwrap()
        .is_none());
    assert_eq!(std::fs::read(&media).unwrap(), original_pixels);
    assert_eq!(std::fs::read(&second_media).unwrap(), second_pixels);
}

/// A Candle worker that holds the exact bytes of a compiled checkpoint's one layer.
fn register_plan_fixture_worker(
    state: &crate::AppState,
    model_id: &str,
    weights: &std::path::Path,
) {
    use sceneworks_core::contracts::WorkerCapability;
    use sceneworks_core::model_artifacts::portable_binding::{
        portable_file_ledger_sha256, PortableArtifactFile, PortableSourceClaim,
        PortableSourceProvenance,
    };
    let bytes = std::fs::read(weights).unwrap();
    let files = vec![PortableArtifactFile {
        relative_path: "artifact".into(),
        size_bytes: bytes.len() as u64,
        sha256: format!("sha256:{}", sceneworks_core::hashing::sha256_bytes(&bytes)),
    }];
    let source_id = sceneworks_core::portable_sources::registered_digest_claim_id(
        "model-bytes",
        model_id,
        None,
        &portable_file_ledger_sha256(&files).unwrap(),
    )
    .unwrap();
    let claim =
        PortableSourceClaim::new(source_id, PortableSourceProvenance::OperatorOverride, files)
            .unwrap();
    state
        .jobs_store
        .register_worker_with_portable_sources(
            sceneworks_core::jobs_store::RegisterWorker {
                worker_id: "moss-import-worker".into(),
                gpu_id: "cuda:0".into(),
                gpu_name: None,
                capabilities: vec![
                    WorkerCapability::Gpu,
                    WorkerCapability::ImageGenerate,
                    WorkerCapability::Unknown("candle".into()),
                ],
                loaded_models: vec![],
                utilization: None,
            },
            Some("linux"),
            Some(&[claim]),
        )
        .unwrap();
}

/// An imported fine-tune keeps its own id. Its enhanced request is judged as the base it is bound
/// to, needs the same optional head, and queues with that head bound to its own entry.
#[tokio::test]
async fn an_import_enqueues_an_enhanced_job_with_its_bases_enhancer_head() {
    let _hf = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    setup(&temp);
    let settings = {
        let mut settings = test_settings(&temp);
        settings.candle_required = true;
        settings
    };
    // A real import renders through its compiled plan, so link and compile a small checkpoint with
    // the native MOSS transformer's signature.
    let weights = temp.path().join("library/serenity.safetensors");
    std::fs::create_dir_all(weights.parent().unwrap()).unwrap();
    std::fs::write(
        &weights,
        test_safetensors_bytes_with_typed_keys(
            &[
                "video_embedder.weight",
                "shared_block_modulation.weight",
                "layers.0.proj.qkv.weight",
                "final_linear_video.weight",
                "text_embedder.proj.weight",
            ]
            .map(|key| (key, "BF16")),
        ),
    )
    .unwrap();
    let mut import = json!({
        "id":"serenity","name":"Serenity","type":"image","family":"moss-image",
        "baseModel":"moss_image_base","policyModel":"moss_image_base",
        "importSourceShape":"transformer_file","importQuantFormat":"bf16",
        "capabilities":["text_to_image"],"downloads":[]
    });
    let store =
        sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(&settings.data_dir);
    let root = store.approve_root(weights.parent().unwrap()).unwrap();
    let compiled = store
        .compile_linked_with_context(
            &root.root_id,
            "serenity.safetensors",
            sceneworks_core::model_artifacts::provenance::import_declaration_context(
                import.as_object().unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    import["importPlan"] = json!({"checkpointId":compiled.checkpoint_id,
        "planId":compiled.plan.plan_id,
        "semanticDigest":compiled.record.plan.semantic_digest});
    std::fs::write(
        temp.path().join("config/manifests/user.models.jsonc"),
        json!({"schemaVersion":1,"models":[import]}).to_string(),
    )
    .unwrap();
    let (app, state) = create_app_with_state(settings).unwrap();
    register_plan_fixture_worker(&state, "serenity", &weights);
    let (_, project) = crate::tests::support::create_project(app.clone(), &"MOSS").await;
    let enqueue = |advanced: Value| {
        request(
            app.clone(),
            "POST",
            "/api/v1/image/jobs",
            json!({"projectId":project["id"],"model":"serenity","prompt":"a fox","advanced":advanced}),
        )
    };
    let bound_head = |job: &Value| {
        job["payload"]["modelManifestEntry"]["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .any(|row| row["componentId"] == "moss-prompt-enhancer-head")
    };
    let enhanced = json!({"enhancePrompt":true,"enhanceTemperature":0.9,"enhanceMaxTokens":32768,
        "mossImage":{"prompt_enhancer":{"top_k":10}}});

    let (status, catalog) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{catalog}");
    let entry = catalog
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == "serenity")
        .expect("the import is listed");
    assert_eq!(entry["ui"]["promptEnhance"], true, "{entry}");

    let (status, body) = enqueue(json!({"enhancePrompt":true,"enhanceMaxTokens":32769})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.to_string().contains("between 1 and 32768"), "{body}");

    let (status, body) = enqueue(enhanced.clone()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body.to_string()
            .contains("serenity/conditional-components/moss_prompt_enhancer/download"),
        "{body}"
    );
    let (status, plain) = enqueue(json!({})).await;
    assert_eq!(status, StatusCode::CREATED, "{plain}");
    assert!(!bound_head(&plain), "{plain}");

    let base = sceneworks_core::builtin_manifests::builtin_model_entry("moss_image_base")
        .expect("moss_image_base is registered");
    let head = base["conditionalComponents"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["componentId"] == "moss-prompt-enhancer-head")
        .expect("the base declares the enhancer head");
    super::yue2_catalog::seed_snapshot(&temp, head);
    // Bound whenever installed, so the toggle never changes the load identity.
    let (status, plain) = enqueue(json!({})).await;
    assert_eq!(status, StatusCode::CREATED, "{plain}");
    assert!(bound_head(&plain), "{plain}");
    // A CPU-only API build refuses in-job enhancement for every MOSS model.
    #[cfg(not(any(target_os = "macos", feature = "backend-candle")))]
    {
        let (status, body) = enqueue(enhanced).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(body.to_string().contains("native MLX or Candle"), "{body}");
    }
    #[cfg(any(target_os = "macos", feature = "backend-candle"))]
    {
        let (status, job) = enqueue(enhanced).await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        assert!(bound_head(&job), "{job}");
        let payload = &job["payload"];
        assert_eq!(payload["model"], "serenity");
        assert_eq!(payload["advanced"]["enhancePrompt"], true);
        assert_eq!(payload["advanced"]["enhanceMaxTokens"], 32768);
        assert_eq!(
            payload["advanced"]["mossImage"]["prompt_enhancer"]["top_k"],
            10
        );
        let route = format!("/api/v1/jobs/{}/duplicate", job["id"].as_str().unwrap());
        let (status, replay) =
            request(app.clone(), "POST", &route, json!({"payloadChanges":{}})).await;
        assert_eq!(status, StatusCode::CREATED, "{replay}");
        assert!(bound_head(&replay), "{replay}");
    }
}
