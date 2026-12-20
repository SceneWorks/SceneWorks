//! rust-api training tests (split from tests.rs, sc-11217 F-030).
use super::support::*;

#[tokio::test]
async fn training_continuation_creates_independent_linked_outputs_and_keeps_source_unchanged() {
    let _env = isolate_hf_cache();
    let temporary = tempfile::tempdir().unwrap();
    let settings = test_settings(&temporary);
    let (app, state) = create_app_with_state(settings.clone()).unwrap();
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Continue training",
        request,
    )
    .await;
    let project_id = project["id"].as_str().unwrap();
    let (id, directory, adapter) =
        submit_real_training_job(app.clone(), project_id, &settings.data_dir).await;
    let payload = private_training_payload(&settings.data_dir, &id);
    let steps = payload["plan"]["config"]["steps"].as_u64().unwrap();
    let path = format!("/api/v1/training/jobs/{id}/continue");
    let (status, _) = request(app.clone(), "POST", &path, json!({"additionalSteps":1000})).await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "queued runs cannot be continued"
    );
    let claim = claim_training_job(&app, &id).await;
    std::fs::create_dir_all(&directory).unwrap();
    write_test_safetensors(&adapter);
    let (status, completed) = request(app.clone(), "POST", &format!("/api/v1/jobs/{id}/progress"), with_attempt_claim(json!({
        "status":"completed", "stage":"completed", "progress":1, "message":"Training completed.", "workerId":TEST_TRAINING_WORKER_ID,
        "result":{"outputPath":adapter.display().to_string()}
    }), &claim)).await;
    assert_eq!(status, StatusCode::OK, "{completed}");
    let (_, original_snapshot) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{id}"),
        Value::Null,
    )
    .await;
    for invalid in [
        json!({"additionalSteps":0}),
        json!({"additionalSteps":-1}),
        json!({"additionalSteps":1.5}),
        json!({"additionalSteps":4294967295u64}),
        json!({"additionalSteps":1,"outputDir":"elsewhere"}),
    ] {
        let (status, error) = request(app.clone(), "POST", &path, invalid).await;
        assert!(
            matches!(
                status,
                StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY
            ),
            "{error}"
        );
    }
    let (status, missing) =
        request(app.clone(), "POST", &path, json!({"additionalSteps":1000})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{missing}");
    assert!(
        missing.to_string().contains("no recovery checkpoint"),
        "{missing}"
    );
    let stem = adapter.file_stem().unwrap().to_str().unwrap();
    let checkpoint = directory.join(format!("{stem}-step{steps:06}.resume.safetensors"));
    let header = serde_json::to_vec(&json!({
        "__metadata__":{"format":"candle-gen-resume-v1","step":steps.to_string(),"update_idx":steps.to_string(),
            "training_config":format!("steps={steps};accum=1;scheduler=Cosine"),"request_fingerprint":"dataset-identity"},
        "factor.test":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}
    })).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(1.25f32.to_le_bytes());
    std::fs::write(&checkpoint, &bytes).unwrap();
    let adapter_before = std::fs::read(&adapter).unwrap();
    // A saved run remains discoverable and continuable after both queue clearing and retention.
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{id}/clear"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    state
        .jobs_store
        .purge_terminal_jobs_completed_before("2999-01-01T00:00:00Z")
        .unwrap();
    let (_, queue) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert!(queue.as_array().unwrap().is_empty(), "{queue}");
    let runs_path = format!("/api/v1/projects/{project_id}/training/runs?limit=1");
    let (status, history) = request(app.clone(), "GET", &runs_path, Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{history}");
    assert_eq!(history["jobs"][0]["id"], id);
    assert!(history["nextOffset"].is_null());
    assert!(
        history["jobs"][0]["payload"]["plan"]["output"]
            .get("outputDir")
            .is_none(),
        "private paths stay redacted"
    );
    let (_, other_project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Other training workspace",
        request,
    )
    .await;
    let (_, other_history) = request(
        app.clone(),
        "GET",
        &format!(
            "/api/v1/projects/{}/training/runs",
            other_project["id"].as_str().unwrap()
        ),
        Value::Null,
    )
    .await;
    assert!(other_history["jobs"].as_array().unwrap().is_empty());
    let (_, cleared_snapshot) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{id}"),
        Value::Null,
    )
    .await;
    assert_eq!(cleared_snapshot["payload"], original_snapshot["payload"]);
    assert_eq!(cleared_snapshot["result"], original_snapshot["result"]);
    assert_eq!(private_training_payload(&settings.data_dir, &id), payload);
    let original_snapshot = cleared_snapshot;
    let manifest = directory.parent().unwrap().join("manifest.jsonc");
    let manifest_before = std::fs::read(&manifest).unwrap();
    let loras_path = format!("/api/v1/loras?projectId={project_id}");
    let (_, original_loras) = request(app.clone(), "GET", &loras_path, Value::Null).await;
    let mut outputs = Vec::new();
    let mut continued_ids = Vec::new();
    // Siblings may be queued concurrently: each has its own independent state.
    for additional in [1000, 2000] {
        let (status, continued) = request(
            app.clone(),
            "POST",
            &path,
            json!({"additionalSteps":additional}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{continued}");
        assert_eq!(continued["sourceJobId"], id);
        assert_eq!(continued["status"], "queued");
        assert_ne!(continued["id"], id);
        let new_id = continued["id"].as_str().unwrap();
        let next = private_training_payload(&settings.data_dir, new_id);
        assert_eq!(next["plan"]["config"]["steps"], steps + additional);
        assert_eq!(next["plan"]["config"]["advanced"]["resume"], true);
        assert_eq!(next["continuation"]["sourceJobId"], id);
        assert_eq!(next["continuation"]["initialStep"], steps);
        assert_ne!(
            next["plan"]["output"]["loraId"],
            payload["plan"]["output"]["loraId"]
        );
        assert_eq!(next["manifestEntry"]["provenance"]["trainingJobId"], new_id);
        assert_eq!(next["plan"]["provenance"]["sourceJobId"], new_id);
        assert_eq!(next["plan"]["dataset"], payload["plan"]["dataset"]);
        let output =
            std::path::PathBuf::from(next["plan"]["output"]["outputDir"].as_str().unwrap());
        assert_ne!(output, directory);
        assert!(output.join(checkpoint.file_name().unwrap()).exists());
        assert!(!output.join(adapter.file_name().unwrap()).exists());
        outputs.push(output);
        continued_ids.push(new_id.to_owned());
    }
    assert_ne!(outputs[0], outputs[1]);
    assert_eq!(std::fs::read(&checkpoint).unwrap(), bytes);
    assert_eq!(std::fs::read(&adapter).unwrap(), adapter_before);
    assert_eq!(std::fs::read(&manifest).unwrap(), manifest_before);
    // Registering the continued export must add an adapter, preserving the parent's entry.
    let first = &continued_ids[0];
    let first_claim = claim_training_job(&app, first).await;
    let new_adapter = outputs[0].join(adapter.file_name().unwrap());
    write_test_safetensors(&new_adapter);
    let (status, finished) = request(app.clone(), "POST", &format!("/api/v1/jobs/{first}/progress"), with_attempt_claim(json!({
        "status":"completed", "stage":"completed", "progress":1, "message":"Continued LoRA saved.",
        "workerId":TEST_TRAINING_WORKER_ID, "result":{"outputPath":new_adapter.display().to_string()}
    }), &first_claim)).await;
    assert_eq!(status, StatusCode::OK, "{finished}");
    assert_eq!(finished["result"]["loraRegistered"], true, "{finished}");
    let (_, first_page) = request(app.clone(), "GET", &runs_path, Value::Null).await;
    assert_eq!(first_page["jobs"][0]["id"], first.as_str());
    assert_eq!(first_page["nextOffset"], 1);
    let (_, older_page) = request(
        app.clone(),
        "GET",
        &format!("{runs_path}&offset=1"),
        Value::Null,
    )
    .await;
    assert_eq!(older_page["jobs"][0]["id"], id);
    assert!(older_page["nextOffset"].is_null());
    let (_, loras_after) = request(app.clone(), "GET", &loras_path, Value::Null).await;
    for original_entry in original_loras.as_array().unwrap() {
        assert!(loras_after.as_array().unwrap().contains(original_entry));
    }
    assert_eq!(
        loras_after.as_array().unwrap().len(),
        original_loras.as_array().unwrap().len() + 1
    );
    assert_eq!(std::fs::read(&adapter).unwrap(), adapter_before);
    let (_, source_after) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{id}"),
        Value::Null,
    )
    .await;
    assert_eq!(source_after, original_snapshot);
    // Removing a saved run is scoped to its project, permanent, and leaves its files and LoRA.
    let other_remove = format!(
        "/api/v1/projects/{}/training/runs/{id}",
        other_project["id"].as_str().unwrap()
    );
    let (status, _) = request(app.clone(), "DELETE", &other_remove, Value::Null).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let remove = format!("/api/v1/projects/{project_id}/training/runs/{id}");
    let (status, body) = request(app.clone(), "DELETE", &remove, Value::Null).await;
    assert_eq!(status, StatusCode::NO_CONTENT, "{body}");
    let (status, _) = request(app.clone(), "DELETE", &remove, Value::Null).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let all_runs = format!("/api/v1/projects/{project_id}/training/runs");
    let (_, remaining) = request(app.clone(), "GET", &all_runs, Value::Null).await;
    let remaining = remaining["jobs"].as_array().unwrap();
    assert!(remaining.iter().all(|job| job["id"] != id), "{remaining:?}");
    assert!(remaining.iter().any(|job| job["id"] == first.as_str()));
    assert_eq!(std::fs::read(&adapter).unwrap(), adapter_before);
    assert_eq!(std::fs::read(&checkpoint).unwrap(), bytes);
    let (_, loras_removed) = request(app, "GET", &loras_path, Value::Null).await;
    assert_eq!(loras_removed, loras_after);
}

// Training endpoint fixtures use small staged snapshots; bind their exact local bytes as the
// test publisher metadata instead of querying the real multi-gigabyte model repositories.
fn create_app(
    settings: Settings,
) -> Result<axum::Router, sceneworks_core::jobs_store::JobsStoreError> {
    create_training_fixture_app(settings)
}

fn create_app_with_state(
    settings: Settings,
) -> Result<(axum::Router, crate::AppState), sceneworks_core::jobs_store::JobsStoreError> {
    create_training_fixture_app_with_state(settings)
}

/// Shape errors precede even dataset lookup, for both checkpoints/methods and dry/real submits.
/// No worker is dispatched and no model fixture is installed by this test.
#[tokio::test]
async fn moss_field_shapes_refuse_submission_before_queueing() {
    let temp_dir = tempfile::tempdir().unwrap();
    let app = create_app(test_settings(&temp_dir)).unwrap();
    let (status, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"MOSS shape checks",
        request,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{project}");
    let project_id = project["id"].as_str().unwrap();
    let targets = sceneworks_core::training::builtin_training_targets();
    for target in targets
        .targets
        .iter()
        .filter(|t| t.kernel == "moss_image_lora")
    {
        for network in ["lora", "lokr"] {
            for dry_run in [false, true] {
                for (field, invalid, remedy) in [
                    ("cacheLatents", json!("false"), "true or false"),
                    ("cacheTextEmbeddings", json!(0), "must be a boolean"),
                    ("loraTargetModules", json!([7]), "wrong JSON type"),
                    (
                        "modelOptions",
                        json!({"vae_posterior":"sample"}),
                        "posterior_mean_v1",
                    ),
                    ("decomposeFactor", json!(0), "-1 or a positive i32"),
                ] {
                    let mut config = serde_json::to_value(&target.defaults).unwrap();
                    config["advanced"]["networkType"] = json!(network);
                    config["advanced"][field] = invalid;
                    let (status, error) = request(
                        app.clone(),
                        "POST",
                        &format!("/api/v1/projects/{project_id}/training/jobs"),
                        json!({
                            "targetId":target.id, "datasetId":"ds_missing", "config":config,
                            "outputName":"Rejected before allocation", "dryRun":dry_run
                        }),
                    )
                    .await;
                    assert_eq!(status, StatusCode::BAD_REQUEST, "{field}: {error}");
                    assert_eq!(error["code"], "training_field_error", "{error}");
                    assert_eq!(error["context"]["field"], field, "{error}");
                    assert!(error.to_string().contains(remedy), "{error}");
                }
            }
        }
    }
    let (status, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{jobs}");
    assert!(jobs.as_array().unwrap().is_empty(), "{jobs}");
}

fn ltx_prepared_bundle_bytes(schema: &str) -> Vec<u8> {
    let mut header = serde_json::to_vec(&json!({
        "__metadata__": {
            "schemaVersion": schema,
            "videoShape": "[1,128,1,1,1]",
            "audioShape": "[1,8,1,16]",
            "fps": "25"
        },
        "video_latents": {
            "dtype": "F32",
            "shape": [1,128,1,1,1],
            "data_offsets": [0,512]
        },
        "audio_latents": {
            "dtype": "F32",
            "shape": [1,8,1,16],
            "data_offsets": [512,1024]
        }
    }))
    .unwrap();
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut bytes = Vec::with_capacity(8 + header.len() + 1024);
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&header);
    bytes.resize(bytes.len() + 1024, 0);
    bytes
}

fn ltx_workflow_options(name: &str) -> (Option<Value>, Option<Value>) {
    let generated = || json!({ "isGenerated": true, "conditions": [] });
    let frozen = || json!({ "isGenerated": false, "conditions": [] });
    let conditioned = |conditions: Value| json!({ "isGenerated": true, "conditions": conditions });
    match name {
        "i2v_lora" => (
            Some(conditioned(
                json!([{"type":"firstFrame","probability":0.5}]),
            )),
            Some(generated()),
        ),
        "t2v_lora" => (Some(generated()), Some(generated())),
        "v2a_lora" => (Some(frozen()), Some(generated())),
        "a2v_lora" => (Some(generated()), Some(frozen())),
        "t2a_lora" => (None, Some(generated())),
        "video_extend_lora" => (
            Some(conditioned(
                json!([{"type":"prefix","probability":1.0,"temporalBoundary":8}]),
            )),
            Some(generated()),
        ),
        "video_inpainting_lora" => (
            Some(conditioned(
                json!([{"type":"mask","probability":1.0,"tensorKey":"video_mask"}]),
            )),
            None,
        ),
        "video_outpainting_lora" => (
            Some(conditioned(
                json!([{"type":"spatialCrop","probability":1.0,"spatialRegion":[0,0,288,576]}]),
            )),
            None,
        ),
        "video_suffix_lora" => (
            Some(conditioned(
                json!([{"type":"suffix","probability":1.0,"temporalBoundary":8}]),
            )),
            Some(generated()),
        ),
        "audio_extend_lora" => (
            None,
            Some(conditioned(
                json!([{"type":"prefix","probability":1.0,"temporalBoundary":8}]),
            )),
        ),
        "audio_inpainting_lora" => (
            None,
            Some(conditioned(
                json!([{"type":"mask","probability":1.0,"tensorKey":"audio_mask"}]),
            )),
        ),
        "audio_suffix_lora" => (
            None,
            Some(conditioned(
                json!([{"type":"suffix","probability":1.0,"temporalBoundary":8}]),
            )),
        ),
        "av2av_ic_lora" => (
            Some(conditioned(
                json!([{"type":"reference","probability":1.0,"tensorKey":"video_reference"}]),
            )),
            Some(conditioned(
                json!([{"type":"reference","probability":1.0,"tensorKey":"audio_reference"}]),
            )),
        ),
        "v2v_ic_lora" => (
            Some(conditioned(json!([
                {"type":"reference","probability":1.0,"tensorKey":"video_reference"},
                {"type":"firstFrame","probability":0.2}
            ]))),
            None,
        ),
        "a2a_ic_lora" => (
            None,
            Some(conditioned(
                json!([{"type":"reference","probability":1.0,"tensorKey":"audio_reference"}]),
            )),
        ),
        _ => panic!("unknown workflow fixture {name}"),
    }
}

/// sc-24826 review, updated for sc-24827: the targets endpoint advertises adapter-noise support
/// per target. Both platform catalogs advertise weight and gradient noise only for trainers
/// that declare those techniques. The Ideogram BF16 trainer declares neither.
#[test]
fn platform_effective_training_catalog_advertises_adapter_noise_support() {
    for candle in [false, true] {
        let registry = crate::training::effective_training_targets_for_candle(candle);
        for target in &registry.targets {
            // The Iris-3B trainers declare no epic 2123 technique.
            let adapter = target.id != "krea_2_control"
                && !sceneworks_core::training::iris::is_iris_training_kernel(&target.kernel)
                && !sceneworks_core::training::flux3::KERNELS.contains(&target.kernel.as_str())
                && !sceneworks_core::training::ideogram::KERNELS.contains(&target.kernel.as_str());
            assert_eq!(
                sceneworks_core::training::target_supports_weight_noise(target),
                adapter,
                "{} weight noise (candle={candle})",
                target.id
            );
            assert_eq!(
                sceneworks_core::training::target_supports_gradient_noise(target),
                adapter,
                "{} gradient noise (candle={candle})",
                target.id
            );
        }
    }
}

/// sc-24830: both platform catalogs advertise depth anchoring for the same trainers.
/// The Ideogram BF16 trainer does not declare this technique.
#[test]
fn platform_effective_training_catalog_projects_depth_anchoring_support() {
    let advertising = |candle: bool| -> Vec<String> {
        crate::training::effective_training_targets_for_candle(candle)
            .targets
            .iter()
            .filter(|target| {
                sceneworks_core::training::depth_anchoring::target_supports_depth_anchoring(target)
            })
            .map(|target| target.id.clone())
            .collect()
    };
    let mlx = advertising(false);
    assert_eq!(
        mlx,
        advertising(true),
        "MLX and Candle advertise the same targets"
    );
    let all: Vec<String> = crate::training::effective_training_targets_for_candle(false)
        .targets
        .iter()
        .filter(|target| {
            let id = target.id.as_str();
            id != "krea_2_control"
                && !id.starts_with("iris_3b")
                && !matches!(id, "moss_image_base_lora" | "moss_image_sft_lora")
                && !id.starts_with("flux3_klein")
                // SW-7103: the H3-Image trainer declares adapter noise and buckets only.
                && !id.starts_with("minimax_h3_image")
                && !sceneworks_core::training::ideogram::KERNELS.contains(&target.kernel.as_str())
        })
        .map(|target| target.id.clone())
        .collect();
    assert_eq!(mlx, all);
    for candle in [false, true] {
        let registry = crate::training::effective_training_targets_for_candle(candle);
        for id in ["moss_image_base_lora", "moss_image_sft_lora"] {
            let target = registry
                .targets
                .iter()
                .find(|target| target.id == id)
                .unwrap();
            assert_ne!(
                target.limits.get("supportsDepthAnchoring"),
                Some(&json!(true))
            );
            assert!(
                !sceneworks_core::training::depth_anchoring::target_supports_depth_anchoring(
                    target
                )
            );
        }
    }
    assert!(mlx.iter().any(|id| id == "z_image_turbo_lora"));
    assert!(!mlx
        .iter()
        .any(|id| id.starts_with("mage_flow") || id.starts_with("lens")));
}

/// MOSS must not advertise or accept depth anchoring through the HTTP training surface.
#[tokio::test]
async fn moss_training_catalog_and_submit_refuse_depth_anchoring() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let hub = settings.data_dir.join("cache/huggingface/hub");
    let _cache_root = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
        settings.data_dir.clone(),
        hub.clone(),
    );
    assert_eq!(
        sceneworks_core::hf_home::huggingface_hub_cache_dir(&settings.data_dir),
        hub
    );
    let app = create_app(settings.clone()).expect("app creates");
    let (status, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"MOSS depth refusal",
        request,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{project}");
    let path = format!(
        "/api/v1/projects/{}/training/jobs",
        project["id"].as_str().unwrap()
    );
    let (status, registry) =
        request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{registry}");
    for id in ["moss_image_base_lora", "moss_image_sft_lora"] {
        let target = registry["targets"]
            .as_array()
            .unwrap()
            .iter()
            .find(|target| target["id"] == id)
            .expect("MOSS target advertised");
        assert_ne!(
            target["limits"]["supportsDepthAnchoring"],
            json!(true),
            "{id}"
        );
        for enabled in [false, true] {
            let mut config = target["defaults"].clone();
            if enabled {
                config["advanced"]["depthAnchoringWeight"] = json!(0.01);
            }
            let (status, error) = request(
                app.clone(),
                "POST",
                &path,
                json!({"targetId": id, "datasetId": "ds_missing", "config": config,
                    "outputName": "MOSS depth refusal", "dryRun": true}),
            )
            .await;
            if enabled {
                assert_eq!(status, StatusCode::BAD_REQUEST, "{id}: {error}");
                assert_eq!(error["code"], "training_field_error", "{id}: {error}");
                assert_eq!(
                    error["context"]["field"], "depthAnchoringWeight",
                    "{id}: {error}"
                );
                assert!(
                    error["detail"]
                        .as_str()
                        .unwrap()
                        .contains("does not support depth anchoring"),
                    "{id}: {error}"
                );
            } else {
                // The same config without depth passes validation and reaches dataset lookup.
                assert_eq!(status, StatusCode::NOT_FOUND, "{id}: {error}");
                assert_eq!(
                    error["detail"], "Training dataset not found",
                    "{id}: {error}"
                );
            }
        }
    }
}

/// sc-24832: the targets endpoint advertises each body loss identically on both platforms, on
/// exactly the depth-anchoring targets (the same decoder arms). Mutation: drop a body flag from one
/// target ⇒ red.
#[test]
fn platform_effective_training_catalog_projects_body_loss_support() {
    use sceneworks_core::training::body_losses::{target_supports, BodyLoss};
    let ids = |candle: bool, keep: &dyn Fn(&sceneworks_core::training::TrainingTarget) -> bool| {
        crate::training::effective_training_targets_for_candle(candle)
            .targets
            .iter()
            .filter(|target| keep(target))
            .map(|target| target.id.clone())
            .collect::<Vec<_>>()
    };
    let depth = ids(false, &|t| {
        sceneworks_core::training::depth_anchoring::target_supports_depth_anchoring(t)
    });
    for loss in BodyLoss::ALL {
        let mlx = ids(false, &|t| target_supports(t, loss));
        assert_eq!(mlx, ids(true, &|t| target_supports(t, loss)), "{loss:?}");
        assert_eq!(mlx, depth, "{loss:?}");
    }
}

/// sc-24831: the targets endpoint advertises the identity and face-landmark losses identically on
/// both platforms (static flags, sc-24830) — on exactly the targets advertising depth anchoring
/// (same builder arms + x0 decoder). Mutation: stop deriving the flags from depth ⇒ red.
#[test]
fn platform_effective_training_catalog_projects_face_loss_support() {
    use sceneworks_core::training::depth_anchoring::target_supports_depth_anchoring;
    use sceneworks_core::training::face_losses::{
        target_supports_face_landmark_loss, target_supports_identity_loss,
    };
    let advertising = |candle: bool, f: fn(&sceneworks_core::training::TrainingTarget) -> bool| {
        crate::training::effective_training_targets_for_candle(candle)
            .targets
            .iter()
            .filter(|target| f(target))
            .map(|target| target.id.clone())
            .collect::<Vec<_>>()
    };
    let depth = advertising(false, target_supports_depth_anchoring);
    assert!(depth.iter().any(|id| id == "z_image_turbo_lora"));
    for candle in [false, true] {
        assert_eq!(advertising(candle, target_supports_identity_loss), depth);
        assert_eq!(
            advertising(candle, target_supports_face_landmark_loss),
            depth
        );
    }
}

/// sc-24833: the targets endpoint advertises the latent-perceptual losses identically on both
/// platforms (static per-target flags, sc-24830) — exactly `VAE_ANCHOR_TARGETS` /
/// `LATENT_LPIPS_TARGETS`. Mutation: drop a target from either table ⇒ red.
#[test]
fn platform_effective_training_catalog_advertises_latent_perceptual_support() {
    use sceneworks_core::training::latent_perceptual::{
        target_supports, LATENT_LOSSES, LATENT_LPIPS_TARGETS, VAE_ANCHOR_TARGETS,
    };
    for (spec, table) in [
        (LATENT_LOSSES[0], &VAE_ANCHOR_TARGETS[..]),
        (LATENT_LOSSES[1], &LATENT_LPIPS_TARGETS[..]),
    ] {
        let mut expected: Vec<String> = table.iter().map(|s| s.to_string()).collect();
        expected.sort();
        for candle in [false, true] {
            let mut ids: Vec<String> =
                crate::training::effective_training_targets_for_candle(candle)
                    .targets
                    .iter()
                    .filter(|target| target_supports(&spec, target))
                    .map(|target| target.id.clone())
                    .collect();
            ids.sort();
            assert_eq!(ids, expected, "{} (candle {candle})", spec.support_limit);
        }
    }
}

#[test]
fn platform_effective_training_catalog_preserves_mlx_defaults_and_seeds_candle_limits() {
    let mlx = crate::training::effective_training_targets_for_candle(false);
    let candle = crate::training::effective_training_targets_for_candle(true);

    for kernel in ["kolors_lora", "sd3_lora"] {
        let mlx_target = mlx
            .targets
            .iter()
            .find(|target| target.kernel == kernel)
            .expect("MLX target");
        let candle_target = candle
            .targets
            .iter()
            .find(|target| target.id == mlx_target.id)
            .expect("Candle projection of the same target");
        assert_eq!(
            mlx_target.defaults.advanced["gradientCheckpointing"],
            json!(true),
            "{kernel} keeps its pre-existing MLX checkpointing default"
        );
        assert!(
            mlx_target.defaults.advanced["sampleEvery"]
                .as_u64()
                .is_some_and(|value| value > 0),
            "{kernel} keeps its pre-existing MLX preview cadence"
        );
        assert_eq!(
            candle_target.defaults.advanced["gradientCheckpointing"],
            json!(false),
            "{kernel} Candle metadata must not advertise unsupported checkpointing"
        );
        assert_eq!(candle_target.defaults.advanced["sampleEvery"], json!(0));
    }

    let candle_wan5 = candle
        .targets
        .iter()
        .find(|target| target.base_model == "wan_2_2")
        .expect("Wan TI2V-5B target");
    assert_eq!(candle_wan5.defaults.advanced["sampleEvery"], json!(0));
    let candle_wan14 = candle
        .targets
        .iter()
        .filter(|target| target.kernel == "wan_moe_lora")
        .collect::<Vec<_>>();
    assert_eq!(candle_wan14.len(), 2);
    assert!(candle_wan14.iter().all(|target| {
        target.defaults.advanced["gradientCheckpointing"] == json!(true)
            && target.defaults.advanced["sampleEvery"] == json!(0)
    }));

    let mlx_presets = crate::training::effective_training_presets_for_candle(false);
    let candle_presets = crate::training::effective_training_presets_for_candle(true);
    let mlx_kolors = mlx_presets
        .presets
        .iter()
        .find(|preset| preset.target_id == "kolors_lora")
        .expect("Kolors preset");
    let candle_kolors = candle_presets
        .presets
        .iter()
        .find(|preset| preset.id == mlx_kolors.id)
        .expect("Candle Kolors preset");
    assert_eq!(
        mlx_kolors.config.advanced["gradientCheckpointing"],
        json!(true)
    );
    assert_eq!(
        candle_kolors.config.advanced["gradientCheckpointing"],
        json!(false)
    );
    assert_eq!(candle_kolors.config.advanced["sampleEvery"], json!(0));
}

#[tokio::test]
async fn training_targets_route_returns_builtin_registry() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings).expect("app creates");

    let (status, registry) = request(app, "GET", "/api/v1/training/targets", Value::Null).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(registry["schemaVersion"], 1);
    assert_eq!(registry["targets"][0]["id"], "z_image_turbo_lora");
    assert_eq!(registry["targets"][0]["defaults"]["rank"], 16);
    assert_eq!(
        registry["targets"][0]["defaults"]["advanced"]["qualityPreset"],
        "balanced"
    );
}

#[tokio::test]
async fn training_presets_route_returns_builtin_registry() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings).expect("app creates");

    let (status, registry) = request(app, "GET", "/api/v1/training/presets", Value::Null).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(registry["schemaVersion"], 1);
    assert_eq!(
        registry["presets"][0]["id"],
        "z_image_turbo_lora.character.adamw8bit.balanced"
    );
    assert_eq!(registry["presets"][0]["config"]["steps"], 3000);
    assert_eq!(
        registry["presets"][0]["config"]["advanced"]["sampleSteps"],
        8
    );
    let prodigy = registry["presets"]
        .as_array()
        .expect("preset array")
        .iter()
        .find(|preset| preset["id"] == "z_image_turbo_lora.character.prodigyopt.balanced")
        .expect("prodigy preset");
    assert_eq!(prodigy["config"]["optimizer"], "prodigyopt");
    assert_eq!(prodigy["config"]["learningRate"], 1.0);
}

#[tokio::test]
async fn parquet_import_job_queues_for_empty_dataset_and_finalizes_staged_items() {
    async fn request(
        app: axum::Router,
        method: &str,
        uri: &str,
        body: Value,
    ) -> (StatusCode, Value) {
        request_with_peer(app, method, uri, body, "127.0.0.1:50000").await
    }
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Parquet Import Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id");
    let project_path = std::path::PathBuf::from(project["path"].as_str().expect("project path"));
    let (status, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({ "name": "LAION subset", "items": [] }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let dataset_id = dataset["id"].as_str().expect("dataset id");
    let source = temp_dir.path().join("laion-metadata");
    std::fs::create_dir_all(&source).expect("source directory creates");
    std::fs::write(source.join("part-00000.snappy.parquet"), b"PAR1")
        .expect("placeholder shard writes");

    let (status, rejected) = request(
        app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/parquet-import-jobs"
        ),
        json!({
            "sourcePath": source.clone(),
            "maxItems": 100_001
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(rejected["detail"]
        .as_str()
        .is_some_and(|detail| detail.contains("100000")));

    let (status, job) = request(
        app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/parquet-import-jobs"
        ),
        json!({
            "sourcePath": source,
            "maxItems": 100_000,
            "minEdge": 384,
            "concurrency": 8,
            "captionIncludes": ["portrait", "person"],
            "captionExcludes": ["logo"]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(job["type"], "dataset_parquet_import");
    assert_eq!(job["payload"]["urlColumn"], "URL");
    assert_eq!(job["payload"]["captionColumn"], "TEXT");
    assert_eq!(job["payload"]["maxItems"], 100_000);
    assert_eq!(job["payload"]["minEdge"], 384);
    assert_eq!(job["payload"]["concurrency"], 8);
    assert_eq!(
        job["payload"]["captionIncludes"],
        json!(["portrait", "person"])
    );
    assert_eq!(job["payload"]["captionExcludes"], json!(["logo"]));

    let job_id = job["id"].as_str().expect("job id");
    let connection = rusqlite::Connection::open(&settings.jobs_db_path).expect("jobs db opens");
    let binding_json: Option<String> = connection
        .query_row(
            "SELECT portable_model_binding_json FROM jobs WHERE id = ?1",
            [job_id],
            |row| row.get(0),
        )
        .expect("parquet job exists");
    assert!(binding_json.is_none(), "parquet import loads no model");
    let staging = project_path
        .join("training")
        .join("datasets")
        .join(dataset_id)
        .join("parquet-imports")
        .join(job_id);
    std::fs::create_dir_all(&staging).expect("staging creates");
    std::fs::write(staging.join("pq_abc.png"), b"png-bytes").expect("staged image writes");
    let relative = format!("training/datasets/{dataset_id}/parquet-imports/{job_id}/pq_abc.png");
    let (status, finalized) = request(
        app,
        "POST",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/parquet-import-finalize"
        ),
        json!({
            "jobId": job_id,
            "datasetVersion": dataset["version"],
            "items": [{
                "id": "pq_abc",
                "path": relative,
                "displayName": "pq_abc.png",
                "caption": {
                    "text": "a cinematic portrait",
                    "source": "imported",
                    "triggerWords": []
                },
                "width": 1024,
                "height": 768
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(finalized["version"], 2);
    assert_eq!(finalized["items"][0]["id"], "pq_abc");
    assert_eq!(
        finalized["items"][0]["caption"]["text"],
        "a cinematic portrait"
    );
    assert_eq!(finalized["items"][0]["caption"]["source"], "imported");
    assert!(project_path
        .join("training")
        .join("datasets")
        .join(dataset_id)
        .join("images")
        .join("pq_abc.png")
        .exists());
}

// sc-24829: caption modes. The API validates the mode, carries it on the job payload, refuses a
// trigger-only job whose images lack trigger words, sends a trigger-only job without a model
// source (it loads no captioner), and persists the mode a caption sidecar reports.
#[tokio::test]
async fn caption_job_modes_validate_and_the_stored_caption_records_the_mode() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    seed_pinned_training_base_fixture(&settings.data_dir, "joycaption_beta_one");
    let app = create_app(settings).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project_with_request(app.clone(), &"Caption Modes", request)
            .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let mut asset_ids = Vec::new();
    for (name, bytes) in [
        ("A.png", b"png-a".as_slice()),
        ("B.png", b"png-b".as_slice()),
    ] {
        let (status, asset) = request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{project_id}/assets"),
            name,
            "image/png",
            bytes,
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        asset_ids.push(asset["id"].as_str().expect("asset id").to_owned());
    }
    let (status, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Mira",
            "items": [
                { "assetId": asset_ids[0], "caption": { "text": "", "triggerWords": ["miraStyle"] } },
                { "assetId": asset_ids[1], "caption": { "text": "", "triggerWords": [] } }
            ]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let first_id = dataset["items"][0]["id"]
        .as_str()
        .expect("item id")
        .to_owned();
    let jobs_url =
        format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/caption-jobs");

    // An unknown mode is a field error, not a silent `default`.
    let (status, error) = request(
        app.clone(),
        "POST",
        &jobs_url,
        json!({ "mode": "faceOnly" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        error["detail"],
        "Caption mode must be one of default, subjectOnly, or triggerOnly."
    );
    assert_eq!(error["code"], "training_field_error");
    assert_eq!(error["context"]["field"], "mode");

    // subjectOnly owns its prompt; a caller prompt alongside it is refused, not ignored.
    let (status, error) = request(
        app.clone(),
        "POST",
        &jobs_url,
        json!({ "mode": "subjectOnly", "options": { "captionPrompt": "Describe the room." } }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        error["detail"],
        "Caption mode subjectOnly uses its own prompt; leave captionPrompt empty."
    );
    assert_eq!(error["code"], "training_field_error");
    assert_eq!(error["context"]["field"], "mode");

    // An absent mode is `default`, and a default job carries the captioner's model source.
    let (status, default_job) = request(app.clone(), "POST", &jobs_url, json!({})).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(default_job["payload"]["mode"], "default");
    assert!(
        default_job["payload"].get("modelManifestEntry").is_some()
            || default_job["payload"].get("modelManifestEntries").is_some(),
        "{}",
        default_job["payload"]
    );

    let (status, subject_job) = request(
        app.clone(),
        "POST",
        &jobs_url,
        json!({ "mode": "subjectOnly" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(subject_job["payload"]["mode"], "subjectOnly");

    // triggerOnly over an image with no trigger words would write an empty caption: refused.
    let (status, error) = request(
        app.clone(),
        "POST",
        &jobs_url,
        json!({ "mode": "triggerOnly" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        error["detail"],
        "Caption mode triggerOnly needs trigger words on every image; 1 image(s) have none."
    );
    assert_eq!(error["code"], "training_field_error");
    assert_eq!(error["context"]["field"], "triggerWords");

    // Scoped to the image that has trigger words it queues — with no model source, since the
    // worker loads no captioner for it.
    let (status, trigger_job) = request(
        app.clone(),
        "POST",
        &jobs_url,
        json!({ "mode": "triggerOnly", "itemIds": [first_id] }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(trigger_job["payload"]["mode"], "triggerOnly");
    assert!(trigger_job["payload"].get("modelManifestEntry").is_none());
    assert!(trigger_job["payload"].get("modelManifestEntries").is_none());

    // The worker's caption-sidecars write stores the mode on the caption.
    let (status, sidecars) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/caption-sidecars"),
        json!({ "items": [{
            "itemId": first_id,
            "caption": {
                "text": "miraStyle, a red jacket",
                "source": "auto",
                "triggerWords": ["miraStyle"],
                "mode": "subjectOnly"
            }
        }] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        sidecars["dataset"]["items"][0]["caption"]["mode"],
        "subjectOnly"
    );
    let (status, detail) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(detail["items"][0]["caption"]["mode"], "subjectOnly");
    assert_eq!(detail["items"][0]["caption"]["source"], "auto");
    // A manual caption carries no mode.
    assert!(detail["items"][1]["caption"].get("mode").is_none());
}

// sc-24829: the caption dialog's trigger words ride the caption-job request. They fill every
// captioned item that has none of its own — in every mode — so a trigger-only job over a dataset
// whose items carry no trigger words queues with exactly those words, and default / subject-only
// jobs prepend them the same way. Limits mirror the dialog (E6). An unknown `caption.mode` on the
// dataset write paths is a field error, never stored.
#[tokio::test]
async fn caption_job_request_trigger_words_fill_items_and_caption_mode_is_validated_on_writes() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    seed_pinned_training_base_fixture(&settings.data_dir, "joycaption_beta_one");
    let app = create_app(settings).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Caption Trigger Words",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let mut asset_ids = Vec::new();
    for (name, bytes) in [
        ("A.png", b"png-a".as_slice()),
        ("B.png", b"png-b".as_slice()),
    ] {
        let (status, asset) = request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{project_id}/assets"),
            name,
            "image/png",
            bytes,
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        asset_ids.push(asset["id"].as_str().expect("asset id").to_owned());
    }
    let datasets_url = format!("/api/v1/projects/{project_id}/training/datasets");

    // Dataset create with an unknown caption mode is refused (materialize_item).
    let (status, error) = request(
        app.clone(),
        "POST",
        &datasets_url,
        json!({
            "name": "Bad Mode",
            "items": [{ "assetId": asset_ids[0], "caption": { "text": "x", "mode": "faceOnly" } }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "training_field_error", "{error}");
    assert_eq!(error["context"]["field"], "mode", "{error}");
    assert!(
        error["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("caption.mode \"faceOnly\"")),
        "{error}"
    );

    // Item 0 has no trigger words; item 1 has its own.
    let (status, dataset) = request(
        app.clone(),
        "POST",
        &datasets_url,
        json!({
            "name": "Mira",
            "items": [
                { "assetId": asset_ids[0], "caption": { "text": "", "triggerWords": [] } },
                { "assetId": asset_ids[1], "caption": { "text": "", "triggerWords": ["ownWord"] } }
            ]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let first_id = dataset["items"][0]["id"]
        .as_str()
        .expect("item id")
        .to_owned();
    let jobs_url = format!("{datasets_url}/{dataset_id}/caption-jobs");

    // Without request trigger words a trigger-only job is refused (item 0 has none)...
    let (status, _) = request(
        app.clone(),
        "POST",
        &jobs_url,
        json!({ "mode": "triggerOnly" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // ...with them it queues: item 0 takes the request words (trimmed), item 1 keeps its own.
    let (status, trigger_job) = request(
        app.clone(),
        "POST",
        &jobs_url,
        json!({ "mode": "triggerOnly", "triggerWords": ["miraStyle", " red coat "] }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{trigger_job}");
    let items = &trigger_job["payload"]["items"];
    assert_eq!(items[0]["triggerWords"], json!(["miraStyle", "red coat"]));
    assert_eq!(items[1]["triggerWords"], json!(["ownWord"]));

    // Default and subject-only jobs fill the same way (the worker prepends them).
    for mode in ["default", "subjectOnly"] {
        let (status, job) = request(
            app.clone(),
            "POST",
            &jobs_url,
            json!({ "mode": mode, "triggerWords": ["miraStyle"] }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{mode}: {job}");
        assert_eq!(
            job["payload"]["items"][0]["triggerWords"],
            json!(["miraStyle"]),
            "{mode}"
        );
        assert_eq!(
            job["payload"]["items"][1]["triggerWords"],
            json!(["ownWord"]),
            "{mode}"
        );
    }

    // Limits (E6): at most 16 words, none empty, each at most 64 characters.
    let too_many = (0..17).map(|index| format!("w{index}")).collect::<Vec<_>>();
    for (body, detail) in [
        (
            json!({ "mode": "triggerOnly", "triggerWords": too_many }),
            "triggerWords: use at most 16 trigger words.",
        ),
        (
            json!({ "mode": "triggerOnly", "triggerWords": ["ok", "   "] }),
            "triggerWords: trigger words must not be empty.",
        ),
        (
            json!({ "mode": "triggerOnly", "triggerWords": ["a".repeat(65)] }),
            "triggerWords: each trigger word must be at most 64 characters.",
        ),
    ] {
        let (status, error) = request(app.clone(), "POST", &jobs_url, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert_eq!(error["detail"], detail);
        assert_eq!(error["code"], "training_field_error", "{detail}");
        assert_eq!(error["context"]["field"], "triggerWords", "{detail}");
    }
    // The boundary values are accepted.
    let sixteen = (0..16).map(|index| format!("w{index}")).collect::<Vec<_>>();
    let (status, _) = request(
        app.clone(),
        "POST",
        &jobs_url,
        json!({ "mode": "triggerOnly", "triggerWords": sixteen }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, _) = request(
        app.clone(),
        "POST",
        &jobs_url,
        json!({ "mode": "triggerOnly", "triggerWords": ["a".repeat(64)] }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);

    // An unknown mode on the worker's caption-sidecars route is refused (apply_caption_patches)
    // and nothing is stored.
    let (status, error) = request(
        app.clone(),
        "POST",
        &format!("{datasets_url}/{dataset_id}/caption-sidecars"),
        json!({ "items": [{
            "itemId": first_id,
            "caption": { "text": "miraStyle", "source": "auto", "triggerWords": ["miraStyle"], "mode": "faceOnly" }
        }] }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "training_field_error", "{error}");
    assert_eq!(error["context"]["field"], "mode", "{error}");
    assert!(
        error["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("caption.mode \"faceOnly\"")),
        "{error}"
    );
    let (_, detail) = request(
        app.clone(),
        "GET",
        &format!("{datasets_url}/{dataset_id}"),
        Value::Null,
    )
    .await;
    assert!(detail["items"][0]["caption"].get("mode").is_none());
    assert_eq!(detail["items"][0]["caption"]["text"], "");
}

#[tokio::test]
async fn training_dataset_routes_persist_and_validate_project_assets() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    seed_pinned_training_base_fixture(&settings.data_dir, "joycaption_beta_one");
    seed_pinned_training_base_fixture(&settings.data_dir, "clip_vit_l14");
    seed_pinned_training_base_fixture(&settings.data_dir, "instantid_face_stack");
    let app = create_app(settings.clone()).expect("app creates");

    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let project_path = std::path::PathBuf::from(project["path"].as_str().unwrap());

    let (status, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "Portrait.PNG",
        "image/png",
        b"png-bytes",
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let asset_id = asset["id"].as_str().expect("asset id").to_owned();

    let (status, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Mira LoRA set",
            "items": [{
                "assetId": asset_id,
                "caption": {
                    "text": "miraStyle portrait",
                    "triggerWords": ["miraStyle"]
                }
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(dataset["projectId"], project_id);
    assert_eq!(dataset["version"], 1);
    assert_eq!(dataset["items"][0]["assetId"], asset_id);
    assert_eq!(dataset["items"][0]["path"], "images/item_0001.png");
    assert_eq!(dataset["items"][0]["caption"]["source"], "manual");
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    assert!(project_path
        .join("training")
        .join("datasets")
        .join(&dataset_id)
        .join("images")
        .join("item_0001.png")
        .exists());

    let (status, listed) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listed[0]["id"], dataset_id);
    assert_eq!(listed[0]["itemCount"], 1);
    // The summary carries a cover thumbnail path (sc-2025) for the dataset selector.
    assert_eq!(
        listed[0]["coverPath"],
        format!("training/datasets/{dataset_id}/images/item_0001.png")
    );

    let reloaded_app = create_app(settings).expect("app reloads");
    let (status, detail) = request(
        reloaded_app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(detail["items"][0]["caption"]["text"], "miraStyle portrait");

    let (status, updated) = request(
        reloaded_app.clone(),
        "PATCH",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}"),
        json!({
            "items": [{
                "assetId": asset_id,
                "caption": { "text": "miraStyle close portrait" }
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(updated["version"], 2);
    assert_eq!(
        updated["items"][0]["caption"]["text"],
        "miraStyle close portrait"
    );
    let dataset_image_path = project_path
        .join("training")
        .join("datasets")
        .join(&dataset_id)
        .join("images")
        .join("item_0001.png");
    assert_eq!(
        std::fs::read(&dataset_image_path).expect("dataset image remains"),
        b"png-bytes"
    );

    let (status, error) = request(
        reloaded_app.clone(),
        "PATCH",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}"),
        json!({
            "items": [
                { "assetId": asset_id },
                { "assetId": "asset_missing" }
            ]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(error["detail"], "Asset not found");
    assert_eq!(
        std::fs::read(&dataset_image_path).expect("old dataset image survives failed update"),
        b"png-bytes"
    );
    let (status, detail_after_failed_update) = request(
        reloaded_app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(detail_after_failed_update["version"], 2);

    let (status, sidecars) = request(
        reloaded_app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/caption-sidecars"),
        json!({
            "items": [{
                "itemId": "item_0001",
                "caption": {
                    "text": "studio portrait",
                    "triggerWords": ["miraStyle"]
                }
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(sidecars["dataset"]["version"], 3);
    assert_eq!(
        sidecars["sidecars"][0]["captionPath"],
        format!("training/datasets/{dataset_id}/images/item_0001.txt")
    );
    assert_eq!(
        std::fs::read_to_string(
            project_path
                .join("training")
                .join("datasets")
                .join(&dataset_id)
                .join("images")
                .join("item_0001.txt")
        )
        .expect("caption sidecar writes"),
        "miraStyle, studio portrait\n"
    );

    let (status, caption_job) = request(
        reloaded_app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/caption-jobs"),
        json!({
            "recaption": true,
            "requestedGpu": "auto",
            "options": {
                "captionType": "Straightforward",
                "captionLength": "40",
                "extraOptions": ["Include information about lighting."],
                "nameInput": "Mira",
                "temperature": 0.5,
                "topP": 0.8,
                "maxNewTokens": 128,
                "lowVram": true
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(caption_job["type"], "training_caption");
    assert_eq!(caption_job["payload"]["captioner"], "joy_caption");
    assert!(caption_job["payload"]["options"].get("lowVram").is_none());
    assert_eq!(
        caption_job["payload"]["modelNameOrPath"],
        "fancyfeast/llama-joycaption-beta-one-hf-llava"
    );
    assert_eq!(caption_job["payload"]["items"][0]["itemId"], "item_0001");
    assert_eq!(
        caption_job["payload"]["items"][0]["triggerWords"],
        json!(["miraStyle"])
    );
    let caption_image_path = caption_job["payload"]["items"][0]["imagePath"]
        .as_str()
        .expect("caption image path");
    assert!(caption_image_path.contains(&dataset_id));
    assert!(caption_image_path.ends_with("item_0001.png"));

    // sc-2025: itemIds targets a single image and recaptions it even though it
    // already has a caption (recaption:false would otherwise skip it).
    let (status, single_item_job) = request(
        reloaded_app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/caption-jobs"),
        json!({ "recaption": false, "itemIds": ["item_0001"] }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let single_items = single_item_job["payload"]["items"]
        .as_array()
        .expect("caption items");
    assert_eq!(single_items.len(), 1);
    assert_eq!(single_items[0]["itemId"], "item_0001");

    // sc-6535: the Dataset Doctor analysis job enqueues with the right type + embedder + a per-item
    // work list (the worker claims it once mlx-gen-clip is linked; here we assert the enqueue
    // contract). An empty body uses the defaults (clip_vit_l14, every item).
    let (status, analysis_job) = request(
        reloaded_app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/analysis-jobs"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(analysis_job["type"], "dataset_analysis");
    assert_eq!(analysis_job["payload"]["embedder"], "clip_vit_l14");
    assert_eq!(analysis_job["payload"]["items"][0]["itemId"], "item_0001");
    assert_eq!(
        analysis_job["payload"]["items"][0]["captionText"],
        "studio portrait"
    );
    assert_eq!(
        analysis_job["payload"]["items"][0]["captionHash"],
        sceneworks_core::dataset_quality::caption_hash("studio portrait")
    );
    let analysis_image_path = analysis_job["payload"]["items"][0]["imagePath"]
        .as_str()
        .expect("analysis image path");
    assert!(analysis_image_path.ends_with("item_0001.png"));

    // sc-6538: the Dataset Doctor face pass enqueues with its own type + a per-item work list (item id
    // + image path + content hash, no caption — the face stack ignores captions). The worker claims it
    // once the SCRFD+ArcFace stack is advertised (slice 4b); here we assert the enqueue contract.
    let (status, face_job) = request(
        reloaded_app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/face-analysis-jobs"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(face_job["type"], "dataset_face_analysis");
    assert_eq!(face_job["payload"]["items"][0]["itemId"], "item_0001");
    assert!(face_job["payload"]["items"][0]["imagePath"]
        .as_str()
        .expect("face image path")
        .ends_with("item_0001.png"));
    // The face pass carries no caption fields (unlike the CLIP analysis pass).
    assert!(face_job["payload"]["items"][0]["captionText"].is_null());

    // An unknown embedder is rejected up front.
    let (status, _) = request(
        reloaded_app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/analysis-jobs"),
        json!({ "embedder": "not_a_real_embedder" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // sc-6535: the analysis worker persists its computed embeddings to the content-hash-keyed sidecar.
    let (status, stored) = request(
        reloaded_app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/analysis-embeddings"
        ),
        json!({
            "space": "clip-vit-l14",
            "items": [
                { "contentHash": "hash_a", "embedding": [1.0, 0.0, 0.0] },
                { "contentHash": "hash_b", "embedding": [0.0, 1.0, 0.0] }
            ]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(stored["stored"], 2);

    let (status, renamed) = request(
        reloaded_app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-rename"),
        json!({
            "items": [{
                "itemId": "item_0001",
                "newItemId": "item_0007",
                "fileStem": "mira_0007",
                "displayName": "mira_0007.png"
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(renamed["version"], 4);
    assert_eq!(renamed["items"][0]["id"], "item_0007");
    assert_eq!(renamed["items"][0]["path"], "images/mira_0007.png");
    assert_eq!(renamed["items"][0]["displayName"], "mira_0007.png");
    let renamed_image_path = project_path
        .join("training")
        .join("datasets")
        .join(&dataset_id)
        .join("images")
        .join("mira_0007.png");
    assert_eq!(
        std::fs::read(&renamed_image_path).expect("renamed dataset image remains"),
        b"png-bytes"
    );
    assert!(!dataset_image_path.exists());
    assert_eq!(
        std::fs::read_to_string(renamed_image_path.with_extension("txt"))
            .expect("caption sidecar follows rename"),
        "miraStyle, studio portrait\n"
    );

    let (status, error) = request(
        reloaded_app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Bad Path",
            "items": [{ "path": "../outside.png" }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(error["detail"], "Invalid dataset item path");

    let (status, error) = request(
        reloaded_app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Duplicate Items",
            "items": [
                { "id": "same_item", "assetId": asset_id },
                { "id": "same_item", "assetId": asset_id }
            ]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(error["detail"], "Training dataset item IDs must be unique");

    let (_, other_project) = crate::tests::support::create_project_with_request(
        reloaded_app.clone(),
        &"Other Training Project",
        request,
    )
    .await;
    let other_project_id = other_project["id"].as_str().expect("project id").to_owned();
    let (status, other_asset) = request_multipart_upload(
        reloaded_app.clone(),
        &format!("/api/v1/projects/{other_project_id}/assets"),
        "Other.PNG",
        "image/png",
        b"png-bytes",
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let other_asset_id = other_asset["id"].as_str().expect("asset id").to_owned();
    let (status, error) = request(
        reloaded_app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Cross Project",
            "items": [{ "assetId": other_asset_id }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(error["detail"], "Asset not found");

    let (status, deleted) = request(
        reloaded_app.clone(),
        "DELETE",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(deleted, json!({ "id": dataset_id, "status": "deleted" }));
    let (status, listed_after_delete) = request(
        reloaded_app,
        "GET",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listed_after_delete, json!([]));
}

// sc-2022: a dataset can be associated with a character at create time or via a
// later PATCH, and the association surfaces on the detail body and list summary
// so the Character Studio can scope its dataset list client-side. General
// datasets leave `characterId` null.
#[tokio::test]
async fn training_datasets_associate_with_a_character() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");

    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Character Datasets",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (status, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "Portrait.PNG",
        "image/png",
        b"png-bytes",
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let asset_id = asset["id"].as_str().expect("asset id").to_owned();

    // Created with an explicit character association (the "create from a
    // character's images" path).
    let (status, scoped) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Mira identity set",
            "characterId": "character_mira",
            "items": [{ "assetId": asset_id }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(scoped["characterId"], "character_mira");
    let scoped_id = scoped["id"].as_str().expect("dataset id").to_owned();

    // A general dataset leaves the association null.
    let (status, general) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({ "name": "Style set", "items": [{ "assetId": asset_id }] }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(general["characterId"], Value::Null);
    let general_id = general["id"].as_str().expect("dataset id").to_owned();

    // The association round-trips through a reload and the list summary.
    let reloaded_app = create_app(settings).expect("app reloads");
    let (status, listed) = request(
        reloaded_app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let by_id = |id: &str| -> Value {
        listed
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == id)
            .cloned()
            .expect("dataset present in list")
    };
    assert_eq!(by_id(&scoped_id)["characterId"], "character_mira");
    assert_eq!(by_id(&general_id)["characterId"], Value::Null);

    // PATCHing a general dataset associates it (the import-from-character path,
    // which always saves a full item set alongside the new association).
    let (status, associated) = request(
        reloaded_app.clone(),
        "PATCH",
        &format!("/api/v1/projects/{project_id}/training/datasets/{general_id}"),
        json!({ "characterId": "character_kelsie", "items": [{ "assetId": asset_id }] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(associated["characterId"], "character_kelsie");

    let (status, relisted) = request(
        reloaded_app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let associated_summary = relisted
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["id"] == general_id)
        .cloned()
        .expect("associated dataset present");
    assert_eq!(associated_summary["characterId"], "character_kelsie");
}

#[tokio::test]
async fn training_dataset_uploads_are_dataset_owned_not_assets() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings).expect("app creates");

    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Dataset Upload Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let project_path = std::path::PathBuf::from(project["path"].as_str().unwrap());

    let (status, upload) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/training/uploads"),
        "DatasetOnly.PNG",
        "image/png",
        b"dataset-only-png",
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(upload["datasetOnly"], true);
    let staged_path = upload["file"]["path"]
        .as_str()
        .expect("staged path")
        .to_owned();
    assert!(staged_path.starts_with("training/uploads/"));

    let (status, listed_assets) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/assets"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listed_assets.as_array().expect("asset list").len(), 0);

    let (status, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Dataset-owned import",
            "items": [{
                "path": staged_path,
                "displayName": "DatasetOnly.PNG",
                "caption": { "text": "dataset only portrait" }
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert!(dataset["items"][0]["assetId"].is_null());
    assert_eq!(dataset["items"][0]["path"], "images/item_0001.png");
    let dataset_id = dataset["id"].as_str().expect("dataset id");
    assert_eq!(
        std::fs::read(
            project_path
                .join("training")
                .join("datasets")
                .join(dataset_id)
                .join("images")
                .join("item_0001.png")
        )
        .expect("dataset-owned image copied"),
        b"dataset-only-png"
    );

    let (status, listed_assets_after_dataset) = request(
        app,
        "GET",
        &format!("/api/v1/projects/{project_id}/assets"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        listed_assets_after_dataset
            .as_array()
            .expect("asset list after dataset")
            .len(),
        0
    );
}

#[tokio::test]
async fn ltx_prepared_upload_saves_reopens_and_rejects_wrong_schema() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"LTX prepared project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().unwrap();
    let (status, upload) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/training/uploads"),
        "item.png",
        "image/png",
        b"dataset-only-png",
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Prepared",
            "items": [{
                "path": upload["file"]["path"],
                "displayName": "item.png",
                "controlImagePath": "controls/item.png"
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{dataset}");
    let dataset_id = dataset["id"].as_str().unwrap();
    let item_id = dataset["items"][0]["id"].as_str().unwrap();
    let endpoint = format!(
        "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/items/{item_id}/ltx-prepared-bundle"
    );

    let (status, updated) = request_multipart_upload(
        app.clone(),
        &endpoint,
        "prepared.safetensors",
        "application/octet-stream",
        &ltx_prepared_bundle_bytes("ltx-prepared-v1"),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{updated}");
    assert_eq!(
        updated["items"][0]["ltxPreparedBundlePath"],
        json!(format!("prepared/{item_id}.safetensors"))
    );
    assert!(updated["items"][0]["ltxPreparedBundleSize"]
        .as_u64()
        .is_some());
    assert_eq!(
        updated["items"][0]["ltxPreparedBundleSha256"]
            .as_str()
            .map(str::len),
        Some(64)
    );
    let mut saved_item = updated["items"][0].clone();
    saved_item["path"] = json!(format!(
        "training/datasets/{dataset_id}/images/{}.png",
        item_id
    ));
    let (status, updated) = request(
        app.clone(),
        "PATCH",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}"),
        json!({ "items": [saved_item] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{updated}");
    assert_eq!(updated["items"][0]["controlImagePath"], "controls/item.png");
    assert_eq!(
        updated["items"][0]["ltxPreparedBundleSha256"]
            .as_str()
            .map(str::len),
        Some(64)
    );
    let (status, reopened) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reopened}");
    assert_eq!(
        reopened["items"][0]["ltxPreparedBundlePath"],
        updated["items"][0]["ltxPreparedBundlePath"]
    );
    assert_eq!(
        reopened["items"][0]["controlImagePath"],
        "controls/item.png"
    );

    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = registry["targets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|target| target["id"] == "ltx_2_5_video_lora")
        .expect("LTX-2.5 target");
    let workflows = target["limits"]["ltxWorkflows"].as_array().unwrap();
    assert_eq!(workflows.len(), 15);
    for workflow in workflows {
        let workflow = workflow.as_str().unwrap();
        let (video, audio) = ltx_workflow_options(workflow);
        let mut config = target["defaults"].clone();
        let advanced = config["advanced"].as_object_mut().unwrap();
        advanced.insert("ltxWorkflow".to_owned(), json!(workflow));
        match video {
            Some(value) => {
                advanced.insert("ltxVideo".to_owned(), value);
            }
            None => {
                advanced.remove("ltxVideo");
            }
        }
        match audio {
            Some(value) => {
                advanced.insert("ltxAudio".to_owned(), value);
            }
            None => {
                advanced.remove("ltxAudio");
            }
        }
        let (status, job) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/projects/{project_id}/training/jobs"),
            json!({
                "targetId": "ltx_2_5_video_lora",
                "datasetId": dataset_id,
                "config": config,
                "outputName": format!("LTX {workflow}"),
                "dryRun": true
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{workflow}: {job}");
        assert_eq!(
            job["payload"]["plan"]["config"]["advanced"]["ltxWorkflow"],
            workflow
        );
        assert_eq!(
            job["payload"]["plan"]["dataset"]["items"][0]["ltxPreparedBundlePath"],
            updated["items"][0]["ltxPreparedBundlePath"],
            "{workflow} forwards the prepared item extra"
        );
        if workflow == "t2v_lora" {
            let job_id = job["id"].as_str().unwrap();
            let (status, duplicate) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{job_id}/duplicate"),
                json!({"payloadChanges": {}}),
            )
            .await;
            assert_eq!(status, StatusCode::CREATED, "{duplicate}");
            assert_eq!(
                duplicate["payload"]["plan"]["dataset"]["items"][0]["ltxPreparedBundlePath"],
                updated["items"][0]["ltxPreparedBundlePath"]
            );
        }
    }

    let (status, error) = request_multipart_upload(
        app,
        &endpoint,
        "wrong.safetensors",
        "application/octet-stream",
        &ltx_prepared_bundle_bytes("wrong"),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error.to_string().contains("ltx-prepared-v1"));
}

/// SW-7468: the Training extras LTX cell removes a bundle. DELETE detaches the item's
/// `ltxPreparedBundle*` fields, persists that, and deletes the file the upload installed.
#[tokio::test]
async fn ltx_prepared_bundle_delete_detaches_the_item_and_removes_its_file() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"LTX bundle removal").await;
    let project_id = project["id"].as_str().unwrap();
    let (status, upload) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/training/uploads"),
        "item.png",
        "image/png",
        b"dataset-only-png",
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Prepared",
            "items": [{ "path": upload["file"]["path"], "displayName": "item.png" }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{dataset}");
    let dataset_id = dataset["id"].as_str().unwrap();
    let item_id = dataset["items"][0]["id"].as_str().unwrap();
    let base = format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}");
    let endpoint = format!("{base}/items/{item_id}/ltx-prepared-bundle");
    let bundle_file = format!(
        "/api/v1/projects/{project_id}/files/training/datasets/{dataset_id}/prepared/{item_id}.safetensors"
    );
    let (status, attached) = request_multipart_upload(
        app.clone(),
        &endpoint,
        "prepared.safetensors",
        "application/octet-stream",
        &ltx_prepared_bundle_bytes("ltx-prepared-v1"),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{attached}");
    let (status, _, _) = request_raw(app.clone(), "GET", &bundle_file, Body::empty(), &[]).await;
    assert_eq!(status, StatusCode::OK);

    let (status, removed) = request(app.clone(), "DELETE", &endpoint, Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{removed}");
    for field in [
        "ltxPreparedBundlePath",
        "ltxPreparedBundleSize",
        "ltxPreparedBundleSha256",
    ] {
        assert!(
            removed["items"][0].get(field).is_none(),
            "{field}: {removed}"
        );
    }
    assert!(removed["version"].as_u64() > attached["version"].as_u64());
    let (_, reopened) = request(app.clone(), "GET", &base, Value::Null).await;
    assert!(reopened["items"][0].get("ltxPreparedBundlePath").is_none());
    let (status, _, _) = request_raw(app.clone(), "GET", &bundle_file, Body::empty(), &[]).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Removing again is a no-op (no version bump); an unknown item is not found.
    let (status, again) = request(app.clone(), "DELETE", &endpoint, Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(again["version"], removed["version"], "{again}");
    let (status, _) = request(
        app,
        "DELETE",
        &format!("{base}/items/not_an_item/ltx-prepared-bundle"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn training_dataset_readiness_reports_and_persists_tier0_cache() {
    assert!(training_dataset_readiness_fixture(false).await.is_none());
}

#[cfg(feature = "aesthetic-inference-proof")]
#[tokio::test]
#[ignore = "learned CPU MLP execution; explicit aesthetic-cpu manual validation only"]
async fn training_dataset_aesthetic_readiness_executes_bundled_head() {
    let score = training_dataset_readiness_fixture(true)
        .await
        .expect("aesthetic score");
    println!(
        "\nAESTHETIC_BODY_COMPLETED {{\"case\":\"tests::training::training_dataset_aesthetic_readiness_executes_bundled_head\",\"backend\":\"rust-vec-f64\",\"device\":\"cpu\",\"score\":{score}}}"
    );
}

async fn training_dataset_readiness_fixture(execute_aesthetic: bool) -> Option<f64> {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings).expect("app creates");

    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Dataset Readiness Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (status, upload) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/training/uploads"),
        "Tiny.PNG",
        "image/png",
        PNG_32X32,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(upload["file"]["width"], 32);
    assert_eq!(upload["file"]["height"], 32);
    let upload_hash = upload["file"]["contentHash"]
        .as_str()
        .expect("content hash")
        .to_owned();
    assert_eq!(upload_hash.len(), 64);
    let staged_path = upload["file"]["path"]
        .as_str()
        .expect("staged path")
        .to_owned();

    let (status, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Tiny readiness set",
            "items": [{
                "path": staged_path,
                "displayName": "Tiny.PNG",
                "caption": { "text": "tiny test image" }
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(dataset["items"][0]["width"], 32);
    assert_eq!(dataset["items"][0]["height"], 32);
    assert_eq!(dataset["items"][0]["contentHash"], upload_hash);
    assert!(dataset["items"][0]["tier0Scalars"].is_null());
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let item_id = dataset["items"][0]["id"]
        .as_str()
        .expect("item id")
        .to_owned();

    let (status, report) = request(
        app.clone(),
        "GET",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/readiness?targetResolution=64&recommendedFor=style&minItems=1"
        ),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(report["gate"], "needs_attention");
    assert_eq!(report["itemCount"], 1);
    assert_eq!(report["datasetFlags"], json!([]));
    let flags = report["items"][0]["flags"].as_array().expect("flags array");
    assert!(flags.iter().any(|flag| flag["check"] == "resolution"));
    assert!(!flags.iter().any(|flag| flag["check"] == "decode"));
    // sc-6535: before the analysis job persists an embedding sidecar there is no Tier-1 sub-score.
    assert!(report["subScores"]["diversity"].is_null());
    // sc-6537: nor an aesthetic sub-score (style dataset, but no embeddings yet).
    assert!(report["subScores"]["aesthetic"].is_null());
    // sc-6540: the resolved kind is echoed so the client can branch its recommendations.
    assert_eq!(report["kind"], "style");

    let (status, detail) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(detail["items"][0]["id"], item_id);
    let cache = &detail["items"][0]["tier0Scalars"];
    assert_eq!(cache["contentHash"], upload_hash);
    assert_eq!(cache["bucketEdge"], 64);
    assert!(cache["scalars"]["blurVariance"].is_number());
    assert!(!cache["scalars"]["phash"]
        .as_array()
        .expect("phash array")
        .is_empty());

    // Progress is listed only while a check is running.
    let (status, progress) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/readiness/progress"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(progress, json!({ "checked": 0, "total": 0 }));

    // sc-6535 read-back: once the analysis worker POSTs an embedding sidecar (keyed by content hash),
    // the readiness report folds the Tier-1 diversity sub-score in. This is the seam that lights up
    // the Variety meter + embedding findings in the UI. Ordinary tests use a 2-d vector: the
    // bundled 768-in head refuses it before any learned layer. Only the ignored manual wrapper
    // opts into the full 768-d fixture and its aesthetic assertion.
    let embedding: Vec<f64> = {
        let mut values = vec![0.0; if execute_aesthetic { 768 } else { 2 }];
        values[0] = 0.6;
        values[1] = 0.8;
        values
    };
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/analysis-embeddings"
        ),
        json!({
            "space": "clip-vit-l14",
            "items": [{ "contentHash": upload_hash.clone(), "embedding": embedding }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, report) = request(
        app.clone(),
        "GET",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/readiness?targetResolution=64&recommendedFor=style&minItems=1"
        ),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        report["subScores"]["diversity"].is_number(),
        "the embedding sidecar lights up the Tier-1 diversity sub-score"
    );
    let aesthetic_score = report["subScores"]["aesthetic"].as_f64();
    if execute_aesthetic {
        assert!(
            aesthetic_score.is_some(),
            "a style dataset + embedding sidecar lights up the aesthetic sub-score"
        );
    } else {
        assert!(
            aesthetic_score.is_none(),
            "wrong-dimension refusal executes no learned layer"
        );
    }
    assert!(
        report["subScores"]["alignment"].is_null(),
        "image-only sidecars do not pretend caption alignment has run"
    );

    let (status, error) = request(
        app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/analysis-embeddings"
        ),
        json!({
            "space": "clip-vit-l14",
            "items": [{
                "contentHash": upload_hash.clone(),
                "embedding": embedding.clone(),
                "captionHash": sceneworks_core::dataset_quality::caption_hash("tiny test image"),
                "textEmbedding": [1.0]
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        error["detail"],
        "textEmbedding length must match embedding length."
    );

    let stale_caption_hash = sceneworks_core::dataset_quality::caption_hash("old caption");
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/analysis-embeddings"
        ),
        json!({
            "space": "clip-vit-l14",
            "items": [{
                "contentHash": upload_hash.clone(),
                "embedding": embedding.clone(),
                "captionHash": stale_caption_hash,
                "textEmbedding": embedding.clone()
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, report) = request(
        app.clone(),
        "GET",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/readiness?targetResolution=64&recommendedFor=style&minItems=1"
        ),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        report["subScores"]["alignment"].is_null(),
        "a text embedding keyed to an old caption must not be reused after re-captioning"
    );

    let current_caption_hash = sceneworks_core::dataset_quality::caption_hash("tiny test image");
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/analysis-embeddings"
        ),
        json!({
            "space": "clip-vit-l14",
            "items": [{
                "contentHash": upload_hash.clone(),
                "embedding": embedding.clone(),
                "captionHash": current_caption_hash,
                "textEmbedding": embedding
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, report) = request(
        app.clone(),
        "GET",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/readiness?targetResolution=64&recommendedFor=style&minItems=1"
        ),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        report["subScores"]["alignment"].is_number(),
        "current caption text + text embedding lights up caption alignment"
    );

    let (status, error) = request(
        app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/items/{item_id}/quality-ack"
        ),
        json!({
            "checks": ["caption_alignment"],
            "expectedContentHash": upload_hash.clone(),
            "expectedCaptionHash": sceneworks_core::dataset_quality::caption_hash("old caption")
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        error["detail"],
        "Caption acknowledgement is stale; refresh dataset readiness."
    );

    let (status, ack) = request(
        app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/items/{item_id}/quality-ack"
        ),
        json!({
            "checks": ["caption_alignment"],
            "expectedContentHash": upload_hash,
            "expectedCaptionHash": current_caption_hash
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ack["captionHash"], current_caption_hash);
    assert_eq!(ack["checks"], json!(["caption_alignment"]));
    aesthetic_score
}

/// sc-6538 face stack (slice 2): the worker face pass POSTs a face sidecar; a PERSON readiness report
/// then folds in subject-prominence / identity findings, while the same sidecar is ignored for a
/// non-person dataset. Single-item set so the per-image `SmallSubject` check (which needs no
/// clustering) carries the proof end-to-end through the new `face-embeddings` route + the fold.
#[tokio::test]
async fn training_dataset_face_sidecar_folds_into_person_readiness_only() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings).expect("app creates");

    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Face Stack Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (status, upload) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/training/uploads"),
        "Face.PNG",
        "image/png",
        PNG_32X32,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let upload_hash = upload["file"]["contentHash"]
        .as_str()
        .expect("content hash")
        .to_owned();
    let staged_path = upload["file"]["path"]
        .as_str()
        .expect("staged path")
        .to_owned();

    let (status, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Face set",
            "items": [{
                "path": staged_path,
                "displayName": "Face.PNG",
                "caption": { "text": "a photo of the subject" }
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();

    // The worker face pass POSTs the largest-face record. A detected face (non-empty embedding) whose
    // bbox covers only 0.5% of the frame is below the 2% floor → a SmallSubject finding.
    let (status, stored) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/face-embeddings"),
        json!({
            "space": "arcface-r100",
            "items": [{
                "contentHash": upload_hash.clone(),
                "embedding": [1.0, 0.0],
                "faceFraction": 0.005
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(stored["stored"], 1);

    // PERSON readiness folds the face sidecar in: the SmallSubject flag surfaces on the item. With a
    // single face (below the clustering minimum) there is no identity *score* yet — only the per-image
    // prominence check fires.
    let (status, person) = request(
        app.clone(),
        "GET",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/readiness?targetResolution=64&recommendedFor=person&minItems=1"
        ),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(person["kind"], "person");
    let flags = person["items"][0]["flags"].as_array().expect("flags array");
    assert!(
        flags.iter().any(|flag| flag["check"] == "small_subject"),
        "the person readiness folds the face sidecar's SmallSubject finding in"
    );
    assert!(
        person["subScores"]["identity"].is_null(),
        "one detected face is below the clustering minimum — no identity score"
    );

    // The SAME sidecar is ignored for a non-person dataset (the fold is Person-gated): no face flags,
    // no identity sub-score.
    let (status, style) = request(
        app.clone(),
        "GET",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/readiness?targetResolution=64&recommendedFor=style&minItems=1"
        ),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(style["kind"], "style");
    let style_flags = style["items"][0]["flags"].as_array().expect("flags array");
    assert!(
        !style_flags
            .iter()
            .any(|flag| flag["check"] == "small_subject"),
        "the face fold is Person-gated — a style dataset ignores the face sidecar"
    );
    assert!(style["subScores"]["identity"].is_null());
}

/// sc-6538 face stack (slice 2): with enough detected faces the fold runs identity *clustering* and
/// lights up the `identity` sub-score. Three items over the same content hash all resolve to one face
/// record → a single coherent identity cluster → score 1.0 (a number, not null). This exercises the
/// embedding through clustering, which the single-item SmallSubject test deliberately skips.
#[tokio::test]
async fn training_dataset_face_sidecar_lights_up_identity_score_when_clustered() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings).expect("app creates");

    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Identity Score Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (status, upload) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/training/uploads"),
        "Subject.PNG",
        "image/png",
        PNG_32X32,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let upload_hash = upload["file"]["contentHash"]
        .as_str()
        .expect("content hash")
        .to_owned();
    let staged_path = upload["file"]["path"]
        .as_str()
        .expect("staged path")
        .to_owned();

    // Three items over the same staged image → three items sharing one content hash. (The clustering
    // minimum is 3 detected faces.)
    let item = json!({
        "path": staged_path,
        "displayName": "Subject.PNG",
        "caption": { "text": "a photo of the subject" }
    });
    let (status, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Identity set",
            "items": [item.clone(), item.clone(), item]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let hashes: Vec<&str> = dataset["items"]
        .as_array()
        .expect("items")
        .iter()
        .map(|i| i["contentHash"].as_str().expect("content hash"))
        .collect();
    assert_eq!(
        hashes,
        vec![upload_hash.as_str(); 3],
        "items share one hash"
    );

    // One face record (face well above the prominence floor). All three items resolve to it.
    let (status, stored) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/face-embeddings"),
        json!({
            "space": "arcface-r100",
            "items": [{
                "contentHash": upload_hash.clone(),
                "embedding": [1.0, 0.0],
                "faceFraction": 0.25
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(stored["stored"], 1);

    let (status, person) = request(
        app.clone(),
        "GET",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/readiness?targetResolution=64&recommendedFor=person&minItems=1"
        ),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(person["subScores"]["identity"], json!(1.0));
    // A coherent single identity → no mismatch flags on any item.
    for item in person["items"].as_array().expect("items") {
        let flags = item["flags"].as_array().expect("flags array");
        assert!(!flags
            .iter()
            .any(|flag| flag["check"] == "identity_mismatch"));
        assert!(!flags.iter().any(|flag| flag["check"] == "small_subject"));
    }
}

#[tokio::test]
async fn training_dataset_caption_alignment_requires_current_text_embedding_coverage() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");

    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Alignment Coverage Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (status, upload) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/training/uploads"),
        "Tiny.PNG",
        "image/png",
        PNG_32X32,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let upload_hash = upload["file"]["contentHash"]
        .as_str()
        .expect("content hash")
        .to_owned();
    let staged_path = upload["file"]["path"]
        .as_str()
        .expect("staged path")
        .to_owned();

    let (status, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Caption coverage set",
            "items": [
                {
                    "path": staged_path,
                    "displayName": "Tiny A.PNG",
                    "caption": { "text": "first caption" }
                },
                {
                    "path": staged_path,
                    "displayName": "Tiny B.PNG",
                    "caption": { "text": "second caption" }
                }
            ]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    assert_eq!(dataset["items"].as_array().expect("items").len(), 2);

    // Caption-coverage logic needs same-space vectors, not a learned forward pass. The 2-d
    // fixture is refused by the bundled 768-in head before layer execution.
    let embedding: Vec<f64> = vec![1.0, 0.0];
    let first_caption_hash = sceneworks_core::dataset_quality::caption_hash("first caption");
    let second_caption_hash = sceneworks_core::dataset_quality::caption_hash("second caption");

    let (status, _) = request(
        app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/analysis-embeddings"
        ),
        json!({
            "space": "clip-vit-l14",
            "items": [{
                "contentHash": upload_hash.clone(),
                "embedding": embedding.clone(),
                "captionHash": first_caption_hash,
                "textEmbedding": embedding.clone()
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, report) = request(
        app.clone(),
        "GET",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/readiness?targetResolution=64&recommendedFor=style&minItems=1"
        ),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        report["subScores"]["alignment"].is_null(),
        "one fresh caption embedding must not look like whole-dataset caption coverage"
    );

    let (status, _) = request(
        app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/analysis-embeddings"
        ),
        json!({
            "space": "clip-vit-l14",
            "items": [{
                "contentHash": upload_hash.clone(),
                "embedding": embedding.clone(),
                "captionHash": second_caption_hash,
                "textEmbedding": embedding
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, report) = request(
        app.clone(),
        "GET",
        &format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/readiness?targetResolution=64&recommendedFor=style&minItems=1"
        ),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        report["subScores"]["alignment"].is_number(),
        "same-space sidecar merges text embeddings until every current caption is covered"
    );
}

#[tokio::test]
async fn asset_library_scope_excludes_character_studio_outputs() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings).expect("app creates");

    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Library Scope Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let project_path = std::path::PathBuf::from(project["path"].as_str().unwrap());

    // Write a normal Image Studio output and a Character Studio test output
    // directly as sidecars (no explicit origin → derived on the first reindex,
    // which the initial /assets call triggers because the table is empty).
    let image_dir = project_path.join("assets/images");
    for (id, mode) in [
        ("img_studio_1", "text_to_image"),
        ("char_test_1", "character_image"),
    ] {
        std::fs::write(image_dir.join(format!("{id}.png")), b"png-bytes").expect("media");
        std::fs::write(
            image_dir.join(format!("{id}.sceneworks.json")),
            serde_json::to_string_pretty(&json!({
                "id": id,
                "type": "image",
                "displayName": id,
                "createdAt": "2026-05-23T00:00:00Z",
                "file": {"path": format!("assets/images/{id}.png")},
                "status": {"favorite": false, "rating": 0, "rejected": false, "trashed": false},
                "recipe": {"mode": mode},
            }))
            .expect("json"),
        )
        .expect("sidecar");
    }

    // Default (all) scope returns both, each tagged with a derived origin.
    let (status, all) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/projects/{project_id}/assets"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let all = all.as_array().expect("all list");
    assert_eq!(all.len(), 2);
    assert!(all
        .iter()
        .any(|asset| asset["id"] == "char_test_1" && asset["origin"] == "character_studio"));

    // Library scope drops the Character Studio output.
    let (status, library) = request(
        app,
        "GET",
        &format!("/api/v1/projects/{project_id}/assets?scope=library"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let library = library.as_array().expect("library list");
    assert_eq!(library.len(), 1);
    assert_eq!(library[0]["id"], "img_studio_1");
    assert_eq!(library[0]["origin"], "image_studio");
}

#[tokio::test]
async fn create_training_job_resolves_plan_and_queues_lora_train() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");

    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let project_path = std::path::PathBuf::from(project["path"].as_str().unwrap());

    let (_, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "Portrait.PNG",
        "image/png",
        b"png-bytes",
    )
    .await;
    let asset_id = asset["id"].as_str().expect("asset id").to_owned();

    let (_, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Aurora set",
            "items": [{ "assetId": asset_id, "caption": { "text": "auroraStyle portrait" } }]
        }),
    )
    .await;
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();

    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = registry["targets"][0].clone();
    let target_id = target["id"].as_str().expect("target id").to_owned();
    let config = target["defaults"].clone();

    let (status, job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": target_id,
            "datasetId": dataset_id,
            "config": config,
            "outputName": "Aurora Style",
            "dryRun": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(job["type"], "lora_train");
    assert_eq!(job["status"], "queued");
    assert_eq!(job["requestedGpu"], "auto");
    assert_eq!(job["projectId"], project_id);
    assert_eq!(job["payload"]["dryRun"], true);

    let job_id = job["id"].as_str().expect("job id").to_owned();
    let private_payload = private_training_payload(&settings.data_dir, &job_id);
    let plan = &private_payload["plan"];
    // The resolved plan is self-referential and fully normalized in Rust.
    assert_eq!(plan["jobId"], job_id);
    assert_eq!(plan["provenance"]["sourceJobId"], job_id);
    assert_eq!(plan["target"]["targetId"], target_id);
    assert_eq!(plan["dataset"]["datasetId"], dataset_id);
    assert_eq!(plan["dataset"]["datasetVersion"], 1);
    assert_eq!(plan["dataset"]["items"].as_array().unwrap().len(), 1);
    let lora_id = plan["output"]["loraId"].as_str().expect("lora id");
    assert!(lora_id.starts_with("lora_"));
    assert_eq!(plan["output"]["fileName"], "aurora_style.safetensors");

    // Item image paths resolve under the dataset root on disk.
    let expected_image = project_path
        .join("training")
        .join("datasets")
        .join(&dataset_id)
        .join("images")
        .join("item_0001.png");
    assert_eq!(
        plan["dataset"]["items"][0]["imagePath"]
            .as_str()
            .expect("image path"),
        expected_image.display().to_string()
    );
    // The default target scope is `project`, so the adapter is written into
    // the project's LoRA store (not the shared data dir).
    assert_eq!(
        plan["output"]["outputDir"].as_str().expect("output dir"),
        project_path
            .join("loras")
            .join(lora_id)
            .display()
            .to_string()
    );
    // The submit-time manifest entry carries provenance for the LoRA that
    // registration will recompute and upsert on completion. The manifest path
    // itself is intentionally NOT persisted in the payload — it is recomputed
    // from trusted inputs at completion so a tampered payload cannot redirect
    // the write.
    assert_eq!(job["payload"]["manifestEntry"]["scope"], "project");
    assert_eq!(job["payload"]["manifestEntry"]["family"], "z-image");
    assert_eq!(
        job["payload"]["manifestEntry"]["source"]["path"],
        format!("loras/{lora_id}")
    );
    assert_eq!(
        job["payload"]["manifestEntry"]["provenance"]["datasetId"],
        dataset_id
    );
    assert_eq!(
        job["payload"]["manifestEntry"]["provenance"]["trainingJobId"],
        job_id
    );
    assert!(job["payload"].get("manifestPath").is_none());

    // The job is queued and visible to the queue/worker surface.
    let (status, queued) = request(
        app.clone(),
        "GET",
        "/api/v1/jobs?status=queued",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(queued[0]["id"], job_id);
    assert_eq!(queued[0]["type"], "lora_train");

    let (_, preset_registry) =
        request(app.clone(), "GET", "/api/v1/training/presets", Value::Null).await;
    let prodigy_preset = preset_registry["presets"]
        .as_array()
        .expect("preset array")
        .iter()
        .find(|preset| preset["id"] == "z_image_turbo_lora.character.prodigyopt.balanced")
        .expect("prodigy preset")
        .clone();
    let (status, preset_job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": target_id,
            "datasetId": dataset_id,
            "presetId": prodigy_preset["id"],
            "presetVersion": prodigy_preset["version"],
            "config": prodigy_preset["config"],
            "outputName": "Aurora Prodigy",
            "dryRun": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(
        preset_job["payload"]["plan"]["provenance"]["presetId"],
        "z_image_turbo_lora.character.prodigyopt.balanced"
    );
    assert_eq!(
        preset_job["payload"]["plan"]["provenance"]["presetName"],
        "Prodigy character (experimental)"
    );
    assert_eq!(
        preset_job["payload"]["plan"]["provenance"]["presetConfigSnapshot"]["learningRate"],
        1.0
    );
    assert_eq!(
        preset_job["payload"]["manifestEntry"]["provenance"]["presetId"],
        "z_image_turbo_lora.character.prodigyopt.balanced"
    );

    let (status, error) = request(
        app,
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": target_id,
            "datasetId": dataset_id,
            "presetId": "z_image_turbo_lora.character.prodigyopt.balanced",
            "presetVersion": 99,
            "config": prodigy_preset["config"],
            "outputName": "Aurora Prodigy",
            "dryRun": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
            error["detail"],
            "Training preset 'z_image_turbo_lora.character.prodigyopt.balanced' is version 2, but the request pinned version 99."
        );
}

#[tokio::test]
async fn create_training_job_rejects_unknown_target_and_missing_dataset() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let config = registry["targets"][0]["defaults"].clone();

    let (status, error) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": "not_a_target",
            "datasetId": "ds_missing",
            "config": config,
            "outputName": "Aurora"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(error["detail"]
        .as_str()
        .unwrap()
        .contains("Unknown training target"));

    let target_id = registry["targets"][0]["id"].as_str().unwrap().to_owned();
    let (status, error) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": target_id,
            "datasetId": "ds_missing",
            "config": registry["targets"][0]["defaults"].clone(),
            "outputName": "Aurora"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(error["detail"], "Training dataset not found");
}

/// The target catalog is client-visible capability metadata, but the API must
/// enforce it before it looks up or mutates a dataset. Every row changes one
/// field only and uses a missing dataset as a tripwire: a target-limit error
/// proves the shared request boundary ran before any training allocation.
#[tokio::test]
async fn create_training_job_returns_typed_target_capability_errors_before_allocation() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training limit boundary",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id");
    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = registry["targets"]
        .as_array()
        .expect("target list")
        .iter()
        .find(|target| target["id"] == "z_image_turbo_lora")
        .expect("Z-Image target");
    let target_id = target["id"].as_str().expect("target id");

    for (field, value, expected_kind) in [
        ("rank", json!(3), "below_minimum"),
        ("rank", json!(129), "above_maximum"),
        ("alpha", json!(0), "below_minimum"),
        ("alpha", json!(129), "above_maximum"),
        ("steps", json!(199), "below_minimum"),
        ("steps", json!(6001), "above_maximum"),
        ("batchSize", json!(0), "below_minimum"),
        ("batchSize", json!(5), "above_maximum"),
        ("resolution", json!(511), "unsupported_numeric_value"),
        ("resolution", json!(1025), "unsupported_numeric_value"),
        ("optimizer", json!("not-advertised"), "unsupported_value"),
    ] {
        let mut config = target["defaults"].clone();
        config[field] = value.clone();
        let (status, error) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/projects/{project_id}/training/jobs"),
            json!({
                "targetId": target_id,
                "datasetId": "ds_missing",
                "config": config,
                "outputName": "Rejected before allocation",
                "dryRun": true
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{field}={value}");
        assert_eq!(error["code"], "training_target_limit", "{field}={value}");
        assert_eq!(error["context"]["field"], field, "{field}={value}");
        assert_eq!(error["context"]["kind"], expected_kind, "{field}={value}");
    }

    let (status, jobs) = request(app, "GET", "/api/v1/jobs?status=queued", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert!(jobs.as_array().expect("queued job list").is_empty());
}

/// sc-24826 (epic 2123 E6): `advanced.weightNoiseSigma` is validated at the API boundary with a
/// field-level error — negative, above the shared limit, non-numeric, or combined with a full
/// fine-tune — before any dataset lookup. An in-range value passes validation (and then hits the
/// missing-dataset tripwire).
#[tokio::test]
async fn create_training_job_rejects_out_of_range_weight_noise_with_a_field_error() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Weight noise boundary",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id");
    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = registry["targets"]
        .as_array()
        .expect("target list")
        .iter()
        .find(|target| target["id"] == "z_image_turbo_lora")
        .expect("Z-Image target")
        .clone();
    let path = format!("/api/v1/projects/{project_id}/training/jobs");
    let submit = |sigma: Value, network_type: &str| {
        let mut config = target["defaults"].clone();
        config["advanced"]["weightNoiseSigma"] = sigma;
        config["advanced"]["networkType"] = json!(network_type);
        request(
            app.clone(),
            "POST",
            &path,
            json!({
                "targetId": "z_image_turbo_lora",
                "datasetId": "ds_missing",
                "config": config,
                "outputName": "Weight noise",
                "dryRun": true
            }),
        )
    };

    let above = sceneworks_core::training::WEIGHT_NOISE_SIGMA_MAX + 0.001;
    for (sigma, network_type) in [
        (json!(-0.01), "lora"),
        (json!(above), "lora"),
        (json!("0.0125"), "lora"),
        (json!(0.0125), "full"),
    ] {
        let (status, error) = submit(sigma.clone(), network_type).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{sigma}/{network_type}");
        assert_eq!(
            error["code"], "training_field_error",
            "{sigma}/{network_type}"
        );
        assert_eq!(
            error["context"]["field"], "weightNoiseSigma",
            "{sigma}/{network_type}"
        );
    }

    // In-range values pass validation: since sc-24827 the Z-Image trainer declares weight noise
    // on both platforms, and the targets endpoint advertises it. (A target without the flag is a
    // submit-time field error — pinned in the core `adapter_noise_is_gated_on_the_target_flags`.)
    assert_eq!(
        target["limits"]["supportsWeightNoise"].as_bool(),
        Some(true),
        "the targets endpoint advertises weight-noise support"
    );
    for sigma in [
        json!(0),
        json!(0.0125),
        json!(sceneworks_core::training::WEIGHT_NOISE_SIGMA_MAX),
    ] {
        let (status, error) = submit(sigma.clone(), "lora").await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{sigma}: {error}");
        assert_eq!(error["detail"], "Training dataset not found", "{sigma}");
    }
}

/// sc-25213 (e): the de-distill training adapter round-trips through the API boundary. The
/// targets endpoint advertises `supportsTrainingAdapter` on Z-Image-Turbo; the presets' `v2-default`
/// and both picker versions pass validation (then hit the missing-dataset tripwire); an unknown
/// version or repo is a field error naming the key, before any dataset lookup.
#[tokio::test]
async fn create_training_job_validates_the_training_adapter_selection() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training adapter boundary",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id");
    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = registry["targets"]
        .as_array()
        .expect("target list")
        .iter()
        .find(|target| target["id"] == "z_image_turbo_lora")
        .expect("Z-Image target")
        .clone();
    assert_eq!(
        target["limits"]["supportsTrainingAdapter"].as_bool(),
        Some(true),
        "the targets endpoint advertises training-adapter support"
    );
    let path = format!("/api/v1/projects/{project_id}/training/jobs");
    let submit = |repo: &str, version: &str| {
        let mut config = target["defaults"].clone();
        config["advanced"]["trainingAdapterRepo"] = json!(repo);
        config["advanced"]["trainingAdapterVersion"] = json!(version);
        request(
            app.clone(),
            "POST",
            &path,
            json!({
                "targetId": "z_image_turbo_lora",
                "datasetId": "ds_missing",
                "config": config,
                "outputName": "Training adapter",
                "dryRun": true
            }),
        )
    };
    let repo = "ostris/zimage_turbo_training_adapter";
    for version in ["v1", "v2", "v2-default"] {
        let (status, error) = submit(repo, version).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{version}: {error}");
        assert_eq!(error["detail"], "Training dataset not found", "{version}");
    }
    for (repo, version, field) in [
        (repo, "v9", "trainingAdapterVersion"),
        ("someone/else", "v2", "trainingAdapterRepo"),
    ] {
        let (status, error) = submit(repo, version).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{repo}/{version}");
        assert_eq!(error["code"], "training_field_error", "{repo}/{version}");
        assert_eq!(error["context"]["field"], field, "{repo}/{version}");
    }
}

/// SW-F369: the MiniMax-H3-Image targets (text-to-image and edit) advertise
/// `supportsTrainingAdapter`, both H3 adapters — ostris' (the presets' default) and Fizgig's —
/// pass validation (`v1`, and blank; then hit the missing-dataset tripwire), and each base's
/// adapter on the other base's target is a field error on `trainingAdapterRepo` before any dataset
/// lookup.
#[tokio::test]
async fn minimax_h3_image_targets_accept_only_their_own_training_adapter() {
    use sceneworks_core::training::training_adapter::{
        MINIMAX_H3_IMAGE_TRAINING_ADAPTER_REPO as FIZGIG,
        MINIMAX_H3_OSTRIS_TRAINING_ADAPTER_REPO as OSTRIS,
        ZIMAGE_TURBO_TRAINING_ADAPTER_REPO as ZIMAGE,
    };
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"H3 training adapter boundary",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id");
    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = |id: &str| {
        registry["targets"]
            .as_array()
            .expect("target list")
            .iter()
            .find(|target| target["id"] == id)
            .unwrap_or_else(|| panic!("{id} target"))
            .clone()
    };
    let path = format!("/api/v1/projects/{project_id}/training/jobs");
    let submit = |target: Value, repo: &str, version: &str| {
        let mut config = target["defaults"].clone();
        config["advanced"]["trainingAdapterRepo"] = json!(repo);
        config["advanced"]["trainingAdapterVersion"] = json!(version);
        request(
            app.clone(),
            "POST",
            &path,
            json!({
                "targetId": target["id"],
                "datasetId": "ds_missing",
                "config": config,
                "outputName": "H3 training adapter",
                "licenseAcknowledged": true,
                "dryRun": true
            }),
        )
    };
    for id in ["minimax_h3_image_lora", "minimax_h3_image_edit_lora"] {
        let h3 = target(id);
        assert_eq!(
            h3["limits"]["supportsTrainingAdapter"].as_bool(),
            Some(true),
            "{id} advertises training-adapter support"
        );
        for repo in [OSTRIS, FIZGIG] {
            for version in ["v1", ""] {
                let (status, error) = submit(h3.clone(), repo, version).await;
                assert_eq!(
                    status,
                    StatusCode::NOT_FOUND,
                    "{id}/{repo}/{version}: {error}"
                );
                assert_eq!(error["detail"], "Training dataset not found", "{id}");
            }
            let (status, error) = submit(h3.clone(), repo, "v2").await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{id}/{repo}: {error}");
            assert_eq!(error["context"]["field"], "trainingAdapterVersion", "{id}");
        }
        let (status, error) = submit(h3, ZIMAGE, "v2").await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{id}: {error}");
        assert_eq!(error["code"], "training_field_error", "{id}");
        assert_eq!(error["context"]["field"], "trainingAdapterRepo", "{id}");
    }
    for repo in [OSTRIS, FIZGIG] {
        let (status, error) = submit(target("z_image_turbo_lora"), repo, "v1").await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{repo}: {error}");
        assert_eq!(error["context"]["field"], "trainingAdapterRepo");
    }
}

/// sc-25213 (finding 5): a REAL run whose selected de-distill adapter is not installed is refused at
/// submit with a field error on `trainingAdapterVersion` (the worker's own check stays as defence in
/// depth); installing exactly that version's file clears it, and installing only the OTHER version
/// does not. Mutation: drop the API install check ⇒ the first submit queues ⇒ red.
#[tokio::test]
async fn real_run_refuses_an_uninstalled_training_adapter_with_a_field_error() {
    use sceneworks_core::training::training_adapter::{
        ZIMAGE_TURBO_TRAINING_ADAPTER_V1 as V1, ZIMAGE_TURBO_TRAINING_ADAPTER_V2 as V2,
    };
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");
    seed_installed_base_model(&settings.data_dir);
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Adapter install gate",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let (_, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "Portrait.PNG",
        "image/png",
        b"png-bytes",
    )
    .await;
    let asset_id = asset["id"].as_str().expect("asset id").to_owned();
    let (_, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Aurora set",
            "items": [{ "assetId": asset_id, "caption": { "text": "auroraStyle portrait" } }]
        }),
    )
    .await;
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = registry["targets"]
        .as_array()
        .expect("targets")
        .iter()
        .find(|target| target["id"] == "z_image_turbo_lora")
        .expect("Z-Image target")
        .clone();
    let mut config = target["defaults"].clone();
    config["advanced"]["trainingAdapterRepo"] = json!("ostris/zimage_turbo_training_adapter");
    config["advanced"]["trainingAdapterVersion"] = json!("v2-default");
    let jobs_path = format!("/api/v1/projects/{project_id}/training/jobs");
    let submit = || {
        request(
            app.clone(),
            "POST",
            &jobs_path,
            json!({
                "targetId": "z_image_turbo_lora",
                "datasetId": dataset_id,
                "config": config,
                "outputName": "Aurora Style",
                "dryRun": false
            }),
        )
    };
    let hub = sceneworks_core::hf_home::huggingface_hub_cache_dir(&settings.data_dir);
    let install = |model: &sceneworks_core::training::depth_anchoring::AuxTrainingModel| {
        let snapshot = hub
            .join(format!("models--{}", model.repo.replace('/', "--")))
            .join("snapshots")
            .join(model.revision);
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(snapshot.join(model.file), b"weights").unwrap();
    };

    let refused = |status: StatusCode, error: &Value| {
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert_eq!(error["code"], "training_field_error", "{error}");
        assert_eq!(
            error["context"]["field"], "trainingAdapterVersion",
            "{error}"
        );
        assert!(error["detail"].as_str().unwrap().contains(V2.id), "{error}");
    };
    let (status, error) = submit().await;
    refused(status, &error);
    // Only v1 installed: the plan's v2 is still missing.
    install(&V1);
    let (status, error) = submit().await;
    refused(status, &error);
    install(&V2);
    let (status, job) = submit().await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(
        job["payload"]["plan"]["config"]["advanced"]["trainingAdapterVersion"],
        "v2-default"
    );
}

/// sc-24827 (epic 2123 E6): `advanced.gradientNoiseEta` / `gradientNoiseGamma` are validated at
/// the API boundary with field-level errors — negative, above the shared limit, non-numeric, or
/// (eta) combined with a full fine-tune — before any dataset lookup. In-range values pass
/// validation (and then hit the missing-dataset tripwire).
#[tokio::test]
async fn create_training_job_rejects_out_of_range_gradient_noise_with_a_field_error() {
    use sceneworks_core::training::{
        GRADIENT_NOISE_ETA_KEY, GRADIENT_NOISE_ETA_MAX, GRADIENT_NOISE_GAMMA_KEY,
        GRADIENT_NOISE_GAMMA_MAX,
    };
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Gradient noise boundary",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id");
    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = registry["targets"]
        .as_array()
        .expect("target list")
        .iter()
        .find(|target| target["id"] == "z_image_turbo_lora")
        .expect("Z-Image target")
        .clone();
    let path = format!("/api/v1/projects/{project_id}/training/jobs");
    let submit = |key: &str, value: Value, network_type: &str| {
        let mut config = target["defaults"].clone();
        config["advanced"][key] = value;
        config["advanced"]["networkType"] = json!(network_type);
        request(
            app.clone(),
            "POST",
            &path,
            json!({
                "targetId": "z_image_turbo_lora",
                "datasetId": "ds_missing",
                "config": config,
                "outputName": "Gradient noise",
                "dryRun": true
            }),
        )
    };

    for (key, value, network_type) in [
        (GRADIENT_NOISE_ETA_KEY, json!(-0.01), "lora"),
        (
            GRADIENT_NOISE_ETA_KEY,
            json!(GRADIENT_NOISE_ETA_MAX + 0.001),
            "lora",
        ),
        (GRADIENT_NOISE_ETA_KEY, json!("0.01"), "lora"),
        (GRADIENT_NOISE_ETA_KEY, json!(0.01), "full"),
        (GRADIENT_NOISE_GAMMA_KEY, json!(-0.5), "lora"),
        (
            GRADIENT_NOISE_GAMMA_KEY,
            json!(GRADIENT_NOISE_GAMMA_MAX + 0.001),
            "lora",
        ),
    ] {
        let (status, error) = submit(key, value.clone(), network_type).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{key}={value}/{network_type}"
        );
        assert_eq!(error["code"], "training_field_error", "{key}={value}");
        assert_eq!(error["context"]["field"], key, "{key}={value}");
    }

    for (key, value) in [
        (GRADIENT_NOISE_ETA_KEY, json!(0)),
        (GRADIENT_NOISE_ETA_KEY, json!(GRADIENT_NOISE_ETA_MAX)),
        (GRADIENT_NOISE_GAMMA_KEY, json!(0.55)),
        (GRADIENT_NOISE_GAMMA_KEY, json!(GRADIENT_NOISE_GAMMA_MAX)),
    ] {
        let (status, error) = submit(key, value.clone(), "lora").await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{key}={value}: {error}");
        assert_eq!(
            error["detail"], "Training dataset not found",
            "{key}={value}"
        );
    }
}

/// sc-2127 (epic 2123 E6): `advanced.resolutionBuckets` is validated at the API boundary with a
/// field-level error — an empty list, a non-positive repeat, an off-stride or unsupported
/// resolution, a duplicate — before any dataset lookup. A well-formed 16:4:1 list passes validation
/// (and then hits the missing-dataset tripwire).
#[tokio::test]
async fn create_training_job_rejects_malformed_resolution_buckets_with_a_field_error() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Resolution bucket boundary",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id");
    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = registry["targets"]
        .as_array()
        .expect("target list")
        .iter()
        .find(|target| target["id"] == "z_image_turbo_lora")
        .expect("Z-Image target")
        .clone();
    let path = format!("/api/v1/projects/{project_id}/training/jobs");
    let submit = |buckets: Value| {
        let mut config = target["defaults"].clone();
        config["advanced"]["resolutionBuckets"] = buckets;
        request(
            app.clone(),
            "POST",
            &path,
            json!({
                "targetId": "z_image_turbo_lora",
                "datasetId": "ds_missing",
                "config": config,
                "outputName": "Resolution buckets",
                "dryRun": true
            }),
        )
    };

    for buckets in [
        json!([]),
        json!([{ "resolution": 512, "repeats": 0 }]),
        json!([{ "resolution": 512, "repeats": -4 }]),
        json!([{ "resolution": 500, "repeats": 1 }]),
        json!([{ "resolution": 1536, "repeats": 1 }]),
        json!([{ "resolution": 512, "repeats": 1 }, { "resolution": 512, "repeats": 2 }]),
    ] {
        let (status, error) = submit(buckets.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{buckets}: {error}");
        assert_eq!(error["code"], "training_field_error", "{buckets}");
        assert_eq!(error["context"]["field"], "resolutionBuckets", "{buckets}");
    }

    let (status, error) = submit(json!([
        { "resolution": 512, "repeats": 16 },
        { "resolution": 768, "repeats": 4 },
        { "resolution": 1024, "repeats": 1 },
    ]))
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{error}");
    assert_eq!(error["detail"], "Training dataset not found");
    assert_eq!(target["limits"]["supportsResolutionBuckets"], json!(true));

    // sc-2127 review: LTX-2.5's trainer declares no bucket support on either platform, so the
    // targets endpoint withholds the flag and a bucket list there is refused at submit with the
    // field error — never queued for the worker preflight to refuse.
    let ltx25 = registry["targets"]
        .as_array()
        .expect("target list")
        .iter()
        .find(|target| target["id"] == "ltx_2_5_video_lora")
        .expect("LTX-2.5 target")
        .clone();
    assert!(ltx25["limits"].get("supportsResolutionBuckets").is_none());
    let mut config = ltx25["defaults"].clone();
    config["advanced"]["resolutionBuckets"] = json!([
        { "resolution": ltx25["limits"]["resolutions"][0].clone(), "repeats": 2 },
    ]);
    let (status, error) = request(
        app.clone(),
        "POST",
        &path,
        json!({
            "targetId": "ltx_2_5_video_lora",
            "datasetId": "ds_missing",
            "config": config,
            "outputName": "Resolution buckets",
            "dryRun": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "training_field_error");
    assert_eq!(error["context"]["field"], "resolutionBuckets");
}

/// sc-24828 (epic 2123 E6): the subject-masked-loss keys are validated at the API boundary with a
/// field-level error naming the offending key — a non-boolean toggle, a background weight outside
/// [0, max], a subject weight outside (0, max] — before any dataset lookup. In-range values pass
/// validation (and then hit the missing-dataset tripwire).
#[tokio::test]
async fn create_training_job_rejects_out_of_range_subject_mask_weights_with_a_field_error() {
    use sceneworks_core::training::SUBJECT_MASK_WEIGHT_MAX;
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Subject mask boundary",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id");
    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = registry["targets"]
        .as_array()
        .expect("target list")
        .iter()
        .find(|target| target["id"] == "z_image_turbo_lora")
        .expect("Z-Image target")
        .clone();
    let path = format!("/api/v1/projects/{project_id}/training/jobs");
    let submit = |toggle: Value, background: Value, subject: Value| {
        let mut config = target["defaults"].clone();
        config["advanced"]["subjectMaskLoss"] = toggle;
        config["advanced"]["subjectMaskBackgroundWeight"] = background;
        config["advanced"]["subjectMaskSubjectWeight"] = subject;
        request(
            app.clone(),
            "POST",
            &path,
            json!({
                "targetId": "z_image_turbo_lora",
                "datasetId": "ds_missing",
                "config": config,
                "outputName": "Subject mask",
                "dryRun": true
            }),
        )
    };

    for (toggle, background, subject, field) in [
        (json!("on"), json!(0.1), json!(1), "subjectMaskLoss"),
        (
            json!(true),
            json!(-0.1),
            json!(1),
            "subjectMaskBackgroundWeight",
        ),
        (
            json!(true),
            json!(SUBJECT_MASK_WEIGHT_MAX + 0.1),
            json!(1),
            "subjectMaskBackgroundWeight",
        ),
        (
            json!(true),
            json!(0.1),
            json!(0),
            "subjectMaskSubjectWeight",
        ),
        (
            json!(true),
            json!(0.1),
            json!(SUBJECT_MASK_WEIGHT_MAX + 0.1),
            "subjectMaskSubjectWeight",
        ),
        (
            json!(true),
            json!(0.1),
            json!("1"),
            "subjectMaskSubjectWeight",
        ),
    ] {
        let (status, error) = submit(toggle.clone(), background.clone(), subject.clone()).await;
        let case = format!("{toggle}/{background}/{subject}");
        assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: {error}");
        assert_eq!(error["code"], "training_field_error", "{case}");
        assert_eq!(error["context"]["field"], field, "{case}");
    }

    for (background, subject) in [
        (json!(0), json!(1)),
        (json!(SUBJECT_MASK_WEIGHT_MAX), json!(0.5)),
    ] {
        let (status, error) = submit(json!(true), background.clone(), subject.clone()).await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "{background}/{subject}: {error}"
        );
        assert_eq!(error["detail"], "Training dataset not found");
    }

    // sc-24828 review: the targets endpoint advertises subject-masked loss per target, and a
    // target that does not (LTX-2.5 — its trainers train from prepared latent bundles) refuses it at
    // submit with the `subjectMaskLoss` field error instead of queueing a job the worker refuses.
    let targets = registry["targets"].as_array().expect("target list");
    let advertises = |id: &str| {
        targets
            .iter()
            .find(|target| target["id"] == id)
            .unwrap_or_else(|| panic!("{id} target"))["limits"]["supportsSubjectMaskLoss"]
            == json!(true)
    };
    assert!(advertises("z_image_turbo_lora"));
    assert!(!advertises("ltx_2_5_video_lora"));
    assert!(!advertises("krea_2_control"));
    let ltx25 = targets
        .iter()
        .find(|target| target["id"] == "ltx_2_5_video_lora")
        .expect("LTX-2.5 target")
        .clone();
    let mut config = ltx25["defaults"].clone();
    config["advanced"]["subjectMaskLoss"] = json!(true);
    let (status, error) = request(
        app.clone(),
        "POST",
        &path,
        json!({
            "targetId": "ltx_2_5_video_lora",
            "datasetId": "ds_missing",
            "config": config,
            "outputName": "Subject mask",
            "dryRun": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "training_field_error");
    assert_eq!(error["context"]["field"], "subjectMaskLoss");
}

#[tokio::test]
async fn create_training_job_queues_real_run_when_not_dry_run() {
    // A training base must be bound to the bytes selected by its pinned revision. Serve only the
    // dense training tier: admission must not silently attest the q4 generation default.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("pinned metadata listener");
    let address = listener.local_addr().expect("listener address");
    let metadata = axum::Router::new().fallback(|| async {
        axum::Json(json!([{
            "type": "file",
            "path": "bf16/transformer/weights.safetensors",
            "size": 1,
            "lfs": { "oid": "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881" }
        }]))
    });
    let metadata_server = tokio::spawn(async move {
        axum::serve(listener, metadata)
            .await
            .expect("pinned metadata server");
    });
    let endpoint = format!("http://{address}");
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let hub = temp_dir.path().join("hub");
    let hub_string = hub.display().to_string();
    let _env = HfCacheEnvGuard::set(&[
        ("HF_HUB_CACHE", &hub_string),
        ("HUGGINGFACE_HUB_CACHE", ""),
        ("HF_HOME", ""),
        ("SCENEWORKS_HUGGINGFACE_BASE_URL", &endpoint),
    ]);
    let settings = test_settings(&temp_dir);
    let repo_root = huggingface_repo_cache_path(&settings.data_dir, "SceneWorks/z-image-turbo-mlx")
        .expect("pinned publisher cache root");
    let bf16 = repo_root.join("snapshots/bb2bc9893b3c49ae96c813350775f791a2e8bc80/bf16");
    std::fs::create_dir_all(bf16.join("transformer")).expect("dense backbone");
    std::fs::create_dir_all(bf16.join("text_encoder")).expect("text encoder");
    std::fs::create_dir_all(bf16.join("vae")).expect("vae");
    std::fs::write(bf16.join("transformer/weights.safetensors"), b"x")
        .expect("pinned fixture bytes");
    let (app, state) = crate::create_app_with_state(settings.clone()).expect("app creates");
    *state.test_hooks.huggingface_base_url.lock() = Some(endpoint.clone());
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (_, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "Portrait.PNG",
        "image/png",
        b"png-bytes",
    )
    .await;
    let asset_id = asset["id"].as_str().expect("asset id").to_owned();

    let (_, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Aurora set",
            "items": [{ "assetId": asset_id, "caption": { "text": "auroraStyle portrait" } }]
        }),
    )
    .await;
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();

    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = registry["targets"][0].clone();
    let target_id = target["id"].as_str().expect("target id").to_owned();
    let config = target["defaults"].clone();

    // Real execution exists (story 1417): a non-dry-run job resolves the same
    // plan and queues for the worker's Z-Image LoRA kernel.
    let (status, job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": target_id,
            "datasetId": dataset_id,
            "config": config,
            "outputName": "Aurora Style",
            "dryRun": false
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "lora_train");
    assert_eq!(job["status"], "queued");
    assert_eq!(job["payload"]["dryRun"], false);
    // The plan is resolved and embedded just like the dry-run path.
    assert_eq!(job["payload"]["plan"]["planVersion"], 1);
    assert_eq!(job["payload"]["plan"]["target"]["kernel"], "z_image_lora");

    let job_id = job["id"].as_str().expect("job id").to_owned();
    let connection = rusqlite::Connection::open(&settings.jobs_db_path).expect("jobs db opens");
    let binding_json: String = connection
        .query_row(
            "SELECT portable_model_binding_json FROM jobs WHERE id = ?1",
            [&job_id],
            |row| row.get(0),
        )
        .expect("real training job has a portable binding");
    let binding: Value = serde_json::from_str(&binding_json).expect("binding JSON");
    let routes = binding["routes"].as_object().expect("frozen worker routes");
    assert!(!routes.is_empty());
    for route in routes.values() {
        let model = route["models"]
            .as_array()
            .and_then(|models| {
                models
                    .iter()
                    .find(|model| model["modelId"] == "z_image_turbo")
            })
            .expect("training base model slot");
        assert_eq!(model["tier"], "bf16", "training loads the dense tier");
        assert_eq!(model["variant"], "bf16");
    }
    metadata_server.abort();
    let (status, queued) = request(
        app.clone(),
        "GET",
        "/api/v1/jobs?status=queued",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(queued[0]["id"], job_id);
    assert_eq!(queued[0]["type"], "lora_train");
}

/// Only Iris finishes a cancel durably (epic sc-25678, E8): a canceled NON-Iris run registers
/// nothing even when its result claims an export and the adapter file exists.
#[tokio::test]
async fn canceled_non_iris_training_job_registers_nothing_even_when_marked_exported() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let (job_id, output_dir, adapter_path) =
        submit_real_training_job(app.clone(), &project_id, &settings.data_dir).await;
    let claim = claim_training_job(&app, &job_id).await;
    std::fs::create_dir_all(&output_dir).expect("output dir creates");
    write_test_safetensors(&adapter_path);

    let (status, canceled) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "canceled",
                "stage": "canceled",
                "progress": 1,
                "message": "canceled",
                "workerId": TEST_TRAINING_WORKER_ID,
                "result": {
                    "outputPath": adapter_path.display().to_string(),
                    "trainedArtifactExported": true
                }
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{canceled}");
    assert_eq!(canceled["status"], "canceled");
    assert!(
        canceled["result"].get("loraRegistered").is_none(),
        "a non-Iris cancel registers nothing: {canceled}"
    );
}

#[tokio::test]
async fn completed_training_job_registers_lora_with_provenance() {
    let _env = isolate_hf_cache(); // hermetic: resolve the seeded base under the tempdir, never a dev's real HF cache (sc-13834/sc-13860)
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (job_id, output_dir, adapter_path) =
        submit_real_training_job(app.clone(), &project_id, &settings.data_dir).await;
    let claim = claim_training_job(&app, &job_id).await;

    // The worker writes the final adapter into the resolved output dir before
    // it reports completion, alongside step checkpoints it does not clean up.
    // Registration must pick the declared final adapter, not a checkpoint.
    std::fs::create_dir_all(&output_dir).expect("output dir creates");
    write_test_safetensors(&adapter_path);
    let final_name = adapter_path
        .file_name()
        .and_then(|name| name.to_str())
        .expect("final adapter name")
        .to_owned();
    let stem = adapter_path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .expect("adapter stem");
    write_test_safetensors(&output_dir.join(format!("{stem}-step000250.safetensors")));

    let (status, completed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "completed",
                "stage": "completed",
                "progress": 1,
                "message": "Trained LoRA saved.",
                "workerId": TEST_TRAINING_WORKER_ID,
                "result": { "outputPath": adapter_path.display().to_string() }
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(completed["status"], "completed");
    // The registration outcome is folded into the job result so it is
    // observable (rather than silently dropped on failure).
    assert_eq!(completed["result"]["loraRegistered"], true);
    assert!(completed["result"]["loraId"]
        .as_str()
        .is_some_and(|id| id.starts_with("lora_")));
    assert!(completed["result"]["loraManifestPath"]
        .as_str()
        .is_some_and(|path| path.ends_with("manifest.jsonc")));

    // The trained adapter is now a normal, installed, project-scoped LoRA.
    let (status, loras) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/loras?projectId={project_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let entry = loras
        .as_array()
        .expect("loras array")
        .iter()
        .find(|item| item["name"] == json!("Aurora Style"))
        .expect("trained LoRA appears in catalog")
        .clone();
    assert_eq!(entry["scope"], "project");
    assert_eq!(entry["family"], "z-image");
    assert_eq!(entry["baseModel"], "z_image_turbo");
    assert_eq!(entry["triggerWords"], json!(["auroraStyle"]));
    assert_eq!(entry["installState"], "installed");
    // The final adapter is registered, not the step checkpoint that shares
    // the output directory.
    assert_eq!(entry["files"], json!([final_name]));
    // installedPath resolves to the trained adapter's directory (the same
    // convention as imported LoRAs), and the adapter file lives under it.
    let lora_id = entry["id"].as_str().expect("lora id");
    let installed_path = entry["installedPath"].as_str().expect("installed path");
    assert!(
        installed_path.contains(lora_id),
        "installed path {installed_path} should point at the trained adapter dir"
    );
    assert!(adapter_path.exists());
    assert_eq!(entry["source"]["provider"], "training");
    assert_eq!(entry["provenance"]["trainingJobId"], job_id);
    assert!(entry["provenance"]["configSnapshot"].is_object());

    // Provenance survives an app restart (manifest is on disk).
    let reloaded = create_app(settings).expect("app reloads");
    let (status, loras) = request(
        reloaded,
        "GET",
        &format!("/api/v1/loras?projectId={project_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(loras
        .as_array()
        .expect("loras array")
        .iter()
        .any(|item| item["name"] == json!("Aurora Style")
            && item["provenance"]["trainingJobId"] == json!(job_id)));
}

/// A completed MOSS run enters the existing adapter library with the exact checkpoint, method and
/// serialized product controls intact. Mutation: drop MOSS provenance, register a generic family, or
/// lose fractional alpha/module selection ⇒ red.
#[tokio::test]
async fn completed_moss_lokr_registers_exact_provenance_for_library_selection() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    seed_pinned_training_base_fixture(&settings.data_dir, "moss_image_base");
    let app = create_app(settings.clone()).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project_with_request(app.clone(), &"MOSS Library", request)
            .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let (_, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "moss.png",
        "image/png",
        b"png-bytes",
    )
    .await;
    let (_, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "MOSS set",
            "items": [{ "assetId": asset["id"], "caption": { "text": "mossStyle portrait" } }]
        }),
    )
    .await;
    let (_, targets) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = targets["targets"]
        .as_array()
        .expect("targets")
        .iter()
        .find(|target| target["id"] == "moss_image_base_lora")
        .expect("MOSS Base target");
    let mut config = target["defaults"].clone();
    config["alpha"] = json!(0.5);
    config["triggerWord"] = json!("mossStyle");
    config["advanced"]["networkType"] = json!("lokr");
    config["advanced"]["decomposeFactor"] = json!(4);
    config["advanced"]["loraTargetModules"] = json!(["q", "layers.0.proj.ffn_up_gate"]);
    let (status, job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": "moss_image_base_lora",
            "datasetId": dataset["id"],
            "config": config,
            "outputName": "MOSS Base LoKr",
            "dryRun": false
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let job_id = job["id"].as_str().expect("job id").to_owned();
    let output_dir = private_training_output_dir(&settings.data_dir, &job_id);
    let adapter_path = output_dir.join(
        job["payload"]["plan"]["output"]["fileName"]
            .as_str()
            .expect("output file"),
    );
    let claim = claim_training_job_as_mlx_worker(&app, &job_id).await;
    std::fs::create_dir_all(&output_dir).expect("output dir creates");
    write_test_safetensors(&adapter_path);
    let (status, completed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "completed", "stage": "completed", "progress": 1,
                "message": "MOSS LoKr saved.", "workerId": TEST_TRAINING_WORKER_ID,
                "result": { "outputPath": adapter_path.display().to_string() }
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{completed}");
    assert_eq!(completed["result"]["loraRegistered"], true);
    let (_, loras) = request(
        app,
        "GET",
        &format!("/api/v1/loras?projectId={project_id}"),
        Value::Null,
    )
    .await;
    let entry = loras
        .as_array()
        .expect("library")
        .iter()
        .find(|entry| entry["name"] == "MOSS Base LoKr")
        .expect("completed MOSS adapter appears in the library");
    // Exercise the campaign's actual library resolver on this real API result.
    // Windows canonical output paths carry a verbatim prefix while the API's
    // installed directory can retain its ordinary path and mixed separators.
    #[cfg(all(
        feature = "worker-test-support",
        any(
            target_os = "macos",
            all(not(target_os = "macos"), feature = "backend-candle")
        )
    ))]
    assert_eq!(
        super::moss_training_acceptance::resolve_training_library_adapter(entry, &adapter_path)
            .unwrap(),
        std::fs::canonicalize(&adapter_path).unwrap()
    );
    assert_eq!(entry["family"], "moss-image");
    assert_eq!(entry["baseModel"], "moss_image_base");
    assert_eq!(entry["networkType"], "lokr");
    assert_eq!(
        entry["provenance"]["baseModelRepo"],
        "OpenMOSS-Team/MOSS-Image-Base"
    );
    assert_eq!(entry["source"]["provider"], "training");
    assert_eq!(entry["provenance"]["trainingJobId"], job_id);
    assert_eq!(entry["provenance"]["configSnapshot"]["alpha"], 0.5);
    assert_eq!(
        entry["provenance"]["configSnapshot"]["advanced"]["loraTargetModules"],
        json!(["q", "layers.0.proj.ffn_up_gate"])
    );
}

fn seed_installed_wan_i2v_a14b_training_base(data_dir: &std::path::Path) {
    #[cfg(target_os = "macos")]
    {
        // Admission also freezes the mandatory Wan Lightning high/low pair. Seed the complete
        // pinned declaration before adding the native trainer's dual-expert tier layout.
        seed_pinned_training_base_fixture(data_dir, "wan_2_2_i2v_14b");
        let snapshot = materialize_snapshot(
            data_dir,
            "SceneWorks/wan2.2-i2v-a14b-mlx",
            "c6c786170031eccc3a1fac0f98f1ad4ff988271e",
        );
        seed_wan_mlx_tier(&snapshot.join("bf16"), true);
    }

    #[cfg(not(target_os = "macos"))]
    {
        // The off-Mac trainer reads the pinned upstream Diffusers snapshot. A
        // managed install marker alone cannot provide the exact file closure
        // required by portable admission.
        let repo = "Wan-AI/Wan2.2-I2V-A14B-Diffusers";
        let revision = "596658fd9ca6b7b71d5057529bbf319ecbc61d74";
        let cache = huggingface_repo_cache_path(data_dir, repo).expect("Wan cache path");
        let snapshot = cache.join("snapshots").join(revision);
        std::fs::create_dir_all(cache.join("refs")).expect("Wan refs dir");
        std::fs::write(cache.join("refs/main"), revision).expect("Wan pinned ref");
        std::fs::create_dir_all(snapshot.join("transformer")).expect("Wan transformer dir");
        std::fs::write(snapshot.join("model_index.json"), b"{}").expect("Wan model index");
        std::fs::write(
            snapshot.join("transformer/diffusion_pytorch_model.safetensors"),
            b"fixture",
        )
        .expect("Wan model weights");
    }
}

async fn claim_wan_i2v_a14b_training_job(
    app: &axum::Router,
    job_id: &str,
) -> sceneworks_core::attempt_staging::AttemptClaim {
    #[cfg(target_os = "macos")]
    let route = TestPortableRoute::MlxMacos;
    #[cfg(not(target_os = "macos"))]
    let route = TestPortableRoute::CandleLinux;
    #[cfg(target_os = "macos")]
    let capabilities = &["gpu", "lora_train", "lora_train_execute"][..];
    #[cfg(not(target_os = "macos"))]
    let capabilities = &["gpu", "candle", "lora_train", "lora_train_execute"][..];
    claim_job_as_worker_on_route(app, job_id, TEST_TRAINING_WORKER_ID, capabilities, route).await
}

#[tokio::test]
async fn wan_a14b_registration_requires_and_registers_both_expert_files() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    seed_installed_wan_i2v_a14b_training_base(&settings.data_dir);
    let app = create_app(settings.clone()).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Wan Experts Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id");
    let (_, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "Portrait.PNG",
        "image/png",
        b"png-bytes",
    )
    .await;
    let (_, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Wan expert set",
            "items": [{
                "assetId": asset["id"],
                "caption": { "text": "wanSubject portrait" }
            }]
        }),
    )
    .await;
    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = registry["targets"]
        .as_array()
        .expect("targets")
        .iter()
        .find(|target| target["baseModel"] == "wan_2_2_i2v_14b")
        .expect("Wan I2V A14B target")
        .clone();

    let (status, missing_job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": target["id"],
            "datasetId": dataset["id"],
            "config": target["defaults"],
            "outputName": "Wan Missing",
            "dryRun": false
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{missing_job}");
    let missing_job_id = missing_job["id"].as_str().expect("missing job id");
    let missing_claim = claim_wan_i2v_a14b_training_job(&app, missing_job_id).await;
    let missing_output_dir = private_training_output_dir(&settings.data_dir, missing_job_id);
    std::fs::create_dir_all(&missing_output_dir).expect("missing output dir creates");
    write_test_safetensors(&missing_output_dir.join("wan_missing.high_noise.safetensors"));
    let (status, missing_completed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{missing_job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "completed",
                "stage": "completed",
                "progress": 1,
                "message": "Only one Wan expert was written.",
                "workerId": TEST_TRAINING_WORKER_ID,
                "result": {
                    "outputPath": missing_output_dir.join("wan_missing.high_noise.safetensors").display().to_string()
                }
            }),
            &missing_claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(missing_completed["result"]["loraRegistered"], false);
    assert!(missing_completed["result"]["loraRegistrationError"]
        .as_str()
        .is_some_and(|detail| detail.contains("No declared trained adapter")));

    let (status, job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": target["id"],
            "datasetId": dataset["id"],
            "config": target["defaults"],
            "outputName": "Wan Pair",
            "dryRun": false
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(
        job["payload"]["manifestEntry"]["files"],
        json!([
            "wan_pair.high_noise.safetensors",
            "wan_pair.low_noise.safetensors"
        ])
    );

    let job_id = job["id"].as_str().expect("job id");
    let claim = claim_wan_i2v_a14b_training_job(&app, job_id).await;
    let output_dir = private_training_output_dir(&settings.data_dir, job_id);
    std::fs::create_dir_all(&output_dir).expect("output dir creates");
    for name in [
        "wan_pair.high_noise.safetensors",
        "wan_pair.low_noise.safetensors",
    ] {
        write_test_safetensors(&output_dir.join(name));
    }
    let (status, completed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "completed",
                "stage": "completed",
                "progress": 1,
                "message": "Trained both Wan experts.",
                "workerId": TEST_TRAINING_WORKER_ID,
                "result": {
                    "outputPath": output_dir.join("wan_pair.high_noise.safetensors").display().to_string()
                }
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(completed["result"]["loraRegistered"], true);

    let (_, loras) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/loras?projectId={project_id}"),
        Value::Null,
    )
    .await;
    let registered = loras
        .as_array()
        .expect("loras")
        .iter()
        .find(|entry| entry["name"] == "Wan Pair")
        .expect("registered Wan pair");
    assert_eq!(
        registered["files"],
        json!([
            "wan_pair.high_noise.safetensors",
            "wan_pair.low_noise.safetensors"
        ])
    );
    // A completed Wan job retains its output ID when duplicated. Once promoted,
    // that historical job must not recreate project ownership on another completion.
    let lora_id = registered["id"].as_str().unwrap();
    let (status, promoted) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/loras/{lora_id}/promote?projectId={project_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{promoted}");
    let (status, refused) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({"payloadChanges":{}}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{refused}");
    let (_, catalog) = request(
        app,
        "GET",
        &format!("/api/v1/loras?projectId={project_id}"),
        Value::Null,
    )
    .await;
    let entries = catalog
        .as_array()
        .unwrap()
        .iter()
        .filter(|entry| entry["id"] == lora_id)
        .collect::<Vec<_>>();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0]["scope"], "global");
}

#[test]
fn trusted_adapter_files_rejects_a_missing_wan_expert() {
    let dir = tempfile::tempdir().expect("temp dir");
    write_test_safetensors(&dir.path().join("wan_pair.high_noise.safetensors"));
    let declared = json!([
        "wan_pair.high_noise.safetensors",
        "wan_pair.low_noise.safetensors"
    ]);
    assert!(crate::training::trusted_adapter_files(Some(&declared), dir.path()).is_none());
    write_test_safetensors(&dir.path().join("wan_pair.low_noise.safetensors"));
    assert_eq!(
        crate::training::trusted_adapter_files(Some(&declared), dir.path()),
        Some(vec![
            "wan_pair.high_noise.safetensors".to_owned(),
            "wan_pair.low_noise.safetensors".to_owned()
        ])
    );
}

#[tokio::test]
async fn failed_or_unwritten_training_job_registers_no_lora() {
    let _env = isolate_hf_cache(); // hermetic: resolve the seeded base under the tempdir, never a dev's real HF cache (sc-13834/sc-13860)
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    // A failed job never registers, even though a manifest entry was staged.
    let (failed_job_id, _output_dir, _adapter_path) =
        submit_real_training_job(app.clone(), &project_id, &settings.data_dir).await;
    let failed_claim = claim_training_job(&app, &failed_job_id).await;
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{failed_job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "failed",
                "stage": "failed",
                "progress": 1,
                "message": "Training failed.",
                "workerId": TEST_TRAINING_WORKER_ID,
                "error": "CUDA out of memory"
            }),
            &failed_claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // A job that reports completed but produced no weights must not leave a
    // broken registry entry either, and the failure is surfaced in the result.
    let (completed_no_weights_id, _, _) =
        submit_real_training_job(app.clone(), &project_id, &settings.data_dir).await;
    let completed_claim = claim_training_job(&app, &completed_no_weights_id).await;
    let (status, completed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{completed_no_weights_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "completed",
                "stage": "completed",
                "progress": 1,
                "message": "Reported complete without weights.",
                "workerId": TEST_TRAINING_WORKER_ID
            }),
            &completed_claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(completed["result"]["loraRegistered"], false);
    assert!(completed["result"]["loraRegistrationError"].is_string());

    let (status, loras) = request(
        app,
        "GET",
        &format!("/api/v1/loras?projectId={project_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(loras
        .as_array()
        .expect("loras array")
        .iter()
        .all(|item| item["name"] != json!("Aurora Style")));
}

/// sc-11213 (F-028): a `completed` report that lost the race with cancel/sweep/
/// reclaim (the job is already terminal) must receive the 409 AND must NOT
/// register a ghost LoRA — the completion side-effects have to run strictly after
/// ownership + terminal status are confirmed, not before.
#[tokio::test]
async fn terminal_training_job_completed_report_registers_no_lora_and_409s() {
    let _env = isolate_hf_cache(); // hermetic: resolve the seeded base under the tempdir, never a dev's real HF cache (sc-13834/sc-13860)
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (job_id, output_dir, adapter_path) =
        submit_real_training_job(app.clone(), &project_id, &settings.data_dir).await;
    // Stage the final adapter so registration would succeed if the gate were absent.
    stage_trained_adapter(&output_dir, &adapter_path);

    // The user cancels the job before the (late/racing) worker report arrives:
    // the queued job goes straight to the terminal `canceled` status.
    let (status, canceled) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(canceled["status"], "canceled");

    // The losing-race `completed` report must be rejected with 409 (terminal job
    // is immutable) and must NOT have registered the adapter as a LoRA.
    let (status, _rejected) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1,
            "message": "Trained LoRA saved.",
            "result": { "outputPath": adapter_path.display().to_string() }
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "a completed report for an already-canceled job must 409"
    );

    // No ghost catalog entry: the canceled training run left nothing registered.
    let (status, loras) = request(
        app,
        "GET",
        &format!("/api/v1/loras?projectId={project_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        loras
            .as_array()
            .expect("loras array")
            .iter()
            .all(|item| item["name"] != json!("Aurora Style")),
        "a canceled training job must not register a ghost LoRA"
    );
}

/// The pre-side-effect snapshot fixed the already-terminal case but still left
/// a TOCTOU window: another terminal report could commit while completion was
/// registering its LoRA. Hold completion immediately before authoritative
/// acceptance, let `failed` win, then prove the losing 409 wrote no catalog.
#[tokio::test]
async fn racing_terminal_training_report_loses_before_lora_side_effects() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let (app, state) = create_app_with_state(settings.clone()).expect("app and state create");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let (job_id, output_dir, adapter_path) =
        submit_real_training_job(app.clone(), &project_id, &settings.data_dir).await;
    stage_trained_adapter(&output_dir, &adapter_path);
    let claim = claim_training_job(&app, &job_id).await;

    let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(2));
    *state.test_hooks.progress_before_accept_once.lock() = Some(barrier.clone());
    let completing_app = app.clone();
    let completing_job_id = job_id.clone();
    let completing_adapter_path = adapter_path.display().to_string();
    let completing_claim = claim.clone();
    let completing = tokio::spawn(async move {
        request(
            completing_app,
            "POST",
            &format!("/api/v1/jobs/{completing_job_id}/progress"),
            with_attempt_claim(
                json!({
                    "status": "completed",
                    "stage": "completed",
                    "progress": 1,
                    "message": "Trained LoRA saved.",
                    "workerId": TEST_TRAINING_WORKER_ID,
                    "result": { "outputPath": completing_adapter_path }
                }),
                &completing_claim,
            ),
        )
        .await
    });

    // Completion has parsed the request but has not yet attempted the atomic
    // ownership/terminal transition.
    barrier.wait().await;
    let (failed_status, failed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "failed",
                "stage": "failed",
                "progress": 1,
                "message": "Competing terminal report won.",
                "workerId": TEST_TRAINING_WORKER_ID,
                "error": "training failed"
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(failed_status, StatusCode::OK);
    assert_eq!(failed["status"], "failed");
    barrier.wait().await;

    let (completed_status, _) = completing.await.expect("completion request joins");
    assert_eq!(
        completed_status,
        StatusCode::CONFLICT,
        "the completion report that loses authoritative acceptance must 409"
    );

    let (status, job) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{job_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(job["status"], "failed");

    let (status, loras) = request(
        app,
        "GET",
        &format!("/api/v1/loras?projectId={project_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        loras
            .as_array()
            .expect("loras array")
            .iter()
            .all(|item| item["name"] != json!("Aurora Style")),
        "the losing completed report must not register a ghost LoRA"
    );
}

/// A terminal row is committed before catalog/project side effects so a losing
/// report cannot create ghosts. A production worker does not repeat terminal
/// progress after the API has already committed `completed`, so recovery must
/// be API-driven across restart. The test explicitly replays one failing
/// same-terminal request only to pin event idempotency; it never completes side
/// effects and recovery still occurs without a successful worker retry.
#[tokio::test]
async fn startup_drain_recovers_accepted_terminal_side_effect_failure_without_successful_worker_retry(
) {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let (app, state) = create_app_with_state(settings.clone()).expect("app and state create");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Retry Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let (job_id, output_dir, adapter_path) =
        submit_real_training_job(app.clone(), &project_id, &settings.data_dir).await;
    stage_trained_adapter(&output_dir, &adapter_path);
    let claim = claim_training_job(&app, &job_id).await;

    let completion = with_attempt_claim(
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1,
            "message": "Trained LoRA saved.",
            "workerId": TEST_TRAINING_WORKER_ID,
            "result": { "outputPath": adapter_path.display().to_string() }
        }),
        &claim,
    );
    let mut failure_events = state.events.subscribe();
    *state.test_hooks.progress_side_effects_fail_once.lock() = true;
    let (first_status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        completion.clone(),
    )
    .await;
    assert_eq!(
        first_status,
        StatusCode::INTERNAL_SERVER_ERROR,
        "the injected failure must happen after terminal acceptance"
    );
    let failure_event_names = drain_event_names(&mut failure_events).await;
    assert_eq!(
        failure_event_names
            .iter()
            .filter(|name| name.as_str() == "job.updated")
            .count(),
        1,
        "the committed terminal snapshot must be published exactly once on side-effect failure: \
         {failure_event_names:?}"
    );
    assert_eq!(
        failure_event_names
            .iter()
            .filter(|name| name.as_str() == "queue.updated")
            .count(),
        1,
        "the committed terminal transition must refresh queue counts despite the 500: \
         {failure_event_names:?}"
    );

    // A same-terminal worker retry does not create another queue transition.
    // Keep the handoff pending for startup recovery and prove the retry emits
    // neither a duplicate terminal snapshot nor a duplicate queue refresh.
    let mut retry_events = state.events.subscribe();
    *state.test_hooks.progress_side_effects_fail_once.lock() = true;
    let (retry_status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        completion,
    )
    .await;
    assert_eq!(retry_status, StatusCode::INTERNAL_SERVER_ERROR);
    let retry_event_names = drain_event_names(&mut retry_events).await;
    assert!(
        retry_event_names.is_empty(),
        "a failed same-terminal retry changes neither the job snapshot nor queue composition: \
         {retry_event_names:?}"
    );

    let (status, accepted) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{job_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // SW-7481: until the pending terminal tail runs, `GET /jobs/:id` reports the job still
    // saving rather than completed without its outputs.
    assert_eq!(accepted["status"], "running");
    assert_eq!(accepted["stage"], "saving");
    assert_eq!(accepted["completedAt"], Value::Null);
    assert_eq!(
        accepted["result"]["loraRegistered"],
        Value::Null,
        "failed post-acceptance work must remain pending, not look finalized"
    );
    let (status, failed_queue) = request(app.clone(), "GET", "/api/v1/queue", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        failed_queue["activeJobs"]
            .as_array()
            .expect("active jobs array")
            .iter()
            .filter(|job| job["id"] == json!(job_id))
            .count(),
        0,
        "the durably terminal job must leave the active queue even while side effects are pending"
    );
    let (status, partially_registered) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/loras?projectId={project_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        partially_registered
            .as_array()
            .expect("loras array")
            .iter()
            .filter(|item| item["name"] == json!("Aurora Style"))
            .count(),
        1,
        "the injected interruption occurs after the first idempotent catalog upsert"
    );

    // Drop every clone of the first process's router/state and reconstruct the
    // application from the same durable data. The production lifecycle task
    // invokes this drain immediately at startup and once per second thereafter;
    // call one cycle directly so the regression is deterministic and does not
    // substitute a manual terminal progress retry.
    drop(app);
    drop(state);
    let (restarted_app, restarted_state) =
        create_app_with_state(settings).expect("restarted app and state create");
    let mut recovery_events = restarted_state.events.subscribe();
    let recovery_task =
        crate::jobs::spawn_terminal_progress_side_effect_recovery(restarted_state.clone());
    let recovered = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let (status, job) = request(
                restarted_app.clone(),
                "GET",
                &format!("/api/v1/jobs/{job_id}"),
                Value::Null,
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            if job["result"]["loraRegistered"] == json!(true) {
                break job;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("production startup recovery must finalize the durable pending row");
    assert_eq!(recovered["status"], "completed");
    assert_eq!(recovered["result"]["loraRegistered"], true);
    // The durable row flips BEFORE the recovery task publishes its augmented snapshot, so
    // aborting on the polled completion can race the `job.updated` publish away entirely
    // (observed under full-suite load 2026-08-17: event count 0). Await the event itself,
    // bounded, before aborting; the quiet-window drain below still collects any duplicates.
    let mut recovery_event_names = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(2), async {
        while let Some(message) = recovery_events.next().await {
            let is_job_updated = message.event == "job.updated";
            recovery_event_names.push(message.event.clone());
            if is_job_updated {
                break;
            }
        }
    })
    .await;
    recovery_task.abort();
    recovery_event_names.extend(drain_event_names(&mut recovery_events).await);
    assert_eq!(
        recovery_event_names
            .iter()
            .filter(|name| name.as_str() == "job.updated")
            .count(),
        1,
        "recovery must publish the one augmented terminal snapshot: {recovery_event_names:?}"
    );
    assert_eq!(
        recovery_event_names
            .iter()
            .filter(|name| name.as_str() == "queue.updated")
            .count(),
        0,
        "recovery must not duplicate the queue transition already published at terminal acceptance: \
         {recovery_event_names:?}"
    );
    let (status, recovered_queue) =
        request(restarted_app.clone(), "GET", "/api/v1/queue", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        recovered_queue["activeJobs"]
            .as_array()
            .expect("active jobs array")
            .iter()
            .filter(|job| job["id"] == json!(job_id))
            .count(),
        0,
        "queue counts must remain converged after recovery"
    );
    let (status, reconnect_events) =
        request_sse_prefix(restarted_app.clone(), "/api/v1/jobs/events", 3).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reconnect_events[0].0, "ready");
    assert_eq!(reconnect_events[1].0, "jobs.snapshot");
    assert!(reconnect_events[1].1["jobs"].is_array());
    assert_eq!(reconnect_events[2].0, "queue.updated");
    assert_eq!(
        reconnect_events[2].1["activeJobs"]
            .as_array()
            .expect("reconnect active jobs array")
            .iter()
            .filter(|job| job["id"] == json!(job_id))
            .count(),
        0,
        "a reconnect after crash recovery must receive an authoritative queue snapshot even \
         though the original terminal event and the same-terminal retry emitted no usable refresh"
    );

    assert_eq!(
        crate::jobs::recover_pending_terminal_progress_side_effects_once(&restarted_state)
            .await
            .expect("second recovery scans"),
        0,
        "a cleared handoff must not be processed twice"
    );
    let (status, loras) = request(
        restarted_app,
        "GET",
        &format!("/api/v1/loras?projectId={project_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        loras
            .as_array()
            .expect("loras array")
            .iter()
            .filter(|item| item["name"] == json!("Aurora Style"))
            .count(),
        1,
        "retry-safe registration must upsert rather than duplicate"
    );
}

/// A fixed oldest-first batch must not let persistent failures monopolize the
/// recovery queue. The fixture creates one more row than fits in a batch and
/// poisons the full batch, leaving exactly one healthy row that the first pass
/// never reaches. The durable retry schedule must rotate the poison rows out so
/// that healthy row completes on the next pass, without retrying the poison
/// rows every second — and must then bring them back once that backoff expires,
/// rather than deferring them out of the queue for good.
///
/// (All 129 rows go terminal within the same second, and `updated_at` has
/// second granularity, so the row left out is the largest-`id` one rather than
/// the newest. Which row it is does not matter — only that it is healthy and
/// that both enumerations agree on it, which the shared ordering guarantees.)
///
/// Every *scan* below is driven at an explicit instant rather than at the wall
/// clock, so the schedule decides the outcome and machine speed cannot. The
/// deferrals themselves still stamp real time; the assertions are written to
/// hold for any instant those stamps can land on (sc-17640). The exact length
/// of the backoff is pinned separately, next to the schedule that computes it,
/// by `terminal_side_effect_retry_backoff_doubles_and_survives_restart` in
/// `sceneworks-core`.
#[tokio::test]
async fn terminal_side_effect_recovery_backoff_prevents_poison_batch_starvation() {
    use sceneworks_core::contracts::{JobStatus, JobType, ProgressStage};
    use sceneworks_core::jobs_store::{CreateJob, ProgressUpdate, RegisterWorker};
    use sceneworks_core::time::now_unix_seconds;

    const BATCH: usize = crate::jobs::PROGRESS_SIDE_EFFECT_RECOVERY_BATCH;

    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let (_, state) = create_app_with_state(settings.clone()).expect("app and state create");
    state
        .jobs_store
        .register_worker(RegisterWorker {
            worker_id: "recovery-fairness-worker".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: Some("Test GPU".to_owned()),
            // Terminal side-effect recovery is job-type agnostic; a model-free placeholder keeps
            // this fixture on the versionless claim it has always used (an unbound model job is
            // unclaimable for every protocol version).
            capabilities: vec![WorkerCapability::Placeholder],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");

    for _ in 0..=BATCH {
        state
            .jobs_store
            .create_job(CreateJob {
                job_type: JobType::Placeholder,
                project_id: None,
                project_name: None,
                payload: serde_json::Map::new(),
                requested_gpu: "auto".to_owned(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status: None,
                memory_warning: None,
            })
            .expect("recovery fixture job creates");
        let claimed = state
            .jobs_store
            .claim_next_job("recovery-fairness-worker")
            .expect("fixture claim succeeds")
            .expect("fixture job is claimable");
        state
            .jobs_store
            .update_job_progress_with_outcome(
                &claimed.id,
                ProgressUpdate {
                    status: JobStatus::Failed,
                    stage: ProgressStage::Failed,
                    progress: 1.0,
                    message: "terminal fixture".to_owned(),
                    error: Some("fixture failure".to_owned()),
                    result: Some(serde_json::Map::new()),
                    eta_seconds: None,
                    peak_gpu_memory_pct: None,
                    peak_gpu_load_pct: None,
                    backend: None,
                    worker_id: Some("recovery-fairness-worker".to_owned()),
                },
            )
            .expect("terminal fixture is accepted");
    }

    let poison_ids = state
        .jobs_store
        .pending_terminal_progress_side_effect_job_ids(BATCH)
        .expect("initial recovery batch enumerates");
    assert_eq!(
        poison_ids.len(),
        BATCH,
        "fixture must poison one complete production batch"
    );
    state
        .test_hooks
        .progress_side_effects_fail_job_ids
        .lock()
        .extend(poison_ids.iter().cloned());

    // Freeze the instant every scan below evaluates dueness against, captured
    // BEFORE the first pass runs. Each poison row is deferred to
    // `(its own deferral instant) + backoff`, and every deferral happens at or
    // after `scan_at`, so relative to `scan_at` the whole batch is durably in
    // the future no matter how slow this machine is. Scanning at the real wall
    // clock instead made the final assertion a race against the 5-second
    // first-failure backoff: a pass slow enough to outlast it (ordinary load, a
    // busy CI runner) let correctly-deferred rows come back due, and the test
    // reddened unrelated PRs through the shared `rust:test` gate (sc-17640).
    let scan_at = now_unix_seconds();
    assert_eq!(
        crate::jobs::recover_pending_terminal_progress_side_effects_as_of(&state, scan_at)
            .await
            .expect("poison batch recovery returns"),
        0
    );
    let first_attempts = state
        .test_hooks
        .progress_side_effects_attempts
        .lock()
        .clone();
    assert!(
        poison_ids
            .iter()
            .all(|job_id| first_attempts.get(job_id) == Some(&1)),
        "every poison row must be attempted exactly once in the first pass"
    );
    // Every deferral above committed at or after `scan_at`, so no row's durable
    // deadline can have landed on or before it — the assertions below are
    // decided by the retry schedule, never by elapsed real time.
    let deferred_by = now_unix_seconds();

    drop(state);
    let (_, restarted_state) =
        create_app_with_state(settings).expect("restarted app and state create");
    restarted_state
        .test_hooks
        .progress_side_effects_fail_job_ids
        .lock()
        .extend(poison_ids.iter().cloned());
    assert_eq!(
        crate::jobs::recover_pending_terminal_progress_side_effects_as_of(
            &restarted_state,
            scan_at
        )
        .await
        .expect("healthy recovery returns"),
        1,
        "durably deferred poison rows must not starve the newer healthy handoff after restart"
    );
    assert_eq!(
        crate::jobs::recover_pending_terminal_progress_side_effects_as_of(
            &restarted_state,
            scan_at
        )
        .await
        .expect("bounded retry scan returns"),
        0
    );
    assert_eq!(
        *restarted_state
            .test_hooks
            .progress_side_effects_attempts
            .lock(),
        std::collections::HashMap::new(),
        "poison rows must stay out of the due set across restart until durable backoff expires"
    );

    // ...and the deferral is a bounded backoff, not a silent drop. Without this
    // the assertion above passes just as happily if a row is deferred forever,
    // which would strand its side effects instead of retrying them.
    //
    // `deferred_by` was read after every deferral committed, so no deadline can
    // exceed it by more than one delay, and one delay is capped at
    // `PROGRESS_SIDE_EFFECT_RETRY_MAX_SECONDS` (5 minutes, in `sceneworks-core`).
    // A day past `deferred_by` is therefore beyond every deadline the schedule
    // can emit, by three orders of magnitude — so this scan too is decided by
    // the schedule, not by the clock. Raising that cap past a day would fail
    // this test loudly, on the `expired_attempts` assertion below.
    //
    // That assertion is the one with teeth: the `== 0` here is also what an
    // empty batch returns, so the two must stay together.
    assert_eq!(
        crate::jobs::recover_pending_terminal_progress_side_effects_as_of(
            &restarted_state,
            deferred_by.saturating_add(24 * 60 * 60),
        )
        .await
        .expect("expired backoff scan returns"),
        0,
        "the poison rows still fail, so none of them recovers"
    );
    let expired_attempts = restarted_state
        .test_hooks
        .progress_side_effects_attempts
        .lock()
        .clone();
    assert!(
        poison_ids
            .iter()
            .all(|job_id| expired_attempts.get(job_id) == Some(&1)),
        "once the durable backoff expires every poison row must be retried again"
    );
}

/// sc-11213 (F-028): a `completed` report from a caller that does not own the job
/// (here, any report carrying a `workerId` for a job whose owner is unset) must
/// receive the 409 AND must NOT register a LoRA — the ownership check has to gate
/// the completion side-effects, not fire too late.
#[tokio::test]
async fn non_owner_completed_report_registers_no_lora_and_409s() {
    let _env = isolate_hf_cache(); // hermetic: resolve the seeded base under the tempdir, never a dev's real HF cache (sc-13834/sc-13860)
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (job_id, output_dir, adapter_path) =
        submit_real_training_job(app.clone(), &project_id, &settings.data_dir).await;
    // Stage the final adapter so registration would succeed if the gate were absent.
    stage_trained_adapter(&output_dir, &adapter_path);

    // The job was never claimed, so its owner is unset. A report carrying a
    // `workerId` is therefore from a non-owner and must be rejected as such —
    // exactly the "any authenticated caller can trigger the writes" hole.
    let (status, _rejected) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1,
            "message": "Trained LoRA saved.",
            "workerId": "impostor-worker",
            "result": { "outputPath": adapter_path.display().to_string() }
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "a completed report from a non-owner must 409"
    );

    // Omitting workerId is not a privileged/internal path: the same unclaimed
    // job must reject the report before registration side effects.
    let (status, _rejected) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        json!({
            "status": "completed",
            "stage": "completed",
            "progress": 1,
            "message": "Ownerless completion.",
            "result": { "outputPath": adapter_path.display().to_string() }
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "an ownerless completed report must 409"
    );
    let (status, unchanged) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{job_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(unchanged["status"], "queued");

    // No catalog entry: a non-owned report must not register a LoRA.
    let (status, loras) = request(
        app,
        "GET",
        &format!("/api/v1/loras?projectId={project_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        loras
            .as_array()
            .expect("loras array")
            .iter()
            .all(|item| item["name"] != json!("Aurora Style")),
        "a non-owner report must not register a LoRA"
    );
}

/// sc-11213 (F-028): the guard must preserve the happy path — a legitimate
/// winning `completed` report (owner reporting a non-terminal job) still
/// registers the trained LoRA into the catalog exactly as before.
#[tokio::test]
async fn winning_completed_report_still_registers_lora() {
    let _env = isolate_hf_cache(); // hermetic: resolve the seeded base under the tempdir, never a dev's real HF cache (sc-13834/sc-13860)
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (job_id, output_dir, adapter_path) =
        submit_real_training_job(app.clone(), &project_id, &settings.data_dir).await;
    stage_trained_adapter(&output_dir, &adapter_path);
    let claim = claim_training_job(&app, &job_id).await;

    // The claimed worker's completion wins the race and registers normally.
    let (status, completed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "completed",
                "stage": "completed",
                "progress": 1,
                "message": "Trained LoRA saved.",
                "workerId": TEST_TRAINING_WORKER_ID,
                "result": { "outputPath": adapter_path.display().to_string() }
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(completed["status"], "completed");
    assert_eq!(completed["result"]["loraRegistered"], true);

    let (status, loras) = request(
        app,
        "GET",
        &format!("/api/v1/loras?projectId={project_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        loras
            .as_array()
            .expect("loras array")
            .iter()
            .any(|item| item["name"] == json!("Aurora Style")),
        "a legitimate winning completed report must still register the LoRA"
    );
}

#[tokio::test]
async fn crafted_training_job_cannot_register_outside_canonical_manifest() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let project_path = std::path::PathBuf::from(project["path"].as_str().unwrap());
    let evil_manifest = temp_dir.path().join("evil-manifest.jsonc");

    // Supply a valid target and config so the test reaches the missing frozen-source guard.
    let targets = sceneworks_core::training::effective_training_targets_for_candle(!cfg!(
        target_os = "macos"
    ));
    let target = targets
        .targets
        .iter()
        .find(|target| target.kernel == "z_image_lora")
        .expect("Z-Image training target");
    let plan = json!({
        "target": {"targetId": target.id, "kernel": target.kernel, "baseModel": target.base_model},
        "config": target.defaults,
    });
    // Reject each attacker-authored manifest before a worker can register anything.
    for manifest_entry in [
        json!({
            "id": "lora_crafted01", "name": "Crafted LoRA", "scope": "project",
            "family": "z-image", "source": {"provider": "evil", "path": "../../../../escape/loras"},
            "files": ["crafted.safetensors"]
        }),
        json!({
            "id": "../../pwned", "name": "Traversal", "scope": "project",
            "source": {"provider": "evil", "path": "loras/x"}
        }),
        json!({
            "id": "lora_filestrav01", "name": "Files Traversal", "scope": "project",
            "source": {"provider": "evil", "path": "loras/x"},
            "files": ["../../../../escape/evil.safetensors"]
        }),
    ] {
        let (status, refused) = request(
            app.clone(),
            "POST",
            "/api/v1/jobs",
            json!({
                "type": "lora_train", "projectId": project_id,
                "projectName": "Training Project", "requestedGpu": "auto",
                "payload": {
                    "dryRun": false,
                    "plan": plan,
                    "manifestPath": evil_manifest.display().to_string(),
                    "manifestEntry": manifest_entry
                }
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{refused}");
        assert_eq!(refused["code"], "model_artifact_incomplete", "{refused}");
    }
    assert!(
        !evil_manifest.exists(),
        "the payload cannot choose a manifest path"
    );
    assert!(!project_path.join("loras/manifest.jsonc").exists());
    let (status, jobs) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert!(jobs.as_array().unwrap().is_empty(), "{jobs}");
    let (status, loras) = request(
        app,
        "GET",
        &format!("/api/v1/loras?projectId={project_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(loras.as_array().unwrap().is_empty(), "{loras}");
}

#[tokio::test]
async fn real_training_job_rejected_when_base_model_missing() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let hub = settings.data_dir.join("cache/huggingface/hub");
    let _cache_root = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
        settings.data_dir.clone(),
        hub.clone(),
    );
    assert_eq!(
        sceneworks_core::hf_home::huggingface_hub_cache_dir(&settings.data_dir),
        hub
    );
    let app = create_app(settings.clone()).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (_, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "Portrait.PNG",
        "image/png",
        b"png-bytes",
    )
    .await;
    let asset_id = asset["id"].as_str().expect("asset id").to_owned();
    let (_, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Aurora set",
            "items": [{ "assetId": asset_id, "caption": { "text": "auroraStyle portrait" } }]
        }),
    )
    .await;
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target_id = registry["targets"][0]["id"]
        .as_str()
        .expect("target id")
        .to_owned();
    let config = registry["targets"][0]["defaults"].clone();

    // No base model is installed: a real run is rejected with an actionable
    // message, but a dry run (plan preview) still succeeds.
    let (status, error) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": target_id,
            "datasetId": dataset_id,
            "config": config,
            "outputName": "Aurora Style",
            "dryRun": false
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(error["detail"]
        .as_str()
        .unwrap()
        .contains("is not installed"));

    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": target_id,
            "datasetId": dataset_id,
            "config": config,
            "outputName": "Aurora Style",
            "dryRun": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
}

#[tokio::test]
async fn training_job_rejects_cpu_target() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (_, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "Portrait.PNG",
        "image/png",
        b"png-bytes",
    )
    .await;
    let asset_id = asset["id"].as_str().expect("asset id").to_owned();
    let (_, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Aurora set",
            "items": [{ "assetId": asset_id, "caption": { "text": "auroraStyle portrait" } }]
        }),
    )
    .await;
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target_id = registry["targets"][0]["id"]
        .as_str()
        .expect("target id")
        .to_owned();
    let mut config = registry["targets"][0]["defaults"].clone();
    // Targeting a CPU worker for a GPU-only job is rejected with an
    // actionable message (a dry run is GPU-routed too, so this also holds).
    config["advanced"]["requestedGpu"] = json!("cpu");

    let (status, error) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": target_id,
            "datasetId": dataset_id,
            "config": config,
            "outputName": "Aurora Style",
            "dryRun": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(error["detail"]
        .as_str()
        .unwrap()
        .contains("cannot target CPU workers"));
}

#[test]
fn insufficient_disk_space_threshold_is_strict_less_than() {
    assert!(insufficient_disk_space(100, 200));
    assert!(!insufficient_disk_space(200, 200));
    assert!(!insufficient_disk_space(300, 200));
}

#[test]
fn resolve_base_model_path_descends_into_hf_snapshot() {
    // Trainers read their weight tree (z-image/sdxl: tokenizer/ text_encoder/ unet|transformer/
    // vae/; ltx: transformer.safetensors / vae_*.safetensors / connector.safetensors) from inside
    // the HF snapshot dir, not the repo cache root. Resolving to the repo root made every
    // HF-cache base model fail at trainer load — z-image "tokenizer: No such file or directory",
    // sdxl "read vocab.json: No such file or directory", ltx "Path must point to a local file".
    let _env = isolate_hf_cache(); // seed under the tempdir, never a developer's real HF cache (sc-13834)
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");

    let target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|t| t.base_model == "z_image_turbo")
        .expect("z_image_turbo target");
    let repo = target.base_model_repo.clone().expect("repo set");

    // Materialize an HF hub cache: refs/main -> a snapshot holding the tokenizer.
    let repo_root = huggingface_repo_cache_path(&data_dir, &repo).expect("repo cache path");
    let revision = "abc123";
    let snapshot = repo_root.join("snapshots").join(revision);
    std::fs::create_dir_all(snapshot.join("tokenizer")).expect("create snapshot tree");
    std::fs::write(snapshot.join("tokenizer").join("tokenizer.json"), "{}")
        .expect("write tokenizer.json");
    std::fs::create_dir_all(repo_root.join("refs")).expect("create refs");
    std::fs::write(repo_root.join("refs").join("main"), revision).expect("write refs/main");

    let resolved = resolve_base_model_path(&target, &data_dir);

    assert_eq!(
        resolved,
        snapshot.display().to_string(),
        "resolver must descend into the snapshot dir, not stop at the repo root"
    );
    assert!(
        std::path::Path::new(&resolved)
            .join("tokenizer")
            .join("tokenizer.json")
            .is_file(),
        "the component tree must be reachable from the resolved path"
    );
}

#[test]
fn ltx_training_resolves_and_requires_the_turnkey_q4_tier() {
    let _env = isolate_hf_cache();
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");
    let target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|target| target.id == "ltx_video_lora")
        .expect("LTX training target");
    let repo = target.base_model_repo.as_deref().expect("turnkey repo");
    let repo_root = huggingface_repo_cache_path(&data_dir, repo).expect("repo cache path");
    let revision = "ltx-q4-training";
    let snapshot = repo_root.join("snapshots").join(revision);
    let q4 = snapshot.join("q4");
    std::fs::create_dir_all(&q4).expect("q4 tier");
    for file in [
        "quantize_config.json",
        "transformer.safetensors",
        "connector.safetensors",
        "vae_decoder.safetensors",
        "vae_encoder.safetensors",
    ] {
        std::fs::write(q4.join(file), "x").expect("q4 training component");
    }
    let gemma = snapshot.join("gemma");
    std::fs::create_dir_all(&gemma).expect("Gemma co-requisite");
    std::fs::write(gemma.join("config.json"), r#"{"model_type":"gemma3_text"}"#)
        .expect("Gemma config");
    std::fs::write(gemma.join("tokenizer.json"), r#"{"model":{"type":"BPE"}}"#)
        .expect("Gemma tokenizer");
    std::fs::write(
        gemma.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.embed_tokens.weight":"model-00001-of-00001.safetensors"}}"#,
    )
    .expect("Gemma shard index");
    write_test_safetensors_with_keys(
        &gemma.join("model-00001-of-00001.safetensors"),
        &["model.embed_tokens.weight".to_owned()],
    );
    // A bf16 tier existing beside q4 must not divert the packed QLoRA trainer.
    std::fs::create_dir_all(snapshot.join("bf16")).expect("bf16 tier");
    std::fs::create_dir_all(repo_root.join("refs")).expect("refs");
    std::fs::write(repo_root.join("refs").join("main"), revision).expect("refs/main");

    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::Ready
    );
    assert_eq!(
        resolve_base_model_path(&target, &data_dir),
        q4.display().to_string()
    );

    // API and worker share one readiness predicate. A shard index must not be able to escape the
    // Gemma snapshot even when the referenced outside file is itself a valid safetensors file.
    let outside = snapshot.join("outside.safetensors");
    write_test_safetensors_with_keys(&outside, &["outside.weight".to_owned()]);
    std::fs::write(
        gemma.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.embed_tokens.weight":"../outside.safetensors"}}"#,
    )
    .expect("traversal index");
    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::TrainingCoRequisiteMissing(LTX_GEMMA_CO_REQUISITE),
        "an index traversal must never pass API readiness"
    );
    std::fs::write(
        gemma.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.embed_tokens.weight":"model-00001-of-00001.safetensors"}}"#,
    )
    .expect("restore safe index");

    std::fs::write(
        gemma.join("model-00001-of-00001.safetensors"),
        b"filename-only placeholder",
    )
    .expect("corrupt Gemma shard");
    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::TrainingCoRequisiteMissing(LTX_GEMMA_CO_REQUISITE),
        "a structurally invalid indexed shard must never pass API readiness"
    );
    write_test_safetensors_with_keys(
        &gemma.join("model-00001-of-00001.safetensors"),
        &["model.embed_tokens.weight".to_owned()],
    );

    std::fs::remove_file(q4.join("vae_encoder.safetensors")).expect("tear q4 training tier");
    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::TrainingTierMissing
    );
    std::fs::write(q4.join("vae_encoder.safetensors"), "x").expect("repair q4 training tier");
    std::fs::remove_file(gemma.join("model-00001-of-00001.safetensors"))
        .expect("tear Gemma co-requisite");
    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::TrainingCoRequisiteMissing(LTX_GEMMA_CO_REQUISITE),
        "a torn Gemma co-requisite must block the real run before the worker claims it"
    );

    // Blocking is only half the job: the 400 has to name the thing that is actually absent. The q4
    // tier is whole here, so a message naming it would be unfollowable advice.
    let message = training_base_unavailable_message(
        training_base_model_status(&data_dir, &target),
        &target.base_model,
    )
    .expect("a torn co-requisite blocks");
    assert!(message.contains("Gemma-3 text encoder"), "{message}");
    assert!(message.contains("gemma/"), "{message}");
    assert!(
        !message.contains("packed q4"),
        "a complete q4 tier must not be named as the blocker: {message}"
    );

    // The tier-missing arm keeps naming the tier: tearing q4 as well moves the gate back to it.
    std::fs::remove_file(q4.join("transformer.safetensors")).expect("tear q4 tier too");
    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::TrainingTierMissing,
        "with no complete q4 tier anywhere the tier is the blocker again"
    );
    let message = training_base_unavailable_message(
        training_base_model_status(&data_dir, &target),
        &target.base_model,
    )
    .expect("missing tier blocks");
    assert!(message.contains("packed q4"), "{message}");
}

/// #2953: a real LTX-2.3 install straddles two bundle snapshots whenever the pin moves — Hugging Face
/// keeps each filtered download under the revision it was fetched at, so `q4/` (and the `gemma/`
/// co-requisite) stay in the revision they came from while any later fetch materializes the bumped one.
/// Generation resolves a tier across both revisions (`ltx_bundle_subdir_across_revisions`, sc-18853) and
/// the trainer resolves Gemma across sibling snapshots (`bundled_ltx_gemma_dir`, sc-14377), so the submit
/// gate must not be the one component that insists on a single snapshot: doing so rejected a trainable
/// install with "installed for generation, but training needs the packed q4 tier". The recorded base path
/// must name the snapshot that actually holds the tier, since the worker loads it verbatim.
#[test]
fn ltx_training_accepts_a_q4_tier_split_across_bundle_revisions() {
    let _env = isolate_hf_cache();
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");
    let target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|target| target.id == "ltx_video_lora")
        .expect("LTX training target");
    let repo = target.base_model_repo.as_deref().expect("turnkey repo");
    let repo_root = huggingface_repo_cache_path(&data_dir, repo).expect("repo cache path");

    let seed_q4 = |snapshot: &std::path::Path| {
        let q4 = snapshot.join("q4");
        std::fs::create_dir_all(&q4).expect("q4 tier");
        for file in [
            "quantize_config.json",
            "transformer.safetensors",
            "connector.safetensors",
            "vae_decoder.safetensors",
            "vae_encoder.safetensors",
        ] {
            std::fs::write(q4.join(file), "x").expect("q4 training component");
        }
        q4
    };
    let seed_gemma = |snapshot: &std::path::Path| {
        let gemma = snapshot.join("gemma");
        std::fs::create_dir_all(&gemma).expect("Gemma co-requisite");
        std::fs::write(gemma.join("config.json"), r#"{"model_type":"gemma3_text"}"#)
            .expect("Gemma config");
        std::fs::write(gemma.join("tokenizer.json"), r#"{"model":{"type":"BPE"}}"#)
            .expect("Gemma tokenizer");
        std::fs::write(
            gemma.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.embed_tokens.weight":"model-00001-of-00001.safetensors"}}"#,
        )
        .expect("Gemma shard index");
        write_test_safetensors_with_keys(
            &gemma.join("model-00001-of-00001.safetensors"),
            &["model.embed_tokens.weight".to_owned()],
        );
        gemma
    };

    // The revision the q4 tier + Gemma were fetched at, before the pin moved.
    let pre_bump = repo_root.join("snapshots").join("ltx-q4-pre-bump");
    let q4 = seed_q4(&pre_bump);
    let pre_bump_gemma = seed_gemma(&pre_bump);

    // The bumped pin: `refs/main` names it and it is materialized, so it fronts the ranked snapshot
    // list — yet it carries only the dense tier a later on-demand fetch pulled, never the packed one.
    let bumped = repo_root.join("snapshots").join("ltx-q4-bumped");
    let bf16 = bumped.join("bf16");
    std::fs::create_dir_all(&bf16).expect("bf16 tier");
    for file in ["config.json", "transformer.safetensors"] {
        std::fs::write(bf16.join(file), "x").expect("bf16 component");
    }
    std::fs::create_dir_all(repo_root.join("refs")).expect("refs");
    std::fs::write(repo_root.join("refs").join("main"), "ltx-q4-bumped").expect("refs/main");

    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::Ready,
        "a q4 tier in a sibling bundle revision must not read as an uninstalled training tier"
    );
    assert_eq!(
        resolve_base_model_path(&target, &data_dir),
        q4.display().to_string(),
        "the recorded base path must name the snapshot that holds the packed tier"
    );

    // Gemma alone in the other revision is the same legitimate split — the trainer's own text-encoder
    // resolver scans siblings for it (sc-14377), so the gate must too.
    std::fs::remove_dir_all(&pre_bump_gemma).expect("drop the co-located Gemma");
    seed_gemma(&bumped);
    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::Ready,
        "a Gemma co-requisite in a sibling revision must still satisfy the gate"
    );
    assert_eq!(
        resolve_base_model_path(&target, &data_dir),
        q4.display().to_string()
    );

    // Still strict: with no packed tier anywhere in the cache the run is refused, and the refusal
    // reports the installed-but-not-trainable case rather than a bare "not installed".
    std::fs::remove_dir_all(&q4).expect("drop the only q4 tier");
    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::TrainingTierMissing
    );

    // And a torn Gemma is not papered over by the sibling scan either.
    seed_q4(&pre_bump);
    std::fs::remove_file(
        bumped
            .join("gemma")
            .join("model-00001-of-00001.safetensors"),
    )
    .expect("tear the only Gemma");
    assert_eq!(
        training_base_model_status(&data_dir, &target),
        // `seed_q4(&pre_bump)` above restored a complete tier, so the Gemma tear is now the only
        // thing missing — and that, not the tier, is what the refusal must name.
        TrainingBaseStatus::TrainingCoRequisiteMissing(LTX_GEMMA_CO_REQUISITE)
    );
}

/// #2953, reopened: the snapshot-split fix above addressed one of the two ways this gate reports
/// `TrainingTierMissing`, and the reporter was hitting the other. The LTX-2.3 bundle installs its
/// ~26 GB Gemma-3 encoder as a co-requisite download (`files: ["gemma/*"]`) SEPARATE from the `q4/`
/// tier, so a cache can carry a whole, trainable packed tier and no usable encoder at all — the
/// shape left by a co-requisite fetch that never finished. Both causes used to produce the single
/// message "training needs the packed q4 tier — install that tier from the model catalog", which for
/// this cause is advice that cannot succeed: the q4 tier is already complete, so the reporter
/// re-installed it, saw the identical 400, and had nothing left to try. The refusal has to name the
/// component that is actually absent.
#[test]
fn ltx_training_blames_the_gemma_co_requisite_not_the_complete_q4_tier() {
    let _env = isolate_hf_cache();
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");
    let target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|target| target.id == "ltx_video_lora")
        .expect("LTX training target");
    let repo = target.base_model_repo.as_deref().expect("turnkey repo");
    let repo_root = huggingface_repo_cache_path(&data_dir, repo).expect("repo cache path");
    let revision = "ltx-bundle-tier-only";
    let snapshot = repo_root.join("snapshots").join(revision);

    // A complete packed q4 tier and NO `gemma/` whatsoever: the tier download finished, the
    // co-requisite one did not.
    let q4 = snapshot.join("q4");
    std::fs::create_dir_all(&q4).expect("q4 tier");
    for file in [
        "quantize_config.json",
        "transformer.safetensors",
        "connector.safetensors",
        "vae_decoder.safetensors",
        "vae_encoder.safetensors",
    ] {
        std::fs::write(q4.join(file), "x").expect("q4 training component");
    }
    std::fs::create_dir_all(repo_root.join("refs")).expect("refs");
    std::fs::write(repo_root.join("refs").join("main"), revision).expect("refs/main");

    let status = training_base_model_status(&data_dir, &target);
    assert_eq!(
        status,
        TrainingBaseStatus::TrainingCoRequisiteMissing(LTX_GEMMA_CO_REQUISITE),
        "a complete tier with no encoder is a co-requisite gap, not a missing tier"
    );

    // The run is still refused — naming the right component must not loosen the gate.
    let message = training_base_unavailable_message(status, &target.base_model)
        .expect("an absent co-requisite still blocks a real run");
    assert!(
        message.contains("Gemma-3 text encoder"),
        "the refusal must name the encoder: {message}"
    );
    assert!(
        message.contains("gemma/"),
        "the refusal must name the directory to look in: {message}"
    );
    assert!(
        !message.contains("packed q4"),
        "a complete q4 tier must never be named as the blocker — that is the #2953 dead end: \
         {message}"
    );
}

#[test]
fn ltx25_training_resolves_and_requires_the_nested_dev_q4_tier() {
    let _env = isolate_hf_cache();
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");
    let target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|target| target.id == "ltx_2_5_video_lora")
        .expect("LTX-2.5 training target");
    let repo = target.base_model_repo.as_deref().expect("turnkey repo");
    let repo_root = huggingface_repo_cache_path(&data_dir, repo).expect("repo cache path");
    let revision = "ltx25-q4-training";
    let snapshot = repo_root.join("snapshots").join(revision);
    let q4 = snapshot.join("dev").join("q4");
    std::fs::create_dir_all(&q4).expect("nested q4 tier");
    for file in [
        "split_model.json",
        "transformer.safetensors",
        "connector.safetensors",
        "text_encoder.safetensors",
        "vae_decoder.safetensors",
        "vae_encoder.safetensors",
        "diffusion_vae_encoder.safetensors",
        "vae_diffusion_decoder.safetensors",
        "audio_vae.safetensors",
        "vocoder.safetensors",
        "spatial_upsampler.safetensors",
        "temporal_upsampler.safetensors",
        "duration_head.safetensors",
    ] {
        std::fs::write(q4.join(file), "x").expect("q4 training component");
    }
    std::fs::create_dir_all(repo_root.join("refs")).expect("refs");
    std::fs::write(repo_root.join("refs").join("main"), revision).expect("refs/main");

    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::Ready
    );
    assert_eq!(
        resolve_base_model_path(&target, &data_dir),
        q4.display().to_string()
    );

    std::fs::remove_file(q4.join("text_encoder.safetensors")).expect("tear 2.5 tier");
    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::TrainingTierMissing
    );
    let message = training_base_unavailable_message(
        TrainingBaseStatus::TrainingTierMissing,
        &target.base_model,
    )
    .expect("missing tier blocks");
    assert!(message.contains("packed q4"), "{message}");
}

/// Only the rows visible to the native installer land in this cache. In particular, the
/// LTX-2.3 MLX repo has just the shared Gemma encoder, and 2.5 must train on Dev.
#[test]
fn ltx_training_resolves_only_native_visible_packed_rows() {
    use sceneworks_core::model_artifacts::platform_tiers::{
        download_visible_on_os, tier_download_for_os,
    };

    let _env = isolate_hf_cache();
    for os in ["windows", "linux"] {
        for id in ["ltx_video_lora", "ltx_2_5_video_lora"] {
            let temporary = tempfile::tempdir().expect("tempdir");
            let data = temporary.path().join("data");
            let target = crate::builtin_training_targets()
                .targets
                .into_iter()
                .find(|target| target.id == id)
                .expect("builtin training target");
            let model = serde_json::Value::Object(
                sceneworks_core::builtin_manifests::builtin_model_entry(&target.base_model)
                    .expect("builtin model")
                    .clone(),
            );
            let snapshot = |row: &serde_json::Value| {
                huggingface_repo_cache_path(&data, row["repo"].as_str().unwrap())
                    .unwrap()
                    .join("snapshots")
                    .join(row["revision"].as_str().unwrap())
            };
            let row = tier_download_for_os(&model, "q4", os).expect("OS-visible q4 download");
            assert_ne!(row["repo"].as_str(), target.base_model_repo.as_deref());
            let root = snapshot(&row);
            let core = [
                "transformer.safetensors",
                "connector.safetensors",
                "vae_decoder.safetensors",
                "vae_encoder.safetensors",
            ];
            let (tier, extra): (_, &[&str]) = if id == "ltx_video_lora" {
                assert_eq!(row["files"], json!(["q4/*"]));
                (root.join("q4"), &["quantize_config.json"])
            } else {
                assert_eq!(row["files"], json!(["distilled/q4/*", "dev/q4/*"]));
                std::fs::create_dir_all(root.join("distilled").join("q4")).unwrap();
                (
                    root.join("dev").join("q4"),
                    &[
                        "split_model.json",
                        "text_encoder.safetensors",
                        "diffusion_vae_encoder.safetensors",
                        "vae_diffusion_decoder.safetensors",
                        "audio_vae.safetensors",
                        "vocoder.safetensors",
                        "spatial_upsampler.safetensors",
                        "temporal_upsampler.safetensors",
                        "duration_head.safetensors",
                    ],
                )
            };
            std::fs::create_dir_all(&tier).unwrap();
            for file in core.into_iter().chain(extra.iter().copied()) {
                std::fs::write(tier.join(file), "metadata fixture").unwrap();
            }

            let resolve = || crate::training::platform_ltx_training_tier(&target, &data, os);
            if id == "ltx_video_lora" {
                assert_eq!(
                    resolve(),
                    Some((
                        tier.clone(),
                        TrainingBaseStatus::TrainingCoRequisiteMissing(LTX_GEMMA_CO_REQUISITE),
                    ))
                );
                let gemma_row = model["downloads"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|candidate| {
                        candidate["coRequisite"] == true
                            && candidate["files"] == json!(["gemma/*"])
                            && download_visible_on_os(candidate, os)
                    })
                    .expect("same OS-visible Gemma co-requisite installer row");
                let gemma_snapshot = snapshot(gemma_row);
                let current = gemma_snapshot.join("gemma");
                let older = gemma_snapshot
                    .with_file_name("254989c3ca7ee691187647f350b112c0c448789d")
                    .join("gemma");
                std::fs::create_dir_all(&older).unwrap();
                std::fs::write(older.join("config.json"), r#"{"model_type":"gemma3_text"}"#)
                    .unwrap();
                std::fs::write(older.join("tokenizer.json"), r#"{"model":{"type":"BPE"}}"#)
                    .unwrap();
                write_test_safetensors_with_keys(
                    &older.join("model.safetensors"),
                    &["model.embed_tokens.weight".to_owned()],
                );
                assert_eq!(
                    sceneworks_core::text_encoder_selection::ltx_catalog_gemma_dir(&data),
                    Some(older.clone())
                );
                assert_eq!(resolve(), Some((tier.clone(), TrainingBaseStatus::Ready)));

                std::fs::create_dir_all(&current).unwrap();
                std::fs::copy(older.join("config.json"), current.join("config.json")).unwrap();
                assert_eq!(
                    sceneworks_core::text_encoder_selection::ltx_catalog_gemma_dir(&data),
                    Some(older.clone())
                );
                assert_eq!(resolve(), Some((tier.clone(), TrainingBaseStatus::Ready)));

                for file in ["tokenizer.json", "model.safetensors"] {
                    std::fs::copy(older.join(file), current.join(file)).unwrap();
                }
                assert_eq!(
                    sceneworks_core::text_encoder_selection::ltx_catalog_gemma_dir(&data),
                    Some(current)
                );
            }
            assert_eq!(resolve(), Some((tier.clone(), TrainingBaseStatus::Ready)));
            assert!(crate::training::platform_ltx_training_tier(&target, &data, "macos").is_none());
            if std::env::consts::OS == os {
                // Exercise the actual user-facing readiness and plan-path entrypoints as well.
                assert_eq!(
                    training_base_model_status(&data, &target),
                    TrainingBaseStatus::Ready
                );
                assert_eq!(
                    resolve_base_model_path(&target, &data),
                    tier.display().to_string()
                );
            }

            // An older q4 tree under the same repo's cache cannot stand in for the complete pin.
            let repo_dir = root.parent().unwrap().parent().unwrap();
            std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
            std::fs::write(repo_dir.join("refs").join("main"), "unrelated").unwrap();
            let stale_tier = repo_dir
                .join("snapshots")
                .join("unrelated")
                .join(tier.strip_prefix(&root).unwrap());
            std::fs::create_dir_all(&stale_tier).unwrap();
            for file in core.into_iter().chain(extra.iter().copied()) {
                std::fs::write(stale_tier.join(file), "older fixture").unwrap();
            }
            std::fs::remove_file(tier.join("connector.safetensors")).unwrap();
            assert_eq!(
                resolve(),
                Some((tier, TrainingBaseStatus::TrainingTierMissing))
            );
        }
    }
}

#[test]
fn huggingface_snapshot_dirs_ranks_materialized_over_torn_refs_main() {
    // sc-13915: a torn/empty `refs/main` (or a partial download) must not front an empty snapshot over a
    // fully-materialized sibling — the `.into_iter().next()` callers (training gate/resolver, model
    // catalog) would otherwise report an installed base as missing. Ports the worker's sc-13834 file-count
    // hardening to the rust-api resolver. No HF-cache env here: this drives the helper on an explicit root.
    let temp = tempfile::tempdir().expect("tempdir");
    let repo_root = temp.path().join("models--Foo--bar");
    let snapshots = repo_root.join("snapshots");

    let full = snapshots.join("full_rev");
    let empty = snapshots.join("empty_rev");
    std::fs::create_dir_all(&empty).expect("empty snapshot dir");
    std::fs::create_dir_all(full.join("transformer")).expect("full snapshot tree");
    std::fs::write(full.join("config.json"), "{}").expect("config");
    std::fs::write(full.join("transformer").join("model.safetensors"), "x").expect("weight");
    std::fs::create_dir_all(repo_root.join("refs")).expect("refs dir");

    // `refs/main` points at the EMPTY (torn) snapshot → the materialized one must still be first.
    std::fs::write(repo_root.join("refs").join("main"), "empty_rev").expect("refs/main");
    let ordered = crate::huggingface_snapshot_dirs(&repo_root);
    assert_eq!(
        ordered.first(),
        Some(&full),
        "a materialized snapshot must outrank an empty one a torn refs/main points to"
    );

    // A `refs/main` that names a materialized snapshot is authoritative (stays first); the empty sibling
    // is deprioritized, NOT dropped, so iterate-all scans still see it.
    std::fs::write(repo_root.join("refs").join("main"), "full_rev").expect("refs/main");
    let ordered = crate::huggingface_snapshot_dirs(&repo_root);
    assert_eq!(
        ordered.first(),
        Some(&full),
        "a materialized refs/main is authoritative"
    );
    assert!(
        ordered.contains(&empty),
        "empty snapshots are deprioritized, not removed from the list"
    );
}

#[test]
fn tiered_turnkey_base_trains_on_bf16_tier() {
    // epic 9992 Krea 2 Raw (Path 1): SceneWorks/krea-2-raw-mlx ships bf16/ q8/ q4/ tier subdirs with NO
    // component tree at the snapshot root. Training reads the DENSE bf16 tier; a repo with only the q8
    // GENERATION tier installed is NOT training-ready (no dense weights to LoRA-train on).
    let _env = isolate_hf_cache(); // seed under the tempdir, never a developer's real HF cache (sc-13834)
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");

    let target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|t| t.base_model == "krea_2_raw")
        .expect("krea_2_raw target");
    assert_eq!(
        target.base_model_repo.as_deref(),
        Some("SceneWorks/krea-2-raw-mlx"),
        "Path 1: training shares the generation turnkey re-host"
    );
    let repo = target.base_model_repo.clone().expect("repo set");

    let repo_root = huggingface_repo_cache_path(&data_dir, &repo).expect("repo cache path");
    let revision = "abc123";
    let snapshot = repo_root.join("snapshots").join(revision);
    // Only the q8 GENERATION tier installed so far (no bf16 dense weights).
    std::fs::create_dir_all(snapshot.join("q8").join("transformer")).expect("q8 tree");
    std::fs::create_dir_all(repo_root.join("refs")).expect("create refs");
    std::fs::write(repo_root.join("refs").join("main"), revision).expect("write refs/main");

    // The resolver points training at the bf16 tier (whether or not it is present yet).
    let resolved = resolve_base_model_path(&target, &data_dir);
    assert_eq!(
        resolved,
        snapshot.join("bf16").display().to_string(),
        "training must read the dense bf16 tier of a tiered turnkey"
    );
    // q8-only → NOT training-ready (the run-gate blocks it).
    assert!(
        !training_base_model_installed(&data_dir, &target),
        "a q8-only tiered turnkey is not training-ready"
    );

    // Install the dense bf16 component tree → training-ready.
    std::fs::create_dir_all(snapshot.join("bf16").join("transformer")).expect("bf16 transformer");
    std::fs::create_dir_all(snapshot.join("bf16").join("text_encoder")).expect("bf16 te");
    std::fs::create_dir_all(snapshot.join("bf16").join("vae")).expect("bf16 vae");
    assert!(
        training_base_model_installed(&data_dir, &target),
        "bf16 tier present → training-ready"
    );
}

#[test]
fn sdxl_family_tiered_turnkey_trains_on_its_bf16_unet_tier() {
    // sc-10613: the SDXL family packs its backbone under `unet/`, never `transformer/`. The readiness
    // gate tested `transformer/` only, so a fully-installed SDXL tiered turnkey (Illustrious) read as
    // un-installed forever and Training Studio blocked submit — while the resolver happily pointed at
    // the bf16 tier. Krea/LTX never caught this: they are DiTs and really do have `transformer/`.
    let _env = isolate_hf_cache(); // seed under the tempdir, never a developer's real HF cache (sc-13834)
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");

    // sc-10617: the real `illustrious_xl_v1_lora` registry target now bakes in the tiered-turnkey
    // repo, so assert the registry entry itself — not a synthetic override — resolves to bf16 and
    // gates on that tier. This pins that the shipped training target is training-ready off its turnkey.
    let target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|t| t.base_model == "illustrious_xl_v1")
        .expect("illustrious_xl_v1 target");
    assert_eq!(
        target.base_model_repo.as_deref(),
        Some("SceneWorks/illustrious-xl-v1-mlx"),
        "the Illustrious v1 training target points at its tiered-turnkey re-host"
    );
    assert_eq!(
        target.kernel, "sdxl_lora",
        "Illustrious reuses the SDXL kernel"
    );
    let repo = target.base_model_repo.clone().expect("repo set");

    let repo_root = huggingface_repo_cache_path(&data_dir, &repo).expect("repo cache path");
    let revision = "abc123";
    let snapshot = repo_root.join("snapshots").join(revision);
    // Only the q4 GENERATION tier installed so far (no dense weights).
    std::fs::create_dir_all(snapshot.join("q4").join("unet")).expect("q4 tree");
    std::fs::create_dir_all(repo_root.join("refs")).expect("create refs");
    std::fs::write(repo_root.join("refs").join("main"), revision).expect("write refs/main");

    assert_eq!(
        resolve_base_model_path(&target, &data_dir),
        snapshot.join("bf16").display().to_string(),
        "an SDXL tiered turnkey must resolve training to its dense bf16 tier"
    );
    assert!(
        !training_base_model_installed(&data_dir, &target),
        "a q4-only SDXL turnkey carries no dense weights → not training-ready"
    );

    std::fs::create_dir_all(snapshot.join("bf16").join("unet")).expect("bf16 unet");
    std::fs::create_dir_all(snapshot.join("bf16").join("text_encoder")).expect("bf16 te");
    std::fs::create_dir_all(snapshot.join("bf16").join("vae")).expect("bf16 vae");
    assert!(
        training_base_model_installed(&data_dir, &target),
        "a bf16 tier with a unet/ backbone is training-ready"
    );
}

#[test]
fn flat_diffusers_snapshot_is_not_treated_as_a_tiered_turnkey() {
    // Backward-compat guard for sc-10613: `unet/` at the snapshot root marks a FLAT diffusers tree.
    // It must resolve unchanged, never descend into a `bf16/` subdir — even if a stray tier dir sits
    // alongside it. Driven off a synthetic flat repo rather than a shipped target's `base_model_repo`
    // so it exercises the resolution branch itself, independent of which targets ship a flat repo
    // (the stock `sdxl` target moved to its tiered turnkey in issue #1694 — see
    // `stock_sdxl_target_points_at_installed_turnkey`).
    let _env = isolate_hf_cache(); // seed under the tempdir, never a developer's real HF cache (sc-13834)
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");

    // A real SDXL-family target struct with its repo overridden to a flat upstream diffusers repo,
    // so only the resolution branch under test — not the shipped repo string — drives the assertion.
    let mut target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|t| t.base_model == "sdxl")
        .expect("sdxl target");
    target.base_model_repo = Some("stabilityai/stable-diffusion-xl-base-1.0".to_owned());
    let repo = target.base_model_repo.clone().expect("repo set");

    let repo_root = huggingface_repo_cache_path(&data_dir, &repo).expect("repo cache path");
    let revision = "def456";
    let snapshot = repo_root.join("snapshots").join(revision);
    for component in ["unet", "text_encoder", "vae", "bf16"] {
        std::fs::create_dir_all(snapshot.join(component)).expect("component dir");
    }
    std::fs::create_dir_all(repo_root.join("refs")).expect("create refs");
    std::fs::write(repo_root.join("refs").join("main"), revision).expect("write refs/main");

    assert_eq!(
        resolve_base_model_path(&target, &data_dir),
        snapshot.display().to_string(),
        "a flat diffusers snapshot resolves to the snapshot root, not a bf16 tier"
    );
}

#[test]
fn stock_sdxl_target_points_at_installed_turnkey() {
    // Regression guard for issue #1694: the stock `sdxl` training target must name the same
    // `SceneWorks/sdxl-base-mlx` turnkey the catalog + engine install — pointing at the flat
    // upstream `stabilityai/stable-diffusion-xl-base-1.0` (which nothing downloads) made the
    // pre-flight gate report the installed base as missing and block every real SDXL run.
    // A dense `bf16/` tier resolves for training and passes the install gate; a q4-only install
    // (the generation default) carries no dense weights and must NOT be reported training-ready.
    let _env = isolate_hf_cache(); // seed under the tempdir, never a developer's real HF cache (sc-13834)
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");

    let target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|t| t.base_model == "sdxl")
        .expect("sdxl target");
    assert_eq!(
        target.base_model_repo.as_deref(),
        Some("SceneWorks/sdxl-base-mlx"),
        "the stock SDXL target trains off the installed SceneWorks turnkey"
    );
    let repo = target.base_model_repo.clone().expect("repo set");

    let repo_root = huggingface_repo_cache_path(&data_dir, &repo).expect("repo cache path");
    let revision = "def456";
    let snapshot = repo_root.join("snapshots").join(revision);
    // Only the q4 GENERATION tier installed so far (no dense weights).
    std::fs::create_dir_all(snapshot.join("q4").join("unet")).expect("q4 tree");
    std::fs::create_dir_all(repo_root.join("refs")).expect("create refs");
    std::fs::write(repo_root.join("refs").join("main"), revision).expect("write refs/main");

    assert_eq!(
        resolve_base_model_path(&target, &data_dir),
        snapshot.join("bf16").display().to_string(),
        "the SDXL tiered turnkey resolves training to its dense bf16 tier"
    );
    assert!(
        !training_base_model_installed(&data_dir, &target),
        "a q4-only SDXL turnkey carries no dense weights → not training-ready"
    );

    std::fs::create_dir_all(snapshot.join("bf16").join("unet")).expect("bf16 unet");
    std::fs::create_dir_all(snapshot.join("bf16").join("text_encoder")).expect("bf16 te");
    std::fs::create_dir_all(snapshot.join("bf16").join("vae")).expect("bf16 vae");
    assert!(
        training_base_model_installed(&data_dir, &target),
        "a bf16 tier with a unet/ backbone is training-ready"
    );
}

#[test]
fn epic_8506_rehost_targets_point_at_their_installed_turnkeys() {
    // sc-13860: the epic-8506 MLX re-host moved the catalog to `SceneWorks/*-mlx` turnkeys, but these
    // four targets still named the flat UPSTREAM repos the app no longer downloads, so the pre-flight
    // gate reported the installed base as missing and 400'd every real run (the SDXL #1694 class). Pin
    // that each now names its turnkey AND resolves training to the dense `bf16/` tier the trainer needs,
    // gating on that tier (a q4-only generation install must NOT read as training-ready). One case per
    // backbone shape: DiT turnkeys pack `transformer/` (z-image, SD3.5), the SDXL-arch Kolors packs
    // `unet/` — the same split `bf16_component_tree_present` probes.
    for (base_model, expected_repo, backbone) in [
        (
            "z_image_turbo",
            "SceneWorks/z-image-turbo-mlx",
            "transformer",
        ),
        ("sd3_5_large", "SceneWorks/sd3.5-large-mlx", "transformer"),
        ("sd3_5_medium", "SceneWorks/sd3.5-medium-mlx", "transformer"),
        ("kolors", "SceneWorks/kolors-mlx", "unet"),
    ] {
        let _env = isolate_hf_cache(); // seed under the tempdir, never a developer's real HF cache (sc-13834)
        let temp = tempfile::tempdir().expect("tempdir");
        let data_dir = temp.path().join("data");

        let target = crate::builtin_training_targets()
            .targets
            .into_iter()
            .find(|t| t.base_model == base_model)
            .unwrap_or_else(|| panic!("{base_model} target present"));
        assert_eq!(
            target.base_model_repo.as_deref(),
            Some(expected_repo),
            "{base_model} trains off the installed SceneWorks turnkey, not the dead upstream repo"
        );
        let repo = target.base_model_repo.clone().expect("repo set");

        let repo_root = huggingface_repo_cache_path(&data_dir, &repo).expect("repo cache path");
        let revision = "rev13860";
        let snapshot = repo_root.join("snapshots").join(revision);
        // Only the q4 GENERATION tier installed so far (no dense weights).
        std::fs::create_dir_all(snapshot.join("q4").join(backbone)).expect("q4 tree");
        std::fs::create_dir_all(repo_root.join("refs")).expect("create refs");
        std::fs::write(repo_root.join("refs").join("main"), revision).expect("write refs/main");

        assert_eq!(
            resolve_base_model_path(&target, &data_dir),
            snapshot.join("bf16").display().to_string(),
            "{base_model}: a tiered turnkey resolves training to its dense bf16 tier"
        );
        assert!(
            !training_base_model_installed(&data_dir, &target),
            "{base_model}: a q4-only turnkey carries no dense weights → not training-ready"
        );

        std::fs::create_dir_all(snapshot.join("bf16").join(backbone)).expect("bf16 backbone");
        std::fs::create_dir_all(snapshot.join("bf16").join("text_encoder")).expect("bf16 te");
        std::fs::create_dir_all(snapshot.join("bf16").join("vae")).expect("bf16 vae");
        assert!(
            training_base_model_installed(&data_dir, &target),
            "{base_model}: a bf16 tier with the backbone + TE + VAE is training-ready"
        );
    }
}

#[test]
fn training_base_status_distinguishes_missing_from_tier_missing() {
    // sc-13860 AC #4: a tiered turnkey installed for GENERATION (q4 only, no dense bf16) must gate as
    // `TrainingTierMissing` — an actionable "install the training tier (bf16)" message — NOT the bare
    // `Missing` "not installed", which sent #1694 reporters in circles trying to reinstall a base they
    // already had. A repo with nothing on disk stays `Missing`; a full bf16 tree is `Ready`.
    let _env = isolate_hf_cache(); // seed under the tempdir, never a developer's real HF cache (sc-13834)
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");

    let target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|t| t.base_model == "z_image_turbo")
        .expect("z_image_turbo target");
    let repo = target.base_model_repo.clone().expect("repo set");
    let repo_root = huggingface_repo_cache_path(&data_dir, &repo).expect("repo cache path");
    let assert_catalog_status = |expected| {
        let mut model = json!({"id": target.base_model, "variants": [{"variant": "bf16", "installState": "installed"}]});
        crate::training::annotate_training_base_statuses(
            &mut model,
            std::slice::from_ref(&target),
            &data_dir,
        );
        assert_eq!(model["trainingBaseStatuses"][&target.id]["state"], expected);
    };

    // Nothing on disk → Missing, with the original "not installed / install it from the catalog" text.
    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::Missing
    );
    assert_catalog_status("missing");
    let missing =
        training_base_unavailable_message(TrainingBaseStatus::Missing, &target.base_model)
            .expect("Missing blocks a real run");
    assert!(missing.contains("is not installed"), "{missing}");
    assert!(
        missing.contains("Install it from the model catalog"),
        "{missing}"
    );
    assert!(
        !missing.contains("training tier"),
        "the Missing message must not claim a tier is installed: {missing}"
    );

    // The q4 GENERATION tier installed, no dense bf16 → TrainingTierMissing, with the tier-specific text.
    let revision = "rev13860";
    let snapshot = repo_root.join("snapshots").join(revision);
    std::fs::create_dir_all(snapshot.join("q4").join("transformer")).expect("q4 tree");
    std::fs::create_dir_all(repo_root.join("refs")).expect("create refs");
    std::fs::write(repo_root.join("refs").join("main"), revision).expect("write refs/main");
    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::TrainingTierMissing
    );
    assert_catalog_status("tierMissing");
    let tier = training_base_unavailable_message(
        TrainingBaseStatus::TrainingTierMissing,
        &target.base_model,
    )
    .expect("TrainingTierMissing blocks a real run");
    assert!(tier.contains("training tier"), "{tier}");
    assert!(tier.contains("bf16"), "{tier}");
    assert!(
        tier.contains("installed for generation"),
        "the tier message tells the user their generation install is fine: {tier}"
    );

    // Dense bf16 component tree present → Ready, no error message.
    std::fs::create_dir_all(snapshot.join("bf16").join("transformer")).expect("bf16 transformer");
    std::fs::create_dir_all(snapshot.join("bf16").join("text_encoder")).expect("bf16 te");
    std::fs::create_dir_all(snapshot.join("bf16").join("vae")).expect("bf16 vae");
    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::Ready
    );
    assert_catalog_status("ready");
    assert_eq!(
        training_base_unavailable_message(TrainingBaseStatus::Ready, &target.base_model),
        None,
        "a ready base does not block the run"
    );
}

// ---- macOS Wan training-base resolution (sc-13878) ----
//
// On macOS the Wan targets' diffusers `base_model_repo` is never installed; the native MLX trainer
// loads the `SceneWorks/wan2.2-*-mlx` turnkey instead, so the gate + resolver must key off THAT repo.
// These pin the macOS behavior; the platform-blind manifest side is guarded in sceneworks-core's
// `macos_wan_targets_have_a_macos_installable_mlx_turnkey_base`. macOS-only: off-Mac the overrides are
// inert (`None`) and the shared diffusers-turnkey path — covered above — runs unchanged.

/// Seed a flat MLX Wan tier (the layout the native trainer reads) at `dir`.
#[cfg(target_os = "macos")]
fn seed_wan_mlx_tier(dir: &std::path::Path, dual_expert: bool) {
    std::fs::create_dir_all(dir).expect("tier dir");
    for file in [
        "config.json",
        "t5_encoder.safetensors",
        "vae.safetensors",
        "tokenizer.json",
    ] {
        std::fs::write(dir.join(file), "{}").expect("seed shared component");
    }
    if dual_expert {
        std::fs::write(dir.join("low_noise_model.safetensors"), "x").expect("low expert");
        std::fs::write(dir.join("high_noise_model.safetensors"), "x").expect("high expert");
    } else {
        std::fs::write(dir.join("model.safetensors"), "x").expect("dense expert");
    }
}

/// Materialize an HF-cache snapshot for `repo` under `data_dir` and return the snapshot dir.
#[cfg(target_os = "macos")]
fn materialize_snapshot(
    data_dir: &std::path::Path,
    repo: &str,
    revision: &str,
) -> std::path::PathBuf {
    let repo_root = huggingface_repo_cache_path(data_dir, repo).expect("repo cache path");
    let snapshot = repo_root.join("snapshots").join(revision);
    std::fs::create_dir_all(&snapshot).expect("snapshot dir");
    std::fs::create_dir_all(repo_root.join("refs")).expect("refs dir");
    std::fs::write(repo_root.join("refs").join("main"), revision).expect("refs/main");
    snapshot
}

#[cfg(target_os = "macos")]
#[test]
fn macos_wan_5b_dense_flat_root_is_ready_and_resolves_to_root() {
    // The installed 5B turnkey ships its dense (bf16) weights as flat MLX files at the snapshot ROOT
    // (legacy layout, `quantization: None`), with q4 as a generation subdir. The gate must read Ready
    // and the resolver must hand the trainer the ROOT (its flat files), NOT the diffusers repo.
    let _env = isolate_hf_cache();
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");

    let target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|t| t.base_model == "wan_2_2")
        .expect("wan_lora target");
    // Independently pin the turnkey repo (not read from the map) so a map typo is caught: the gate
    // resolves via `macos_wan_mlx_repo`, and if that drifts from this seed location it finds nothing.
    let snapshot = materialize_snapshot(&data_dir, "SceneWorks/wan2.2-ti2v-5b-mlx", "revwan5b");
    seed_wan_mlx_tier(&snapshot, false); // dense flat root
    seed_wan_mlx_tier(&snapshot.join("q4"), false); // a generation tier that must NOT be selected

    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::Ready,
        "the dense flat-root turnkey is training-ready on macOS"
    );
    assert_eq!(
        resolve_base_model_path(&target, &data_dir),
        snapshot.display().to_string(),
        "the trainer loads the dense flat root, not the q4 tier or the diffusers repo"
    );

    // Mutation check: tear one dense component from the root → the dense tier is gone, and with only the
    // q4 generation tier left the gate is TrainingTierMissing (proves `wan_tier_complete` is load-bearing).
    std::fs::remove_file(snapshot.join("model.safetensors")).expect("remove dense DiT");
    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::TrainingTierMissing,
        "a torn dense tier with only q4 present is not training-ready"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn macos_wan_5b_q4_only_is_training_tier_missing() {
    // A macOS Wan install for GENERATION is q4 by default (no dense bf16). Training needs full precision,
    // so a q4-only turnkey gates as TrainingTierMissing with the actionable "install the bf16 tier" text —
    // NOT the bare Missing that would send the user to reinstall a base they already have.
    let _env = isolate_hf_cache();
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");

    let target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|t| t.base_model == "wan_2_2")
        .expect("wan_lora target");
    let snapshot = materialize_snapshot(&data_dir, "SceneWorks/wan2.2-ti2v-5b-mlx", "revwan5bq4");
    seed_wan_mlx_tier(&snapshot.join("q4"), false); // only the generation tier

    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::TrainingTierMissing
    );
    let message = training_base_unavailable_message(
        TrainingBaseStatus::TrainingTierMissing,
        &target.base_model,
    )
    .expect("TrainingTierMissing blocks a real run");
    assert!(message.contains("bf16"), "{message}");
    assert!(message.contains("installed for generation"), "{message}");
}

#[cfg(target_os = "macos")]
#[test]
fn macos_wan_5b_uninstalled_turnkey_is_missing() {
    // No turnkey on disk → Missing (the base was never installed), NOT a resolve against the diffusers
    // repo that can't exist on macOS.
    let _env = isolate_hf_cache();
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");

    let target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|t| t.base_model == "wan_2_2")
        .expect("wan_lora target");

    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::Missing
    );
}

#[cfg(target_os = "macos")]
#[test]
fn macos_wan_a14b_bf16_subdir_dual_expert_is_ready() {
    // The A14B MoE turnkeys ship their dense tier as a `bf16/` SUBDIR of dual-expert files
    // (low_noise + high_noise). The resolver descends into `bf16/`; the gate reads Ready. Covers BOTH
    // A14B siblings (T2V + I2V) — the story is titled "5B" but the fix must cover all three Wan targets.
    let _env = isolate_hf_cache();
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");

    for (base_model, repo, revision) in [
        (
            "wan_2_2_t2v_14b",
            "SceneWorks/wan2.2-t2v-a14b-mlx",
            "revt2v14b",
        ),
        (
            "wan_2_2_i2v_14b",
            "SceneWorks/wan2.2-i2v-a14b-mlx",
            "revi2v14b",
        ),
    ] {
        let target = crate::builtin_training_targets()
            .targets
            .into_iter()
            .find(|t| t.base_model == base_model)
            .unwrap_or_else(|| panic!("{base_model} training target present"));
        let snapshot = materialize_snapshot(&data_dir, repo, revision);
        seed_wan_mlx_tier(&snapshot.join("q4"), true); // generation tier (not selected)
        seed_wan_mlx_tier(&snapshot.join("bf16"), true); // dense training tier

        assert_eq!(
            training_base_model_status(&data_dir, &target),
            TrainingBaseStatus::Ready,
            "{base_model}: dense bf16 dual-expert tier is training-ready"
        );
        assert_eq!(
            resolve_base_model_path(&target, &data_dir),
            snapshot.join("bf16").display().to_string(),
            "{base_model}: the dual-expert trainer loads the dense bf16 subdir"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "real weights: needs the SceneWorks/wan2.2-ti2v-5b-mlx turnkey (dense/bf16 tier) in the HF cache"]
fn macos_wan_5b_real_turnkey_is_training_ready() {
    // Walking-skeleton proof against REAL installed weights: run the production gate + resolver against
    // the developer's actual HF hub cache and confirm the installed Wan 5B turnkey is training-ready and
    // the resolved dir holds the flat MLX files the native trainer loads. Run with:
    //   cargo test -p sceneworks-rust-api --lib macos_wan_5b_real_turnkey_is_training_ready -- --ignored
    // (In production the app defaults HF_HOME to ~/.cache/huggingface at startup, server.rs; the test
    // runner strips it, so pin the real hub explicitly.)
    let home = std::path::PathBuf::from(std::env::var("HOME").expect("HOME"));
    let _env = pin_hf_hub_cache(&home.join(".cache").join("huggingface").join("hub"));
    let data_dir = home.join("SceneWorks").join("data");
    let target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|t| t.base_model == "wan_2_2")
        .expect("wan_lora target");

    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::Ready,
        "the installed Wan 5B turnkey must be training-ready (install its dense bf16 tier if this fails)"
    );

    let resolved = resolve_base_model_path(&target, &data_dir);
    let dir = std::path::Path::new(&resolved);
    for file in [
        "model.safetensors",
        "config.json",
        "t5_encoder.safetensors",
        "vae.safetensors",
        "tokenizer.json",
    ] {
        assert!(
            dir.join(file).exists(),
            "resolved training dir {resolved} must hold the flat MLX file `{file}` the trainer reads"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn macos_wan_repos_match_manifest_macos_downloads() {
    // Pin the rust-api `macos_wan_mlx_repo` map to the manifest's macOS download repo for each Wan base,
    // so the two cannot drift (the gate/resolver only work if they resolve the repo macOS actually
    // installs). Complements the platform-blind sceneworks-core guard.
    use sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS;
    use sceneworks_core::jsonc::strip_jsonc_comments;
    use std::collections::BTreeSet;

    let raw = BUILTIN_MANIFESTS
        .iter()
        .find(|(name, _)| *name == "builtin.models.jsonc")
        .map(|(_, contents)| *contents)
        .expect("builtin.models.jsonc embedded");
    let catalog: Value = serde_json::from_str(&strip_jsonc_comments(raw)).expect("manifest parses");
    let models = catalog["models"].as_array().expect("models array");

    // The BASE download repos macOS installs, excluding co-requisites — the A14B entries carry a
    // `lightx2v/Wan2.2-Lightning` co-requisite (sc-10030) that installs ALONGSIDE the base, not AS it,
    // so it is not the training base the map resolves.
    let macos_base_download_repos = |base_model: &str| -> BTreeSet<String> {
        models
            .iter()
            .find(|m| m["id"].as_str() == Some(base_model))
            .and_then(|m| m["downloads"].as_array())
            .expect("base model entry with downloads")
            .iter()
            .filter(|d| !crate::models::is_co_requisite_download(d))
            .filter(|d| match d.get("platforms").and_then(Value::as_array) {
                None => true,
                Some(platforms) => platforms.iter().any(|p| p.as_str() == Some("macos")),
            })
            .filter_map(|d| d["repo"].as_str().map(str::to_owned))
            .collect()
    };

    for base_model in ["wan_2_2", "wan_2_2_t2v_14b", "wan_2_2_i2v_14b"] {
        let mapped = crate::training::macos_wan_mlx_repo(base_model)
            .unwrap_or_else(|| panic!("{base_model} is mapped to a macOS turnkey"));
        assert_eq!(
            macos_base_download_repos(base_model),
            BTreeSet::from([mapped.to_owned()]),
            "{base_model}: the rust-api macOS turnkey map ({mapped}) must equal the manifest's macOS \
             base download repo(s) — they drifted"
        );
    }
}

#[test]
fn resolve_base_model_path_prefers_converted_mlx_dir_for_conversion_models() {
    // `requiresConversion` models (Wan) keep usable weights in <data>/models/mlx/<id>, while the
    // HF cache holds only the native *source* checkpoint the converter consumes. Resolving Wan
    // training to the HF source made the trainer fail ("wan umt5 tokenizer: No such file"); it
    // must read the converted dir, mirroring inference's local_mlx_dir.
    let _env = isolate_hf_cache(); // seed under the tempdir, never a developer's real HF cache (sc-13834)
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");

    let target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|t| t.base_model == "wan_2_2")
        .expect("wan_2_2 (TI2V-5B) target");
    let repo = target.base_model_repo.clone().expect("repo set");

    // Materialize BOTH: the HF source snapshot (native checkpoint) and the converted MLX dir.
    // The converted dir must win.
    let repo_root = huggingface_repo_cache_path(&data_dir, &repo).expect("repo cache path");
    let snapshot = repo_root.join("snapshots").join("rev0");
    std::fs::create_dir_all(&snapshot).expect("create snapshot");
    std::fs::create_dir_all(repo_root.join("refs")).expect("create refs");
    std::fs::write(repo_root.join("refs").join("main"), "rev0").expect("write refs/main");

    let converted = data_dir.join("models").join("mlx").join("wan_2_2");
    std::fs::create_dir_all(&converted).expect("create converted dir");
    std::fs::write(converted.join("config.json"), "{}").expect("write config.json");

    let resolved = resolve_base_model_path(&target, &data_dir);

    assert_eq!(
        resolved,
        converted.display().to_string(),
        "conversion models must resolve to the converted MLX dir, not the HF source snapshot"
    );

    // Without the converted dir (config.json gates it), it falls back to the HF snapshot.
    std::fs::remove_file(converted.join("config.json")).expect("remove config.json");
    assert_eq!(
        resolve_base_model_path(&target, &data_dir),
        snapshot.display().to_string(),
        "with no converted dir, fall back to the HF snapshot"
    );
}

/// Every decoded-x0 and latent auxiliary loss refusal names its weight field in the HTTP error.
#[tokio::test]
async fn create_training_job_reports_each_aux_section_on_its_weight_key() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Aux field errors",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id");
    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = |id: &str| {
        registry["targets"]
            .as_array()
            .expect("target list")
            .iter()
            .find(|target| target["id"] == id)
            .unwrap_or_else(|| panic!("{id} target"))
            .clone()
    };
    let z_image = target("z_image_turbo_lora");
    let ltx25 = target("ltx_2_5_video_lora");
    let path = format!("/api/v1/projects/{project_id}/training/jobs");
    let submit = |target: &Value, extra: Value| {
        let mut config = target["defaults"].clone();
        for (key, value) in extra.as_object().expect("extra advanced keys") {
            config["advanced"][key] = value.clone();
        }
        request(
            app.clone(),
            "POST",
            &path,
            json!({
                "targetId": target["id"],
                "datasetId": "ds_missing",
                "config": config,
                "outputName": "Aux",
                "dryRun": true
            }),
        )
    };
    for (key, advertised_on_ltx) in [
        ("depthAnchoringWeight", true),
        ("bodyProportionWeight", true),
        ("bodyShapeWeight", true),
        ("normalWeight", true),
        ("identityLossWeight", true),
        ("faceLandmarkLossWeight", true),
        ("vaeAnchorWeight", true),
        ("latentLpipsWeight", false),
    ] {
        let (status, error) = submit(&z_image, json!({ key: 1000.0 })).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{key} out of range: {error}"
        );
        assert_eq!(error["code"], "training_field_error", "{key}: {error}");
        assert_eq!(error["context"]["field"], key, "{key}: {error}");

        let (status, error) = submit(&z_image, json!({ key: 0.01 })).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{key} in range: {error}");
        assert_eq!(error["detail"], "Training dataset not found", "{key}");

        let (status, error) = submit(&ltx25, json!({ key: 0.01, "ltxWorkflow": "t2a_lora" })).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{key} LTX-2.5 T2A: {error}"
        );
        assert_eq!(error["code"], "training_field_error", "{key}: {error}");
        assert_eq!(error["context"]["field"], key, "{key}: {error}");
        let expected = if advertised_on_ltx {
            "generates none"
        } else {
            "does not support"
        };
        assert!(
            error["detail"]
                .as_str()
                .is_some_and(|detail| detail.contains(expected)),
            "{key} LTX-2.5 T2A: {error}",
        );
    }
    // E-LatentLPIPS's combination refusal (a full fine-tune) on a target that advertises it.
    let (status, error) = submit(
        &z_image,
        json!({ "latentLpipsWeight": 0.01, "networkType": "full" }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "latentLpipsWeight full: {error}"
    );
    assert_eq!(error["code"], "training_field_error", "{error}");
    assert_eq!(error["context"]["field"], "latentLpipsWeight", "{error}");
    assert!(
        error["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("not a full fine-tune")),
        "{error}"
    );
}

/// Epic 2123 JSON-null policy: an explicit `null` on every technique key means absent — the job
/// passes validation exactly as if the keys were omitted (and then hits the missing-dataset
/// tripwire). Mutation: read any one key with `advanced.get` instead of `technique_value` ⇒ that key
/// becomes a type error and this goes red.
#[tokio::test]
async fn create_training_job_treats_null_technique_keys_as_absent() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Null technique keys",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id");
    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = registry["targets"]
        .as_array()
        .expect("target list")
        .iter()
        .find(|target| target["id"] == "z_image_turbo_lora")
        .expect("Z-Image target")
        .clone();
    let mut config = target["defaults"].clone();
    for key in sceneworks_core::training::TECHNIQUE_KEYS {
        config["advanced"][key] = Value::Null;
    }
    let (status, error) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": "z_image_turbo_lora",
            "datasetId": "ds_missing",
            "config": config,
            "outputName": "Nulls",
            "dryRun": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{error}");
    assert_eq!(error["detail"], "Training dataset not found");
}

/// sc-24829 (epic 2123 E6): the caption dialog's trigger-word limits are the API's. The web
/// constant lives in `apps/web/src/training/joyCaptionPrompts.js`; read it so the two cannot drift.
/// Mutation: change either side's number ⇒ red.
#[test]
fn web_caption_trigger_word_limits_match_the_api() {
    let source = include_str!("../../../web/src/training/joyCaptionPrompts.js");
    let prefix = "export const captionTriggerWordLimits = ";
    let line = source
        .lines()
        .find(|line| line.starts_with(prefix))
        .expect("captionTriggerWordLimits is exported by joyCaptionPrompts.js");
    let read = |name: &str| -> usize {
        let start = line
            .find(&format!("{name}: "))
            .unwrap_or_else(|| panic!("{name} missing from {line}"))
            + name.len()
            + 2;
        line[start..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect::<String>()
            .parse()
            .unwrap_or_else(|error| panic!("{name} is not a numeric literal: {line} ({error})"))
    };
    assert_eq!(
        read("maxWords"),
        crate::training::TRAINING_CAPTION_TRIGGER_WORDS_MAX
    );
    assert_eq!(
        read("maxLength"),
        crate::training::TRAINING_CAPTION_TRIGGER_WORD_MAX_CHARS
    );
}

/// Materialize a resolvable HF-cache snapshot for `repo` (refs/main → `revision`), returning its dir.
fn seed_hf_snapshot(data_dir: &std::path::Path, repo: &str, revision: &str) -> std::path::PathBuf {
    let repo_root = huggingface_repo_cache_path(data_dir, repo).expect("repo cache path");
    let snapshot = repo_root.join("snapshots").join(revision);
    std::fs::create_dir_all(&snapshot).expect("snapshot dir");
    std::fs::create_dir_all(repo_root.join("refs")).expect("refs dir");
    std::fs::write(repo_root.join("refs").join("main"), revision).expect("refs/main");
    snapshot
}

#[test]
fn flux3_training_base_requires_exact_publisher_revision_and_receipt() {
    use sceneworks_core::training::flux3::{BASE_ID, BASE_REPO, BASE_REVISION};
    let _env = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    let target = sceneworks_core::training::flux3::target(false);
    let wrong = seed_hf_snapshot(temp.path(), BASE_REPO, "different-revision");
    std::fs::write(wrong.join("config.json"), "{}").unwrap();
    let pin = seed_hf_snapshot(temp.path(), BASE_REPO, BASE_REVISION);
    std::fs::write(pin.join("config.json"), "{}").unwrap();
    let converted = temp.path().join("models").join("mlx").join(BASE_ID);
    std::fs::create_dir_all(&converted).unwrap();
    std::fs::write(converted.join("config.json"), "{}").unwrap();
    let placeholder = temp.path().join("models").join(BASE_ID);
    std::fs::create_dir_all(&placeholder).unwrap();
    std::fs::write(placeholder.join("config.json"), "{}").unwrap();
    assert_eq!(
        crate::training::resolve_base_model_path(&target, temp.path()),
        placeholder.display().to_string()
    );
    assert_ne!(placeholder, pin, "unreceipted HF bytes are never selected");
    assert!(matches!(
        crate::training::training_base_model_status(temp.path(), &target),
        crate::training::TrainingBaseStatus::Missing
    ));
    let raw = sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS
        .iter()
        .find(|(name, _)| *name == "builtin.models.jsonc")
        .unwrap()
        .1;
    let catalog: Value =
        serde_json::from_str(&sceneworks_core::jsonc::strip_jsonc_comments(raw)).unwrap();
    let base = catalog["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["id"] == BASE_ID)
        .unwrap();
    assert_eq!(base["downloads"][0]["repo"], BASE_REPO);
    assert_eq!(base["downloads"][0]["revision"], BASE_REVISION);
}

#[tokio::test]
async fn flux3_training_surface_preserves_both_targets_and_adapter_identity() {
    async fn duplicate_isolated(
        app: &axum::Router,
        data_dir: &std::path::Path,
        source_id: &str,
        checkpoint: &std::path::Path,
    ) -> Value {
        let (_, before) = request(
            app.clone(),
            "GET",
            &format!("/api/v1/jobs/{source_id}"),
            Value::Null,
        )
        .await;
        assert!(
            ["running", "queued"].contains(&before["status"].as_str().unwrap()),
            "{before}"
        );
        let source_payload = private_training_payload(data_dir, source_id);
        let source_plan = &source_payload["plan"];
        let bytes = std::fs::read(checkpoint).unwrap();
        // Explicitly resend the old bindings and a resume request: server-owned duplicate bindings
        // must win in the ACTUALLY STORED job, not just in a pre-validation temporary value.
        let mut requested_plan = source_plan.clone();
        requested_plan["config"]["advanced"]["resume"] = json!(true);
        let (status, duplicate) = request(app.clone(), "POST", &format!("/api/v1/jobs/{source_id}/duplicate"), json!({"payloadChanges":{"plan":requested_plan,"manifestEntry":before["payload"]["manifestEntry"]}})).await;
        assert_eq!(status, StatusCode::CREATED, "{duplicate}");
        let duplicate_id = duplicate["id"].as_str().unwrap();
        assert_ne!(duplicate_id, source_id);
        let (_, stored) = request(
            app.clone(),
            "GET",
            &format!("/api/v1/jobs/{duplicate_id}"),
            Value::Null,
        )
        .await;
        assert_eq!(stored["payload"], duplicate["payload"]);
        let stored_payload = private_training_payload(data_dir, duplicate_id);
        let plan = &stored_payload["plan"];
        let entry = &stored["payload"]["manifestEntry"];
        let id = entry["id"].as_str().unwrap();
        assert_ne!(
            id,
            before["payload"]["manifestEntry"]["id"].as_str().unwrap()
        );
        assert_eq!(plan["jobId"], duplicate_id);
        assert_eq!(plan["provenance"]["sourceJobId"], duplicate_id);
        assert_eq!(entry["provenance"]["trainingJobId"], duplicate_id);
        assert_eq!(plan["output"]["loraId"], id);
        assert_eq!(plan["provenance"]["outputLoraId"], id);
        assert_ne!(
            plan["output"]["outputDir"],
            source_plan["output"]["outputDir"]
        );
        assert_eq!(
            std::path::Path::new(plan["output"]["outputDir"].as_str().unwrap())
                .file_name()
                .unwrap()
                .to_str()
                .unwrap(),
            id
        );
        assert_eq!(
            plan["output"]["fileName"],
            source_plan["output"]["fileName"]
        );
        assert_eq!(entry["files"][0], plan["output"]["fileName"]);
        assert_eq!(entry["source"]["path"], format!("loras/{id}"));
        assert_eq!(plan["target"], source_plan["target"]);
        assert_eq!(plan["dataset"], source_plan["dataset"]);
        let mut expected_config = source_plan["config"].clone();
        expected_config["advanced"]["resume"] = json!(false);
        assert_eq!(plan["config"], expected_config);
        assert_eq!(plan["provenance"]["configSnapshot"], expected_config);
        assert_eq!(entry["provenance"]["configSnapshot"], expected_config);
        assert!(stored["result"].get("resumeCheckpointStep").is_none());
        assert!(
            !std::path::Path::new(plan["output"]["outputDir"].as_str().unwrap())
                .join(checkpoint.file_name().unwrap())
                .exists()
        );
        assert_eq!(std::fs::read(checkpoint).unwrap(), bytes);
        let (_, after) = request(
            app.clone(),
            "GET",
            &format!("/api/v1/jobs/{source_id}"),
            Value::Null,
        )
        .await;
        assert_eq!(after["payload"], before["payload"]);
        assert_eq!(after["result"], before["result"]);
        let (status, _) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{duplicate_id}/cancel"),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        stored
    }
    let _env = isolate_hf_cache();
    let temp = tempfile::tempdir().unwrap();
    let settings = test_settings(&temp);
    let placeholder = settings.data_dir.join("models").join("flux3_klein_base");
    std::fs::create_dir_all(&placeholder).unwrap();
    std::fs::write(placeholder.join("config.json"), "{}").unwrap();
    let app = create_app(settings.clone()).unwrap();
    let (_, project) =
        crate::tests::support::create_project_with_request(app.clone(), &"Flux3 Training", request)
            .await;
    let project = project["id"].as_str().unwrap();
    let (_, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project}/assets"),
        "target.png",
        "image/png",
        b"declared synthetic fixture, not model evidence",
    )
    .await;
    let asset = asset["id"].as_str().unwrap();
    for edit in [false, true] {
        let mut item = json!({"assetId":asset,"caption":{"text":"make the wall blue"}});
        if edit {
            item["references"] = json!([{"assetId":asset}]);
        }
        let (_, dataset) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/projects/{project}/training/datasets"),
            json!({"name":"synthetic fixture", "items":[item]}),
        )
        .await;
        let target = sceneworks_core::training::flux3::target(edit);
        let mut config = target.defaults.clone();
        config.rank = 8;
        config.alpha = 12.into();
        config
            .advanced
            .get_mut("flux3")
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("caption_dropout".into(), json!(0.25));
        let mut body = json!({"targetId":target.id, "datasetId":dataset["id"], "config":config, "outputName":"Flux3 Adapter", "dryRun":true});
        let path = format!("/api/v1/projects/{project}/training/jobs");
        let mut ordinary = body.clone();
        ordinary["dryRun"] = json!(false);
        let (status, missing) = request(app.clone(), "POST", &path, ordinary).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{missing}");
        assert!(
            missing.to_string().contains("not installed"),
            "a dry-plan placeholder must not authorize training: {missing}"
        );
        let (status, job) = request(app.clone(), "POST", &path, body.clone()).await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        let plan = &job["payload"]["plan"];
        assert_eq!(plan["target"]["baseModel"], "flux3_klein_base");
        assert_eq!(plan["target"]["kernel"], target.kernel);
        assert_eq!(plan["config"]["rank"], 8);
        assert_eq!(plan["config"]["alpha"], 12);
        assert_eq!(plan["config"]["advanced"]["flux3"]["caption_dropout"], 0.25);
        assert_eq!(
            plan["dataset"]["items"][0]
                .get("referenceImagePaths")
                .and_then(Value::as_array)
                .map_or(0, Vec::len),
            usize::from(edit)
        );
        let entry = &job["payload"]["manifestEntry"];
        assert_eq!(entry["baseModel"], "flux3_klein_base");
        assert_eq!(entry["family"], "flux3");
        assert_eq!(entry["files"][0], plan["output"]["fileName"]);
        body["config"]["advanced"]["flux3"]["not_a_source_option"] = json!(true);
        let (status, _) = request(app.clone(), "POST", &path, body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        body["config"]["advanced"]["flux3"]
            .as_object_mut()
            .unwrap()
            .remove("not_a_source_option");
        body["config"]["advanced"]["resume"] = json!(true);
        let (status, error) = request(app.clone(), "POST", &path, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(error.to_string().contains("queue entry"), "{error}");
        let id = job["id"].as_str().unwrap();
        let claim = claim_training_job_as_mlx_worker(&app, id).await;
        // Declared synthetic host checkpoint: no real model/training claim is made by this API
        // filename-discovery fixture. The worker test covers native identity/admission separately.
        let output = private_training_output_dir(&settings.data_dir, id);
        std::fs::create_dir_all(&output).unwrap();
        let stem = sceneworks_core::training_paths::training_resume_stem(
            plan["output"]["fileName"].as_str().unwrap(),
        );
        let checkpoint = output.join(format!("{stem}-step000100.resume.safetensors"));
        write_test_safetensors(&checkpoint);
        let checkpoint_bytes = std::fs::read(&checkpoint).unwrap();
        let (status, progress) = request(app.clone(), "POST", &format!("/api/v1/jobs/{id}/progress"), with_attempt_claim(json!({"status":"running","stage":"training","progress":0.1,"message":"Synthetic checkpoint saved","workerId":TEST_TRAINING_WORKER_ID,"result":{"resumeCheckpointStep":100}}), &claim)).await;
        assert_eq!(status, StatusCode::OK, "{progress}");
        let active_duplicate = duplicate_isolated(&app, &settings.data_dir, id, &checkpoint).await;
        let (status, _) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{id}/progress"),
            with_attempt_claim(
                json!({
                    "status":"canceled", "stage":"canceled", "progress":1,
                    "workerId":TEST_TRAINING_WORKER_ID, "message":"Synthetic stopped run"
                }),
                &claim,
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        {
            for (pointer, changed) in [
                ("/target/baseModel", json!("flux3_klein")),
                ("/config/advanced/flux3/caption_dropout", json!(0.6)),
                ("/dataset/items/0/caption", json!("different instruction")),
                ("/output/fileName", json!("different.safetensors")),
            ] {
                let mut altered = plan.clone();
                *altered.pointer_mut(pointer).unwrap() = changed;
                let (status, error) = request(
                    app.clone(),
                    "POST",
                    &format!("/api/v1/jobs/{id}/retry"),
                    json!({"resume":true,"payloadChanges":{"plan":altered}}),
                )
                .await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{pointer}: {error}");
                assert!(
                    error.to_string().contains("checkpoint identity mismatch"),
                    "{error}"
                );
                assert_eq!(std::fs::read(&checkpoint).unwrap(), checkpoint_bytes);
            }
            let (status, resumed) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{id}/retry"),
                json!({"resume":true}),
            )
            .await;
            assert_eq!(status, StatusCode::CREATED, "{resumed}");
            let mut expected = plan.clone();
            expected["config"]["advanced"]["resume"] = json!(true);
            assert_eq!(resumed["payload"]["plan"], expected);
            assert_eq!(std::fs::read(&checkpoint).unwrap(), checkpoint_bytes);
            assert_eq!(
                resumed["payload"]["manifestEntry"]["baseModel"],
                "flux3_klein_base"
            );
            let resumed_id = resumed["id"].as_str().unwrap();
            assert_eq!(
                resumed["payload"]["plan"]["config"]["advanced"]["resume"],
                true
            );
            let resumed_duplicate =
                duplicate_isolated(&app, &settings.data_dir, resumed_id, &checkpoint).await;
            assert_ne!(
                resumed_duplicate["payload"]["plan"]["output"]["loraId"],
                active_duplicate["payload"]["plan"]["output"]["loraId"]
            );
            let (status, _) = request(
                app.clone(),
                "POST",
                &format!("/api/v1/jobs/{resumed_id}/cancel"),
                Value::Null,
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(std::fs::read(&checkpoint).unwrap(), checkpoint_bytes);
        }
    }
}

fn qwen_image_2_1_training_target() -> sceneworks_core::training::TrainingTarget {
    crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|target| target.id == "qwen_image_2_1_lora")
        .expect("Qwen Image 2.1 training target")
}

/// sc-24159: 2.1 trains the dense bf16 base only (QLoRA is an epic non-goal). Its bf16 tier is the
/// upstream `Qwen/Qwen-Image-2.1` snapshot and its q8/q4 tiers a SEPARATE SceneWorks re-host, so a
/// host that installed only a quantized tier must hear "install the bf16 tier", not "not installed".
#[test]
fn qwen_image_2_1_training_needs_the_bf16_tier_not_a_quantized_one() {
    let _env = isolate_hf_cache();
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path().join("data");
    let target = qwen_image_2_1_training_target();

    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::Missing,
        "nothing installed is the generic install message"
    );

    // Only the q4 generation tier from the re-host.
    let rehost = seed_hf_snapshot(&data_dir, "SceneWorks/qwen-image-2-1-mlx", "rehost-rev");
    std::fs::create_dir_all(rehost.join("q4").join("transformer")).expect("q4 tier");
    let status = training_base_model_status(&data_dir, &target);
    assert_eq!(status, TrainingBaseStatus::TrainingTierMissing);
    let message = training_base_unavailable_message(status, &target.base_model)
        .expect("a quantized-only install blocks a real run");
    assert!(
        message.contains("bf16") && message.contains("qwen_image_2_1"),
        "the refusal must say to install the bf16 tier: {message}"
    );

    // The dense upstream snapshot is the training base, resolved flat (no `bf16/` subdir).
    let dense = seed_hf_snapshot(&data_dir, "Qwen/Qwen-Image-2.1", "dense-rev");
    std::fs::write(dense.join("config.json"), "{}").expect("dense snapshot marker");
    assert_eq!(
        training_base_model_status(&data_dir, &target),
        TrainingBaseStatus::Ready
    );
    assert_eq!(
        resolve_base_model_path(&target, &data_dir),
        dense.display().to_string(),
        "training reads the dense upstream snapshot, never the q8/q4 re-host"
    );
}

/// Pin the split-repo map to the manifest so the quantized-only detection cannot drift from what
/// the catalog actually installs: the 2.1 quantized repos are exactly the manifest's non-bf16 tier
/// repos, and the target's dense repo is exactly its `bf16` tier repo.
#[test]
fn quantized_generation_repos_match_the_manifest_tiers() {
    use sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS;
    use sceneworks_core::jsonc::strip_jsonc_comments;
    use std::collections::BTreeSet;

    let raw = BUILTIN_MANIFESTS
        .iter()
        .find(|(name, _)| *name == "builtin.models.jsonc")
        .map(|(_, contents)| *contents)
        .expect("builtin.models.jsonc embedded");
    let catalog: Value = serde_json::from_str(&strip_jsonc_comments(raw)).expect("manifest parses");
    let downloads = catalog["models"]
        .as_array()
        .expect("models array")
        .iter()
        .find(|model| model["id"] == json!("qwen_image_2_1"))
        .and_then(|model| model["downloads"].as_array())
        .expect("qwen_image_2_1 downloads")
        .clone();
    let repos_for = |bf16: bool| -> BTreeSet<String> {
        downloads
            .iter()
            .filter(|download| (download["variant"] == json!("bf16")) == bf16)
            .filter_map(|download| download["repo"].as_str().map(str::to_owned))
            .collect()
    };
    let target = qwen_image_2_1_training_target();
    assert_eq!(
        repos_for(true),
        BTreeSet::from([target.base_model_repo.clone().expect("dense repo")])
    );
    assert_eq!(
        repos_for(false),
        crate::training::quantized_generation_repos("qwen_image_2_1")
            .iter()
            .map(|repo| (*repo).to_owned())
            .collect::<BTreeSet<_>>()
    );
}

/// sc-24159 (epic 24107 E12): the research-only restriction is shown before a 2.1 run starts, and the
/// API is the backstop — a real run without the acknowledgment is refused with the same code as the
/// pre-download gate. With it, the run queues and the adapter's library entry records the base model,
/// the `qwen-image-2-1` family and the Qwen RESEARCH licence.
#[tokio::test]
async fn qwen_image_2_1_real_training_requires_the_licence_and_records_it_on_the_adapter() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");
    seed_pinned_training_base_fixture(&settings.data_dir, "qwen_image_2_1");

    let (_, project) =
        crate::tests::support::create_project_with_request(app.clone(), &"Qwen Training", request)
            .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let (_, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "Portrait.PNG",
        "image/png",
        b"png-bytes",
    )
    .await;
    let asset_id = asset["id"].as_str().expect("asset id").to_owned();
    let (_, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Qwen set",
            "items": [{ "assetId": asset_id, "caption": { "text": "qwnStyle portrait" } }]
        }),
    )
    .await;
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let target = qwen_image_2_1_training_target();
    let jobs_path = format!("/api/v1/projects/{project_id}/training/jobs");
    let body_with = |acknowledged: Option<bool>, dry_run: bool| {
        let mut body = json!({
            "targetId": target.id,
            "datasetId": dataset_id,
            "config": target.defaults,
            "outputName": "Qwen Style",
            "dryRun": dry_run
        });
        if let Some(acknowledged) = acknowledged {
            body["licenseAcknowledged"] = json!(acknowledged);
        }
        body
    };
    let body_for = |acknowledged: Option<bool>| body_with(acknowledged, false);

    // The acceptance travels with an accepted job (so retry/duplicate re-validate), and is never
    // stamped onto one that did not assert it — flipping that stored dry run to a real run through
    // duplicate is refused by the raw-job gate.
    let (status, acked_dry) =
        request(app.clone(), "POST", &jobs_path, body_with(Some(true), true)).await;
    assert_eq!(status, StatusCode::CREATED, "{acked_dry}");
    assert_eq!(acked_dry["payload"]["licenseAcknowledged"], json!(true));
    // E12 on every host: the adapter entry this job would register records base, family, licence.
    let dry_entry = &acked_dry["payload"]["manifestEntry"];
    assert_eq!(dry_entry["baseModel"], "qwen_image_2_1");
    assert_eq!(dry_entry["family"], "qwen-image-2-1");
    assert_eq!(dry_entry["license"], "Qwen RESEARCH LICENSE AGREEMENT");
    let (status, bare_dry) = request(app.clone(), "POST", &jobs_path, body_with(None, true)).await;
    assert_eq!(status, StatusCode::CREATED, "{bare_dry}");
    assert!(bare_dry["payload"].get("licenseAcknowledged").is_none());
    let bare_id = bare_dry["id"].as_str().expect("job id");
    let (status, body) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{bare_id}/duplicate"),
        json!({ "payloadChanges": { "dryRun": false } }),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert_eq!(body["code"], json!("license_acknowledgment_required"));

    for acknowledged in [None, Some(false)] {
        let (status, body) = request(app.clone(), "POST", &jobs_path, body_for(acknowledged)).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{acknowledged:?}: {body}");
        assert_eq!(body["code"], json!("license_acknowledgment_required"));
        let detail = body["detail"].as_str().unwrap_or_default();
        assert!(
            detail.contains("Qwen RESEARCH LICENSE AGREEMENT"),
            "the refusal names the licence: {detail}"
        );
    }

    // sc-24160: both native backends train 2.1, so an accepted real run queues on every host (the
    // off-Mac host refusal no longer applies to it).
    let (status, job) = request(app.clone(), "POST", &jobs_path, body_for(Some(true))).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["licenseAcknowledged"], json!(true));
    assert_eq!(
        job["payload"]["plan"]["target"]["kernel"],
        "qwen_image_2_1_lora"
    );
    let entry = &job["payload"]["manifestEntry"];
    assert_eq!(entry["baseModel"], "qwen_image_2_1");
    assert_eq!(entry["family"], "qwen-image-2-1");
    assert_eq!(entry["license"], "Qwen RESEARCH LICENSE AGREEMENT");
    assert_eq!(
        entry["licenseUrl"],
        json!(sceneworks_core::training::QWEN_IMAGE_2_1_LICENSE_URL)
    );
}

/// sc-24159: off-Mac only candle workers train, so a real run for a kernel with no candle trainer is
/// refused at submit rather than queued forever. Generic over the candle-routed kernel list; sc-24160
/// added the 2.1 candle lane, so Qwen Image 2.1 is now submittable off-Mac too.
#[test]
fn training_host_gate_refuses_kernels_no_local_worker_can_run() {
    let targets = crate::builtin_training_targets().targets;
    let qwen = qwen_image_2_1_training_target();
    // sc-24160: the Candle trainer lifts the off-Mac refusal for 2.1.
    assert!(
        crate::training::training_host_unavailable_message(&qwen, false).is_none(),
        "Qwen Image 2.1 has a candle trainer — it must be submittable off-Mac"
    );
    // The gate itself stays live for any kernel without a candle trainer.
    let mut mlx_only = qwen.clone();
    mlx_only.kernel = "hypothetical_mlx_only_lora".to_owned();
    let message = crate::training::training_host_unavailable_message(&mlx_only, false)
        .expect("a kernel with no candle trainer is refused off-Mac");
    assert!(
        message.contains("Apple Silicon") && message.contains(&mlx_only.name),
        "{message}"
    );
    assert!(crate::training::training_host_unavailable_message(&mlx_only, true).is_none());
    // sc-24162: the 2.1 instruction-EDIT kernel has its Candle trainer too, so it is submittable
    // off-Mac like its T2I sibling.
    let edit = targets
        .iter()
        .find(|target| target.id == "qwen_image_2_1_edit_lora")
        .expect("2.1 edit target ships");
    assert!(
        crate::training::training_host_unavailable_message(edit, false).is_none(),
        "the edit kernel has a candle trainer — it must be submittable off-Mac"
    );
    // Every candle-routed target stays submittable off-Mac.
    for target in targets.iter().filter(|target| {
        sceneworks_core::jobs_store::training_kernel_is_candle_routed(&target.kernel)
    }) {
        assert!(
            crate::training::training_host_unavailable_message(target, false).is_none(),
            "{}",
            target.id
        );
    }
}

/// sc-24159: the raw `POST /api/v1/jobs` route cannot queue a licence-bound training plan around the
/// typed route's gate — whether the plan names the target by id or only by kernel — while an
/// acknowledged payload (what the typed route stores) and an explicit dry run still pass.
#[tokio::test]
async fn raw_jobs_route_enforces_the_training_licence_gate() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let raw = |target_id: &str, extra: Value| {
        let mut payload = json!({
            "dryRun": false,
            "plan": { "target": {
                "targetId": target_id,
                "kernel": "qwen_image_2_1_lora",
                "baseModel": "qwen_image_2_1"
            } }
        });
        payload
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().cloned().unwrap_or_default());
        json!({ "type": "lora_train", "requestedGpu": "auto", "payload": payload })
    };
    for body in [
        raw("qwen_image_2_1_lora", json!({})),
        raw("forged_target", json!({})),
        raw(
            "qwen_image_2_1_lora",
            json!({ "licenseAcknowledged": false }),
        ),
    ] {
        let (status, response) = request(app.clone(), "POST", "/api/v1/jobs", body.clone()).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{body}: {response}");
        assert_eq!(response["code"], json!("license_acknowledgment_required"));
    }
    for body in [
        raw(
            "qwen_image_2_1_lora",
            json!({ "licenseAcknowledged": true }),
        ),
        raw("qwen_image_2_1_lora", json!({ "dryRun": true })),
    ] {
        let (_, response) = request(app.clone(), "POST", "/api/v1/jobs", body.clone()).await;
        assert_ne!(
            response["code"],
            json!("license_acknowledgment_required"),
            "{body}: {response}"
        );
    }
}

/// sc-24161 review: the raw route refuses a hand-built plan whose edit-pair shape contradicts its
/// kernel at submit — references under the T2I kernel, a reference-less item under the edit kernel —
/// while a consistent plan passes this gate.
#[tokio::test]
async fn raw_jobs_route_refuses_edit_shape_kernel_mismatches() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let raw = |kernel: &str, items: Value| {
        json!({ "type": "lora_train", "requestedGpu": "auto", "payload": {
            "dryRun": true,
            "plan": {
                "target": { "targetId": kernel, "kernel": kernel, "baseModel": "qwen_image_2_1" },
                "dataset": { "items": items }
            }
        } })
    };
    let with_refs =
        json!({ "imagePath": "/x/a.png", "caption": "edit", "referenceImagePaths": ["/x/r.png"] });
    let plain = json!({ "imagePath": "/x/b.png", "caption": "plain" });
    for (body, needle) in [
        (
            raw("qwen_image_2_1_lora", json!([with_refs.clone()])),
            "captioned images only",
        ),
        (
            raw(
                "qwen_image_2_1_edit_lora",
                json!([with_refs.clone(), plain.clone()]),
            ),
            "item 1",
        ),
    ] {
        let (status, response) = request(app.clone(), "POST", "/api/v1/jobs", body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {response}");
        assert!(
            response["detail"]
                .as_str()
                .unwrap_or_default()
                .contains(needle),
            "{body}: {response}"
        );
    }
    for body in [
        raw("qwen_image_2_1_edit_lora", json!([with_refs.clone()])),
        raw("qwen_image_2_1_lora", json!([plain.clone()])),
    ] {
        let (_, response) = request(app.clone(), "POST", "/api/v1/jobs", body.clone()).await;
        assert!(
            !response["detail"]
                .as_str()
                .unwrap_or_default()
                .contains("referenceImagePaths"),
            "{body}: {response}"
        );
    }
}

/// A target with no licence restriction is untouched by the gate, and its adapters carry no licence
/// fields (the existing library entries keep their exact shape).
#[test]
fn unrestricted_targets_need_no_licence_acknowledgment() {
    let target = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|target| target.id == "z_image_turbo_lora")
        .expect("z-image target");
    assert!(
        crate::training::training_license_acknowledgment_error(&target, &Default::default())
            .is_none()
    );
    assert!(crate::training::trained_adapter_license_fields(&target).is_empty());
}

/// Upload `count` distinct image assets into `project_id`, returning their ids in upload order.
async fn upload_distinct_assets(
    app: &axum::Router,
    project_id: &str,
    stem: &str,
    count: usize,
) -> Vec<String> {
    let mut ids = Vec::with_capacity(count);
    for index in 0..count {
        let (status, asset) = request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{project_id}/assets"),
            &format!("{stem}{index}.PNG"),
            "image/png",
            format!("png-bytes-{stem}-{index}").as_bytes(),
        )
        .await;
        assert!(status.is_success(), "upload {stem}{index}: {asset}");
        ids.push(asset["id"].as_str().expect("asset id").to_owned());
    }
    ids
}

/// sc-24161: an instruction-edit dataset item stores its ORDERED references (target = item image,
/// instruction = caption), a full-replacement save re-materializes them in the new order, and a dry
/// run against the 2.1 edit target threads them into the plan in exactly that order — with the
/// adapter recorded as an edit adapter. The API refuses an item above the reference cap (naming the
/// cap), an edit dataset on a text-to-image target, and a plain dataset on the edit target.
#[tokio::test]
async fn qwen_image_2_1_edit_dataset_round_trips_ordered_references_and_refuses_over_cap() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Qwen Edit Training",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let targets = upload_distinct_assets(&app, &project_id, "Target", 2).await;
    let refs = upload_distinct_assets(&app, &project_id, "Ref", 11).await;
    let datasets_path = format!("/api/v1/projects/{project_id}/training/datasets");
    let instruction = "Put the hat from image 2 on the person in image 1";

    // Deliberately not upload order: the stored order is semantic.
    let order = [&refs[2], &refs[0], &refs[1]];
    let (status, dataset) = request(
        app.clone(),
        "POST",
        &datasets_path,
        json!({
            "name": "Hat edits",
            "items": [{
                "assetId": targets[0],
                "caption": { "text": instruction },
                "references": order.iter().map(|id| json!({ "assetId": id })).collect::<Vec<_>>()
            }]
        }),
    )
    .await;
    assert!(status.is_success(), "{dataset}");
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let stored = dataset["items"][0]["references"]
        .as_array()
        .expect("stored references")
        .clone();
    assert_eq!(
        stored
            .iter()
            .map(|reference| reference["assetId"].as_str().unwrap_or_default())
            .collect::<Vec<_>>(),
        order.iter().map(|id| id.as_str()).collect::<Vec<_>>(),
        "references keep the order they were given"
    );
    for (index, reference) in stored.iter().enumerate() {
        let path = reference["path"].as_str().expect("reference path");
        assert!(
            path.starts_with("images/refs/") && path.contains(&format!("_ref{}", index + 1)),
            "reference {index} is materialized into the dataset: {path}"
        );
    }

    // A full-replacement save (what the studio sends) re-orders them; GET returns the new order.
    let reversed = [&refs[1], &refs[0], &refs[2]];
    let mut items = dataset["items"].as_array().expect("items").clone();
    items[0]["references"] = json!(reversed
        .iter()
        .map(|id| json!({ "assetId": id }))
        .collect::<Vec<_>>());
    let (status, updated) = request(
        app.clone(),
        "PATCH",
        &format!("{datasets_path}/{dataset_id}"),
        json!({ "items": items }),
    )
    .await;
    assert!(status.is_success(), "{updated}");
    let (_, fetched) = request(
        app.clone(),
        "GET",
        &format!("{datasets_path}/{dataset_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(
        fetched["items"][0]["references"]
            .as_array()
            .expect("fetched references")
            .iter()
            .map(|reference| reference["assetId"].as_str().unwrap_or_default())
            .collect::<Vec<_>>(),
        reversed.iter().map(|id| id.as_str()).collect::<Vec<_>>()
    );

    let edit = crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|target| target.id == "qwen_image_2_1_edit_lora")
        .expect("2.1 edit target");
    let jobs_path = format!("/api/v1/projects/{project_id}/training/jobs");
    let dry_run = |target: &sceneworks_core::training::TrainingTarget, dataset_id: &str| {
        json!({
            "targetId": target.id,
            "datasetId": dataset_id,
            "config": target.defaults,
            "outputName": "Hat Edit",
            "dryRun": true
        })
    };
    let (status, job) = request(app.clone(), "POST", &jobs_path, dry_run(&edit, &dataset_id)).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let plan_item = &job["payload"]["plan"]["dataset"]["items"][0];
    assert_eq!(plan_item["caption"], json!(instruction));
    let plan_refs = plan_item["referenceImagePaths"]
        .as_array()
        .expect("plan carries the ordered references")
        .iter()
        .map(|path| std::path::PathBuf::from(path.as_str().expect("path string")))
        .collect::<Vec<_>>();
    assert_eq!(plan_refs.len(), 3);
    for (index, path) in plan_refs.iter().enumerate() {
        assert!(path.is_absolute() && path.is_file(), "{}", path.display());
        assert!(
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.contains(&format!("_ref{}", index + 1))),
            "plan reference {index} out of order: {}",
            path.display()
        );
    }
    // Byte identity: the plan's first reference is the asset the user put FIRST (refs[1]).
    assert_eq!(
        std::fs::read(&plan_refs[0]).expect("read first reference"),
        b"png-bytes-Ref-1".to_vec()
    );
    assert_eq!(
        job["payload"]["plan"]["target"]["kernel"],
        "qwen_image_2_1_edit_lora"
    );
    let entry = &job["payload"]["manifestEntry"];
    assert_eq!(entry["family"], "qwen-image-2-1");
    assert_eq!(entry["trainingMode"], "edit");
    assert_eq!(entry["license"], "Qwen RESEARCH LICENSE AGREEMENT");

    // An edit dataset on the text-to-image target is refused (never T2I trained on edit targets).
    let t2i = qwen_image_2_1_training_target();
    let (status, body) = request(app.clone(), "POST", &jobs_path, dry_run(&t2i, &dataset_id)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("captioned images only"),
        "{body}"
    );

    // A plain captioned dataset on the edit target is refused.
    let (_, plain) = request(
        app.clone(),
        "POST",
        &datasets_path,
        json!({
            "name": "Plain",
            "items": [{ "assetId": targets[1], "caption": { "text": "a portrait" } }]
        }),
    )
    .await;
    let plain_id = plain["id"].as_str().expect("plain dataset id").to_owned();
    let (status, body) = request(app.clone(), "POST", &jobs_path, dry_run(&edit, &plain_id)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("at least one reference image"),
        "{body}"
    );

    // Over the cap: 11 references on one item is refused, and the message names the cap (10). The
    // dataset store holds up to the largest target cap (MiniMax-H3-Image's 16, SW-7103), so the
    // 2.1 edit target's own cap refuses the run at plan time.
    let (status, dataset) = request(
        app.clone(),
        "POST",
        &datasets_path,
        json!({
            "name": "Too many",
            "items": [{
                "assetId": targets[1],
                "caption": { "text": instruction },
                "references": refs.iter().map(|id| json!({ "assetId": id })).collect::<Vec<_>>()
            }]
        }),
    )
    .await;
    assert!(status.is_success(), "{dataset}");
    let over_cap_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let (status, body) = request(
        app.clone(),
        "POST",
        &jobs_path,
        dry_run(&edit, &over_cap_id),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let detail = body["detail"].as_str().unwrap_or_default();
    assert!(
        detail.contains("11 reference images") && detail.contains("at most 10"),
        "the refusal names the count and the cap: {detail}"
    );
}

/// sc-25785: the resume checkpoint a worker reports survives later results that omit it and the
/// terminal transition; `{ "resume": true }` resumes the persisted plan in one call; a retry is
/// refused while another run into the same output dir is in flight; and `{ "resume": false }`
/// restarts from step 0 even when the persisted plan was itself a resume.
#[tokio::test]
async fn training_retry_resume_flag_resumes_or_restarts_without_resending_the_plan() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let (job_id, output_dir, adapter_path) =
        submit_real_training_job(app.clone(), &project_id, &settings.data_dir).await;
    let (_, original) = request(
        app.clone(),
        "GET",
        &format!("/api/v1/jobs/{job_id}"),
        Value::Null,
    )
    .await;
    let claim = claim_training_job(&app, &job_id).await;

    let stem = adapter_path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .expect("adapter stem");
    std::fs::create_dir_all(&output_dir).expect("output dir creates");
    for step in ["000050", "000100"] {
        write_test_safetensors(&output_dir.join(format!("{stem}-step{step}.resume.safetensors")));
    }

    // The worker reports the checkpoint once, then later results (a preview sample) omit it.
    let sample = json!({ "step": 100, "relativePath": "samples/s.png", "path": "/tmp/s.png" });
    for result in [
        json!({ "resumeCheckpointStep": 100 }),
        json!({ "trainingSamples": [sample.clone()] }),
    ] {
        let (status, _) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/progress"),
            with_attempt_claim(
                json!({
                    "status": "running",
                    "stage": "training",
                    "progress": 0.5,
                    "message": "Training step 101 of 200 (loss 0.1000).",
                    "workerId": TEST_TRAINING_WORKER_ID,
                    "result": result
                }),
                &claim,
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }
    let (status, canceled) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "canceled",
                "stage": "canceled",
                "progress": 1,
                "message": "LoRA training canceled by user.",
                "workerId": TEST_TRAINING_WORKER_ID
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(canceled["result"]["resumeCheckpointStep"], 100);
    assert_eq!(canceled["result"]["trainingSamples"], json!([sample]));

    let (status, resumed) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/retry"),
        json!({ "resume": true }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{resumed}");
    assert_ne!(resumed["id"], job_id);
    let mut expected_plan = original["payload"]["plan"].clone();
    assert_ne!(expected_plan["config"]["advanced"]["resume"], true);
    expected_plan["config"]["advanced"]["resume"] = json!(true);
    assert_eq!(resumed["payload"]["plan"], expected_plan);

    // While the resumed run is queued, neither a restart nor a second resume of the source may
    // start another run into the same output dir.
    for body in [
        json!({ "resume": false }),
        json!({ "resume": true }),
        json!({}),
    ] {
        let (status, refused) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/retry"),
            body,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
        assert!(
            refused.to_string().contains("still queued or running"),
            "{refused}"
        );
    }

    // The resumed run fails; restarting it must turn resume back off.
    let resumed_id = resumed["id"].as_str().expect("resumed id").to_owned();
    let resumed_claim = claim_training_job(&app, &resumed_id).await;
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{resumed_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "failed",
                "stage": "failed",
                "progress": 1,
                "message": "Training failed.",
                "workerId": TEST_TRAINING_WORKER_ID,
                "error": "out of memory"
            }),
            &resumed_claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, restarted) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{resumed_id}/retry"),
        json!({ "resume": false }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{restarted}");
    assert_eq!(
        restarted["payload"]["plan"]["config"]["advanced"]["resume"],
        false
    );
}

/// sc-25785: resume is refused, typed, when there is nothing to resume — no checkpoint of this
/// run on disk (another stem's bundle does not count), a completed run, or a non-training job.
#[tokio::test]
async fn training_retry_resume_is_refused_when_there_is_nothing_to_resume() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Training Project",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (failed_id, failed_dir, _) =
        submit_real_training_job(app.clone(), &project_id, &settings.data_dir).await;
    let failed_claim = claim_training_job(&app, &failed_id).await;
    std::fs::create_dir_all(&failed_dir).expect("output dir creates");
    write_test_safetensors(&failed_dir.join("another-run-step000500.resume.safetensors"));
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{failed_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "failed",
                "stage": "failed",
                "progress": 1,
                "message": "Training failed.",
                "workerId": TEST_TRAINING_WORKER_ID,
                "error": "out of memory"
            }),
            &failed_claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, refused) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{failed_id}/retry"),
        json!({ "resume": true }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        refused.to_string().contains("no saved checkpoint"),
        "{refused}"
    );

    // A completed run is not resumable even with its own bundle on disk.
    let (completed_id, completed_dir, completed_adapter) =
        submit_real_training_job(app.clone(), &project_id, &settings.data_dir).await;
    let completed_claim = claim_training_job(&app, &completed_id).await;
    stage_trained_adapter(&completed_dir, &completed_adapter);
    let stem = completed_adapter
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("stem");
    write_test_safetensors(&completed_dir.join(format!("{stem}-step000050.resume.safetensors")));
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{completed_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "completed",
                "stage": "completed",
                "progress": 1,
                "message": "Trained LoRA saved.",
                "workerId": TEST_TRAINING_WORKER_ID,
                "result": { "outputPath": completed_adapter.display().to_string() }
            }),
            &completed_claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, refused) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{completed_id}/retry"),
        json!({ "resume": true }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(refused.to_string().contains("can be resumed"), "{refused}");

    // A non-training job rejects the flag in either direction.
    let (status, other_job) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({ "type": "model_download", "payload": { "modelId": "resume_probe" }, "requestedGpu": "auto" }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let other_id = other_job["id"].as_str().expect("job id").to_owned();
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{other_id}/cancel"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, refused) = request(
        app,
        "POST",
        &format!("/api/v1/jobs/{other_id}/retry"),
        json!({ "resume": false }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        refused.to_string().contains("only to training jobs"),
        "{refused}"
    );
}

/// sc-25907 (epic 25899 E9): Qwen-Image 2.1 Turbo is not a training base. A hand-built plan naming
/// it is a 400 on the raw route that names the reason and the base to train on instead — even with
/// the licence acknowledged, so the refusal is about the base, not the licence — while the same
/// plan on the base model still clears this gate.
///
/// *Mutation that reds this:* dropping the `raw_training_payload_base_error` call from the raw
/// route (the Turbo plan is then answered by the licence gate or queued), or emptying
/// `untrainable_base_model_reason`.
/// sc-25907, the typed `create_training_job` route's gate: a registry target whose base is the
/// distilled Turbo is a 400 naming the reason and the base to train on, and every built-in target
/// passes it. (No user-target registry exists to POST such a target through the typed route; the
/// gate is the handler's first check after the target lookup.)
///
/// *Mutations that red this:* returning `None` from `untrainable_target_base_error`; emptying
/// `untrainable_base_model_reason`.
#[test]
fn typed_training_route_refuses_a_target_based_on_qwen_image_2_1_turbo() {
    let registry = crate::training::effective_training_targets_for_candle(false);
    for target in &registry.targets {
        assert!(
            crate::training::untrainable_target_base_error(target).is_none(),
            "built-in target {} trains",
            target.id
        );
    }
    let mut turbo = registry
        .targets
        .iter()
        .find(|target| target.id == "qwen_image_2_1_lora")
        .expect("the built-in Qwen-Image 2.1 LoRA target")
        .clone();
    turbo.base_model = "qwen_image_2_1_turbo".to_owned();
    let error = crate::training::untrainable_target_base_error(&turbo)
        .expect("a Turbo-based target is refused");
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
    assert!(
        error.detail.contains("qwen_image_2_1_turbo")
            && error.detail.contains("no trainer")
            && error.detail.contains("Train the LoRA on qwen_image_2_1"),
        "the refusal names the reason and the base to train on: {}",
        error.detail
    );
}

#[tokio::test]
async fn raw_jobs_route_refuses_qwen_image_2_1_turbo_as_a_training_base() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let raw = |base_model: &str, acknowledged: bool| {
        json!({ "type": "lora_train", "requestedGpu": "auto", "payload": {
            "dryRun": false,
            "licenseAcknowledged": acknowledged,
            "plan": { "target": {
                "targetId": "qwen_image_2_1_lora",
                "kernel": "qwen_image_2_1_lora",
                "baseModel": base_model
            } }
        } })
    };
    for acknowledged in [false, true] {
        let body = raw("qwen_image_2_1_turbo", acknowledged);
        let (status, response) = request(app.clone(), "POST", "/api/v1/jobs", body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {response}");
        let detail = response["detail"].as_str().unwrap_or_default();
        assert!(
            detail.contains("qwen_image_2_1_turbo")
                && detail.contains("no trainer")
                && detail.contains("Train the LoRA on qwen_image_2_1"),
            "the refusal names the reason and the base to train on: {detail}"
        );
    }
    let (_, response) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs",
        raw("qwen_image_2_1", true),
    )
    .await;
    assert!(
        !response["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("no trainer"),
        "the base model is still a training base: {response}"
    );
    assert!(
        sceneworks_core::training::untrainable_base_model_reason("qwen_image_2_1").is_none(),
        "base 2.1 trains"
    );
}

struct ParquetFinalizeFixture {
    _temporary: tempfile::TempDir,
    app: axum::Router,
    state: crate::AppState,
    dataset_route: String,
    finalize_route: String,
    payload: Value,
    staged_path: std::path::PathBuf,
}

async fn parquet_finalize_fixture() -> ParquetFinalizeFixture {
    let temporary = tempfile::tempdir().unwrap();
    let (app, state) = create_app_with_state(test_settings(&temporary)).unwrap();
    let (status, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Finalize ownership",
        request,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let project_id = project["id"].as_str().unwrap();
    let (status, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({"name":"Empty import","items":[]}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let dataset_id = dataset["id"].as_str().unwrap();
    let relative =
        format!("training/datasets/{dataset_id}/parquet-imports/job_finalize_test/pq_item.png");
    let staged_path = std::path::Path::new(project["path"].as_str().unwrap()).join(&relative);
    std::fs::create_dir_all(staged_path.parent().unwrap()).unwrap();
    std::fs::write(&staged_path, b"png-bytes").unwrap();
    let dataset_route = format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}");
    ParquetFinalizeFixture {
        _temporary: temporary,
        app,
        state,
        finalize_route: format!("{dataset_route}/parquet-import-finalize"),
        dataset_route,
        payload: json!({"jobId":"job_finalize_test","datasetVersion":dataset["version"],"items":[{"id":"pq_item","path":relative,"displayName":"pq_item.png","width":32,"height":16}]}),
        staged_path,
    }
}

#[tokio::test]
async fn parquet_finalize_keeps_requests_live_and_rechecks_the_commit_revision() {
    let fixture = parquet_finalize_fixture().await;
    let gate = std::sync::Arc::new(crate::test_hooks::BlockingIoTestHook::default());
    *fixture
        .state
        .test_hooks
        .parquet_finalize_before_validation_once
        .lock() = Some(gate.clone());
    let app = fixture.app.clone();
    let route = fixture.finalize_route.clone();
    let payload = fixture.payload.clone();
    let pending = tokio::spawn(async move {
        request_with_peer(app, "POST", &route, payload, "127.0.0.1:50000").await
    });
    tokio::time::timeout(Duration::from_secs(5), gate.wait_until_reached())
        .await
        .unwrap();
    let (status, _) = tokio::time::timeout(
        Duration::from_secs(5),
        request(fixture.app.clone(), "GET", "/api/v1/projects", Value::Null),
    )
    .await
    .unwrap();
    assert_eq!(status, StatusCode::OK);
    let (status, edited) = request(
        fixture.app.clone(),
        "PATCH",
        &fixture.dataset_route,
        json!({"name":"Changed meanwhile","items":[]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{edited}");
    assert_ne!(
        edited["version"], fixture.payload["datasetVersion"],
        "the competing write must change the content revision"
    );
    gate.release();
    let (status, refusal) = pending.await.unwrap();
    assert_eq!(status, StatusCode::CONFLICT, "{refusal}");
    assert!(refusal["detail"]
        .as_str()
        .unwrap()
        .contains("Dataset changed"));
    let (_, current) = request(fixture.app, "GET", &fixture.dataset_route, Value::Null).await;
    assert_eq!(current["name"], "Changed meanwhile");
    assert_eq!(current["version"], edited["version"]);
    assert_eq!(current["items"], json!([]));
    assert!(
        fixture.staged_path.is_file(),
        "a stale import must not consume its staged input"
    );
}

#[tokio::test]
async fn canceling_parquet_validation_cannot_commit_a_dataset() {
    let fixture = parquet_finalize_fixture().await;
    let gate = std::sync::Arc::new(crate::test_hooks::BlockingIoTestHook::default());
    *fixture
        .state
        .test_hooks
        .parquet_finalize_before_validation_once
        .lock() = Some(gate.clone());
    let app = fixture.app.clone();
    let route = fixture.finalize_route.clone();
    let payload = fixture.payload.clone();
    let pending = tokio::spawn(async move {
        request_with_peer(app, "POST", &route, payload, "127.0.0.1:50000").await
    });
    tokio::time::timeout(Duration::from_secs(5), gate.wait_until_reached())
        .await
        .unwrap();
    pending.abort();
    assert!(pending.await.unwrap_err().is_cancelled());
    gate.release();
    tokio::time::timeout(Duration::from_secs(5), gate.wait_until_finished())
        .await
        .unwrap();
    let (_, current) = request(fixture.app, "GET", &fixture.dataset_route, Value::Null).await;
    assert_eq!(current["version"], fixture.payload["datasetVersion"]);
    assert_eq!(current["items"], json!([]));
    assert!(fixture.staged_path.is_file());
}

/// Seed a complete MiniMax-H3-Image bf16 install (the upstream snapshot's DiT, image VAE and
/// tokenizer, and MiniMax-H3's bf16 text encoder) under `data_dir`, at the shipped catalog pins.
fn seed_minimax_h3_image_bf16_install(data_dir: &std::path::Path) {
    let touch = |path: std::path::PathBuf| {
        std::fs::create_dir_all(path.parent().expect("parent")).expect("parent dir");
        std::fs::write(path, b"{}").expect("write marker");
    };
    let root = seed_hf_snapshot(
        data_dir,
        "MiniMaxAI/MiniMax-H3-Image",
        "492fd8c4eca666f1085f57e30738c1e0d86b3439",
    );
    // Every selector of every member needs an installed file: a portable job binds each member's
    // file closure from the pinned snapshot, and a member with an unmatched selector is refused
    // as incomplete.
    for file in [
        "transformer_diffusers/config.json",
        "pdd_fused_heads.safetensors",
        "vae_diffusers/config.json",
        "tokenizer/tokenizer.json",
        "processor/processor_config.json",
    ] {
        touch(root.join(file));
    }
    let text_encoder = seed_hf_snapshot(
        data_dir,
        "MiniMaxAI/MiniMax-H3",
        "939557dc319dd91227e30195a763f272ba7f8765",
    );
    touch(text_encoder.join("text_encoder").join("config.json"));
}

fn minimax_h3_image_training_target(id: &str) -> sceneworks_core::training::TrainingTarget {
    crate::builtin_training_targets()
        .targets
        .into_iter()
        .find(|target| target.id == id)
        .unwrap_or_else(|| panic!("{id} ships"))
}

/// SW-7103 (E19/E20): a MiniMax-H3-Image run is gated on an installed tier (the worker's own tier
/// resolution, so the gate and the trainer agree), refuses an explicit tier that is not installed,
/// requires the community-licence acceptance, and its adapter's library entry records the
/// `minimax-h3-image` family Image Studio's `loraCompatibility` admits, the base and the licence.
#[tokio::test]
async fn minimax_h3_image_real_training_needs_an_installed_tier_and_records_the_family() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project_with_request(app.clone(), &"H3 Training", request)
            .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let assets = upload_distinct_assets(&app, &project_id, "Portrait", 1).await;
    let (_, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "H3 set",
            "items": [{ "assetId": assets[0], "caption": { "text": "h3style portrait" } }]
        }),
    )
    .await;
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let target = minimax_h3_image_training_target("minimax_h3_image_lora");
    let jobs_path = format!("/api/v1/projects/{project_id}/training/jobs");
    let body = |base_tier: Option<&str>, acknowledged: bool, dry_run: bool| {
        let mut config = serde_json::to_value(&target.defaults).expect("defaults serialize");
        if let Some(tier) = base_tier {
            config["advanced"]["baseTier"] = json!(tier);
        }
        json!({
            "targetId": target.id,
            "datasetId": dataset_id,
            "config": config,
            "outputName": "H3 Style",
            "dryRun": dry_run,
            "licenseAcknowledged": acknowledged
        })
    };

    // A dry run needs no install and records what the adapter's library entry will carry.
    let (status, dry) = request(app.clone(), "POST", &jobs_path, body(None, true, true)).await;
    assert_eq!(status, StatusCode::CREATED, "{dry}");
    assert_eq!(
        dry["payload"]["plan"]["target"]["kernel"],
        "minimax_h3_image_lora"
    );
    assert_eq!(dry["payload"]["plan"]["config"]["resolution"], json!(2048));
    let entry = &dry["payload"]["manifestEntry"];
    assert_eq!(entry["family"], "minimax-h3-image");
    assert_eq!(entry["baseModel"], "minimax_h3_image");
    assert_eq!(
        entry["license"],
        json!(sceneworks_core::training::MINIMAX_H3_IMAGE_LICENSE)
    );
    assert!(
        entry.get("trainingMode").is_none(),
        "a T2I adapter: {entry}"
    );

    // The licence gate binds a real run.
    let (status, refused) =
        request(app.clone(), "POST", &jobs_path, body(None, false, false)).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{refused}");
    assert_eq!(refused["code"], json!("license_acknowledgment_required"));

    // Nothing installed: refused before a job exists.
    let (status, refused) = request(app.clone(), "POST", &jobs_path, body(None, true, false)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
    assert!(
        refused["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("installed tier"),
        "{refused}"
    );

    seed_minimax_h3_image_bf16_install(&settings.data_dir);
    // An explicit packed tier that is not installed (q4 is not published) is refused by name.
    let (status, refused) = request(
        app.clone(),
        "POST",
        &jobs_path,
        body(Some("q4"), true, false),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
    assert!(
        refused["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("q4"),
        "{refused}"
    );
    // A malformed tier is a field error on the typed route.
    let (status, refused) = request(
        app.clone(),
        "POST",
        &jobs_path,
        body(Some("q2"), true, false),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
    // The installed bf16 tier (auto or named) queues a real run on every host: both native
    // backends register the trainer.
    for tier in [None, Some("bf16")] {
        let (status, job) = request(app.clone(), "POST", &jobs_path, body(tier, true, false)).await;
        assert_eq!(status, StatusCode::CREATED, "{tier:?}: {job}");
        assert_eq!(
            job["payload"]["manifestEntry"]["family"],
            "minimax-h3-image"
        );
    }
}

/// Seed a complete MiniMax-H3-Image q4 install WITHOUT the bf16 DiT: the upstream snapshot's
/// tier-agnostic image VAE, tokenizer and processor, the re-host's `q4/transformer_diffusers/`, and
/// MiniMax-H3's q4 text encoder, at the shipped catalog pins.
fn seed_minimax_h3_image_q4_only_install(data_dir: &std::path::Path) -> std::path::PathBuf {
    let touch = |path: std::path::PathBuf| {
        std::fs::create_dir_all(path.parent().expect("parent")).expect("parent dir");
        std::fs::write(path, b"{}").expect("write marker");
    };
    let root = seed_hf_snapshot(
        data_dir,
        "MiniMaxAI/MiniMax-H3-Image",
        "492fd8c4eca666f1085f57e30738c1e0d86b3439",
    );
    for file in [
        "vae_diffusers/config.json",
        "tokenizer/tokenizer.json",
        "processor/processor_config.json",
    ] {
        touch(root.join(file));
    }
    let rehost = seed_hf_snapshot(
        data_dir,
        "SceneWorks/minimax-h3-image-mlx",
        "6f62669b919bccdbf51b08c696fbb84542000a87",
    );
    touch(rehost.join("q4/transformer_diffusers/config.json"));
    // The q4 text encoder's rehost is platform-split (MLX-affine on macOS, the Candle-native GGML
    // tier elsewhere), so take this OS's row from the shipped entry rather than naming one.
    let os = std::env::consts::OS;
    let entry = sceneworks_core::builtin_manifests::builtin_model_entry("minimax_h3_image")
        .expect("minimax_h3_image is registered");
    let row = entry["downloads"]
        .as_array()
        .and_then(|rows| {
            rows.iter().find(|row| {
                row["componentId"] == "text_encoder"
                    && row["variant"] == "q4"
                    && row["platforms"]
                        .as_array()
                        .is_none_or(|platforms| platforms.iter().any(|p| p == os))
            })
        })
        .expect("a q4 text encoder row installs on this OS");
    let text_encoder = seed_hf_snapshot(
        data_dir,
        row["repo"].as_str().expect("repo"),
        row["revision"].as_str().expect("revision"),
    );
    touch(text_encoder.join("q4/text_encoder/config.json"));
    rehost.join("q4")
}

/// SW-7103 review: a run over a packed tier freezes that tier into the plan — `advanced.baseTier`
/// and its directory as `target.baseModelPath` — so portable admission binds and verifies the q4
/// sources the trainer loads. With only q4 installed (no bf16 DiT), an `auto` run is admitted and
/// trains q4; before the fix admission bound the bf16 snapshot and refused the run.
#[tokio::test]
async fn minimax_h3_image_training_freezes_the_installed_packed_tier_into_the_plan() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let (app, state) = crate::create_app_with_state(settings.clone()).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project_with_request(app.clone(), &"H3 q4", request).await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let assets = upload_distinct_assets(&app, &project_id, "Portrait", 1).await;
    let (_, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "H3 set",
            "items": [{ "assetId": assets[0], "caption": { "text": "h3style portrait" } }]
        }),
    )
    .await;
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let target = minimax_h3_image_training_target("minimax_h3_image_lora");
    let tier_dir = seed_minimax_h3_image_q4_only_install(&settings.data_dir);
    // The trainer's directory is verified against the pinned publisher ledger of the q4 row, so
    // that ledger names the seeded bytes; every other repository keeps the offline fixture ledger.
    *state.test_hooks.pinned_metadata_override.lock() = Some(std::sync::Arc::new(
        |repo: &str, revision: &str, selectors: &[String]| {
            if repo == "SceneWorks/minimax-h3-image-mlx" {
                return vec![
                    sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile {
                        relative_path: "q4/transformer_diffusers/config.json".into(),
                        size_bytes: 2,
                        sha256: format!("sha256:{}", sceneworks_core::hashing::sha256_bytes(b"{}")),
                    },
                ];
            }
            crate::portable_admission::test_network::offline_pinned_files(repo, revision, selectors)
                .expect("offline ledger")
        },
    ));
    let jobs_path = format!("/api/v1/projects/{project_id}/training/jobs");
    for base_tier in [None, Some("q4")] {
        let mut config = serde_json::to_value(&target.defaults).expect("defaults serialize");
        if let Some(tier) = base_tier {
            config["advanced"]["baseTier"] = json!(tier);
        }
        let (status, job) = request(
            app.clone(),
            "POST",
            &jobs_path,
            json!({
                "targetId": target.id,
                "datasetId": dataset_id,
                "config": config,
                "outputName": "H3 Style",
                "dryRun": false,
                "licenseAcknowledged": true
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{base_tier:?}: {job}");
        // The public snapshot redacts host paths; read the stored plan.
        let stored = state
            .jobs_store
            .get_job(job["id"].as_str().unwrap())
            .expect("job reads");
        let plan = &stored.payload["plan"];
        assert_eq!(plan["config"]["advanced"]["baseTier"], "q4", "{plan}");
        // The worker's portable guard accepts the admitted q4 base before the trainer runs.
        let binding = state
            .jobs_store
            .portable_model_binding(&stored.id)
            .expect("binding reads")
            .expect("the run is bound");
        assert_eq!(
            crate::tests::minimax_h3_image_jobs::assert_worker_guard_accepts(
                &stored.job_type,
                &stored.payload,
                &binding,
                "minimax_h3_image"
            ),
            "q4"
        );
        assert_eq!(
            std::fs::canonicalize(plan["target"]["baseModelPath"].as_str().unwrap()).unwrap(),
            std::fs::canonicalize(&tier_dir).unwrap(),
            "{plan}"
        );
    }
}

/// SW-7103: an H3-Image edit-pair dataset trains on the edit target with its ordered references
/// (up to the model's 16), recorded as an edit adapter; a 17th reference is refused naming the cap,
/// and the T2I target refuses an edit dataset.
#[tokio::test]
async fn minimax_h3_image_edit_dataset_trains_up_to_sixteen_ordered_references() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let app = create_app(test_settings(&temp_dir)).expect("app creates");
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"H3 Edit Training",
        request,
    )
    .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let targets = upload_distinct_assets(&app, &project_id, "Target", 1).await;
    let refs = upload_distinct_assets(&app, &project_id, "Ref", 17).await;
    let datasets_path = format!("/api/v1/projects/{project_id}/training/datasets");
    let dataset_for = |name: &str, references: &[String]| {
        json!({
            "name": name,
            "items": [{
                "assetId": targets[0],
                "caption": { "text": "Put the hat from <Picture 2> on the person in <Picture 1>" },
                "references": references
                    .iter()
                    .map(|id| json!({ "assetId": id }))
                    .collect::<Vec<_>>()
            }]
        })
    };
    let jobs_path = format!("/api/v1/projects/{project_id}/training/jobs");
    let edit = minimax_h3_image_training_target("minimax_h3_image_edit_lora");
    let t2i = minimax_h3_image_training_target("minimax_h3_image_lora");
    let submit = |target: &sceneworks_core::training::TrainingTarget, dataset_id: &str| {
        json!({
            "targetId": target.id,
            "datasetId": dataset_id,
            "config": target.defaults,
            "outputName": "H3 Edit",
            "dryRun": true
        })
    };

    let (status, dataset) = request(
        app.clone(),
        "POST",
        &datasets_path,
        dataset_for("Sixteen", &refs[..16]),
    )
    .await;
    assert!(status.is_success(), "{dataset}");
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let (status, job) = request(app.clone(), "POST", &jobs_path, submit(&edit, &dataset_id)).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let plan = &job["payload"]["plan"];
    assert_eq!(plan["target"]["kernel"], "minimax_h3_image_edit_lora");
    assert_eq!(
        plan["dataset"]["items"][0]["referenceImagePaths"]
            .as_array()
            .map(Vec::len),
        Some(16)
    );
    assert_eq!(job["payload"]["manifestEntry"]["trainingMode"], "edit");
    assert_eq!(
        job["payload"]["manifestEntry"]["family"],
        "minimax-h3-image"
    );
    // The T2I target refuses an edit dataset.
    let (status, refused) =
        request(app.clone(), "POST", &jobs_path, submit(&t2i, &dataset_id)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");

    // Seventeen references exceed the model's cap.
    let (status, dataset) = request(
        app.clone(),
        "POST",
        &datasets_path,
        dataset_for("Seventeen", &refs),
    )
    .await;
    if status.is_success() {
        let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
        let (status, refused) =
            request(app.clone(), "POST", &jobs_path, submit(&edit, &dataset_id)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
        assert!(
            refused["detail"]
                .as_str()
                .unwrap_or_default()
                .contains("16"),
            "{refused}"
        );
    } else {
        // The dataset store's ceiling is the largest target cap (16), so it refuses first.
        assert_eq!(status, StatusCode::BAD_REQUEST, "{dataset}");
        assert!(
            dataset["detail"]
                .as_str()
                .unwrap_or_default()
                .contains("16"),
            "{dataset}"
        );
    }
}

/// SW-7421 (MMA-5, E4, D8): HTTP submit endpoints for `DatasetBatchDescribe` and `TrainingCaption`
/// evaluate `evaluate_submit_memory_warning` before binding capture and persist `memoryWarning` on
/// the created job when host capacity is below the cell's minimum (and omit it when capacity fits).
#[tokio::test]
async fn training_dataset_batch_describe_and_caption_submit_persist_memory_warning() {
    use sceneworks_core::loop_utility::{CAPTIONER, MODEL_ID, MODEL_REPO};
    const GIB: u64 = 1024 * 1024 * 1024;

    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let hub_root = settings.data_dir.join("hf-cache").join("hub");
    std::fs::create_dir_all(&hub_root).expect("hub dir creates");

    let entry = Value::Object(
        sceneworks_core::builtin_manifests::builtin_model_entry(MODEL_ID)
            .expect("loop builtin entry")
            .clone(),
    );
    let downloads = entry["downloads"].as_array().expect("loop downloads array");
    let expected_loop_min_gib: u64 = if cfg!(target_os = "macos") { 20 } else { 10 };

    // 1. Below-minimum capacity (4 GiB) -> both HTTP submit routes return 201 with submit warning.
    {
        let _env = sceneworks_core::test_env::EnvVars::set_os(&[
            ("HF_HUB_CACHE", Some(hub_root.as_os_str())),
            ("HUGGINGFACE_HUB_CACHE", None),
            ("HF_HOME", None),
            (
                "SCENEWORKS_MLX_MEMORY_CAP_GB",
                Some(std::ffi::OsStr::new("4")),
            ),
            (
                "SCENEWORKS_CUDA_VRAM_CAP_GB",
                Some(std::ffi::OsStr::new("4")),
            ),
        ]);
        for row in downloads {
            if row.get("variant").and_then(Value::as_str) != Some("q4") {
                continue;
            }
            let repo = row
                .get("repo")
                .and_then(Value::as_str)
                .unwrap_or(MODEL_REPO);
            let Some(revision) = row.get("revision").and_then(Value::as_str) else {
                continue;
            };
            let Some(files) = row.get("files").and_then(Value::as_array) else {
                continue;
            };
            let repo_hub = crate::huggingface_repo_cache_path(&settings.data_dir, repo)
                .expect("loop repo cache path");
            let snapshot = repo_hub.join("snapshots").join(revision);
            for file in files {
                let path = snapshot.join(file.as_str().expect("file string"));
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent).expect("parent creates");
                }
                std::fs::write(&path, "fixture").expect("fixture writes");
            }
        }

        let app = create_app(settings.clone()).expect("app creates");
        let (_, project) = crate::tests::support::create_project_with_request(
            app.clone(),
            &"Submit Warning Project",
            request,
        )
        .await;
        let project_id = project["id"].as_str().expect("project id").to_owned();
        let (status, asset) = request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{project_id}/assets"),
            "sample.png",
            "image/png",
            b"png-bytes",
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{asset}");
        let asset_id = asset["id"].as_str().expect("asset id").to_owned();
        let (status, dataset) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/projects/{project_id}/training/datasets"),
            json!({
                "name": "Warn Set",
                "items": [{ "assetId": asset_id }]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{dataset}");
        let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();

        let describe_route = format!(
            "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/batch-describe-jobs"
        );
        let caption_route =
            format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/caption-jobs");

        let (status, describe_job) = request(
            app.clone(),
            "POST",
            &describe_route,
            json!({
                "model": MODEL_REPO,
                "variant": "q4"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{describe_job}");
        assert_eq!(
            describe_job["memoryWarning"]["phase"], "submit",
            "{describe_job}"
        );
        assert_eq!(
            describe_job["memoryWarning"]["minimumBytes"],
            json!(expected_loop_min_gib * GIB),
            "{describe_job}"
        );
        assert_eq!(
            describe_job["memoryWarning"]["basis"], "floor",
            "{describe_job}"
        );

        let (status, caption_job) = request(
            app.clone(),
            "POST",
            &caption_route,
            json!({
                "captioner": CAPTIONER,
                "modelNameOrPath": MODEL_REPO,
                "variant": "q4"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{caption_job}");
        assert_eq!(
            caption_job["memoryWarning"]["phase"], "submit",
            "{caption_job}"
        );
        assert_eq!(
            caption_job["memoryWarning"]["minimumBytes"],
            json!(expected_loop_min_gib * GIB),
            "{caption_job}"
        );
        assert_eq!(
            caption_job["memoryWarning"]["basis"], "floor",
            "{caption_job}"
        );

        // 2. Above-minimum capacity (128 GiB) -> neither endpoint emits a warning.
        drop(_env);
        let _high_env = sceneworks_core::test_env::EnvVars::set_os(&[
            ("HF_HUB_CACHE", Some(hub_root.as_os_str())),
            ("HUGGINGFACE_HUB_CACHE", None),
            ("HF_HOME", None),
            (
                "SCENEWORKS_MLX_MEMORY_CAP_GB",
                Some(std::ffi::OsStr::new("128")),
            ),
            (
                "SCENEWORKS_CUDA_VRAM_CAP_GB",
                Some(std::ffi::OsStr::new("128")),
            ),
        ]);

        let (status, describe_ok) = request(
            app.clone(),
            "POST",
            &describe_route,
            json!({
                "model": MODEL_REPO,
                "variant": "q4"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{describe_ok}");
        assert!(
            describe_ok.get("memoryWarning").is_none_or(Value::is_null),
            "expected no memoryWarning at 128 GiB, got {describe_ok}"
        );

        let (status, caption_ok) = request(
            app.clone(),
            "POST",
            &caption_route,
            json!({
                "captioner": CAPTIONER,
                "modelNameOrPath": MODEL_REPO,
                "variant": "q4"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{caption_ok}");
        assert!(
            caption_ok.get("memoryWarning").is_none_or(Value::is_null),
            "expected no memoryWarning at 128 GiB, got {caption_ok}"
        );
    }
}

#[tokio::test]
async fn sw7423_dataset_subject_mask_and_upscale_http_submit_persist_memory_warning() {
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let hf_hub = temp_dir.path().join("hf-hub");
    std::fs::create_dir_all(&hf_hub).expect("create isolated hf hub dir");

    // Hold the shared env lock while pinning HF_HUB_CACHE to an isolated temp dir and pinning
    // both MLX and CUDA capacity caps so this test is deterministic across macOS, Linux, Windows.
    let _low_cap_env = sceneworks_core::test_env::EnvVars::set_os(&[
        ("HF_HUB_CACHE", Some(hf_hub.as_os_str())),
        ("HUGGINGFACE_HUB_CACHE", None),
        ("HF_HOME", None),
        ("SCENEWORKS_MLX_MEMORY_CAP_GB", Some("0.25".as_ref())),
        ("SCENEWORKS_CUDA_VRAM_CAP_GB", Some("2.25".as_ref())),
    ]);

    let settings = test_settings(&temp_dir);
    for (repo, rev, files) in [
        (
            "SceneWorks/sam3-mlx",
            "3ed10b164a755c00b1a4d671dde95719c127e1a7",
            &["model.safetensors", "tokenizer.json"][..],
        ),
        (
            "SceneWorks/real-esrgan-onnx",
            "09f741bac80a246b407da3ee902bf5f3291b602f",
            &["real_esrgan_x2.onnx", "real_esrgan_x4.onnx"][..],
        ),
    ] {
        let snapshot = huggingface_repo_cache_path(&settings.data_dir, repo)
            .expect("hf repo cache path")
            .join("snapshots")
            .join(rev);
        std::fs::create_dir_all(&snapshot).expect("create snapshot dir");
        for file in files {
            std::fs::write(snapshot.join(file), b"fixture").expect("write fixture file");
        }
    }

    let app = create_app(settings).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project(app.clone(), &"Dataset Warning Project").await;
    let project_id = project["id"].as_str().expect("project id").to_owned();

    let (status, upload) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/training/uploads"),
        "sample.png",
        "image/png",
        PNG_32X32,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{upload}");
    let staged_path = upload["file"]["path"]
        .as_str()
        .expect("staged path")
        .to_owned();

    let (status, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Warning set",
            "items": [{ "path": staged_path, "displayName": "sample.png" }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{dataset}");
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let item_id = dataset["items"][0]["id"]
        .as_str()
        .expect("item id")
        .to_owned();
    let base = format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}");

    // 1. DatasetSubjectMask below capacity -> accepted with persisted Submit memoryWarning.
    let (status, mask_job) = request(
        app.clone(),
        "POST",
        &format!("{base}/subject-mask-jobs"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{mask_job}");
    assert_eq!(mask_job["type"], "dataset_subject_mask");
    assert_eq!(
        mask_job["memoryWarning"]["phase"], "submit",
        "DatasetSubjectMask must emit a submit-phase memoryWarning below capacity: {mask_job}"
    );
    assert!(
        mask_job["memoryWarning"]["minimumBytes"].as_u64().unwrap()
            > mask_job["memoryWarning"]["budgetBytes"].as_u64().unwrap()
    );
    assert!(mask_job["payload"].get("memoryWarning").is_none());

    // 2. DatasetUpscale below capacity -> accepted with persisted Submit memoryWarning.
    let (status, upscale_job) = request(
        app.clone(),
        "POST",
        &format!("{base}/upscale-jobs"),
        json!({ "factor": 4, "itemIds": [item_id] }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{upscale_job}");
    assert_eq!(upscale_job["type"], "dataset_upscale");
    assert_eq!(
        upscale_job["memoryWarning"]["phase"], "submit",
        "DatasetUpscale must emit a submit-phase memoryWarning below capacity: {upscale_job}"
    );
    assert!(
        upscale_job["memoryWarning"]["minimumBytes"]
            .as_u64()
            .unwrap()
            > upscale_job["memoryWarning"]["budgetBytes"]
                .as_u64()
                .unwrap()
    );
    assert!(upscale_job["payload"].get("memoryWarning").is_none());

    drop(_low_cap_env);

    // Negative control: ample capacity -> neither endpoint attaches a memoryWarning.
    let _high_cap_env = sceneworks_core::test_env::EnvVars::set_os(&[
        ("HF_HUB_CACHE", Some(hf_hub.as_os_str())),
        ("HUGGINGFACE_HUB_CACHE", None),
        ("HF_HOME", None),
        ("SCENEWORKS_MLX_MEMORY_CAP_GB", Some("64".as_ref())),
        ("SCENEWORKS_CUDA_VRAM_CAP_GB", Some("64".as_ref())),
    ]);
    let (status, mask_ok) = request(
        app.clone(),
        "POST",
        &format!("{base}/subject-mask-jobs"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{mask_ok}");
    assert!(
        mask_ok["memoryWarning"].is_null(),
        "ample capacity must not warn on DatasetSubjectMask: {mask_ok}"
    );

    let (status, upscale_ok) = request(
        app.clone(),
        "POST",
        &format!("{base}/upscale-jobs"),
        json!({ "factor": 4, "itemIds": [item_id] }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{upscale_ok}");
    assert!(
        upscale_ok["memoryWarning"].is_null(),
        "ample capacity must not warn on DatasetUpscale: {upscale_ok}"
    );
}

/// SW-7436 (OPT-9 / B2): explicit QLoRA opt-in resolves installed packed Q8/Q4 tiers strictly
/// through the OS-matched catalog repo (never crossing `-mlx` <-> `-candle`) and verifies full
/// family tier completeness before admitting, while default (non-QLoRA) checks still require
/// dense `bf16`.
#[test]
fn sw7436_resolve_qlora_packed_base_dir_selects_q8_or_q4_only_on_explicit_opt_in() {
    let _env = isolate_hf_cache();
    let temp = tempfile::tempdir().expect("tempdir");
    let data_dir = temp.path();

    let targets = sceneworks_core::training::builtin_training_targets().targets;
    let find_target = |id: &str| {
        targets
            .iter()
            .find(|t| t.id == id)
            .unwrap_or_else(|| panic!("missing target {id}"))
            .clone()
    };
    let seed_diffusers_tier = |dir: &std::path::Path| {
        std::fs::create_dir_all(dir.join("transformer")).unwrap();
        std::fs::create_dir_all(dir.join("text_encoder")).unwrap();
        std::fs::create_dir_all(dir.join("vae")).unwrap();
    };

    // 1. Split-repo Qwen-Image-2.1: platform-strict lookup (no cross-backend fallback) + full
    //    component completeness check (transformer + text_encoder + vae).
    let qwen_target = find_target("qwen_image_2_1_lora");
    let qwen_mlx_snap = seed_hf_snapshot(data_dir, "SceneWorks/qwen-image-2-1-mlx", "rev-mlx");
    let qwen_mlx_q4 = qwen_mlx_snap.join("q4");
    // Partial q4 (transformer only, missing text_encoder & vae) must be refused.
    std::fs::create_dir_all(qwen_mlx_q4.join("transformer")).unwrap();
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &qwen_target,
            Some("q4"),
            "macos"
        ),
        None,
        "torn q4 tier missing text_encoder/vae must be refused"
    );
    // Complete MLX q4 resolves on macOS, NEVER on Windows/Linux (no cross-backend fallback).
    seed_diffusers_tier(&qwen_mlx_q4);
    assert_eq!(
        training_base_model_status(data_dir, &qwen_target),
        TrainingBaseStatus::TrainingTierMissing,
        "default (non-QLoRA) Qwen-Image-2.1 check must still require dense bf16"
    );
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &qwen_target,
            None,
            "macos"
        ),
        Some(("q4", qwen_mlx_q4.clone()))
    );
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &qwen_target,
            Some("q4"),
            "macos"
        ),
        Some(("q4", qwen_mlx_q4))
    );
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &qwen_target,
            Some("q8"),
            "macos"
        ),
        None
    );
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &qwen_target,
            Some("bf16"),
            "macos"
        ),
        None
    );
    for off_mac in ["windows", "linux"] {
        assert_eq!(
            crate::training::resolve_qlora_packed_base_dir_for_os(
                data_dir,
                &qwen_target,
                None,
                off_mac
            ),
            None,
            "{off_mac} must NEVER fall back to SceneWorks/qwen-image-2-1-mlx"
        );
    }
    // Seed the Candle twin on disk: resolves on Windows/Linux and stays isolated from macOS.
    let qwen_candle_snap =
        seed_hf_snapshot(data_dir, "SceneWorks/qwen-image-2-1-candle", "rev-candle");
    let qwen_candle_q8 = qwen_candle_snap.join("q8");
    seed_diffusers_tier(&qwen_candle_q8);
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &qwen_target,
            Some("q8"),
            "windows"
        ),
        Some(("q8", qwen_candle_q8.clone()))
    );
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &qwen_target,
            Some("q8"),
            "macos"
        ),
        None,
        "macos must NEVER fall back to SceneWorks/qwen-image-2-1-candle"
    );

    // 2. Candle GGML twin lookup off-Mac for tiered turnkeys (Krea, SD3.5, Wan2.2, LTX-2.3).
    let krea_target = find_target("krea_2_raw_lora");
    let krea_candle = seed_hf_snapshot(data_dir, "SceneWorks/krea-2-raw-candle", "rev-krea");
    let krea_candle_q4 = krea_candle.join("q4");
    std::fs::create_dir_all(krea_candle_q4.join("transformer")).unwrap();
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &krea_target,
            Some("q4"),
            "windows"
        ),
        None,
        "krea q4 missing vae/text_encoder must be refused"
    );
    seed_diffusers_tier(&krea_candle_q4);
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &krea_target,
            Some("q4"),
            "windows"
        ),
        Some(("q4", krea_candle_q4))
    );
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &krea_target,
            Some("q4"),
            "macos"
        ),
        None,
        "macos krea must not read -candle twin"
    );

    let wan_target = find_target("wan_lora");
    let wan_candle = seed_hf_snapshot(
        data_dir,
        "SceneWorks/wan2.2-ti2v-5b-candle-ggml",
        "rev-wan-ggml",
    );
    let wan_candle_q4 = wan_candle.join("q4");
    seed_diffusers_tier(&wan_candle_q4);
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &wan_target,
            Some("q4"),
            "linux"
        ),
        None,
        "candle wan q4 missing tokenizer/ must be refused"
    );
    std::fs::create_dir_all(wan_candle_q4.join("tokenizer")).unwrap();
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &wan_target,
            Some("q4"),
            "linux"
        ),
        Some(("q4", wan_candle_q4))
    );
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &wan_target,
            Some("q4"),
            "macos"
        ),
        None,
        "macos wan must not read -candle-ggml twin"
    );

    // LTX-2.3 Q8 requires all 5 split-bundle files AND complete Gemma-3 co-requisite.
    let ltx_target = find_target("ltx_video_lora");
    let ltx_candle = seed_hf_snapshot(data_dir, "SceneWorks/ltx-2.3-candle", "rev-ltx-candle");
    let ltx_q8 = ltx_candle.join("q8");
    std::fs::create_dir_all(&ltx_q8).unwrap();
    std::fs::write(ltx_q8.join("transformer.safetensors"), b"x").unwrap();
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &ltx_target,
            Some("q8"),
            "windows"
        ),
        None,
        "ltx q8 with only transformer.safetensors must be refused"
    );
    for file in [
        "quantize_config.json",
        "connector.safetensors",
        "vae_decoder.safetensors",
        "vae_encoder.safetensors",
    ] {
        std::fs::write(ltx_q8.join(file), b"x").unwrap();
    }
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &ltx_target,
            Some("q8"),
            "windows"
        ),
        None,
        "ltx q8 without Gemma-3 co-requisite must be refused"
    );
    let gemma = ltx_candle.join("gemma");
    std::fs::create_dir_all(&gemma).unwrap();
    std::fs::write(gemma.join("config.json"), r#"{"model_type":"gemma3_text"}"#).unwrap();
    std::fs::write(gemma.join("tokenizer.json"), r#"{"model":{"type":"BPE"}}"#).unwrap();
    std::fs::write(
        gemma.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.embed_tokens.weight":"model-00001-of-00001.safetensors"}}"#,
    )
    .unwrap();
    write_test_safetensors_with_keys(
        &gemma.join("model-00001-of-00001.safetensors"),
        &["model.embed_tokens.weight".to_owned()],
    );
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir_for_os(
            data_dir,
            &ltx_target,
            Some("q8"),
            "windows"
        ),
        Some(("q8", ltx_q8))
    );

    // 3. Unsupported target (SDXL) never resolves a packed QLoRA base directory.
    let sdxl_target = find_target("sdxl_lora");
    assert_eq!(
        crate::training::resolve_qlora_packed_base_dir(data_dir, &sdxl_target, None),
        None
    );
}

/// SW-7436 (OPT-9 / B1): an explicitly opted-in QLoRA submit freezes the resolved packed tier
/// into `plan.config.advanced["baseTier"]` and binds that exact tier in
/// `capture_portable_model_binding`, so the worker's portable source guard
/// (`bound_runtime_variant_from_payload`) accepts the admitted packed tier without a `bf16`
/// install on disk.
#[tokio::test]
async fn sw7436_qlora_submit_freezes_tier_into_portable_binding_and_worker_guard_accepts() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let (app, state) = crate::create_app_with_state(settings.clone()).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project_with_request(app.clone(), &"QLoRA B1", request).await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let assets = upload_distinct_assets(&app, &project_id, "Portrait", 1).await;
    let (_, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "QLoRA set",
            "items": [{ "assetId": assets[0], "caption": { "text": "portrait photo" } }]
        }),
    )
    .await;
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();

    let target = qwen_image_2_1_training_target();
    let entry = sceneworks_core::builtin_manifests::builtin_model_entry("qwen_image_2_1")
        .expect("qwen_image_2_1 builtin entry");
    let os = std::env::consts::OS;
    let q4_row = entry["downloads"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| {
            row["variant"] == "q4"
                && row["platforms"]
                    .as_array()
                    .is_some_and(|platforms| platforms.iter().any(|p| p == os))
        })
        .expect("OS-matched q4 row for qwen_image_2_1");
    let q4_repo = q4_row["repo"].as_str().expect("q4 repo").to_owned();
    let q4_rev = q4_row["revision"].as_str().expect("q4 revision").to_owned();

    let rehost = seed_hf_snapshot(&settings.data_dir, &q4_repo, &q4_rev);
    let q4_dir = rehost.join("q4");
    for component in ["transformer", "text_encoder", "vae"] {
        std::fs::create_dir_all(q4_dir.join(component)).unwrap();
        std::fs::write(q4_dir.join(component).join("config.json"), b"{}").unwrap();
    }

    let expected_repo = q4_repo.clone();
    *state.test_hooks.pinned_metadata_override.lock() = Some(std::sync::Arc::new(
        move |repo: &str, revision: &str, selectors: &[String]| {
            if repo == expected_repo {
                let sha = format!("sha256:{}", sceneworks_core::hashing::sha256_bytes(b"{}"));
                return ["text_encoder", "transformer", "vae"]
                    .into_iter()
                    .map(|component| {
                        sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile {
                            relative_path: format!("q4/{component}/config.json").into(),
                            size_bytes: 2,
                            sha256: sha.clone(),
                        }
                    })
                    .collect();
            }
            crate::portable_admission::test_network::offline_pinned_files(repo, revision, selectors)
                .expect("offline ledger")
        },
    ));

    let jobs_path = format!("/api/v1/projects/{project_id}/training/jobs");
    for requested_tier in [None, Some("q4")] {
        let mut config = serde_json::to_value(&target.defaults).expect("defaults serialize");
        config["advanced"]["qloraQuantizedBase"] = json!(true);
        if let Some(tier) = requested_tier {
            config["advanced"]["baseTier"] = json!(tier);
        }
        let (status, job) = request(
            app.clone(),
            "POST",
            &jobs_path,
            json!({
                "targetId": target.id,
                "datasetId": dataset_id,
                "config": config,
                "outputName": "QLoRA Qwen",
                "dryRun": false,
                "licenseAcknowledged": true
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{requested_tier:?}: {job}");
        let stored = state
            .jobs_store
            .get_job(job["id"].as_str().unwrap())
            .expect("job reads");
        let plan = &stored.payload["plan"];
        assert_eq!(
            plan["config"]["advanced"]["baseTier"], "q4",
            "resolved packed QLoRA tier must be frozen into plan.config.advanced.baseTier: {plan}"
        );
        assert_eq!(
            std::fs::canonicalize(plan["target"]["baseModelPath"].as_str().unwrap()).unwrap(),
            std::fs::canonicalize(&q4_dir).unwrap(),
            "{plan}"
        );
        let binding = state
            .jobs_store
            .portable_model_binding(&stored.id)
            .expect("binding reads")
            .expect("QLoRA training job is bound");
        assert_eq!(
            crate::tests::minimax_h3_image_jobs::assert_worker_guard_accepts(
                &stored.job_type,
                &stored.payload,
                &binding,
                "qwen_image_2_1"
            ),
            "q4",
            "worker source guard must accept the bound q4 tier for {requested_tier:?}"
        );
    }
}

/// Codex PR #3665 P1 finding (`#4891474646`): when QLoRA is enabled and a complete LTX-2.5 Q8
/// bundle (`dev/q8/`) is installed, submission selects and freezes `baseTier = "q8"` into the
/// portable binding (for both `auto` / omitted and explicit `q8`), and the worker source guard
/// must honor `dev/q8` rather than requiring `q4` / `dev/q4`.
#[tokio::test]
async fn sw7436_ltx25_q8_qlora_submit_freezes_tier_into_portable_binding_and_worker_guard_accepts()
{
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let (app, state) = crate::create_app_with_state(settings.clone()).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project_with_request(app.clone(), &"LTX25 Q8 QLoRA", request)
            .await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let assets = upload_distinct_assets(&app, &project_id, "Scene", 1).await;
    let (_, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "LTX-2.5 Q8 set",
            "items": [{ "assetId": assets[0], "caption": { "text": "cinematic scene" } }]
        }),
    )
    .await;
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();

    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = registry["targets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|target| target["id"] == "ltx_2_5_video_lora")
        .expect("ltx_2_5_video_lora target");
    let entry = sceneworks_core::builtin_manifests::builtin_model_entry("ltx_2_5")
        .expect("ltx_2_5 builtin entry");
    let os = std::env::consts::OS;
    let q8_row = entry["downloads"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| {
            row["variant"] == "q8"
                && row["platforms"]
                    .as_array()
                    .is_some_and(|platforms| platforms.iter().any(|p| p == os))
        })
        .expect("OS-matched q8 row for ltx_2_5");
    let q8_repo = q8_row["repo"].as_str().expect("q8 repo").to_owned();
    let q8_rev = q8_row["revision"].as_str().expect("q8 revision").to_owned();

    let components = [
        "audio_vae.safetensors",
        "connector.safetensors",
        "diffusion_vae_encoder.safetensors",
        "duration_head.safetensors",
        "spatial_upsampler.safetensors",
        "split_model.json",
        "temporal_upsampler.safetensors",
        "text_encoder.safetensors",
        "transformer.safetensors",
        "vae_decoder.safetensors",
        "vae_diffusion_decoder.safetensors",
        "vae_encoder.safetensors",
        "vocoder.safetensors",
    ];
    let rehost = seed_hf_snapshot(&settings.data_dir, &q8_repo, &q8_rev);
    let dev_q8_dir = rehost.join(
        sceneworks_core::training_paths::ltx25_training_tier_subdirectory_for("q8")
            .expect("q8 subdir"),
    );
    std::fs::create_dir_all(&dev_q8_dir).unwrap();
    for file in components {
        std::fs::write(dev_q8_dir.join(file), b"{}").unwrap();
    }

    let expected_repo = q8_repo.clone();
    *state.test_hooks.pinned_metadata_override.lock() = Some(std::sync::Arc::new(
        move |repo: &str, revision: &str, selectors: &[String]| {
            if repo == expected_repo {
                let sha = format!("sha256:{}", sceneworks_core::hashing::sha256_bytes(b"{}"));
                return components
                    .into_iter()
                    .map(|file| {
                        sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile {
                            relative_path: format!("dev/q8/{file}").into(),
                            size_bytes: 2,
                            sha256: sha.clone(),
                        }
                    })
                    .collect();
            }
            crate::portable_admission::test_network::offline_pinned_files(repo, revision, selectors)
                .expect("offline ledger")
        },
    ));

    let jobs_path = format!("/api/v1/projects/{project_id}/training/jobs");
    for requested_tier in [None, Some("q8")] {
        let mut config = target["defaults"].clone();
        config["advanced"]["qloraQuantizedBase"] = json!(true);
        if let Some(tier) = requested_tier {
            config["advanced"]["baseTier"] = json!(tier);
        }
        let (status, job) = request(
            app.clone(),
            "POST",
            &jobs_path,
            json!({
                "targetId": "ltx_2_5_video_lora",
                "datasetId": dataset_id,
                "config": config,
                "outputName": "QLoRA LTX-2.5 Q8",
                "dryRun": false,
                "licenseAcknowledged": true
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{requested_tier:?}: {job}");
        let stored = state
            .jobs_store
            .get_job(job["id"].as_str().unwrap())
            .expect("job reads");
        let plan = &stored.payload["plan"];
        assert_eq!(
            plan["config"]["advanced"]["baseTier"], "q8",
            "resolved LTX-2.5 Q8 QLoRA tier must be frozen into plan.config.advanced.baseTier: {plan}"
        );
        assert_eq!(
            std::fs::canonicalize(plan["target"]["baseModelPath"].as_str().unwrap()).unwrap(),
            std::fs::canonicalize(&dev_q8_dir).unwrap(),
            "{plan}"
        );
        let binding = state
            .jobs_store
            .portable_model_binding(&stored.id)
            .expect("binding reads")
            .expect("LTX-2.5 Q8 QLoRA training job is bound");
        assert_eq!(
            crate::tests::minimax_h3_image_jobs::assert_worker_guard_accepts(
                &stored.job_type,
                &stored.payload,
                &binding,
                "ltx_2_5"
            ),
            "q8",
            "worker source guard must accept the bound q8 tier for {requested_tier:?}"
        );
    }
}

/// SW-7436 (OPT-9 / B4): when `qloraQuantizedBase = true` and `baseTier` explicitly requests a
/// packed tier (`"q4"` or `"q8"`) that is missing on disk, real-run submission must return
/// `400 Bad Request` naming the missing packed tier even when dense `bf16` IS installed — never
/// silently falling back to `bf16` or telling the user to install `bf16`.
#[tokio::test]
async fn sw7436_qlora_explicit_missing_packed_tier_refuses_without_bf16_fallback() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let (app, _state) = crate::create_app_with_state(settings.clone()).expect("app creates");
    let (_, project) =
        crate::tests::support::create_project_with_request(app.clone(), &"QLoRA B4", request).await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let assets = upload_distinct_assets(&app, &project_id, "Portrait", 1).await;
    let (_, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "QLoRA B4 set",
            "items": [{ "assetId": assets[0], "caption": { "text": "portrait photo" } }]
        }),
    )
    .await;
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();

    // Seed dense bf16 (`Qwen/Qwen-Image-2.1`) so `training_base_model_status == Ready`, with NO q4.
    let target = qwen_image_2_1_training_target();
    let bf16_snap = seed_hf_snapshot(
        &settings.data_dir,
        target.base_model_repo.as_deref().unwrap(),
        "rev-bf16",
    );
    std::fs::create_dir_all(bf16_snap.join("transformer")).unwrap();
    std::fs::create_dir_all(bf16_snap.join("text_encoder")).unwrap();
    std::fs::create_dir_all(bf16_snap.join("vae")).unwrap();
    std::fs::write(bf16_snap.join("transformer/model.safetensors"), b"dense").unwrap();
    assert_eq!(
        training_base_model_status(&settings.data_dir, &target),
        TrainingBaseStatus::Ready,
        "precondition: dense bf16 base is installed and Ready"
    );

    // Pure message contract: explicit missing q4 refuses even on Ready, without asking for bf16.
    let msg = crate::training::training_base_unavailable_message_with_qlora(
        TrainingBaseStatus::Ready,
        &target.base_model,
        true,
        Some("q4"),
    )
    .expect("missing explicit q4 must return refusal even when bf16 is Ready");
    assert!(
        msg.contains("q4") && msg.contains("qwen_image_2_1"),
        "{msg}"
    );
    assert!(
        !msg.contains("bf16"),
        "must not mislead into installing bf16: {msg}"
    );

    // HTTP real-run submit with qloraQuantizedBase = true + baseTier = "q4" must return 400.
    let mut config = serde_json::to_value(&target.defaults).expect("defaults serialize");
    config["advanced"]["qloraQuantizedBase"] = json!(true);
    config["advanced"]["baseTier"] = json!("q4");
    let (status, body) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": target.id,
            "datasetId": dataset_id,
            "config": config,
            "outputName": "QLoRA Missing Q4",
            "dryRun": false,
            "licenseAcknowledged": true
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "missing explicit q4 tier with bf16 present must refuse with 400, not fall back: {body}"
    );
    let detail = body["detail"].as_str().unwrap_or_default();
    assert!(
        detail.contains("q4") && detail.contains("qwen_image_2_1"),
        "400 detail must name the missing requested tier: {detail}"
    );
    assert!(
        !detail.contains("bf16"),
        "400 detail must not mislead into installing bf16: {detail}"
    );
}

#[tokio::test]
async fn saved_ltx_clip_dry_run_freezes_catalog_inputs_without_an_encoder_install() {
    use sceneworks_core::{
        project_store::ProjectStore,
        training_store::{
            ExternalTrainingDatasetItemInput, TrainingDatasetCreateInput, TrainingDatasetItemInput,
        },
    };

    let _env = isolate_hf_cache();
    let temporary = tempfile::tempdir().unwrap();
    let settings = test_settings(&temporary);
    let (app, state) = create_app_with_state(settings.clone()).unwrap();
    let (_, project) = create_project_with_request(app.clone(), &"Catalog training", request).await;
    let project_id = project["id"].as_str().unwrap();
    let catalog = temporary.path().join("catalog");
    std::fs::create_dir(&catalog).unwrap();
    let clip = catalog.join("source.mp4");
    // Materializer input for this metadata-only test; the dedicated native proof checks real MP4.
    let bytes = b"\x00\x00\x00\x0cftypmp42";
    std::fs::write(&clip, bytes).unwrap();
    let profile =
        json!({"target":"ltx25", "geometry":{"width":512,"height":512,"frames":9,"fps":24}});
    let digest = sceneworks_core::hashing::sha256_bytes(bytes);
    let item: TrainingDatasetItemInput = serde_json::from_value(json!({
        "id":"clip", "caption":{"text":"a turning prism", "triggerWords":["prismtoken"]}
    }))
    .unwrap();
    let create: TrainingDatasetCreateInput = serde_json::from_value(json!({
        "name":"Verified clips", "modality":"video", "items":[{"id":"clip"}]
    }))
    .unwrap();
    let store = ProjectStore::new(settings.data_dir.clone(), "test");
    let (dataset, _) = store
        .create_training_dataset_from_protected_source(
            project_id,
            create,
            vec![ExternalTrainingDatasetItemInput {
                item,
                source_path: clip.clone(),
                expected_content_hash: digest.clone(),
                expected_width: 512,
                expected_height: 512,
                extra: serde_json::from_value(json!({"videoSource": {
                    "catalogId":"catalog", "recordId":"clip", "profile": profile,
                    "hasAudio":true, "selectedRange":{"frameCount":25}
                }}))
                .unwrap(),
            }],
            serde_json::from_value(json!({"catalogMaterialization": {
                "contractVersion":1,"mode":"kept-local-videos","catalog":{"id":"catalog"},
                "selectedRecordIds":["clip"],"videoProfile":profile
            }}))
            .unwrap(),
            "ltx-dry-run",
            &catalog,
        )
        .unwrap();
    std::fs::remove_file(clip).unwrap();

    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = registry["targets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|target| target["id"] == "ltx_2_5_video_lora")
        .unwrap();
    let (status, job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({"targetId":target["id"],"datasetId":dataset.id,"datasetVersion":dataset.version,
            "config":target["defaults"],"outputName":"Dry run from saved clips","dryRun":true}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let job_id = job["id"].as_str().unwrap();
    let payload = private_training_payload(&settings.data_dir, job_id);
    let receipt = &payload["ltxClipPreparation"]["items"][0];
    assert_eq!(receipt["mediaSha256"], digest);
    assert_eq!(receipt["geometry"]["frames"], 9);
    let item = &payload["plan"]["dataset"]["items"][0];
    assert!(item["caption"].as_str().unwrap().contains("prismtoken"));
    assert!(item["ltxPreparedBundlePath"].is_null());
    assert!(
        !sceneworks_core::training::ltx_clip::requests_audio_encoder(payload.as_object().unwrap())
    );

    let (_, root, _) = state
        .project_store
        .training_dataset_for_plan(project_id, &dataset.id)
        .unwrap();
    let media = root.join(&dataset.items[0].path);
    let dataset_path = format!(
        "/api/v1/projects/{project_id}/training/datasets/{}",
        dataset.id
    );
    let (status, blocked) = request(app.clone(), "PATCH", &dataset_path, json!({"items":[]})).await;
    assert_eq!(status, StatusCode::CONFLICT, "{blocked}");
    assert!(media.is_file());

    let cancel = |id: String| {
        let app = app.clone();
        async move { request(app, "POST", &format!("/api/v1/jobs/{id}/cancel"), json!({})).await }
    };
    let (status, canceled) = cancel(job_id.to_owned()).await;
    assert_eq!(status, StatusCode::OK, "{canceled}");
    for action in ["retry", "duplicate"] {
        let body = if action == "retry" {
            json!({"resume": false})
        } else {
            json!({"payloadChanges": {}})
        };
        let (status, replay) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{action}"),
            body,
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{action}: {replay}");
        let replay_id = replay["id"].as_str().unwrap();
        if action == "retry" {
            let retried = private_training_payload(&settings.data_dir, replay_id);
            assert_eq!(retried["plan"]["config"]["advanced"]["resume"], false);
            assert_eq!(retried["ltxClipPreparation"], payload["ltxClipPreparation"]);
            assert_eq!(retried["plan"]["dataset"], payload["plan"]["dataset"]);
        }
        let (status, canceled) = cancel(replay_id.to_owned()).await;
        assert_eq!(status, StatusCode::OK, "{canceled}");
    }

    let hook = std::sync::Arc::new(crate::test_hooks::BlockingIoTestHook::default());
    *state
        .test_hooks
        .catalog_video_before_dataset_update_once
        .lock() = Some(hook.clone());
    let canceled_patch = tokio::spawn({
        let app = app.clone();
        let dataset_path = dataset_path.clone();
        async move { request(app, "PATCH", &dataset_path, json!({"items":[]})).await }
    });
    tokio::time::timeout(Duration::from_secs(10), hook.wait_until_reached())
        .await
        .expect("PATCH reached its blocking dataset mutation");
    canceled_patch.abort();
    assert!(canceled_patch.await.unwrap_err().is_cancelled());
    let workspace = std::path::PathBuf::from(project["path"].as_str().unwrap());
    let lock =
        crate::manifest::manifest_write_lock(&state, &workspace.join("training/.scope-transfer"));
    let mutation_kept_lock = lock.try_lock().is_err();
    hook.release();
    tokio::time::timeout(Duration::from_secs(10), hook.wait_until_finished())
        .await
        .expect("detached PATCH finished its dataset mutation");
    assert!(
        mutation_kept_lock,
        "the blocking mutation must still exclude new submissions"
    );

    let (status, removed) = request(app.clone(), "GET", &dataset_path, Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{removed}");
    assert!(removed["items"].as_array().unwrap().is_empty());
    assert!(!media.exists());
    for action in ["retry", "duplicate"] {
        let (status, refused) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{action}"),
            json!({"payloadChanges": {}}),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{action}: {refused}");
        assert_eq!(refused["code"], "catalog_video_clip_unavailable");
        assert_eq!(refused["context"]["datasetId"], dataset.id);
        assert_eq!(refused["context"]["itemId"], "clip");
    }
    let (status, jobs) = request(app, "GET", "/api/v1/jobs", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{jobs}");
    assert_eq!(jobs.as_array().unwrap().len(), 3);
}

#[test]
fn ideogram_46_raw_plans_refuse_extra_references_blank_instructions_and_wrong_base() {
    use sceneworks_core::training::ideogram;

    let payload = |kernel, base, caption, references| {
        json!({"plan": {
            "target": {"kernel": kernel, "baseModel": base},
            "dataset": {"items": [{"imagePath": "images/target.png", "caption": caption,
                                    "referenceImagePaths": references}]}
        }})
        .as_object()
        .unwrap()
        .clone()
    };
    let one = json!(["images/ref.png"]);
    let two = json!(["images/ref.png", "images/extra.png"]);
    for (caption, references, message) in [
        ("change the color", two, "at most 1 reference"),
        ("  ", one.clone(), "how to edit"),
        ("change the color", json!([]), "no referenceImagePaths"),
    ] {
        let payload = payload(
            ideogram::EDIT_KERNEL,
            ideogram::BASE_ID,
            caption,
            references,
        );
        let error = crate::training::raw_training_payload_edit_shape_error(&payload).unwrap();
        assert!(error.detail.contains(message), "{}", error.detail);
    }
    let valid = payload(
        ideogram::EDIT_KERNEL,
        ideogram::BASE_ID,
        "change the color",
        one.clone(),
    );
    assert!(crate::training::raw_training_payload_edit_shape_error(&valid).is_none());
    let invalid = payload(
        ideogram::EDIT_KERNEL,
        "ideogram_4_turbo",
        "change the color",
        one,
    );
    assert!(crate::training::raw_training_payload_base_error(&invalid).is_some());
}

/// SW-7507 review: the Krea 2 ControlNet target now advertises only `adamw`, but a control job
/// stored with an earlier choice (`adamw8bit` was the default) still retries and duplicates. The
/// control trainer always ran AdamW, so the stored choice is upgraded rather than refused. A retry
/// that newly requests a retired optimizer is still refused.
#[tokio::test]
async fn krea_control_job_stored_with_a_retired_optimizer_retries_and_duplicates_as_adamw() {
    let _env = isolate_hf_cache();
    let temp_dir = tempfile::tempdir().expect("temp dir creates");
    let settings = test_settings(&temp_dir);
    let app = create_app(settings.clone()).expect("app creates");
    seed_pinned_training_base_fixture(&settings.data_dir, "krea_2_raw");
    let (_, project) =
        crate::tests::support::create_project_with_request(app.clone(), &"Control", request).await;
    let project_id = project["id"].as_str().expect("project id").to_owned();
    let (_, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "Pose.PNG",
        "image/png",
        b"png-bytes",
    )
    .await;
    let asset_id = asset["id"].as_str().expect("asset id").to_owned();
    let (_, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Pose set",
            "items": [{ "assetId": asset_id, "caption": { "text": "a dancer" } }]
        }),
    )
    .await;
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();
    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target = registry["targets"]
        .as_array()
        .expect("target list")
        .iter()
        .find(|target| target["id"] == "krea_2_control")
        .expect("Krea 2 ControlNet target")
        .clone();
    let (status, submitted) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": "krea_2_control",
            "datasetId": dataset_id,
            "config": target["defaults"],
            "outputName": "Pose Branch",
            "dryRun": false
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{submitted}");
    let submitted_id = submitted["id"].as_str().expect("job id").to_owned();
    let (status, canceled) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{submitted_id}/cancel"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{canceled}");

    // The job as stored before SW-7507: the same plan with the old default optimizer.
    let jobs_store = sceneworks_core::jobs_store::JobsStore::new(settings.jobs_db_path.clone());
    let submitted = jobs_store.get_job(&submitted_id).expect("stored job");
    assert_eq!(submitted.job_type, crate::JobType::ControlTraining);
    assert_eq!(
        submitted.payload["plan"]["target"]["kernel"],
        "krea_control"
    );
    let mut payload = submitted.payload.clone();
    payload["plan"]["config"]["optimizer"] = json!("adamw8bit");
    let old = jobs_store
        .create_job(crate::CreateJob {
            job_type: submitted.job_type.clone(),
            project_id: submitted.project_id.clone(),
            project_name: None,
            payload,
            requested_gpu: submitted.requested_gpu.clone(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .expect("old job seeds");
    let old_id = old.id.clone();

    let (status, duplicate) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{old_id}/duplicate"),
        json!({ "payloadChanges": {} }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{duplicate}");
    let duplicate_id = duplicate["id"].as_str().expect("duplicate id").to_owned();
    assert_eq!(
        jobs_store.get_job(&duplicate_id).unwrap().payload["plan"]["config"]["optimizer"],
        "adamw"
    );
    for id in [&duplicate_id, &old_id] {
        let (status, canceled) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{id}/cancel"),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{canceled}");
    }

    let mut requested_plan = old.payload["plan"].clone();
    requested_plan["config"]["optimizer"] = json!("adam");
    let (status, refused) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{old_id}/retry"),
        json!({ "payloadChanges": { "plan": requested_plan } }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
    assert!(refused.to_string().contains("adam"), "{refused}");

    let (status, retried) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{old_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{retried}");
    let retried_id = retried["id"].as_str().expect("retried id");
    assert_eq!(
        jobs_store.get_job(retried_id).unwrap().payload["plan"]["config"]["optimizer"],
        "adamw"
    );
}

/// A completed LoRA run with a saved recovery checkpoint, ready to continue: its id, its
/// worker-owned payload, and the checkpoint file.
async fn completed_run_with_checkpoint(
    app: &axum::Router,
    settings: &Settings,
) -> (String, Value, std::path::PathBuf) {
    let (_, project) = crate::tests::support::create_project_with_request(
        app.clone(),
        &"Verifying continuation",
        request,
    )
    .await;
    let project_id = project["id"].as_str().unwrap();
    let (id, directory, adapter) =
        submit_real_training_job(app.clone(), project_id, &settings.data_dir).await;
    let payload = private_training_payload(&settings.data_dir, &id);
    let steps = payload["plan"]["config"]["steps"].as_u64().unwrap();
    let claim = claim_training_job(app, &id).await;
    std::fs::create_dir_all(&directory).unwrap();
    write_test_safetensors(&adapter);
    let (status, completed) = request(app.clone(), "POST", &format!("/api/v1/jobs/{id}/progress"), with_attempt_claim(json!({
        "status":"completed", "stage":"completed", "progress":1, "message":"Training completed.", "workerId":TEST_TRAINING_WORKER_ID,
        "result":{"outputPath":adapter.display().to_string()}
    }), &claim)).await;
    assert_eq!(status, StatusCode::OK, "{completed}");
    let stem = adapter.file_stem().unwrap().to_str().unwrap();
    let checkpoint = directory.join(format!("{stem}-step{steps:06}.resume.safetensors"));
    let header = serde_json::to_vec(&json!({
        "__metadata__":{"format":"candle-gen-resume-v1","step":steps.to_string(),"update_idx":steps.to_string(),
            "training_config":format!("steps={steps};accum=1;scheduler=Cosine"),"request_fingerprint":"dataset-identity"},
        "factor.test":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}
    })).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(1.25f32.to_le_bytes());
    std::fs::write(&checkpoint, &bytes).unwrap();
    (id, payload, checkpoint)
}

/// SW-7527: a run still verifying its model files will train into its output directory, so it
/// holds that directory exactly as a queued run does: neither a continuation of the source run nor
/// a retry of it may start while it verifies.
#[tokio::test]
async fn a_run_verifying_its_model_files_holds_its_training_output() {
    let _env = isolate_hf_cache();
    let temporary = tempfile::tempdir().unwrap();
    let settings = test_settings(&temporary);
    let (app, state) = create_app_with_state(settings.clone()).unwrap();
    let (id, payload, _) = completed_run_with_checkpoint(&app, &settings).await;
    let source = state.jobs_store.get_job(&id).unwrap();
    state
        .jobs_store
        .create_job(crate::CreateJob {
            job_type: crate::JobType::LoraTrain,
            project_id: source.project_id.clone(),
            project_name: source.project_name.clone(),
            payload: payload.as_object().unwrap().clone(),
            requested_gpu: "auto".to_owned(),
            source_job_id: Some(id.clone()),
            duplicate_of_job_id: None,
            attempts: 2,
            initial_status: Some(crate::JobStatus::PendingVerification),
            memory_warning: None,
        })
        .unwrap();
    let (status, continued) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/training/jobs/{id}/continue"),
        json!({"additionalSteps":1000}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{continued}");
    assert!(
        continued
            .to_string()
            .contains("Another run is using the source training output"),
        "{continued}"
    );
    let (status, retried) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{retried}");
    assert!(
        retried
            .to_string()
            .contains("Another run of this training job is still queued or running"),
        "{retried}"
    );
}

/// SW-7527: a continuation copies the source checkpoint into its own output directory before the
/// job exists. When its model files then fail to verify in the background, the job fails and the
/// copy is removed, as it is when admission fails inside the request.
#[tokio::test]
async fn a_continuation_that_fails_verification_removes_its_copied_checkpoint() {
    let _env = isolate_hf_cache();
    let temporary = tempfile::tempdir().unwrap();
    let settings = test_settings(&temporary);
    let (app, state) = create_app_with_state(settings.clone()).unwrap();
    let (id, _, checkpoint) = completed_run_with_checkpoint(&app, &settings).await;
    let (open_verification, gate) = tokio::sync::watch::channel(false);
    *state.test_hooks.model_verification_gate.lock() = Some(gate);
    *state.test_hooks.model_verification_inline_wait.lock() = Some(std::time::Duration::ZERO);
    let (status, continued) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/training/jobs/{id}/continue"),
        json!({"additionalSteps":1000}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{continued}");
    assert_eq!(continued["status"], "pending_verification", "{continued}");
    let continued_id = continued["id"].as_str().unwrap();
    let output = std::path::PathBuf::from(
        private_training_payload(&settings.data_dir, continued_id)["plan"]["output"]["outputDir"]
            .as_str()
            .unwrap(),
    );
    assert!(output.join(checkpoint.file_name().unwrap()).is_file());

    corrupt_installed_base_model(&settings);
    open_verification.send(true).unwrap();
    crate::tests::model_verification::wait_for_background_verifications(&state, 1).await;
    let failed = state.jobs_store.get_job(continued_id).unwrap();
    assert_eq!(failed.status, crate::JobStatus::Failed, "{failed:?}");
    assert!(!output.exists(), "the copied checkpoint was kept");
    assert!(checkpoint.is_file(), "the source checkpoint stays");
}

/// Change every installed base-model file of the training fixture, so a background verification
/// finds other bytes than the publisher pinned. Returns each file's original bytes, to repair it.
fn corrupt_installed_base_model(settings: &Settings) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let entry = crate::models::embedded_builtin_catalog_entry(|entry| {
        entry.get("id").and_then(Value::as_str) == Some("z_image_turbo")
    })
    .unwrap()
    .unwrap();
    fn rewrite(dir: &std::path::Path, originals: &mut Vec<(std::path::PathBuf, Vec<u8>)>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                rewrite(&path, originals);
            } else {
                originals.push((path.clone(), std::fs::read(&path).unwrap()));
                std::fs::write(&path, b"other bytes than the publisher pinned").unwrap();
            }
        }
    }
    let mut originals = Vec::new();
    for download in entry["downloads"].as_array().unwrap() {
        if let Some(cache) = download["repo"]
            .as_str()
            .and_then(|repo| huggingface_repo_cache_path(&settings.data_dir, repo))
        {
            rewrite(&cache.join("snapshots"), &mut originals);
        }
    }
    assert!(!originals.is_empty(), "the base model is installed");
    originals
}

/// SW-7527: a continuation whose model files failed to verify lost the checkpoint copy it made.
/// Once the files are repaired, a retry, with an explicit `resume: true` or as it was submitted,
/// forks that copy again from the source run and resumes from the source's completed step.
#[tokio::test]
async fn a_continuation_retried_after_failed_verification_resumes_from_the_completed_step() {
    let _env = isolate_hf_cache();
    let temporary = tempfile::tempdir().unwrap();
    let settings = test_settings(&temporary);
    let (app, state) = create_app_with_state(settings.clone()).unwrap();
    let (id, source_payload, checkpoint) = completed_run_with_checkpoint(&app, &settings).await;
    let completed_steps = source_payload["plan"]["config"]["steps"].as_u64().unwrap() as u32;
    let source_bytes = std::fs::read(&checkpoint).unwrap();
    let mut verifications = 0;
    for retry_body in [json!({"resume": true}), json!({})] {
        let (open_verification, gate) = tokio::sync::watch::channel(false);
        *state.test_hooks.model_verification_gate.lock() = Some(gate);
        *state.test_hooks.model_verification_inline_wait.lock() = Some(std::time::Duration::ZERO);
        let (status, continued) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/training/jobs/{id}/continue"),
            json!({"additionalSteps":1000}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{continued}");
        assert_eq!(continued["status"], "pending_verification", "{continued}");
        let continued_id = continued["id"].as_str().unwrap().to_owned();
        let plan = private_training_payload(&settings.data_dir, &continued_id)["plan"].clone();
        let output = std::path::PathBuf::from(plan["output"]["outputDir"].as_str().unwrap());
        let stem = sceneworks_core::training_paths::training_resume_stem(
            plan["output"]["fileName"].as_str().unwrap(),
        )
        .to_owned();
        let originals = corrupt_installed_base_model(&settings);
        open_verification.send(true).unwrap();
        verifications += 1;
        crate::tests::model_verification::wait_for_background_verifications(&state, verifications)
            .await;
        assert_eq!(
            state.jobs_store.get_job(&continued_id).unwrap().status,
            crate::JobStatus::Failed
        );
        assert!(
            !output.exists(),
            "the failed continuation's copy is removed"
        );

        // Several snapshot entries can share one blob: restore in reverse, so the first-read
        // (original) bytes are written last.
        for (path, bytes) in originals.into_iter().rev() {
            std::fs::write(path, bytes).unwrap();
        }
        *state.test_hooks.model_verification_gate.lock() = None;
        *state.test_hooks.model_verification_inline_wait.lock() = None;
        let (status, retried) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{continued_id}/retry"),
            retry_body.clone(),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{retry_body}: {retried}");
        assert_eq!(retried["status"], "queued", "{retry_body}: {retried}");
        assert_eq!(
            sceneworks_core::training_paths::latest_training_resume_step(&output, &stem),
            Some(completed_steps),
            "{retry_body}: the retry resumes from the source run's completed step"
        );
        assert_eq!(std::fs::read(&checkpoint).unwrap(), source_bytes);
        let (status, canceled) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{}/cancel", retried["id"].as_str().unwrap()),
            json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{canceled}");
    }
}

/// SW-7527: a retry of a continuation reuses that continuation's output directory, with the
/// checkpoints it saved. The retry copied nothing, so when its model files fail to verify in the
/// background the directory and its checkpoints stay.
#[tokio::test]
async fn a_continuation_retry_that_fails_verification_keeps_the_earlier_output() {
    let _env = isolate_hf_cache();
    let temporary = tempfile::tempdir().unwrap();
    let settings = test_settings(&temporary);
    let (app, state) = create_app_with_state(settings.clone()).unwrap();
    let (id, _, checkpoint) = completed_run_with_checkpoint(&app, &settings).await;
    let (status, continued) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/training/jobs/{id}/continue"),
        json!({"additionalSteps":1000}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{continued}");
    assert_eq!(continued["status"], "queued", "{continued}");
    let continued_id = continued["id"].as_str().unwrap().to_owned();
    let output = std::path::PathBuf::from(
        private_training_payload(&settings.data_dir, &continued_id)["plan"]["output"]["outputDir"]
            .as_str()
            .unwrap(),
    );
    let copied = output.join(checkpoint.file_name().unwrap());
    assert!(copied.is_file());
    let saved = output.join("saved-by-the-continuation.resume.safetensors");
    std::fs::write(&saved, b"a checkpoint the continuation saved").unwrap();
    let (status, canceled) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{continued_id}/cancel"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{canceled}");

    let (open_verification, gate) = tokio::sync::watch::channel(false);
    *state.test_hooks.model_verification_gate.lock() = Some(gate);
    *state.test_hooks.model_verification_inline_wait.lock() = Some(std::time::Duration::ZERO);
    let (status, retried) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{continued_id}/retry"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{retried}");
    assert_eq!(retried["status"], "pending_verification", "{retried}");
    let retried_id = retried["id"].as_str().unwrap();
    assert_eq!(
        private_training_payload(&settings.data_dir, retried_id)["plan"]["output"]["outputDir"],
        output.display().to_string(),
        "the retry trains into the continuation's directory"
    );
    // The retry's own verification stays held. Fail the job through the same background path
    // with a verification that finishes first and reports a file that no longer verifies.
    let retried_job = state.jobs_store.get_job(retried_id).unwrap();
    let (fail_now, failing_gate) = tokio::sync::watch::channel(false);
    *state.test_hooks.model_verification_gate.lock() = Some(failing_gate);
    let failing = crate::model_verification::admit(&state, async {
        Err(crate::ApiError::bad_request(
            "bf16/fixture.safetensors does not match its pinned SHA-256",
        ))
    })
    .await
    .unwrap();
    assert!(matches!(
        failing,
        crate::model_verification::AdmittedBinding::Pending(_)
    ));
    failing.continue_for(&state, &retried_job);
    fail_now.send(true).unwrap();
    crate::tests::model_verification::wait_for_background_verifications(&state, 1).await;
    let failed = state.jobs_store.get_job(retried_id).unwrap();
    assert_eq!(failed.status, crate::JobStatus::Failed, "{failed:?}");
    assert!(
        copied.is_file(),
        "the continuation's copied checkpoint was removed"
    );
    assert!(
        saved.is_file(),
        "the continuation's saved checkpoint was removed"
    );
    // The retry's own verification then finishes and leaves the failed job as it is.
    open_verification.send(true).unwrap();
    crate::tests::model_verification::wait_for_background_verifications(&state, 2).await;
    assert_eq!(
        state.jobs_store.get_job(retried_id).unwrap().status,
        crate::JobStatus::Failed
    );
    assert!(saved.is_file());
}
