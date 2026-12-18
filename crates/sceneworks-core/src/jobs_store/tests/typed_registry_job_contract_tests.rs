use super::*;
use crate::registry::route_bindings::platform_worker_capabilities;
use serde_json::json;

fn job(job_type: JobType, payload: Value) -> JobSnapshot {
    serde_json::from_value(json!({
        "id": "native-contract-probe", "type": job_type.as_str(), "status": "queued",
        "payload": payload, "result": {}, "requestedGpu": "auto", "progress": 0,
        "stage": "queued", "message": "", "attempts": 1, "cancelRequested": false,
        "createdAt": "2026-11-07T00:00:00Z", "updatedAt": "2026-11-07T00:00:00Z"
    }))
    .unwrap()
}

fn worker(gpu_id: &str, capabilities: &[&str]) -> WorkerSnapshot {
    serde_json::from_value(json!({
        "id": format!("worker-{gpu_id}"), "gpuId": gpu_id, "status": "idle",
        "capabilities": capabilities, "loadedModels": [],
        "registeredAt": "2026-11-07T00:00:00Z", "lastSeenAt": "2026-11-07T00:00:00Z"
    }))
    .unwrap()
}

#[test]
fn linked_sequence_exports_require_current_media_workers() {
    use crate::h3_sequence::{linked_sequence_family, H3_SEQUENCE_KEY, LTX_SEQUENCE_KEY};
    use crate::project_store::LinkedVideoFamily;

    let legacy = job(
        JobType::TimelineExport,
        json!({"projectId":"p", "timelineId":"timeline", "timelinePath":"timelines/edit.json"}),
    );
    let old = worker("cpu", &["cpu", "timeline_export"]);
    let current = worker("cpu", &["cpu", "timeline_export", "linked_sequence_export"]);
    assert!(linked_sequence_family(&legacy).is_none());
    assert_eq!(required_capability(&legacy), "timeline_export");
    assert!(worker_supports_job(&old, &legacy));
    assert!(worker_supports_job(&current, &legacy));

    for key in [H3_SEQUENCE_KEY, LTX_SEQUENCE_KEY] {
        let linked = job(
            JobType::TimelineExport,
            json!({"projectId":"p", (key): {"takes":[]}}),
        );
        assert!(matches!(
            (key, linked_sequence_family(&linked)),
            (H3_SEQUENCE_KEY, Some(LinkedVideoFamily::H3))
                | (LTX_SEQUENCE_KEY, Some(LinkedVideoFamily::Ltx23))
        ));
        let facts = ClaimRoutingFacts::from_job(&linked);
        assert_eq!(required_capability(&linked), "linked_sequence_export");
        assert_eq!(facts.required_capability, "linked_sequence_export");
        assert!(!worker_supports_job(&old, &linked));
        assert!(!worker_supports_claim_routing_facts(&old, &facts));
        assert!(worker_supports_job(&current, &linked));
        assert!(worker_supports_claim_routing_facts(&current, &facts));
        for (gpu_id, backend) in [("mlx", "mlx"), ("0", "candle")] {
            let capabilities = platform_worker_capabilities(backend);
            assert!(
                !capabilities.contains(&"linked_sequence_export"),
                "{backend}"
            );
            let gpu = worker(gpu_id, capabilities);
            assert!(!worker_supports_job(&gpu, &linked), "{backend}");
            assert!(
                !worker_supports_claim_routing_facts(&gpu, &facts),
                "{backend}"
            );
        }
    }
}

#[test]
fn continuous_video_cannot_be_claimed_as_an_ordinary_clip() {
    let ordinary = job(
        JobType::VideoGenerate,
        json!({
            "model": "minimax_h3",
            "mode": "text_to_video",
            "prompt": "Walk through the doorway."
        }),
    );
    let mut continuous = ordinary.clone();
    continuous.payload.insert(
        "advanced".to_owned(),
        json!({
            "videoWindows": { "totalFrames": 482 }
        }),
    );
    let old_mlx = worker("mlx", &["gpu", "video_generate"]);
    let new_mlx = worker("mlx", platform_worker_capabilities("mlx"));
    let new_cuda = worker("0", platform_worker_capabilities("candle"));
    assert_eq!(required_capability(&continuous), "video_windows");
    assert_eq!(
        ClaimRoutingFacts::from_job(&continuous).required_capability,
        "video_windows"
    );
    assert!(worker_supports_job(&old_mlx, &ordinary));
    assert!(!worker_supports_job(&old_mlx, &continuous));
    assert!(worker_supports_job(&new_mlx, &continuous));
    assert!(worker_supports_job(&new_cuda, &continuous));
    continuous.payload.get_mut("advanced").unwrap()["veda"] = json!({"enabled": true});
    assert!(worker_supports_job(&new_mlx, &continuous));
    assert!(!worker_supports_job(&new_cuda, &continuous));
}

#[test]
fn native_h3_takes_require_continuity_capability_without_affecting_legacy_video() {
    let ordinary_capture = job(
        JobType::VideoGenerate,
        json!({"model":"minimax_h3","mode":"text_to_video","prompt":"Walk through a doorway."}),
    );
    let ordinary_extend = job(
        JobType::VideoExtend,
        json!({"model":"minimax_h3","mode":"extend_clip","sourceClipAssetId":"take"}),
    );
    let mut capture = ordinary_capture.clone();
    capture.payload.insert(
        "advanced".into(),
        json!({"h3Continuity":{"captureTailFrames":22}}),
    );
    let mut linked = ordinary_extend.clone();
    linked.payload.insert(
        "advanced".into(),
        json!({"h3Continuity":{"captureTailFrames":22,"overlapFrames":22}}),
    );

    for (gpu_id, backend) in [("mlx", "mlx"), ("0", "candle")] {
        // Even a worker that already advertises continuous H3 windows cannot
        // claim a latent capture or linked Extend without the current contract.
        let capabilities = [
            "gpu",
            backend,
            "video_generate",
            "video_extend",
            "video_windows",
        ];
        let old = worker(gpu_id, &capabilities);
        let current = worker(gpu_id, platform_worker_capabilities(backend));
        for job in [&ordinary_capture, &ordinary_extend] {
            assert!(
                worker_supports_job(&old, job),
                "{backend}: {}",
                job.job_type.as_str()
            );
            assert!(worker_supports_job(&current, job));
        }
        for job in [&capture, &linked] {
            assert_eq!(required_capability(job), "h3_continuity");
            let facts = ClaimRoutingFacts::from_job(job);
            assert_eq!(facts.required_capability, "h3_continuity");
            assert!(!worker_supports_job(&old, job));
            assert!(!worker_supports_claim_routing_facts(&old, &facts));
            assert!(
                worker_supports_job(&current, job),
                "{backend}: {}",
                job.job_type.as_str()
            );
            assert!(worker_supports_claim_routing_facts(&current, &facts));
        }
    }
}

#[test]
fn native_ltx_workflows_require_their_current_worker_capabilities() {
    let linked = job(
        JobType::VideoExtend,
        json!({
            "model":"ltx_2_3", "mode":"extend_clip", "duration":65.0 / 24.0, "fps":24,
            "sourceClipAssetId":"take", "advanced":{"ltxContinuity":{}}
        }),
    );
    let continuous = job(
        JobType::VideoGenerate,
        json!({
            "model":"ltx_2_3", "mode":"text_to_video", "advanced":{"videoWindows":{"totalFrames":1027}}
        }),
    );
    assert_eq!(required_capability(&linked), "ltx_continuity");
    assert_eq!(required_capability(&continuous), "ltx_video_windows");
    let mut extra_guide = linked.clone();
    extra_guide
        .payload
        .insert("sourceClipAssetIds".to_owned(), json!(["guide"]));
    let mut decoded = linked.clone();
    decoded.payload.remove("advanced");
    let mut guided_with_adapter = extra_guide.clone();
    guided_with_adapter
        .payload
        .insert("loras".into(), json!([{ "conditioningRole": "ic_lora" }]));
    let mut decoded_with_adapter = decoded.clone();
    decoded_with_adapter
        .payload
        .insert("loras".into(), json!([{ "conditioningRole": "ic_lora" }]));

    for (gpu_id, backend) in [("mlx", "mlx"), ("0", "candle")] {
        let capabilities = [
            "gpu",
            backend,
            "video_generate",
            "video_extend",
            "video_windows",
        ];
        let old = worker(gpu_id, &capabilities);
        let current = worker(gpu_id, platform_worker_capabilities(backend));
        assert!(!worker_supports_job(&old, &linked), "{backend}");
        assert!(!worker_supports_job(&old, &continuous), "{backend}");
        assert!(worker_supports_job(&current, &linked), "{backend}");
        assert!(worker_supports_job(&current, &continuous), "{backend}");
        assert!(!worker_supports_job(&current, &extra_guide), "{backend}");
        assert!(
            worker_supports_job(&current, &guided_with_adapter),
            "{backend}"
        );
        assert!(!worker_supports_job(&current, &decoded), "{backend}");
        assert!(
            worker_supports_job(&current, &decoded_with_adapter),
            "{backend}"
        );
    }
}

#[test]
fn vector_mode_selects_native_worker_capability_and_requires_acceleration() {
    let image = job(
        JobType::VectorGenerate,
        json!({
            "model": "starvector_1b", "mode": "image_to_svg", "sourceAssetId": "source"
        }),
    );
    let text = job(
        JobType::VectorGenerate,
        json!({
            "model": "starvector_1b", "mode": "text_to_svg", "prompt": "a logo"
        }),
    );
    assert_eq!(required_capability(&image), "vector_image_to_svg");
    assert_eq!(required_capability(&text), "vector_text_to_svg");
    assert!(job_requires_gpu(&JobType::VectorGenerate));
    assert!(!worker_supports_job(
        &worker("cpu", &["vector_image_to_svg"]),
        &image
    ));
    assert!(worker_supports_job(
        &worker("cuda", &["gpu", "vector_image_to_svg"]),
        &image
    ));
    assert!(!worker_supports_job(
        &worker("cuda", &["gpu", "vector_image_to_svg"]),
        &text
    ));
}

#[test]
fn utility_jobs_use_their_actual_job_type_and_native_claim() {
    let detail = job(
        JobType::ImageDetail,
        json!({
            "model": "sdxl", "engine": "controlnet-tile", "sourceAssetId": "source"
        }),
    );
    assert!(crate::jobs_store::image_detail_native_eligible(&detail));
    assert_eq!(required_capability(&detail), "image_detail");
    for backend in ["mlx", "candle"] {
        assert!(
            worker_supports_job(&worker(backend, &["gpu", "image_detail"]), &detail),
            "{backend} detail"
        );
    }
    let vision = job(
        JobType::PromptRefine,
        json!({
            "model": "vision_caption_qwen3vl_8b", "task": "image_caption",
            "imagePath": "probe"
        }),
    );
    assert_eq!(required_capability(&vision), "prompt_refine");
    for backend in ["mlx", "candle"] {
        assert!(
            worker_supports_job(&worker(backend, &["prompt_refine"]), &vision),
            "{backend} caption"
        );
    }
    let film = job(
        JobType::PromptRefine,
        json!({
            "prompt": "a shot", "task": "film_plan", "workflow": "video",
            "model": crate::film_workspace::NATIVE_FILM_PLANNER_REPO,
            "modelId": "minimax_h3", "thinkingMode": "disabled"
        }),
    );
    assert_eq!(required_capability(&film), "prompt_refine");
    for backend in ["mlx", "candle"] {
        assert!(
            worker_supports_job(&worker(backend, &["prompt_refine"]), &film),
            "{backend} film planner"
        );
    }
    let training = job(
        JobType::TrainingCaption,
        json!({"captioner": "vision_caption_qwen3vl_8b"}),
    );
    assert!(!crate::jobs_store::caption_job_is_mlx_eligible(&training));
}

#[test]
fn derived_audio_tiers_require_audio_capability() {
    let derived = job(
        JobType::ModelDownload,
        json!({
            "modelId": "yue2", "localDerivation": {
                "fromVariant": "bf16", "conversion": "yue2-ggml-tier-v1"
            }
        }),
    );
    assert_eq!(required_capability(&derived), "audio_generate");
    assert!(!worker_supports_job(
        &worker("cpu", &["cpu", "model_download"]),
        &derived
    ));
    assert!(worker_supports_job(
        &worker("cuda", &["gpu", "audio_generate"]),
        &derived
    ));
}

#[test]
fn gpu_backed_jobs_reject_cpu_claims_while_plain_download_remains_utility_work() {
    for job_type in [
        JobType::ImageGenerate,
        JobType::ImageEdit,
        JobType::ImageDetail,
        JobType::VectorGenerate,
        JobType::VideoGenerate,
        JobType::VideoExtend,
        JobType::VideoBridge,
        JobType::VideoUpscale,
        JobType::PersonReplace,
        JobType::LoraTrain,
        JobType::ControlTraining,
        JobType::TrainingCaption,
        JobType::DatasetAnalysis,
        JobType::CatalogAnalysis,
        JobType::DatasetUpscale,
        JobType::DatasetFaceAnalysis,
        JobType::DatasetSubjectMask,
        JobType::FaceLikenessCompare,
    ] {
        assert!(job_requires_gpu(&job_type), "{}", job_type.as_str());
        let request = job(job_type.clone(), json!({}));
        assert!(
            !worker_supports_job(&worker("cpu", &["cpu", job_type.as_str()]), &request),
            "{}",
            job_type.as_str()
        );
    }
    assert!(!job_requires_gpu(&JobType::ModelDownload));
    let download = job(JobType::ModelDownload, json!({"modelId": "yue2"}));
    assert!(worker_supports_job(
        &worker("cpu", &["cpu", "model_download"]),
        &download
    ));
}

#[test]
fn native_only_training_policy_refuses_generic_workers_without_stranding_targets() {
    use crate::jobs_store::routing::catalog::{
        CANDLE_ROUTED_TRAINING_KERNELS, MLX_ONLY_TRAINING_KERNELS, MLX_ROUTED_TRAINING_KERNELS,
    };

    let generic = worker("cuda:0", &["gpu", "lora_train", "lora_train_execute"]);
    let targets = crate::training::builtin_training_targets();
    for kernel in MLX_ONLY_TRAINING_KERNELS {
        assert!(
            MLX_ROUTED_TRAINING_KERNELS.contains(*kernel)
                || CANDLE_ROUTED_TRAINING_KERNELS.contains(*kernel),
            "native-only {kernel} must have a native serving lane"
        );
        let matching: Vec<_> = targets
            .targets
            .iter()
            .filter(|target| target.kernel == *kernel)
            .collect();
        assert!(!matching.is_empty(), "{kernel} must have a shipped target");
        for target in matching {
            let job_type = if *kernel == "krea_control" {
                JobType::ControlTraining
            } else {
                JobType::LoraTrain
            };
            let request = job(
                job_type,
                json!({
                    "dryRun": false,
                    "plan": {"target": {
                        "targetId": target.id, "kernel": target.kernel,
                        "baseModel": target.base_model
                    }, "config": {"advanced": {"networkType": "lora"}}}
                }),
            );
            assert!(crate::jobs_store::training_kernel_is_mlx_only(&request));
            assert!(
                !worker_supports_job(&generic, &request),
                "generic worker claimed {kernel}"
            );
        }
    }
}
