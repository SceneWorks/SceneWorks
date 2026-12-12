use super::*;
use serde_json::json;

fn object(value: Value) -> Map<String, Value> {
    value.as_object().expect("object fixture").clone()
}

fn worker(gpu_id: &str, capabilities: &[&str], loaded_models: &[&str]) -> WorkerSnapshot {
    serde_json::from_value(json!({
        "id": format!("worker-{gpu_id}"),
        "gpuId": gpu_id,
        "status": "idle",
        "capabilities": capabilities,
        "loadedModels": loaded_models,
        "registeredAt": "2026-08-26T00:00:00Z",
        "lastSeenAt": "2026-08-26T00:00:00Z"
    }))
    .expect("valid worker")
}

fn create_job(store: &JobsStore, job_type: JobType, payload: Value) -> JobSnapshot {
    store
        .create_job(CreateJob {
            job_type,
            project_id: None,
            project_name: None,
            payload: object(payload),
            requested_gpu: "auto".to_owned(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .expect("routing corpus job creates")
}

#[test]
fn retired_job_is_failed_on_restart_and_its_payload_is_preserved() {
    let directory = tempfile::tempdir().unwrap();
    let store = JobsStore::new(directory.path().join("jobs.db"));
    store.initialize().unwrap();
    let old = create_job(
        &store,
        JobType::ImageGenerate,
        json!({"model":"my_old_checkpoint","prompt":"old prompt","modelManifestEntry":{"family":"mage-flow"}}),
    );
    let current = create_job(
        &store,
        JobType::ImageGenerate,
        json!({"model":"z_image_turbo","prompt":"current prompt"}),
    );
    store.initialize().unwrap();
    let job = store.get_job(&old.id).unwrap();
    assert_eq!(job.status, JobStatus::Failed);
    assert_eq!(job.payload, old.payload);
    assert!(job
        .error
        .as_deref()
        .unwrap()
        .contains("Choose a supported model"));
    assert_eq!(
        store.get_job(&current.id).unwrap().status,
        JobStatus::Queued
    );
}

#[test]
fn removing_worker_upscale_capability_revokes_the_live_claim() {
    let directory = tempfile::tempdir().unwrap();
    let store = JobsStore::new(directory.path().join("jobs.db"));
    store.initialize().unwrap();
    let job = create_job(
        &store,
        JobType::ImageUpscale,
        json!({ "sourceAssetId": "probe", "engine": "real-esrgan" }),
    );
    let capable = worker("mlx", &["gpu", "image_upscale"], &[]);
    let missing = worker("mlx", &["gpu"], &[]);
    let facts = ClaimRoutingFacts::from_job(&job);
    assert!(worker_supports_job(&capable, &job));
    assert!(worker_supports_claim_routing_facts(&capable, &facts));
    assert!(!worker_supports_job(&missing, &job));
    assert!(!worker_supports_claim_routing_facts(&missing, &facts));
}

#[test]
fn persisted_claim_projection_matches_full_worker_policy_for_routing_corpus() {
    let directory = tempfile::tempdir().expect("temp directory");
    let db_path = directory.path().join("jobs.db");
    let store = JobsStore::new(&db_path);
    store.initialize().expect("store initializes");

    // Representative cells from the existing routing corpus: compatible and
    // incompatible image model/mode/tier/adapter shapes plus video, training,
    // preview capability, and native upscaling.
    let jobs = vec![
        create_job(
            &store,
            JobType::ImageGenerate,
            json!({ "model": "z_image_turbo", "prompt": "base" }),
        ),
        create_job(
            &store,
            JobType::ImageGenerate,
            json!({ "model": "pulid_flux_dev", "prompt": "unsupported model" }),
        ),
        create_job(
            &store,
            JobType::ImageGenerate,
            json!({ "model": "flux2_dev", "mode": "style_variations", "prompt": "mode" }),
        ),
        create_job(
            &store,
            JobType::ImageGenerate,
            json!({ "model": "flux_schnell", "advanced": { "mlxQuantize": 6 } }),
        ),
        create_job(
            &store,
            JobType::ImageGenerate,
            json!({ "model": "boogu_image", "loras": [{ "id": "style" }] }),
        ),
        create_job(
            &store,
            JobType::VideoGenerate,
            json!({ "model": "ltx_2_3", "mode": "text_to_video", "prompt": "clip" }),
        ),
        create_job(
            &store,
            JobType::LoraTrain,
            json!({ "dryRun": false, "plan": { "kernel": "krea_lora" } }),
        ),
        create_job(&store, JobType::PersonDetect, json!({ "preview": true })),
        create_job(
            &store,
            JobType::ImageUpscale,
            json!({ "engine": "seedvr2", "model": "seedvr2" }),
        ),
        // SW-7102: the persisted NVFP4 requirement of a frozen prompt expansion.
        create_job(
            &store,
            JobType::PromptRefine,
            json!({ "task": "minimax_h3_image_expand", "prompt": "p", "peTier": "nvfp4" }),
        ),
    ];
    let workers = [
        worker(
            "mlx",
            &[
                "gpu",
                "image_generate",
                "video_generate",
                "lora_train",
                "lora_train_execute",
                "person_detect_preview",
                "image_upscale",
            ],
            &["z_image_turbo"],
        ),
        worker(
            "0",
            &[
                "gpu",
                "image_generate",
                "video_generate",
                "lora_train",
                "lora_train_execute",
                "person_detect_preview",
                "image_upscale",
                "candle",
                "prompt_refine",
                "nvfp4",
            ],
            &["ltx_2_3"],
        ),
        worker(
            "gpu-generic",
            &[
                "gpu",
                "image_generate",
                "video_generate",
                "lora_train",
                "lora_train_execute",
                "person_detect_preview",
                "image_upscale",
            ],
            &[],
        ),
    ];

    let connection = Connection::open(&db_path).expect("db opens");
    for job in jobs {
        let candidate = connection
            .query_row(
                "select id, type, queue_rank, requested_gpu,
                        claim_mlx_eligible, claim_candle_eligible,
                        claim_candle_pose_reject, claim_training_mlx_only,
                        claim_seedvr2_upscale, claim_required_capability,
                        claim_real_training, claim_requires_nvfp4, claim_model_key_1,
                        claim_model_key_2, claim_model_key_3, claim_model_key_4
                   from jobs where id = ?1",
                params![job.id],
                row_to_claim_candidate,
            )
            .expect("persisted candidate reads");
        assert_eq!(
            candidate.facts,
            ClaimRoutingFacts::from_job(&job),
            "persisted facts must round-trip the routing corpus for {}",
            job.id
        );
        for worker in &workers {
            assert_eq!(
                worker_supports_claim_routing_facts(worker, &candidate.facts),
                worker_supports_job(worker, &job),
                "facts/full policy parity for job {} on worker {}",
                job.id,
                worker.id
            );
        }
    }
}

/// The tier-aware policy changes persisted facts, not just new request routing. A pre-S8 FP8R
/// job must not retain its generic image_generate requirement and be handed to a pre-Ada worker
/// after upgrading; startup migrates its required marker and eligible lane facts.
#[test]
fn startup_reprojects_pre_flux3_tier_claim_facts() {
    let directory = tempfile::tempdir().unwrap();
    let db_path = directory.path().join("jobs.db");
    let store = JobsStore::new(&db_path);
    store.initialize().unwrap();
    let job = create_job(
        &store,
        JobType::ImageGenerate,
        json!({
            "model": "flux3_klein", "prompt": "a lighthouse", "mode": "text_to_image",
            "advanced": {"quantTier": "fp8r"}
        }),
    );
    let connection = Connection::open(&db_path).unwrap();
    connection
        .execute(
            "update jobs set claim_facts_version = 2, claim_required_capability = 'image_generate',
         claim_mlx_eligible = 1, claim_candle_eligible = 0 where id = ?1",
            params![job.id],
        )
        .unwrap();
    store.initialize().unwrap();
    let (version, capability, mlx, candle): (i64, String, bool, bool) = connection
        .query_row(
            "select claim_facts_version, claim_required_capability, claim_mlx_eligible,
         claim_candle_eligible from jobs where id = ?1",
            params![job.id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .unwrap();
    assert_eq!(version, CLAIM_ROUTING_FACTS_VERSION);
    assert!(
        version > 2,
        "the version bump is what migrates persisted pre-tier facts"
    );
    assert_eq!(capability, "fp8r");
    assert!(!mlx && candle);
}

/// SW-7083: the dataset batch describe job's capability follows its model. A JoyCaption job needs
/// the worker that links the JoyCaption captioner (`training_caption`); the Vision Captioner job
/// (absent model included) needs `prompt_refine`. The persisted claim header agrees.
#[test]
fn batch_describe_routes_by_the_capability_of_its_model() {
    use crate::dataset_batch_describe::{
        JOYCAPTION_REPO, QWEN38_27B_DESCRIBER_REPO, VISION_CAPTIONER_REPO,
    };
    let directory = tempfile::tempdir().expect("temp directory");
    let db_path = directory.path().join("jobs.db");
    let store = JobsStore::new(&db_path);
    store.initialize().expect("store initializes");
    let refiner = worker("mlx", &["prompt_refine"], &[]);
    let captioner = worker("mlx", &["training_caption"], &[]);
    let connection = Connection::open(&db_path).expect("db opens");
    for (model, capability, served_by_refiner) in [
        (Some(VISION_CAPTIONER_REPO), "prompt_refine", true),
        (None, "prompt_refine", true),
        // SW-7119: the Qwen3.8 27B describer runs on the Vision Captioner's TextLlm path.
        (Some(QWEN38_27B_DESCRIBER_REPO), "prompt_refine", true),
        (Some(JOYCAPTION_REPO), "training_caption", false),
    ] {
        let mut payload = json!({ "datasetId": "ds-1" });
        if let Some(model) = model {
            payload["model"] = json!(model);
        }
        let job = create_job(&store, JobType::DatasetBatchDescribe, payload);
        assert_eq!(required_capability(&job), capability, "{model:?}");
        let persisted: String = connection
            .query_row(
                "select claim_required_capability from jobs where id = ?1",
                params![job.id],
                |row| row.get(0),
            )
            .expect("persisted capability reads");
        assert_eq!(persisted, capability, "{model:?}");
        assert_eq!(
            worker_supports_job(&refiner, &job),
            served_by_refiner,
            "{model:?}"
        );
        assert_eq!(
            worker_supports_job(&captioner, &job),
            !served_by_refiner,
            "{model:?}"
        );
    }
}
