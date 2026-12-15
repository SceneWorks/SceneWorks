use super::llm_affinity_tests::{claim, enqueue_bound};
use super::*;
use crate::contracts::WorkerUtilizationSnapshot;

const H3_Q8: &str = "minimax_h3_image:q8";

fn edit(quantize: i64, prompt: &str, lora_weight: f64) -> Map<String, Value> {
    serde_json::json!({
        "model": "minimax_h3_image",
        "mode": "edit_image",
        "prompt": prompt,
        "width": 2048,
        "height": 2048,
        "referenceAssetIds": ["reference"],
        "loras": [{"id": "style", "weight": lora_weight}],
        "advanced": {"mlxQuantize": quantize},
    })
    .as_object()
    .unwrap()
    .clone()
}

fn register(store: &JobsStore, gpu: &str, resident: Option<&str>, free: u64, load: f64) {
    store
        .register_worker_with_platform(
            RegisterWorker {
                worker_id: format!("gpu-{gpu}"),
                gpu_id: gpu.into(),
                gpu_name: None,
                capabilities: vec![
                    WorkerCapability::Gpu,
                    WorkerCapability::ImageGenerate,
                    WorkerCapability::ImageEdit,
                    WorkerCapability::Unknown("candle".into()),
                ],
                loaded_models: resident.map(str::to_owned).into_iter().collect(),
                utilization: Some(WorkerUtilizationSnapshot {
                    memory_total_mb: Some(97_887),
                    memory_used_mb: Some(97_887 - free),
                    memory_free_mb: Some(free),
                    gpu_load_percent: Some(load),
                }),
            },
            Some("windows"),
        )
        .unwrap();
}

fn enqueue(store: &JobsStore, payload: Map<String, Value>, gpu: &str) -> JobSnapshot {
    enqueue_bound(
        store,
        JobType::ImageEdit,
        payload,
        ("SceneWorks/minimax-h3-image", "minimax_h3_image"),
        "q8",
        gpu,
    )
}

fn with_store(check: impl FnOnce(&JobsStore)) {
    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    check(&store);
}

/// The reported failure: GPU 0 was idle with the model loaded, and the next prompt went to the empty
/// GPU 1 because it had more free memory.
#[test]
fn the_next_prompt_returns_to_the_idle_gpu_that_holds_the_model() {
    with_store(|store| {
        register(store, "0", Some(H3_Q8), 45_000, 0.0);
        register(store, "1", None, 95_000, 0.0);
        let job = enqueue(store, edit(8, "another prompt", 0.6), "auto");
        assert!(claim(store, "gpu-1").is_none());
        assert_eq!(claim(store, "gpu-0").unwrap().id, job.id);
        // The warm GPU is busy now, so the next job runs on the other one instead of waiting.
        let next = enqueue(store, edit(8, "a third prompt", 0.6), "auto");
        assert_eq!(claim(store, "gpu-1").unwrap().id, next.id);
    });
}

#[test]
fn another_tier_a_loaded_gpu_and_an_explicit_gpu_do_not_wait_for_the_warm_gpu() {
    for (resident, load, requested) in [
        (Some("minimax_h3_image:q4"), 0.0, "auto"),
        (Some(H3_Q8), 99.0, "auto"),
        (Some(H3_Q8), 0.0, "1"),
        (None, 0.0, "auto"),
    ] {
        with_store(|store| {
            register(store, "0", resident, 45_000, load);
            register(store, "1", None, 95_000, 0.0);
            let job = enqueue(store, edit(8, "prompt", 1.0), requested);
            assert!(claim(store, "gpu-0").is_none(), "{resident:?} {load}");
            assert_eq!(claim(store, "gpu-1").unwrap().id, job.id);
        });
    }
}

#[test]
fn two_warm_gpus_do_not_defer_to_each_other() {
    with_store(|store| {
        register(store, "0", Some(H3_Q8), 45_000, 0.0);
        register(store, "1", Some(H3_Q8), 45_000, 0.0);
        let job = enqueue(store, edit(8, "prompt", 1.0), "auto");
        assert_eq!(claim(store, "gpu-1").unwrap().id, job.id);
    });
}

#[test]
fn the_key_names_the_model_and_tier_and_nothing_a_prompt_or_lora_changes() {
    let key = |job_type: &JobType, payload: Value| {
        generator_affinity_key(job_type, payload.as_object().unwrap())
    };
    let first = generator_affinity_key(&JobType::ImageEdit, &edit(8, "one", 0.7));
    assert_eq!(first.as_deref(), Some(H3_Q8));
    assert_eq!(
        first,
        generator_affinity_key(&JobType::ImageEdit, &edit(8, "two", 0.6))
    );
    assert_ne!(
        first,
        generator_affinity_key(&JobType::ImageEdit, &edit(4, "one", 0.7))
    );
    assert_eq!(
        key(
            &JobType::VideoGenerate,
            serde_json::json!({"model": "wan_2_2"})
        )
        .as_deref(),
        Some("wan_2_2:default")
    );
    assert_eq!(
        key(
            &JobType::ImageUpscale,
            serde_json::json!({"model": "seedvr2"})
        ),
        None
    );
    // The worker inventory is public, so a local path is never published.
    assert_eq!(
        key(
            &JobType::ImageGenerate,
            serde_json::json!({"model": "C:\\models\\mine"})
        ),
        None
    );
}
