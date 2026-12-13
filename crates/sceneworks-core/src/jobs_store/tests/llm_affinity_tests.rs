use super::*;
use crate::contracts::WorkerUtilizationSnapshot;
use crate::dataset_batch_describe::QWEN4_35B_A3B_DESCRIBER;

fn payload(tier: &str) -> Map<String, Value> {
    serde_json::json!({"model": QWEN4_35B_A3B_DESCRIBER.repo, "variant": tier, "datasetId": "ds"})
        .as_object()
        .unwrap()
        .clone()
}

fn register(store: &JobsStore, gpu: &str, tier: Option<&str>, free: u64, load: f64) {
    store
        .register_worker_with_platform(
            RegisterWorker {
                worker_id: format!("gpu-{gpu}"),
                gpu_id: gpu.into(),
                gpu_name: None,
                capabilities: vec![
                    WorkerCapability::Gpu,
                    WorkerCapability::PromptRefine,
                    WorkerCapability::Unknown("candle".into()),
                ],
                loaded_models: tier.map_or_else(Vec::new, |tier| {
                    llm_model_affinity_keys(&JobType::DatasetBatchDescribe, &payload(tier))
                }),
                utilization: Some(WorkerUtilizationSnapshot {
                    memory_total_mb: Some(98_000),
                    memory_used_mb: Some(98_000 - free),
                    memory_free_mb: Some(free),
                    gpu_load_percent: Some(load),
                }),
            },
            Some("windows"),
        )
        .unwrap();
}

fn enqueue(store: &JobsStore, tier: &str, gpu: &str) -> JobSnapshot {
    enqueue_bound(
        store,
        JobType::DatasetBatchDescribe,
        payload(tier),
        (
            QWEN4_35B_A3B_DESCRIBER.repo,
            QWEN4_35B_A3B_DESCRIBER.model_id,
        ),
        tier,
        gpu,
    )
}

/// Queue a job with the portable model binding a claim requires.
pub(super) fn enqueue_bound(
    store: &JobsStore,
    job_type: JobType,
    payload: Map<String, Value>,
    (repo, model_id): (&str, &str),
    tier: &str,
    gpu: &str,
) -> JobSnapshot {
    use crate::model_artifacts::portable_binding::{
        canonical_authored_options_sha256, PortableArtifactFile, PortableArtifactMember,
        PortableJobBinding, PortableModelBinding, PortableRouteBinding, PortableSourceIdentity,
    };
    let authored = Value::Object(payload.clone());
    let member = PortableArtifactMember {
        role: crate::model_artifacts::ArtifactMemberRole::Primary,
        component_id: None,
        source: PortableSourceIdentity::Revision {
            identity: crate::model_artifacts::ArtifactIdentity::pinned(repo, "1".repeat(40), tier)
                .unwrap(),
        },
        tier: Some(tier.into()),
        files: vec![PortableArtifactFile {
            relative_path: "weights.safetensors".into(),
            size_bytes: 1,
            sha256: format!("sha256:{}", "a".repeat(64)),
        }],
    };
    let model = PortableModelBinding::new(
        "modelManifestEntries/0",
        model_id,
        "candle",
        tier,
        Some(tier.into()),
        canonical_authored_options_sha256(&authored).unwrap(),
        vec![member],
    )
    .unwrap();
    let route = PortableRouteBinding::new("candle", "windows", vec![model]).unwrap();
    let binding = serde_json::to_value(
        PortableJobBinding::new(
            authored,
            std::collections::BTreeMap::from([(route.key(), route)]),
        )
        .unwrap(),
    )
    .unwrap();
    store
        .create_job_with_portable_binding(
            CreateJob {
                job_type,
                project_id: None,
                project_name: None,
                payload,
                requested_gpu: gpu.into(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status: None,
                memory_warning: None,
            },
            None,
            None,
            Some(&binding),
        )
        .unwrap()
}

pub(super) fn claim(store: &JobsStore, worker: &str) -> Option<JobSnapshot> {
    store
        .claim_next_job_routed_with_portable_binding(
            worker,
            false,
            crate::model_artifacts::portable_binding::PORTABLE_MODEL_BINDING_VERSION,
            Some("candle"),
            Some("windows"),
        )
        .unwrap()
        .0
}

#[test]
fn warm_llm_claim_reuses_the_occupied_gpu_before_loading_a_second_copy() {
    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    register(&store, "0", Some("bf16"), 22_000, 0.0);
    register(&store, "1", None, 96_000, 0.0);
    let job = enqueue(&store, "bf16", "auto");
    assert!(claim(&store, "gpu-1").is_none());
    assert_eq!(claim(&store, "gpu-0").unwrap().id, job.id);
}

#[test]
fn two_resident_llms_allow_the_next_job_without_deferring_to_each_other() {
    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    register(&store, "0", Some("bf16"), 22_000, 0.0);
    register(&store, "1", Some("bf16"), 22_000, 0.0);
    let job = enqueue(&store, "bf16", "auto");
    assert_eq!(claim(&store, "gpu-0").unwrap().id, job.id);
    assert!(claim(&store, "gpu-1").is_none());
}

#[test]
fn warm_llm_affinity_distinguishes_tiers_and_respects_explicit_gpu() {
    for requested_gpu in ["auto", "1"] {
        let temp = tempfile::tempdir().unwrap();
        let store = JobsStore::new(temp.path().join("jobs.db"));
        store.initialize().unwrap();
        register(&store, "0", Some("bf16"), 22_000, 0.0);
        register(&store, "1", Some("q4"), 70_000, 0.0);
        let job = enqueue(&store, "bf16", requested_gpu);
        let preferred = if requested_gpu == "auto" {
            "gpu-0"
        } else {
            "gpu-1"
        };
        let other = if preferred == "gpu-0" {
            "gpu-1"
        } else {
            "gpu-0"
        };
        assert!(claim(&store, other).is_none());
        assert_eq!(claim(&store, preferred).unwrap().id, job.id);
    }
}

#[test]
fn warm_llm_affinity_yields_when_gpu_is_loaded_or_residency_is_cleared() {
    for (warm_tier, load) in [(Some("bf16"), 99.0), (None, 0.0)] {
        let temp = tempfile::tempdir().unwrap();
        let store = JobsStore::new(temp.path().join("jobs.db"));
        store.initialize().unwrap();
        register(&store, "0", warm_tier, 22_000, load);
        register(&store, "1", None, 96_000, 0.0);
        let job = enqueue(&store, "bf16", "auto");
        assert!(claim(&store, "gpu-0").is_none());
        assert_eq!(claim(&store, "gpu-1").unwrap().id, job.id);
    }
}

#[test]
fn warm_llm_keys_agree_across_describe_features_without_crossing_tiers() {
    let keys = llm_model_affinity_keys(&JobType::DatasetBatchDescribe, &payload("bf16"));
    assert_eq!(
        keys,
        llm_model_affinity_keys(&JobType::PromptRefine, &payload("bf16"))
    );
    assert_ne!(
        keys,
        llm_model_affinity_keys(&JobType::DatasetBatchDescribe, &payload("q4"))
    );
    assert!(llm_model_affinity_keys(&JobType::ImageGenerate, &payload("bf16")).is_empty());
    let mut measure = payload("bf16");
    measure.insert("measureOnly".into(), Value::Bool(true));
    assert!(llm_model_affinity_keys(&JobType::DatasetBatchDescribe, &measure).is_empty());
}

#[test]
fn warm_llm_routing_projection_is_refreshed_for_already_queued_jobs() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("jobs.db");
    let store = JobsStore::new(path.clone());
    store.initialize().unwrap();
    let job = enqueue(&store, "bf16", "auto");
    let db = Connection::open(path).unwrap();
    db.execute(
        "update jobs set claim_facts_version = 6, claim_model_key_1 = ?1 where id = ?2",
        params![QWEN4_35B_A3B_DESCRIBER.repo, job.id],
    )
    .unwrap();
    store.initialize().unwrap();
    let key: String = db
        .query_row(
            "select claim_model_key_1 from jobs where id = ?1",
            params![job.id],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(
        vec![key],
        llm_model_affinity_keys(&JobType::DatasetBatchDescribe, &payload("bf16"))
    );
}
