use super::*;
use crate::model_artifacts::portable_binding::{
    canonical_authored_options_sha256, PortableArtifactFile, PortableArtifactMember,
    PortableJobBinding, PortableModelBinding, PortableRouteBinding, PortableSourceClaim,
    PortableSourceIdentity, PortableSourceProvenance, PORTABLE_MODEL_BINDING_VERSION,
};
use serde_json::json;
use std::collections::BTreeMap;

fn request() -> CreateJob {
    CreateJob {
        job_type: JobType::ModelDownload,
        project_id: None,
        project_name: None,
        payload: json!({"model":"example", "repo":"fixture/model", "files":["weights"]})
            .as_object()
            .unwrap()
            .clone(),
        requested_gpu: "auto".into(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    }
}

#[test]
fn durable_child_enqueue_reuses_identity_but_rejects_changed_operation_or_authority() {
    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.sqlite"));
    store.initialize().unwrap();
    let frozen = binding();
    let download = json!({"trusted":"catalog-selection"});
    let first = store
        .create_job_with_portable_binding_once(
            request(),
            None,
            Some(&download),
            Some(&frozen),
            Some("durable-child"),
            false,
        )
        .unwrap();
    store.cancel_job(&first.id).unwrap();
    let repeated = store
        .create_job_with_portable_binding_once(
            request(),
            None,
            Some(&download),
            Some(&frozen),
            Some("durable-child"),
            false,
        )
        .unwrap();
    assert_eq!(first.id, repeated.id);
    assert_eq!(
        repeated.status,
        JobStatus::Canceled,
        "recovery cannot revive canceled children"
    );
    let mut changed = request();
    changed.payload.insert("repo".into(), json!("other/source"));
    assert!(store
        .create_job_with_portable_binding_once(
            changed,
            None,
            Some(&download),
            Some(&frozen),
            Some("durable-child"),
            false,
        )
        .is_err());
    assert!(store
        .create_job_with_portable_binding_once(
            request(),
            None,
            None,
            Some(&frozen),
            Some("durable-child"),
            false,
        )
        .is_err());
    assert_eq!(store.download_binding(&first.id).unwrap(), Some(download));
    assert_eq!(
        store.portable_model_binding(&first.id).unwrap(),
        Some(frozen)
    );
}

pub(super) fn binding() -> Value {
    let platform = std::env::consts::OS;
    let authored = json!({"model":"example"});
    let digest = canonical_authored_options_sha256(&authored).unwrap();
    let member = PortableArtifactMember {
        role: crate::model_artifacts::ArtifactMemberRole::Primary,
        component_id: None,
        source: PortableSourceIdentity::Revision {
            identity: crate::model_artifacts::ArtifactIdentity::pinned(
                "fixture/model",
                "1".repeat(40),
                "default",
            )
            .unwrap(),
        },
        tier: None,
        files: vec![PortableArtifactFile {
            relative_path: "weights.safetensors".into(),
            size_bytes: 1,
            sha256: format!("sha256:{}", "a".repeat(64)),
        }],
    };
    let model = PortableModelBinding::new(
        "modelManifestEntry",
        "example",
        "cpu",
        "default",
        None,
        digest,
        vec![member],
    )
    .unwrap();
    let route = PortableRouteBinding::new("cpu", platform, vec![model]).unwrap();
    serde_json::to_value(
        PortableJobBinding::new(authored, BTreeMap::from([(route.key(), route)])).unwrap(),
    )
    .unwrap()
}

#[test]
fn private_portable_binding_roundtrips_nested_plan_context_for_claim() {
    use crate::checkpoint_import::{
        CheckpointContainerV1, ImportLayerV1, ImportPlanV1, SourceLocatorV1,
    };
    use crate::model_artifacts::portable_binding::PortableCheckpointPlan;

    let mut plan = ImportPlanV1::new(
        "plan-fixture",
        "example",
        vec![ImportLayerV1 {
            layer_id: "artifact:weights.safetensors".into(),
            role: "model".into(),
            target_path: "weights.safetensors".into(),
            container: CheckpointContainerV1::Safetensors,
            source: SourceLocatorV1::linked("approved-root", "weights.safetensors", "a".repeat(64))
                .unwrap(),
        }],
    )
    .unwrap();
    plan.context
        .insert("declaration".into(), json!({"z":1,"a":2}));
    let portable = PortableCheckpointPlan::from_import_plan(
        &plan,
        Some("artifact:weights.safetensors".into()),
    )
    .unwrap();
    let mut envelope: PortableJobBinding = serde_json::from_value(binding()).unwrap();
    let mut routes = envelope.routes.clone();
    let model = &mut routes.values_mut().next().unwrap().models[0];
    model.members[0].files[0].relative_path = "artifact".into();
    model.members[0].source = PortableSourceIdentity::Digest {
        sha256: format!("sha256:{}", "a".repeat(64)),
    };
    model.checkpoint_plan = Some(portable);
    envelope = PortableJobBinding::new(envelope.authored_options, routes).unwrap();

    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    let mut model_job = request();
    model_job.job_type = JobType::ImageGenerate;
    let job = store
        .create_job_with_portable_binding(
            model_job,
            None,
            None,
            Some(&serde_json::to_value(envelope).unwrap()),
        )
        .unwrap();
    let stored: PortableJobBinding =
        serde_json::from_value(store.portable_model_binding(&job.id).unwrap().unwrap()).unwrap();
    stored.validate().unwrap();
    let model = &stored.routes.values().next().unwrap().models[0];
    let claim = PortableSourceClaim::new(
        crate::model_artifacts::portable_binding::registered_digest_member_claim_id(
            model,
            &model.members[0],
            &Value::Object(request().payload),
        )
        .unwrap(),
        PortableSourceProvenance::OperatorOverride,
        model.members[0].files.clone(),
    )
    .unwrap();
    let connection = store.open_connection().unwrap();
    assert!(candidate_matches_portable_worker_sources(
        &connection,
        &job.id,
        Some(("cpu", std::env::consts::OS)),
        &[claim],
        false,
    )
    .unwrap());
}

#[test]
fn historical_unbound_model_jobs_cannot_reach_versionless_claims() {
    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    let mut image = request();
    image.job_type = JobType::ImageGenerate;
    image.payload = json!({"model":"example", "modelManifestEntry":{"id":"example"}})
        .as_object()
        .unwrap()
        .clone();
    let image = store.create_job(image).unwrap();
    let download = store.create_job(request()).unwrap();
    let mut training = request();
    training.job_type = JobType::LoraTrain;
    training.payload = json!({"model":"example"}).as_object().unwrap().clone();
    let training = store.create_job(training).unwrap();
    // Model-free person previews (`preview: true`) have no model bytes and no SAM3 paths;
    // `unbound_queued_model_jobs` must match `model_free_job` and exclude them so the
    // historical upgrade pass never selects and fails a newly queued preview. Non-preview
    // person jobs still carry model bytes and DO enter the upgrade batch.
    for job_type in [JobType::PersonDetect, JobType::PersonTrack] {
        let mut preview = request();
        preview.job_type = job_type;
        preview.payload = json!({"preview": true, "videoAssetId": "clip-1"})
            .as_object()
            .unwrap()
            .clone();
        store.create_job(preview).unwrap();
    }
    // DLSS 5 runs the user's own program, so it has no model bytes either.
    let mut dlss5 = request();
    dlss5.job_type = JobType::ImageDlss5;
    let dlss5 = store.create_job(dlss5).unwrap();
    let mut person_full = request();
    person_full.job_type = JobType::PersonTrack;
    person_full.payload = json!({"preview": false, "videoAssetId": "clip-1"})
        .as_object()
        .unwrap()
        .clone();
    let person_full = store.create_job(person_full).unwrap();
    // `1` is a JSON number, not the boolean the claim gate's `model_free_job` requires, so these
    // rows are model jobs: the upgrade batch must offer them rather than leave them unclaimable.
    let mut numeric_dry_run = request();
    numeric_dry_run.job_type = JobType::LoraTrain;
    numeric_dry_run.payload = json!({"model":"example", "dryRun": 1})
        .as_object()
        .unwrap()
        .clone();
    let numeric_dry_run = store.create_job(numeric_dry_run).unwrap();
    let mut numeric_preview = request();
    numeric_preview.job_type = JobType::PersonDetect;
    numeric_preview.payload = json!({"preview": 1, "videoAssetId": "clip-1"})
        .as_object()
        .unwrap()
        .clone();
    let numeric_preview = store.create_job(numeric_preview).unwrap();
    let mut boolean_dry_run = request();
    boolean_dry_run.job_type = JobType::LoraTrain;
    boolean_dry_run.payload = json!({"model":"example", "dryRun": true})
        .as_object()
        .unwrap()
        .clone();
    store.create_job(boolean_dry_run).unwrap();
    for (job, model_free) in [
        (&numeric_dry_run, false),
        (&numeric_preview, false),
        (&image, false),
        (&download, true),
        (&dlss5, true),
    ] {
        assert_eq!(
            crate::model_artifacts::portable_binding::model_free_job(&job.job_type, &job.payload),
            model_free
        );
    }

    // Drive the real versionless claim entry point (no portable version, backend or platform),
    // exactly what a claim that omits `portableModelBindingVersion` reaches. The unbound image job
    // is older and FIFO-first, yet only the model-free download may be returned.
    store
        .register_worker(RegisterWorker {
            worker_id: "versionless".into(),
            gpu_id: "gpu-0".into(),
            gpu_name: None,
            capabilities: vec![
                crate::contracts::WorkerCapability::ImageGenerate,
                crate::contracts::WorkerCapability::ModelDownload,
            ],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .unwrap();
    let claimed = store.claim_next_job("versionless").unwrap();
    assert_eq!(claimed.map(|job| job.id), Some(download.id.clone()));
    assert_eq!(store.claim_next_job("versionless").unwrap(), None);
    assert_eq!(
        store.get_job(&image.id).unwrap().status,
        JobStatus::Queued,
        "an unbound historical model job stays queued for the API upgrade"
    );

    let queued = store.unbound_queued_model_jobs(8).unwrap();
    assert_eq!(
        queued.iter().map(|job| &job.id).collect::<Vec<_>>(),
        vec![
            &image.id,
            &training.id,
            &person_full.id,
            &numeric_dry_run.id,
            &numeric_preview.id
        ]
    );
}

#[test]
fn historical_binding_install_is_atomic_and_refuses_a_changed_job() {
    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    let mut request = request();
    request.job_type = JobType::ImageGenerate;
    request.payload = json!({"model":"example", "modelManifestEntry":{"id":"example"}})
        .as_object()
        .unwrap()
        .clone();
    let original = store.create_job(request).unwrap();
    let mut canonical = original.payload.clone();
    canonical.insert("prompt".into(), json!("canonical historical prompt"));
    let frozen = binding();
    assert!(store
        .bind_historical_queued_job(&original, &canonical, &frozen)
        .unwrap());
    assert_eq!(
        store.portable_model_binding(&original.id).unwrap(),
        Some(frozen)
    );
    assert_eq!(store.get_job(&original.id).unwrap().payload, canonical);
    let connection = store.open_connection().unwrap();
    let (payload_revision, facts_revision): (i64, i64) = connection
        .query_row(
            "select payload_revision, claim_payload_revision from jobs where id = ?1",
            [&original.id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(payload_revision, facts_revision);
    assert!(candidate_matches_portable_worker_sources(
        &connection,
        &original.id,
        Some(("cpu", std::env::consts::OS)),
        &[],
        false,
    )
    .unwrap());
    assert!(!candidate_matches_portable_worker_sources(
        &connection,
        &original.id,
        None,
        &[],
        false,
    )
    .unwrap());
    assert!(!store
        .bind_historical_queued_job(&original, &original.payload, &binding())
        .unwrap());
}

#[test]
fn unauthenticated_historical_carrier_fails_before_claim() {
    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    let mut request = request();
    request.job_type = JobType::ImageGenerate;
    request.payload = json!({"model":"example", "modelManifestEntry":{"id":"example"}})
        .as_object()
        .unwrap()
        .clone();
    let original = store.create_job(request).unwrap();
    let failed = store
        .fail_historical_unbound_queued_job(&original, "source bytes changed")
        .unwrap()
        .unwrap();
    assert_eq!(failed.status, JobStatus::Failed);
    assert_eq!(
        failed.error.as_deref(),
        Some("Historical model source could not be verified: source bytes changed")
    );
    assert!(store.unbound_queued_model_jobs(8).unwrap().is_empty());
    assert!(store
        .fail_historical_unbound_queued_job(&original, "source bytes changed")
        .unwrap()
        .is_none());
}

#[test]
fn unavailable_historical_source_rotates_without_starving_a_later_job() {
    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    let mut request = request();
    request.job_type = JobType::ImageGenerate;
    request.payload = json!({"model":"example", "modelManifestEntry":{"id":"example"}})
        .as_object()
        .unwrap()
        .clone();
    let first = store.create_job(request.clone()).unwrap();
    let second = store.create_job(request).unwrap();
    assert_eq!(store.unbound_queued_model_jobs(1).unwrap()[0].id, first.id);
    store.defer_historical_queued_job(&first).unwrap();
    assert_eq!(store.unbound_queued_model_jobs(1).unwrap()[0].id, second.id);
}

#[test]
fn claim_requires_one_worker_with_primary_digest_and_auxiliary_claim() {
    use crate::model_artifacts::portable_binding::{
        portable_closure_sha256, registered_digest_member_claim_id,
    };

    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    let original: PortableJobBinding = serde_json::from_value(binding()).unwrap();
    let mut routes = original.routes.clone();
    let route = routes.values_mut().next().unwrap();
    let model = &mut route.models[0];
    model.members[0].source = PortableSourceIdentity::Digest {
        sha256: portable_closure_sha256(&model.members[0].files).unwrap(),
    };
    let digest_claim = PortableSourceClaim::new(
        registered_digest_member_claim_id(
            model,
            &model.members[0],
            &Value::Object(request().payload),
        )
        .unwrap(),
        PortableSourceProvenance::OperatorOverride,
        model.members[0].files.clone(),
    )
    .unwrap();
    let auxiliary_claim = PortableSourceClaim::new(
        "aux/encoder",
        PortableSourceProvenance::OperatorOverride,
        vec![PortableArtifactFile {
            relative_path: "encoder.safetensors".into(),
            size_bytes: 1,
            sha256: format!("sha256:{}", "b".repeat(64)),
        }],
    )
    .unwrap();
    model.members.push(PortableArtifactMember {
        role: crate::model_artifacts::ArtifactMemberRole::RequiredComponent,
        component_id: Some("encoder".into()),
        source: PortableSourceIdentity::WorkerClaim {
            source_id: auxiliary_claim.source_id.clone(),
            provenance: auxiliary_claim.provenance.clone(),
            closure_sha256: auxiliary_claim.closure_sha256.clone(),
        },
        tier: None,
        files: auxiliary_claim.files.clone(),
    });
    let frozen =
        serde_json::to_value(PortableJobBinding::new(original.authored_options, routes).unwrap())
            .unwrap();
    let mut legacy = request();
    legacy.job_type = JobType::ImageGenerate;
    let job = store.create_job(legacy).unwrap();
    let original = store.get_job(&job.id).unwrap();
    assert!(store
        .bind_historical_queued_job(&original, &original.payload, &frozen)
        .unwrap());
    let connection = store.open_connection().unwrap();
    let route = Some(("cpu", std::env::consts::OS));
    assert!(
        !candidate_matches_portable_worker_sources(&connection, &job.id, route, &[], false,)
            .unwrap()
    );
    assert!(!candidate_matches_portable_worker_sources(
        &connection,
        &job.id,
        route,
        std::slice::from_ref(&digest_claim),
        false,
    )
    .unwrap());
    assert!(!candidate_matches_portable_worker_sources(
        &connection,
        &job.id,
        route,
        std::slice::from_ref(&auxiliary_claim),
        false,
    )
    .unwrap());
    assert!(candidate_matches_portable_worker_sources(
        &connection,
        &job.id,
        route,
        &[digest_claim, auxiliary_claim],
        false,
    )
    .unwrap());
}

#[test]
fn local_utility_digest_requires_keyed_worker_even_when_raw_kind_is_missing_or_spoofed() {
    use crate::model_artifacts::portable_binding::{
        portable_closure_sha256, registered_digest_member_claim_id,
    };

    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    let original: PortableJobBinding = serde_json::from_value(binding()).unwrap();
    let mut routes = original.routes.clone();
    let route = routes.values_mut().next().unwrap();
    let model = &mut route.models[0];
    model.slot = "modelManifestEntries/0".into();
    model.members[0].source = PortableSourceIdentity::Digest {
        sha256: portable_closure_sha256(&model.members[0].files).unwrap(),
    };
    let mut create = request();
    create.job_type = JobType::DatasetAnalysis;
    create
        .payload
        .insert("modelManifestEntries".into(), json!([{"id":"example"}]));
    create
        .payload
        .insert("modelNameOrPath".into(), json!("/managed/selected"));
    let claim = PortableSourceClaim::new(
        registered_digest_member_claim_id(model, &model.members[0], &json!(create.payload))
            .unwrap(),
        PortableSourceProvenance::OperatorOverride,
        model.members[0].files.clone(),
    )
    .unwrap();
    let mut mlx_model = model.clone();
    mlx_model.backend = "mlx".into();
    let mlx_route =
        PortableRouteBinding::new("mlx", std::env::consts::OS, vec![mlx_model]).unwrap();
    routes.insert(mlx_route.key(), mlx_route);
    let frozen =
        serde_json::to_value(PortableJobBinding::new(original.authored_options, routes).unwrap())
            .unwrap();
    let job = store
        .create_job_with_portable_binding(create, None, None, Some(&frozen))
        .unwrap();
    for worker_id in ["unkeyed", "keyed"] {
        store
            .register_worker_with_portable_sources(
                RegisterWorker {
                    worker_id: worker_id.into(),
                    gpu_id: "cpu".into(),
                    gpu_name: None,
                    capabilities: vec![crate::contracts::WorkerCapability::DatasetAnalysis],
                    loaded_models: Vec::new(),
                    utilization: None,
                },
                Some(std::env::consts::OS),
                Some(std::slice::from_ref(&claim)),
            )
            .unwrap();
    }
    store
        .register_worker_with_portable_sources(
            RegisterWorker {
                worker_id: "mlx-alternative".into(),
                gpu_id: "mlx".into(),
                gpu_name: None,
                capabilities: vec![crate::contracts::WorkerCapability::DatasetAnalysis],
                loaded_models: Vec::new(),
                utilization: None,
            },
            Some(std::env::consts::OS),
            Some(std::slice::from_ref(&claim)),
        )
        .unwrap();
    let connection = store.open_connection().unwrap();
    let route = Some(("cpu", std::env::consts::OS));
    assert!(!candidate_matches_portable_worker_sources(
        &connection,
        &job.id,
        route,
        std::slice::from_ref(&claim),
        false,
    )
    .unwrap());
    assert!(candidate_matches_portable_worker_sources(
        &connection,
        &job.id,
        route,
        std::slice::from_ref(&claim),
        true,
    )
    .unwrap());
    let unkeyed = store.get_worker("unkeyed").unwrap();
    let keyed = store.get_worker("keyed").unwrap();
    assert!(!portable_worker_can_claim_job(&connection, &job, &unkeyed).unwrap());
    store
        .set_worker_source_proof_authenticated("keyed", true)
        .unwrap();
    assert!(portable_worker_can_claim_job(&connection, &job, &keyed).unwrap());
    assert!(!portable_mlx_worker_can_claim(&connection, &job, &keyed, true).unwrap());
    store
        .set_worker_source_proof_authenticated("mlx-alternative", true)
        .unwrap();
    assert!(portable_mlx_worker_can_claim(&connection, &job, &keyed, true).unwrap());
}

#[test]
fn portable_binding_is_private_atomic_and_gates_old_workers() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("jobs.db");
    let store = JobsStore::new(&path);
    store.initialize().unwrap();
    let binding = binding();
    {
        let mut guard = store.lock.lock();
        let connection = store.write_connection(&mut guard).unwrap();
        connection.execute_batch("create trigger reject_portable_binding before update of portable_model_binding_json on jobs begin select raise(abort, 'injected binding failure'); end;").unwrap();
    }
    assert!(store
        .create_job_with_portable_binding(request(), None, None, Some(&binding))
        .is_err());
    assert!(store.list_jobs(None, None, 10).unwrap().is_empty());
    {
        let mut guard = store.lock.lock();
        store
            .write_connection(&mut guard)
            .unwrap()
            .execute_batch("drop trigger reject_portable_binding")
            .unwrap();
    }
    let created = store
        .create_job_with_portable_binding(request(), None, None, Some(&binding))
        .unwrap();
    assert!(!created.extra.contains_key("portableModelBinding"));
    assert!(!created.payload.contains_key("portableModelBinding"));
    assert_eq!(
        store.portable_model_binding(&created.id).unwrap(),
        Some(binding.clone())
    );
    let reopened = JobsStore::new(&path);
    reopened.initialize().unwrap();
    assert_eq!(
        reopened.portable_model_binding(&created.id).unwrap(),
        Some(binding.clone())
    );
    let fixed = store
        .create_job_with_id_and_portable_binding("job_fixed".into(), request(), Some(&binding))
        .unwrap();
    assert_eq!(fixed.id, "job_fixed");
    assert_eq!(
        store.portable_model_binding(&fixed.id).unwrap(),
        Some(binding.clone())
    );
    store
        .register_worker_with_platform(
            RegisterWorker {
                worker_id: "worker".into(),
                gpu_id: "cpu".into(),
                gpu_name: None,
                capabilities: vec![crate::contracts::WorkerCapability::ModelDownload],
                loaded_models: Vec::new(),
                utilization: None,
            },
            Some(std::env::consts::OS),
        )
        .unwrap();
    assert_eq!(
        store.get_worker("worker").unwrap().platform.as_deref(),
        Some(std::env::consts::OS)
    );
    assert!(store
        .claim_next_job_routed_with_portable_binding("worker", false, 0, None, None)
        .unwrap()
        .0
        .is_none());
    assert!(store
        .claim_next_job_routed_with_portable_binding("worker", false, 1, Some("cpu"), Some("wrong"))
        .unwrap()
        .0
        .is_none());
    assert!(store
        .claim_next_job_routed_with_portable_binding(
            "worker",
            false,
            PORTABLE_MODEL_BINDING_VERSION - 1,
            Some("cpu"),
            Some(std::env::consts::OS)
        )
        .unwrap()
        .0
        .is_none());
    {
        let mut guard = store.lock.lock();
        let connection = store.write_connection(&mut guard).unwrap();
        let mut corrupted = binding.clone();
        corrupted["routesSha256"] = json!(format!("sha256:{}", "0".repeat(64)));
        connection
            .execute(
                "update jobs set portable_model_binding_json = ?1 where id = ?2",
                params![dumps(&corrupted).unwrap(), created.id],
            )
            .unwrap();
    }
    assert!(store
        .claim_next_job_routed_with_portable_binding(
            "worker",
            false,
            PORTABLE_MODEL_BINDING_VERSION,
            Some("cpu"),
            Some(std::env::consts::OS)
        )
        .is_err());
    assert_eq!(
        store.get_job(&created.id).unwrap().status,
        JobStatus::Queued
    );
    {
        let mut guard = store.lock.lock();
        store
            .write_connection(&mut guard)
            .unwrap()
            .execute(
                "update jobs set portable_model_binding_json = ?1 where id = ?2",
                params![dumps(&binding).unwrap(), created.id],
            )
            .unwrap();
    }
    let (claimed, _, private_binding) = store
        .claim_next_job_routed_with_portable_binding(
            "worker",
            false,
            PORTABLE_MODEL_BINDING_VERSION,
            Some("cpu"),
            Some(std::env::consts::OS),
        )
        .unwrap();
    assert_eq!(claimed.unwrap().id, created.id);
    assert_eq!(private_binding, Some(binding));
}

#[test]
fn retry_and_duplicate_cannot_replace_a_frozen_portable_binding() {
    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    let binding = binding();
    let original = store
        .create_job_with_portable_binding(request(), None, None, Some(&binding))
        .unwrap();
    let changed = json!({"schemaVersion":1,"modelId":"other"});
    let count = store.list_jobs(None, None, 10).unwrap().len();
    assert!(store
        .retry_job_with_portable_binding(
            &original.id,
            RetryJob {
                payload_changes: Default::default()
            },
            None,
            None,
            Some(&changed),
        )
        .is_err());
    assert!(
        store
            .duplicate_job_with_portable_binding(
                None,
                &original.id,
                DuplicateJob {
                    payload_changes: Default::default(),
                    requested_gpu: None,
                },
                None,
                None,
                DuplicatePortableBinding {
                    binding: Some(&changed),
                    allow_rebind: true,
                    initial_status: None,
                },
            )
            .is_err(),
        "the rebind flag cannot authorize changed bytes for the same choices"
    );
    assert!(store
        .duplicate_job_with_portable_binding(
            None,
            &original.id,
            DuplicateJob {
                payload_changes: Default::default(),
                requested_gpu: None
            },
            None,
            None,
            DuplicatePortableBinding {
                binding: Some(&changed),
                allow_rebind: false,
                initial_status: None,
            },
        )
        .is_err());
    assert_eq!(store.list_jobs(None, None, 10).unwrap().len(), count);
    let retried = store
        .retry_job_with_portable_binding(
            &original.id,
            RetryJob {
                payload_changes: Default::default(),
            },
            None,
            None,
            Some(&binding),
        )
        .unwrap();
    assert_eq!(
        store.portable_model_binding(&retried.id).unwrap(),
        Some(binding)
    );
}

#[test]
fn retry_migrates_fixed_source_precision_without_rebinding_artifact_members() {
    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    for format in ["fp8_e4m3_scalar", "convrot_int8", "nvfp4"] {
        let entry = json!({
            "id": "example", "type": "image", "catalogScope": "user",
            "importSourceShape": "transformer_file", "importQuantFormat": format,
        });
        let authored = json!({"model": "example", "variant": "q8", "advanced": {"mlxQuantize": 8}});
        let previous: PortableJobBinding = serde_json::from_value(binding()).unwrap();
        let mut routes = previous.routes;
        for model in routes.values_mut().flat_map(|route| &mut route.models) {
            model.variant = "q8".to_owned();
            model.authored_options_sha256 = canonical_authored_options_sha256(&authored).unwrap();
            let member = &mut model.members[0];
            member.source = PortableSourceIdentity::Digest {
                sha256: crate::model_artifacts::portable_binding::portable_closure_sha256(
                    &member.files,
                )
                .unwrap(),
            };
        }
        let previous = PortableJobBinding::new(authored.clone(), routes).unwrap();
        let migrated = previous
            .clone()
            .with_fixed_source_precision("example")
            .unwrap();
        let mut creation = request();
        creation.job_type = JobType::ImageGenerate;
        creation.payload = authored.as_object().unwrap().clone();
        creation
            .payload
            .insert("modelManifestEntry".to_owned(), entry.clone());
        let original = store
            .create_job_with_portable_binding(
                creation,
                None,
                None,
                Some(&serde_json::to_value(&previous).unwrap()),
            )
            .unwrap();
        let mut payload = original.payload.clone();
        crate::source_precision::canonicalize_for_entry(
            &mut payload,
            entry.as_object().unwrap(),
            Some(&Default::default()),
        )
        .unwrap();
        payload.insert("variant".to_owned(), Value::Null);
        let request = || RetryJob {
            payload_changes: payload.clone(),
        };
        let mut wrong_routes = migrated.routes.clone();
        let wrong_member = &mut wrong_routes.values_mut().next().unwrap().models[0].members[0];
        wrong_member.files[0].sha256 = format!("sha256:{}", "d".repeat(64));
        wrong_member.source = PortableSourceIdentity::Digest {
            sha256: crate::model_artifacts::portable_binding::portable_closure_sha256(
                &wrong_member.files,
            )
            .unwrap(),
        };
        let wrong =
            PortableJobBinding::new(migrated.authored_options.clone(), wrong_routes).unwrap();
        assert!(store
            .retry_job_with_portable_binding(
                &original.id,
                request(),
                None,
                None,
                Some(&serde_json::to_value(wrong).unwrap()),
            )
            .is_err());
        let migrated = serde_json::to_value(migrated).unwrap();
        let replay = store
            .retry_job_with_portable_binding(&original.id, request(), None, None, Some(&migrated))
            .unwrap();
        assert!(replay.payload["variant"].is_null());
        assert!(replay.payload["advanced"].get("mlxQuantize").is_none());
        assert_eq!(
            store.portable_model_binding(&replay.id).unwrap(),
            Some(migrated)
        );
    }
}

#[test]
fn worker_source_claims_are_private_fresh_and_explicitly_cleared() {
    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    let claim = PortableSourceClaim::new(
        "ltx/encoder",
        PortableSourceProvenance::OperatorOverride,
        vec![PortableArtifactFile {
            relative_path: "encoder.safetensors".into(),
            size_bytes: 1,
            sha256: format!("sha256:{}", "a".repeat(64)),
        }],
    )
    .unwrap();
    let worker = store
        .register_worker_with_portable_sources(
            RegisterWorker {
                worker_id: "worker".into(),
                gpu_id: "cpu".into(),
                gpu_name: None,
                capabilities: vec![],
                loaded_models: vec![],
                utilization: None,
            },
            Some(std::env::consts::OS),
            Some(std::slice::from_ref(&claim)),
        )
        .unwrap();
    assert!(!serde_json::to_string(&worker)
        .unwrap()
        .contains("ltx/encoder"));
    assert_eq!(
        store
            .portable_source_claims_for_route("cpu", std::env::consts::OS, "auto", 90)
            .unwrap(),
        vec![claim.clone()]
    );
    store
        .heartbeat_worker(WorkerHeartbeat {
            worker_id: "worker".into(),
            status: WorkerStatus::Idle,
            current_job_id: None,
            loaded_models: vec![],
            utilization: None,
            status_reason: None,
        })
        .unwrap();
    assert_eq!(
        store
            .portable_source_claims_for_route("cpu", std::env::consts::OS, "auto", 90)
            .unwrap(),
        vec![claim.clone()]
    );
    store
        .heartbeat_worker_with_portable_sources(
            WorkerHeartbeat {
                worker_id: "worker".into(),
                status: WorkerStatus::Idle,
                current_job_id: None,
                loaded_models: vec![],
                utilization: None,
                status_reason: None,
            },
            Some(&[]),
        )
        .unwrap();
    assert!(store
        .portable_source_claims_for_route("cpu", std::env::consts::OS, "auto", 90)
        .unwrap()
        .is_empty());
}

#[test]
fn grouped_worker_claims_do_not_invent_one_worker_with_split_sources() {
    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    for (worker_id, source_id) in [
        ("worker-a", "registered_digest:model:a"),
        ("worker-b", "registered_digest:lora:b"),
    ] {
        let claim = PortableSourceClaim::new(
            source_id,
            PortableSourceProvenance::OperatorOverride,
            vec![PortableArtifactFile {
                relative_path: "weights.safetensors".into(),
                size_bytes: 1,
                sha256: format!("sha256:{}", "a".repeat(64)),
            }],
        )
        .unwrap();
        store
            .register_worker_with_portable_sources(
                RegisterWorker {
                    worker_id: worker_id.into(),
                    gpu_id: "cpu".into(),
                    gpu_name: None,
                    capabilities: vec![],
                    loaded_models: vec![],
                    utilization: None,
                },
                Some(std::env::consts::OS),
                Some(&[claim]),
            )
            .unwrap();
    }
    let grouped = store
        .portable_source_claim_sets_for_route("cpu", std::env::consts::OS, "auto", 90)
        .unwrap();
    assert_eq!(grouped.len(), 2);
    assert!(grouped.iter().all(|claims| claims.len() == 1));
    assert!(grouped.iter().all(|claims| {
        !["registered_digest:model:a", "registered_digest:lora:b"]
            .into_iter()
            .all(|id| claims.iter().any(|claim| claim.source_id == id))
    }));
    let catalog_payload = json!({
        "structuredAnalysisEnabled":false,
        "visionAnalysisEnabled":false,
        "semanticEmbeddingsEnabled":false
    })
    .as_object()
    .unwrap()
    .clone();
    assert!(
        store
            .portable_source_claim_sets_for_job_route(
                "cpu",
                std::env::consts::OS,
                "auto",
                90,
                &JobType::CatalogAnalysis,
                &catalog_payload,
            )
            .unwrap()
            .is_empty(),
        "source inventory from a worker without the requested job capability is not availability"
    );
}

#[test]
fn worker_claim_member_requires_exact_current_worker_proof_before_claim() {
    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    let original: PortableJobBinding = serde_json::from_value(binding()).unwrap();
    let mut routes = original.routes.clone();
    let member = &mut routes.values_mut().next().unwrap().models[0].members[0];
    let claim = PortableSourceClaim::new(
        "aux/encoder",
        PortableSourceProvenance::OperatorOverride,
        member.files.clone(),
    )
    .unwrap();
    member.source = PortableSourceIdentity::WorkerClaim {
        source_id: claim.source_id.clone(),
        provenance: claim.provenance.clone(),
        closure_sha256: claim.closure_sha256.clone(),
    };
    let binding =
        serde_json::to_value(PortableJobBinding::new(original.authored_options, routes).unwrap())
            .unwrap();
    let job = store
        .create_job_with_portable_binding(request(), None, None, Some(&binding))
        .unwrap();
    let register = || RegisterWorker {
        worker_id: "worker".into(),
        gpu_id: "cpu".into(),
        gpu_name: None,
        capabilities: vec![crate::contracts::WorkerCapability::ModelDownload],
        loaded_models: vec![],
        utilization: None,
    };
    store
        .register_worker_with_portable_sources(register(), Some(std::env::consts::OS), None)
        .unwrap();
    assert!(store
        .claim_next_job_routed_with_portable_binding(
            "worker",
            false,
            PORTABLE_MODEL_BINDING_VERSION,
            Some("cpu"),
            Some(std::env::consts::OS)
        )
        .unwrap()
        .0
        .is_none());
    let mut wrong = claim.clone();
    wrong.files[0].sha256 = format!("sha256:{}", "b".repeat(64));
    wrong = PortableSourceClaim::new(wrong.source_id, wrong.provenance, wrong.files).unwrap();
    store
        .register_worker_with_portable_sources(
            register(),
            Some(std::env::consts::OS),
            Some(&[wrong]),
        )
        .unwrap();
    assert!(store
        .claim_next_job_routed_with_portable_binding(
            "worker",
            false,
            PORTABLE_MODEL_BINDING_VERSION,
            Some("cpu"),
            Some(std::env::consts::OS)
        )
        .unwrap()
        .0
        .is_none());
    store
        .register_worker_with_portable_sources(
            register(),
            Some(std::env::consts::OS),
            Some(&[claim]),
        )
        .unwrap();
    let claimed = store
        .claim_next_job_routed_with_portable_binding(
            "worker",
            false,
            PORTABLE_MODEL_BINDING_VERSION,
            Some("cpu"),
            Some(std::env::consts::OS),
        )
        .unwrap()
        .0
        .unwrap();
    assert_eq!(claimed.id, job.id);
}

#[test]
fn candle_claim_does_not_defer_portable_image_to_ineligible_mlx_worker() {
    for (mlx_route_without_claim, mlx_required) in
        [(false, false), (false, true), (true, false), (true, true)]
    {
        let temp = tempfile::tempdir().unwrap();
        let store = JobsStore::new(temp.path().join("jobs.db"));
        store.initialize().unwrap();
        let platform = std::env::consts::OS;
        let authored = json!({"model":"flux_dev"});
        let digest = canonical_authored_options_sha256(&authored).unwrap();
        let member = serde_json::from_value::<PortableJobBinding>(binding())
            .unwrap()
            .routes
            .values()
            .next()
            .unwrap()
            .models[0]
            .members[0]
            .clone();
        let candle_model = PortableModelBinding::new(
            "modelManifestEntry",
            "flux_dev",
            "candle",
            "default",
            None,
            digest.clone(),
            vec![member.clone()],
        )
        .unwrap();
        let candle_route =
            PortableRouteBinding::new("candle", platform, vec![candle_model]).unwrap();
        let mut routes = BTreeMap::from([(candle_route.key(), candle_route)]);
        if mlx_route_without_claim {
            let claim = PortableSourceClaim::new(
                "aux/encoder",
                PortableSourceProvenance::OperatorOverride,
                member.files.clone(),
            )
            .unwrap();
            let mut mlx_member = member;
            mlx_member.source = PortableSourceIdentity::WorkerClaim {
                source_id: claim.source_id,
                provenance: claim.provenance,
                closure_sha256: claim.closure_sha256,
            };
            let mlx_model = PortableModelBinding::new(
                "modelManifestEntry",
                "flux_dev",
                "mlx",
                "default",
                None,
                digest,
                vec![mlx_member],
            )
            .unwrap();
            let route = PortableRouteBinding::new("mlx", platform, vec![mlx_model]).unwrap();
            routes.insert(route.key(), route);
        }
        let portable =
            serde_json::to_value(PortableJobBinding::new(authored, routes).unwrap()).unwrap();
        let mut create = request();
        create.job_type = JobType::ImageGenerate;
        create.payload = json!({"model":"flux_dev", "mode":"text_to_image", "prompt":"test"})
            .as_object()
            .unwrap()
            .clone();
        let job = store
            .create_job_with_portable_binding(create, None, None, Some(&portable))
            .unwrap();
        store
            .register_worker_with_platform(
                RegisterWorker {
                    worker_id: "candle".into(),
                    gpu_id: "cuda:0".into(),
                    gpu_name: None,
                    capabilities: vec![
                        crate::contracts::WorkerCapability::Gpu,
                        crate::contracts::WorkerCapability::ImageGenerate,
                        crate::contracts::WorkerCapability::Unknown("candle".into()),
                    ],
                    loaded_models: vec![],
                    utilization: (!mlx_required).then_some(
                        crate::contracts::WorkerUtilizationSnapshot {
                            memory_total_mb: Some(1000),
                            memory_used_mb: Some(900),
                            memory_free_mb: Some(100),
                            gpu_load_percent: Some(90.0),
                        },
                    ),
                },
                Some(platform),
            )
            .unwrap();
        store
            .register_worker_with_platform(
                RegisterWorker {
                    worker_id: "mlx".into(),
                    gpu_id: "mlx".into(),
                    gpu_name: None,
                    capabilities: vec![
                        crate::contracts::WorkerCapability::Gpu,
                        crate::contracts::WorkerCapability::ImageGenerate,
                    ],
                    loaded_models: vec![],
                    utilization: (!mlx_required).then_some(
                        crate::contracts::WorkerUtilizationSnapshot {
                            memory_total_mb: Some(1000),
                            memory_used_mb: Some(100),
                            memory_free_mb: Some(900),
                            gpu_load_percent: Some(10.0),
                        },
                    ),
                },
                Some(platform),
            )
            .unwrap();
        let claimed = store
            .claim_next_job_routed_with_portable_binding(
                "candle",
                mlx_required,
                PORTABLE_MODEL_BINDING_VERSION,
                Some("candle"),
                Some(platform),
            )
            .unwrap()
            .0
            .unwrap();
        assert_eq!(
            claimed.id, job.id,
            "mlx route exists: {mlx_route_without_claim}, mlx required: {mlx_required}"
        );
    }
}

/// SW-7163: a measure-only describe job is model-free (no describer source is bound, and the
/// historical upgrade never selects it); a condense-only or ordinary describe job still runs its
/// describer and stays a model job, as does a non-boolean `measureOnly`.
#[test]
fn a_measure_only_describe_job_is_model_free_and_a_condense_only_one_is_not() {
    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();
    let describe = |payload: Value| {
        let mut job = request();
        job.job_type = JobType::DatasetBatchDescribe;
        job.payload = payload.as_object().unwrap().clone();
        store.create_job(job).unwrap()
    };
    let measure = describe(json!({ "measureOnly": true, "fitTo": "krea_2_turbo" }));
    let condense = describe(json!({ "condenseOnly": true, "fitTo": "krea_2_turbo" }));
    let numeric = describe(json!({ "measureOnly": 1 }));
    for (job, model_free) in [(&measure, true), (&condense, false), (&numeric, false)] {
        assert_eq!(
            crate::model_artifacts::portable_binding::model_free_job(&job.job_type, &job.payload),
            model_free,
            "{:?}",
            job.payload
        );
    }
    let queued = store.unbound_queued_model_jobs(8).unwrap();
    // Recover sources in queue order, so the newest priority describe job goes first.
    assert_eq!(
        queued.iter().map(|job| &job.id).collect::<Vec<_>>(),
        vec![&numeric.id, &condense.id]
    );
}

#[test]
fn memory_warning_inserts_atomically_and_idempotent_retry_preserves_worker_warning() {
    use crate::admission::{BudgetDomain, EvidenceBasis, MemoryWarning, MemoryWarningPhase};

    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.db"));
    store.initialize().unwrap();

    let submit_warning = MemoryWarning::below_minimum(
        Some("minimax_h3_image".to_owned()),
        Some("q4".to_owned()),
        Some("mlx".to_owned()),
        BudgetDomain::UnifiedMemory,
        2_100_000_000,
        EvidenceBasis::Measured,
        1_073_741_824,
        MemoryWarningPhase::Submit,
    );
    let mut req = request();
    req.job_type = JobType::Placeholder;
    req.memory_warning = Some(submit_warning.clone());

    let job_id = "job_atomic_warning_retry";
    let created = store
        .create_job_with_portable_binding_once(req.clone(), None, None, None, Some(job_id), false)
        .unwrap();
    assert_eq!(created.memory_warning.as_ref(), Some(&submit_warning));

    // Immediate claim observes the submit warning without any second-transaction update.
    store
        .register_worker(RegisterWorker {
            worker_id: "w-1".into(),
            gpu_id: "mlx".into(),
            gpu_name: None,
            capabilities: vec![crate::contracts::WorkerCapability::Placeholder],
            loaded_models: vec![],
            utilization: None,
        })
        .unwrap();
    let claimed = store.claim_next_job("w-1").unwrap().unwrap();
    assert_eq!(claimed.id, job_id);
    assert_eq!(claimed.memory_warning.as_ref(), Some(&submit_warning));

    // Worker upgrades warning to Run phase via progress update.
    let active = store
        .active_attempt_claim(job_id, "w-1")
        .unwrap()
        .expect("active attempt");
    let attempt = AttemptProgressBinding {
        attempt_id: Some(&active.attempt_id),
        attempt_token: Some(&active.attempt_token),
        finalization_key: None,
    };
    let run_warning = MemoryWarning::below_minimum(
        Some("minimax_h3_image".to_owned()),
        Some("q4".to_owned()),
        Some("mlx".to_owned()),
        BudgetDomain::UnifiedMemory,
        2_100_000_000,
        EvidenceBasis::Measured,
        536_870_912,
        MemoryWarningPhase::Run,
    );
    let outcome = store
        .update_job_progress_for_attempt_with_memory_warning(
            job_id,
            ProgressUpdate {
                status: JobStatus::Running,
                stage: crate::contracts::ProgressStage::Generating,
                progress: 0.2,
                message: "Run recheck warning".into(),
                error: None,
                result: None,
                eta_seconds: None,
                peak_gpu_memory_pct: None,
                peak_gpu_load_pct: None,
                backend: Some("mlx".into()),
                worker_id: Some("w-1".into()),
            },
            Some(&attempt),
            None,
            None,
            Some(&run_warning),
        )
        .unwrap();
    assert!(outcome.applied);

    // Idempotent retry carrying the original Submit warning (or None) must NOT clobber the Run
    // warning written by the worker.
    let retried_with_submit = store
        .create_job_with_portable_binding_once(req.clone(), None, None, None, Some(job_id), false)
        .unwrap();
    assert_eq!(
        retried_with_submit.memory_warning.as_ref(),
        Some(&run_warning)
    );

    req.memory_warning = None;
    let retried_with_none = store
        .create_job_with_portable_binding_once(req, None, None, None, Some(job_id), false)
        .unwrap();
    assert_eq!(
        retried_with_none.memory_warning.as_ref(),
        Some(&run_warning)
    );
    assert_eq!(
        store.get_job(job_id).unwrap().memory_warning.as_ref(),
        Some(&run_warning)
    );
}
