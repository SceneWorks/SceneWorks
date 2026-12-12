use super::*;
use crate::execution_receipt::{OutputExecutionBinding, WorkerExecutionReceipt};
use crate::model_artifacts::portable_binding::{
    canonical_authored_options_sha256, PortableExpectedProvider, PortableJobBinding,
    PortableModelBinding, PortableRouteBinding, PORTABLE_MODEL_BINDING_VERSION,
};
use serde_json::json;
use std::collections::BTreeMap;

fn register_mlx_worker(store: &JobsStore, worker_id: &str) {
    store
        .register_worker_with_platform(
            RegisterWorker {
                worker_id: worker_id.into(),
                gpu_id: "mlx".into(),
                gpu_name: None,
                capabilities: vec![WorkerCapability::Gpu, WorkerCapability::ImageGenerate],
                loaded_models: vec![],
                utilization: None,
            },
            Some(std::env::consts::OS),
        )
        .unwrap();
}

fn claim_image_job(store: &JobsStore, worker_id: &str, dynamic_source: bool) -> JobSnapshot {
    store
        .claim_next_job_routed_with_portable_binding_authenticated(
            worker_id,
            false,
            PORTABLE_MODEL_BINDING_VERSION,
            Some("mlx"),
            Some(std::env::consts::OS),
            WorkerClaimProofs {
                dynamic_source,
                ..Default::default()
            },
        )
        .unwrap()
        .0
        .expect("mlx worker claims bound image job")
}

fn fixture_image_job() -> (tempfile::TempDir, JobsStore, JobSnapshot) {
    let temp = tempfile::tempdir().unwrap();
    let store = JobsStore::new(temp.path().join("jobs.sqlite"));
    store.initialize().unwrap();
    register_mlx_worker(&store, "worker-1");
    let original_binding: PortableJobBinding =
        serde_json::from_value(super::portable_binding_tests::binding()).unwrap();
    let authored = json!({"model": "sdxl"});
    let model = PortableModelBinding::new(
        "modelManifestEntry",
        "sdxl",
        "mlx",
        "default",
        None,
        canonical_authored_options_sha256(&authored).unwrap(),
        original_binding.routes.values().next().unwrap().models[0]
            .members
            .clone(),
    )
    .unwrap();
    let route = PortableRouteBinding::new("mlx", std::env::consts::OS, vec![model])
        .unwrap()
        .with_expected_provider(PortableExpectedProvider {
            model_slot: "modelManifestEntry".into(),
            model_id: "sdxl".into(),
            operation: "image_generate".into(),
            provider_id: "sdxl".into(),
        })
        .unwrap();
    let binding = serde_json::to_value(
        PortableJobBinding::new(authored, BTreeMap::from([(route.key(), route)])).unwrap(),
    )
    .unwrap();
    let job = store
        .create_job_with_portable_binding(
            CreateJob {
                job_type: JobType::ImageGenerate,
                project_id: Some("proj-1".into()),
                project_name: None,
                payload: json!({
                    "projectId": "proj-1",
                    "model": "sdxl",
                    "mode": "text_to_image",
                    "prompt": "a lantern",
                    "count": 2,
                    "width": 64,
                    "height": 64,
                })
                .as_object()
                .unwrap()
                .clone(),
                requested_gpu: "mlx".into(),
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
        .unwrap();
    (temp, store, job)
}

fn completed_update(
    worker_id: &str,
    asset_ids: &[&str],
    attempt_id: &str,
    job_id: &str,
) -> ProgressUpdate {
    let writes: Vec<Value> = asset_ids
        .iter()
        .enumerate()
        .map(|(index, id)| {
            json!({
                "assetId": id,
                "index": index,
                "mediaPath": format!("assets/images/gs/{id}.png"),
                "stagedMediaPath": format!(".staging/attempts/{job_id}/{attempt_id}/assets/images/gs/{id}.png"),
            })
        })
        .collect();
    ProgressUpdate {
        status: JobStatus::Completed,
        stage: ProgressStage::Completed,
        progress: 1.0,
        message: "Generated outputs.".into(),
        error: None,
        result: Some(
            json!({
                "generationSetId": "gs",
                "expectedCount": asset_ids.len(),
                "assetWrites": writes,
            })
            .as_object()
            .unwrap()
            .clone(),
        ),
        eta_seconds: None,
        peak_gpu_memory_pct: None,
        peak_gpu_load_pct: None,
        backend: Some("mlx".into()),
        worker_id: Some(worker_id.into()),
    }
}

fn receipt_for(asset_ids: &[&str], hashes: &[&str]) -> WorkerExecutionReceipt {
    WorkerExecutionReceipt {
        version: crate::execution_receipt::EXECUTION_RECEIPT_VERSION,
        execution: json!({
            "state": "unavailable",
            "reason": {
                "code": "provider_report_unavailable",
                "detail": "fixture",
                "missing_facts": ["provider_resolved_execution"]
            }
        }),
        outputs: asset_ids
            .iter()
            .enumerate()
            .map(|(index, id)| OutputExecutionBinding {
                output_index: index,
                execution: None,
                artifact_ids: vec![(*id).to_owned()],
                artifact_sha256: vec![hashes[index].to_owned()],
                stages: Vec::new(),
            })
            .collect(),
        stages: Vec::new(),
        low_res_start: None,
        chained_denoise_passes: None,
    }
}

#[test]
fn claim_always_mints_non_optional_attempt_id_and_token_even_without_dynamic_source_auth() {
    let (_temp, store, job) = fixture_image_job();
    // Unauthenticated legacy claim (`dynamic_source: false`): execution_claim_capability stays
    // None, while `attempt_id` + `attempt_token` are ALWAYS minted unconditionally.
    let claimed = claim_image_job(&store, "worker-1", false);
    assert_eq!(claimed.id, job.id);
    assert!(store
        .execution_claim_capability(&job.id, "worker-1")
        .unwrap()
        .is_none());
    let attempt = store
        .active_attempt_claim(&job.id, "worker-1")
        .unwrap()
        .expect("every claim mints attempt_id + attempt_token");
    assert!(attempt.attempt_id.starts_with("att_"));
    assert_eq!(attempt.attempt_token.len(), 64);
    // Neither private secret leaks into JobSnapshot.
    let snapshot_json = serde_json::to_string(&store.get_job(&job.id).unwrap()).unwrap();
    assert!(!snapshot_json.contains(&attempt.attempt_token));
    assert!(store
        .active_attempt_claim(&job.id, "worker-other")
        .unwrap()
        .is_none());
}

#[test]
fn store_rejects_completed_when_cancel_requested_and_leaves_no_publication_state() {
    let (_temp, store, job) = fixture_image_job();
    claim_image_job(&store, "worker-1", false);
    let attempt = store
        .active_attempt_claim(&job.id, "worker-1")
        .unwrap()
        .unwrap();

    // User cancels while worker is active: job stays non-terminal with cancel_requested = true.
    let canceled = store.cancel_job(&job.id).unwrap();
    assert!(canceled.cancel_requested);
    assert_eq!(canceled.status, JobStatus::Preparing);

    let binding = AttemptProgressBinding {
        attempt_id: Some(&attempt.attempt_id),
        attempt_token: Some(&attempt.attempt_token),
        finalization_key: Some("fin-cancel-1"),
    };
    let rejected = store.update_job_progress_with_attempt(
        &job.id,
        completed_update(
            "worker-1",
            &["asset_1", "asset_2"],
            &attempt.attempt_id,
            &job.id,
        ),
        Some(&binding),
        None,
        None,
    );
    assert!(
        matches!(
            rejected,
            Err(JobsStoreError::AttemptSuperseded { ref reason, .. }) if reason == "cancel_requested"
        ),
        "expected cancel_requested refusal, got {rejected:?}"
    );
    // Job must NOT have moved to completed or queued any completion event / side effects.
    let after = store.get_job(&job.id).unwrap();
    assert_eq!(after.status, JobStatus::Preparing);
    assert!(!store.completion_event_pending(&job.id).unwrap());
}

#[test]
fn store_rejects_superseded_attempt_and_only_winning_attempt_commits_ordered_ids() {
    let (_temp, store, job) = fixture_image_job();
    register_mlx_worker(&store, "worker-2");

    // Attempt 1 claims.
    claim_image_job(&store, "worker-1", false);
    let attempt_1 = store
        .active_attempt_claim(&job.id, "worker-1")
        .unwrap()
        .unwrap();

    // Simulate stale sweep + requeue so attempt 2 claims the same job row.
    store
        .open_connection()
        .unwrap()
        .execute(
            "update jobs set status = 'queued', stage = 'queued', worker_id = null, attempt_token = null where id = ?1",
            params![job.id],
        )
        .unwrap();
    store
        .open_connection()
        .unwrap()
        .execute(
            "update workers set status = 'idle', current_job_id = null where id = 'worker-1'",
            [],
        )
        .unwrap();

    // Attempt 2 claims and receives a brand-new attempt_id + attempt_token.
    claim_image_job(&store, "worker-2", false);
    let attempt_2 = store
        .active_attempt_claim(&job.id, "worker-2")
        .unwrap()
        .unwrap();
    assert_ne!(attempt_1.attempt_id, attempt_2.attempt_id);
    assert_ne!(attempt_1.attempt_token, attempt_2.attempt_token);

    // Attempt 1 tries to commit -> rejected with AttemptSuperseded!
    let binding_1 = AttemptProgressBinding {
        attempt_id: Some(&attempt_1.attempt_id),
        attempt_token: Some(&attempt_1.attempt_token),
        finalization_key: Some("fin-1"),
    };
    let rejected = store.update_job_progress_with_attempt(
        &job.id,
        completed_update(
            "worker-1",
            &["stale_a", "stale_b"],
            &attempt_1.attempt_id,
            &job.id,
        ),
        Some(&binding_1),
        None,
        None,
    );
    assert!(matches!(
        rejected,
        Err(JobsStoreError::AttemptSuperseded { .. })
    ));

    // Attempt 2 commits -> wins!
    let binding_2 = AttemptProgressBinding {
        attempt_id: Some(&attempt_2.attempt_id),
        attempt_token: Some(&attempt_2.attempt_token),
        finalization_key: Some("fin-2"),
    };
    let outcome = store
        .update_job_progress_with_attempt(
            &job.id,
            completed_update(
                "worker-2",
                &["win_0", "win_1"],
                &attempt_2.attempt_id,
                &job.id,
            ),
            Some(&binding_2),
            None,
            None,
        )
        .unwrap();
    assert!(outcome.applied);
    assert!(outcome.side_effects_pending);
    assert!(outcome.completion_event_pending);
    assert_eq!(
        store.job_attempt_id(&job.id).unwrap().as_deref(),
        Some(attempt_2.attempt_id.as_str())
    );

    // Late attempt 1 retry after attempt 2 already committed is ALSO rejected with AttemptSuperseded.
    let late_rejected = store.update_job_progress_with_attempt(
        &job.id,
        completed_update(
            "worker-1",
            &["stale_a", "stale_b"],
            &attempt_1.attempt_id,
            &job.id,
        ),
        Some(&binding_1),
        None,
        None,
    );
    assert!(matches!(
        late_rejected,
        Err(JobsStoreError::AttemptSuperseded { .. })
    ));
}

#[test]
fn store_idempotent_redelivery_verifies_status_ordered_ids_and_receipt_and_rejects_conflicts() {
    let (_temp, store, job) = fixture_image_job();
    let claimed = claim_image_job(&store, "worker-1", true);
    assert_eq!(claimed.id, job.id);
    let attempt = store
        .active_attempt_claim(&job.id, "worker-1")
        .unwrap()
        .unwrap();
    let capability = store
        .execution_claim_capability(&job.id, "worker-1")
        .unwrap()
        .unwrap();

    let h0 = "a".repeat(64);
    let h1 = "b".repeat(64);
    let receipt = receipt_for(&["asset_0", "asset_1"], &[&h0, &h1]);
    let update = completed_update(
        "worker-1",
        &["asset_0", "asset_1"],
        &attempt.attempt_id,
        &job.id,
    );
    let binding = AttemptProgressBinding {
        attempt_id: Some(&attempt.attempt_id),
        attempt_token: Some(&attempt.attempt_token),
        finalization_key: Some("fin-key-1"),
    };

    let committed = store
        .update_job_progress_with_attempt(
            &job.id,
            update.clone(),
            Some(&binding),
            Some(&receipt),
            Some(&capability),
        )
        .unwrap();
    assert!(committed.applied);
    assert!(committed.side_effects_pending);
    assert!(committed.completion_event_pending);

    // Exact matching redelivery (lost ack retry) succeeds idempotently with applied == false.
    let redelivered = store
        .update_job_progress_with_attempt(
            &job.id,
            update.clone(),
            Some(&binding),
            Some(&receipt),
            Some(&capability),
        )
        .unwrap();
    assert!(!redelivered.applied);
    assert_eq!(redelivered.job.id, committed.job.id);
    assert_eq!(redelivered.job.status, JobStatus::Completed);

    // Conflict 1: different status with same (attempt_id, finalization_key).
    let mut failed_update = update.clone();
    failed_update.status = JobStatus::Failed;
    failed_update.stage = ProgressStage::Failed;
    let err_status = store.update_job_progress_with_attempt(
        &job.id,
        failed_update,
        Some(&binding),
        None,
        Some(&capability),
    );
    assert!(matches!(
        err_status,
        Err(JobsStoreError::ConflictingFinalization { .. })
    ));

    // Conflict 2: reordered artifact_ids!
    let reordered = completed_update(
        "worker-1",
        &["asset_1", "asset_0"],
        &attempt.attempt_id,
        &job.id,
    );
    let err_order = store.update_job_progress_with_attempt(
        &job.id,
        reordered,
        Some(&binding),
        Some(&receipt),
        Some(&capability),
    );
    assert!(matches!(
        err_order,
        Err(JobsStoreError::ConflictingFinalization { .. })
    ));

    // Conflict 3: altered execution receipt hash!
    let h_bad = "c".repeat(64);
    let bad_receipt = receipt_for(&["asset_0", "asset_1"], &[&h0, &h_bad]);
    let err_receipt = store.update_job_progress_with_attempt(
        &job.id,
        update.clone(),
        Some(&binding),
        Some(&bad_receipt),
        Some(&capability),
    );
    assert!(matches!(
        err_receipt,
        Err(JobsStoreError::ConflictingFinalization { .. })
    ));

    // Conflict 4: different finalization_key for same attempt!
    let wrong_key = AttemptProgressBinding {
        attempt_id: Some(&attempt.attempt_id),
        attempt_token: Some(&attempt.attempt_token),
        finalization_key: Some("fin-key-different"),
    };
    let err_key = store.update_job_progress_with_attempt(
        &job.id,
        update,
        Some(&wrong_key),
        Some(&receipt),
        Some(&capability),
    );
    assert!(matches!(
        err_key,
        Err(JobsStoreError::ConflictingFinalization { .. })
    ));
}

#[test]
fn store_records_pending_side_effects_and_completion_outbox_atomically_in_commit_tx() {
    let (_temp, store, job) = fixture_image_job();
    claim_image_job(&store, "worker-1", false);
    let attempt = store
        .active_attempt_claim(&job.id, "worker-1")
        .unwrap()
        .unwrap();
    let binding = AttemptProgressBinding {
        attempt_id: Some(&attempt.attempt_id),
        attempt_token: Some(&attempt.attempt_token),
        finalization_key: Some("fin-outbox-1"),
    };
    let committed = store
        .update_job_progress_with_attempt(
            &job.id,
            completed_update("worker-1", &["asset_0"], &attempt.attempt_id, &job.id),
            Some(&binding),
            None,
            None,
        )
        .unwrap();
    assert!(committed.side_effects_pending);
    assert!(committed.completion_event_pending);

    // Cannot claim completion notification while side effects are still pending!
    assert!(store
        .claim_completion_event_publication(&job.id)
        .unwrap()
        .is_none());

    // Live attempt staging keys include this pending job so startup reclamation won't delete it.
    let live = store.live_attempt_staging_keys().unwrap();
    assert!(live.contains(&(job.id.clone(), attempt.attempt_id.clone())));
    assert!(store
        .is_attempt_staging_live(&job.id, &attempt.attempt_id)
        .unwrap());
    assert!(!store
        .is_attempt_staging_live(&job.id, "att_other_dead")
        .unwrap());

    // Clear side effects -> job STILL appears in pending recovery queue because completion_event_pending == 1!
    let mut augmented = committed.job.result.clone();
    augmented.remove("assetWrites");
    augmented.insert("assetIds".into(), json!(["asset_0"]));
    store
        .replace_job_result_after_progress(
            &job.id,
            committed.job.worker_id.as_deref(),
            JobStatus::Completed,
            &committed.job.result,
            &augmented,
            true,
        )
        .unwrap();
    assert!(store.completion_event_pending(&job.id).unwrap());
    assert!(store
        .is_attempt_staging_live(&job.id, &attempt.attempt_id)
        .unwrap());
    let pending_ids = store
        .pending_terminal_progress_side_effect_job_ids(16)
        .unwrap();
    assert!(pending_ids.contains(&job.id));

    // Claiming completion publication transitions 1 -> 0 exactly ONCE.
    let published = store
        .claim_completion_event_publication(&job.id)
        .unwrap()
        .expect("first claim wins outbox");
    assert_eq!(published.result["assetIds"], json!(["asset_0"]));
    assert!(store
        .claim_completion_event_publication(&job.id)
        .unwrap()
        .is_none());
    assert!(!store.completion_event_pending(&job.id).unwrap());

    // Once both flags are cleared, the job leaves live_attempt_staging_keys.
    assert!(!store
        .live_attempt_staging_keys()
        .unwrap()
        .contains(&(job.id.clone(), attempt.attempt_id.clone())));
    assert!(!store
        .is_attempt_staging_live(&job.id, &attempt.attempt_id)
        .unwrap());
}

#[test]
fn store_rejects_unauthenticated_progress_omitting_attempt_credentials_when_token_stored() {
    let (_temp, store, job) = fixture_image_job();
    claim_image_job(&store, "worker-1", false);
    let attempt = store
        .active_attempt_claim(&job.id, "worker-1")
        .unwrap()
        .unwrap();

    let running = ProgressUpdate {
        status: JobStatus::Running,
        stage: ProgressStage::Generating,
        progress: 0.5,
        message: "halfway".into(),
        error: None,
        result: None,
        eta_seconds: None,
        peak_gpu_memory_pct: None,
        peak_gpu_load_pct: None,
        backend: Some("mlx".into()),
        worker_id: Some("worker-1".into()),
    };

    // Non-terminal progress omitting both credentials (`None` and empty binding), or omitting
    // either `attemptId` or `attemptToken`, MUST be rejected whenever `stored_attempt_token.is_some()`.
    let empty_binding = AttemptProgressBinding::default();
    let id_only = AttemptProgressBinding {
        attempt_id: Some(&attempt.attempt_id),
        attempt_token: None,
        finalization_key: None,
    };
    let token_only = AttemptProgressBinding {
        attempt_id: None,
        attempt_token: Some(&attempt.attempt_token),
        finalization_key: None,
    };
    for binding in [
        None,
        Some(&empty_binding),
        Some(&id_only),
        Some(&token_only),
    ] {
        let err =
            store.update_job_progress_with_attempt(&job.id, running.clone(), binding, None, None);
        assert!(
            matches!(err, Err(JobsStoreError::AttemptSuperseded { .. })),
            "expected AttemptSuperseded for non-terminal binding {binding:?}, got {err:?}"
        );
    }

    // Valid `(attempt_id, attempt_token)` succeeds on non-terminal progress.
    let valid_binding = AttemptProgressBinding {
        attempt_id: Some(&attempt.attempt_id),
        attempt_token: Some(&attempt.attempt_token),
        finalization_key: Some("fin-auth-1"),
    };
    store
        .update_job_progress_with_attempt(&job.id, running, Some(&valid_binding), None, None)
        .unwrap();

    // Commit terminal state with valid credentials.
    let terminal = completed_update("worker-1", &["asset_0"], &attempt.attempt_id, &job.id);
    store
        .update_job_progress_with_attempt(
            &job.id,
            terminal.clone(),
            Some(&valid_binding),
            None,
            None,
        )
        .unwrap();

    // Terminal redelivery omitting attempt credentials MUST also be rejected.
    for binding in [
        None,
        Some(&empty_binding),
        Some(&id_only),
        Some(&token_only),
    ] {
        let err =
            store.update_job_progress_with_attempt(&job.id, terminal.clone(), binding, None, None);
        assert!(
            matches!(err, Err(JobsStoreError::AttemptSuperseded { .. })),
            "expected AttemptSuperseded for terminal redelivery binding {binding:?}, got {err:?}"
        );
    }
}

#[test]
fn store_redelivery_rejects_omitted_key_omitted_result_mutated_paths_and_receipt_presence_mismatch()
{
    // Part 1: Job committed WITH finalizationKey, assetWrites+stagedCompanions, and executionReceipt.
    let (_temp, store, job) = fixture_image_job();
    claim_image_job(&store, "worker-1", true);
    let attempt = store
        .active_attempt_claim(&job.id, "worker-1")
        .unwrap()
        .unwrap();
    let capability = store
        .execution_claim_capability(&job.id, "worker-1")
        .unwrap()
        .unwrap();
    let h0 = "a".repeat(64);
    let receipt = receipt_for(&["asset_0"], &[&h0]);
    let mut update = completed_update("worker-1", &["asset_0"], &attempt.attempt_id, &job.id);
    if let Some(writes) = update
        .result
        .as_mut()
        .and_then(|r| r.get_mut("assetWrites"))
        .and_then(Value::as_array_mut)
    {
        writes[0].as_object_mut().unwrap().insert(
            "stagedCompanions".into(),
            json!([{
                "stagedPath": format!(".staging/attempts/{}/{}/assets/images/gs/asset_0.json", job.id, attempt.attempt_id),
                "targetPath": "assets/images/gs/asset_0.json"
            }]),
        );
    }
    let binding = AttemptProgressBinding {
        attempt_id: Some(&attempt.attempt_id),
        attempt_token: Some(&attempt.attempt_token),
        finalization_key: Some("fin-strict-1"),
    };
    let committed = store
        .update_job_progress_with_attempt(
            &job.id,
            update.clone(),
            Some(&binding),
            Some(&receipt),
            Some(&capability),
        )
        .unwrap();
    assert!(committed.applied);

    // Simulate post-commit promotion mutating `jobs.result_json`: exact redelivery must STILL pass!
    let mut augmented = committed.job.result.clone();
    augmented.remove("assetWrites");
    augmented.insert("assetIds".into(), json!(["asset_0"]));
    store
        .replace_job_result_after_progress(
            &job.id,
            committed.job.worker_id.as_deref(),
            JobStatus::Completed,
            &committed.job.result,
            &augmented,
            true,
        )
        .unwrap();
    let exact_redelivery = store
        .update_job_progress_with_attempt(
            &job.id,
            update.clone(),
            Some(&binding),
            Some(&receipt),
            Some(&capability),
        )
        .unwrap();
    assert!(!exact_redelivery.applied);

    // 1. Omitted finalizationKey -> ConflictingFinalization (409).
    let no_key = AttemptProgressBinding {
        attempt_id: Some(&attempt.attempt_id),
        attempt_token: Some(&attempt.attempt_token),
        finalization_key: None,
    };
    assert!(matches!(
        store.update_job_progress_with_attempt(
            &job.id,
            update.clone(),
            Some(&no_key),
            Some(&receipt),
            Some(&capability),
        ),
        Err(JobsStoreError::ConflictingFinalization { .. })
    ));

    // 2. Omitted result (`None`) -> ConflictingFinalization (409).
    let mut omitted_result = update.clone();
    omitted_result.result = None;
    assert!(matches!(
        store.update_job_progress_with_attempt(
            &job.id,
            omitted_result,
            Some(&binding),
            Some(&receipt),
            Some(&capability),
        ),
        Err(JobsStoreError::ConflictingFinalization { .. })
    ));

    // 3. Altered mediaPath with identical assetIds -> ConflictingFinalization (409).
    let mut altered_media = update.clone();
    altered_media.result.as_mut().unwrap()["assetWrites"][0]["mediaPath"] =
        json!("assets/images/gs/hijacked.png");
    assert!(matches!(
        store.update_job_progress_with_attempt(
            &job.id,
            altered_media,
            Some(&binding),
            Some(&receipt),
            Some(&capability),
        ),
        Err(JobsStoreError::ConflictingFinalization { .. })
    ));

    // 4. Altered stagedCompanions with identical assetIds -> ConflictingFinalization (409).
    let mut altered_companions = update.clone();
    altered_companions.result.as_mut().unwrap()["assetWrites"][0]["stagedCompanions"][0]
        ["targetPath"] = json!("assets/images/gs/hijacked.json");
    assert!(matches!(
        store.update_job_progress_with_attempt(
            &job.id,
            altered_companions,
            Some(&binding),
            Some(&receipt),
            Some(&capability),
        ),
        Err(JobsStoreError::ConflictingFinalization { .. })
    ));

    // 5. Altered generationSetId with identical assetIds -> ConflictingFinalization (409).
    let mut altered_genset = update.clone();
    altered_genset.result.as_mut().unwrap()["generationSetId"] = json!("gs_hijacked");
    assert!(matches!(
        store.update_job_progress_with_attempt(
            &job.id,
            altered_genset,
            Some(&binding),
            Some(&receipt),
            Some(&capability),
        ),
        Err(JobsStoreError::ConflictingFinalization { .. })
    ));

    // 6. Omitted executionReceipt when committed WITH receipt -> ConflictingFinalization (409).
    assert!(matches!(
        store.update_job_progress_with_attempt(
            &job.id,
            update.clone(),
            Some(&binding),
            None,
            Some(&capability),
        ),
        Err(JobsStoreError::ConflictingFinalization { .. })
    ));

    // Part 2: Job committed WITHOUT executionReceipt and with non-asset payload.
    let (_temp2, store2, job2) = fixture_image_job();
    claim_image_job(&store2, "worker-1", false);
    let attempt2 = store2
        .active_attempt_claim(&job2.id, "worker-1")
        .unwrap()
        .unwrap();
    let binding2 = AttemptProgressBinding {
        attempt_id: Some(&attempt2.attempt_id),
        attempt_token: Some(&attempt2.attempt_token),
        finalization_key: Some("fin-strict-2"),
    };
    let non_asset_update = ProgressUpdate {
        status: JobStatus::Completed,
        stage: ProgressStage::Completed,
        progress: 1.0,
        message: "done".into(),
        error: None,
        result: Some(json!({ "summary": "v1" }).as_object().unwrap().clone()),
        eta_seconds: None,
        peak_gpu_memory_pct: None,
        peak_gpu_load_pct: None,
        backend: Some("mlx".into()),
        worker_id: Some("worker-1".into()),
    };
    store2
        .update_job_progress_with_attempt(
            &job2.id,
            non_asset_update.clone(),
            Some(&binding2),
            None,
            None,
        )
        .unwrap();

    // 7. Mutating non-asset payload on redelivery -> ConflictingFinalization (409).
    let mut mutated_non_asset = non_asset_update.clone();
    mutated_non_asset.result = Some(json!({ "summary": "v2" }).as_object().unwrap().clone());
    assert!(matches!(
        store2.update_job_progress_with_attempt(
            &job2.id,
            mutated_non_asset,
            Some(&binding2),
            None,
            None,
        ),
        Err(JobsStoreError::ConflictingFinalization { .. })
    ));

    // 8. Supplying executionReceipt when committed WITHOUT receipt -> ConflictingFinalization (409, NOT InvalidResultItem 400).
    let err = store2.update_job_progress_with_attempt(
        &job2.id,
        non_asset_update,
        Some(&binding2),
        Some(&receipt),
        None,
    );
    assert!(
        matches!(err, Err(JobsStoreError::ConflictingFinalization { .. })),
        "expected ConflictingFinalization (409) when receipt presence mismatches, got {err:?}"
    );
}
