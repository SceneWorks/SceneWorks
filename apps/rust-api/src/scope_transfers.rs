//! Explicit ownership changes for existing datasets and adapters.
use super::*;
use sceneworks_core::safe_path::{confine_under, Confinement};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct DatasetMoveRequest {
    destination_project_id: String,
    expected_version: u32,
}

fn conflict(detail: impl Into<String>) -> ApiError {
    ApiError {
        status: StatusCode::CONFLICT,
        detail: detail.into(),
        context: None,
        code: None,
    }
}

/// Coordinate dataset ownership changes with submissions until the job is visible
/// in the store. Reuse the API's path-scoped mutation locks; no lock file is written.
pub(crate) async fn lock_training_workspace(
    state: &AppState,
    project_id: &str,
) -> Result<tokio::sync::OwnedMutexGuard<()>, ApiError> {
    let project = project_path_for_id(state.clone(), project_id).await?;
    Ok(
        manifest_write_lock(state, &project.join("training/.scope-transfer"))
            .lock_owned()
            .await,
    )
}

pub(crate) async fn lock_dataset_replay(
    state: &AppState,
    job_id: &str,
) -> Result<Option<tokio::sync::OwnedMutexGuard<()>>, ApiError> {
    let job = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _| store.get_job(&job_id)
    })
    .await?;
    lock_dataset_payload(state, job.project_id.as_deref(), &job.payload).await
}

pub(crate) async fn lock_dataset_payload(
    state: &AppState,
    project_id: Option<&str>,
    payload: &JsonObject,
) -> Result<Option<tokio::sync::OwnedMutexGuard<()>>, ApiError> {
    let dataset_ids = dataset_ids(payload);
    let Some(project_id) = project_id.filter(|_| !dataset_ids.is_empty()) else {
        return Ok(None);
    };
    let guard = lock_training_workspace(state, project_id).await?;
    let project_id = project_id.to_owned();
    let dataset_ids = dataset_ids
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    project_call(state.clone(), move |store| {
        for dataset_id in dataset_ids {
            store.get_training_dataset(&project_id, &dataset_id)?;
        }
        Ok(())
    })
    .await?;
    Ok(Some(guard))
}

fn dataset_ids(payload: &JsonObject) -> Vec<&str> {
    let mut ids = [
        payload.get("datasetId"),
        payload
            .get("plan")
            .and_then(|plan| plan.pointer("/dataset/datasetId")),
    ]
    .into_iter()
    .flatten()
    .filter_map(Value::as_str)
    .collect::<Vec<_>>();
    for key in ["inputs", "items"] {
        ids.extend(
            payload
                .get(key)
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|item| item.get("datasetId").and_then(Value::as_str)),
        );
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

pub(crate) async fn move_dataset(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(body): ApiJson<DatasetMoveRequest>,
) -> Result<Json<TrainingDataset>, ApiError> {
    if project_id == body.destination_project_id {
        return Err(ApiError::bad_request("Choose another workspace"));
    }
    let (first, second) = if project_id < body.destination_project_id {
        (&project_id, &body.destination_project_id)
    } else {
        (&body.destination_project_id, &project_id)
    };
    let _first = lock_training_workspace(&state, first).await?;
    let _second = lock_training_workspace(&state, second).await?;
    let jobs = crate::refmods::unfinished_jobs(&state).await?;
    if jobs.iter().any(|job| {
        job.project_id.as_deref() == Some(&project_id)
            && dataset_ids(&job.payload).contains(&dataset_id.as_str())
    }) {
        return Err(conflict(
            "Wait for this dataset's queued or running jobs to finish before moving it",
        ));
    }
    Ok(Json(
        project_call(state, move |store| {
            store.move_training_dataset(
                &project_id,
                &dataset_id,
                &body.destination_project_id,
                body.expected_version,
            )
        })
        .await?,
    ))
}

pub(crate) async fn promote_lora(
    State(state): State<AppState>,
    Path(lora_id): Path<String>,
    Query(query): Query<LoraCatalogItemQuery>,
) -> Result<Json<Value>, ApiError> {
    validate_lora_id_component(&lora_id)?;
    if query
        .scope
        .as_deref()
        .is_some_and(|scope| scope != "project")
    {
        return Err(ApiError::bad_request("Only project LoRAs can be promoted"));
    }
    let project_id = query
        .project_id
        .ok_or_else(|| ApiError::bad_request("Promoting a LoRA requires projectId"))?;
    let _workspace_guard = lock_training_workspace(&state, &project_id).await?;
    let project = project_path_for_id(state.clone(), &project_id).await?;
    let source_manifest = project.join("loras/manifest.jsonc");
    let global_manifest = state.settings.config_dir.join("manifests/user.loras.jsonc");
    // Registration recovery owns the same manifest writes as a live worker. Hold
    // its serializer until the transfer commits, including handoffs in backoff.
    let _progress_guard = state.progress_side_effects_lock.lock().await;
    let jobs = store_call(state.clone(), |store, _| {
        let mut jobs = store.list_unfinished_jobs()?;
        for id in store.pending_terminal_progress_side_effect_job_ids_as_of(i64::MAX, usize::MAX)? {
            jobs.push(store.get_job(&id)?);
        }
        Ok(jobs)
    })
    .await?;
    if jobs.iter().any(|job| {
        job.project_id.as_deref() == Some(&project_id)
            && [
                job.payload.get("loraId"),
                job.payload
                    .get("manifestEntry")
                    .and_then(|entry| entry.get("id")),
                job.payload
                    .get("plan")
                    .and_then(|plan| plan.pointer("/output/loraId")),
            ]
            .into_iter()
            .flatten()
            .any(|value| value.as_str() == Some(&lora_id))
    }) {
        return Err(conflict(
            "Wait for this LoRA's jobs and pending registration recovery to finish before promoting it",
        ));
    }
    // Match normal manifest mutations' process and file locks, acquired in path order.
    let (first, second) = if source_manifest < global_manifest {
        (&source_manifest, &global_manifest)
    } else {
        (&global_manifest, &source_manifest)
    };
    let first_lock = manifest_write_lock(&state, first);
    let second_lock = manifest_write_lock(&state, second);
    let _first_guard = first_lock.lock().await;
    let _second_guard = second_lock.lock().await;
    let _first_file = acquire_manifest_file_lock(first).await?;
    let _second_file = acquire_manifest_file_lock(second).await?;
    let original = load_manifest_entries(&state, &source_manifest, "loras").await?;
    let mut global = load_manifest_entries(&state, &global_manifest, "loras").await?;
    let builtin = load_manifest_entries(
        &state,
        &state
            .settings
            .config_dir
            .join("manifests/builtin.loras.jsonc"),
        "loras",
    )
    .await?;
    let entry = original
        .iter()
        .find(|entry| entry.get("id").and_then(Value::as_str) == Some(&lora_id))
        .cloned()
        .ok_or_else(|| ApiError {
            status: StatusCode::NOT_FOUND,
            detail: "Project LoRA not found".to_owned(),
            context: None,
            code: None,
        })?;
    if global
        .iter()
        .any(|entry| entry.get("id").and_then(Value::as_str) == Some(&lora_id))
        || builtin
            .iter()
            .any(|entry| entry.get("id").and_then(Value::as_str) == Some(&lora_id))
    {
        return Err(conflict(
            "A global LoRA already uses this ID; promotion would overwrite it",
        ));
    }
    let data = state.settings.data_dir.clone();
    let manifest_for_copy = source_manifest.clone();
    let id_for_copy = lora_id.clone();
    let (promoted, published_directory) =
        tokio::task::spawn_blocking(move || -> Result<_, ApiError> {
            let normalized = crate::loras::normalize_lora_entry(
                entry.clone(),
                "project",
                &manifest_for_copy,
                &project,
                &data,
            )?;
            let installed = normalized
                .get("installedPath")
                .and_then(Value::as_str)
                .filter(|_| {
                    normalized.get("installState").and_then(Value::as_str) == Some("installed")
                })
                .ok_or_else(|| ApiError::bad_request("Install this LoRA before promoting it"))?;
            let installed = PathBuf::from(installed);
            let (source_root, files) = if installed.is_file() {
                (
                    installed.parent().unwrap().to_path_buf(),
                    vec![installed
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .into_owned()],
                )
            } else {
                // Older local imports have no declared files; repo imports can retain
                // glob selectors. Preserve their installed tree through the shared safe
                // copier. Training outputs always declare concrete final adapter files,
                // so their checkpoints are not copied into the global library.
                let declared = entry.get("files").and_then(Value::as_array);
                let concrete = declared.is_some_and(|files| {
                    !files.is_empty()
                        && files.iter().all(|file| {
                            file.as_str()
                                .is_some_and(|name| !name.contains(['*', '?', '[']))
                        })
                });
                let files = if concrete {
                    trusted_adapter_files(entry.get("files"), &installed).ok_or_else(|| {
                        ApiError::bad_request("LoRA adapter files are missing or invalid")
                    })?
                } else {
                    Vec::new()
                };
                (installed, files)
            };
            let directory = confine_under(
                &data,
                &format!("loras/promoted/{id_for_copy}"),
                Confinement::SymlinkSafe,
            )
            .map_err(|error| ApiError::bad_request(error.to_string()))?;
            if directory.exists() {
                return Err(conflict("The global LoRA destination already exists"));
            }
            let parent = directory.parent().unwrap();
            std::fs::create_dir_all(parent)
                .map_err(|error| ApiError::internal(error.to_string()))?;
            let staging = tempfile::Builder::new()
                .prefix(".promote-")
                .tempdir_in(parent)
                .map_err(|error| ApiError::internal(error.to_string()))?;
            if files.is_empty() {
                sceneworks_core::store_util::copy_dir_recursive(&source_root, staging.path())?;
            }
            for name in &files {
                let source = confine_under(&source_root, name, Confinement::SymlinkSafe)
                    .map_err(|error| ApiError::bad_request(error.to_string()))?;
                let target = confine_under(staging.path(), name, Confinement::SymlinkSafe)
                    .map_err(|error| ApiError::bad_request(error.to_string()))?;
                std::fs::create_dir_all(target.parent().unwrap())
                    .map_err(|error| ApiError::internal(error.to_string()))?;
                std::fs::copy(source, target)
                    .map_err(|error| ApiError::internal(error.to_string()))?;
            }
            let mut promoted = entry;
            promoted["scope"] = json!("global");
            // Keep remote source metadata and training provenance, but local install ownership
            // now belongs to the global library. Historical run files remain in the project.
            promoted["source"]["path"] = json!(format!("loras/promoted/{id_for_copy}"));
            if !files.is_empty() {
                promoted["files"] = json!(files);
            }
            promoted["updatedAt"] = json!(now_rfc3339());
            if let Some(object) = promoted.as_object_mut() {
                for key in [
                    "projectId",
                    "manifestPath",
                    "installedPath",
                    "installState",
                    "path",
                ] {
                    object.remove(key);
                }
            }
            std::fs::rename(staging.path(), &directory)
                .map_err(|error| ApiError::internal(error.to_string()))?;
            Ok((promoted, directory))
        })
        .await
        .map_err(|error| ApiError::internal(error.to_string()))??;
    global.push(promoted.clone());
    if let Err(error) =
        crate::manifest::save_manifest_entries(&global_manifest, "loras", global.clone()).await
    {
        let _ = tokio::fs::remove_dir_all(&published_directory).await;
        return Err(error);
    }
    let remaining = original
        .into_iter()
        .filter(|entry| entry.get("id").and_then(Value::as_str) != Some(&lora_id))
        .collect();
    if let Err(error) =
        crate::manifest::save_manifest_entries(&source_manifest, "loras", remaining).await
    {
        global.pop();
        crate::manifest::save_manifest_entries(&global_manifest, "loras", global).await?;
        let _ = tokio::fs::remove_dir_all(&published_directory).await;
        return Err(error);
    }
    Ok(Json(promoted))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::support::{create_project, request, test_settings, write_test_safetensors};

    #[tokio::test]
    async fn lora_promotion_waits_for_pending_terminal_registration_and_allows_recovery() {
        use crate::tests::support::{
            claim_training_job, isolate_hf_cache, private_training_payload, stage_trained_adapter,
            submit_real_training_job, with_attempt_claim, TEST_TRAINING_WORKER_ID,
        };
        let _env = isolate_hf_cache();
        let temp = tempfile::tempdir().unwrap();
        let settings = test_settings(&temp);
        let (app, state) =
            crate::tests::support::create_training_fixture_app_with_state(settings.clone())
                .unwrap();
        let (_, project) = create_project(app.clone(), &"Source").await;
        let project_id = project["id"].as_str().unwrap();
        let (job_id, directory, adapter) =
            submit_real_training_job(app.clone(), project_id, &settings.data_dir).await;
        stage_trained_adapter(&directory, &adapter);
        let claim = claim_training_job(&app, &job_id).await;
        *state.test_hooks.progress_side_effects_fail_once.lock() = true;
        let (status, failed) = request(app.clone(), "POST", &format!("/api/v1/jobs/{job_id}/progress"), with_attempt_claim(json!({"status":"completed","stage":"completed","progress":1,"message":"Training completed","workerId":TEST_TRAINING_WORKER_ID,"result":{"outputPath":adapter}}), &claim)).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{failed}");
        state
            .jobs_store
            .defer_pending_terminal_progress_side_effects(&job_id)
            .unwrap();
        let payload = private_training_payload(&settings.data_dir, &job_id);
        let lora_id = payload["manifestEntry"]["id"].as_str().unwrap();
        let path = format!("/api/v1/loras/{lora_id}/promote?projectId={project_id}");
        let (status, refused) = request(app.clone(), "POST", &path, Value::Null).await;
        assert_eq!(status, StatusCode::CONFLICT, "{refused}");
        assert_eq!(
            crate::jobs::recover_pending_terminal_progress_side_effects_as_of(&state, i64::MAX)
                .await
                .unwrap(),
            1
        );
        let (status, promoted) = request(app.clone(), "POST", &path, Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{promoted}");
        assert_eq!(
            crate::jobs::recover_pending_terminal_progress_side_effects_once(&state)
                .await
                .unwrap(),
            0
        );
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

    #[tokio::test]
    async fn lora_promotion_waits_for_inflight_project_reimports() {
        let temp = tempfile::tempdir().unwrap();
        let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
        let (_, project) = create_project(app.clone(), &"Source").await;
        let project_id = project["id"].as_str().unwrap().to_owned();
        let root = PathBuf::from(project["path"].as_str().unwrap());
        let adapter = root.join("loras/existing/adapter.safetensors");
        std::fs::create_dir_all(adapter.parent().unwrap()).unwrap();
        write_test_safetensors(&adapter);
        std::fs::write(root.join("loras/manifest.jsonc"), serde_json::to_vec(&json!({"loras":[{"id":"existing","scope":"project","source":{"provider":"local","path":"loras/existing"},"files":["adapter.safetensors"]}]})).unwrap()).unwrap();
        let guard = lock_training_workspace(&state, &project_id).await.unwrap();
        let import_app = app.clone();
        let import_project_id = project_id.clone();
        let mut importing = tokio::spawn(async move {
            request(import_app, "POST", "/api/v1/loras/import", json!({"scope":"project","projectId":import_project_id,"loraId":"existing","name":"Existing","sourcePath":adapter})).await
        });
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(50), &mut importing)
                .await
                .is_err()
        );
        let mut promoting = tokio::spawn(async move {
            request(
                app,
                "POST",
                &format!("/api/v1/loras/existing/promote?projectId={project_id}"),
                Value::Null,
            )
            .await
        });
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(50), &mut promoting)
                .await
                .is_err()
        );
        drop(guard);
        let (status, imported) = importing.await.unwrap();
        assert_eq!(status, StatusCode::CREATED, "{imported}");
        let (status, refused) = promoting.await.unwrap();
        assert_eq!(status, StatusCode::CONFLICT, "{refused}");
    }

    #[tokio::test]
    async fn dataset_payload_guard_refuses_raw_jobs_after_the_dataset_moves() {
        let temp = tempfile::tempdir().unwrap();
        let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
        let (_, source) = create_project(app.clone(), &"Source").await;
        let (_, destination) = create_project(app.clone(), &"Destination").await;
        let source_id = source["id"].as_str().unwrap();
        let (_, dataset) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/projects/{source_id}/training/datasets"),
            json!({"name":"Move me"}),
        )
        .await;
        let dataset_id = dataset["id"].as_str().unwrap();
        let (_, registry) =
            request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
        let target = &registry["targets"][0];
        let raw = json!({"type":"lora_train","projectId":source_id,"requestedGpu":"auto","payload":{"dryRun":true,"baseModel":target["baseModel"],"plan":{"target":{"targetId":target["id"],"kernel":target["kernel"],"baseModel":target["baseModel"]},"config":target["defaults"],"dataset":{"datasetId":dataset_id,"items":[]}}}});
        let (status, queued) = request(app.clone(), "POST", "/api/v1/jobs", raw.clone()).await;
        assert_eq!(status, StatusCode::CREATED, "{queued}");
        let id = queued["id"].as_str().unwrap();
        let (status, canceled) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{id}/cancel"),
            json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{canceled}");
        let (status, moved) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/projects/{source_id}/training/datasets/{dataset_id}/move"),
            json!({"destinationProjectId":destination["id"],"expectedVersion":1}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{moved}");
        let (status, refused) = request(app, "POST", "/api/v1/jobs", raw).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{refused}");
        assert!(crate::refmods::unfinished_jobs(&state)
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn dataset_move_checks_jobs_after_an_inflight_submission_finishes() {
        let temp = tempfile::tempdir().unwrap();
        let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
        let (_, source) = create_project(app.clone(), &"Source").await;
        let (_, destination) = create_project(app.clone(), &"Destination").await;
        let source_id = source["id"].as_str().unwrap().to_owned();
        let submission = lock_training_workspace(&state, &source_id).await.unwrap();
        let uri = format!("/api/v1/projects/{source_id}/training/datasets/ds_in_use/move");
        let mut moving = tokio::spawn(async move {
            request(
                app,
                "POST",
                &uri,
                json!({"destinationProjectId":destination["id"],"expectedVersion":1}),
            )
            .await
        });
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(50), &mut moving)
                .await
                .is_err()
        );
        state
            .jobs_store
            .create_job(CreateJob {
                job_type: JobType::TrainingCaption,
                project_id: Some(source_id),
                project_name: None,
                payload: json!({"datasetId":"ds_in_use"})
                    .as_object()
                    .unwrap()
                    .clone(),
                requested_gpu: "auto".to_owned(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 0,
                initial_status: None,
            })
            .unwrap();
        drop(submission);
        assert_eq!(moving.await.unwrap().0, StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn lora_promotion_accepts_existing_local_imports_without_declared_files() {
        let temp = tempfile::tempdir().unwrap();
        let settings = test_settings(&temp);
        let app = create_app(settings.clone()).unwrap();
        let (_, project) = create_project(app.clone(), &"Imported").await;
        let project_id = project["id"].as_str().unwrap();
        let root = PathBuf::from(project["path"].as_str().unwrap());
        let adapter = root.join("loras/imports/legacy/nested");
        std::fs::create_dir_all(&adapter).unwrap();
        write_test_safetensors(&adapter.join("adapter.safetensors"));
        let source_manifest = root.join("loras/manifest.jsonc");
        std::fs::write(&source_manifest, serde_json::to_vec(&json!({"loras":[{"id":"legacy","scope":"project","source":{"provider":"local","path":"loras/imports/legacy"},"files":[]}]})).unwrap()).unwrap();
        let (status, promoted) = request(
            app,
            "POST",
            &format!("/api/v1/loras/legacy/promote?projectId={project_id}"),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{promoted}");
        assert!(settings
            .data_dir
            .join("loras/promoted/legacy/nested/adapter.safetensors")
            .is_file());
    }

    #[tokio::test]
    async fn dataset_move_refuses_a_queued_training_plan_even_without_top_level_dataset_id() {
        let temp = tempfile::tempdir().unwrap();
        let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
        let (_, source) = create_project(app.clone(), &"Source").await;
        let (_, destination) = create_project(app.clone(), &"Destination").await;
        let source_id = source["id"].as_str().unwrap();
        state
            .jobs_store
            .create_job(CreateJob {
                job_type: JobType::LoraTrain,
                project_id: Some(source_id.to_owned()),
                project_name: None,
                payload: json!({"plan":{"dataset":{"datasetId":"ds_in_use"}},"manifestEntry":{"id":"in-use"}})
                    .as_object()
                    .unwrap()
                    .clone(),
                requested_gpu: "auto".to_owned(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 0,
                initial_status: None,
            })
            .unwrap();
        let (status, _) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/projects/{source_id}/training/datasets/ds_in_use/move"),
            json!({"destinationProjectId":destination["id"],"expectedVersion":1}),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        let (status, _) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/loras/in-use/promote?scope=project&projectId={source_id}"),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        let (status, _) = request(
            app,
            "POST",
            &format!("/api/v1/loras/in-use/promote?scope=global&projectId={source_id}"),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn dataset_move_preserves_files_and_updates_both_workspaces() {
        let temp = tempfile::tempdir().unwrap();
        let app = create_app(test_settings(&temp)).unwrap();
        let (_, source) = create_project(app.clone(), &"Source").await;
        let (_, destination) = create_project(app.clone(), &"Destination").await;
        let source_id = source["id"].as_str().unwrap();
        let destination_id = destination["id"].as_str().unwrap();
        let (_, dataset) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/projects/{source_id}/training/datasets"),
            json!({"name":"Keep my captions", "characterId":"source-character"}),
        )
        .await;
        let id = dataset["id"].as_str().unwrap();
        let source_root =
            PathBuf::from(source["path"].as_str().unwrap()).join(format!("training/datasets/{id}"));
        std::fs::write(source_root.join("analysis.json"), b"preserve analysis").unwrap();
        let path = format!("/api/v1/projects/{source_id}/training/datasets/{id}/move");
        let body = json!({"destinationProjectId":destination_id,"expectedVersion":1});
        let (status, _) = request(
            app.clone(),
            "POST",
            &path,
            json!({"destinationProjectId":destination_id,"expectedVersion":0}),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert!(source_root.exists());
        let (status, moved) = request(app.clone(), "POST", &path, body).await;
        assert_eq!(status, StatusCode::OK, "{moved}");
        assert_eq!(moved["id"], dataset["id"]);
        assert_eq!(moved["projectId"], destination_id);
        assert_eq!(moved["version"], 2);
        assert!(moved.get("characterId").is_none());
        assert!(!source_root.exists());
        let destination_root = PathBuf::from(destination["path"].as_str().unwrap())
            .join(format!("training/datasets/{id}"));
        assert_eq!(
            std::fs::read(destination_root.join("analysis.json")).unwrap(),
            b"preserve analysis"
        );
        let (_, remaining) = request(
            app.clone(),
            "GET",
            &format!("/api/v1/projects/{source_id}/training/datasets"),
            Value::Null,
        )
        .await;
        assert!(remaining.as_array().unwrap().is_empty());
        let (_, available) = request(
            app.clone(),
            "GET",
            &format!("/api/v1/projects/{destination_id}/training/datasets"),
            Value::Null,
        )
        .await;
        assert_eq!(available[0]["id"], id);
        let (status, loaded) = request(
            app,
            "GET",
            &format!("/api/v1/projects/{destination_id}/training/datasets/{id}"),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(loaded, moved);
    }

    #[tokio::test]
    async fn lora_promotion_preserves_identity_metadata_and_both_experts_independently_of_project()
    {
        let temp = tempfile::tempdir().unwrap();
        let settings = test_settings(&temp);
        let app = create_app(settings.clone()).unwrap();
        let (_, project) = create_project(app.clone(), &"Source").await;
        let project_id = project["id"].as_str().unwrap();
        let root = PathBuf::from(project["path"].as_str().unwrap());
        let adapter = root.join("loras/my-adapter");
        std::fs::create_dir_all(&adapter).unwrap();
        for file in ["high.safetensors", "low.safetensors"] {
            write_test_safetensors(&adapter.join(file));
        }
        std::fs::write(adapter.join("checkpoint.bin"), b"historical run").unwrap();
        let entry = json!({"id":"my-adapter","name":"My adapter","scope":"project","source":{"provider":"training","path":"loras/my-adapter"},"files":["high.safetensors","low.safetensors"],"family":"wan","triggerWords":["my keyword"],"notes":"use at 0.7","provenance":{"datasetId":"ds_original"}});
        let source_manifest = root.join("loras/manifest.jsonc");
        std::fs::write(
            &source_manifest,
            serde_json::to_vec(&json!({"loras":[entry]})).unwrap(),
        )
        .unwrap();
        let global_manifest = settings.config_dir.join("manifests/user.loras.jsonc");
        std::fs::create_dir_all(global_manifest.parent().unwrap()).unwrap();
        let path = format!("/api/v1/loras/my-adapter/promote?projectId={project_id}&scope=project");
        std::fs::write(
            &global_manifest,
            br#"{"loras":[{"id":"my-adapter","notes":"existing"}]}"#,
        )
        .unwrap();
        let (status, _) = request(app.clone(), "POST", &path, Value::Null).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert!(std::fs::read_to_string(&source_manifest)
            .unwrap()
            .contains("my-adapter"));
        std::fs::write(&global_manifest, br#"{"loras":[]}"#).unwrap();
        let (status, promoted) = request(app.clone(), "POST", &path, Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{promoted}");
        for field in [
            "id",
            "name",
            "family",
            "triggerWords",
            "notes",
            "provenance",
            "files",
        ] {
            assert_eq!(promoted[field], entry[field]);
        }
        assert_eq!(promoted["scope"], "global");
        assert!(std::fs::read_to_string(&source_manifest)
            .unwrap()
            .contains("\"loras\": []"));
        let global_dir = settings.data_dir.join("loras/promoted/my-adapter");
        for file in ["high.safetensors", "low.safetensors"] {
            assert_eq!(
                std::fs::read(global_dir.join(file)).unwrap(),
                std::fs::read(adapter.join(file)).unwrap()
            );
        }
        assert!(!global_dir.join("checkpoint.bin").exists());
        assert!(adapter.join("checkpoint.bin").exists());
        std::fs::remove_dir_all(&root).unwrap();
        let (_, catalog) = request(app, "GET", "/api/v1/loras", Value::Null).await;
        let found = catalog
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["id"] == "my-adapter")
            .unwrap();
        assert_eq!(found["scope"], "global");
        assert_eq!(found["installState"], "installed");
    }
}
